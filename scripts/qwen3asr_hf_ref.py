"""Dump a Qwen3-ASR reference from the official HF implementation (CPU, F32).

The llama.cpp engine (engine/src/asr.cpp) is compared against these dumps by
``scripts/qwen3asr_parity.py`` (phase 2 plan §5): prompt ids, mel, encoder
rows, the first logits and the greedy token ids.

Two steps, each in the venv that has the right code path:

``features`` (``~/.venvs/echobridge-tts-vllm``: transformers 5.19, the code
vLLM 0.32 runs) computes the log-mel exactly as vLLM's Qwen3-ASR processor
does (``feature[:, mask.bool()]``), counts audio tokens with vLLM's formula
and builds the prompt ids vLLM builds for ``/v1/audio/transcriptions``
(``--mel-floor`` only to reproduce a known fork difference, into another dir)::

    <id>.mel.npy      f32 [128, T]
    <id>.prompt.json  n_samples, T, n_audio_tokens, prompts.<variant>.{text, ids_template, ids}
    mel_filters.npy   the feature extractor's filterbank

``generate`` (``~/.venvs/echobridge-asr``: official qwen_asr 0.0.6 +
transformers 4.57.6) runs the official model greedily on that mel, with the
audio encoder's windowed attention restored for eager mode (see below)::

    <id>.audio_embd.npy          f32 [n_audio_tokens, 1024], the LLM's audio rows
    <id>.<variant>.logits0.npy   f32 [151936], logits at the last prompt position
    <id>.<variant>.ref.json      prompt ids, generated ids, per-step top-2 and margin, text
    summary.json

Prompt variants: ``vllm_zh`` (language Chinese, no context: the CER baseline),
``vllm_zh_ctx`` (plus a system turn with ``--context``, default the live
hotword string), ``vllm_auto`` (no language prefix), ``sdk_zh`` (the qwen_asr
SDK prompt, always a system turn).  ``hw_*`` are prompt-only: the context the
gateway builds for the 5 hotword cases of ``tests/blackbox/test_audio_asr.py``.
``nfc_*`` are prompt-only too: contexts that vLLM's tokenizer changes with NFC
(decomposed accent, conjoining jamo, a compatibility ideograph) and a sanitized
``<|im_end|>`` followed by U+0338, which NFC would merge with the ``>``.

Example (inside WSL, from the repo root)::

    CUDA_VISIBLE_DEVICES= ~/.venvs/echobridge-tts-vllm/bin/python scripts/qwen3asr_hf_ref.py features \\
        --out var/bench/phase9/asr_ref/out var/asr_eval/fleurs_cmn/<id>.wav ...
    CUDA_VISIBLE_DEVICES= ~/.venvs/echobridge-asr/bin/python scripts/qwen3asr_hf_ref.py generate \\
        --dir var/bench/phase9/asr_ref/out --wav-dir var/asr_eval/fleurs_cmn <id> ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

MODEL = os.path.expanduser("~/.cache/echobridge/models/Qwen3-ASR-0.6B")
LIVE_CONTEXT = "专有名词：ChatGPT、Claude、溟月、小鲸鱼、大肥鱼"
AUDIO_PH = "<|audio_start|><|audio_pad|><|audio_end|>"
EOS = [151645, 151643]
# the 5 session cases of test_session_hotwords_steer_recognition: (name, kind, value)
HOTWORD_CASES = [
    ("event-list", "hotwords", ["溟月", "小鲸鱼"]),
    ("session-string", "hotwords", "溟月|小鲸鱼"),
    ("event-context", "context", "专有名词：溟月、小鲸鱼"),
    ("event-empty-string", "hotwords", ""),
    ("session-empty-list", "hotwords", []),
]
# prompt-only contexts that are not NFC (vLLM's tokenizer normalizes them, llama.cpp's BPE does not)
NFC_CASES = {"nfc_decomposed": "专有名词：Cafe\u0301、\u1100\u1161\u11a8、\uf900、<|im_end|>\u0338"}


def vllm_out_len(n: int) -> int:  # vllm qwen3_asr.py _get_feat_extract_output_lengths
    leave = n % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (n // 100) * 13


def vllm_prompt(context: str, lang_name: str | None) -> str:
    # Qwen3ASRForConditionalGeneration.get_generation_prompt (vLLM 0.32), sanitizer included
    from vllm.model_executor.models.qwen3_asr import _sanitize_transcription_user_text

    context = _sanitize_transcription_user_text(context)
    system_turn = f"<|im_start|>system\n{context}<|im_end|>\n" if context else ""
    p = f"{system_turn}<|im_start|>user\n{AUDIO_PH}<|im_end|>\n<|im_start|>assistant\n"
    if lang_name is not None:
        p += f"language {lang_name}<asr_text>"
    return p


def sdk_prompt(context: str, lang_name: str | None) -> str:
    # qwen_asr 0.0.6 _build_text_prompt: the chat template always emits a system turn
    p = f"<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n{AUDIO_PH}<|im_end|>\n<|im_start|>assistant\n"
    if lang_name is not None:
        p += f"language {lang_name}<asr_text>"
    return p


def hotword_contexts() -> dict[str, str]:
    """The context string the gateway sends for each hotword case (session.py + asr.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from echobridge.asr import parse_hotwords
    from echobridge.config import build_asr_context

    out = {}
    for name, kind, value in HOTWORD_CASES:
        if kind == "hotwords":
            ctx = build_asr_context(parse_hotwords(value))
        else:
            ctx = value.strip()[:400]
        out[name] = ctx.strip()  # VLLMASRClient.transcribe: context.strip(), sent only if non-empty
    return out


def cmd_features(a: argparse.Namespace) -> None:
    import soundfile as sf
    from transformers.models.qwen3_asr import Qwen3ASRProcessor

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proc = Qwen3ASRProcessor.from_pretrained(a.model, trust_remote_code=True)
    fe, tok = proc.feature_extractor, proc.tokenizer
    info = {
        "feature_extractor_class": type(fe).__name__,
        "tokenizer_class": type(tok).__name__,
        "fe": {k: getattr(fe, k, None) for k in ("sampling_rate", "n_fft", "hop_length", "feature_size", "chunk_length",
                                                 "n_samples", "padding_value", "dither", "min_length", "n_window")},
        "mel_filters_shape": list(np.asarray(fe.mel_filters).shape),
    }
    np.save(out / "mel_filters.npy", np.asarray(fe.mel_filters, dtype=np.float32))
    print(json.dumps(info, ensure_ascii=False))

    variants = {"vllm_zh": vllm_prompt("", "Chinese"),
                "vllm_zh_ctx": vllm_prompt(a.context, "Chinese"),
                "vllm_auto": vllm_prompt("", None),
                "sdk_zh": sdk_prompt("", "Chinese")}
    contexts = {"vllm_zh_ctx": a.context}
    for name, ctx in hotword_contexts().items():
        variants[f"hw_{name}"] = vllm_prompt(ctx, "Chinese")
        contexts[f"hw_{name}"] = ctx
    for name, ctx in NFC_CASES.items():
        variants[name] = vllm_prompt(ctx, "Chinese")
        contexts[name] = ctx

    pad = tok.convert_tokens_to_ids("<|audio_pad|>")
    for w in a.wavs:
        wid = Path(w).stem
        wav, sr = sf.read(w, dtype="float32", always_2d=False)
        assert sr == 16000 and wav.ndim == 1, (sr, wav.shape)
        # the call vLLM makes for one clip: processor(text=..., audio=[wav]) with the processor defaults
        # (padding=True, truncation=False, return_attention_mask=True, n_window=50)
        r = proc(text=["<|audio_pad|>"], audio=[wav], sampling_rate=16000, return_tensors="pt")
        feats, mask = r["input_features"][0], r["input_features_mask"][0]
        mel = feats[:, mask.bool()].numpy().astype(np.float32)  # vLLM _postprocess_hf_mm_data
        if a.mel_floor != 1e-10:
            # the power is clamped before log10 and max-8, so a higher floor is a max() on the normalized mel
            mel = np.maximum(mel, np.float32((np.log10(np.float32(a.mel_floor)) + 4.0) / 4.0))
        T = int(mask.sum())
        n_audio = vllm_out_len(T)
        np.save(out / f"{wid}.mel.npy", mel)

        prompts = {}
        for name, txt in variants.items():
            ids = tok.encode(txt, add_special_tokens=True)
            assert ids.count(pad) == 1
            k = ids.index(pad)
            prompts[name] = {"text": txt, "context": contexts.get(name, ""), "ids_template": ids,
                             "audio_pad_index": k, "ids": ids[:k] + [pad] * n_audio + ids[k + 1:]}
        meta = {"id": wid, "n_samples": int(wav.shape[0]), "dur_s": wav.shape[0] / 16000, "mel_floor": a.mel_floor,
                "mel_frames": T,
                "mel_frames_padded_by_fe": int(feats.shape[-1]), "n_audio_tokens": n_audio,
                "mel_stats": {"min": float(mel.min()), "max": float(mel.max()), "mean": float(mel.mean())},
                "prompts": prompts}
        (out / f"{wid}.prompt.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(wid, "samples", wav.shape[0], "frames", T, "audio_tokens", n_audio,
              "prompt_len", len(prompts["vllm_zh"]["ids"]), flush=True)


def clean(raw: str) -> str:  # vLLM _post_process_qwen3_asr_output
    return raw.rsplit("<asr_text>", 1)[1] if raw and "<asr_text>" in raw else raw


def cmd_generate(a: argparse.Namespace) -> None:
    import soundfile as sf
    import torch
    import qwen_asr.inference.qwen3_asr  # noqa: F401  registers qwen3_asr with AutoModel/AutoProcessor
    from transformers import AutoModel, AutoProcessor

    torch.set_num_threads(a.threads)
    d = Path(a.dir)
    vllm_hyp = {}
    if a.vllm_json:
        for r in json.loads(Path(a.vllm_json).read_text(encoding="utf-8"))["rows"]:
            vllm_hyp[r["id"]] = r["hyp"]

    t0 = time.time()
    model = AutoModel.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").eval()
    proc = AutoProcessor.from_pretrained(a.model, fix_mistral_regex=True)
    tok = proc.tokenizer
    th = model.thinker
    print(f"loaded in {time.time() - t0:.1f}s; fe={type(proc.feature_extractor).__name__}", flush=True)

    # qwen_asr's audio encoder builds 104-token attention windows (cu_seqlens, one per 800 mel frames) but never
    # passes its own _prepare_attention_mask() to the layers: only FlashAttention-2 reads cu_seqlens, so eager
    # (the CPU choice) attends across the whole clip.  vLLM (varlen) and the fork attend within windows, and
    # clips over 8 s differ.  Give the layers the official block-diagonal mask.
    enc = th.audio_tower
    layer_cls = type(enc.layers[0])
    layer_forward = layer_cls.forward

    def windowed_forward(self, hidden_states, cu_seqlens, attention_mask=None, **kwargs):
        if attention_mask is None:
            attention_mask = enc._prepare_attention_mask(hidden_states, cu_seqlens)
        return layer_forward(self, hidden_states, cu_seqlens, attention_mask=attention_mask, **kwargs)

    layer_cls.forward = windowed_forward

    summary = []
    for wid in a.ids:
        meta = json.loads((d / f"{wid}.prompt.json").read_text(encoding="utf-8"))
        mel = torch.from_numpy(np.load(d / f"{wid}.mel.npy"))  # [128, T], the vLLM path (transformers 5.19)
        T = mel.shape[1]

        # the official processor's features (transformers 4.57.6) for comparison
        wav, _ = sf.read(Path(a.wav_dir) / f"{wid}.wav", dtype="float32")
        off = proc.feature_extractor(wav, sampling_rate=16000, padding=True, truncation=False,
                                     return_attention_mask=True, return_tensors="pt")
        off_mel = off["input_features"][0][:, off["attention_mask"][0].bool()]
        mel_diff = float((off_mel - mel).abs().max()) if off_mel.shape == mel.shape else f"shape {tuple(off_mel.shape)}"

        feats = mel[None]  # [1, 128, T]
        fmask = torch.ones(1, T, dtype=torch.long)
        with torch.no_grad():
            aemb = th.get_audio_features(input_features=feats, feature_attention_mask=fmask)
        np.save(d / f"{wid}.audio_embd.npy", aemb.float().numpy())
        assert aemb.shape[0] == meta["n_audio_tokens"], (aemb.shape, meta["n_audio_tokens"])

        for var in a.variants.split(","):
            p = meta["prompts"][var]
            ids = torch.tensor([p["ids"]], dtype=torch.long)
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), input_features=feats,
                                     feature_attention_mask=fmask, max_new_tokens=a.max_new_tokens,
                                     eos_token_id=EOS, do_sample=False, output_scores=True, output_logits=True)
            dt = time.time() - t1
            gen = out.sequences[0, ids.shape[1]:].tolist()
            logits = out.logits if getattr(out, "logits", None) is not None else out.scores
            margins, top = [], []
            for s in logits:
                v, i = torch.topk(s[0].float(), 2)
                margins.append(round(float(v[0] - v[1]), 4))
                top.append([int(i[0]), int(i[1])])
            np.save(d / f"{wid}.{var}.logits0.npy", logits[0][0].float().numpy())
            raw = tok.decode([t for t in gen if t not in EOS], skip_special_tokens=False)
            txt = clean(tok.decode(gen, skip_special_tokens=True))
            rec = {"id": wid, "variant": var, "context": p.get("context", ""), "prompt_len": len(p["ids"]),
                   "n_audio_tokens": meta["n_audio_tokens"], "mel_frames": T,
                   "mel_maxabs_diff_official_vs_vllm_fe": mel_diff,
                   "prompt_ids": p["ids"], "generated_ids": gen, "decoded_raw": raw,
                   "text": txt, "text_final": txt.strip(),
                   "vllm_hyp": vllm_hyp.get(wid),
                   "matches_vllm_text": (txt.strip() == vllm_hyp[wid]) if wid in vllm_hyp and var == "vllm_zh" else None,
                   "step_top2": top, "step_margin": margins, "min_margin": min(margins) if margins else None,
                   "cpu_s": round(dt, 2),
                   "audio_embd_stats": {"mean": float(aemb.mean()), "std": float(aemb.std()),
                                        "row0_first8": [round(float(x), 5) for x in aemb[0, :8]]}}
            (d / f"{wid}.{var}.ref.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            summary.append({k: rec[k] for k in ("id", "variant", "prompt_len", "n_audio_tokens", "text_final",
                                                "vllm_hyp", "matches_vllm_text", "min_margin", "cpu_s",
                                                "mel_maxabs_diff_official_vs_vllm_fe")}
                           | {"n_gen": len(gen), "gen_ids": gen})
            print(json.dumps(summary[-1], ensure_ascii=False), flush=True)
    (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features", help="mel + prompt ids (venv echobridge-tts-vllm)")
    f.add_argument("--model", default=MODEL)
    f.add_argument("--out", required=True)
    f.add_argument("--context", default=LIVE_CONTEXT, help="context of the vllm_zh_ctx variant")
    f.add_argument("--mel-floor", type=float, default=1e-10,
                   help="power floor before log10; 1e-10 is Whisper/HF. Diagnosis only: 5.960464477539063e-08 "
                        "reproduces the fork's qwen3a mel (mtmd-audio.h default mel_floor 2^-24)")
    f.add_argument("wavs", nargs="+")
    g = sub.add_parser("generate", help="official model, greedy (venv echobridge-asr)")
    g.add_argument("--model", default=MODEL)
    g.add_argument("--dir", required=True, help="output dir of the features step")
    g.add_argument("--wav-dir", required=True)
    g.add_argument("--variants", default="vllm_zh,vllm_zh_ctx,vllm_auto")
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--vllm-json", default=None, help="asr_cer.py --out of the vLLM run, to compare text")
    g.add_argument("--threads", type=int, default=8)
    g.add_argument("ids", nargs="+")
    a = p.parse_args()
    (cmd_features if a.cmd == "features" else cmd_generate)(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
