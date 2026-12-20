"""Dump a Qwen3-TTS reference from the HF ``qwen_tts`` implementation.

The llama.cpp port is compared against these dumps (docs/PHASE9.md §2): the
codec tokens bit-for-bit, plus the talker inputs and logits around the first
divergence.

The prompt layout is the HF voice-clone default (``non_streaming_mode=False``),
built the same way as the in-process backend that PHASE7 §4.1 checked against
``generate_voice_clone``.  Sampling is greedy on both levels:

- talker codebook 0: repetition penalty 1.05 on the codes generated so far,
  codec control ids 2048..3071 suppressed except EOS, EOS blocked for the
  first 2 frames, then argmax;
- code predictor codebooks 1..15: argmax (``subtalker_dosample=False``).

Run in the gateway venv (it has ``qwen_tts``), e.g.::

    ~/.venvs/echobridge/bin/python scripts/qwen3tts_hf_ref.py --dtype fp32 \
        --out var/ref/qwen3tts --text "你好呀，我在呢。"

The npz holds, per case:

- ``prompt_rows``  [P0, 1024] f32: talker input rows of the prompt
- ``step_rows``    [F, 1024]  f32: talker input row of each generated frame
- ``talker_logits`` [F+1, 3072] f32: raw codec logits before each cb0 choice
  (the last row is the one that chose EOS, or the cap)
- ``cp_logits``    [F, 15, 2048] f32: code predictor logits per codebook
- ``codes``        [F, 16] i32: the generated frames (EOS frame excluded)
- ``ref_code``     [R, 16] i32 and ``spk`` [1024] f32: the voice
- ``wav``          f32 24 kHz: ``decode(ref_code ++ codes)`` with the reference
  part cut the way ``generate_voice_clone`` cuts it
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_TEXTS = [
    "你好呀，我在呢。",
    "今天也要开开心心的呀。",
    "现在是晚上十一点，该准备休息啦。",
    "我看看哦，这个大概是一个蓝色的杯子。",
    "23 乘以 47 等于 1081。",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--model",
        default=os.path.expanduser(
            "~/.cache/echobridge/models/Qwen3-TTS-12Hz-0.6B-Base"
        ),
    )
    p.add_argument(
        "--voice-dir",
        default=os.path.expanduser("~/.cache/echobridge/voices/mingyue"),
        help="directory with prompt.pt (default voice) and reference.txt",
    )
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--language", default="chinese")
    p.add_argument("--text", action="append", default=[])
    p.add_argument("--max-frames", type=int, default=512)
    p.add_argument("--out", default="var/ref/qwen3tts")
    p.add_argument("--no-wav", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from echobridge._qwen_compat import ensure_torchaudio_stub

    ensure_torchaudio_stub()
    import torch
    from qwen_tts import Qwen3TTSModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16

    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        args.model, device_map=args.device, dtype=dtype, attn_implementation="eager"
    )
    print(f"loaded {args.model} dtype={args.dtype} in {time.perf_counter() - t0:.1f}s")
    inner = model.model
    talker = inner.talker
    cfg = inner.config
    tc = cfg.talker_config
    dev = torch.device(args.device)

    items = torch.load(
        Path(args.voice_dir) / "prompt.pt", map_location="cpu", weights_only=False
    )
    for item in items:
        for attr in ("ref_code", "ref_spk_embedding"):
            v = getattr(item, attr, None)
            if isinstance(v, torch.Tensor):
                setattr(item, attr, v.to(dev))
    vcp = model._prompt_items_to_voice_clone_prompt(items)
    ref_text = items[0].ref_text or ""
    ref_code = vcp["ref_code"][0].to(dev)

    # capture the talker input rows and the code predictor logits
    captured_rows: list[torch.Tensor] = []

    def pre_hook(_mod, _args, kwargs):
        emb = kwargs.get("inputs_embeds")
        if emb is not None:
            captured_rows.append(emb[0].detach().float().cpu())

    talker.model.register_forward_pre_hook(pre_hook, with_kwargs=True)

    cp = talker.code_predictor
    cp_logits_frame: list[torch.Tensor] = []
    orig_cp_generate = cp.generate

    def cp_generate(*a, **kw):
        kw["output_logits"] = True
        kw["return_dict_in_generate"] = True
        res = orig_cp_generate(*a, **kw)
        cp_logits_frame.append(torch.stack([l[0].float().cpu() for l in res.logits]))
        return res

    cp.generate = cp_generate

    suppress = [
        i for i in range(tc.vocab_size - 1024, tc.vocab_size) if i != tc.codec_eos_token_id
    ]
    eos = tc.codec_eos_token_id

    texts = args.text or DEFAULT_TEXTS
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for ci, text in enumerate(texts):
        captured_rows.clear()
        cp_logits_frame.clear()
        with torch.no_grad():
            input_ids = model._tokenize_texts([model._build_assistant_text(text)])[0]
            ref_ids = model._tokenize_texts([model._build_ref_text(ref_text)])[0]
            speaker_embed = inner.generate_speaker_prompt(vcp)[0]
            language_id = tc.codec_language_id[args.language.lower()]
            ids3 = torch.tensor(
                [[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]],
                device=dev,
                dtype=input_ids.dtype,
            )
            tts_bos, tts_eos, tts_pad = talker.text_projection(
                talker.get_text_embeddings()(ids3)
            ).chunk(3, dim=1)
            ce0 = talker.get_input_embeddings()(
                torch.tensor(
                    [[tc.codec_think_id, tc.codec_think_bos_id, language_id, tc.codec_think_eos_id]],
                    device=dev,
                    dtype=input_ids.dtype,
                )
            )
            ce1 = talker.get_input_embeddings()(
                torch.tensor([[tc.codec_pad_id, tc.codec_bos_id]], device=dev, dtype=input_ids.dtype)
            )
            codec_embedding = torch.cat([ce0, speaker_embed.view(1, 1, -1), ce1], dim=1)
            role = talker.text_projection(talker.get_text_embeddings()(input_ids[:, :3]))
            emb = torch.cat(
                (tts_pad.expand(-1, codec_embedding.shape[1] - 2, -1), tts_bos), dim=1
            ) + codec_embedding[:, :-1]
            emb = torch.cat((role, emb), dim=1)
            icl, trailing = inner.generate_icl_prompt(
                text_id=input_ids[:, 3:-5],
                ref_id=ref_ids[:, 3:-2],
                ref_code=ref_code,
                tts_pad_embed=tts_pad,
                tts_eos_embed=tts_eos,
                non_streaming_mode=False,
            )
            emb = torch.cat([emb, icl], dim=1)
            mask = torch.ones((1, emb.shape[1]), dtype=torch.long, device=dev)
            t_start = time.perf_counter()
            out = talker(
                inputs_embeds=emb,
                attention_mask=mask,
                trailing_text_hidden=trailing,
                tts_pad_embed=tts_pad,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            past, past_hidden, step = out.past_key_values, out.past_hidden, out.generation_step
            logits = out.logits[:, -1, :]
            generated: list[int] = []
            codes: list[list[int]] = []
            talker_logits = [logits[0].float().cpu()]
            for _ in range(args.max_frames):
                v = logits.float().clone()
                for tok in set(generated):
                    x = v[0, tok]
                    v[0, tok] = x / 1.05 if x > 0 else x * 1.05
                v[0, suppress] = float("-inf")
                if len(generated) < 2:
                    v[0, eos] = float("-inf")
                tok = int(torch.argmax(v[0]).item())
                if tok == eos:
                    break
                generated.append(tok)
                mask = torch.cat([mask, torch.ones((1, 1), dtype=mask.dtype, device=dev)], dim=1)
                out = talker(
                    input_ids=torch.tensor([[tok]], device=dev, dtype=torch.long),
                    attention_mask=mask,
                    cache_position=torch.tensor([mask.shape[1] - 1], device=dev),
                    past_key_values=past,
                    past_hidden=past_hidden,
                    generation_step=step,
                    trailing_text_hidden=trailing,
                    tts_pad_embed=tts_pad,
                    subtalker_dosample=False,
                    subtalker_top_k=50,
                    subtalker_top_p=1.0,
                    subtalker_temperature=0.9,
                    use_cache=True,
                    output_hidden_states=True,
                    return_dict=True,
                )
                past, past_hidden, step = out.past_key_values, out.past_hidden, out.generation_step
                codes.append([int(c) for c in out.hidden_states[1][0].tolist()])
                logits = out.logits[:, -1, :]
                talker_logits.append(logits[0].float().cpu())
            gen_s = time.perf_counter() - t_start
            codes_t = torch.tensor(codes, dtype=torch.long, device=dev)
            wav = np.zeros(0, dtype=np.float32)
            if codes and not args.no_wav:
                full = torch.cat([ref_code.to(dev), codes_t], dim=0)
                wavs, sr = inner.speech_tokenizer.decode([{"audio_codes": full}])
                w = np.asarray(wavs[0], dtype=np.float32)
                cut = int(ref_code.shape[0] / max(full.shape[0], 1) * w.shape[0])
                wav = w[cut:]
        prompt_rows = captured_rows[0].numpy()
        step_rows = (
            np.stack([r[-1].numpy() for r in captured_rows[1:]])
            if len(captured_rows) > 1
            else np.zeros((0, prompt_rows.shape[1]), np.float32)
        )
        name = f"case{ci:02d}_{args.dtype}"
        np.savez(
            out_dir / f"{name}.npz",
            text=np.array(text),
            prompt_rows=prompt_rows,
            step_rows=step_rows,
            talker_logits=torch.stack(talker_logits).numpy(),
            cp_logits=(
                torch.stack(cp_logits_frame).numpy()
                if cp_logits_frame
                else np.zeros((0, 15, 2048), np.float32)
            ),
            codes=np.asarray(codes, dtype=np.int32).reshape(-1, 16),
            ref_code=ref_code.cpu().numpy().astype(np.int32),
            spk=speaker_embed.float().cpu().numpy().reshape(-1),
            wav=wav,
        )
        index.append(
            {
                "case": name,
                "text": text,
                "prompt_rows": int(prompt_rows.shape[0]),
                "frames": len(codes),
                "gen_s": round(gen_s, 3),
            }
        )
        print(json.dumps(index[-1], ensure_ascii=False), flush=True)
    (out_dir / f"index_{args.dtype}.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
