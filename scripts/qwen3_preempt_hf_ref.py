"""HF reference and parity table for the pre-emptive phrase engine (PHASE9 Phase 4 step 3, plan §4).

The C++ engine (engine/src/preempt.cpp, through ``echobridge-gateway-tool --preempt-eval``) is compared against
the official HF implementation of Qwen3-0.6B, run in fp32 on the CPU, with the production prompt and the
production stop rule (no bias, greedy).  Modelled on ``scripts/qwen3asr_hf_ref.py``.

``ref`` (``~/.venvs/echobridge``: transformers 4.57.6, ``CUDA_VISIBLE_DEVICES=``) writes, for every corpus line
whose ``"hf"`` is not false:

    OUT.jsonl            id, prompt ids (apply_chat_template(add_generation_prompt=True, enable_thinking=False)),
                         greedy token ids up to the stop rule, per-step top-1 minus top-2 margins, top-20 of the
                         first-step logits, raw text, stop kind
    LOGITS/<id>.logits0.f32   the full first-step logits (raw little-endian float32, 151936)
    OUT.meta.json        versions, snapshot, system prompt sha256, EOG set

The system prompt is taken from the C++ tool (``--preempt-eval --prompt-check`` prints it), so both sides use
one text: pass it with ``--system-file`` (the ``system_prompt`` field of that JSON, written to a file).

The stop rule is the engine's (contract §5.1, text.h phrase_step): stop at an end-of-generation token, at the
first STRONG ∪ CLAUSE code point of the stream-decoded text (text cut after it), or at 5 generated tokens.  The
EOG set is libllama's for this GGUF (step 1: {128247, 151643, 151645, 151662, 151663, 151664}), so both sides
stop on the same ids; a stop on an id outside HF's generation_config eos [151645, 151643] is flagged.  Pieces
follow llama_token_to_piece(special=false): special added tokens give b"", other added tokens their text,
byte-level tokens their bytes.

``compare`` (any Python with numpy) builds the parity table from the reference and one or more C++ eval outputs
(``NAME=EVAL.jsonl[,LOGITS_DIR]``):

    P0   prompt ids identical (gate 50/50)
    P0s  "hf": false lines: n_special_in_transcript == 0 (gate 0)
    P1   first-step top-1 equal, except where the HF top-1 minus top-2 margin is < 0.25 (listed); max|Δ| logits
    P2   greedy tokens identical up to the stop rule, except a first divergence at an HF margin < 0.25 (listed)
    P3   raw text identical wherever P2 is (P = preempt_phrase(raw) is a pure function of raw)
    Q4   (any run, recorded): top-1 agreement, KL(HF||run) at step 1, P2/P3 agreement, HF margin at divergences

Example (inside WSL, repo root)::

    CUDA_VISIBLE_DEVICES= ~/.venvs/echobridge/bin/python scripts/qwen3_preempt_hf_ref.py ref \\
        --corpus var/bench/phase9/p4_parity/corpus.jsonl --system-file SYS.txt \\
        --out OUT/hf_ref.jsonl --logits-dir OUT/logits_hf
    python3 scripts/qwen3_preempt_hf_ref.py compare --ref OUT/hf_ref.jsonl --ref-logits OUT/logits_hf \\
        --run cpu_f32=OUT/cpu_f32.jsonl,OUT/logits_cpu_f32 --run gpu_f32=... --gate cpu_f32 --gate gpu_f32 \\
        --out OUT/parity.json --md OUT/parity.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SNAPSHOT = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca")
STOP_CHARS = set("。！？!?；;\n，,、：:～~…")  # text.cpp kStrong ∪ kClause (is_phrase_stop), 16 code points
MAX_TOKENS = 5                                 # kPhraseMaxTokens
EOG_LLAMA = {128247, 151643, 151645, 151662, 151663, 151664}  # libllama's EOG set for this GGUF (step 1)
EOS_HF = {151645, 151643}                      # generation_config eos
TIE_MARGIN = 0.25
TOP_K = 20


def stream_decode(pieces: list[bytes]) -> str:
    """asr_text.cpp utf8_stream_decode: grow only at boundaries whose decode does not end in U+FFFD."""
    raw = b""
    emit = 0
    for p in pieces:
        raw += p
        if not raw[emit:].decode("utf-8", errors="replace").endswith("\ufffd"):
            emit = len(raw)
    return raw[:emit].decode("utf-8", errors="replace")


def phrase_step(pieces: list[bytes], eog: bool, max_tokens: int) -> tuple[str, str]:
    """text.cpp phrase_step: (kind, out)."""
    text = stream_decode(pieces)
    for i, c in enumerate(text):
        if c in STOP_CHARS:
            return "punct", text[: i + 1]
    if eog:
        return "eog", text
    if len(pieces) >= max_tokens:
        return "cap", text
    return "continue", ""


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---- ref ---------------------------------------------------------------------------------------------------

def cmd_ref(args: argparse.Namespace) -> int:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    torch.manual_seed(0)
    if args.threads:
        torch.set_num_threads(args.threads)
    system = Path(args.system_file).read_text(encoding="utf-8")
    corpus = read_jsonl(args.corpus)
    tok = AutoTokenizer.from_pretrained(args.snapshot)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.snapshot, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    model.eval()
    load_s = time.time() - t0
    byte_dec = {v: k for k, v in bytes_to_unicode().items()}
    added = {i: t for i, t in tok.added_tokens_decoder.items()}

    def piece(i: int) -> tuple[bytes, bool]:
        """(bytes, known): llama_token_to_piece(special=false) semantics."""
        if i in added:
            return (b"" if added[i].special else added[i].content.encode("utf-8")), True
        s = tok.convert_ids_to_tokens(i)
        if s is None:
            return b"", False
        return bytes(byte_dec[ch] for ch in s), True

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    logits_dir = Path(args.logits_dir) if args.logits_dir else None
    if logits_dir:
        logits_dir.mkdir(parents=True, exist_ok=True)
    n_done = 0
    with open(args.out, "w", encoding="utf-8") as fo, torch.no_grad():
        for line in corpus:
            if line.get("hf", True) is False:
                continue
            messages = [{"role": "system", "content": system}, {"role": "user", "content": line["text"]}]
            prompt_text = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                                  tokenize=False)
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=True)
            if not isinstance(ids, list):
                ids = list(ids["input_ids"]) if isinstance(ids, dict) else list(ids)
            tl = time.time()
            res = model(input_ids=torch.tensor([ids]), use_cache=True)
            logits = res.logits[0, -1].float()
            pkv = res.past_key_values
            logits0 = logits.numpy().astype(np.float32).copy()
            top = torch.topk(logits, TOP_K)
            tokens: list[int] = []
            pieces: list[bytes] = []
            margins: list[float] = []
            unknown = False
            kind, raw = "error", ""
            for step in range(MAX_TOKENS):
                t2 = torch.topk(logits, 2)
                t = int(torch.argmax(logits))  # the first maximal value, as the engine's argmax
                margins.append(float(t2.values[0] - t2.values[1]))
                tokens.append(t)
                eog = t in EOG_LLAMA
                if not eog:
                    b, known = piece(t)
                    unknown = unknown or not known
                    pieces.append(b)
                kind, raw = phrase_step(pieces, eog, MAX_TOKENS)
                if kind != "continue":
                    break
                res = model(input_ids=torch.tensor([[t]]), past_key_values=pkv, use_cache=True)
                logits = res.logits[0, -1].float()
                pkv = res.past_key_values
            rec = {
                "id": line["id"], "category": line.get("category"), "text": line["text"],
                "prompt_text": prompt_text, "prompt_ids": ids, "n_prompt": len(ids),
                "token_ids": tokens, "pieces_hex": [p.hex() for p in pieces], "step_margin": margins,
                "raw": raw, "stop": kind,
                "top": [[int(i), float(v)] for v, i in zip(top.values, top.indices)],
                "stop_on_non_hf_eos": bool(tokens and tokens[-1] in EOG_LLAMA and tokens[-1] not in EOS_HF),
                "unknown_piece": unknown,
                "ms": round((time.time() - tl) * 1000.0, 1),
            }
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if logits_dir:
                logits0.tofile(logits_dir / f"{line['id']}.logits0.f32")
            n_done += 1
    meta = {
        "snapshot": args.snapshot, "transformers": transformers.__version__, "torch": torch.__version__,
        "numpy": np.__version__, "dtype": "float32", "attn_implementation": "eager", "device": "cpu",
        "threads": torch.get_num_threads(), "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "system_chars": len(system), "corpus": args.corpus,
        "corpus_sha256": hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest(), "lines": n_done,
        "eog_set": sorted(EOG_LLAMA), "max_tokens": MAX_TOKENS, "load_s": round(load_s, 2),
        "model_sha256": hashlib.sha256(Path(args.snapshot, "model.safetensors").read_bytes()).hexdigest(),
    }
    Path(args.out + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"lines": n_done, "out": args.out, "load_s": meta["load_s"]}))
    return 0


# ---- compare -----------------------------------------------------------------------------------------------

def load_logits(d: str | None, ident: str):
    import numpy as np
    if not d:
        return None
    p = Path(d) / f"{ident}.logits0.f32"
    return np.fromfile(p, dtype="<f4") if p.exists() else None


def kl(p_logits, q_logits) -> float:
    import numpy as np
    a = p_logits.astype(np.float64)
    b = q_logits.astype(np.float64)
    la = a - (a.max() + np.log(np.exp(a - a.max()).sum()))
    lb = b - (b.max() + np.log(np.exp(b - b.max()).sum()))
    return float((np.exp(la) * (la - lb)).sum())


def compare_run(name: str, ref: dict, run: list[dict], ref_logits: str | None, run_logits: str | None) -> dict:
    import numpy as np
    by_id = {r["id"]: r for r in run if "id" in r}
    lines = []
    p0 = p1 = p1_tie = p2 = p2_tie = p3 = q_top1 = 0
    n = 0
    deltas, kls = [], []
    fails = {"P0": [], "P1": [], "P2": [], "P3": []}
    for rid, h in ref.items():
        c = by_id.get(rid)
        n += 1
        if c is None:
            fails["P0"].append(rid)
            lines.append({"id": rid, "missing": True})
            continue
        row = {"id": rid}
        ok0 = c.get("prompt_ids") == h["prompt_ids"]
        p0 += ok0
        if not ok0:
            fails["P0"].append(rid)
        hl, cl = load_logits(ref_logits, rid), load_logits(run_logits, rid)
        h_top1 = int(np.argmax(hl)) if hl is not None else h["top"][0][0]
        c_top1 = int(np.argmax(cl)) if cl is not None else (c["top"][0][0] if c.get("top") else None)
        h_margin1 = h["step_margin"][0]
        same1 = h_top1 == c_top1
        q_top1 += same1
        if same1:
            p1 += 1
        elif h_margin1 < TIE_MARGIN:
            p1_tie += 1
        else:
            fails["P1"].append(rid)
        row.update({"top1_hf": h_top1, "top1_run": c_top1, "margin1_hf": round(h_margin1, 4), "top1_equal": same1})
        if hl is not None and cl is not None and hl.shape == cl.shape:
            d = float(np.abs(hl.astype(np.float64) - cl.astype(np.float64)).max())
            deltas.append(d)
            k = kl(hl, cl)
            kls.append(k)
            row.update({"max_abs_delta": round(d, 5), "kl_hf_run": k})
        ht, ct = h["token_ids"], c.get("token_ids", [])
        if ht == ct:
            p2 += 1
            row["tokens_equal"] = True
            same_raw = c.get("raw") == h["raw"]
            p3 += same_raw
            row["raw_equal"] = same_raw
            if not same_raw:
                fails["P3"].append(rid)
        else:
            k = next((i for i in range(min(len(ht), len(ct))) if ht[i] != ct[i]), min(len(ht), len(ct)))
            hm = h["step_margin"][k] if k < len(h["step_margin"]) else None
            tie = hm is not None and hm < TIE_MARGIN
            p2_tie += tie
            if not tie:
                fails["P2"].append(rid)
            row.update({"tokens_equal": False, "diverge_step": k, "margin_hf_at_divergence": hm, "near_tie": tie,
                        "tokens_hf": ht, "tokens_run": ct, "raw_hf": h["raw"], "raw_run": c.get("raw")})
        row.update({"raw_run": c.get("raw"), "phrase_run": c.get("phrase"), "why_run": c.get("why"),
                    "stop_run": c.get("stop"), "stop_hf": h["stop"]})
        lines.append(row)
    nohf = [r for r in run if "id" in r and r["id"] not in ref]
    p0s = [{"id": r["id"], "n_special_in_transcript": r.get("n_special_in_transcript")} for r in nohf]
    summary = {
        "run": name, "lines": n,
        "P0_identical": p0, "P1_top1_equal": p1, "P1_near_tie": p1_tie, "P2_identical": p2, "P2_near_tie": p2_tie,
        "P3_raw_identical": p3, "P0s": p0s,
        "P0s_ok": all(x["n_special_in_transcript"] == 0 for x in p0s) and len(p0s) > 0,
        "max_abs_delta": max(deltas) if deltas else None,
        "max_abs_delta_p50": float(np.median(deltas)) if deltas else None,
        "kl_hf_run_mean": float(np.mean(kls)) if kls else None,
        "kl_hf_run_max": float(np.max(kls)) if kls else None,
        "top1_agreement": q_top1, "failures": fails,
        "near_ties": [{"id": r["id"], "step": r.get("diverge_step", 0),
                       "margin_hf": r.get("margin_hf_at_divergence", r.get("margin1_hf"))}
                      for r in lines if r.get("near_tie") or (r.get("top1_equal") is False and
                                                              r.get("margin1_hf", 1) < TIE_MARGIN)],
    }
    summary["gate_pass"] = (p0 == n and summary["P0s_ok"] and p1 + p1_tie == n and p2 + p2_tie == n
                            and p3 == p2 and not any(fails.values()))
    return {"summary": summary, "lines": lines}


def cmd_compare(args: argparse.Namespace) -> int:
    ref = {r["id"]: r for r in read_jsonl(args.ref)}
    report = {"ref": args.ref, "ref_lines": len(ref), "tie_margin": TIE_MARGIN, "runs": {}}
    ok = True
    md = ["| run | P0 | P0s | P1 top-1 (+ near-tie) | P2 tokens (+ near-tie) | P3 raw | max abs Δ logits (p50) | "
          "KL(HF‖run) mean / max | gate |", "|---|---|---|---|---|---|---|---|---|"]
    for spec in args.run:
        name, _, rest = spec.partition("=")
        path, _, logits = rest.partition(",")
        run = [r for r in read_jsonl(path) if "summary" not in r]
        res = compare_run(name, ref, run, args.ref_logits, logits or None)
        report["runs"][name] = res
        s = res["summary"]
        gated = name in (args.gate or [])
        if gated:
            ok = ok and s["gate_pass"]
        p0s = ",".join(str(x["n_special_in_transcript"]) for x in s["P0s"]) or "-"
        mad = "-" if s["max_abs_delta"] is None else f"{s['max_abs_delta']:.4f} ({s['max_abs_delta_p50']:.4f})"
        klv = "-" if s["kl_hf_run_mean"] is None else f"{s['kl_hf_run_mean']:.2e} / {s['kl_hf_run_max']:.2e}"
        md.append(f"| {name} | {s['P0_identical']}/{s['lines']} | {p0s} | {s['P1_top1_equal']} (+{s['P1_near_tie']}) "
                  f"| {s['P2_identical']} (+{s['P2_near_tie']}) | {s['P3_raw_identical']}/{s['P2_identical']} | {mad} "
                  f"| {klv} | {('PASS' if s['gate_pass'] else 'FAIL') if gated else 'recorded'} |")
    report["gate_runs"] = args.gate or []
    report["gate_pass"] = ok
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.md:
        Path(args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(json.dumps({"gate_pass": ok, "gate_runs": args.gate or []}))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref", help="HF fp32 CPU reference")
    r.add_argument("--corpus", required=True)
    r.add_argument("--system-file", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--logits-dir")
    r.add_argument("--snapshot", default=SNAPSHOT)
    r.add_argument("--threads", type=int, default=0)
    c = sub.add_parser("compare", help="parity table")
    c.add_argument("--ref", required=True)
    c.add_argument("--ref-logits")
    c.add_argument("--run", action="append", required=True, help="NAME=EVAL.jsonl[,LOGITS_DIR]")
    c.add_argument("--gate", action="append", help="run names gated by G-P (others recorded)")
    c.add_argument("--out", required=True)
    c.add_argument("--md")
    args = ap.parse_args()
    return cmd_ref(args) if args.cmd == "ref" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
