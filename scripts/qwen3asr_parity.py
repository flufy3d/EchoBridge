"""Compare the llama.cpp Qwen3-ASR engine with the HF reference (phase 2 plan §5).

Inputs:

- ``--ref DIR``: ``scripts/qwen3asr_hf_ref.py`` output (``<id>.prompt.json``,
  ``<id>.mel.npy``, ``<id>.audio_embd.npy``, ``<id>.<variant>.{ref.json,logits0.npy}``)
- ``--dump DIR``: ``echobridge-asr-bench --parity-dir`` output (``<id>.<variant>.json``,
  ``<id>.<variant>.logits0.npy``, ``<id>.audio_embd.npy``, ``<id>.inp_chunks.npy``)

Checks, per file and prompt variant found in ``--dump``:

- P0 prompt ids identical to ``prompts.<variant>.ids`` (also the prompt-only ``hw_*`` variants)
- P1 the encoder input ``inp_chunks`` (100-frame chunks, zero-padded) against the HF mel: max|d| <= ``--p1-tol``;
  also reported against the HF mel clamped at the fork's qwen3a power floor (2^-24 instead of 1e-10)
- P2 encoder rows against HF ``audio_embd``: min per-row cosine >= ``--p2-cos``
- P3 ``logits0``: same argmax; max|d| reported
- P4 greedy ids: ``--strict``: identical; otherwise a divergence passes only where the HF top-1/top-2
  margin at that step is below ``--margin`` (a near-tie flipped by quantization)

Prints one table row per (file, variant) and a JSON summary; exit status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

# mtmd-audio.h mel_floor default (2^-24), which the qwen3a preprocessor keeps: log10 -7.2247, normalized
FORK_FLOOR = np.float32((np.log10(np.float32(2.0 ** -24)) + 4.0) / 4.0)


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ref", required=True)
    p.add_argument("--dump", required=True)
    p.add_argument("--strict", action="store_true", help="P4 must be exact (F32)")
    p.add_argument("--margin", type=float, default=0.5, help="P4 non-strict: allowed HF margin at a divergence")
    p.add_argument("--p1-tol", type=float, default=1e-4)
    p.add_argument("--p2-cos", type=float, default=0.9999)
    p.add_argument("--label", default="")
    p.add_argument("--out", help="write the summary JSON here")
    a = p.parse_args()

    dumps = sorted(glob.glob(os.path.join(a.dump, "*.*.json")))
    if not dumps:
        print(f"no dumps in {a.dump}")
        return 1
    rows, enc = [], {}
    fail = []
    for path in dumps:
        d = load_json(path)
        wid, var = d["id"], d["variant"]
        meta = load_json(os.path.join(a.ref, f"{wid}.prompt.json"))
        row = {"id": wid, "variant": var, "n_audio": d["n_audio"]}

        # P0
        ref_ids = meta["prompts"][var]["ids"]
        row["P0"] = d["prompt_ids"] == ref_ids
        if not row["P0"]:
            k = next((i for i, (x, y) in enumerate(zip(d["prompt_ids"], ref_ids)) if x != y),
                     min(len(d["prompt_ids"]), len(ref_ids)))
            row["P0_first_diff"] = {"index": k, "engine": d["prompt_ids"][k:k + 4], "ref": ref_ids[k:k + 4],
                                    "len": [len(d["prompt_ids"]), len(ref_ids)]}
            fail.append(f"P0 {wid} {var}")

        # P1 / P2: once per file
        if wid not in enc:
            e = {}
            mel_ref = np.load(os.path.join(a.ref, f"{wid}.mel.npy"))  # [128, T]
            T = mel_ref.shape[1]
            e["T"] = T
            e["T_engine"] = d["n_samples"] // 160
            cpath = os.path.join(a.dump, f"{wid}.inp_chunks.npy")
            if os.path.exists(cpath):
                ch = np.load(cpath)  # [K, 128, 100]: chunk k holds frames 100k..100k+99
                mel = ch.transpose(1, 0, 2).reshape(128, -1)
                e["chunks"] = int(ch.shape[0])
                e["P1_maxabs"] = float(np.abs(mel[:, :T] - mel_ref).max()) if mel.shape[1] >= T else float("inf")
                # the same against the HF mel with the fork's qwen3a power floor (2^-24, not Whisper's 1e-10)
                fork = np.maximum(mel_ref, FORK_FLOOR)
                e["P1_fork_maxabs"] = float(np.abs(mel[:, :T] - fork).max()) if mel.shape[1] >= T else float("inf")
                e["fork_floor_frac"] = float((mel_ref < FORK_FLOOR).mean())
                e["P1_pad_maxabs"] = float(np.abs(mel[:, T:]).max()) if mel.shape[1] > T else 0.0
                e["P1"] = (e["P1_maxabs"] <= a.p1_tol and e["P1_pad_maxabs"] == 0.0 and e["T_engine"] == T
                           and ch.shape[0] == -(-T // 100))
            else:
                e["P1"] = None
            emb = np.load(os.path.join(a.dump, f"{wid}.audio_embd.npy")).astype(np.float64)
            emb_ref = np.load(os.path.join(a.ref, f"{wid}.audio_embd.npy")).astype(np.float64)
            if emb.shape == emb_ref.shape:
                cos = (emb * emb_ref).sum(1) / (np.linalg.norm(emb, axis=1) * np.linalg.norm(emb_ref, axis=1))
                e["P2_min_cos"] = float(cos.min())
                e["P2_maxabs"] = float(np.abs(emb - emb_ref).max())
                e["P2"] = e["P2_min_cos"] >= a.p2_cos
            else:
                e["P2"] = False
                e["P2_shape"] = [list(emb.shape), list(emb_ref.shape)]
            enc[wid] = e
            if e["P1"] is False:
                fail.append(f"P1 {wid}")
            if not e["P2"]:
                fail.append(f"P2 {wid}")
        row.update({k: v for k, v in enc[wid].items()
                    if k in ("P1", "P1_maxabs", "P1_fork_maxabs", "fork_floor_frac", "P2", "P2_min_cos")})

        ref_path = os.path.join(a.ref, f"{wid}.{var}.ref.json")
        if not os.path.exists(ref_path):  # prompt-only variant (hw_*)
            rows.append(row)
            continue
        ref = load_json(ref_path)

        # P3
        lg = np.load(os.path.join(a.dump, f"{wid}.{var}.logits0.npy"))
        lg_ref = np.load(os.path.join(a.ref, f"{wid}.{var}.logits0.npy"))
        row["P3"] = int(lg.argmax()) == int(lg_ref.argmax())
        row["P3_maxabs"] = float(np.abs(lg - lg_ref).max())
        if not row["P3"]:
            fail.append(f"P3 {wid} {var}")

        # P4
        gen, gen_ref = d["generated_ids"], ref["generated_ids"]
        row["n_gen"] = [len(gen), len(gen_ref)]
        if gen == gen_ref:
            row["P4"] = True
        else:
            k = next((i for i, (x, y) in enumerate(zip(gen, gen_ref)) if x != y), min(len(gen), len(gen_ref)))
            hf_margin = ref["step_margin"][k] if k < len(ref["step_margin"]) else None
            row["P4_div"] = {"step": k, "engine": gen[k] if k < len(gen) else None,
                             "hf": gen_ref[k] if k < len(gen_ref) else None,
                             "hf_top2": ref["step_top2"][k] if k < len(ref["step_top2"]) else None,
                             "hf_margin": hf_margin,
                             "engine_margin": d["step_margin"][k] if k < len(d["step_margin"]) else None}
            row["P4"] = (not a.strict) and hf_margin is not None and hf_margin < a.margin
            if not row["P4"]:
                fail.append(f"P4 {wid} {var}")
        row["text_same"] = d["text"] == ref["text_final"]
        if not row["text_same"]:
            row["text"] = [d["text"], ref["text_final"]]
        # where the engine's own decisions were closest to a tie
        row["engine_min_margin"] = min(d["step_margin"]) if d["step_margin"] else None
        row["hf_min_margin"] = ref["min_margin"]
        rows.append(row)

    def fmt(v, spec):
        return "-" if v is None else format(v, spec)

    print(f"== {a.label or a.dump}")
    print(f"{'id':<21} {'variant':<22} {'aud':>4} P0 P1 {'P1 max|d|':>9} {'fork-fl':>9} {'floor%':>6} P2 {'min cos':>9} "
          f"P3 {'P3 max|d|':>9} P4 {'gen e/hf':>8} {'min margin e/hf':>15} text")
    yes = {True: "ok", False: "NO", None: "-"}
    for r in rows:
        print(f"{r['id']:<21} {r['variant']:<22} {r['n_audio']:>4} {yes[r['P0']]:<2} {yes[r.get('P1')]:<2} "
              f"{fmt(r.get('P1_maxabs'), '.2e'):>9} {fmt(r.get('P1_fork_maxabs'), '.2e'):>9} "
              f"{fmt(100 * r['fork_floor_frac'] if 'fork_floor_frac' in r else None, '.1f'):>6} "
              f"{yes[r.get('P2')]:<2} {fmt(r.get('P2_min_cos'), '.6f'):>9} "
              f"{yes[r.get('P3')]:<2} {fmt(r.get('P3_maxabs'), '.3f'):>9} {yes[r.get('P4')]:<2} "
              f"{('%d/%d' % tuple(r['n_gen'])) if 'n_gen' in r else '-':>8} "
              f"{fmt(r.get('engine_min_margin'), '.3f'):>7}/{fmt(r.get('hf_min_margin'), '.3f'):<7} "
              f"{'same' if r.get('text_same') else ('-' if 'text_same' not in r else 'DIFF')}")
        if "P0_first_diff" in r:
            print("    P0 first diff:", json.dumps(r["P0_first_diff"]))
        if "P4_div" in r:
            print("    P4 divergence:", json.dumps(r["P4_div"]))
        if "text" in r:
            print("    engine:", r["text"][0])
            print("    hf    :", r["text"][1])

    def count(key):
        v = [r.get(key) for r in rows if r.get(key) is not None]
        return f"{sum(1 for x in v if x)}/{len(v)}"

    summary = {"label": a.label, "dump": a.dump, "strict": a.strict, "rows": len(rows),
               "P0": count("P0"), "P1": f"{sum(1 for e in enc.values() if e['P1'])}/{len(enc)}",
               "P1_maxabs_max": max((e.get("P1_maxabs", 0) for e in enc.values()), default=None),
               "P1_fork_maxabs_max": max((e.get("P1_fork_maxabs", 0) for e in enc.values()), default=None),
               "P2": f"{sum(1 for e in enc.values() if e['P2'])}/{len(enc)}",
               "P2_min_cos_min": min((e.get("P2_min_cos", 1) for e in enc.values()), default=None),
               "P3": count("P3"), "P3_maxabs_max": max((r["P3_maxabs"] for r in rows if "P3_maxabs" in r), default=None),
               "P4": count("P4"), "P4_exact": f"{sum(1 for r in rows if r.get('P4') and 'P4_div' not in r)}/"
                                             f"{sum(1 for r in rows if 'P4' in r)}",
               "text_same": count("text_same"), "fail": fail, "rows_detail": rows, "encoder": enc}
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows_detail", "encoder")}, ensure_ascii=False))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
