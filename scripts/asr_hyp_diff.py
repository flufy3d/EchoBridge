"""Per-file comparison of ASR runs scored by ``scripts/asr_cer.py score --out``.

Lists every file whose hypothesis differs between the runs (errors per run, the texts), the
error totals and, for each run, how many files have the first run's text.  ``--tag`` adds a
per-file column from a JSON {id: value} (e.g. the mel-floor reach of a file).

    python scripts/asr_hyp_diff.py vllm=var/bench/phase9/asr_cer_vllm_idle.json \
        q8q8=var/bench/phase9/asr_cer_ours_q8q8_idle.json [--tag floor=FILE:frac] [--out diff.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", nargs="+", help="LABEL=asr_cer.py --out JSON; the first run is the baseline")
    p.add_argument("--tag", default=None, help="NAME=FILE[:KEY], per-file values to show")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    runs = {}
    for spec in a.runs:
        label, path = spec.split("=", 1)
        runs[label] = {r["id"]: r for r in json.loads(Path(path).read_text(encoding="utf-8"))["rows"]}
    labels = list(runs)
    base = labels[0]
    ids = list(runs[base])
    for lab in labels[1:]:
        assert set(runs[lab]) == set(ids), f"{lab}: different files than {base}"
    tag_name, tags = None, {}
    if a.tag:
        tag_name, spec = a.tag.split("=", 1)
        path, _, key = spec.partition(":")
        tags = {k: (v[key] if key else v) for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}

    rows = []
    for i in ids:
        texts = {lab: runs[lab][i]["hyp"] for lab in labels}
        if len(set(texts.values())) > 1:
            rows.append({"id": i, "dur_s": runs[base][i]["dur_s"], "ref": runs[base][i]["ref"],
                         "errors": {lab: runs[lab][i]["errors"] for lab in labels}, "hyp": texts,
                         **({tag_name: tags.get(i)} if tag_name else {})})
    summary = {"files": len(ids), "files_differing": len(rows),
               "errors": {lab: sum(r["errors"] for r in runs[lab].values()) for lab in labels},
               f"same_text_as_{base}": {lab: sum(runs[lab][i]["hyp"] == runs[base][i]["hyp"] for i in ids)
                                        for lab in labels[1:]}}
    if tag_name:
        hit = {i for i, v in tags.items() if v}
        summary[f"differing_with_{tag_name}"] = sum(1 for r in rows if r["id"] in hit)
        summary[f"files_with_{tag_name}"] = len(hit & set(ids))

    print(json.dumps(summary, ensure_ascii=False))
    for r in rows:
        errs = " ".join(f"{lab}={r['errors'][lab]}" for lab in labels)
        extra = f" {tag_name}={r[tag_name]:.3f}" if tag_name and r[tag_name] is not None else ""
        print(f"\n{r['id']} ({r['dur_s']:.2f} s) {errs}{extra}\n  ref   : {r['ref']}")
        for lab in labels:
            print(f"  {lab:6}: {r['hyp'][lab]}")
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
