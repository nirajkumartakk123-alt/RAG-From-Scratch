"""Rescore saved results offline (no Ollama, no embeddings) against an eval set.

Usage:
    python rescore.py results/baseline_v2.json results/k5.json
    python rescore.py results/k5.json --eval eval_set_v1_backup.json   # sanity check: old rules reproduce old numbers
Reads the saved answers, recomputes has_keyword with the rules in the eval file,
and reports correct rates. Also logs a DIAGNOSTIC (not a score): did the answer
cite a labelled evidence chunk?
"""
import argparse, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--eval", default="eval_set.json")
args = ap.parse_args()

cases = {c["id"]: c for c in json.loads(Path(args.eval).read_text(encoding="utf-8"))}
CITE = re.compile(r"\[([^\[\]]*?::\d+)\]")

for f in args.files:
    data = json.loads(Path(f).read_text(encoding="utf-8"))
    print(f"\n=== {f}  (k={data['k']}, runs={data['runs']}, chunk={data.get('chunker', 'fixed')} {data.get('chunk_size', 500)}/{data.get('overlap', 100)}, rules: {args.eval}) ===")
    print(f"{'id':<5}{'refused':<9}{'correct':<9}{'cites labelled chunk':<22}")
    tot = ok = refused_n = 0
    for r in data["rows"]:
        case = cases[r["id"]]
        # Which chunk ids count as "labelled" for the citation diagnostic:
        #   new runs store evidence_ids; old runs (500/100 chunking) use the old ids kept as legacy_chunks.
        labelled = r["evidence_ids"] if "evidence_ids" in r else case.get("evidence_chunks", case.get("legacy_chunks", []))
        if case["type"] != "answerable":
            continue
        kws = [w.lower() for w in case["answer_keywords"]]
        agg = all if case.get("require_all") else any
        n = len(r["runs"]); c = ref = cited = 0
        for o in r["runs"]:
            kw = agg(w in o["answer"].lower() for w in kws)
            c += (not o["refused"]) and kw
            ref += o["refused"]
            cited += any(i in labelled for i in CITE.findall(o["answer"]))
        tot += n; ok += c; refused_n += ref
        print(f"{r['id']:<5}{str(ref)+'/'+str(n):<9}{str(c)+'/'+str(n):<9}{str(cited)+'/'+str(n):<22}")
    print(f"correct on answerable: {ok}/{tot} ({ok/tot:.0%}) | refused: {refused_n}/{tot} ({refused_n/tot:.0%})")