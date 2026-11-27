"""Print the saved answers for chosen question ids from one or more result files.
Usage: python show.py q03 q11 --files results/orig_hyb_t0_base.json results/orig_hyb_t0_A.json results/orig_hyb_t0_B.json
"""
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="+")
ap.add_argument("--files", nargs="+", required=True)
args = ap.parse_args()
for qid in args.ids:
    for f in args.files:
        rows = {r["id"]: r for r in json.load(open(f, encoding="utf-8"))["rows"]}
        r = rows[qid]
        print(f"\n## {qid} | {f} | top={r['top_ids']} | evidence={r.get('evidence_ids')} hit={r.get('hit')}")
        for o in r["runs"]:
            print(f"   refused={o['refused']} kw={o['has_keyword']}\n   {o['answer']}")