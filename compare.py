"""Side-by-side retrieval comparison of saved evaluate.py results.

Usage:
    python compare.py results/fixed_dense.json results/fixed_bm25.json results/fixed_hybrid.json
Prints the best rank of the evidence chunk per question for each file, then hit@k and MRR.
Rank = position of the best evidence chunk among ALL chunks (1 = top). '*' marks a miss (rank > k).
"""
import json
import sys
from pathlib import Path

files = sys.argv[1:]
if not files:
    raise SystemExit(__doc__)

runs = []
for f in files:
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    name = Path(f).stem
    runs.append((name, d["k"], {r["id"]: r for r in d["rows"] if r["type"] == "answerable"}))

ids = sorted(set().union(*(rows.keys() for _, _, rows in runs)))
w = max(len(n) for n, _, _ in runs) + 2
print(f"{'id':<5}" + "".join(f"{n:<{w}}" for n, _, _ in runs))
for qid in ids:
    line = f"{qid:<5}"
    for _, k, rows in runs:
        rank = rows.get(qid, {}).get("best_rank")
        cell = "-" if rank is None else f"{rank}{'*' if rank > k else ''}"
        line += f"{cell:<{w}}"
    print(line)

print()
for label, fn in (("hit@k", lambda rs, k: f"{sum(1 for r in rs if r.get('best_rank') and r['best_rank'] <= k)}/{len(rs)}"),
                  ("MRR", lambda rs, k: f"{sum(1 / r['best_rank'] for r in rs if r.get('best_rank')) / len(rs):.3f}")):
    line = f"{label:<5}"
    for _, k, rows in runs:
        line += f"{fn(list(rows.values()), k):<{w}}"
    print(line)