"""Data handling check on the reference pipeline. Nothing is written or changed.

1. Vector cache: for every .cache/vectors_*.npy it prints dtype, shape, size, whether it is the file the current
   corpus uses, and whether any chunk text can be found inside the raw file bytes.
2. Exposure: with no authentication, /retrieve returns full chunk text (k up to MAX_K). This asks the same
   question the service would answer for each eval question, at k = MAX_K, and counts how many DISTINCT
   chunks (and how many characters of the corpus) have been handed out so far. It stands in for a caller who
   simply asks many questions; a caller who chooses their questions to cover the corpus would do better.

Usage (from the project root; no Ollama needed):
    python data_check.py
    python data_check.py --k 3
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline import Pipeline, CACHE_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=10, help="chunks per /retrieve call; 10 = MAX_K in service.py")
ap.add_argument("--evals", nargs="+", default=["eval_set_wide.json", "eval_set_wide_para_kw.json"])
ap.add_argument("--cache-dir", default=CACHE_DIR)
args = ap.parse_args()

pipe = Pipeline(cache_dir=args.cache_dir)
chunks = pipe.chunks
corpus_chars = sum(len(c["text"]) for c in chunks)
print(f"corpus: {len(chunks)} chunks, {corpus_chars} characters; current fingerprint {pipe.fingerprint}\n")

print("== 1. vector cache files ==")
files = sorted(Path(args.cache_dir).glob("vectors_*.npy"))
if not files:
    print("  none found")
for p in files:
    raw = p.read_bytes()
    try:
        v = np.load(p, allow_pickle=False)
        kind = f"{v.dtype} {v.shape}"
    except ValueError as e:
        kind = f"needs pickle, could hold objects ({e})"
    has_text = any(c["text"][:30].encode("utf-8") in raw for c in chunks)
    state = "CURRENT" if p.name == f"vectors_{pipe.fingerprint}.npy" else "stale"
    print(f"  {p.name}: {kind}, {len(raw)} bytes, {state}, chunk text visible in the file bytes: {has_text}")
print(f"  for scale: the corpus text is {corpus_chars} characters; the vectors are {pipe.vectors.shape[1]} {pipe.vectors.dtype} "
      f"numbers per chunk = {pipe.vectors.nbytes} bytes in total")

print(f"\n== 2. exposure through /retrieve at k={args.k} (one call per eval question) ==")
seen = set()
calls = 0
for f in args.evals:
    path = Path(f)
    if not path.exists():
        print(f"  {f}: not found, skipped")
        continue
    cases = json.loads(path.read_text(encoding="utf-8"))
    for case in cases:
        seen |= {r["id"] for r in pipe.retrieve(case["question"], args.k)}
        calls += 1
    chars = sum(len(c["text"]) for c in chunks if c["id"] in seen)
    print(f"  after {f} ({len(cases)} questions, {calls} calls so far): {len(seen)}/{len(chunks)} distinct chunks, "
          f"{chars}/{corpus_chars} characters ({chars / corpus_chars:.0%})")
by_source = {}
for c in chunks:
    n, t = by_source.get(c["source"], (0, 0))
    by_source[c["source"]] = (n + (c["id"] in seen), t + 1)
print("  per source file: " + ", ".join(f"{s} {n}/{t}" for s, (n, t) in sorted(by_source.items())))
