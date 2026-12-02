"""Per-stage latency of the retrieval side of the reference pipeline. No Ollama needed.

Reference configuration: sentence 500/100, hybrid first stage, cross-encoder rerank, k=3.
It times, for every question in an eval file (question text only, no labels used):
  embed query | dense (dot + sort) | bm25 (scores + sort) | rrf | rerank of the top 10 | rerank of the top 20
and the end-to-end Pipeline.rank() with pool 0, 10 and 20 (the number a request really pays).

Usage (project root):
    python latency_stages.py
    python latency_stages.py --repeats 5 --out results/latency_stages.json
The first call after start-up is reported separately (warm-up); it is not in the medians.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

from embedding import embed_texts
from pipeline import Pipeline
from retrieval import rrf_fuse

EXPECTED_CHUNKS = 82

ap = argparse.ArgumentParser()
ap.add_argument("--eval", default="eval_set_wide_para_kw.json", help="file whose questions are timed")
ap.add_argument("--repeats", type=int, default=3, help="passes over all questions")
ap.add_argument("--pools", type=int, nargs="+", default=[10, 20])
ap.add_argument("--out", default=None)
args = ap.parse_args()


def ms(t0):
    return (time.perf_counter() - t0) * 1000


t0 = time.perf_counter()
p = Pipeline(rerank_pool=max(args.pools))          # reference settings; reranker loaded for the largest pool
startup_ms = ms(t0)
questions = [c["question"] for c in json.loads(Path(args.eval).read_text(encoding="utf-8"))]
print(f"chunker={p.chunker} chunks={len(p.chunks)} retriever={p.retriever} reranker={p.reranker_model}")
print(f"start-up (chunking, embedding model, vectors {'from cache' if p.from_cache else 'COMPUTED'}, bm25, reranker): {startup_ms/1000:.1f} s")
if len(p.chunks) != EXPECTED_CHUNKS:
    print(f"WARNING: expected {EXPECTED_CHUNKS} chunks (sentence); do not compare these numbers with earlier ones")


def rank_with(pool, q):
    """Pipeline.rank() with a different pool size; pool 0 = no reranking. Settings are restored afterwards."""
    saved = (p.pool, p.reranker)
    p.pool = pool
    if pool == 0:
        p.reranker = None
    try:
        return p.rank(q)
    finally:
        p.pool, p.reranker = saved


def one_query(q):
    """Time each stage once; returns {stage: ms}."""
    t = {}
    s = time.perf_counter(); q_vec = embed_texts(p.model, [q])[0]; t["embed query"] = ms(s)
    s = time.perf_counter(); dense_order = list(np.argsort(-(p.vectors @ q_vec), kind="stable")); t["dense"] = ms(s)
    s = time.perf_counter(); bm = p.bm25.scores(q); bm_order = list(np.argsort(-bm, kind="stable")); t["bm25"] = ms(s)
    s = time.perf_counter(); order, _ = rrf_fuse([dense_order, bm_order]); t["rrf"] = ms(s)
    for pool in args.pools:
        pairs = [(q, p.chunks[i]["text"]) for i in order[:pool]]
        s = time.perf_counter(); p.reranker.predict(pairs); t[f"rerank {pool}"] = ms(s)
    for pool in [0] + args.pools:
        s = time.perf_counter(); rank_with(pool, q); t[f"TOTAL rank, pool {pool}"] = ms(s)
    return t


s = time.perf_counter(); rank_with(max(args.pools), questions[0]); first_ms = ms(s)
print(f"first rank() call (pool {max(args.pools)}), before warm-up: {first_ms:.0f} ms")
one_query(questions[0])                              # warm-up pass, not recorded

samples = {}
for _ in range(args.repeats):
    for q in questions:
        for stage, v in one_query(q).items():
            samples.setdefault(stage, []).append(v)

n = len(next(iter(samples.values())))
print(f"\n{len(questions)} questions x {args.repeats} passes = {n} samples per row (ms)")
print(f"{'stage':<22}{'median':>9}{'p90':>9}{'max':>9}")
summary = {}
for stage, v in samples.items():
    summary[stage] = {"median": statistics.median(v), "p90": float(np.percentile(v, 90)), "max": max(v)}
    print(f"{stage:<22}{summary[stage]['median']:>9.1f}{summary[stage]['p90']:>9.1f}{summary[stage]['max']:>9.1f}")
base = summary["TOTAL rank, pool 0"]["median"]
for pool in args.pools:
    print(f"extra median cost of reranking pool {pool}: {summary[f'TOTAL rank, pool {pool}']['median'] - base:.0f} ms")

if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"chunker": p.chunker, "n_chunks": len(p.chunks), "retriever": p.retriever,
        "reranker_model": p.reranker_model, "pools": args.pools, "repeats": args.repeats, "n_questions": len(questions),
        "startup_ms": startup_ms, "first_call_ms": first_ms, "stages": summary}, indent=2), encoding="utf-8")
    print("saved", args.out)
