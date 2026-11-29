"""Retrieval-only test: let the reranker VOTE instead of OVERRIDE (no Ollama).

Reranking replaces the first-stage order with the cross-encoder's order. The probe showed cases (q36, q40)
where the dense first stage had the evidence at rank 2 / 1 and the cross-encoder pushed it out of the top 3.
This script compares, on the same pool of hybrid top-N candidates:
  rerank    : cross-encoder order only (the current setting)
  +hybrid   : reciprocal rank fusion of the cross-encoder order and the hybrid order
  +dense    : reciprocal rank fusion of the cross-encoder order and the dense order (dense rank among the pool)
and prints hit@3, MRR and which questions change status against `rerank`.

Usage (from the project root):
    python fusion_eval.py
    python fusion_eval.py --pool 20 --evals eval_set_wide.json eval_set_wide_para.json
"""
import argparse
import json
import statistics
from pathlib import Path

from sentence_transformers import CrossEncoder

from labels import evidence_chunk_ids
from retrieval import build_index, build_bm25, retrieve_mode, rrf_fuse


def variant_orders(pool_ids, dense_ids, scores, k_rrf=60):
    """pool_ids: hybrid order of the pool (best first). dense_ids: dense order over ALL chunks.
    scores: cross-encoder score per pool entry (same order as pool_ids).
    Returns {name: list of the pool's ids, best first}. Pure function, no models."""
    n = len(pool_ids)
    rerank_order = [pool_ids[i] for i in sorted(range(n), key=lambda i: -scores[i])]
    dense_in_pool = [c for c in dense_ids if c in set(pool_ids)]
    out = {"rerank": rerank_order}
    for name, other in (("+hybrid", pool_ids), ("+dense", dense_in_pool)):
        order, _ = rrf_fuse([rerank_order, other], k_rrf)
        out[name] = order
    return out


def best_rank(ids, targets):
    pos = [ids.index(t) + 1 for t in targets if t in ids]
    return min(pos) if pos else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=20)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--evals", nargs="+", default=["eval_set_wide.json", "eval_set_wide_para.json"])
    ap.add_argument("--chunker", choices=["fixed", "sentence"], default="sentence")
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
    args = ap.parse_args()

    reranker = CrossEncoder(args.model)
    model, chunks, vectors = build_index(chunker=args.chunker)
    bm25 = build_bm25(chunks)
    pool_size = min(args.pool, len(chunks))
    print(f"chunker={args.chunker}: {len(chunks)} chunks, pool={pool_size}, k={args.k}, reranker={args.model}")

    for path in args.evals:
        cases = [c for c in json.loads(Path(path).read_text(encoding="utf-8")) if c["type"] == "answerable"]
        ranks = {}
        for c in cases:
            q = c["question"]
            ev = evidence_chunk_ids(c, chunks)
            hybrid = retrieve_mode("hybrid", q, model, chunks, vectors, bm25, k=len(chunks))
            dense_ids = [r["id"] for r in retrieve_mode("dense", q, model, chunks, vectors, bm25, k=len(chunks))]
            pool = hybrid[:pool_size]
            scores = reranker.predict([(q, r["text"]) for r in pool])
            orders = variant_orders([r["id"] for r in pool], dense_ids, scores)
            ranks[c["id"]] = {name: best_rank(o, ev) for name, o in orders.items()}
        print(f"\n=== {path} ({len(cases)} answerable) ===")
        print(f"{'variant':<10}{'hit@'+str(args.k):<9}{'MRR':<8}")
        for name in ("rerank", "+hybrid", "+dense"):
            rs = [ranks[i][name] for i in ranks]
            hit = sum(1 for r in rs if r and r <= args.k)
            mrr = statistics.mean(1 / r if r else 0 for r in rs)
            print(f"{name:<10}{hit:<9}{mrr:<8.3f}")
        for name in ("+hybrid", "+dense"):
            gain = [i for i in ranks if (ranks[i][name] or 99) <= args.k < (ranks[i]["rerank"] or 99)]
            lose = [i for i in ranks if (ranks[i]["rerank"] or 99) <= args.k < (ranks[i][name] or 99)]
            print(f"  {name} vs rerank: gains {gain}  losses {lose}")
