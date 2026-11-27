"""Retrieval-only reranking experiment (no Ollama needed).

For each retriever x question set:
  1. first-stage search ranks ALL chunks (as evaluate.py does)
  2. the top --pool chunks are re-scored by a cross-encoder on (question, chunk) pairs
  3. we compare where the evidence chunk sits BEFORE and AFTER

Usage (from the project root):
    python rerank_eval.py
    python rerank_eval.py --pool 10 --out results/rerank_pool10.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from sentence_transformers import CrossEncoder

from chunking import load_documents
from labels import evidence_chunk_ids, validate_phrases
from retrieval import build_index, build_bm25, retrieve_mode

ap = argparse.ArgumentParser()
ap.add_argument("--pool", type=int, default=20, help="candidates handed to the reranker")
ap.add_argument("--k", type=int, default=3, help="hit@k cutoff")
ap.add_argument("--chunker", choices=["fixed", "sentence"], default="sentence", help="default = the reference configuration")
ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
ap.add_argument("--evals", nargs="+", default=["eval_set.json", "eval_set_para.json"])
ap.add_argument("--retrievers", nargs="+", default=["hybrid", "dense"])
ap.add_argument("--out", default=None, help="save everything as JSON")
args = ap.parse_args()

reranker = CrossEncoder(args.model)
model, chunks, vectors = build_index(chunker=args.chunker)
bm25 = build_bm25(chunks)
docs = load_documents("data")
pool_size = min(args.pool, len(chunks))
print(f"chunker={args.chunker}: {len(chunks)} chunks, pool={pool_size}, k={args.k}, reranker={args.model}")


def mrr(ranks):
    return statistics.mean(1 / r if r else 0 for r in ranks)


def run(eval_path, retriever):
    cases = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    problems = validate_phrases(cases, docs)
    if problems:
        raise SystemExit(f"{eval_path} label problems:\n" + "\n".join(problems))

    rows = []
    for case in cases:
        q = case["question"]
        ranked = retrieve_mode(retriever, q, model, chunks, vectors, bm25, k=len(chunks))
        ids = [r["id"] for r in ranked]
        pool = ranked[:pool_size]

        t0 = time.perf_counter()
        scores = reranker.predict([(q, r["text"]) for r in pool])
        ms = (time.perf_counter() - t0) * 1000

        order = sorted(range(len(pool)), key=lambda i: -scores[i])
        new_ids = [pool[i]["id"] for i in order]

        row = {"id": case["id"], "type": case["type"],
               "top_score": float(max(scores)), "ms": round(ms, 1),
               "before_top": ids[:args.k], "after_top": new_ids[:args.k]}

        if case["evidence"]:
            ev = evidence_chunk_ids(case, chunks)
            row["evidence_ids"] = ev
            row["before"] = min(ids.index(e) + 1 for e in ev) if ev else None
            in_pool = [new_ids.index(e) + 1 for e in ev if e in new_ids]
            row["in_pool"] = bool(in_pool)
            row["after"] = min(in_pool) if in_pool else None   # None = reranker never saw it
        rows.append(row)
    return rows


results = {}
summary = []
for eval_path in args.evals:
    for retriever in args.retrievers:
        rows = run(eval_path, retriever)
        results[f"{eval_path}|{retriever}"] = rows
        ans = [r for r in rows if r["type"] == "answerable"]
        una = [r for r in rows if r["type"] == "unanswerable"]

        print(f"\n=== {eval_path} | {retriever} ===")
        print(f"{'id':<5}{'before':<8}{'after':<8}{'in pool':<9}{'top score':<10}")
        for r in rows:
            if r["type"] == "answerable":
                print(f"{r['id']:<5}{str(r['before']):<8}{str(r['after']):<8}{str(r['in_pool']):<9}{r['top_score']:<10.2f}")
            else:
                print(f"{r['id']:<5}{'-':<8}{'-':<8}{'-':<9}{r['top_score']:<10.2f}  (unanswerable)")

        b = [r["before"] for r in ans]
        a = [r["after"] for r in ans]
        s = {
            "eval": eval_path, "retriever": retriever,
            "hit_before": sum(1 for x in b if x and x <= args.k),
            "hit_after": sum(1 for x in a if x and x <= args.k),
            "mrr_before": round(mrr(b), 3), "mrr_after": round(mrr(a), 3),
            "in_pool": sum(r["in_pool"] for r in ans), "n": len(ans),
            "median_ms": round(statistics.median(r["ms"] for r in rows), 1),
            "ans_top_min": round(min(r["top_score"] for r in ans), 2),
            "una_top_max": round(max(r["top_score"] for r in una), 2),
        }
        summary.append(s)

print("\n\n=== SUMMARY (answerable questions) ===")
print(f"{'eval':<20}{'retr':<8}{'hit@'+str(args.k)+' b->a':<12}{'MRR b->a':<16}{'in pool':<9}{'ms/query':<10}")
for s in summary:
    print(f"{s['eval']:<20}{s['retriever']:<8}"
          f"{str(s['hit_before'])+'->'+str(s['hit_after']):<12}"
          f"{str(s['mrr_before'])+'->'+str(s['mrr_after']):<16}"
          f"{str(s['in_pool'])+'/'+str(s['n']):<9}{s['median_ms']:<10}")

print("\n=== top reranker score: lowest answerable vs highest unanswerable ===")
for s in summary:
    gap = "separable" if s["ans_top_min"] > s["una_top_max"] else "OVERLAP"
    print(f"{s['eval']:<20}{s['retriever']:<8}answerable min {s['ans_top_min']:>7}   unanswerable max {s['una_top_max']:>7}   {gap}")

if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"chunker": args.chunker, "n_chunks": len(chunks), "pool": pool_size, "k": args.k, "model": args.model,
                                          "summary": summary, "results": results}, indent=2), encoding="utf-8")
    print("\nsaved", args.out)