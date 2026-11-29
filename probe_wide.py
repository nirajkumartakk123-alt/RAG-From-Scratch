"""Trace where a question's evidence is lost: first stage or reranker?

For each wording of one question it prints, per evidence item:
  - best rank under dense, bm25, hybrid (first stage)
  - best rank after the cross-encoder reorders the top --pool hybrid candidates
  - the cross-encoder score of the evidence chunk itself (even if it is outside the pool)
  - the top 3 chunks after reranking, with their scores, so you can read them

Usage (from the project root):
    python probe_wide.py --id q26
    python probe_wide.py --id q26 --pool 20 --extra "mine=What is BM25 and how is it different from vector search?"
    python probe_q02.py --id q12          # same trace for another question (original + paraphrase only)
"""
import argparse
import json
from pathlib import Path

from sentence_transformers import CrossEncoder

from labels import evidence_chunk_ids, norm
from retrieval import build_index, build_bm25, retrieve_mode

ap = argparse.ArgumentParser()
ap.add_argument("--id", default="q02", help="question id to trace")
ap.add_argument("--orig", default="eval_set_wide.json", help="file with the original wording")
ap.add_argument("--para", default="eval_set_wide_para.json", help="file with the paraphrased wording")
ap.add_argument("--pool", type=int, default=20)
ap.add_argument("--chunker", choices=["fixed", "sentence"], default="sentence")
ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
ap.add_argument("--extra", action="append", default=[], help='extra wording as "label=question text" (repeatable)')
args = ap.parse_args()


def load_case(path):
    for c in json.loads(Path(path).read_text(encoding="utf-8")):
        if c["id"] == args.id:
            return c
    raise SystemExit(f"{args.id} not found in {path}")


orig, para = load_case(args.orig), load_case(args.para)
if not orig["evidence"]:
    raise SystemExit(f"{args.id} has no evidence labels (unanswerable); pick an answerable question")

wordings = {"original": orig["question"], "paraphrase": para["question"]}
if args.id == "q02" and not args.extra:
    wordings["keep BM25, drop sparse/dense"] = "What is BM25, and how does it differ from embedding-based search?"
    wordings["keep sparse/dense, drop BM25"] = "Which popular keyword-based ranking function exists, and how does sparse retrieval differ from dense retrieval?"
for item in args.extra:
    label, _, text = item.partition("=")
    wordings[label.strip()] = text.strip()

reranker = CrossEncoder(args.model)
model, chunks, vectors = build_index(chunker=args.chunker)
bm25 = build_bm25(chunks)
text_of = {c["id"]: c["text"] for c in chunks}
pool_size = min(args.pool, len(chunks))
print(f"chunker={args.chunker}: {len(chunks)} chunks, pool={pool_size}, reranker={args.model}")

# one id list per evidence item, so we can rank each required piece separately
items = []
for ev in orig["evidence"]:
    ids = evidence_chunk_ids({"evidence": [ev]}, chunks)
    items.append({"phrase": ev["phrase"], "ids": ids})

print(f"\n{args.id}: require_all = {orig.get('require_all', False)}")
for n, it in enumerate(items, 1):
    print(f"\nEVIDENCE ITEM {n}: {it['phrase']!r}\n  chunks containing it: {it['ids']}")
    for cid in it["ids"]:
        print(f"  {cid}: {norm(text_of[cid])[:220]!r}")


def best_rank(ordered_ids, target_ids):
    pos = [ordered_ids.index(t) + 1 for t in target_ids if t in ordered_ids]
    return min(pos) if pos else None


def show(r):
    return "out of pool" if r is None else str(r)


for label, q in wordings.items():
    print("\n" + "=" * 78)
    print(f"WORDING: {label}\n  {q}")

    first = {m: [r["id"] for r in retrieve_mode(m, q, model, chunks, vectors, bm25, k=len(chunks))]
             for m in ("dense", "bm25", "hybrid")}
    hybrid_ranked = retrieve_mode("hybrid", q, model, chunks, vectors, bm25, k=len(chunks))
    pool = hybrid_ranked[:pool_size]
    scores = reranker.predict([(q, r["text"]) for r in pool])
    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    after_ids = [pool[i]["id"] for i in order]

    print(f"\n  {'stage':<22}" + "".join(f"item {n:<10}" for n in range(1, len(items) + 1)))
    for name, ids in (("dense", first["dense"]), ("bm25", first["bm25"]), ("hybrid", first["hybrid"]),
                      (f"hybrid + rerank({pool_size})", after_ids)):
        print(f"  {name:<22}" + "".join(f"{show(best_rank(ids, it['ids'])):<15}" for it in items))

    # score each evidence chunk directly, even when it is outside the pool
    ev_scores = []
    for it in items:
        s = max(float(reranker.predict([(q, text_of[c])])[0]) for c in it["ids"])
        ev_scores.append(s)
    print("  reranker score of the evidence chunk itself: " + ", ".join(f"item {n}: {s:.2f}" for n, s in enumerate(ev_scores, 1)))

    print("  top 3 after reranking:")
    for i in order[:3]:
        print(f"    {scores[i]:6.2f}  {pool[i]['id']:<18} {norm(pool[i]['text'])[:90]!r}")
