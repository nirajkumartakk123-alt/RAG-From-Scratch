"""One table for many questions: where is the evidence lost, first stage or reranker? (no Ollama)

For each id it uses the PARAPHRASED wording (the one that fails) and prints, for the best evidence chunk:
  dense / bm25 / hybrid rank, hybrid+rerank rank (pool), the cross-encoder score of the evidence chunk,
  and the score of the chunk that ended up 3rd (the bar the evidence has to beat to reach the prompt).
A score near -11 means the cross-encoder sees the pair as completely unrelated.

Usage (from the project root):
    python probe_misses.py                                   # the six questions that miss in every configuration
    python probe_misses.py --ids q02 q26 q28 --pool 30
    python probe_misses.py --wording orig                    # same table for the original wording
"""
import argparse
import json
from pathlib import Path

from sentence_transformers import CrossEncoder

from labels import evidence_chunk_ids
from retrieval import build_index, build_bm25, retrieve_mode

ap = argparse.ArgumentParser()
ap.add_argument("--ids", nargs="+", default=["q02", "q26", "q28", "q34", "q36", "q40"])
ap.add_argument("--orig", default="eval_set_wide.json")
ap.add_argument("--para", default="eval_set_wide_para.json")
ap.add_argument("--wording", choices=["para", "orig"], default="para")
ap.add_argument("--pool", type=int, default=20)
ap.add_argument("--chunker", choices=["fixed", "sentence"], default="sentence")
ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-12-v2")
args = ap.parse_args()

orig = {c["id"]: c for c in json.loads(Path(args.orig).read_text(encoding="utf-8"))}
para = {c["id"]: c for c in json.loads(Path(args.para).read_text(encoding="utf-8"))}
wording = para if args.wording == "para" else orig

reranker = CrossEncoder(args.model)
model, chunks, vectors = build_index(chunker=args.chunker)
bm25 = build_bm25(chunks)
text_of = {c["id"]: c["text"] for c in chunks}
pool_size = min(args.pool, len(chunks))
print(f"chunker={args.chunker}: {len(chunks)} chunks, pool={pool_size}, wording={args.wording}, reranker={args.model}\n")


def best_rank(ids, targets):
    pos = [ids.index(t) + 1 for t in targets if t in ids]
    return min(pos) if pos else None


print(f"{'id':<5}{'dense':<7}{'bm25':<7}{'hybrid':<8}{'rerank':<9}{'ev score':<10}{'3rd score':<10}evidence chunk")
for qid in args.ids:
    case = wording[qid]
    q = case["question"]
    targets = evidence_chunk_ids(orig[qid], chunks)
    ranks = {m: [r["id"] for r in retrieve_mode(m, q, model, chunks, vectors, bm25, k=len(chunks))]
             for m in ("dense", "bm25", "hybrid")}
    pool = retrieve_mode("hybrid", q, model, chunks, vectors, bm25, k=len(chunks))[:pool_size]
    scores = reranker.predict([(q, r["text"]) for r in pool])
    order = sorted(range(len(pool)), key=lambda i: -scores[i])
    after = [pool[i]["id"] for i in order]
    ev_score = max(float(reranker.predict([(q, text_of[t])])[0]) for t in targets)
    third = float(scores[order[2]])
    rr = best_rank(after, targets)
    print(f"{qid:<5}{str(best_rank(ranks['dense'], targets)):<7}{str(best_rank(ranks['bm25'], targets)):<7}"
          f"{str(best_rank(ranks['hybrid'], targets)):<8}{('out' if rr is None else str(rr)):<9}"
          f"{ev_score:<10.2f}{third:<10.2f}{','.join(targets)}")
