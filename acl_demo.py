"""Where does a per-document permission filter go? A demo on the reference pipeline (pipeline.py is NOT changed).

The caller may read only some source files (--allow). Three ways to retrieve, per question:
  reference  pipe.retrieve(q): no filter (what the service does today for every caller)
  naive      take the reference top-k, THEN drop chunks the caller may not see  -> can return fewer than k
  guarded    rank all chunks, drop forbidden ones BEFORE the rerank pool is cut, rerank the allowed ones, take k

Checks printed:
  - with nothing hidden, the guarded helper returns exactly the reference ids (so it is the same pipeline)
  - the cross-encoder never received the text of a forbidden chunk during the guarded call (spy on predict)

Usage (from the project root; no Ollama needed):
    python acl_demo.py
    python acl_demo.py --allow LLM.txt RAG.txt agents.txt
"""
import argparse

from pipeline import Pipeline, K
from rerank import rerank_pool
from retrieval import retrieve_mode

ap = argparse.ArgumentParser()
ap.add_argument("--allow", nargs="+", default=["LLM.txt", "RAG.txt"], help="source files the caller may read")
ap.add_argument("--questions", nargs="+", default=[
    "What is an agent loop and who controls it?",                       # agents.txt
    "How is cosine similarity calculated?",                             # embeddings.txt
    "What are queries, keys, and values in self-attention?",            # transformer.txt
    "What is BM25 and how does sparse retrieval differ from dense?",    # RAG.txt
    "What are LLMs used for?",                                          # LLM.txt
])
args = ap.parse_args()

pipe = Pipeline()
source_of = {c["id"]: c["source"] for c in pipe.chunks}
all_sources = set(source_of.values())
allowed = set(args.allow)
unknown = allowed - all_sources
if unknown:
    raise SystemExit(f"unknown source files: {sorted(unknown)}; corpus has {sorted(all_sources)}")

# spy: remember every text the cross-encoder is asked to score
seen = []
_orig_predict = pipe.reranker.predict


def _spy(pairs, *a, **kw):
    seen.extend(text for _, text in pairs)
    return _orig_predict(pairs, *a, **kw)


pipe.reranker.predict = _spy


def rank_allowed(question, allowed_sources):
    """Same steps as Pipeline.rank, with ONE addition: forbidden chunks are removed before the pool is cut."""
    ranked = retrieve_mode(pipe.retriever, question, pipe.model, pipe.chunks, pipe.vectors, pipe.bm25, k=len(pipe.chunks))
    ranked = [r for r in ranked if source_of[r["id"]] in allowed_sources]
    return rerank_pool(pipe.reranker, question, ranked, pipe.pool)


forbidden_texts = {c["text"] for c in pipe.chunks if c["source"] not in allowed}
print(f"caller may read: {sorted(allowed)}   (k={K}, rerank pool={pipe.pool}, {len(pipe.chunks)} chunks)\n")

same_when_open = True
leaked = False
for q in args.questions:
    ref = [r["id"] for r in pipe.retrieve(q, K)]
    open_ids = [r["id"] for r in rank_allowed(q, all_sources)[:K]]
    same_when_open &= (open_ids == ref)
    naive = [i for i in ref if source_of[i] in allowed]
    seen.clear()
    guarded = [r["id"] for r in rank_allowed(q, allowed)[:K]]
    leaked |= any(t in forbidden_texts for t in seen)
    print(q)
    print(f"  reference: {ref}")
    print(f"  naive    : {naive}   ({len(naive)} of {K})")
    print(f"  guarded  : {guarded}   ({len(guarded)} of {K}, cross-encoder scored {len(seen)} chunks)\n")

print(f"guarded helper == reference when nothing is hidden: {same_when_open}")
print(f"cross-encoder saw a forbidden chunk during guarded calls: {leaked}")
