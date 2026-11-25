"""Trace one query through the RAG pipeline and print real values at each stage.

Usage:
    python trace.py "your question" [--expect agents.txt::4] [--k 3] [--no-llm]
Run it from the project folder (next to chunking.py, retrieval.py, etc.).
"""
import argparse
import time

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

from chunking import load_documents, build_chunks
from embedding import MODEL_NAME, embed_texts
from retrieval import retrieve
from prompting import build_prompt
from generation import OLLAMA_URL, LLM_MODEL

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--expect", help="chunk id you believe holds the answer, e.g. agents.txt::4")
ap.add_argument("--k", type=int, default=3, help="chunks placed in the prompt")
ap.add_argument("--no-llm", action="store_true", help="stop before calling Ollama")
args = ap.parse_args()


def timed(label, t0):
    print(f"  ({label}: {time.perf_counter() - t0:.3f}s)")


print("== 1. LOAD + CHUNK ==")
t0 = time.perf_counter()
docs = load_documents("data")
chunks = build_chunks(docs)
for d in docs:
    n = sum(1 for c in chunks if c["source"] == d["source"])
    print(f"  {d['source']}: {len(d['text'])} chars -> {n} chunks")
lens = [len(c["text"]) for c in chunks]
print(f"  total {len(chunks)} chunks, length min/mean/max = "
      f"{min(lens)}/{np.mean(lens):.0f}/{max(lens)}")
timed("load+chunk", t0)

print("\n== 2. EMBED CHUNKS ==")
t0 = time.perf_counter()
model = SentenceTransformer(MODEL_NAME)
vectors = embed_texts(model, [c["text"] for c in chunks])
print(f"  vectors shape {vectors.shape}, dtype {vectors.dtype}, "
      f"norm of row 0 = {np.linalg.norm(vectors[0]):.4f}")
timed("model load + embed all chunks", t0)

print("\n== 3. RETRIEVE ==")
t0 = time.perf_counter()
# Pull more than k so we can see where --expect ranks, not just whether it made the top k.
ranked = retrieve(args.query, model, chunks, vectors, k=len(chunks))
timed("embed query + score + sort", t0)
print(f"  query: {args.query!r}")
print(f"  top 8 of {len(chunks)} (the first {args.k} go into the prompt):")
for rank, r in enumerate(ranked[:8], 1):
    mark = "<- in prompt" if rank <= args.k else ""
    print(f"   {rank:>2}. {r['score']:.3f}  {r['id']:<22} {r['text'][:60]!r} {mark}")
print(f"  score spread: top1 {ranked[0]['score']:.3f}, "
      f"top{args.k} {ranked[args.k-1]['score']:.3f}, median {np.median([r['score'] for r in ranked]):.3f}")
if args.expect:
    ids = [r["id"] for r in ranked]
    if args.expect in ids:
        i = ids.index(args.expect)
        print(f"  --expect {args.expect}: rank {i+1}, score {ranked[i]['score']:.3f}")
    else:
        print(f"  --expect {args.expect}: NOT FOUND (check the id spelling)")

results = ranked[:args.k]

print("\n== 4. PROMPT ==")
prompt = build_prompt(args.query, results)
print(f"  length: {len(prompt)} chars (~{len(prompt)//4} tokens by the 4-chars/token rule of thumb)")
print("  ---- full prompt exactly as sent ----")
print(prompt)
print("  ---- end prompt ----")

if args.no_llm:
    raise SystemExit

print("\n== 5. GENERATE ==")
t0 = time.perf_counter()
resp = requests.post(
    OLLAMA_URL,
    json={"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False},
    timeout=300,
)
resp.raise_for_status()
data = resp.json()
wall = time.perf_counter() - t0
print("  answer:", data["message"]["content"])
# Ollama reports these itself; durations are in nanoseconds.
print(f"  prompt tokens (prompt_eval_count): {data.get('prompt_eval_count')}")
print(f"  output tokens (eval_count):        {data.get('eval_count')}")
print(f"  model load time:  {data.get('load_duration', 0) / 1e9:.2f}s")
print(f"  total (Ollama):   {data.get('total_duration', 0) / 1e9:.2f}s, wall clock {wall:.2f}s")