"""Trace one query through the RAG pipeline and print real values at each stage.

Usage (from the project folder):
    python trace.py "your question" [--expect RAG.txt::1] [--k 3]
                    [--chunker sentence|fixed] [--retriever hybrid|dense|bm25]
                    [--runs 5] [--no-llm]

Defaults are the reference configuration: sentence chunks 500/100, hybrid retrieval, k=3.
With --runs N the SAME prompt is sent N times, so you can see sampling variation
(retrieval has no randomness, so any difference between runs comes from the model).
"""
import argparse
import time

import numpy as np
import requests

from chunking import load_documents, CHUNK_SIZE, OVERLAP
from retrieval import build_index, build_bm25, retrieve_mode
import prompting
from prompting import build_prompt
from generation import OLLAMA_URL, LLM_MODEL

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--expect", help="chunk id you believe holds the answer, e.g. RAG.txt::1")
ap.add_argument("--k", type=int, default=3, help="chunks placed in the prompt")
ap.add_argument("--chunker", choices=["fixed", "sentence"], default="sentence")
ap.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default="hybrid")
ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
ap.add_argument("--overlap", type=int, default=OVERLAP)
ap.add_argument("--runs", type=int, default=1, help="LLM calls with the same prompt")
ap.add_argument("--temperature", type=float, default=None, help="sampling temperature; omit to keep Ollama's default")
ap.add_argument("--rules-file", default=None, help="text file that replaces SYSTEM_RULES in prompting.py (for prompt experiments)")
ap.add_argument("--no-llm", action="store_true", help="stop before calling Ollama")
args = ap.parse_args()


if args.rules_file:
    prompting.SYSTEM_RULES = open(args.rules_file, encoding="utf-8").read().strip()
    print(f"[rules overridden from {args.rules_file}]")


def timed(label, t0):
    print(f"  ({label}: {time.perf_counter() - t0:.3f}s)")


print("== 1. LOAD + CHUNK + EMBED ==")
t0 = time.perf_counter()
model, chunks, vectors = build_index(chunk_size=args.chunk_size, overlap=args.overlap, chunker=args.chunker)
bm25 = build_bm25(chunks)
docs = load_documents("data")
for d in docs:
    n = sum(1 for c in chunks if c["source"] == d["source"])
    print(f"  {d['source']}: {len(d['text'])} chars -> {n} chunks")
lens = [len(c["text"]) for c in chunks]
print(f"  config: chunker={args.chunker} size={args.chunk_size} overlap={args.overlap} retriever={args.retriever} k={args.k}")
print(f"  total {len(chunks)} chunks, length min/mean/max = {min(lens)}/{np.mean(lens):.0f}/{max(lens)}")
print(f"  vectors shape {vectors.shape}")
timed("load + chunk + embed", t0)

print("\n== 2. RETRIEVE ==")
t0 = time.perf_counter()
ranked = retrieve_mode(args.retriever, args.query, model, chunks, vectors, bm25, k=len(chunks))
timed("rank all chunks", t0)
print(f"  query: {args.query!r}")
print(f"  top 8 of {len(chunks)} (the first {args.k} go into the prompt):")
for rank, r in enumerate(ranked[:8], 1):
    mark = "<- in prompt" if rank <= args.k else ""
    print(f"   {rank:>2}. {r['score']:.4f}  {r['id']:<22} {r['text'][:60]!r} {mark}")
if args.expect:
    ids = [r["id"] for r in ranked]
    if args.expect in ids:
        i = ids.index(args.expect)
        print(f"  --expect {args.expect}: rank {i + 1}, score {ranked[i]['score']:.4f}")
    else:
        print(f"  --expect {args.expect}: NOT FOUND (check the id spelling)")

results = ranked[:args.k]

print("\n== 3. PROMPT ==")
prompt = build_prompt(args.query, results)
print(f"  length: {len(prompt)} chars (~{len(prompt) // 4} tokens by the 4-chars/token rule of thumb)")
print("  ---- full prompt exactly as sent ----")
print(prompt)
print("  ---- end prompt ----")

if args.no_llm:
    raise SystemExit

print(f"\n== 4. GENERATE ({args.runs} run(s), same prompt) ==")
payload = {"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False}
if args.temperature is not None:
    payload["options"] = {"temperature": args.temperature}
print(f"  temperature: {args.temperature if args.temperature is not None else 'Ollama default'}")
refused = 0
for n in range(1, args.runs + 1):
    t0 = time.perf_counter()
    resp = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=300,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["message"]["content"]
    low = text.lower().replace("\u2019", "'")
    is_ref = "don't know" in low or "do not know" in low
    refused += is_ref
    print(f"  run {n}: refused={is_ref}  ({time.perf_counter() - t0:.1f}s)  prompt tokens={data.get('prompt_eval_count')} output tokens={data.get('eval_count')}")
    print("    ", text.replace("\n", "\n     "))
print(f"  refused {refused}/{args.runs}")