"""How long does one Ollama call take as k grows? (decides the largest sensible k and the read timeout)

For each k, builds a real prompt from the k LONGEST chunks + a short question, asks Ollama for up to
--max-tokens generated tokens (about the length of your saved answers), and prints prompt tokens,
generated tokens and total seconds. A warm-up call runs first so the model load is not counted.

    python measure_k.py                  # Ollama running; about 2-3 minutes
    python measure_k.py --ks 3 10 20
"""
import argparse

import requests

from chunking import load_documents, build_chunks, CHUNK_SIZE, OVERLAP
from generation import OLLAMA_URL, LLM_MODEL, LLM_TIMEOUT
from prompting import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--ks", type=int, nargs="+", default=[3, 5, 10, 20])
ap.add_argument("--max-tokens", type=int, default=120)
ap.add_argument("--timeout", type=float, default=300)
args = ap.parse_args()

chunks = sorted(build_chunks(load_documents(args.data), CHUNK_SIZE, OVERLAP, "sentence"), key=lambda c: len(c["text"]))
question = "What is an agent loop and who controls it?"


def call(prompt, max_tokens):
    r = requests.post(OLLAMA_URL, json={"model": LLM_MODEL, "stream": False,
                                        "messages": [{"role": "user", "content": prompt}],
                                        "options": {"num_predict": max_tokens, "temperature": 0}},
                      timeout=args.timeout)
    r.raise_for_status()
    return r.json()


call("Say hi.", 1)                                   # warm-up: load the model, not measured
print(f"service read timeout is {LLM_TIMEOUT[1]} s; each line below is ONE call incl. up to {args.max_tokens} answer tokens\n")
print(f"{'k':>3} {'prompt tokens':>14} {'answer tokens':>14} {'total s':>9}  vs timeout")
for k in args.ks:
    d = call(build_prompt(question, chunks[-k:]), args.max_tokens)
    total = d.get("total_duration", 0) / 1e9
    flag = "OVER" if total > LLM_TIMEOUT[1] else ("close" if total > 0.7 * LLM_TIMEOUT[1] else "ok")
    print(f"{k:>3} {d.get('prompt_eval_count'):>14} {d.get('eval_count'):>14} {total:>9.1f}  {flag}")
