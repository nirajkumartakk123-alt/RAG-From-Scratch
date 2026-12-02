"""Why did the same prompts take 21.5 s once and 1.0 s the next time?

Like measure_k.py (k longest chunks, temperature 0, up to --max-tokens answer tokens), but it prints Ollama's own
timing breakdown and sends every prompt twice:
  fresh  = a random nonce line is put at the very START of the prompt, so no earlier prompt can share a prefix with it
  repeat = the identical prompt sent again right after
If 'repeat' is much faster than 'fresh', something is reusing earlier work (cache). If both are fast or both are
slow, the speed is a property of the machine at that moment.

    python measure_k_detail.py                 # Ollama running
    python measure_k_detail.py --ks 3 10 --rounds 3
Run `ollama ps` in another terminal right after it and note the PROCESSOR column (e.g. 100% GPU or 100% CPU).
"""
import argparse
import uuid

import requests

from chunking import load_documents, build_chunks, CHUNK_SIZE, OVERLAP
from generation import OLLAMA_URL, LLM_MODEL
from prompting import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--ks", type=int, nargs="+", default=[3, 5, 10])
ap.add_argument("--rounds", type=int, default=2, help="fresh+repeat pairs per k")
ap.add_argument("--max-tokens", type=int, default=120)
ap.add_argument("--timeout", type=float, default=300)
args = ap.parse_args()

chunks = sorted(build_chunks(load_documents(args.data), CHUNK_SIZE, OVERLAP, "sentence"), key=lambda c: len(c["text"]))
question = "What is an agent loop and who controls it?"


def call(prompt):
    r = requests.post(OLLAMA_URL, json={"model": LLM_MODEL, "stream": False,
                                        "messages": [{"role": "user", "content": prompt}],
                                        "options": {"num_predict": args.max_tokens, "temperature": 0}},
                      timeout=args.timeout)
    r.raise_for_status()
    return r.json()


def line(label, k, d):
    s = lambda key: d.get(key, 0) / 1e9
    p_tok, p_s = d.get("prompt_eval_count") or 0, s("prompt_eval_duration")
    rate = f"{p_tok / p_s:>7.0f}" if p_s > 0 else "    n/a"
    print(f"{k:>3} {label:<7}{p_tok:>8}{p_s:>9.2f}{rate:>10}{d.get('eval_count'):>8}{s('eval_duration'):>8.2f}{s('load_duration'):>7.2f}{s('total_duration'):>8.2f}")


call("Say hi.")                                       # warm-up (model load), not printed
print(f"{'k':>3} {'prompt':<7}{'p.tok':>8}{'p.sec':>9}{'p.tok/s':>10}{'a.tok':>8}{'a.sec':>8}{'load':>7}{'total':>8}")
for k in args.ks:
    for _ in range(args.rounds):
        prompt = f"[run {uuid.uuid4().hex}]\n" + build_prompt(question, chunks[-k:])
        line("fresh", k, call(prompt))
        line("repeat", k, call(prompt))
