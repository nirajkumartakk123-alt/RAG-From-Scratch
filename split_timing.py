"""Where do the ~59 s of a k=10 /ask call go? Asks Ollama directly and prints ITS OWN timings.

Builds the same prompt /ask would build (service /retrieve + prompting.build_prompt), sends it to
Ollama with the same options (temperature 0, num_predict 200), and prints, from Ollama's reply:
load time, prompt tokens and seconds, generated tokens and seconds, tokens/s for each, done_reason.

Usage (service AND Ollama running, from the project root):
    python split_timing.py
    python split_timing.py --k 5
"""
import argparse
import time

import requests

from generation import OLLAMA_URL, LLM_MODEL
from prompting import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--max-tokens", type=int, default=200)
ap.add_argument("--question", default="Explain step by step how self-attention works in a transformer, "
                                      "what queries, keys and values are, and why it is useful. Be thorough.")
args = ap.parse_args()

t0 = time.perf_counter()
src = requests.post(f"{args.url}/retrieve", json={"question": args.question, "k": args.k}, timeout=60).json()["sources"]
t_ret = time.perf_counter() - t0
prompt = build_prompt(args.question, src)

t1 = time.perf_counter()
r = requests.post(OLLAMA_URL, json={"model": LLM_MODEL, "stream": False,
                                    "messages": [{"role": "user", "content": prompt}],
                                    "options": {"temperature": 0, "num_predict": args.max_tokens}}, timeout=300)
wall = time.perf_counter() - t1
r.raise_for_status()
d = r.json()
s = lambda key: d.get(key, 0) / 1e9
pe_n, ev_n = d.get("prompt_eval_count", 0), d.get("eval_count", 0)
print(f"k={args.k}  retrieve {t_ret:.1f} s   Ollama call {wall:.1f} s (limit in generation.py: read 60 s)")
print(f"  model load      {s('load_duration'):6.1f} s")
print(f"  prompt          {pe_n:5d} tokens  {s('prompt_eval_duration'):6.1f} s  = {pe_n / max(s('prompt_eval_duration'), 1e-9):5.1f} tokens/s")
print(f"  generated       {ev_n:5d} tokens  {s('eval_duration'):6.1f} s  = {ev_n / max(s('eval_duration'), 1e-9):5.1f} tokens/s")
print(f"  done_reason     {d.get('done_reason')!r}   (the cap was hit if this is 'length')")
print(f"  characters per generated token: {len(d['message']['content']) / max(ev_n, 1):.1f}")
