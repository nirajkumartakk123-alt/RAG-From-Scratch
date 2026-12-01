"""How big can a prompt get, and does it fit in Ollama's context window?

Builds two REAL prompts with the project's own build_prompt:
  typical = k=3 chunks of median length + a short question
  worst   = k=20 (the largest the service allows) longest chunks + a 1000-character question (the largest allowed)
Sends each to Ollama asking for 1 generated token, and prints the exact prompt token count Ollama reports.
Heuristic truncation check: if the worst prompt has far fewer tokens than its length predicts, Ollama cut it.

    python measure_prompt.py            # Ollama running; takes up to a minute or two (cold start + 3k tokens)
"""
import argparse
import statistics

import requests

from chunking import load_documents, build_chunks, CHUNK_SIZE, OVERLAP
from generation import OLLAMA_URL, LLM_MODEL
from prompting import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--timeout", type=float, default=240)
args = ap.parse_args()

chunks = build_chunks(load_documents(args.data), CHUNK_SIZE, OVERLAP, "sentence")
by_len = sorted(chunks, key=lambda c: len(c["text"]))
median_chunks = by_len[len(by_len) // 2 - 1: len(by_len) // 2 + 2]
longest20 = by_len[-20:]
short_q = "What is an agent loop and who controls it?"
long_q = ("What is an agent loop and who controls it? " * 30)[:1000]

cases = [("typical (k=3)", median_chunks, short_q), ("worst (k=20, 1000-char question)", longest20, long_q)]

base = OLLAMA_URL.rsplit("/api/", 1)[0]
ratios = {}
for name, res, q in cases:
    prompt = build_prompt(q, res)
    r = requests.post(OLLAMA_URL, json={"model": LLM_MODEL, "stream": False,
                                        "messages": [{"role": "user", "content": prompt}],
                                        "options": {"num_predict": 1, "temperature": 0}},
                      timeout=args.timeout)
    r.raise_for_status()
    d = r.json()
    tokens = d.get("prompt_eval_count")
    ratios[name] = tokens / len(prompt) if tokens else None
    print(f"{name:<36} chars={len(prompt):>6}  prompt tokens={tokens}  chars/token={len(prompt) / tokens:.2f}"
          f"  total {d.get('total_duration', 0) / 1e9:.1f}s")

try:
    ps = requests.get(f"{base}/api/ps", timeout=10).json()
    for m in ps.get("models", []):
        print("loaded model:", m.get("name"), "| context_length:", m.get("context_length", "(not reported by this version)"))
except requests.RequestException as e:
    print("could not read /api/ps:", type(e).__name__)

t, w = ratios["typical (k=3)"], ratios["worst (k=20, 1000-char question)"]
expected = t * len(build_prompt(long_q, longest20))
actual = w * len(build_prompt(long_q, longest20))
print(f"\nworst prompt: expected about {expected:.0f} tokens from the typical ratio, Ollama counted {actual:.0f}")
print("WARNING: far fewer tokens than expected, the prompt was probably truncated" if actual < 0.85 * expected
      else "no sign of truncation (heuristic, not proof)")
