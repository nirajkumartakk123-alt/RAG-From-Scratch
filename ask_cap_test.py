"""One real /ask call to see how the answer-length cap behaves.

Usage (service AND Ollama running, from the project root):
    python ask_cap_test.py
    python ask_cap_test.py --k 3 --question "What is an agent loop and who controls it?"

Prints: HTTP status, seconds, answer length in characters, whether the answer ends like a
finished sentence, and the start and end of the answer. Nothing is saved.
"""
import argparse
import time

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--temperature", type=float, default=0)
ap.add_argument("--question", default="Explain step by step how self-attention works in a transformer, "
                                      "what queries, keys and values are, and why it is useful. Be thorough.")
args = ap.parse_args()

t0 = time.perf_counter()
r = requests.post(f"{args.url}/ask", json={"question": args.question, "k": args.k,
                                           "temperature": args.temperature}, timeout=120)
secs = time.perf_counter() - t0
print(f"status {r.status_code}, {secs:.1f} s, k={args.k}")
if r.status_code != 200:
    print("body:", r.text[:300])
    raise SystemExit(1)
ans = r.json()["answer"]
print(f"answer: {len(ans)} characters, about {len(ans) / 5.5:.0f} to {len(ans) / 4:.0f} tokens (rough)")
print("last character is . ! ? ) or a quote:", ans.rstrip()[-1:] in ".!?)\"'", "(weak: a cut can land after one; compare the length with the cap)")
print("START:", repr(ans[:150]))
print("END:  ", repr(ans[-150:]))