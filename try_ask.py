"""Call the running service once and print what a client really gets.

Usage (service running):
    python try_ask.py                          # POST /ask
    python try_ask.py --endpoint retrieve      # POST /retrieve (no LLM)
    python try_ask.py --timeout 20 --question "What is an agent loop?"
"""
import argparse
import time

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--endpoint", choices=["ask", "retrieve"], default="ask")
ap.add_argument("--question", default="What is an agent loop and who controls it?")
ap.add_argument("--url", default="http://localhost:8000")
ap.add_argument("--timeout", type=float, default=400, help="client-side wait in seconds")
args = ap.parse_args()

body = {"question": args.question, "k": 3}
if args.endpoint == "ask":
    body["temperature"] = 0

t0 = time.perf_counter()
try:
    r = requests.post(f"{args.url}/{args.endpoint}", json=body, timeout=args.timeout)
except requests.RequestException as e:
    print(f"CLIENT ERROR after {time.perf_counter() - t0:.1f}s: {type(e).__name__}: {e}")
    raise SystemExit(1)

print(f"POST /{args.endpoint} -> HTTP {r.status_code} after {time.perf_counter() - t0:.1f}s")
print("content-type:", r.headers.get("content-type"))
print("body (first 400 chars):", r.text[:400])
