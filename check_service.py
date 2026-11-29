"""Does the running service retrieve exactly what a saved evaluation run retrieved?

Usage (service running; no Ollama needed, /retrieve makes no LLM call):
    uvicorn service:app --port 8000
    python check_service.py
    python check_service.py --ref results/widepara_sent_hyb_t0_r1_base.json   # should FAIL on most questions
"""
import argparse
import json
from pathlib import Path

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="results/widepara_sent_hyb_t0_r1_rr20.json")
ap.add_argument("--url", default="http://localhost:8000")
args = ap.parse_args()

ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
health = requests.get(f"{args.url}/health", timeout=30).json()
print("service settings:", {k: health[k] for k in ("chunker", "retriever", "rerank_pool", "n_chunks")})
print("reference run:   ", {k: ref[k] for k in ("chunker", "retriever", "rerank_pool", "n_chunks")})

bad = []
for row in ref["rows"]:
    r = requests.post(f"{args.url}/retrieve", json={"question": row["question"], "k": ref["k"]}, timeout=60)
    r.raise_for_status()
    got = [s["id"] for s in r.json()["sources"]]
    if got != row["top_ids"]:
        bad.append((row["id"], row["top_ids"], got))

print(f"\n{len(ref['rows']) - len(bad)}/{len(ref['rows'])} questions match the reference top-{ref['k']} exactly (same ids, same order)")
for qid, want, got in bad[:10]:
    print(f"  {qid}: reference {want}\n       service   {got}")
