"""Run evaluate.py over a fixed grid of configurations, always on the reference chunker.

Every run uses --chunker sentence and is checked afterwards: the saved JSON must say
chunker=sentence and n_chunks=82, otherwise the script stops (a run on the wrong chunker
would silently give numbers that cannot be compared).

Usage (from the project root, Ollama running):
    python run_matrix.py --dry-run                 # print the commands only
    python run_matrix.py                           # 2 eval files x {base, rr10, rr20}, hybrid, temperature 0, 1 run
    python run_matrix.py --temperature default --runs 5 --configs base rr20    # sampling runs
Existing output files are skipped, so an interrupted grid can be restarted.
Rescore any result against its eval file with:
    python rescore.py results/<file>.json --eval eval_set_wide.json
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

EXPECTED_CHUNKS = 82
POOLS = {"base": 0, "rr10": 10, "rr20": 20}
SHORT = {"eval_set_wide.json": "wide", "eval_set_wide_para.json": "widepara"}

ap = argparse.ArgumentParser()
ap.add_argument("--evals", nargs="+", default=list(SHORT))
ap.add_argument("--configs", nargs="+", default=list(POOLS), choices=list(POOLS))
ap.add_argument("--retriever", default="hybrid", choices=["dense", "bm25", "hybrid"])
ap.add_argument("--temperature", default="0", help='a number, or "default" to keep Ollama\'s sampling')
ap.add_argument("--runs", default="1")
ap.add_argument("--outdir", default="results")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

rtag = {"dense": "dense", "bm25": "bm25", "hybrid": "hyb"}[args.retriever]
ttag = "tdef" if args.temperature == "default" else f"t{args.temperature}"
for ev in args.evals:
    tag = SHORT.get(ev, Path(ev).stem)
    for cfg in args.configs:
        out = Path(args.outdir) / f"{tag}_sent_{rtag}_{ttag}_r{args.runs}_{cfg}.json"
        cmd = [sys.executable, "evaluate.py", "--eval", ev, "--chunker", "sentence",
               "--retriever", args.retriever, "--runs", args.runs, "--out", str(out)]
        if args.temperature != "default":
            cmd += ["--temperature", args.temperature]
        cmd += ["--rerank-pool", str(POOLS[cfg])]      # always explicit: 0 must mean "off", never the default
        print("\n>>", " ".join(cmd))
        if args.dry_run:
            continue
        if out.exists():
            print("   exists, skipped")
            continue
        subprocess.run(cmd, check=True)
        d = json.loads(out.read_text(encoding="utf-8"))
        if d.get("chunker") != "sentence" or d.get("n_chunks") != EXPECTED_CHUNKS:
            raise SystemExit(f"STOP: {out} has chunker={d.get('chunker')} n_chunks={d.get('n_chunks')} "
                             f"(expected sentence / {EXPECTED_CHUNKS}). Do not compare this file.")
        print(f"   ok: {out} (sentence, {d['n_chunks']} chunks)")