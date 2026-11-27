"""Score the RAG pipeline against eval_set.json.

Usage (from the project root):
    python evaluate.py                       # retrieval + generation, 3 runs per question
    python evaluate.py --no-llm              # retrieval only (no Ollama needed)
    python evaluate.py --runs 5 --out results/baseline.json
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from chunking import load_documents, CHUNK_SIZE, OVERLAP
from labels import evidence_chunk_ids, sentence_intact, validate_phrases
from retrieval import build_index, build_bm25, retrieve_mode
import prompting
from prompting import build_prompt
from generation import ask_llm
from rerank import load_reranker, rerank_pool, DEFAULT_RERANKER

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=3, help="LLM calls per question (sampling is on)")
ap.add_argument("--k", type=int, default=3, help="chunks placed in the prompt")
ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help="characters per chunk")
ap.add_argument("--chunker", choices=["fixed", "sentence"], default="fixed", help="how documents are cut into chunks")
ap.add_argument("--overlap", type=int, default=OVERLAP, help="characters shared by neighbouring chunks")
ap.add_argument("--retriever", choices=["dense", "bm25", "hybrid"], default="dense", help="how chunks are ranked")
ap.add_argument("--eval", default="eval_set.json", help="which question file to score")
ap.add_argument("--temperature", type=float, default=None, help="sampling temperature; omit for Ollama default")
ap.add_argument("--rules-file", default=None, help="text file that replaces SYSTEM_RULES (prompt experiments)")
ap.add_argument("--rerank-pool", type=int, default=0, help="rerank the top N first-stage chunks with a cross-encoder; 0 = off")
ap.add_argument("--reranker-model", default=DEFAULT_RERANKER, help="cross-encoder used when --rerank-pool > 0")
ap.add_argument("--no-llm", action="store_true")
ap.add_argument("--out", default=None, help="save full results as JSON, e.g. results/baseline.json")
args = ap.parse_args()


def is_refusal(text):
    t = text.lower().replace("\u2019", "'")
    return "don't know" in t or "do not know" in t


if args.rules_file:
    prompting.SYSTEM_RULES = Path(args.rules_file).read_text(encoding="utf-8").strip()
    print(f"[rules overridden from {args.rules_file}]")
print(f"temperature: {args.temperature if args.temperature is not None else 'Ollama default'}")
cases = json.loads(Path(args.eval).read_text(encoding="utf-8"))
model, chunks, vectors = build_index(chunk_size=args.chunk_size, overlap=args.overlap, chunker=args.chunker)
bm25 = build_bm25(chunks)
reranker = load_reranker(args.reranker_model) if args.rerank_pool else None
if reranker:
    print(f"rerank: top {args.rerank_pool} candidates re-scored by {args.reranker_model}")
print(f"chunking: {args.chunker} size={args.chunk_size} overlap={args.overlap} -> {len(chunks)} chunks, retriever={args.retriever}, mean length {statistics.mean(len(c['text']) for c in chunks):.0f} chars, k={args.k}")

problems = validate_phrases(cases, load_documents("data"))
if problems:
    raise SystemExit("eval_set.json label problems:\n" + "\n".join(problems))

rows = []
for case in cases:
    # Rank ALL chunks so we can see where the evidence sits, not just whether it is in the top k.
    ranked = retrieve_mode(args.retriever, case["question"], model, chunks, vectors, bm25, k=len(chunks))
    if reranker:
        ranked = rerank_pool(reranker, case["question"], ranked, args.rerank_pool)
    ids = [r["id"] for r in ranked]
    row = {"id": case["id"], "type": case["type"], "question": case["question"],
           "top_ids": ids[:args.k],
           "context_chars": sum(len(r["text"]) for r in ranked[:args.k])}

    if case["evidence"]:
        # Evidence = any chunk containing a labelled phrase (labels survive re-chunking).
        ev_ids = evidence_chunk_ids(case, chunks)
        row["evidence_ids"] = ev_ids
        row["sentence_intact"] = sentence_intact(case, chunks)
        if ev_ids:
            # Rank of the best-placed evidence chunk among all chunks.
            row["best_rank"] = min(ids.index(e) + 1 for e in ev_ids)
            row["hit"] = row["best_rank"] <= args.k
        else:
            # No chunk contains even the core phrase (should not happen while cores <= overlap).
            row["best_rank"] = None
            row["hit"] = False
            row["evidence_broken"] = True

    if not args.no_llm:
        prompt = build_prompt(case["question"], ranked[:args.k])
        kws = [w.lower() for w in case["answer_keywords"]]
        runs = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            text = ask_llm(prompt, temperature=args.temperature)
            runs.append({
                "answer": text,
                "seconds": round(time.perf_counter() - t0, 2),
                "refused": is_refusal(text),
                "has_keyword": (all if case.get("require_all") else any)(w in text.lower() for w in kws),
            })
        row["runs"] = runs
    rows.append(row)

# ---------- per-question table ----------
print(f"\n{'id':<5}{'type':<13}{'best rank':<11}{'hit@'+str(args.k):<8}", end="")
print("" if args.no_llm else f"{'refused':<10}{'correct':<9}")
for r in rows:
    rank = r.get("best_rank", "-")
    rank = "BROKEN" if r.get("evidence_broken") else rank
    hit = {True: "yes", False: "NO"}.get(r.get("hit"), "-")
    line = f"{r['id']:<5}{r['type']:<13}{str(rank):<11}{hit:<8}"
    if "runs" in r:
        n = len(r["runs"])
        refused = sum(o["refused"] for o in r["runs"])
        if r["type"] == "answerable":
            correct = sum((not o["refused"]) and o["has_keyword"] for o in r["runs"])
        else:
            correct = refused  # for unanswerable questions, refusing is correct
        line += f"{refused}/{n:<8}{correct}/{n:<7}"
    print(line)

# ---------- summary ----------
ans = [r for r in rows if r["type"] == "answerable"]
print("\n== RETRIEVAL (answerable questions) ==")
print(f"  hit@{args.k}: {sum(r['hit'] for r in ans)}/{len(ans)}")
broken = [r["id"] for r in ans if r.get("evidence_broken")]
if broken:
    print(f"  core evidence in no chunk (counted as miss, MRR contribution 0): {broken}")
split = [r["id"] for r in ans if r.get("sentence_intact") is False]
print(f"  full evidence sentence split across chunks (diagnostic): {split or 'none'}")
print(f"  MRR: {statistics.mean(1 / r['best_rank'] if r['best_rank'] else 0 for r in ans):.3f}")
print(f"  median characters of retrieved text in the prompt: {statistics.median(r['context_chars'] for r in rows):.0f}")

if not args.no_llm:
    a_runs = [o for r in ans for o in r["runs"]]
    u_runs = [o for r in rows if r["type"] == "unanswerable" for o in r["runs"]]
    print("\n== GENERATION ==")
    print(f"  false refusal rate (answerable):        {statistics.mean(o['refused'] for o in a_runs):.0%}  ({len(a_runs)} runs)")
    print(f"  correct answer rate (answerable):       {statistics.mean((not o['refused']) and o['has_keyword'] for o in a_runs):.0%}")
    print(f"  correct refusal rate (unanswerable):    {statistics.mean(o['refused'] for o in u_runs):.0%}  ({len(u_runs)} runs)")
    miss = [o for r in ans if not r["hit"] for o in r["runs"]]
    hit_ = [o for r in ans if r["hit"] for o in r["runs"]]
    print(f"  refused when evidence NOT in prompt:    {sum(o['refused'] for o in miss)}/{len(miss)}")
    print(f"  refused when evidence IN prompt:        {sum(o['refused'] for o in hit_)}/{len(hit_)}   <- the real false refusals")
    print(f"  median seconds per LLM call:            {statistics.median(o['seconds'] for r in rows for o in r['runs']):.1f}")
    leaks = [(r["id"], o["answer"][:200]) for r in rows if r["type"] == "unanswerable"
             for o in r["runs"] if not o["refused"]]
    if leaks:
        print("\n  Unanswerable questions that did NOT refuse (read these, possible hallucinations):")
        for qid, text in leaks:
            print(f"   {qid}: {text!r}")

if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"k": args.k, "runs": args.runs, "chunker": args.chunker, "retriever": args.retriever, "rerank_pool": args.rerank_pool, "reranker_model": args.reranker_model if args.rerank_pool else None, "temperature": args.temperature, "rules_file": args.rules_file, "chunk_size": args.chunk_size, "overlap": args.overlap, "n_chunks": len(chunks), "rows": rows}, indent=2), encoding="utf-8")
    print("\nsaved", args.out)