"""Validate labels and show how they land on different chunkings.  Run from the project root."""
import json
from pathlib import Path

from chunking import load_documents, build_chunks
from labels import evidence_chunk_ids, sentence_intact, validate_phrases


def report(cases, docs, size, overlap, compare_legacy, chunker="fixed"):
    chunks = build_chunks(docs, size, overlap, chunker)
    mean_len = sum(len(c['text']) for c in chunks) / len(chunks)
    print(f"\n=== {chunker} size={size} overlap={overlap} -> {len(chunks)} chunks, mean length {mean_len:.0f} ===")
    missing, split = [], []
    for case in cases:
        if not case["evidence"]:
            continue
        ids = evidence_chunk_ids(case, chunks)
        intact = sentence_intact(case, chunks)
        note = ""
        if not ids:
            missing.append(case["id"]); note = "   <-- core phrase in NO chunk"
        elif not intact:
            split.append(case["id"]); note = "   (full sentence split across chunks)"
        if compare_legacy and ids and set(ids) != set(case["legacy_chunks"]):
            note += f"   [legacy: {case['legacy_chunks']}]"
        print(f"{case['id']}: {ids}{note}")
    print(f"core phrase missing: {missing or 'none'} | full sentence not intact in any chunk: {split or 'none'}")


cases = json.loads(Path("eval_set.json").read_text(encoding="utf-8"))
docs = load_documents("data")
problems = validate_phrases(cases, docs)
if problems:
    raise SystemExit("LABEL PROBLEMS:\n" + "\n".join(problems))
print("labels valid: every phrase and sentence occurs exactly once in the raw documents")

report(cases, docs, 500, 100, compare_legacy=True)
report(cases, docs, 300, 100, compare_legacy=False)
report(cases, docs, 800, 100, compare_legacy=False)
report(cases, docs, 500, 100, compare_legacy=False, chunker="sentence")
report(cases, docs, 300, 100, compare_legacy=False, chunker="sentence")