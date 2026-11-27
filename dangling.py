"""List chunks whose FIRST sentence opens with a referring word (The term, This, It, ...).
Such a chunk may point at something that lives only in the previous chunk.
Chunks that are labelled evidence for a question in the eval file are marked with EVIDENCE.

Usage: python dangling.py [--eval eval_set_para.json] [--chunker sentence] [--chunk-size 500] [--overlap 100]
No embeddings, no Ollama.
"""
import argparse, json, re
from pathlib import Path
from chunking import load_documents, build_chunks, split_sentences, CHUNK_SIZE, OVERLAP
from labels import evidence_chunk_ids

ap = argparse.ArgumentParser()
ap.add_argument("--eval", default="eval_set.json")
ap.add_argument("--chunker", choices=["fixed", "sentence"], default="sentence")
ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
ap.add_argument("--overlap", type=int, default=OVERLAP)
args = ap.parse_args()

REFERRING = re.compile(r"^(the term|the above|the latter|the former|this|that|these|those|such|it|its|they|their|he|she|however|therefore|also)\b", re.I)

chunks = build_chunks(load_documents("data"), args.chunk_size, args.overlap, args.chunker)
cases = json.loads(Path(args.eval).read_text(encoding="utf-8"))
ev = {}
for case in cases:
    if case["evidence"]:
        for cid in evidence_chunk_ids(case, chunks):
            ev.setdefault(cid, []).append(case["id"])

flagged = []
for c in chunks:
    sents = split_sentences(c["text"])
    if sents and REFERRING.match(sents[0]):
        flagged.append(c)

print(f"{len(flagged)} of {len(chunks)} chunks open with a referring word\n")
for c in flagged:
    tag = f"  EVIDENCE for {','.join(ev[c['id']])}" if c["id"] in ev else ""
    print(f"{c['id']:<20}{c['text'][:70]!r}{tag}")
n_ev = sum(1 for c in flagged if c["id"] in ev)
print(f"\n{n_ev} of the {len(ev)} labelled evidence chunks are in this list")