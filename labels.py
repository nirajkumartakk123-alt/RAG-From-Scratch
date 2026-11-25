"""Content-based evidence labels (survive any re-chunking: they point at TEXT, not chunk positions).

Each evidence item has two strings:
  phrase   - short core clause (<= ~85 chars). A chunk containing it counts as evidence.
             Used for rank / hit@k / MRR, so those measure RETRIEVAL, not boundary luck.
  sentence - the full answer-bearing text. Used only as a CHUNKING diagnostic:
             does at least one chunk contain it intact?
"""
import re

MAX_PHRASE = 100   # keep cores <= overlap so a boundary alone cannot destroy them


def norm(s):
    """Collapse all whitespace runs to one space (chunks can contain newlines)."""
    return re.sub(r"\s+", " ", s).strip()


def _ids(case, chunks, field):
    hits = []
    for c in chunks:
        text = norm(c["text"])
        if any(c["source"] == ev["source"] and norm(ev[field]) in text for ev in case["evidence"]):
            hits.append(c["id"])
    return hits


def evidence_chunk_ids(case, chunks):
    """Ids of chunks containing a core phrase (used for ranking)."""
    return _ids(case, chunks, "phrase")


def sentence_intact(case, chunks):
    """True if some chunk contains a full evidence sentence (chunking diagnostic, not a score)."""
    return bool(_ids(case, chunks, "sentence"))


def validate_phrases(cases, docs):
    """Check labels against the RAW documents (independent of any chunking)."""
    raw = {d["source"]: norm(d["text"]) for d in docs}
    problems = []
    for case in cases:
        for ev in case["evidence"]:
            if ev["source"] not in raw:
                problems.append(f"{case['id']}: unknown source {ev['source']!r}")
                continue
            if norm(ev["phrase"]) not in norm(ev["sentence"]):
                problems.append(f"{case['id']}: phrase is not inside its sentence: {ev['phrase'][:50]!r}")
            if len(norm(ev["phrase"])) > MAX_PHRASE:
                problems.append(f"{case['id']}: phrase longer than {MAX_PHRASE} chars (can be split by a boundary)")
            for field in ("phrase", "sentence"):
                n = raw[ev["source"]].count(norm(ev[field]))
                if n != 1:
                    problems.append(f"{case['id']}: {field} occurs {n}x in {ev['source']}: {ev[field][:60]!r}")
    return problems