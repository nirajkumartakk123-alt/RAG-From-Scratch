import re
from pathlib import Path

CHUNK_SIZE = 500
OVERLAP = 100

def load_documents(folder):
    docs = []
    for path in sorted(Path(folder).glob("*.txt")):
        text = path.read_text(encoding = "utf-8")
        docs.append({"source": path.name, "text": text})
    return docs

def chunk_text(text, chunk_size= CHUNK_SIZE, overlap = OVERLAP):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    step = chunk_size - overlap
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end>= len(text):
            break
        start += step
    return chunks

def split_sentences(text):
    """Split at '.', '!' or '?' followed by whitespace. (A wrong split only makes a sentence shorter.)"""
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def chunk_text_sentences(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Pack whole sentences into chunks of at most chunk_size characters.

    - Chunks are cut only at sentence ends.
    - Overlap = the last whole sentences of the previous chunk, as many as fit in `overlap` characters
      (often 0 or 1 sentence, because sentences are usually longer than 100 characters).
    - A single sentence longer than chunk_size cannot stay whole: it falls back to fixed-size cutting.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    pieces = []
    for s in split_sentences(text):
        if len(s) <= chunk_size:
            pieces.append(s)
        else:
            pieces.extend(chunk_text(s, chunk_size, overlap))
    chunks, cur, cur_len = [], [], 0
    for p in pieces:
        add = len(p) + (1 if cur else 0)
        if cur and cur_len + add > chunk_size:
            chunks.append(" ".join(cur))
            carry, carry_len = [], 0
            for q in reversed(cur):                      # carry back whole sentences that fit in `overlap`
                extra = len(q) + (1 if carry else 0)
                if carry_len + extra > overlap:
                    break
                carry.insert(0, q)
                carry_len += extra
            cur, cur_len = carry, carry_len
            add = len(p) + (1 if cur else 0)
            if cur and cur_len + add > chunk_size:       # carry + new sentence too long: drop the carry
                cur, cur_len, add = [], 0, len(p)
        cur.append(p)
        cur_len += add
    if cur:
        chunks.append(" ".join(cur))
    return chunks


CHUNKERS = {"fixed": chunk_text, "sentence": chunk_text_sentences}


def build_chunks(docs, chunk_size=CHUNK_SIZE, overlap=OVERLAP, chunker="fixed"):
    all_chunks = []
    for doc in docs:
        for i, piece in enumerate(CHUNKERS[chunker](doc["text"], chunk_size, overlap)):
            all_chunks.append({
                "id": f'{doc["source"]}::{i}',
                "source": doc["source"],
                "text": piece,
            })
    return all_chunks

if __name__ == '__main__':
    docs = load_documents("data")
    chunks = build_chunks(docs)
    print(len(docs), "docs ->", len(chunks), "chunks")
    for c in chunks[:3]:
        print(c["id"], len(c["text"]), repr(c["text"][:60]))