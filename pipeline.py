"""One retrieval pipeline shared by evaluate.py and the service.

Reference configuration (the numbers every comparison is measured against):
sentence chunks 500/100, hybrid first stage, cross-encoder rerank of the top 20, k=3.

Only the embedding step is cached. Chunking and BM25 take milliseconds, so they are rebuilt
on every start. The cache file is named after a fingerprint of the chunk TEXTS plus the
embedding model name, so any change to data, chunker, sizes, chunking code or model gives a
new fingerprint and therefore a cache miss. A stale cache cannot be loaded by accident.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from bm25 import BM25
from chunking import load_documents, build_chunks, CHUNK_SIZE, OVERLAP
from embedding import MODEL_NAME, embed_texts
from rerank import load_reranker, rerank_pool, DEFAULT_RERANKER
from retrieval import retrieve_mode

DATA_DIR = "data"
CACHE_DIR = ".cache"
CHUNKER = "sentence"
RETRIEVER = "hybrid"
RERANK_POOL = 20
K = 3


def fingerprint(chunks, model_name):
    """Hash of everything the vectors depend on: the model and the exact chunk texts (in order)."""
    payload = json.dumps({"model": model_name, "texts": [c["text"] for c in chunks]}, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def load_or_embed(model, chunks, model_name, cache_dir):
    """Return (vectors, fp, from_cache). Writes the cache atomically (temp file, then rename)."""
    fp = fingerprint(chunks, model_name)
    path = Path(cache_dir) / f"vectors_{fp}.npy"
    if path.exists():
        try:
            vectors = np.load(path)
            if vectors.shape[0] == len(chunks):
                return vectors, fp, True
        except (OSError, ValueError):
            pass                                   # unreadable or truncated file: fall through and recompute
    vectors = embed_texts(model, [c["text"] for c in chunks])
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")   # unique per process: two writers never share a temp file
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as f:                 # open by handle so numpy does not append ".npy"
            np.save(f, vectors)
        os.replace(tmp, path)
    except OSError as e:                           # unwritable folder, a FILE where the folder should be, disk full
        try:
            tmp.unlink(missing_ok=True)            # best effort: do not leave a half-written temp file behind
        except OSError:
            pass                                   # cleanup must never hide the real error below
        raise RuntimeError(f"cannot write the vector cache to {str(Path(cache_dir).resolve())!r} ({type(e).__name__}: {e}). "
                           f"Make that folder writable, or remove it if it is a file. "
                           f"Reading an existing cache needs no write access; only a cache miss writes.") from e
    return vectors, fp, False


class Pipeline:
    def __init__(self, folder=DATA_DIR, chunker=CHUNKER, chunk_size=CHUNK_SIZE, overlap=OVERLAP,
                 retriever=RETRIEVER, rerank_pool=RERANK_POOL, reranker_model=DEFAULT_RERANKER,
                 cache_dir=CACHE_DIR):
        self.chunker, self.chunk_size, self.overlap = chunker, chunk_size, overlap
        self.retriever, self.pool, self.reranker_model = retriever, rerank_pool, reranker_model
        self.chunks = build_chunks(load_documents(folder), chunk_size, overlap, chunker)
        if not self.chunks:
            raise ValueError(f"no chunks built from {folder!r} (folder missing, empty, or without .txt files); "
                             f"current directory: {os.getcwd()!r}")
        self.model = SentenceTransformer(MODEL_NAME)
        self.vectors, self.fingerprint, self.from_cache = load_or_embed(self.model, self.chunks, MODEL_NAME, cache_dir)
        self.bm25 = BM25([c["text"] for c in self.chunks])
        self.reranker = load_reranker(reranker_model) if rerank_pool else None

    def rank(self, question):
        """ALL chunks, best first. The first `pool` entries are reordered by the cross-encoder."""
        ranked = retrieve_mode(self.retriever, question, self.model, self.chunks, self.vectors,
                               self.bm25, k=len(self.chunks))
        if self.reranker:
            ranked = rerank_pool(self.reranker, question, ranked, self.pool)
        return ranked

    def retrieve(self, question, k=K):
        return self.rank(question)[:k]

    def settings(self):
        return {"chunker": self.chunker, "chunk_size": self.chunk_size, "overlap": self.overlap,
                "retriever": self.retriever, "rerank_pool": self.pool,
                "reranker_model": self.reranker_model if self.pool else None,
                "embedding_model": MODEL_NAME, "n_chunks": len(self.chunks),
                "fingerprint": self.fingerprint, "vectors_from_cache": self.from_cache}