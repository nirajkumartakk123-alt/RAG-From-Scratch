import numpy as np
from sentence_transformers import SentenceTransformer
from chunking import load_documents, build_chunks, CHUNK_SIZE, OVERLAP
from embedding import MODEL_NAME, embed_texts
from bm25 import BM25

def build_index(folder = "data", chunk_size = CHUNK_SIZE, overlap = OVERLAP, chunker = "fixed"):
    chunks = build_chunks(load_documents(folder), chunk_size, overlap, chunker)
    model = SentenceTransformer(MODEL_NAME)
    vectors = embed_texts(model, [c["text"] for c in chunks])
    return model, chunks, vectors

def retrieve(query, model, chunks, vectors, k = 3):
    q_vec = embed_texts(model, [query])[0]
    scores = vectors @ q_vec
    top_idx = np.argsort(scores)[::-1][:k]
    return [
        {"id": chunks[i]["id"], "score": float(scores[i]), "text":chunks[i]["text"]}
        for i in top_idx
    ]

# ---------- lexical and hybrid retrieval ----------

def build_bm25(chunks):
    return BM25([c["text"] for c in chunks])

def rrf_fuse(rankings, k_rrf = 60):
    """Reciprocal Rank Fusion.

    rankings: list of lists of chunk indices, each ordered best -> worst.
    A chunk earns 1 / (k_rrf + rank) from every list it appears in (rank starts at 1).
    Returns (indices sorted best -> worst, fused score per index).
    """
    fused = {}
    for ranking in rankings:
        for pos, idx in enumerate(ranking, start = 1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k_rrf + pos)
    order = sorted(fused, key = lambda i: (-fused[i], i))   # ties -> lower chunk index first
    return order, fused

def retrieve_mode(mode, query, model, chunks, vectors, bm25, k = 3, k_rrf = 60):
    """mode: 'dense' | 'bm25' | 'hybrid'. Same output format as retrieve()."""
    if mode == "dense":
        return retrieve(query, model, chunks, vectors, k = k)
    bm25_scores = bm25.scores(query)
    bm25_order = list(np.argsort(-bm25_scores, kind = "stable"))      # stable: ties keep chunk order
    if mode == "bm25":
        order, score = bm25_order, {i: float(bm25_scores[i]) for i in range(len(chunks))}
    elif mode == "hybrid":
        dense_scores = vectors @ embed_texts(model, [query])[0]
        dense_order = list(np.argsort(-dense_scores, kind = "stable"))
        order, score = rrf_fuse([dense_order, bm25_order], k_rrf)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return [{"id": chunks[i]["id"], "score": float(score[i]), "text": chunks[i]["text"]} for i in order[:k]]

if __name__ == "__main__":
    model, chunks, vectors = build_index()
    print(len(chunks), "chunks, vectors shape:", vectors.shape)

    queries = [
    # --- ANSWERABLE (expected source file in comment) ---
    "What are queries, keys, and values in self-attention?",            # transformers
    "What is BM25 and how does sparse retrieval differ from dense?",    # rag
    "What is an agent loop and who controls it?",                       # agents
    "How is cosine similarity calculated?",                             # embeddings
    "What does a reranker do?",                                         # rag (primary), embeddings mentions it briefly

    # --- UNANSWERABLE ---
    "Who won the 2022 FIFA World Cup?",                                 # off-topic
    "How does LoRA fine-tuning work?",                                  # near-miss: fine-tuning is mentioned, LoRA is not
    "What is the per-token price of the GPT-4 API?",                    # AI-adjacent, not in any file
    "as in the of and to",
    "Transformers attention keys values"
]
    for q in queries:
        print("\nQuery:", q)
        for r in retrieve(q, model, chunks, vectors, k = 3):
            print(f' {r["score"]:.3f}  {r["id"]}  {r["text"][:70]!r}')