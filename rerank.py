"""Cross-encoder reranking of a first-stage candidate list.

The cross-encoder reads (question, chunk) together and gives a raw relevance score.
Scores are only comparable WITHIN one question, so we use them to sort, never as a threshold.
"""
from sentence_transformers import CrossEncoder

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-12-v2"


def load_reranker(name=DEFAULT_RERANKER):
    return CrossEncoder(name)


def rerank_pool(reranker, query, ranked, pool):
    """Reorder the first `pool` entries of `ranked` by cross-encoder score.

    ranked: list of {"id", "score", "text"} dicts, best -> worst (first-stage order).
    Returns a list of the SAME length: reordered pool first, then the untouched rest.
    Each reordered entry gets an extra "rerank_score" key; "score" is left as the first-stage score.
    """
    head, tail = ranked[:pool], ranked[pool:]
    scores = reranker.predict([(query, r["text"]) for r in head])
    order = sorted(range(len(head)), key=lambda i: -scores[i])   # ties keep first-stage order
    return [{**head[i], "rerank_score": float(scores[i])} for i in order] + tail