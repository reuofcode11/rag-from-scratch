"""Re-ranking: a second, slower model re-orders the best chunks of a first search.

An embedding model turns the question and each chunk into vectors separately.
A cross-encoder reads the question and one chunk together, which is more accurate
but too slow to run on every chunk, so it only sees the first stage's candidates.
"""

from .config import RERANK_CANDIDATES, RERANK_MIN_SCORE, RERANK_MODEL, TOP_K


def load_reranker(model_name=RERANK_MODEL):
    """Return a function that scores how well each text answers a query."""
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder
    except ImportError:
        raise SystemExit("Re-ranking needs 'fastembed': pip install fastembed") from None
    model = TextCrossEncoder(model_name=model_name)
    return lambda query, texts: list(model.rerank(query, texts))


class RerankIndex:
    """Takes candidates from another index and orders them by the re-ranker's score."""

    def __init__(self, first_stage, score, candidates=RERANK_CANDIDATES):
        self.first_stage = first_stage
        self.embed = getattr(first_stage, "embed", None)
        self.score = score
        self.candidates = candidates
        self.chunks = first_stage.chunks

    def search(self, query, k=TOP_K):
        """Return up to k (chunk, model_score) pairs, best first."""
        found = [chunk for chunk, _ in self.first_stage.search(query, max(k, self.candidates))]
        if not found:
            return []
        scored = zip(found, self.score(query, [chunk.text for chunk in found]))
        # sorted() is stable: equal scores keep the first stage's order.
        return sorted(scored, key=lambda pair: -pair[1])[:k]

    def has_evidence(self, hits):
        """Return True if the best hit scores high enough to answer from.

        Kept out of search() so that the published benchmark rankings don't change.
        """
        return bool(hits) and bool(hits[0][1] >= RERANK_MIN_SCORE)
