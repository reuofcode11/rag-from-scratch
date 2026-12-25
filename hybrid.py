"""Hybrid search: combine keyword ranking (BM25) with meaning ranking (embeddings)."""

from config import RRF_K, TOP_K


class HybridIndex:
    """Merges the rankings of several indexes with Reciprocal Rank Fusion (RRF).

    Each index gives a chunk 1 / (RRF_K + rank) points. RRF uses only the ranks,
    because BM25 scores and cosine similarities are on different scales.
    """

    def __init__(self, indexes, rrf_k=RRF_K):
        self.indexes = indexes
        self.rrf_k = rrf_k

    def search(self, query, k=TOP_K):
        """Return up to k (chunk, fused_score) pairs, best first."""
        scores, chunks = {}, {}
        for index in self.indexes:
            # Fuse the full rankings, not only the top k of each.
            for rank, (chunk, _) in enumerate(index.search(query, len(index.chunks)), start=1):
                key = (chunk.source, chunk.position)
                chunks[key] = chunk
                scores[key] = scores.get(key, 0.0) + 1 / (self.rrf_k + rank)
        best = sorted(scores, key=lambda key: (-scores[key], key))
        return [(chunks[key], scores[key]) for key in best[:k]]
