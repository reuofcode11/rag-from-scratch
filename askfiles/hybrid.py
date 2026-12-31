"""Hybrid search: combine keyword ranking (BM25) with meaning ranking (embeddings)."""

from .config import RRF_K, TOP_K
from .tokenizer import tokenize


class HybridIndex:
    """Merges the rankings of several indexes with Reciprocal Rank Fusion (RRF).

    Each index gives a chunk 1 / (RRF_K + rank) points. RRF uses only the ranks,
    because BM25 scores and cosine similarities are on different scales.
    """

    def __init__(self, indexes, rrf_k=RRF_K):
        self.indexes = indexes
        self.embed = next((i.embed for i in indexes if hasattr(i, "embed")), None)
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


class AbstainHybridIndex:
    """Rank fusion in which BM25 only has a say when it has evidence.

    * A chunk that shares no word with the question is not punished: BM25
      abstains, and the chunk's semantic rank is used in its place. This matters
      when the question and the passage are in different languages.
    * BM25's weight is the share of the question's words found in its best chunk.
    """

    def __init__(self, keyword_index, semantic_index, rrf_k=RRF_K):
        self.keyword = keyword_index
        self.semantic = semantic_index
        self.embed = getattr(semantic_index, "embed", None)
        self.chunks = semantic_index.chunks
        self.rrf_k = rrf_k

    def search(self, query, k=TOP_K):
        """Return up to k (chunk, fused_score) pairs, best first."""
        keyword_results = self.keyword.search(query, len(self.chunks))
        keyword_ranks = {(c.source, c.position): r for r, (c, _) in enumerate(keyword_results, 1)}

        weight = 0.0
        if keyword_results:
            words = set(tokenize(query))
            weight = len(words & set(tokenize(keyword_results[0][0].text))) / len(words)

        fused = []
        for rank, (chunk, _) in enumerate(self.semantic.search(query, len(self.chunks)), 1):
            key = (chunk.source, chunk.position)
            keyword_rank = keyword_ranks.get(key, rank)  # abstain: reuse the semantic rank
            score = 1 / (self.rrf_k + rank) + weight / (self.rrf_k + keyword_rank)
            fused.append((score, key, chunk))
        fused.sort(key=lambda item: (-item[0], item[1]))
        return [(chunk, score) for score, _, chunk in fused[:k]]
