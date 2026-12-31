"""Search by meaning: every text becomes a vector, and similar meanings give similar vectors."""

import math
import re

from .config import EMBEDDING_MODEL, SENTENCE_WEIGHT, TOP_K

SENTENCE_END = re.compile(r"(?<=[.!?؟])\s+")


def load_embedder(model_name=EMBEDDING_MODEL):
    """Return a function that turns a list of texts into a list of vectors."""
    try:
        from fastembed import TextEmbedding
    except ImportError:
        raise SystemExit("Semantic search needs 'fastembed': pip install fastembed") from None
    model = TextEmbedding(model_name)
    return lambda texts: [vector.tolist() for vector in model.embed(texts)]


def normalize(vector):
    """Scale a vector to length 1, so that a dot product equals cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


class SemanticIndex:
    """Ranks chunks by the cosine similarity between their vector and the query vector.

    Unlike BM25 it always returns results, even for an unrelated question.
    """

    def __init__(self, chunks, embed):
        self.chunks = chunks
        self.embed = embed
        self.vectors = [normalize(v) for v in embed([c.text for c in chunks])] if chunks else []

    def search(self, query, k=TOP_K):
        """Return up to k (chunk, similarity) pairs, best first."""
        if not self.chunks:
            return []
        query_vector = normalize(self.embed([query])[0])
        scored = [
            (sum(a * b for a, b in zip(query_vector, vector)), i)
            for i, vector in enumerate(self.vectors)
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [(self.chunks[i], score) for score, i in scored[:k]]


def split_sentences(text):
    return [s for s in SENTENCE_END.split(text) if s.strip()]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class SentenceSemanticIndex(SemanticIndex):
    """Scores a chunk by its whole text AND its best sentence.

    One vector for a chunk that covers several topics can hide the one sentence
    that answers the question. A sentence alone loses its context. This mixes both.
    """

    def __init__(self, chunks, embed, sentence_weight=SENTENCE_WEIGHT):
        super().__init__(chunks, embed)
        self.sentence_weight = sentence_weight
        self.sentence_vectors = [
            [normalize(v) for v in embed(split_sentences(c.text))] for c in chunks
        ]

    def search(self, query, k=TOP_K):
        if not self.chunks:
            return []
        query_vector = normalize(self.embed([query])[0])
        w = self.sentence_weight
        scored = [
            ((1 - w) * dot(query_vector, whole) + w * max(dot(query_vector, s) for s in parts), i)
            for i, (whole, parts) in enumerate(zip(self.vectors, self.sentence_vectors))
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [(self.chunks[i], score) for score, i in scored[:k]]
