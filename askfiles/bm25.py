"""BM25 keyword index and retrieval, written from scratch."""

import math
from collections import Counter
from pathlib import Path

from .config import TOP_K
from .loader import build_chunks, load_documents
from .tokenizer import tokenize


class BM25Index:
    """Keyword search ranked with the BM25 formula.

    score(q, d) = sum over query terms t of
        idf(t) * f(t, d) * (k1 + 1) / (f(t, d) + k1 * (1 - b + b * len(d) / avg_len))
    """

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.term_counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = (sum(self.lengths) / len(chunks)) if chunks else 1.0
        self.avg_length = self.avg_length or 1.0

        doc_freq = Counter()
        for tc in self.term_counts:
            doc_freq.update(tc.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def search(self, query, k=TOP_K):
        """Return up to k (chunk, score) pairs, best first. Chunks with score 0 are dropped."""
        terms = set(tokenize(query))
        scored = []
        for i, counts in enumerate(self.term_counts):
            score = 0.0
            for term in terms:
                freq = counts.get(term)
                if not freq:
                    continue
                norm = freq + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
                score += self.idf[term] * freq * (self.k1 + 1) / norm
            if score > 0:
                scored.append((score, i))
        scored.sort(reverse=True)
        return [(self.chunks[i], score) for score, i in scored[:k]]


def load_index(folder):
    if not Path(folder).is_dir():
        raise SystemExit(f"Folder '{folder}' does not exist.")
    docs = load_documents(folder)
    if not docs:
        raise SystemExit(f"No readable .txt / .md / .pdf files found in '{folder}'.")
    return BM25Index(build_chunks(docs))
