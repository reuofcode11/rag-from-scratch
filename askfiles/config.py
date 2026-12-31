"""Settings shared by the whole project."""

CHUNK_WORDS = 80
CHUNK_OVERLAP = 20
TOP_K = 3

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"  # override with the RAG_MODEL environment variable

# Re-ranking (optional). The model's licence is CC-BY-NC-4.0: non-commercial use only.
RERANK_MODEL = "jinaai/jina-reranker-v2-base-multilingual"
RERANK_CANDIDATES = 10  # how many first-stage chunks the re-ranker reads
RERANK_MIN_SCORE = -2.0  # below this the best chunk does not count as evidence; fixed before the final test

# Semantic and hybrid search
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60  # a common default for Reciprocal Rank Fusion
SENTENCE_WEIGHT = 0.5  # share of the best sentence in the sentence-aware score
