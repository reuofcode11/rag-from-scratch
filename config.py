"""Settings shared by the whole project."""

CHUNK_WORDS = 80
CHUNK_OVERLAP = 20
TOP_K = 3

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"  # override with the RAG_MODEL environment variable

# Semantic and hybrid search
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60  # a common default for Reciprocal Rank Fusion
SENTENCE_WEIGHT = 0.5  # share of the best sentence in the sentence-aware score
