"""Settings shared by the whole project."""

CHUNK_WORDS = 80
CHUNK_OVERLAP = 20
TOP_K = 3

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"  # override with the RAG_MODEL environment variable
