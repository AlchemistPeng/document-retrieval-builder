"""Local settings template.

Copy this file to app/local_settings.py for local development:

    cp app/local_settings.example.py app/local_settings.py

Never commit app/local_settings.py. It is ignored by .gitignore.
All values below are placeholders.
"""

DOCUMENT_RETRIEVAL_LLM_API_KEY = "replace-with-your-llm-api-key"
DOCUMENT_RETRIEVAL_LLM_BASE_URL = "https://your-openai-compatible-base-url/v1"
DOCUMENT_RETRIEVAL_LLM_MODEL = "your-chat-model"

# Generic aliases are also supported and have lower priority than the
# DOCUMENT_RETRIEVAL_* names above when both are present:
# API_KEY = "replace-with-your-api-key"
# BASE_URL = "https://your-openai-compatible-base-url/v1"
# MODEL = "your-chat-model"

# Optional Web embedding policy:
# - "none": BM25-only retrieval, no embedding build.
# - "local": use DOCUMENT_RETRIEVAL_LOCAL_EMBEDDING_MODEL_PATH via sentence-transformers.
# - "openai": use OpenAI-compatible embeddings API.
# - "auto": use OpenAI-compatible embeddings only when an API key is configured.
DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER = "none"

# Optional local embedding model path.
DOCUMENT_RETRIEVAL_LOCAL_EMBEDDING_MODEL_PATH = "models/bge-m3"

# Optional OpenAI-compatible API embeddings.
DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY = "replace-with-your-embedding-api-key"
DOCUMENT_RETRIEVAL_EMBEDDING_MODEL = "jina-embeddings-v3"
DOCUMENT_RETRIEVAL_EMBEDDING_BASE_URL = "https://your-embedding-base-url/v1"

# Generic embedding aliases are also supported:
# EMBEDDING_PROVIDER = "openai"
# EMBEDDING_MODEL = "jina-embeddings-v3"

# Optional Web runtime paths and cleanup policy.
DOCUMENT_RETRIEVAL_WEB_OUTPUT_DIR = "output/web"
DOCUMENT_RETRIEVAL_WEB_QUERY_OUTPUT_DIR = "output/web_query"
DOCUMENT_RETRIEVAL_WEB_UPLOAD_DIR = "output/web_uploads"
DOCUMENT_RETRIEVAL_WEB_UPLOAD_MAX_BYTES = "52428800"
DOCUMENT_RETRIEVAL_OUTPUT_ROOT = "output"
DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_ENABLED = "1"
DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_MAX_AGE_DAYS = "14"
DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INTERVAL_SECONDS = "86400"
DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS = "5"

# Optional Web input length policy.
DOCUMENT_RETRIEVAL_DOCUMENT_QUESTION_MAX_CHARS = "2000"
DOCUMENT_RETRIEVAL_INLINE_PROMPT_MAX_CHARS = "2000"
DOCUMENT_RETRIEVAL_INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS = "8000"
