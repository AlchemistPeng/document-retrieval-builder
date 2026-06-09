from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from app import local_settings as _local_settings
except ImportError:  # pragma: no cover - normal when local settings are absent
    _local_settings = None


def get_setting(name: str, default: Any = None, env_names: tuple[str, ...] = ()) -> Any:
    candidate_names = (name, *env_names)
    for candidate_name in candidate_names:
        local_value = _local_setting(candidate_name)
        if not _is_missing(local_value):
            return local_value
    for candidate_name in candidate_names:
        env_value = os.environ.get(candidate_name)
        if not _is_missing(env_value):
            return env_value
    return default


def get_str(name: str, default: str, env_names: tuple[str, ...] = ()) -> str:
    return str(get_setting(name, default, env_names))


def get_optional_str(name: str, env_names: tuple[str, ...] = ()) -> str | None:
    value = get_setting(name, None, env_names)
    return None if _is_missing(value) else str(value)


def get_int(name: str, default: int, env_names: tuple[str, ...] = ()) -> int:
    return int(get_setting(name, default, env_names))


def get_float(name: str, default: float, env_names: tuple[str, ...] = ()) -> float:
    return float(get_setting(name, default, env_names))


def get_bool(name: str, default: bool, env_names: tuple[str, ...] = ()) -> bool:
    value = get_setting(name, default, env_names)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "off", ""}


def resolve_llm_api_key(api_key: str | None = None, api_key_env: str = "DOCUMENT_RETRIEVAL_LLM_API_KEY") -> str | None:
    if not _is_missing(api_key):
        return str(api_key)
    return get_optional_str(api_key_env, env_names=("OPENAI_API_KEY", "API_KEY"))


def resolve_embedding_api_key(
    api_key: str | None = None,
    api_key_env: str = "DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY",
) -> str | None:
    if not _is_missing(api_key):
        return str(api_key)
    return get_optional_str(api_key_env, env_names=("OPENAI_API_KEY", "JINA_API_KEY", "API_KEY"))


def resolve_embedding_base_url(base_url: str | None = None, model_name: str | None = None) -> str | None:
    if not _is_missing(base_url):
        return str(base_url)
    configured = get_optional_str("DOCUMENT_RETRIEVAL_EMBEDDING_BASE_URL", env_names=("OPENAI_BASE_URL", "BASE_URL"))
    if configured:
        return configured
    if (model_name or "").startswith("jina-"):
        return DEFAULT_JINA_EMBEDDING_BASE_URL
    return None


def _local_setting(name: str) -> Any:
    if _local_settings is None:
        return None
    return getattr(_local_settings, name, None)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text:
        return True
    lowered = text.lower()
    return lowered.startswith("replace-with-") or lowered.startswith("your-") or "your-" in lowered


PARAGRAPH_GROUP_TARGET_CHARS = 1000
PARAGRAPH_GROUP_MIN_CHARS = 200
PARAGRAPH_GROUP_MAX_CHARS = 1400
RETRIEVAL_MAX_UNITS_PER_PAGE = 5

DEFAULT_EMBEDDING_MODEL_PATH = get_str("DOCUMENT_RETRIEVAL_LOCAL_EMBEDDING_MODEL_PATH", "models/bge-m3")
DEFAULT_EMBEDDING_PROVIDER = get_str("DOCUMENT_RETRIEVAL_EMBEDDING_PROVIDER", "local", env_names=("EMBEDDING_PROVIDER",)).lower()
WEB_EMBEDDING_PROVIDER = get_str(
    "DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER",
    "none",
    env_names=("DOCUMENT_RETRIEVAL_EMBEDDING_PROVIDER", "EMBEDDING_PROVIDER"),
).lower()
DEFAULT_OPENAI_EMBEDDING_MODEL = get_str(
    "DOCUMENT_RETRIEVAL_EMBEDDING_MODEL",
    "jina-embeddings-v3",
    env_names=("OPENAI_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
)
DEFAULT_EMBEDDING_API_KEY_ENV = "DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY"
DEFAULT_JINA_EMBEDDING_BASE_URL = get_str("DOCUMENT_RETRIEVAL_EMBEDDING_BASE_URL", "https://api.jina.ai/v1")
DEFAULT_BATCH_SIZE = get_int("DOCUMENT_RETRIEVAL_BATCH_SIZE", 16)

LLM_API_KEY_ENV = "DOCUMENT_RETRIEVAL_LLM_API_KEY"
DEFAULT_LLM_BASE_URL = get_str(
    "DOCUMENT_RETRIEVAL_LLM_BASE_URL",
    "https://open.bigmodel.cn/api/coding/paas/v4",
    env_names=("OPENAI_BASE_URL", "BASE_URL"),
)
DEFAULT_LLM_MODEL = get_str("DOCUMENT_RETRIEVAL_LLM_MODEL", "GLM-5.1", env_names=("OPENAI_MODEL", "MODEL"))
LLM_CALL_COUNT = 0

QUESTION_COMPRESSION_THRESHOLD_CHARS = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_THRESHOLD_CHARS", 2000)
QUESTION_COMPRESSION_CHUNK_CHARS = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_CHUNK_CHARS", 5000)
QUESTION_COMPRESSION_CHUNK_OVERLAP_CHARS = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_CHUNK_OVERLAP_CHARS", 200)
QUESTION_COMPRESSION_TARGET_CHARS = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_TARGET_CHARS", 600)
QUESTION_COMPRESSION_MAX_CHARS = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_MAX_CHARS", 1200)
QUESTION_COMPRESSION_MAX_CONCURRENCY = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_MAX_CONCURRENCY", 4)
QUESTION_COMPRESSION_MIN_CONCURRENCY = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_MIN_CONCURRENCY", 1)
QUESTION_COMPRESSION_MAX_RETRIES = get_int("DOCUMENT_RETRIEVAL_QUESTION_COMPRESSION_MAX_RETRIES", 3)

DOCUMENT_QUESTION_MAX_CHARS = get_int("DOCUMENT_RETRIEVAL_DOCUMENT_QUESTION_MAX_CHARS", 2000)
INLINE_PROMPT_MAX_CHARS = get_int("DOCUMENT_RETRIEVAL_INLINE_PROMPT_MAX_CHARS", 2000)
INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS = get_int("DOCUMENT_RETRIEVAL_INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS", 8000)

WEB_OUTPUT_DIR = Path(get_str("DOCUMENT_RETRIEVAL_WEB_OUTPUT_DIR", "output/web"))
WEB_QUERY_OUTPUT_DIR = Path(get_str("DOCUMENT_RETRIEVAL_WEB_QUERY_OUTPUT_DIR", "output/web_query"))
WEB_UPLOAD_DIR = Path(get_str("DOCUMENT_RETRIEVAL_WEB_UPLOAD_DIR", "output/web_uploads"))
WEB_UPLOAD_MAX_BYTES = get_int("DOCUMENT_RETRIEVAL_WEB_UPLOAD_MAX_BYTES", 50 * 1024 * 1024)
WEB_DOWNLOAD_TIMEOUT_SECONDS = get_float("DOCUMENT_RETRIEVAL_WEB_DOWNLOAD_TIMEOUT", 60.0)
WEB_OUTPUT_ROOT_DIR = Path(get_str("DOCUMENT_RETRIEVAL_OUTPUT_ROOT", "output"))
EMBEDDING_CLEANUP_ENABLED = get_bool("DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_ENABLED", True)
EMBEDDING_CLEANUP_MAX_AGE_DAYS = get_int("DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_MAX_AGE_DAYS", 14)
EMBEDDING_CLEANUP_INTERVAL_SECONDS = get_float("DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INTERVAL_SECONDS", 86400.0)
EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS = get_float("DOCUMENT_RETRIEVAL_EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS", 5.0)

WEB_SECTION_TOP_K = get_int("DOCUMENT_RETRIEVAL_WEB_SECTION_TOP_K", 8)
WEB_UNIT_TOP_K = get_int("DOCUMENT_RETRIEVAL_WEB_UNIT_TOP_K", 12)
WEB_GLOBAL_FALLBACK_K = get_int("DOCUMENT_RETRIEVAL_WEB_GLOBAL_FALLBACK_K", 4)
WEB_FINAL_EVIDENCE_MAX_ITEMS = get_int("DOCUMENT_RETRIEVAL_WEB_FINAL_EVIDENCE_MAX_ITEMS", 8)
WEB_ANSWER_CONTEXT_CHARS = get_int("DOCUMENT_RETRIEVAL_WEB_ANSWER_CONTEXT_CHARS", 1200)
WEB_USE_SECTION_RERANK = get_bool("DOCUMENT_RETRIEVAL_WEB_USE_SECTION_RERANK", False)
WEB_USE_EVIDENCE_JUDGE = get_bool("DOCUMENT_RETRIEVAL_WEB_USE_EVIDENCE_JUDGE", False)
WEB_LLM_MAX_TOKENS = get_int("DOCUMENT_RETRIEVAL_LLM_MAX_TOKENS", 8091)
WEB_LLM_TEMPERATURE = get_float("DOCUMENT_RETRIEVAL_LLM_TEMPERATURE", 0.1)

SUPPORTED_EXTENSIONS = {
    ".md",
    ".markdown",
    ".pdf",
    ".epub",
    ".docx",
    ".xlsx",
    ".xls",
    ".csv",
}


def normalize_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())
