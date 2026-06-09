from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_API_KEY_ENV,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_JINA_EMBEDDING_BASE_URL,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    resolve_embedding_api_key,
    resolve_embedding_base_url,
)
from app.models.retrieval import SearchResult


def get_embedding_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class EmbeddingIndex:
    def __init__(
        self,
        item_type: str = "unit",
        source: str = "embedding",
        metadata_by_id: dict[str, dict] | None = None,
        model_path: str | None = None,
        provider: str = DEFAULT_EMBEDDING_PROVIDER,
        model_name: str | None = None,
        base_url: str | None = None,
        api_key_env: str = DEFAULT_EMBEDDING_API_KEY_ENV,
        api_key: str | None = None,
        openai_client: Any | None = None,
    ) -> None:
        self.item_type = item_type
        self.source = source
        self.metadata_by_id = metadata_by_id or {}
        self.provider = provider
        self.model_name = model_name or model_path or _default_model_for_provider(provider)
        self.model_path = self.model_name
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.api_key = api_key
        self.ids: list[str] = []
        self.documents: dict[str, str] = {}
        self.vectors: np.ndarray | None = None
        self._model: Any = None
        self._openai_client: Any | None = openai_client

    def build(
        self,
        documents: dict[str, str],
        model_path: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        provider: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.provider = provider or self.provider
        self.model_name = model_name or model_path or self.model_name or _default_model_for_provider(self.provider)
        self.model_path = self.model_name
        if base_url is not None:
            self.base_url = base_url
        if api_key_env is not None:
            self.api_key_env = api_key_env
        if api_key is not None:
            self.api_key = api_key
        self.documents = dict(documents)
        self.ids = list(documents.keys())
        texts = [documents[item_id] for item_id in self.ids]
        if not texts:
            self.vectors = np.zeros((0, 0), dtype=np.float32)
            return
        self.vectors = self._encode(texts, batch_size=batch_size)

    def search(self, query: str, top_k: int = 20) -> list[SearchResult]:
        if self.vectors is None or self.vectors.size == 0 or not self.ids:
            return []
        query_vector = self._encode([query], batch_size=1)
        scores = np.asarray(self.vectors @ query_vector[0], dtype=float)
        ordered = np.argsort(scores)[::-1]
        results: list[SearchResult] = []
        for index in ordered[:top_k]:
            item_id = self.ids[int(index)]
            metadata = dict(self.metadata_by_id.get(item_id, {}))
            results.append(
                SearchResult(
                    item_id=item_id,
                    item_type=metadata.get("item_type", self.item_type),
                    score=float(scores[index]),
                    source=self.source,
                    title=metadata.get("title"),
                    text_preview=metadata.get("text_preview"),
                    metadata=metadata,
                )
            )
        return results

    def save(self, path: str) -> None:
        if self.vectors is None:
            raise ValueError("EmbeddingIndex has not been built.")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            ids=np.asarray(self.ids),
            vectors=self.vectors,
            documents_json=json.dumps(self.documents, ensure_ascii=False),
            metadata_json=json.dumps(self.metadata_by_id, ensure_ascii=False),
            item_type=self.item_type,
            source=self.source,
            provider=self.provider,
            model_name=self.model_name,
            model_path=self.model_name,
            base_url=self.base_url or "",
            api_key_env=self.api_key_env,
        )

    @classmethod
    def load(
        cls,
        path: str,
        model_path: str | None = None,
        provider: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        api_key_env: str = DEFAULT_EMBEDDING_API_KEY_ENV,
        api_key: str | None = None,
    ) -> "EmbeddingIndex":
        data = np.load(path, allow_pickle=False)
        saved_provider = str(data["provider"]) if "provider" in data.files else DEFAULT_EMBEDDING_PROVIDER
        saved_model = str(data["model_name"]) if "model_name" in data.files else str(data["model_path"])
        saved_base_url = str(data["base_url"]) if "base_url" in data.files else ""
        saved_api_key_env = str(data["api_key_env"]) if "api_key_env" in data.files else api_key_env
        index = cls(
            item_type=str(data["item_type"]),
            source=str(data["source"]),
            metadata_by_id=json.loads(str(data["metadata_json"])),
            provider=provider or saved_provider,
            model_name=model_name or model_path or saved_model,
            base_url=base_url if base_url is not None else (saved_base_url or None),
            api_key_env=saved_api_key_env,
            api_key=api_key,
        )
        index.ids = [str(item) for item in data["ids"]]
        index.vectors = np.asarray(data["vectors"], dtype=np.float32)
        index.documents = json.loads(str(data["documents_json"]))
        return index

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        if self.provider == "local":
            vectors = self._encode_local(texts, batch_size=batch_size)
        elif self.provider == "openai":
            vectors = self._encode_openai(texts, batch_size=batch_size)
        else:
            raise ValueError(f"Unsupported embedding provider: {self.provider}. Use 'local' or 'openai'.")
        return _normalize_vectors(np.asarray(vectors, dtype=np.float32))

    def _encode_local(self, texts: list[str], batch_size: int) -> np.ndarray:
        model_path = Path(self.model_name)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Embedding model path not found: {self.model_name}. "
                "Place the local model at models/bge-m3 or pass --embedding-model."
            )
        model = self._load_local_model(model_path)
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def _load_local_model(self, model_path: Path):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Local embeddings require optional dependencies. "
                    "Install them with: pip install -e '.[local-embeddings]'"
                ) from exc
            self._model = SentenceTransformer(str(model_path), device=get_embedding_device())
        return self._model

    def _encode_openai(self, texts: list[str], batch_size: int) -> np.ndarray:
        client = self._load_openai_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = client.embeddings.create(model=self.model_name, input=batch)
            vectors.extend(_extract_embedding_vectors(response))
        return np.asarray(vectors, dtype=np.float32)

    def _load_openai_client(self):
        if self._openai_client is not None:
            return self._openai_client
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("OpenAI-compatible embeddings require openai>=2.0.") from exc
        api_key = _resolve_api_key(self.api_key, self.api_key_env)
        kwargs: dict[str, str] = {"api_key": api_key}
        base_url = _resolve_base_url(self.base_url, self.model_name)
        if base_url:
            kwargs["base_url"] = base_url
        self._openai_client = OpenAI(**kwargs)
        return self._openai_client


def _default_model_for_provider(provider: str) -> str:
    return DEFAULT_OPENAI_EMBEDDING_MODEL if provider == "openai" else DEFAULT_EMBEDDING_MODEL_PATH


def _resolve_api_key(api_key: str | None, api_key_env: str) -> str:
    resolved = resolve_embedding_api_key(api_key=api_key, api_key_env=api_key_env)
    if not resolved:
        raise RuntimeError(
            f"Missing embedding API key. Set app/local_settings.py {api_key_env}/OPENAI_API_KEY/JINA_API_KEY/API_KEY, "
            f"or export {api_key_env}/OPENAI_API_KEY/JINA_API_KEY/API_KEY."
        )
    return resolved


def _resolve_base_url(base_url: str | None, model_name: str) -> str | None:
    resolved = resolve_embedding_base_url(base_url=base_url, model_name=model_name)
    if resolved:
        return resolved
    if model_name.startswith("jina-"):
        return DEFAULT_JINA_EMBEDDING_BASE_URL
    return None


def _extract_embedding_vectors(response: Any) -> list[list[float]]:
    data = response["data"] if isinstance(response, dict) else response.data
    vectors: list[list[float]] = []
    for item in data:
        embedding = item["embedding"] if isinstance(item, dict) else item.embedding
        vectors.append([float(value) for value in embedding])
    return vectors


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    if vectors.size == 0:
        return vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)
