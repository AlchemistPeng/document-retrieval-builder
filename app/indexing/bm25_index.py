from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from app.indexing.tokenizer import tokenize
from app.models.retrieval import SearchResult


class BM25Index:
    def __init__(self, item_type: str = "unit", source: str = "bm25", metadata_by_id: dict[str, dict] | None = None) -> None:
        self.item_type = item_type
        self.source = source
        self.metadata_by_id = metadata_by_id or {}
        self.ids: list[str] = []
        self.documents: dict[str, str] = {}
        self.tokenized_corpus: list[list[str]] = []
        self._bm25: Any = None

    def build(self, documents: dict[str, str]) -> None:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise ImportError("rank-bm25 is required. Install rank-bm25>=0.2.2 or run pip install -e .") from exc
        self.documents = dict(documents)
        self.ids = list(documents.keys())
        self.tokenized_corpus = [tokenize(documents[item_id]) for item_id in self.ids]
        self._bm25 = BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None

    def search(self, query: str, top_k: int = 20) -> list[SearchResult]:
        if self._bm25 is None or not self.ids:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(query_tokens), dtype=float)
        if scores.size == 0:
            return []
        if float(scores.max()) <= 0:
            query_set = set(query_tokens)
            scores = np.asarray(
                [sum(1 for token in document_tokens if token in query_set) for document_tokens in self.tokenized_corpus],
                dtype=float,
            )
        ordered = np.argsort(scores)[::-1]
        results: list[SearchResult] = []
        for index in ordered[:top_k]:
            score = float(scores[index])
            if score <= 0:
                continue
            item_id = self.ids[int(index)]
            metadata = dict(self.metadata_by_id.get(item_id, {}))
            results.append(
                SearchResult(
                    item_id=item_id,
                    item_type=metadata.get("item_type", self.item_type),
                    score=score,
                    source=self.source,
                    title=metadata.get("title"),
                    text_preview=metadata.get("text_preview"),
                    metadata=metadata,
                )
            )
        return results

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as handle:
            pickle.dump(
                {
                    "item_type": self.item_type,
                    "source": self.source,
                    "metadata_by_id": self.metadata_by_id,
                    "ids": self.ids,
                    "documents": self.documents,
                    "tokenized_corpus": self.tokenized_corpus,
                    "bm25": self._bm25,
                },
                handle,
            )

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with Path(path).open("rb") as handle:
            data = pickle.load(handle)
        index = cls(
            item_type=data.get("item_type", "unit"),
            source=data.get("source", "bm25"),
            metadata_by_id=data.get("metadata_by_id", {}),
        )
        index.ids = data.get("ids", [])
        index.documents = data.get("documents", {})
        index.tokenized_corpus = data.get("tokenized_corpus", [])
        index._bm25 = data.get("bm25")
        return index
