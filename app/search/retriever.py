from __future__ import annotations

from app.indexing.bm25_index import BM25Index
from app.indexing.embedding_index import EmbeddingIndex
from app.models.retrieval import SearchResult


class BM25Retriever:
    def __init__(self, index: BM25Index) -> None:
        self.index = index

    def search(self, query: str, top_k: int = 20) -> list[SearchResult]:
        return self.index.search(query, top_k=top_k)


class EmbeddingRetriever:
    def __init__(self, index: EmbeddingIndex) -> None:
        self.index = index

    def search(self, query: str, top_k: int = 20) -> list[SearchResult]:
        return self.index.search(query, top_k=top_k)
