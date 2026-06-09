from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path

from app.indexing.bm25_index import BM25Index
from app.indexing.cards import boundary_preview
from app.indexing.embedding_index import EmbeddingIndex
from app.models.retrieval import RetrievalIndexManifest, SearchResult, SectionCard, UnitCard


class HybridRetriever:
    def __init__(
        self,
        manifest: RetrievalIndexManifest,
        bm25_sections: BM25Index | None = None,
        bm25_units: BM25Index | None = None,
        embedding_sections: EmbeddingIndex | None = None,
        embedding_units: EmbeddingIndex | None = None,
    ) -> None:
        self.manifest = manifest
        self.bm25_sections = bm25_sections
        self.bm25_units = bm25_units
        self.embedding_sections = embedding_sections
        self.embedding_units = embedding_units

    @classmethod
    def load(
        cls,
        index_dir: str,
        embedding_model_path: str | None = None,
        embedding_provider: str | None = None,
        embedding_base_url: str | None = None,
        embedding_api_key_env: str | None = None,
        embedding_api_key: str | None = None,
    ) -> "HybridRetriever":
        root = Path(index_dir)
        manifest = RetrievalIndexManifest.model_validate_json((root / "retrieval_index_manifest.json").read_text(encoding="utf-8"))
        indexes = manifest.indexes
        bm25_sections = _load_bm25(root, indexes.get("bm25_sections"))
        bm25_units = _load_bm25(root, indexes.get("bm25_units"))
        model_path = embedding_model_path or indexes.get("embedding_model") or indexes.get("embedding_model_path") or "models/bge-m3"
        provider = embedding_provider or indexes.get("embedding_provider")
        base_url = embedding_base_url if embedding_base_url is not None else indexes.get("embedding_base_url")
        api_key_env = embedding_api_key_env or indexes.get("embedding_api_key_env")
        embedding_sections = _load_embedding(root, indexes.get("embedding_sections"), model_path, provider, base_url, api_key_env, embedding_api_key)
        embedding_units = _load_embedding(root, indexes.get("embedding_units"), model_path, provider, base_url, api_key_env, embedding_api_key)
        return cls(manifest, bm25_sections, bm25_units, embedding_sections, embedding_units)

    def search(self, query: str, top_k: int = 20, include_neighbors: bool = True) -> list[SearchResult]:
        channels: list[list[SearchResult]] = []
        for index in (self.bm25_sections, self.bm25_units, self.embedding_sections, self.embedding_units):
            if index is None:
                continue
            try:
                channels.append(index.search(query, top_k=max(top_k * 3, 20)))
            except FileNotFoundError:
                continue

        scores: dict[str, float] = {}
        sources: dict[str, set[str]] = {}
        for results in channels:
            for result, normalized_score in _normalize_channel(results):
                scores[result.item_id] = scores.get(result.item_id, 0.0) + normalized_score
                sources.setdefault(result.item_id, set()).add(result.source)

        for result in self._title_matches(query):
            scores[result.item_id] = scores.get(result.item_id, 0.0) + result.score
            sources.setdefault(result.item_id, set()).add(result.source)

        self._apply_section_unit_boost(scores, sources)
        if include_neighbors:
            self._include_neighbors(scores, sources)

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [self._result_for(item_id, score, "+".join(sorted(sources.get(item_id, {"hybrid"})))) for item_id, score in ordered]

    def _title_matches(self, query: str) -> list[SearchResult]:
        query_norm = query.lower().strip()
        results: list[SearchResult] = []
        for card in list(self.manifest.section_cards.values()) + list(self.manifest.unit_cards.values()):
            title = (card.title or " ".join(card.title_path)).lower().strip()
            if not title:
                continue
            if title in query_norm or query_norm in title:
                score = 1.0
            else:
                score = SequenceMatcher(None, query_norm, title).ratio()
                if score < 0.62:
                    continue
                score *= 0.5
            item_id = getattr(card, "section_id", None) or getattr(card, "unit_id")
            item_type = "section" if isinstance(card, SectionCard) else "unit"
            results.append(SearchResult(item_id=item_id, item_type=item_type, score=score, source="title_match", title=card.title))
        return results

    def _apply_section_unit_boost(self, scores: dict[str, float], sources: dict[str, set[str]]) -> None:
        section_hits = {item_id: score for item_id, score in scores.items() if item_id.startswith("section:")}
        for unit_id, unit in self.manifest.unit_cards.items():
            if unit.parent_section_id in section_hits:
                scores[unit_id] = scores.get(unit_id, 0.0) + min(0.15, section_hits[unit.parent_section_id] * 0.08)
                sources.setdefault(unit_id, set()).add("section_boost")

    def _include_neighbors(self, scores: dict[str, float], sources: dict[str, set[str]]) -> None:
        for item_id, score in list(scores.items()):
            if not item_id.startswith("unit:"):
                continue
            unit = self.manifest.unit_cards.get(item_id)
            if unit is None:
                continue
            for neighbor_id in (unit.prev_unit_id, unit.next_unit_id):
                if neighbor_id and neighbor_id in self.manifest.unit_cards:
                    scores[neighbor_id] = max(scores.get(neighbor_id, 0.0), score * 0.35)
                    sources.setdefault(neighbor_id, set()).add("neighbor")

    def _result_for(self, item_id: str, score: float, source: str) -> SearchResult:
        if item_id.startswith("section:"):
            card = self.manifest.section_cards[item_id]
            return SearchResult(
                item_id=item_id,
                item_type="section",
                score=float(score),
                source=source,
                title=card.title,
                text_preview=card.preview_beginning,
                metadata={
                    "title_path": card.title_path,
                    "start_page": card.start_page,
                    "end_page": card.end_page,
                    "node_id": card.node_id,
                },
            )
        card = self.manifest.unit_cards[item_id]
        return SearchResult(
            item_id=item_id,
            item_type="unit",
            score=float(score),
            source=source,
            title=card.title,
            text_preview=boundary_preview(card.normalized_text, max_chars=500),
            metadata={
                "title_path": card.title_path,
                "start_page": card.start_page,
                "end_page": card.end_page,
                "node_id": card.node_id,
                "parent_section_id": card.parent_section_id,
            },
        )


def _normalize_channel(results: list[SearchResult]) -> list[tuple[SearchResult, float]]:
    if not results:
        return []
    values = [result.score for result in results]
    low = min(values)
    high = max(values)
    if high == low:
        return [(result, 1.0) for result in results]
    return [(result, (result.score - low) / (high - low)) for result in results]


def _load_bm25(root: Path, relative_path: str | None) -> BM25Index | None:
    if not relative_path:
        return None
    path = root / relative_path
    return BM25Index.load(str(path)) if path.exists() else None


def _load_embedding(
    root: Path,
    relative_path: str | None,
    model_path: str,
    provider: str | None,
    base_url: str | None,
    api_key_env: str | None,
    api_key: str | None,
) -> EmbeddingIndex | None:
    if not relative_path:
        return None
    path = root / relative_path
    return (
        EmbeddingIndex.load(
            str(path),
            model_path=model_path,
            provider=provider,
            base_url=base_url,
            api_key_env=api_key_env or "DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY",
            api_key=api_key,
        )
        if path.exists()
        else None
    )
