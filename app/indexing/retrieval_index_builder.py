from __future__ import annotations

from pathlib import Path

from app.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_API_KEY_ENV,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    LLM_CALL_COUNT,
)
from app.indexing.bm25_index import BM25Index
from app.indexing.cards import boundary_preview, build_section_cards, build_unit_cards, section_corpus, unit_corpus
from app.indexing.embedding_index import EmbeddingIndex
from app.models.retrieval import RetrievalIndexManifest, SectionCard, UnitCard
from app.models.tree import DocumentTree
from app.structure.toc import build_toc_dict


def build_retrieval_index(
    tree: DocumentTree,
    output_dir: str,
    embedding_model_path: str | None = None,
    embedding_provider: str = DEFAULT_EMBEDDING_PROVIDER,
    embedding_base_url: str | None = None,
    embedding_api_key_env: str = DEFAULT_EMBEDDING_API_KEY_ENV,
    embedding_api_key: str | None = None,
    build_embeddings: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> RetrievalIndexManifest:
    output_path = Path(output_dir)
    indexes_path = output_path / "indexes"
    indexes_path.mkdir(parents=True, exist_ok=True)

    section_cards = build_section_cards(tree)
    unit_cards = build_unit_cards(tree)
    sections = section_corpus(section_cards)
    units = unit_corpus(unit_cards)

    section_metadata = _section_metadata(section_cards)
    unit_metadata = _unit_metadata(unit_cards)

    bm25_sections = BM25Index(item_type="section", source="bm25_sections", metadata_by_id=section_metadata)
    bm25_sections.build(sections)
    bm25_sections.save(str(indexes_path / "bm25_sections.pkl"))

    bm25_units = BM25Index(item_type="unit", source="bm25_units", metadata_by_id=unit_metadata)
    bm25_units.build(units)
    bm25_units.save(str(indexes_path / "bm25_units.pkl"))

    index_files = {
        "bm25_sections": "indexes/bm25_sections.pkl",
        "bm25_units": "indexes/bm25_units.pkl",
        "embeddings_enabled": bool(build_embeddings),
    }

    if build_embeddings:
        embedding_model = _resolve_embedding_model(embedding_provider, embedding_model_path)
        embedding_sections = EmbeddingIndex(
            item_type="section",
            source="embedding_sections",
            metadata_by_id=section_metadata,
            provider=embedding_provider,
            model_name=embedding_model,
            base_url=embedding_base_url,
            api_key_env=embedding_api_key_env,
            api_key=embedding_api_key,
        )
        embedding_sections.build(sections, batch_size=batch_size)
        embedding_sections.save(str(indexes_path / "embedding_sections.npz"))

        embedding_units = EmbeddingIndex(
            item_type="unit",
            source="embedding_units",
            metadata_by_id=unit_metadata,
            provider=embedding_provider,
            model_name=embedding_model,
            base_url=embedding_base_url,
            api_key_env=embedding_api_key_env,
            api_key=embedding_api_key,
        )
        embedding_units.build(units, batch_size=batch_size)
        embedding_units.save(str(indexes_path / "embedding_units.npz"))
        index_files["embedding_sections"] = "indexes/embedding_sections.npz"
        index_files["embedding_units"] = "indexes/embedding_units.npz"
        index_files["embedding_provider"] = embedding_provider
        index_files["embedding_model"] = embedding_model
        index_files["embedding_model_path"] = embedding_model
        index_files["embedding_base_url"] = embedding_base_url
        index_files["embedding_api_key_env"] = embedding_api_key_env

    manifest = RetrievalIndexManifest(
        document_id=tree.document_id,
        title=tree.title,
        source_path=tree.source_path,
        source_type=tree.source_type,
        tree_path=tree.metadata.get("tree_path"),
        llm_call_count=LLM_CALL_COUNT,
        toc=build_toc_dict(tree),
        units={"count": len(unit_cards), "section_count": len(section_cards)},
        section_cards=section_cards,
        unit_cards=unit_cards,
        indexes=index_files,
        metadata={
            "llm_call_count": LLM_CALL_COUNT,
            "build_embeddings": bool(build_embeddings),
            "embedding_provider": embedding_provider if build_embeddings else None,
            "batch_size": batch_size,
        },
    )
    (output_path / "retrieval_index_manifest.json").write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return manifest


def _section_metadata(cards: dict[str, SectionCard]) -> dict[str, dict]:
    metadata: dict[str, dict] = {}
    for section_id, card in cards.items():
        metadata[section_id] = {
            "item_type": "section",
            "title": card.title,
            "title_path": card.title_path,
            "text_preview": card.preview_beginning,
            "start_page": card.start_page,
            "end_page": card.end_page,
            "node_id": card.node_id,
        }
    return metadata


def _resolve_embedding_model(provider: str, embedding_model: str | None) -> str:
    if embedding_model:
        return embedding_model
    if provider == "openai":
        return DEFAULT_OPENAI_EMBEDDING_MODEL
    return DEFAULT_EMBEDDING_MODEL_PATH


def _unit_metadata(cards: dict[str, UnitCard]) -> dict[str, dict]:
    metadata: dict[str, dict] = {}
    for unit_id, card in cards.items():
        metadata[unit_id] = {
            "item_type": "unit",
            "title": card.title,
            "title_path": card.title_path,
            "text_preview": boundary_preview(card.normalized_text, max_chars=500),
            "start_page": card.start_page,
            "end_page": card.end_page,
            "node_id": card.node_id,
            "parent_section_id": card.parent_section_id,
            "prev_unit_id": card.prev_unit_id,
            "next_unit_id": card.next_unit_id,
            "unit_metadata": card.metadata,
        }
    return metadata
