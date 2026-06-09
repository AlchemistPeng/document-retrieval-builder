from __future__ import annotations

from pydantic import BaseModel, Field


class SectionCard(BaseModel):
    section_id: str
    document_id: str
    node_id: str

    title: str | None = None
    title_path: list[str] = Field(default_factory=list)
    level: str

    start_page: int | None = None
    end_page: int | None = None
    start_order: int | None = None
    end_order: int | None = None

    unit_ids: list[str] = Field(default_factory=list)
    block_ids: list[str] = Field(default_factory=list)

    preview_beginning: str | None = None
    preview_middle: str | None = None
    preview_ending: str | None = None

    top_terms: list[str] = Field(default_factory=list)
    char_count: int = 0
    token_count: int = 0

    metadata: dict = Field(default_factory=dict)


class UnitCard(BaseModel):
    unit_id: str
    document_id: str
    node_id: str
    parent_section_id: str | None = None

    title: str | None = None
    title_path: list[str] = Field(default_factory=list)

    text: str
    normalized_text: str

    start_page: int | None = None
    end_page: int | None = None
    start_order: int | None = None
    end_order: int | None = None

    prev_unit_id: str | None = None
    next_unit_id: str | None = None

    top_terms: list[str] = Field(default_factory=list)
    char_count: int = 0
    token_count: int = 0

    metadata: dict = Field(default_factory=dict)


class RetrievalIndexManifest(BaseModel):
    document_id: str
    title: str | None = None
    source_path: str
    source_type: str

    tree_path: str | None = None

    index_type: str = "engineering_retrieval_index"
    llm_call_count: int = 0

    toc: dict = Field(default_factory=dict)
    units: dict = Field(default_factory=dict)

    section_cards: dict[str, SectionCard] = Field(default_factory=dict)
    unit_cards: dict[str, UnitCard] = Field(default_factory=dict)

    indexes: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)


class SearchResult(BaseModel):
    item_id: str
    item_type: str
    score: float
    source: str
    title: str | None = None
    text_preview: str | None = None
    metadata: dict = Field(default_factory=dict)
