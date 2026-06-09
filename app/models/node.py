from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentNode(BaseModel):
    node_id: str
    document_id: str

    parent_id: str | None = None
    children_ids: list[str] = Field(default_factory=list)

    level: str
    title: str | None = None
    text: str | None = None

    block_ids: list[str] = Field(default_factory=list)

    start_order: int | None = None
    end_order: int | None = None
    start_page: int | None = None
    end_page: int | None = None

    prev_id: str | None = None
    next_id: str | None = None

    sibling_prev_id: str | None = None
    sibling_next_id: str | None = None
    reading_prev_id: str | None = None
    reading_next_id: str | None = None

    metadata: dict = Field(default_factory=dict)
