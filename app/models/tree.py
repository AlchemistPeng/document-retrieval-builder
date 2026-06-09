from __future__ import annotations

from pydantic import BaseModel, Field

from app.models.block import RawBlock
from app.models.node import DocumentNode


class DocumentTree(BaseModel):
    document_id: str
    title: str | None = None
    source_path: str
    source_type: str

    root_id: str
    nodes: dict[str, DocumentNode]
    blocks: dict[str, RawBlock]

    metadata: dict = Field(default_factory=dict)
