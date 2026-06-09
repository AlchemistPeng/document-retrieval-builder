from __future__ import annotations

from pydantic import BaseModel, Field


class RawBlock(BaseModel):
    block_id: str
    document_id: str
    order: int

    text: str | None = None
    block_type: str

    page_start: int | None = None
    page_end: int | None = None

    bbox: tuple[float, float, float, float] | None = None
    font_size: float | None = None
    font_name: str | None = None
    is_bold: bool | None = None
    style_name: str | None = None
    heading_level: int | None = None

    metadata: dict = Field(default_factory=dict)
