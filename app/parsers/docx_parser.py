from __future__ import annotations

from app.models.block import RawBlock
from app.parsers.base import BaseParser


class DocxParser(BaseParser):
    supported_extensions = {".docx"}

    def parse(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        try:
            from docx import Document
        except ImportError as exc:
            raise ImportError("python-docx is required to parse .docx files.") from exc

        document_id = document_id or self.make_document_id(file_path)
        doc = Document(file_path)
        blocks: list[RawBlock] = []
        order = 0
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if not text:
                continue
            style_name = paragraph.style.name if paragraph.style is not None else None
            heading_level = None
            block_type = "paragraph"
            if style_name and style_name.lower().startswith("heading"):
                parts = style_name.split()
                if parts and parts[-1].isdigit():
                    heading_level = min(int(parts[-1]), 6)
                    block_type = "heading"
            blocks.append(
                RawBlock(
                    block_id=f"{document_id}:block:{order:06d}",
                    document_id=document_id,
                    order=order,
                    text=text,
                    block_type=block_type,
                    style_name=style_name,
                    heading_level=heading_level,
                    metadata={"source": "python-docx"},
                )
            )
            order += 1
        for table_index, table in enumerate(doc.tables):
            rows = []
            for row in table.rows[:20]:
                rows.append(" | ".join(cell.text.strip() for cell in row.cells))
            if rows:
                blocks.append(
                    RawBlock(
                        block_id=f"{document_id}:block:{order:06d}",
                        document_id=document_id,
                        order=order,
                        text="\n".join(rows),
                        block_type="table",
                        metadata={"source": "python-docx", "table_index": table_index, "sample_rows": rows[:10]},
                    )
                )
                order += 1
        return blocks
