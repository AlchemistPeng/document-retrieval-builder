from __future__ import annotations

import re
from pathlib import Path

from app.models.block import RawBlock
from app.parsers.base import BaseParser


class MarkdownParser(BaseParser):
    supported_extensions = {".md", ".markdown"}

    def parse(self, file_path: str, document_id: str | None = None) -> list[RawBlock]:
        path = Path(file_path)
        document_id = document_id or self.make_document_id(file_path)
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        blocks: list[RawBlock] = []
        order = 0
        buffer: list[str] = []
        buffer_type: str | None = None
        in_code = False
        code_fence = ""

        def emit(block_type: str | None = None, metadata: dict | None = None) -> None:
            nonlocal order, buffer, buffer_type
            if not buffer:
                return
            final_type = block_type or buffer_type or "paragraph"
            block_text = "\n".join(buffer).strip()
            if block_text:
                blocks.append(
                    RawBlock(
                        block_id=f"{document_id}:block:{order:06d}",
                        document_id=document_id,
                        order=order,
                        text=block_text,
                        block_type=final_type,
                        metadata=metadata or {},
                    )
                )
                order += 1
            buffer = []
            buffer_type = None

        for line in lines:
            stripped = line.strip()
            fence_match = re.match(r"^(```+|~~~+)", stripped)
            if fence_match:
                if in_code:
                    buffer.append(line)
                    emit("code", {"fence": code_fence})
                    in_code = False
                    code_fence = ""
                else:
                    emit()
                    in_code = True
                    code_fence = fence_match.group(1)
                    buffer_type = "code"
                    buffer.append(line)
                continue

            if in_code:
                buffer.append(line)
                continue

            if not stripped:
                emit()
                continue

            heading_match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
            if heading_match:
                emit()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                blocks.append(
                    RawBlock(
                        block_id=f"{document_id}:block:{order:06d}",
                        document_id=document_id,
                        order=order,
                        text=title,
                        block_type="heading",
                        heading_level=level,
                        metadata={"markdown": True, "heading_marker": heading_match.group(1)},
                    )
                )
                order += 1
                continue

            if re.match(r"^>\s?", stripped):
                if buffer_type not in {None, "quote"}:
                    emit()
                buffer_type = "quote"
                buffer.append(re.sub(r"^>\s?", "", stripped))
                continue

            if re.match(r"^(\s*)([-*+]|\d+[.)])\s+", line):
                if buffer_type not in {None, "list"}:
                    emit()
                buffer_type = "list"
                buffer.append(stripped)
                continue

            if "|" in line and stripped.count("|") >= 2:
                if buffer_type not in {None, "table"}:
                    emit()
                buffer_type = "table"
                buffer.append(stripped)
                continue

            if buffer_type not in {None, "paragraph"}:
                emit()
            buffer_type = "paragraph"
            buffer.append(stripped)

        emit()
        return blocks
