from __future__ import annotations

import re

from app.models.block import RawBlock


class InlineQueryParser:
    def parse(self, query: str, document_id: str) -> list[RawBlock]:
        text = _normalize_text(query)
        blocks: list[RawBlock] = []
        order = 0
        buffer: list[str] = []
        buffer_type = "paragraph"
        in_code = False
        code_fence = ""

        def emit(block_type: str | None = None, metadata: dict | None = None) -> None:
            nonlocal order, buffer, buffer_type
            if not buffer:
                return
            block_text = "\n".join(buffer).strip()
            if block_text:
                final_type = block_type or buffer_type or _infer_block_type(block_text)
                blocks.append(
                    RawBlock(
                        block_id=f"{document_id}:block:{order:06d}",
                        document_id=document_id,
                        order=order,
                        text=block_text,
                        block_type=final_type,
                        heading_level=_heading_level(block_text) if final_type == "heading" else None,
                        metadata={"source": "inline_query", **(metadata or _metadata_for_block(block_text, final_type))},
                    )
                )
                order += 1
            buffer = []
            buffer_type = "paragraph"

        for line in text.splitlines():
            stripped = line.strip()
            fence_match = re.match(r"^(```+|~~~+)", stripped)
            if fence_match:
                if in_code:
                    buffer.append(line)
                    emit("code", {"source": "inline_query", "protected": True, "fence": code_fence})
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

            heading_level = _heading_level(stripped)
            if heading_level:
                emit()
                heading_text = re.sub(r"^#{1,6}\s+", "", stripped).strip()
                blocks.append(
                    RawBlock(
                        block_id=f"{document_id}:block:{order:06d}",
                        document_id=document_id,
                        order=order,
                        text=heading_text,
                        block_type="heading",
                        heading_level=heading_level,
                        metadata={"source": "inline_query", "heading_detector": "inline_query"},
                    )
                )
                order += 1
                continue

            line_type = _line_block_type(stripped)
            if line_type in {"table", "code"}:
                if buffer_type not in {line_type, "paragraph"} or (buffer and buffer_type != line_type):
                    emit()
                if buffer_type != line_type and buffer:
                    emit()
                buffer_type = line_type
                buffer.append(stripped)
                continue

            if buffer_type not in {"paragraph", None}:
                emit()
            buffer_type = "paragraph"
            buffer.append(stripped)

        emit()
        return blocks


def parse_inline_query(query: str, document_id: str) -> list[RawBlock]:
    return InlineQueryParser().parse(query, document_id)


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def _heading_level(text: str) -> int | None:
    stripped = text.strip()
    markdown = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
    if markdown:
        return len(markdown.group(1))
    if len(stripped) > 80:
        return None
    patterns = [
        (r"^第[一二三四五六七八九十百千\d]+[章节篇部分]\b", 1),
        (r"^[一二三四五六七八九十]+[、.．]\s*\S+", 1),
        (r"^\d+[、.．]\s*\S+", 2),
        (r"^\d+\.\d+[、.．]?\s*\S+", 3),
        (r"^[A-Z][A-Z0-9 _/-]{2,}:?$", 2),
        (r"^[^:：]{2,30}[:：]$", 2),
    ]
    for pattern, level in patterns:
        if re.match(pattern, stripped):
            return level
    return None


def _line_block_type(text: str) -> str:
    if "|" in text and text.count("|") >= 2:
        return "table"
    if _looks_like_json_or_xml(text):
        return "code"
    if re.search(r"\b(GET|POST|PUT|DELETE|PATCH)\b\s+/|curl\s+|Traceback|Exception|ERROR|WARN|INFO", text):
        return "code"
    return "paragraph"


def _infer_block_type(text: str) -> str:
    if _heading_level(text):
        return "heading"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2 and sum(1 for line in lines if "|" in line and line.count("|") >= 2) >= 2:
        return "table"
    if _looks_like_json_or_xml(text):
        return "code"
    if len(lines) >= 2 and any(re.search(r"Traceback|Exception|ERROR|WARN|INFO|/api/|HTTP/", line, re.I) for line in lines):
        return "code"
    return "paragraph"


def _looks_like_json_or_xml(text: str) -> bool:
    stripped = text.strip()
    return (
        (stripped.startswith("{") and stripped.endswith("}"))
        or (stripped.startswith("[") and stripped.endswith("]"))
        or (stripped.startswith("<") and stripped.endswith(">") and bool(re.search(r"</\w+>", stripped)))
    )


def _metadata_for_block(text: str, block_type: str) -> dict:
    metadata: dict = {"source": "inline_query"}
    if block_type in {"code", "table"}:
        metadata["protected"] = True
    if block_type == "table":
        rows = [line for line in text.splitlines() if line.strip()]
        metadata["is_table"] = True
        metadata["row_count"] = len(rows)
        metadata["column_count"] = max((line.count("|") + 1 for line in rows), default=0)
    return metadata
