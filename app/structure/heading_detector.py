from __future__ import annotations

import re
import statistics

from app.models.block import RawBlock

ENDING_PUNCTUATION = tuple("。！？；;.!?")


class HeadingDetector:
    """Small heuristic heading detector used when a document has no reliable TOC."""

    def detect_headings(self, blocks: list[RawBlock]) -> list[RawBlock]:
        text_blocks = [block for block in blocks if block.text and block.block_type not in {"code"}]
        sizes = [block.font_size for block in text_blocks if block.font_size]
        median_size = statistics.median(sizes) if sizes else None
        detected: list[RawBlock] = []
        for block in blocks:
            if block.block_type == "heading" and block.heading_level:
                detected.append(block)
                continue
            level = self.detect_heading_level(block, median_font_size=median_size)
            if level is None:
                detected.append(block)
                continue
            detected.append(block.model_copy(update={"block_type": "heading", "heading_level": level}))
        return detected

    def detect_heading_level(self, block: RawBlock, median_font_size: float | None = None) -> int | None:
        text = (block.text or "").strip()
        if not text:
            return None
        if block.heading_level:
            return block.heading_level
        if block.style_name and block.style_name.lower().startswith("heading"):
            match = re.search(r"(\d+)", block.style_name)
            return min(int(match.group(1)), 6) if match else 1

        compact = re.sub(r"\s+", "", text)
        if len(compact) > 90:
            return None
        if text.endswith(ENDING_PUNCTUATION) and len(compact) > 18:
            return None

        numbered = re.match(r"^(\d+(?:\.\d+){0,5}|[一二三四五六七八九十百]+[、.]|第.+?[章节篇部])\s*", text)
        if numbered:
            depth = text.split()[0].count(".") + 1 if re.match(r"^\d", text) else 1
            return min(depth, 6)

        if median_font_size and block.font_size and block.font_size >= median_font_size * 1.18:
            if len(compact) <= 60:
                return 1 if block.font_size >= median_font_size * 1.2 else 2

        if block.is_bold and len(compact) <= 50 and not text.endswith(ENDING_PUNCTUATION):
            return 2

        return None


def is_heading_candidate(block: RawBlock) -> bool:
    return HeadingDetector().detect_heading_level(block) is not None
