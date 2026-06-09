from __future__ import annotations

import re

from app.models.block import RawBlock
from app.structure.heading_detector import is_heading_candidate


def merge_pdf_paragraphs(blocks: list[RawBlock]) -> list[RawBlock]:
    if not blocks:
        return []
    merged: list[RawBlock] = []
    current: RawBlock | None = None
    source_orders: list[int] = []

    def flush() -> None:
        nonlocal current, source_orders
        if current is None:
            return
        metadata = dict(current.metadata)
        metadata["source_orders"] = source_orders[:]
        metadata["source_block_count"] = len(source_orders)
        merged.append(current.model_copy(update={"metadata": metadata, "order": len(merged)}))
        current = None
        source_orders = []

    for block in sorted(blocks, key=lambda item: item.order):
        if not block.text:
            continue
        if block.block_type in {"table_region", "sheet", "table"}:
            flush()
            metadata = dict(block.metadata)
            metadata["source_orders"] = [block.order]
            metadata["source_block_count"] = 1
            merged.append(block.model_copy(update={"metadata": metadata, "order": len(merged)}))
            continue
        candidate_heading = is_heading_candidate(block)
        if current is None:
            block_type = "heading" if candidate_heading else "paragraph"
            current = block.model_copy(update={"block_type": block_type})
            source_orders = [block.order]
            continue

        if candidate_heading or current.block_type == "heading" or not _can_merge(current, block):
            flush()
            block_type = "heading" if candidate_heading else "paragraph"
            current = block.model_copy(update={"block_type": block_type})
            source_orders = [block.order]
            continue

        text = _join_text(current.text or "", block.text or "")
        bbox = _merge_bbox(current.bbox, block.bbox)
        current = current.model_copy(
            update={
                "text": text,
                "page_end": block.page_end or block.page_start,
                "bbox": bbox,
            }
        )
        source_orders.append(block.order)

    flush()
    return merged


def _can_merge(previous: RawBlock, current: RawBlock) -> bool:
    if previous.page_start != current.page_start:
        return False
    if _is_short_centered(previous) or _is_short_centered(current):
        return False
    if previous.font_size and current.font_size and abs(previous.font_size - current.font_size) > 1.5:
        return False
    if previous.bbox and current.bbox:
        prev_x0, _, _, prev_y1 = previous.bbox
        curr_x0, curr_y0, _, _ = current.bbox
        font_size = max(previous.font_size or 10.0, current.font_size or 10.0)
        y_gap = curr_y0 - prev_y1
        if y_gap < -font_size * 0.2 or y_gap > font_size * 1.8:
            return False
        if abs(curr_x0 - prev_x0) > 36:
            return False
        if curr_x0 - prev_x0 > 18:
            return False
    previous_text = (previous.text or "").strip()
    current_text = (current.text or "").strip()
    if re.match(r"^(\d+(?:\.\d+)*|[一二三四五六七八九十百]+[、.]|第.+?[章节篇部])\s+", current_text):
        return False
    if previous_text.endswith(("。", "！", "？", ".", "!", "?")) and len(current_text) < 25:
        return False
    return True


def _join_text(left: str, right: str) -> str:
    left = left.rstrip()
    right = right.lstrip()
    if not left:
        return right
    if not right:
        return left
    if left.endswith("-") and re.match(r"^[A-Za-z]", right):
        return left[:-1] + right
    if _is_cjk(left[-1]) and _is_cjk(right[0]):
        return left + right
    return f"{left} {right}"


def _is_cjk(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _is_short_centered(block: RawBlock) -> bool:
    text = (block.text or "").strip()
    if len(text) > 35 or not block.bbox:
        return False
    page_width = float(block.metadata.get("page_width") or 0)
    if not page_width:
        return False
    x0, _, x1, _ = block.bbox
    center = (x0 + x1) / 2
    return abs(center - page_width / 2) < page_width * 0.08


def _merge_bbox(left: tuple[float, float, float, float] | None, right: tuple[float, float, float, float] | None):
    if left is None:
        return right
    if right is None:
        return left
    return (
        min(left[0], right[0]),
        min(left[1], right[1]),
        max(left[2], right[2]),
        max(left[3], right[3]),
    )
