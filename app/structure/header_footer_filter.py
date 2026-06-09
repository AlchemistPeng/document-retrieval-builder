from __future__ import annotations

from collections import Counter, defaultdict

from app.models.block import RawBlock


def mark_header_footer_candidates(blocks: list[RawBlock]) -> list[RawBlock]:
    pages = {block.page_start for block in blocks if block.page_start is not None}
    if len(pages) < 3:
        return blocks

    text_pages: dict[str, set[int]] = defaultdict(set)
    for block in blocks:
        text = _normalize(block.text)
        if not text or block.page_start is None:
            continue
        text_pages[text].add(block.page_start)

    repeated = {text for text, seen_pages in text_pages.items() if len(seen_pages) >= max(3, int(len(pages) * 0.3))}
    marked: list[RawBlock] = []
    for block in blocks:
        text = _normalize(block.text)
        page_height = float(block.metadata.get("page_height") or 0)
        y0 = block.bbox[1] if block.bbox else None
        y1 = block.bbox[3] if block.bbox else None
        near_edge = False
        if page_height and y0 is not None and y1 is not None:
            near_edge = y0 < page_height * 0.12 or y1 > page_height * 0.88
        if text in repeated and near_edge:
            metadata = dict(block.metadata)
            metadata["header_footer_candidate"] = True
            marked.append(block.model_copy(update={"metadata": metadata}))
        else:
            marked.append(block)
    return marked


def filter_header_footer_candidates(blocks: list[RawBlock]) -> list[RawBlock]:
    counts = Counter(_normalize(block.text) for block in blocks if block.metadata.get("header_footer_candidate"))
    filtered = [
        block
        for block in blocks
        if not (block.metadata.get("header_footer_candidate") and counts.get(_normalize(block.text), 0) >= 2)
    ]
    return [block.model_copy(update={"order": index}) for index, block in enumerate(filtered)]


def _normalize(text: str | None) -> str:
    return " ".join((text or "").split()).lower()
