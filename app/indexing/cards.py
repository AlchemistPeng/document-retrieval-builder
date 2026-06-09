from __future__ import annotations

import re

from app.indexing.tokenizer import normalize_text, tokenize, top_terms
from app.models.node import DocumentNode
from app.models.retrieval import SectionCard, UnitCard
from app.models.tree import DocumentTree

SECTION_LEVELS = {"document", "body", "chapter", "section", "subsection", "story", "appendix", "guide", "preface", "table_region", "sheet"}
UNIT_LEVELS = {"paragraph_group", "table_region", "sheet", "paragraph", "list", "quote", "code", "table"}


def build_section_cards(tree: DocumentTree) -> dict[str, SectionCard]:
    unit_cards = build_unit_cards(tree)
    units_by_parent: dict[str, list[str]] = {}
    for unit in unit_cards.values():
        if unit.parent_section_id:
            units_by_parent.setdefault(unit.parent_section_id, []).append(unit.unit_id)

    cards: dict[str, SectionCard] = {}
    for node in sorted(tree.nodes.values(), key=lambda item: (item.start_order is None, item.start_order or 0, item.node_id)):
        if node.level not in SECTION_LEVELS:
            continue
        text = _node_text(tree, node, include_descendants=True)
        beginning, middle, ending = _previews(text)
        tokens = tokenize(text)
        section_id = section_id_for_node(node.node_id)
        cards[section_id] = SectionCard(
            section_id=section_id,
            document_id=tree.document_id,
            node_id=node.node_id,
            title=node.title,
            title_path=_title_path(tree, node.node_id),
            level=node.level,
            start_page=node.start_page,
            end_page=node.end_page,
            start_order=node.start_order,
            end_order=node.end_order,
            unit_ids=units_by_parent.get(section_id, []),
            block_ids=node.block_ids,
            preview_beginning=beginning,
            preview_middle=middle,
            preview_ending=ending,
            top_terms=top_terms(text),
            char_count=len(text),
            token_count=len(tokens),
            metadata={"llm_call_count": 0},
        )
    return cards


def build_unit_cards(tree: DocumentTree) -> dict[str, UnitCard]:
    unit_nodes = [
        node
        for node in tree.nodes.values()
        if node.level in UNIT_LEVELS and not node.children_ids and _node_text(tree, node, include_descendants=False).strip()
    ]
    unit_nodes.sort(key=lambda node: (node.start_order is None, node.start_order or 0, node.node_id))
    cards: dict[str, UnitCard] = {}
    for index, node in enumerate(unit_nodes):
        text = _node_text(tree, node, include_descendants=False)
        normalized = normalize_text(text)
        tokens = tokenize(normalized)
        unit_id = unit_id_for_node(node.node_id)
        parent_section_id = _nearest_section_id(tree, node.node_id)
        cards[unit_id] = UnitCard(
            unit_id=unit_id,
            document_id=tree.document_id,
            node_id=node.node_id,
            parent_section_id=parent_section_id,
            title=node.title,
            title_path=_title_path(tree, node.node_id),
            text=text,
            normalized_text=normalized,
            start_page=node.start_page,
            end_page=node.end_page,
            start_order=node.start_order,
            end_order=node.end_order,
            prev_unit_id=unit_id_for_node(unit_nodes[index - 1].node_id) if index > 0 else None,
            next_unit_id=unit_id_for_node(unit_nodes[index + 1].node_id) if index + 1 < len(unit_nodes) else None,
            top_terms=top_terms(normalized),
            char_count=len(normalized),
            token_count=len(tokens),
            metadata=_unit_metadata(node),
        )
    return cards


def section_corpus(section_cards: dict[str, SectionCard]) -> dict[str, str]:
    corpus: dict[str, str] = {}
    for section_id, card in section_cards.items():
        parts = [
            card.title or "",
            " ".join(card.title_path),
            card.preview_beginning or "",
            card.preview_middle or "",
            card.preview_ending or "",
            " ".join(card.top_terms),
        ]
        corpus[section_id] = "\n".join(part for part in parts if part)
    return corpus


def unit_corpus(unit_cards: dict[str, UnitCard]) -> dict[str, str]:
    corpus: dict[str, str] = {}
    for unit_id, card in unit_cards.items():
        metadata_terms = _metadata_terms(card.metadata)
        parts = [card.title or "", " ".join(card.title_path), metadata_terms, card.normalized_text, " ".join(card.top_terms)]
        corpus[unit_id] = "\n".join(part for part in parts if part)
    return corpus


def _unit_metadata(node: DocumentNode) -> dict:
    metadata = {"level": node.level, "llm_call_count": 0}
    for key in (
        "block_type",
        "caption",
        "columns",
        "row_count",
        "column_count",
        "table_index",
        "is_table",
        "sheet_name",
        "used_range",
        "sample_rows",
        "source",
    ):
        if key in node.metadata:
            metadata[key] = node.metadata[key]
    return metadata


def _metadata_terms(metadata: dict) -> str:
    parts: list[str] = []
    for key in ("caption", "sheet_name", "used_range"):
        value = metadata.get(key)
        if value:
            parts.append(str(value))
    columns = metadata.get("columns")
    if isinstance(columns, list):
        parts.extend(str(column) for column in columns if column)
    for key in ("row_count", "column_count"):
        if key in metadata:
            parts.append(f"{key}:{metadata[key]}")
    return " ".join(parts)


def section_id_for_node(node_id: str) -> str:
    return f"section:{node_id}"


def unit_id_for_node(node_id: str) -> str:
    return f"unit:{node_id}"


def _node_text(tree: DocumentTree, node: DocumentNode, include_descendants: bool) -> str:
    if include_descendants:
        block_ids = node.block_ids
    else:
        block_ids = node.block_ids
    if node.text and not include_descendants:
        return node.text
    texts = [(tree.blocks[block_id].text or "") for block_id in block_ids if block_id in tree.blocks]
    return "\n\n".join(text for text in texts if text)


def _title_path(tree: DocumentTree, node_id: str) -> list[str]:
    titles: list[str] = []
    current = tree.nodes[node_id]
    while current:
        if current.title:
            titles.append(current.title)
        if current.parent_id is None or current.parent_id not in tree.nodes:
            break
        current = tree.nodes[current.parent_id]
    return list(reversed(titles))


def _nearest_section_id(tree: DocumentTree, node_id: str) -> str | None:
    current = tree.nodes[node_id]
    if current.level in {"table_region", "sheet"}:
        return section_id_for_node(current.node_id)
    while current.parent_id and current.parent_id in tree.nodes:
        current = tree.nodes[current.parent_id]
        if current.level in SECTION_LEVELS:
            return section_id_for_node(current.node_id)
    return None


def _previews(text: str) -> tuple[str | None, str | None, str | None]:
    normalized = normalize_text(text)
    if not normalized:
        return None, None, None
    if len(normalized) <= 1200:
        return normalized, None, None
    beginning = _boundary_prefix(normalized, 1200, min_chars=800)
    middle_start = max(0, len(normalized) // 2 - 300)
    middle = _boundary_window(normalized, middle_start, 700, min_chars=400)
    ending = _boundary_suffix(normalized, 700, min_chars=400)
    return beginning, middle, ending


def boundary_preview(text: str, max_chars: int = 500, min_chars: int = 180) -> str:
    normalized = normalize_text(text)
    if len(normalized) <= max_chars:
        return normalized
    return _boundary_prefix(normalized, max_chars, min_chars=min_chars)


def _boundary_prefix(text: str, max_chars: int, min_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    boundary = _last_sentence_boundary(text, min_chars, max_chars)
    return text[:boundary].strip() if boundary else text[:max_chars].strip()


def _boundary_suffix(text: str, max_chars: int, min_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    start = max(0, len(text) - max_chars)
    boundary = _next_sentence_boundary(text, start, len(text) - min_chars)
    return text[boundary:].strip() if boundary is not None else text[start:].strip()


def _boundary_window(text: str, start: int, max_chars: int, min_chars: int) -> str:
    if start <= 0:
        return _boundary_prefix(text, max_chars, min_chars)
    start_boundary = _next_sentence_boundary(text, start, min(start + 160, len(text) - min_chars))
    window_start = start_boundary if start_boundary is not None else start
    return _boundary_prefix(text[window_start:], max_chars, min_chars)


def _last_sentence_boundary(text: str, min_chars: int, max_chars: int) -> int | None:
    window = text[:max_chars]
    matches = list(re.finditer(r"[。！？!?\.；;]\s*", window))
    for match in reversed(matches):
        if match.end() >= min_chars:
            return match.end()
    paragraph_break = window.rfind("\n\n")
    if paragraph_break >= min_chars:
        return paragraph_break
    return None


def _next_sentence_boundary(text: str, start: int, max_start: int) -> int | None:
    if start <= 0:
        return 0
    window = text[start:max_start]
    match = re.search(r"[。！？!?\.；;]\s*", window)
    if match:
        return start + match.end()
    paragraph_break = text.find("\n\n", start, max_start)
    return paragraph_break + 2 if paragraph_break >= 0 else None
