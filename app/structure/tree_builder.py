from __future__ import annotations

from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from app.config import LLM_CALL_COUNT, normalize_path
from app.models.block import RawBlock
from app.models.node import DocumentNode
from app.models.tree import DocumentTree
from app.parsers import get_parser_for_path
from app.structure.header_footer_filter import filter_header_footer_candidates, mark_header_footer_candidates
from app.structure.heading_detector import HeadingDetector
from app.structure.navigation import build_navigation
from app.structure.paragraph_grouper import ParagraphGrouper
from app.structure.paragraph_merger import merge_pdf_paragraphs
from app.structure.toc import extract_toc

HEADING_LEVEL_NAMES = {
    1: "chapter",
    2: "section",
    3: "subsection",
    4: "subsection",
    5: "subsection",
    6: "subsection",
}

CONTENT_TYPE_TO_LEVEL = {
    "paragraph": "paragraph",
    "text_line": "paragraph",
    "list": "list",
    "quote": "quote",
    "code": "code",
    "table": "table",
    "table_region": "table_region",
    "sheet": "sheet",
}


def build_document_tree(file_path: str) -> DocumentTree:
    builder = DocumentTreeBuilder()
    return builder.build_from_path(file_path)


class DocumentTreeBuilder:
    def __init__(self) -> None:
        self.heading_detector = HeadingDetector()
        self.paragraph_grouper = ParagraphGrouper()

    def build_from_path(self, file_path: str) -> DocumentTree:
        path = Path(file_path)
        parser = get_parser_for_path(file_path)
        document_id = uuid5(NAMESPACE_URL, normalize_path(file_path)).hex
        blocks = parser.parse(file_path, document_id=document_id)
        source_type = path.suffix.lower().lstrip(".")

        if source_type == "pdf":
            blocks = mark_header_footer_candidates(blocks)
            blocks = merge_pdf_paragraphs(blocks)
            blocks = filter_header_footer_candidates(blocks)

        toc = extract_toc(file_path)
        return self.build(
            blocks=blocks,
            document_id=document_id,
            source_path=normalize_path(file_path),
            source_type=source_type,
            title=path.stem,
            toc=toc,
        )

    def build(
        self,
        blocks: list[RawBlock],
        document_id: str,
        source_path: str,
        source_type: str,
        title: str | None = None,
        toc: list[dict] | None = None,
    ) -> DocumentTree:
        blocks = [block.model_copy(update={"order": index}) for index, block in enumerate(sorted(blocks, key=lambda item: item.order))]
        blocks = self.heading_detector.detect_headings(blocks)
        root = DocumentNode(
            node_id="node_000000",
            document_id=document_id,
            level="document",
            title=title or self._first_title(blocks),
            metadata={"llm_call_count": LLM_CALL_COUNT},
        )
        tree = DocumentTree(
            document_id=document_id,
            title=root.title,
            source_path=source_path,
            source_type=source_type,
            root_id=root.node_id,
            nodes={root.node_id: root},
            blocks={block.block_id: block for block in blocks},
            metadata={"llm_call_count": LLM_CALL_COUNT},
        )

        if toc:
            self._build_from_toc(tree, blocks, toc)
        elif any(block.block_type == "heading" and block.heading_level for block in blocks):
            self._build_from_headings(tree, blocks)
        else:
            self._build_pseudo_sections(tree, blocks)

        self.paragraph_grouper.group_tree(tree)
        self._aggregate_ranges(tree, tree.root_id)
        build_navigation(tree)
        tree.metadata["llm_call_count"] = LLM_CALL_COUNT
        return tree

    def _build_from_headings(self, tree: DocumentTree, blocks: list[RawBlock]) -> None:
        stack: list[tuple[int, str]] = [(0, tree.root_id)]
        for block in blocks:
            if block.block_type == "heading" and block.heading_level:
                level_num = max(1, min(block.heading_level, 6))
                while stack and stack[-1][0] >= level_num:
                    stack.pop()
                parent_id = stack[-1][1] if stack else tree.root_id
                node = self._make_node(
                    tree,
                    level=HEADING_LEVEL_NAMES.get(level_num, "section"),
                    title=(block.text or "").strip(),
                    parent_id=parent_id,
                    block_ids=[block.block_id],
                    text=None,
                    metadata={"heading_level": level_num},
                )
                tree.nodes[parent_id].children_ids.append(node.node_id)
                stack.append((level_num, node.node_id))
            else:
                parent_id = stack[-1][1] if stack else tree.root_id
                self._append_content_node(tree, block, parent_id)

    def _build_from_toc(self, tree: DocumentTree, blocks: list[RawBlock], toc: list[dict]) -> None:
        stack: list[tuple[int, str]] = [(0, tree.root_id)]
        toc_nodes: list[tuple[int, int, str, str]] = []
        for item in toc:
            level_num = max(1, min(int(item.get("level") or 1), 6))
            while stack and stack[-1][0] >= level_num:
                stack.pop()
            parent_id = stack[-1][1] if stack else tree.root_id
            node = self._make_node(
                tree,
                level=HEADING_LEVEL_NAMES.get(level_num, "section"),
                title=str(item.get("title") or "").strip(),
                parent_id=parent_id,
                metadata={"toc_page": item.get("page"), "heading_level": level_num, "source": "toc"},
            )
            tree.nodes[parent_id].children_ids.append(node.node_id)
            stack.append((level_num, node.node_id))
            toc_nodes.append((int(item.get("page") or 1), level_num, node.node_id, node.title or ""))

        toc_nodes.sort(key=lambda item: (item[0], item[1]))
        for block in blocks:
            page = block.page_start or 1
            target_id = tree.root_id
            for toc_page, _, node_id, toc_title in toc_nodes:
                if toc_page <= page:
                    target_id = node_id
                else:
                    break
            if _same_title(block.text, tree.nodes[target_id].title):
                tree.nodes[target_id].block_ids.append(block.block_id)
            else:
                self._append_content_node(tree, block, target_id)

    def _build_pseudo_sections(self, tree: DocumentTree, blocks: list[RawBlock]) -> None:
        if not blocks:
            return
        if all(block.block_type in {"table_region", "sheet"} for block in blocks):
            for block in blocks:
                self._append_content_node(tree, block, tree.root_id)
            return

        pages = sorted({block.page_start for block in blocks if block.page_start is not None})
        if len(pages) > 1:
            page_nodes: dict[int, str] = {}
            for page in pages:
                node = self._make_node(tree, level="section", title=f"Page {page}", parent_id=tree.root_id)
                tree.nodes[tree.root_id].children_ids.append(node.node_id)
                page_nodes[page] = node.node_id
            for block in blocks:
                self._append_content_node(tree, block, page_nodes.get(block.page_start or pages[0], tree.root_id))
            return

        current_section = self._make_node(tree, level="section", title="Part 001", parent_id=tree.root_id)
        tree.nodes[tree.root_id].children_ids.append(current_section.node_id)
        char_count = 0
        part_index = 1
        for block in blocks:
            text_len = len(block.text or "")
            if char_count >= 3000 and text_len:
                part_index += 1
                current_section = self._make_node(tree, level="section", title=f"Part {part_index:03d}", parent_id=tree.root_id)
                tree.nodes[tree.root_id].children_ids.append(current_section.node_id)
                char_count = 0
            self._append_content_node(tree, block, current_section.node_id)
            char_count += text_len

    def _append_content_node(self, tree: DocumentTree, block: RawBlock, parent_id: str) -> DocumentNode:
        level = CONTENT_TYPE_TO_LEVEL.get(block.block_type, "paragraph")
        title = None
        if level in {"table_region", "sheet"}:
            title = block.metadata.get("caption") or block.metadata.get("sheet_name") or block.metadata.get("title") or "Table Region"
        metadata = {"block_type": block.block_type}
        metadata.update({key: value for key, value in block.metadata.items() if key in _NODE_METADATA_KEYS})
        node = self._make_node(
            tree,
            level=level,
            title=title,
            parent_id=parent_id,
            block_ids=[block.block_id],
            text=block.text,
            metadata=metadata,
        )
        node.start_order = block.order
        node.end_order = block.order
        node.start_page = block.page_start
        node.end_page = block.page_end
        tree.nodes[parent_id].children_ids.append(node.node_id)
        return node

    def _make_node(
        self,
        tree: DocumentTree,
        level: str,
        parent_id: str | None,
        title: str | None = None,
        block_ids: list[str] | None = None,
        text: str | None = None,
        metadata: dict | None = None,
    ) -> DocumentNode:
        node_id = self._next_node_id(tree)
        node = DocumentNode(
            node_id=node_id,
            document_id=tree.document_id,
            parent_id=parent_id,
            level=level,
            title=title,
            text=text,
            block_ids=block_ids or [],
            metadata=metadata or {},
        )
        tree.nodes[node_id] = node
        return node

    def _next_node_id(self, tree: DocumentTree) -> str:
        index = len(tree.nodes)
        while True:
            node_id = f"node_{index:06d}"
            if node_id not in tree.nodes:
                return node_id
            index += 1

    def _aggregate_ranges(self, tree: DocumentTree, node_id: str) -> list[str]:
        node = tree.nodes[node_id]
        block_ids: list[str] = []
        for block_id in node.block_ids:
            if block_id not in block_ids:
                block_ids.append(block_id)
        for child_id in node.children_ids:
            for block_id in self._aggregate_ranges(tree, child_id):
                if block_id not in block_ids:
                    block_ids.append(block_id)
        node.block_ids = block_ids
        orders = [tree.blocks[block_id].order for block_id in block_ids if block_id in tree.blocks]
        pages = [
            page
            for block_id in block_ids
            if block_id in tree.blocks
            for page in (tree.blocks[block_id].page_start, tree.blocks[block_id].page_end)
            if page is not None
        ]
        if orders:
            node.start_order = min(orders)
            node.end_order = max(orders)
        if pages:
            node.start_page = min(pages)
            node.end_page = max(pages)
        return block_ids

    def _first_title(self, blocks: list[RawBlock]) -> str | None:
        for block in blocks:
            if block.block_type == "heading" and block.text:
                return block.text.strip()
        return None


def _same_title(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    return " ".join(left.split()).strip().lower() == " ".join(right.split()).strip().lower()


_NODE_METADATA_KEYS = {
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
}
