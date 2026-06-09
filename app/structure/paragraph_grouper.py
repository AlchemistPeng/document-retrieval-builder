from __future__ import annotations

from app.config import (
    PARAGRAPH_GROUP_MAX_CHARS,
    PARAGRAPH_GROUP_MIN_CHARS,
    PARAGRAPH_GROUP_TARGET_CHARS,
    RETRIEVAL_MAX_UNITS_PER_PAGE,
)
from app.models.node import DocumentNode
from app.models.tree import DocumentTree

CONTENT_LEVELS = {"paragraph", "list", "quote", "code", "table"}
GROUP_PARENT_LEVELS = {"document", "body", "chapter", "section", "subsection", "story", "appendix", "guide", "preface"}


class ParagraphGrouper:
    def __init__(
        self,
        target_chars: int = PARAGRAPH_GROUP_TARGET_CHARS,
        min_chars: int = PARAGRAPH_GROUP_MIN_CHARS,
        max_chars: int = PARAGRAPH_GROUP_MAX_CHARS,
        max_units_per_page: int = RETRIEVAL_MAX_UNITS_PER_PAGE,
    ) -> None:
        self.target_chars = target_chars
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.max_units_per_page = max_units_per_page

    def group_tree(self, tree: DocumentTree) -> DocumentTree:
        for node_id in list(tree.nodes):
            node = tree.nodes.get(node_id)
            if node is None or node.level not in GROUP_PARENT_LEVELS:
                continue
            node.children_ids = self._group_children(tree, node)
        return tree

    def _group_children(self, tree: DocumentTree, parent: DocumentNode) -> list[str]:
        new_children: list[str] = []
        buffer: list[str] = []

        def flush() -> None:
            nonlocal buffer
            if not buffer:
                return
            groups = self._make_groups(tree, parent, buffer)
            new_children.extend(groups)
            buffer = []

        for child_id in parent.children_ids:
            child = tree.nodes.get(child_id)
            if child is not None and self._is_content_leaf(child):
                buffer.append(child_id)
            else:
                flush()
                new_children.append(child_id)
        flush()
        return new_children

    def _make_groups(self, tree: DocumentTree, parent: DocumentNode, child_ids: list[str]) -> list[str]:
        total_chars = sum(len(self._node_text(tree, tree.nodes[child_id])) for child_id in child_ids)
        page_pressure = self._has_page_pressure(tree, child_ids)
        if total_chars < self.target_chars and not page_pressure:
            return child_ids

        chunks: list[list[str]] = []
        for run in self._page_runs(tree, child_ids):
            chunks.extend(self._chunk_run(tree, run))

        if not page_pressure and len(chunks) == 1 and len(chunks[0]) == len(child_ids):
            return child_ids
        if not page_pressure and len(chunks) == len(child_ids) and all(chunk == [child_id] for chunk, child_id in zip(chunks, child_ids)):
            return child_ids

        group_ids: list[str] = []
        for index, chunk in enumerate(chunks, start=1):
            node_id = self._next_node_id(tree)
            texts = [self._node_text(tree, tree.nodes[child_id]) for child_id in chunk]
            block_ids: list[str] = []
            for child_id in chunk:
                for block_id in tree.nodes[child_id].block_ids:
                    if block_id not in block_ids:
                        block_ids.append(block_id)
            title = f"{parent.title or '未命名章节'} · 片段 {index:03d}"
            tree.nodes[node_id] = DocumentNode(
                node_id=node_id,
                document_id=tree.document_id,
                parent_id=parent.node_id,
                level="paragraph_group",
                title=title,
                text="\n\n".join(text for text in texts if text),
                block_ids=block_ids,
                metadata={
                    "source_node_ids": chunk,
                    "generated": "paragraph_grouper",
                    "max_units_per_page": self.max_units_per_page,
                    "sentence_boundary_preserved": True,
                },
            )
            group_ids.append(node_id)
            for child_id in chunk:
                tree.nodes.pop(child_id, None)
        return group_ids

    def _is_content_leaf(self, node: DocumentNode) -> bool:
        return node.level in CONTENT_LEVELS and not node.children_ids

    def _has_page_pressure(self, tree: DocumentTree, child_ids: list[str]) -> bool:
        page_counts: dict[int, int] = {}
        for child_id in child_ids:
            node = tree.nodes[child_id]
            if node.start_page is None:
                continue
            page_counts[node.start_page] = page_counts.get(node.start_page, 0) + 1
        return any(count > self.max_units_per_page for count in page_counts.values())

    def _page_runs(self, tree: DocumentTree, child_ids: list[str]) -> list[list[str]]:
        runs: list[list[str]] = []
        current: list[str] = []
        current_page: int | None = None
        has_page_info = any(tree.nodes[child_id].start_page is not None for child_id in child_ids)
        if not has_page_info:
            return [child_ids]

        for child_id in child_ids:
            page = tree.nodes[child_id].start_page
            if current and page != current_page:
                runs.append(current)
                current = []
            current.append(child_id)
            current_page = page
        if current:
            runs.append(current)
        return runs

    def _chunk_run(self, tree: DocumentTree, child_ids: list[str]) -> list[list[str]]:
        if len(child_ids) <= 1:
            return [child_ids]

        total_chars = sum(len(self._node_text(tree, tree.nodes[child_id])) for child_id in child_ids)
        page = tree.nodes[child_ids[0]].start_page
        same_page = page is not None and all(tree.nodes[child_id].start_page == page for child_id in child_ids)
        if total_chars < self.target_chars and (not same_page or len(child_ids) <= self.max_units_per_page):
            return [[child_id] for child_id in child_ids]

        desired_chunks = max(1, _ceil_div(max(total_chars, 1), self.target_chars))
        if same_page:
            if len(child_ids) > self.max_units_per_page:
                desired_chunks = max(desired_chunks, 1)
            desired_chunks = min(desired_chunks, self.max_units_per_page)
        desired_chunks = min(desired_chunks, len(child_ids))

        soft_target = max(self.min_chars, _ceil_div(max(total_chars, 1), desired_chunks))
        chunks: list[list[str]] = []
        current: list[str] = []
        current_chars = 0
        for child_id in child_ids:
            child_chars = len(self._node_text(tree, tree.nodes[child_id]))
            should_flush = (
                current
                and len(chunks) < desired_chunks - 1
                and current_chars >= self.min_chars
                and current_chars + child_chars > soft_target
            )
            if should_flush:
                chunks.append(current)
                current = []
                current_chars = 0
            current.append(child_id)
            current_chars += child_chars
        if current:
            chunks.append(current)
        return self._merge_small_tail(tree, chunks)

    def _merge_small_tail(self, tree: DocumentTree, chunks: list[list[str]]) -> list[list[str]]:
        if len(chunks) <= 1:
            return chunks
        tail = chunks[-1]
        tail_chars = sum(len(self._node_text(tree, tree.nodes[node_id])) for node_id in tail)
        previous_chars = sum(len(self._node_text(tree, tree.nodes[node_id])) for node_id in chunks[-2])
        if tail_chars < self.min_chars and previous_chars + tail_chars <= max(self.max_chars, self.target_chars):
            chunks[-2].extend(tail)
            chunks.pop()
        return chunks

    def _node_text(self, tree: DocumentTree, node: DocumentNode) -> str:
        if node.text:
            return node.text
        return "\n".join((tree.blocks[block_id].text or "") for block_id in node.block_ids if block_id in tree.blocks)

    def _next_node_id(self, tree: DocumentTree) -> str:
        index = len(tree.nodes)
        while True:
            node_id = f"node_{index:06d}"
            if node_id not in tree.nodes:
                return node_id
            index += 1


def _ceil_div(left: int, right: int) -> int:
    return -(-left // right)
