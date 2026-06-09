from __future__ import annotations

from pathlib import Path

from app.models.tree import DocumentTree


def extract_toc(file_path: str) -> list[dict]:
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        from app.parsers.pdf_parser import PDFParser

        return PDFParser.extract_outline(file_path)
    return []


def build_toc_dict(tree: DocumentTree) -> dict:
    root = tree.nodes[tree.root_id]
    items = []

    def visit(node_id: str, depth: int) -> None:
        node = tree.nodes[node_id]
        if node.title and node.level in {"document", "chapter", "section", "subsection", "story", "appendix", "guide", "preface"}:
            items.append(
                {
                    "node_id": node.node_id,
                    "depth": depth,
                    "level": node.level,
                    "title": node.title,
                    "start_page": node.start_page,
                    "end_page": node.end_page,
                }
            )
        for child_id in node.children_ids:
            visit(child_id, depth + 1)

    visit(root.node_id, 0)
    return {"items": items}
