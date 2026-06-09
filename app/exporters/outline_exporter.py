from __future__ import annotations

from app.models.tree import DocumentTree


def export_outline(tree: DocumentTree) -> str:
    lines: list[str] = []

    def visit(node_id: str, depth: int) -> None:
        node = tree.nodes[node_id]
        if node.title:
            lines.append(f"{'  ' * depth}- {node.title} [{node.level}]")
        for child_id in node.children_ids:
            visit(child_id, depth + 1)

    visit(tree.root_id, 0)
    return "\n".join(lines)
