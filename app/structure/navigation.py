from __future__ import annotations

from app.models.tree import DocumentTree


def build_navigation(tree: DocumentTree) -> None:
    ordered_nodes: list[str] = []

    def preorder(node_id: str) -> None:
        ordered_nodes.append(node_id)
        for child_id in tree.nodes[node_id].children_ids:
            preorder(child_id)

    preorder(tree.root_id)
    for index, node_id in enumerate(ordered_nodes):
        node = tree.nodes[node_id]
        node.prev_id = ordered_nodes[index - 1] if index > 0 else None
        node.next_id = ordered_nodes[index + 1] if index + 1 < len(ordered_nodes) else None

    for node in tree.nodes.values():
        for index, child_id in enumerate(node.children_ids):
            child = tree.nodes[child_id]
            child.sibling_prev_id = node.children_ids[index - 1] if index > 0 else None
            child.sibling_next_id = node.children_ids[index + 1] if index + 1 < len(node.children_ids) else None

    readable = [
        node_id
        for node_id in ordered_nodes
        if not tree.nodes[node_id].children_ids and tree.nodes[node_id].level != "document"
    ]
    readable.sort(key=lambda node_id: (tree.nodes[node_id].start_order is None, tree.nodes[node_id].start_order or 0))
    for index, node_id in enumerate(readable):
        node = tree.nodes[node_id]
        node.reading_prev_id = readable[index - 1] if index > 0 else None
        node.reading_next_id = readable[index + 1] if index + 1 < len(readable) else None
