from __future__ import annotations

from pathlib import Path

from app.models.retrieval import RetrievalIndexManifest
from app.models.tree import DocumentTree


def save_tree(tree: DocumentTree, path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.metadata["tree_path"] = str(target)
    tree.metadata["llm_call_count"] = 0
    target.write_text(tree.model_dump_json(indent=2), encoding="utf-8")


def load_tree(path: str) -> DocumentTree:
    return DocumentTree.model_validate_json(Path(path).read_text(encoding="utf-8"))


def save_manifest(manifest: RetrievalIndexManifest, path: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest.llm_call_count = 0
    target.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def load_manifest(path: str) -> RetrievalIndexManifest:
    return RetrievalIndexManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))
