from pathlib import Path
from types import SimpleNamespace

import pytest

from app.indexing.embedding_index import EmbeddingIndex, get_embedding_device


def test_embedding_device_selection():
    assert get_embedding_device() in {"mps", "cuda", "cpu"}


def test_embedding_index_build_and_search(tmp_path):
    model_path = Path(__file__).parents[1] / "models" / "bge-m3"
    if not model_path.exists():
        pytest.skip("models/bge-m3 not found")
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("torch")
    index = EmbeddingIndex(item_type="unit", source="embedding_units", model_path=str(model_path))
    index.build({"u1": "语言 时间 感知", "u2": "表格 索引 检索"}, model_path=str(model_path), batch_size=2)
    results = index.search("语言", top_k=1)
    assert results
    assert index.vectors is not None


class FakeEmbeddings:
    def create(self, model: str, input: list[str]):
        data = []
        for text in input:
            if "语言" in text:
                vector = [1.0, 0.0, 0.0]
            elif "表格" in text:
                vector = [0.0, 1.0, 0.0]
            else:
                vector = [0.0, 0.0, 1.0]
            data.append(SimpleNamespace(embedding=vector))
        return SimpleNamespace(data=data)


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.embeddings = FakeEmbeddings()


def test_openai_embedding_index_build_save_load_and_search(tmp_path):
    index = EmbeddingIndex(
        item_type="unit",
        source="embedding_units",
        provider="openai",
        model_name="jina-embeddings-v3",
        api_key="test-key",
        openai_client=FakeOpenAIClient(),
    )
    index.build({"u1": "语言 时间 感知", "u2": "表格 索引 检索"}, batch_size=2)
    assert index.vectors is not None
    assert index.search("语言", top_k=1)[0].item_id == "u1"

    path = tmp_path / "embedding_units.npz"
    index.save(str(path))
    loaded = EmbeddingIndex.load(str(path), api_key="test-key")
    loaded._openai_client = FakeOpenAIClient()
    assert loaded.provider == "openai"
    assert loaded.model_name == "jina-embeddings-v3"
    assert loaded.search("表格", top_k=1)[0].item_id == "u2"
