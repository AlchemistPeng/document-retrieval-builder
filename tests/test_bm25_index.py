from app.indexing.bm25_index import BM25Index


def test_bm25_index_build_and_search(tmp_path):
    index = BM25Index(item_type="unit", source="bm25_units")
    index.build({"u1": "语言 时间 感知", "u2": "表格 索引 检索"})
    results = index.search("语言", top_k=1)
    assert results
    assert results[0].item_id == "u1"
    path = tmp_path / "bm25.pkl"
    index.save(str(path))
    loaded = BM25Index.load(str(path))
    assert loaded.search("检索", top_k=1)[0].item_id == "u2"
