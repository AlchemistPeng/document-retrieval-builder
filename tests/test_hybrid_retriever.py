from app.indexing.retrieval_index_builder import build_retrieval_index
from app.models.block import RawBlock
from app.search.hybrid_ranker import HybridRetriever
from app.structure.tree_builder import DocumentTreeBuilder


def test_hybrid_retriever_with_bm25_only(tmp_path):
    blocks = [
        RawBlock(block_id="b1", document_id="doc", order=0, text="语言与时间", block_type="heading", heading_level=1),
        RawBlock(block_id="b2", document_id="doc", order=1, text="语言 时间 感知 文档 检索", block_type="paragraph"),
        RawBlock(block_id="b3", document_id="doc", order=2, text="另一个段落包含 表格 索引", block_type="paragraph"),
    ]
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/sample.md", "md", title="Sample")
    build_retrieval_index(tree, str(tmp_path), build_embeddings=False)
    retriever = HybridRetriever.load(str(tmp_path))
    results = retriever.search("语言 时间", top_k=5)
    assert results
    assert results[0].score > 0
