from app.models.block import RawBlock
from app.structure.tree_builder import DocumentTreeBuilder


def test_tree_builder_stack_logic():
    blocks = [
        RawBlock(block_id="b1", document_id="doc", order=0, text="Chapter", block_type="heading", heading_level=1),
        RawBlock(block_id="b2", document_id="doc", order=1, text="Intro text", block_type="paragraph"),
        RawBlock(block_id="b3", document_id="doc", order=2, text="Section", block_type="heading", heading_level=2),
        RawBlock(block_id="b4", document_id="doc", order=3, text="Detail text", block_type="paragraph"),
        RawBlock(block_id="b5", document_id="doc", order=4, text="Next Chapter", block_type="heading", heading_level=1),
    ]
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/sample.md", "md", title="Sample")
    root = tree.nodes[tree.root_id]
    assert len(root.children_ids) == 2
    chapter = tree.nodes[root.children_ids[0]]
    assert chapter.title == "Chapter"
    assert tree.nodes[chapter.children_ids[1]].title == "Section"
    assert tree.metadata["llm_call_count"] == 0
