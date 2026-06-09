from app.indexing.cards import boundary_preview, build_section_cards, build_unit_cards
from app.models.block import RawBlock
from app.structure.tree_builder import DocumentTreeBuilder


def _tree():
    blocks = [
        RawBlock(block_id="b1", document_id="doc", order=0, text="Title", block_type="heading", heading_level=1),
        RawBlock(block_id="b2", document_id="doc", order=1, text="语言 时间 感知 文档 检索", block_type="paragraph"),
    ]
    return DocumentTreeBuilder().build(blocks, "doc", "/tmp/sample.md", "md", title="Sample")


def test_section_card_builder():
    cards = build_section_cards(_tree())
    assert cards
    assert any(card.level == "chapter" for card in cards.values())
    assert all(card.metadata["llm_call_count"] == 0 for card in cards.values())


def test_unit_card_builder():
    cards = build_unit_cards(_tree())
    assert cards
    unit = next(iter(cards.values()))
    assert "语言" in unit.text
    assert unit.char_count > 0


def test_boundary_preview_prefers_sentence_end():
    text = "第一句话包含完整的信息，应该在这里结束。第二句话还没有讲完，所以不应该被切到一半。第三句话作为补充。"
    preview = boundary_preview(text, max_chars=32, min_chars=10)
    assert preview == "第一句话包含完整的信息，应该在这里结束。"


def test_unit_card_preserves_table_metadata():
    blocks = [
        RawBlock(
            block_id="b1",
            document_id="doc",
            order=0,
            text="| 单位 | 本月 |\n| --- | --- |\n| 总调 | 0 |",
            block_type="table_region",
            metadata={"caption": "表1-1 运行指标", "is_table": True, "row_count": 2, "column_count": 2, "columns": ["单位", "本月"]},
        )
    ]
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/table.pdf", "pdf", title="Table")
    unit = next(iter(build_unit_cards(tree).values()))
    assert unit.title == "表1-1 运行指标"
    assert unit.metadata["is_table"] is True
    assert unit.metadata["row_count"] == 2
    assert unit.metadata["columns"] == ["单位", "本月"]
