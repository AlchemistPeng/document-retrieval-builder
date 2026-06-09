from app.models.block import RawBlock
from app.indexing.cards import build_unit_cards
from app.structure.tree_builder import DocumentTreeBuilder


def test_paragraph_grouper_creates_groups():
    blocks = [RawBlock(block_id="h", document_id="doc", order=0, text="Long Section", block_type="heading", heading_level=1)]
    for index in range(1, 8):
        blocks.append(
            RawBlock(
                block_id=f"b{index}",
                document_id="doc",
                order=index,
                text=("这是一个用于测试自然段分组的长段落。" * 12),
                block_type="paragraph",
            )
        )
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/long.md", "md", title="Long")
    groups = [node for node in tree.nodes.values() if node.level == "paragraph_group"]
    assert groups
    assert all(group.title and "片段" in group.title for group in groups)
    assert all(group.block_ids for group in groups)


def test_paragraph_grouper_soft_caps_units_per_page():
    blocks = [RawBlock(block_id="h", document_id="doc", order=0, text="Page Section", block_type="heading", heading_level=1)]
    for index in range(1, 9):
        blocks.append(
            RawBlock(
                block_id=f"b{index}",
                document_id="doc",
                order=index,
                text=f"这是页面中的第{index}个自然段，用于测试同页合并。",
                block_type="paragraph",
                page_start=1,
                page_end=1,
            )
        )
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/page.md", "md", title="Page")
    units = build_unit_cards(tree)
    page_one_units = [unit for unit in units.values() if unit.start_page == 1]
    assert 0 < len(page_one_units) <= 5
    assert "".join(unit.text for unit in page_one_units).count("自然段") == 8
