from app.models.block import RawBlock
from app.parsers.pdf_parser import _normalize_table_rows, _table_to_markdown
from app.structure.paragraph_merger import merge_pdf_paragraphs


def test_pdf_table_rows_to_markdown():
    rows = _normalize_table_rows([["单位", "本月", "本年"], ["超高压", 0, 7], ["总调", None, "/"]])
    text = _table_to_markdown(rows, caption="表1-1 南方电网自动化运行关键指标统计表（一）", page_index=2)
    assert "表格: 表1-1 南方电网自动化运行关键指标统计表（一）" in text
    assert "页码: 2" in text
    assert "| 单位 | 本月 | 本年 |" in text
    assert "| 超高压 | 0 | 7 |" in text
    assert "| 总调 |  | / |" in text


def test_pdf_paragraph_merger_keeps_table_region_atomic():
    blocks = [
        RawBlock(block_id="b1", document_id="doc", order=0, text="运行情况如下。", block_type="text_line", page_start=1, page_end=1),
        RawBlock(
            block_id="b2",
            document_id="doc",
            order=1,
            text="| 单位 | 本月 |\n| --- | --- |\n| 总调 | 0 |",
            block_type="table_region",
            page_start=1,
            page_end=1,
            metadata={"caption": "表1-1", "is_table": True},
        ),
        RawBlock(block_id="b3", document_id="doc", order=2, text="表后继续说明。", block_type="text_line", page_start=1, page_end=1),
    ]
    merged = merge_pdf_paragraphs(blocks)
    assert [block.block_type for block in merged] == ["paragraph", "table_region", "paragraph"]
    assert merged[1].metadata["is_table"] is True
