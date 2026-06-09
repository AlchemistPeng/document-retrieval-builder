from __future__ import annotations

from app.parsers.inline_query_parser import parse_inline_query


def test_inline_query_parser_builds_blocks_for_headings_and_protected_content():
    query = """# 接口异常分析

背景说明段落。

```json
{"error": "timeout", "status": 504}
```

| name | value |
| --- | --- |
| status | failed |
"""

    blocks = parse_inline_query(query, document_id="inline_doc")

    assert blocks[0].block_type == "heading"
    assert blocks[0].heading_level == 1
    assert any(block.block_type == "paragraph" and "背景说明" in (block.text or "") for block in blocks)
    code = next(block for block in blocks if block.block_type == "code")
    assert code.metadata["protected"] is True
    table = next(block for block in blocks if block.block_type == "table")
    assert table.metadata["is_table"] is True
    assert table.metadata["row_count"] == 3
