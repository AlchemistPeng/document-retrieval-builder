from app.parsers.markdown_parser import MarkdownParser


def test_markdown_parser(tmp_path):
    path = tmp_path / "sample.md"
    path.write_text("# Title\n\nParagraph text.\n\n## Child\n\n- one\n- two\n", encoding="utf-8")
    blocks = MarkdownParser().parse(str(path), document_id="doc")
    assert [block.block_type for block in blocks] == ["heading", "paragraph", "heading", "list"]
    assert blocks[0].heading_level == 1
    assert blocks[2].heading_level == 2
