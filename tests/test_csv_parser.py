from app.parsers.csv_parser import CSVParser


def test_csv_parser(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("name,score\nAlice,10\nBob,8\n", encoding="utf-8")
    blocks = CSVParser().parse(str(path), document_id="doc")
    assert len(blocks) == 1
    block = blocks[0]
    assert block.block_type == "table_region"
    assert block.metadata["columns"] == ["name", "score"]
    assert block.metadata["row_count"] == 2
    assert block.metadata["column_count"] == 2
