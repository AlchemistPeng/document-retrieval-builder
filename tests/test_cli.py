from typer.testing import CliRunner

from app.cli import app


def test_cli_build_tree_markdown(tmp_path):
    runner = CliRunner()
    input_path = tmp_path / "sample.md"
    output_path = tmp_path / "tree.json"
    input_path.write_text("# 标题\n\n语言 时间 感知\n", encoding="utf-8")
    result = runner.invoke(app, ["build-tree", str(input_path), "--out", str(output_path)])
    assert result.exit_code == 0, result.output
    assert output_path.exists()
    assert '"llm_call_count":0' in output_path.read_text(encoding="utf-8").replace(" ", "")


def test_cli_build_index_no_embeddings(tmp_path):
    runner = CliRunner()
    input_path = tmp_path / "sample.md"
    tree_path = tmp_path / "tree.json"
    index_dir = tmp_path / "index"
    input_path.write_text("# 标题\n\n语言 时间 感知\n", encoding="utf-8")
    result = runner.invoke(app, ["build-tree", str(input_path), "--out", str(tree_path)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["build-index", str(tree_path), "--out-dir", str(index_dir), "--no-embeddings"])
    assert result.exit_code == 0, result.output
    manifest_path = index_dir / "retrieval_index_manifest.json"
    assert manifest_path.exists()
    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert '"llm_call_count":0' in manifest_text.replace(" ", "")
    assert '"embeddings_enabled":false' in manifest_text.replace(" ", "")
