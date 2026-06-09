from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from app.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_API_KEY_ENV,
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    LLM_API_KEY_ENV,
    resolve_llm_api_key,
)
from app.exporters.json_exporter import load_tree, save_tree
from app.indexing.cards import boundary_preview
from app.indexing.retrieval_index_builder import build_retrieval_index
from app.llm.client import OpenAICompatibleLLM
from app.llm.reader import LLMDocumentReader
from app.search.hybrid_ranker import HybridRetriever
from app.structure.tree_builder import build_document_tree

app = typer.Typer(help="Build DocumentTree and local retrieval indexes without LLM calls.")
console = Console()


@app.command("build-tree")
def build_tree_command(
    input_path: Path = typer.Argument(..., exists=True, readable=True),
    out: Path = typer.Option(..., "--out", help="Output tree.json path."),
) -> None:
    tree = build_document_tree(str(input_path))
    save_tree(tree, str(out))
    console.print(f"[green]DocumentTree written:[/] {out}")
    console.print(f"nodes={len(tree.nodes)} blocks={len(tree.blocks)} llm_call_count={tree.metadata.get('llm_call_count', 0)}")


@app.command("build-index")
def build_index_command(
    tree_json: Path = typer.Argument(..., exists=True, readable=True),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output index directory."),
    embedding_provider: str = typer.Option(DEFAULT_EMBEDDING_PROVIDER, "--embedding-provider", help="Embedding provider: local or openai."),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Local model path or OpenAI-compatible embedding model name."),
    embedding_base_url: str | None = typer.Option(None, "--embedding-base-url", help="OpenAI-compatible embedding API base URL."),
    embedding_api_key_env: str = typer.Option(DEFAULT_EMBEDDING_API_KEY_ENV, "--embedding-api-key-env", help="Environment variable for embedding API key."),
    no_embeddings: bool = typer.Option(False, "--no-embeddings", help="Skip local embedding index build."),
    batch_size: int = typer.Option(DEFAULT_BATCH_SIZE, "--batch-size"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    _validate_embedding_provider(embedding_provider)
    tree = load_tree(str(tree_json))
    tree.metadata["tree_path"] = str(tree_json)
    try:
        manifest = build_retrieval_index(
            tree,
            output_dir=str(out_dir),
            embedding_model_path=embedding_model,
            embedding_provider=embedding_provider,
            embedding_base_url=embedding_base_url,
            embedding_api_key_env=embedding_api_key_env,
            build_embeddings=not no_embeddings,
            batch_size=batch_size,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if debug:
        console.print(manifest.model_dump())
    console.print(f"[green]RetrievalIndex written:[/] {out_dir}")
    console.print(
        f"sections={len(manifest.section_cards)} units={len(manifest.unit_cards)} "
        f"embeddings_enabled={manifest.indexes.get('embeddings_enabled')} llm_call_count={manifest.llm_call_count}"
    )


@app.command("build")
def build_command(
    input_path: Path = typer.Argument(..., exists=True, readable=True),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory."),
    embedding_provider: str = typer.Option(DEFAULT_EMBEDDING_PROVIDER, "--embedding-provider", help="Embedding provider: local or openai."),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Local model path or OpenAI-compatible embedding model name."),
    embedding_base_url: str | None = typer.Option(None, "--embedding-base-url", help="OpenAI-compatible embedding API base URL."),
    embedding_api_key_env: str = typer.Option(DEFAULT_EMBEDDING_API_KEY_ENV, "--embedding-api-key-env", help="Environment variable for embedding API key."),
    no_embeddings: bool = typer.Option(False, "--no-embeddings", help="Skip local embedding index build."),
    batch_size: int = typer.Option(DEFAULT_BATCH_SIZE, "--batch-size"),
    debug: bool = typer.Option(False, "--debug"),
) -> None:
    _validate_embedding_provider(embedding_provider)
    out_dir.mkdir(parents=True, exist_ok=True)
    tree_path = out_dir / "tree.json"
    tree = build_document_tree(str(input_path))
    save_tree(tree, str(tree_path))
    tree.metadata["tree_path"] = str(tree_path)
    try:
        manifest = build_retrieval_index(
            tree,
            output_dir=str(out_dir),
            embedding_model_path=embedding_model,
            embedding_provider=embedding_provider,
            embedding_base_url=embedding_base_url,
            embedding_api_key_env=embedding_api_key_env,
            build_embeddings=not no_embeddings,
            batch_size=batch_size,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if debug:
        console.print(manifest.model_dump())
    console.print(f"[green]Build complete:[/] {out_dir}")
    console.print(
        f"tree={tree_path} sections={len(manifest.section_cards)} units={len(manifest.unit_cards)} "
        f"embeddings_enabled={manifest.indexes.get('embeddings_enabled')} llm_call_count={manifest.llm_call_count}"
    )


@app.command("search")
def search_command(
    index_dir: Path = typer.Argument(..., exists=True, file_okay=False, readable=True),
    query: str = typer.Argument(...),
    top_k: int = typer.Option(10, "--top-k"),
    embedding_model: str | None = typer.Option(None, "--embedding-model"),
    embedding_provider: str | None = typer.Option(None, "--embedding-provider", help="Override embedding provider: local or openai."),
    embedding_base_url: str | None = typer.Option(None, "--embedding-base-url", help="OpenAI-compatible embedding API base URL."),
    embedding_api_key_env: str | None = typer.Option(None, "--embedding-api-key-env", help="Environment variable for embedding API key."),
) -> None:
    if embedding_provider:
        _validate_embedding_provider(embedding_provider)
    retriever = HybridRetriever.load(
        str(index_dir),
        embedding_model_path=embedding_model,
        embedding_provider=embedding_provider,
        embedding_base_url=embedding_base_url,
        embedding_api_key_env=embedding_api_key_env,
    )
    try:
        results = retriever.search(query, top_k=top_k)
    except (RuntimeError, ImportError, FileNotFoundError, ValueError) as exc:
        console.print(f"[red]Search failed:[/] {exc}")
        raise typer.Exit(1) from exc
    table = Table(title=f"Search: {query}")
    table.add_column("score", justify="right")
    table.add_column("source")
    table.add_column("type")
    table.add_column("title")
    table.add_column("pages")
    table.add_column("preview")
    for result in results:
        start_page = result.metadata.get("start_page")
        end_page = result.metadata.get("end_page")
        pages = "" if start_page is None else (str(start_page) if start_page == end_page else f"{start_page}-{end_page}")
        preview = boundary_preview(result.text_preview or "", max_chars=120, min_chars=40).replace("\n", " ")
        if result.text_preview and len(result.text_preview) > len(preview):
            preview = f"{preview}..."
        table.add_row(f"{result.score:.4f}", result.source, result.item_type, result.title or "", pages, preview)
    console.print(table)


@app.command("ask")
def ask_command(
    index_dir: Path = typer.Argument(..., exists=True, file_okay=False, readable=True),
    question: str = typer.Argument(...),
    model: str = typer.Option(DEFAULT_LLM_MODEL, "--model", help="OpenAI-compatible chat model name."),
    base_url: str = typer.Option(DEFAULT_LLM_BASE_URL, "--base-url", help="OpenAI-compatible API base URL."),
    api_key_env: str = typer.Option(LLM_API_KEY_ENV, "--api-key-env", help="Environment variable containing the API key."),
    llm_max_tokens: int = typer.Option(4096, "--llm-max-tokens", help="Max tokens for each LLM response."),
    llm_temperature: float = typer.Option(0.1, "--llm-temperature", help="LLM sampling temperature."),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Local model path or OpenAI-compatible embedding model name."),
    embedding_provider: str | None = typer.Option(None, "--embedding-provider", help="Override embedding provider: local or openai."),
    embedding_base_url: str | None = typer.Option(None, "--embedding-base-url", help="OpenAI-compatible embedding API base URL."),
    embedding_api_key_env: str | None = typer.Option(None, "--embedding-api-key-env", help="Environment variable for embedding API key."),
    section_top_k: int = typer.Option(8, "--section-top-k"),
    unit_top_k: int = typer.Option(12, "--unit-top-k"),
    global_fallback_k: int = typer.Option(4, "--global-fallback-k"),
    show_plan: bool = typer.Option(False, "--show-plan"),
    show_trace: bool = typer.Option(False, "--show-trace", help="Print LLM and retrieval stage details."),
    show_context: bool = typer.Option(False, "--show-context", help="Print final evidence context sent to the answer LLM."),
    show_evidence: bool = typer.Option(True, "--show-evidence/--hide-evidence"),
    include_citations: bool = typer.Option(False, "--citations/--no-citations", help="Show [E1] style evidence citations in the final answer."),
    use_section_rerank: bool = typer.Option(False, "--section-rerank/--no-section-rerank", help="Use an LLM call to rerank section candidates."),
    use_evidence_judge: bool = typer.Option(False, "--evidence-judge/--no-evidence-judge", help="Use an LLM call to judge evidence relevance."),
    final_evidence_max_items: int = typer.Option(8, "--final-evidence-max-items", help="Max evidence items sent to final answer generation."),
    answer_context_chars: int = typer.Option(1200, "--answer-context-chars", help="Max characters per evidence item sent to final answer generation."),
) -> None:
    if embedding_provider:
        _validate_embedding_provider(embedding_provider)
    api_key = resolve_llm_api_key(api_key_env=api_key_env)
    if not api_key:
        console.print(
            f"[red]Missing API key. Set app/local_settings.py {api_key_env}/OPENAI_API_KEY/API_KEY "
            f"or export {api_key_env}/OPENAI_API_KEY/API_KEY before running ask.[/]"
        )
        raise typer.Exit(1)
    try:
        llm = OpenAICompatibleLLM(
            api_key=api_key,
            base_url=base_url,
            model=model,
            max_tokens=llm_max_tokens,
            temperature=llm_temperature,
        )
        reader = LLMDocumentReader.load(
            str(index_dir),
            llm_client=llm,
            embedding_model_path=embedding_model,
            embedding_provider=embedding_provider,
            embedding_base_url=embedding_base_url,
            embedding_api_key_env=embedding_api_key_env,
        )
        result = reader.answer(
            question,
            section_top_k=section_top_k,
            unit_top_k=unit_top_k,
            global_fallback_k=global_fallback_k,
            include_citations=include_citations,
            use_section_rerank=use_section_rerank,
            use_evidence_judge=use_evidence_judge,
            final_evidence_max_items=final_evidence_max_items,
            answer_context_chars=answer_context_chars,
        )
    except Exception as exc:
        console.print(f"[red]LLM ask failed:[/] {exc}")
        raise typer.Exit(1) from exc

    console.print(Panel(Markdown(result.answer or "_LLM returned an empty answer._"), title="LLM Final Answer", border_style="green"))
    _print_llm_usage(result.llm_call_count, result.metadata.get("trace", {}))
    _print_truncation_warning(result.metadata.get("trace", {}))
    if show_plan:
        console.print("\n[bold]Query Plan[/]")
        console.print(result.query_plan.model_dump())
    if show_trace or show_context:
        _print_ask_trace(result.metadata.get("trace", {}), show_context=show_context)
    if show_evidence:
        table = Table(title="Evidence")
        table.add_column("id")
        table.add_column("score", justify="right")
        table.add_column("source")
        table.add_column("selected_by")
        table.add_column("pages")
        table.add_column("title_path")
        table.add_column("preview")
        for item in result.evidence:
            pages = "" if item.start_page is None else (str(item.start_page) if item.start_page == item.end_page else f"{item.start_page}-{item.end_page}")
            table.add_row(
                item.evidence_id,
                f"{item.score:.3f}",
                item.source,
                str(item.metadata.get("selected_by") or ""),
                pages,
                " > ".join(item.title_path[-3:]),
                boundary_preview(item.text, max_chars=120, min_chars=40),
            )
        console.print(table)


def _print_llm_usage(llm_call_count: int, trace: dict) -> None:
    table = Table(title="LLM Usage")
    table.add_column("total_calls", justify="right")
    table.add_column("stage")
    table.add_column("finish")
    table.add_column("prompt")
    table.add_column("completion")
    table.add_column("total")
    table.add_column("max")
    stages = [step.get("stage", "") for step in trace.get("llm_steps", [])] if trace else []
    if not stages:
        table.add_row(str(llm_call_count), "n/a", "", "", "", "", "")
    for index, step in enumerate(trace.get("llm_steps", [])):
        metadata = step.get("response_metadata") or {}
        usage = metadata.get("usage") or {}
        table.add_row(
            str(llm_call_count) if index == 0 else "",
            step.get("stage", ""),
            str(metadata.get("finish_reason") or ""),
            str(usage.get("prompt_tokens") or ""),
            str(usage.get("completion_tokens") or ""),
            str(usage.get("total_tokens") or ""),
            str(metadata.get("max_tokens") or ""),
        )
    console.print(table)


def _print_truncation_warning(trace: dict) -> None:
    for step in trace.get("llm_steps", []):
        metadata = step.get("response_metadata") or {}
        finish_reason = str(metadata.get("finish_reason") or "").lower()
        if step.get("stage") == "answer_generation" and finish_reason in {"length", "max_tokens"}:
            console.print(
                "[yellow]Answer generation stopped because the model hit the output token limit. "
                "Retry with a larger --llm-max-tokens, for example --llm-max-tokens 8192.[/]"
            )
            return


def _print_ask_trace(trace: dict, show_context: bool = False) -> None:
    if not trace:
        console.print("[yellow]No trace metadata available.[/]")
        return

    console.print("\n[bold]Top-K Settings[/]")
    console.print(trace.get("parameters", {}))

    llm_table = Table(title="LLM Calls")
    llm_table.add_column("stage")
    llm_table.add_column("status")
    llm_table.add_column("calls")
    llm_table.add_column("finish")
    llm_table.add_column("tokens")
    llm_table.add_column("input")
    llm_table.add_column("output")
    for step in trace.get("llm_steps", []):
        metadata = step.get("response_metadata") or {}
        usage = metadata.get("usage") or {}
        tokens = "/".join(
            str(usage.get(key) or "")
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        )
        llm_table.add_row(
            step.get("stage", ""),
            step.get("status", ""),
            f"{step.get('call_count_before')}->{step.get('call_count_after')}",
            str(metadata.get("finish_reason") or ""),
            tokens,
            _compact(step.get("input_summary"), max_chars=320),
            _compact(step.get("output_summary"), max_chars=320),
        )
    console.print(llm_table)

    retrieval_table = Table(title="Retrieval Steps")
    retrieval_table.add_column("stage")
    retrieval_table.add_column("details")
    for step in trace.get("retrieval_steps", []):
        stage = step.get("stage", "")
        details = {key: value for key, value in step.items() if key != "stage"}
        retrieval_table.add_row(stage, _compact(details, max_chars=700))
    console.print(retrieval_table)

    context = trace.get("final_context", [])
    context_table = Table(title="Final Answer Context")
    context_table.add_column("evidence")
    context_table.add_column("item")
    context_table.add_column("pages")
    context_table.add_column("title_path")
    context_table.add_column("selected_by")
    context_table.add_column("text")
    for item in context:
        text_max = 900 if show_context else 180
        context_table.add_row(
            item.get("evidence_id", ""),
            item.get("item_id", ""),
            str(item.get("pages") or ""),
            " > ".join(item.get("title_path") or []),
            str(item.get("selected_by") or ""),
            boundary_preview(item.get("text") or "", max_chars=text_max, min_chars=60),
        )
    console.print(context_table)


def _compact(value, max_chars: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=False, default=str)
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 3]}..."


def _validate_embedding_provider(provider: str) -> None:
    if provider not in {"local", "openai"}:
        console.print(f"[red]Unsupported embedding provider:[/] {provider}. Use 'local' or 'openai'.")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
