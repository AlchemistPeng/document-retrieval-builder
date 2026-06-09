from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import shutil
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from app.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_API_KEY_ENV,
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    DOCUMENT_QUESTION_MAX_CHARS,
    EMBEDDING_CLEANUP_ENABLED,
    EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS,
    EMBEDDING_CLEANUP_INTERVAL_SECONDS,
    EMBEDDING_CLEANUP_MAX_AGE_DAYS,
    INLINE_PROMPT_MAX_CHARS,
    INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS,
    LLM_API_KEY_ENV,
    WEB_ANSWER_CONTEXT_CHARS,
    WEB_DOWNLOAD_TIMEOUT_SECONDS,
    WEB_EMBEDDING_PROVIDER,
    WEB_FINAL_EVIDENCE_MAX_ITEMS,
    WEB_GLOBAL_FALLBACK_K,
    WEB_LLM_MAX_TOKENS,
    WEB_LLM_TEMPERATURE,
    WEB_OUTPUT_DIR,
    WEB_OUTPUT_ROOT_DIR,
    WEB_QUERY_OUTPUT_DIR,
    WEB_SECTION_TOP_K,
    WEB_UNIT_TOP_K,
    WEB_UPLOAD_DIR,
    WEB_UPLOAD_MAX_BYTES,
    WEB_USE_EVIDENCE_JUDGE,
    WEB_USE_SECTION_RERANK,
    SUPPORTED_EXTENSIONS,
    resolve_embedding_api_key,
    resolve_embedding_base_url,
    resolve_llm_api_key,
)
from app.exporters.json_exporter import save_tree
from app.indexing.cards import boundary_preview
from app.indexing.retrieval_index_builder import build_retrieval_index
from app.llm.client import OpenAICompatibleLLM
from app.llm.prompts import INLINE_QUERY_DIRECT_ANSWER_SYSTEM
from app.llm.reader import LLMDocumentReader
from app.models.retrieval import RetrievalIndexManifest
from app.parsers.inline_query_parser import parse_inline_query
from app.structure.tree_builder import DocumentTreeBuilder, build_document_tree
from app.web_ui import INDEX_HTML

WEB_OUTPUT_ROOT = WEB_OUTPUT_DIR
WEB_QUERY_OUTPUT_ROOT = WEB_QUERY_OUTPUT_DIR
WEB_UPLOAD_ROOT = WEB_UPLOAD_DIR
OUTPUT_CLEANUP_ROOT = WEB_OUTPUT_ROOT_DIR


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_task: asyncio.Task | None = None
    if EMBEDDING_CLEANUP_ENABLED:
        cleanup_task = asyncio.create_task(_embedding_cleanup_loop())
        print(
            "[EmbeddingCleanup] started "
            f"root={OUTPUT_CLEANUP_ROOT} max_age_days={EMBEDDING_CLEANUP_MAX_AGE_DAYS} "
            f"interval_seconds={EMBEDDING_CLEANUP_INTERVAL_SECONDS}",
            flush=True,
        )
    try:
        yield
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_url: str | None = Field(default=None, description="HTTP(S), file:// URL, or a local path on the server.")
    file_name: str | None = Field(default=None, description="Original uploaded file name used for the output directory.")
    question: str | None = Field(default=None, description="Required for document QA when file_url is provided.")
    query: str | None = Field(default=None, description="Required for no-document mode; treated as inline material.")
    prompt: str | None = Field(default=None, description="Required for no-document mode; the task/question for query.")


class AskUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_name: str | None = Field(default=None, description="Uploaded file name.")
    file_content_base64: str | None = Field(default=None, description="Base64 file content or data URL.")
    question: str | None = Field(default=None, description="Required when uploading a file.")
    query: str | None = Field(default=None, description="Inline material when no file is uploaded.")
    prompt: str | None = Field(default=None, description="Prompt for inline query mode.")


class EvidenceResponse(BaseModel):
    evidence_id: str
    item_id: str
    title: str | None = None
    title_path: list[str] = Field(default_factory=list)
    pages: str | None = None
    score: float
    source: str
    selected_by: str | None = None
    text_preview: str
    metadata: dict = Field(default_factory=dict)


class AskResponse(BaseModel):
    mode: str = "document_qa"
    answer: str
    llm_call_count: int
    document: dict = Field(default_factory=dict)
    build: dict = Field(default_factory=dict)
    retrieval: dict = Field(default_factory=dict)
    llm_usage: list[dict]
    timings: dict = Field(default_factory=dict)
    evidence: list[EvidenceResponse]
    trace: dict
    warnings: list[str] = Field(default_factory=list)


app = FastAPI(
    title="Document Retrieval Builder API",
    version="0.1.0",
    description="Upload-by-URL document reading API built on DocumentTree and RetrievalIndex.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/ui", response_class=HTMLResponse)
def ui_page() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        return answer_file_url(
            payload.file_url,
            payload.file_name,
            payload.question,
            query=payload.query,
            prompt=payload.prompt,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask-upload", response_model=AskResponse)
def ask_upload(payload: AskUploadRequest) -> AskResponse:
    try:
        if payload.file_content_base64:
            if not payload.file_name:
                raise ValueError("file_name is required when file_content_base64 is provided.")
            if not (payload.question or "").strip():
                raise ValueError("question is required when uploading a file.")
            saved_path = _save_uploaded_base64_file(payload.file_name, payload.file_content_base64)
            return answer_file_url(str(saved_path), payload.file_name, payload.question)
        return answer_file_url(
            None,
            None,
            payload.question,
            query=payload.query,
            prompt=payload.prompt,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def answer_file_url(
    file_url: str | None,
    file_name: str | None,
    question: str | None = None,
    query: str | None = None,
    prompt: str | None = None,
) -> AskResponse:
    request_started = time.perf_counter()
    file_url = (file_url or "").strip() or None
    file_name = (file_name or "").strip() or None
    if file_url:
        question = (question or "").strip()
        if not question:
            raise ValueError("question is required when file_url is provided.")
        return _answer_document_question(file_url, file_name, question, request_started)

    inline_query = (query or question or "").strip()
    inline_prompt = (prompt or "").strip()
    if not inline_query:
        raise ValueError("query is required when file_url is not provided.")
    if not inline_prompt:
        raise ValueError("prompt is required when file_url is not provided.")
    return _answer_inline_query(inline_query, inline_prompt, request_started)


def _answer_document_question(
    file_url: str,
    file_name: str | None,
    question: str,
    request_started: float,
) -> AskResponse:
    safe_file_name = _infer_safe_file_name(file_url, file_name)
    timings: dict = {
        "mode": "document_qa",
        "file_name": safe_file_name,
        "question_preview": _preview_one_line(question),
        "web_steps": [],
        "retrieval_steps": [],
        "llm_steps": [],
    }
    if len(question) > DOCUMENT_QUESTION_MAX_CHARS:
        return _limit_response(
            mode="question_too_long",
            answer=f"问题过长，请缩短 question 后重试。文档问答模式下 question 最多 {DOCUMENT_QUESTION_MAX_CHARS} 字符。",
            request_started=request_started,
            timings=timings,
            limit_name="DOCUMENT_QUESTION_MAX_CHARS",
            limit_value=DOCUMENT_QUESTION_MAX_CHARS,
            actual_chars=len(question),
        )

    ext = _extension_from_name_or_url(safe_file_name, file_url)
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file extension: {ext or '<none>'}. Supported extensions: {supported}")

    llm_api_key = _resolve_llm_api_key()
    if not llm_api_key:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Server LLM API key is not configured. Set app/local_settings.py "
                f"{LLM_API_KEY_ENV}/OPENAI_API_KEY/API_KEY, or export {LLM_API_KEY_ENV}/OPENAI_API_KEY/API_KEY."
            ),
        )

    warnings: list[str] = []
    work_dir = _work_dir_for(safe_file_name)
    embedding_options = _auto_embedding_options()

    stage_started = time.perf_counter()
    llm = _create_llm_client(llm_api_key)
    _record_timing(timings, "llm_client_init", "初始化 OpenAI-compatible LLM client", stage_started)

    stage_started = time.perf_counter()
    expected_size = _probe_file_size(file_url)
    _record_timing(
        timings,
        "file_size_probe",
        "获取文件大小，用于判断是否复用已有索引和 embedding",
        stage_started,
        source_size=expected_size,
    )

    stage_started = time.perf_counter()
    cached_manifest = _load_cached_manifest_by_size(work_dir, expected_size, embedding_options)
    _record_timing(
        timings,
        "cache_lookup",
        "按 file_name、source.size、索引文件和 embedding 策略判断是否命中缓存",
        stage_started,
        cache_hit=cached_manifest is not None,
    )
    if cached_manifest is not None:
        manifest = cached_manifest
        rebuilt = False
        cache_hit = True
        source_size = expected_size
        source_hash = _read_text_if_exists(work_dir / "source.sha256")
        _record_timing(
            timings,
            "index_build",
            "缓存命中，跳过构建索引，直接复用已有 BM25/embedding 索引",
            time.perf_counter(),
            rebuilt=False,
            cache_hit=True,
        )
    else:
        stage_started = time.perf_counter()
        source_path, source_hash, source_size = _download_or_copy(file_url, safe_file_name, work_dir)
        _record_timing(
            timings,
            "file_download",
            "下载或复制源文件到 Web 工作目录",
            stage_started,
            source_size=source_size,
        )
        manifest, rebuilt = _build_or_load_index(
            work_dir,
            source_path,
            source_hash,
            source_size,
            embedding_options,
            warnings,
            timings,
        )
        cache_hit = not rebuilt

    stage_started = time.perf_counter()
    reader = LLMDocumentReader.load(
        str(work_dir),
        llm_client=llm,
        embedding_model_path=embedding_options["embedding_model_path"],
        embedding_provider=embedding_options["embedding_provider"] if manifest.indexes.get("embeddings_enabled") else None,
        embedding_base_url=embedding_options["embedding_base_url"],
        embedding_api_key_env=embedding_options["embedding_api_key_env"],
    )
    _record_timing(
        timings,
        "index_load",
        "加载 BM25/embedding 索引，准备执行检索",
        stage_started,
        embeddings_enabled=bool(manifest.indexes.get("embeddings_enabled")),
    )

    stage_started = time.perf_counter()
    result = reader.answer(
        question,
        section_top_k=WEB_SECTION_TOP_K,
        unit_top_k=WEB_UNIT_TOP_K,
        global_fallback_k=WEB_GLOBAL_FALLBACK_K,
        include_neighbors=True,
        include_citations=False,
        use_section_rerank=WEB_USE_SECTION_RERANK,
        use_evidence_judge=WEB_USE_EVIDENCE_JUDGE,
        final_evidence_max_items=WEB_FINAL_EVIDENCE_MAX_ITEMS,
        answer_context_chars=WEB_ANSWER_CONTEXT_CHARS,
    )
    _record_timing(
        timings,
        "answer_pipeline",
        "执行 QueryPlan、索引检索、section rerank、evidence judge 和 answer generation",
        stage_started,
        llm_call_count=result.llm_call_count,
    )
    trace = result.metadata.get("trace", {})
    trace["original_question"] = question
    timings["retrieval_steps"] = _retrieval_timings(trace)
    timings["llm_steps"] = _llm_timings(trace)
    timings["total_elapsed_ms"] = _elapsed_ms(request_started)
    _print_server_timing_report(timings, answer=result.answer)
    return AskResponse(
        mode="document_qa",
        answer=result.answer,
        llm_call_count=result.llm_call_count,
        document={
            "document_id": manifest.document_id,
            "title": manifest.title,
            "source_type": manifest.source_type,
            "source_path": manifest.source_path,
        },
        build={
            "index_dir": str(work_dir),
            "file_name": safe_file_name,
            "tree_path": str(work_dir / "tree.json"),
            "manifest_path": str(work_dir / "retrieval_index_manifest.json"),
            "source_hash": source_hash,
            "source_size": source_size,
            "size_matched_cache": cache_hit,
            "cache_hit": cache_hit,
            "rebuilt": rebuilt,
            "manifest_llm_call_count": manifest.llm_call_count,
        },
        retrieval={
            "section_top_k": WEB_SECTION_TOP_K,
            "unit_top_k": WEB_UNIT_TOP_K,
            "global_fallback_k": WEB_GLOBAL_FALLBACK_K,
            "include_neighbors": True,
            "include_citations": False,
            "use_section_rerank": WEB_USE_SECTION_RERANK,
            "use_evidence_judge": WEB_USE_EVIDENCE_JUDGE,
            "final_evidence_max_items": WEB_FINAL_EVIDENCE_MAX_ITEMS,
            "answer_context_chars": WEB_ANSWER_CONTEXT_CHARS,
            "embeddings_enabled": bool(manifest.indexes.get("embeddings_enabled")),
            "embedding_provider": manifest.indexes.get("embedding_provider"),
            "embedding_model": manifest.indexes.get("embedding_model"),
            "query_plan": result.query_plan.model_dump(),
            "selected_section_ids": result.selected_section_ids,
        },
        llm_usage=_llm_usage(trace),
        timings=timings,
        evidence=[_evidence_response(item) for item in result.evidence],
        trace=trace,
        warnings=warnings,
    )


def _answer_inline_query(query: str, prompt: str, request_started: float) -> AskResponse:
    timings: dict = {
        "mode": "inline_query",
        "file_name": None,
        "question_preview": _preview_one_line(prompt),
        "web_steps": [],
        "retrieval_steps": [],
        "llm_steps": [],
    }
    if len(prompt) > INLINE_PROMPT_MAX_CHARS:
        return _limit_response(
            mode="prompt_too_long",
            answer=f"prompt 过长，请缩短 prompt 后重试。无文档模式下 prompt 最多 {INLINE_PROMPT_MAX_CHARS} 字符，query 可以很长。",
            request_started=request_started,
            timings=timings,
            limit_name="INLINE_PROMPT_MAX_CHARS",
            limit_value=INLINE_PROMPT_MAX_CHARS,
            actual_chars=len(prompt),
        )

    llm_api_key = _resolve_llm_api_key()
    if not llm_api_key:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Server LLM API key is not configured. Set app/local_settings.py "
                f"{LLM_API_KEY_ENV}/OPENAI_API_KEY/API_KEY, or export {LLM_API_KEY_ENV}/OPENAI_API_KEY/API_KEY."
            ),
        )

    stage_started = time.perf_counter()
    llm = _create_llm_client(llm_api_key)
    _record_timing(timings, "llm_client_init", "初始化 OpenAI-compatible LLM client", stage_started)

    if len(query) <= INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS:
        return _answer_inline_query_direct(query, prompt, llm, request_started, timings)

    return _answer_inline_query_with_index(query, prompt, llm, request_started, timings)


def _answer_inline_query_direct(
    query: str,
    prompt: str,
    llm: OpenAICompatibleLLM,
    request_started: float,
    timings: dict,
) -> AskResponse:
    stage_started = time.perf_counter()
    payload = {
        "prompt": prompt,
        "query": query,
        "query_char_count": len(query),
        "prompt_char_count": len(prompt),
    }
    call_before = getattr(llm, "call_count", 0)
    answer = llm.complete_text(INLINE_QUERY_DIRECT_ANSWER_SYSTEM, json.dumps(payload, ensure_ascii=False))
    step = _manual_llm_step(
        stage="inline_query_direct_answer",
        purpose="短 query 无需构建索引，直接基于 query 和 prompt 调用 LLM 生成答案",
        call_before=call_before,
        call_after=getattr(llm, "call_count", call_before),
        started=stage_started,
        input_summary={
            "query_char_count": len(query),
            "prompt_char_count": len(prompt),
            "direct_answer_threshold": INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS,
        },
        output_summary={"answer_preview": boundary_preview(answer, max_chars=500, min_chars=120)},
        metadata=getattr(llm, "last_response_metadata", {}),
    )
    trace = {
        "mode": "inline_query_direct_answer",
        "prompt": prompt,
        "query_char_count": len(query),
        "parameters": {
            "prompt_max_chars": INLINE_PROMPT_MAX_CHARS,
            "query_direct_answer_max_chars": INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS,
        },
        "llm_steps": [step],
        "retrieval_steps": [],
        "final_context": [],
    }
    _record_timing(
        timings,
        "inline_query_direct_answer",
        "query 未超过阈值，直接使用 prompt + query 调用 LLM",
        stage_started,
        query_char_count=len(query),
        prompt_char_count=len(prompt),
        llm_call_count=getattr(llm, "call_count", 0),
    )
    timings["llm_steps"] = _llm_timings(trace)
    timings["total_elapsed_ms"] = _elapsed_ms(request_started)
    _print_server_timing_report(timings, answer=answer)
    return AskResponse(
        mode="inline_query_direct_answer",
        answer=answer,
        llm_call_count=getattr(llm, "call_count", 0),
        document={},
        build={"query_char_count": len(query), "prompt_char_count": len(prompt), "used_index": False},
        retrieval={"used_index": False, "query_direct_answer_max_chars": INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS},
        llm_usage=_llm_usage(trace),
        timings=timings,
        evidence=[],
        trace=trace,
        warnings=[],
    )


def _answer_inline_query_with_index(
    query: str,
    prompt: str,
    llm: OpenAICompatibleLLM,
    request_started: float,
    timings: dict,
) -> AskResponse:
    warnings: list[str] = []
    embedding_options = _auto_embedding_options()
    source_hash = _sha256_text(query)
    source_size = len(query.encode("utf-8"))
    work_dir = _inline_query_work_dir(source_hash, embedding_options)

    stage_started = time.perf_counter()
    manifest, rebuilt = _build_or_load_inline_query_index(
        work_dir=work_dir,
        query=query,
        source_hash=source_hash,
        source_size=source_size,
        embedding_options=embedding_options,
        warnings=warnings,
        timings=timings,
    )
    cache_hit = not rebuilt
    _record_timing(
        timings,
        "inline_query_index_ready",
        "长 query 已作为临时文档构建或复用 RetrievalIndex",
        stage_started,
        cache_hit=cache_hit,
        rebuilt=rebuilt,
        query_char_count=len(query),
    )

    stage_started = time.perf_counter()
    reader = LLMDocumentReader.load(
        str(work_dir),
        llm_client=llm,
        embedding_model_path=embedding_options["embedding_model_path"],
        embedding_provider=embedding_options["embedding_provider"] if manifest.indexes.get("embeddings_enabled") else None,
        embedding_base_url=embedding_options["embedding_base_url"],
        embedding_api_key_env=embedding_options["embedding_api_key_env"],
    )
    _record_timing(
        timings,
        "index_load",
        "加载临时 query 的 BM25/embedding 索引",
        stage_started,
        embeddings_enabled=bool(manifest.indexes.get("embeddings_enabled")),
    )

    stage_started = time.perf_counter()
    result = reader.answer(
        prompt,
        section_top_k=WEB_SECTION_TOP_K,
        unit_top_k=WEB_UNIT_TOP_K,
        global_fallback_k=WEB_GLOBAL_FALLBACK_K,
        include_neighbors=True,
        include_citations=False,
        use_section_rerank=WEB_USE_SECTION_RERANK,
        use_evidence_judge=WEB_USE_EVIDENCE_JUDGE,
        final_evidence_max_items=WEB_FINAL_EVIDENCE_MAX_ITEMS,
        answer_context_chars=WEB_ANSWER_CONTEXT_CHARS,
    )
    _record_timing(
        timings,
        "answer_pipeline",
        "对临时 query 索引执行 QueryPlan、检索和 answer generation",
        stage_started,
        llm_call_count=result.llm_call_count,
    )
    trace = result.metadata.get("trace", {})
    trace["mode"] = "inline_query_indexed_answer"
    trace["prompt"] = prompt
    trace["query_char_count"] = len(query)
    trace["query_hash"] = source_hash
    timings["retrieval_steps"] = _retrieval_timings(trace)
    timings["llm_steps"] = _llm_timings(trace)
    timings["total_elapsed_ms"] = _elapsed_ms(request_started)
    _print_server_timing_report(timings, answer=result.answer)
    return AskResponse(
        mode="inline_query_indexed_answer",
        answer=result.answer,
        llm_call_count=result.llm_call_count,
        document={
            "document_id": manifest.document_id,
            "title": manifest.title,
            "source_type": manifest.source_type,
            "source_path": manifest.source_path,
        },
        build={
            "index_dir": str(work_dir),
            "tree_path": str(work_dir / "tree.json"),
            "manifest_path": str(work_dir / "retrieval_index_manifest.json"),
            "source_hash": source_hash,
            "source_size": source_size,
            "query_char_count": len(query),
            "prompt_char_count": len(prompt),
            "cache_hit": cache_hit,
            "rebuilt": rebuilt,
            "used_index": True,
            "manifest_llm_call_count": manifest.llm_call_count,
        },
        retrieval={
            "used_index": True,
            "section_top_k": WEB_SECTION_TOP_K,
            "unit_top_k": WEB_UNIT_TOP_K,
            "global_fallback_k": WEB_GLOBAL_FALLBACK_K,
            "include_neighbors": True,
            "include_citations": False,
            "use_section_rerank": WEB_USE_SECTION_RERANK,
            "use_evidence_judge": WEB_USE_EVIDENCE_JUDGE,
            "final_evidence_max_items": WEB_FINAL_EVIDENCE_MAX_ITEMS,
            "answer_context_chars": WEB_ANSWER_CONTEXT_CHARS,
            "embeddings_enabled": bool(manifest.indexes.get("embeddings_enabled")),
            "embedding_provider": manifest.indexes.get("embedding_provider"),
            "embedding_model": manifest.indexes.get("embedding_model"),
            "query_plan": result.query_plan.model_dump(),
            "selected_section_ids": result.selected_section_ids,
        },
        llm_usage=_llm_usage(trace),
        timings=timings,
        evidence=[_evidence_response(item) for item in result.evidence],
        trace=trace,
        warnings=warnings,
    )


def _limit_response(
    mode: str,
    answer: str,
    request_started: float,
    timings: dict,
    limit_name: str,
    limit_value: int,
    actual_chars: int,
) -> AskResponse:
    _record_timing(
        timings,
        mode,
        "输入长度超过服务端限制，未调用 LLM，直接返回修改建议",
        time.perf_counter(),
        limit_name=limit_name,
        limit_value=limit_value,
        actual_chars=actual_chars,
    )
    timings["total_elapsed_ms"] = _elapsed_ms(request_started)
    trace = {
        "mode": mode,
        "limit_name": limit_name,
        "limit_value": limit_value,
        "actual_chars": actual_chars,
        "llm_steps": [],
        "retrieval_steps": [],
        "final_context": [],
    }
    _print_server_timing_report(timings, answer=answer)
    return AskResponse(
        mode=mode,
        answer=answer,
        llm_call_count=0,
        document={},
        build={"limit_name": limit_name, "limit_value": limit_value, "actual_chars": actual_chars},
        retrieval={},
        llm_usage=[],
        timings=timings,
        evidence=[],
        trace=trace,
        warnings=[],
    )


def _build_or_load_index(
    work_dir: Path,
    source_path: Path,
    source_hash: str,
    source_size: int,
    embedding_options: dict,
    warnings: list[str],
    timings: dict | None = None,
) -> tuple[RetrievalIndexManifest, bool]:
    manifest_path = work_dir / "retrieval_index_manifest.json"
    source_hash_path = work_dir / "source.sha256"
    source_size_path = work_dir / "source.size"

    cached_manifest = _load_cached_manifest_by_size(work_dir, source_size, embedding_options)
    if cached_manifest is not None:
        source_hash_path.write_text(source_hash, encoding="utf-8")
        if timings is not None:
            _record_timing(
                timings,
                "index_build",
                "下载后发现文件大小一致，跳过构建索引，复用已有 BM25/embedding 索引",
                time.perf_counter(),
                rebuilt=False,
                cache_hit=True,
            )
        return cached_manifest, False

    stage_started = time.perf_counter()
    tree = build_document_tree(str(source_path))
    if timings is not None:
        _record_timing(
            timings,
            "document_tree_build",
            "解析文档并构建 DocumentTree",
            stage_started,
            nodes=len(tree.nodes),
            blocks=len(tree.blocks),
        )
    tree_path = work_dir / "tree.json"
    save_tree(tree, str(tree_path))
    tree.metadata["tree_path"] = str(tree_path)

    stage_started = time.perf_counter()
    try:
        manifest = build_retrieval_index(
            tree,
            output_dir=str(work_dir),
            embedding_model_path=embedding_options["embedding_model_path"],
            embedding_provider=embedding_options["embedding_provider"],
            embedding_base_url=embedding_options["embedding_base_url"],
            embedding_api_key_env=embedding_options["embedding_api_key_env"],
            build_embeddings=embedding_options["build_embeddings"],
            batch_size=DEFAULT_BATCH_SIZE,
        )
        if timings is not None:
            _record_timing(
                timings,
                "retrieval_index_build",
                "构建 SectionCard/UnitCard、BM25 索引和可选 embedding 索引",
                stage_started,
                embeddings_enabled=bool(manifest.indexes.get("embeddings_enabled")),
                section_count=len(manifest.section_cards),
                unit_count=len(manifest.unit_cards),
            )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        if timings is not None:
            _record_timing(
                timings,
                "retrieval_index_build",
                "构建 SectionCard/UnitCard、BM25 索引和可选 embedding 索引",
                stage_started,
                status="failed",
                error=str(exc),
            )
        if not embedding_options["build_embeddings"]:
            raise
        warnings.append(f"Embedding build failed and fell back to BM25-only retrieval: {exc}")
        stage_started = time.perf_counter()
        manifest = build_retrieval_index(
            tree,
            output_dir=str(work_dir),
            embedding_provider="openai",
            embedding_model_path=DEFAULT_OPENAI_EMBEDDING_MODEL,
            build_embeddings=False,
            batch_size=DEFAULT_BATCH_SIZE,
        )
        if timings is not None:
            _record_timing(
                timings,
                "retrieval_index_build_fallback",
                "embedding 构建失败后，降级构建 BM25-only 索引",
                stage_started,
                embeddings_enabled=False,
                section_count=len(manifest.section_cards),
                unit_count=len(manifest.unit_cards),
            )
    source_hash_path.write_text(source_hash, encoding="utf-8")
    source_size_path.write_text(str(source_size), encoding="utf-8")
    (work_dir / "retrieval_index_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest, True


def _build_or_load_inline_query_index(
    work_dir: Path,
    query: str,
    source_hash: str,
    source_size: int,
    embedding_options: dict,
    warnings: list[str],
    timings: dict | None = None,
) -> tuple[RetrievalIndexManifest, bool]:
    work_dir.mkdir(parents=True, exist_ok=True)
    source_path = work_dir / "source.txt"
    source_hash_path = work_dir / "source.sha256"
    source_size_path = work_dir / "source.size"
    source_path.write_text(query, encoding="utf-8")

    cached_manifest = _load_cached_manifest_by_size(work_dir, source_size, embedding_options)
    if cached_manifest is not None and source_hash_path.exists() and source_hash_path.read_text(encoding="utf-8").strip() == source_hash:
        if timings is not None:
            _record_timing(
                timings,
                "inline_query_cache_lookup",
                "按 query hash、source.size、索引文件和 embedding 策略命中临时 query 缓存",
                time.perf_counter(),
                cache_hit=True,
            )
        return cached_manifest, False

    document_id = f"inline_query_{source_hash[:16]}"
    stage_started = time.perf_counter()
    blocks = parse_inline_query(query, document_id=document_id)
    tree = DocumentTreeBuilder().build(
        blocks=blocks,
        document_id=document_id,
        source_path=str(source_path),
        source_type="inline_query",
        title="Inline Query",
    )
    tree.metadata["source_hash"] = source_hash
    tree.metadata["source_size"] = source_size
    if timings is not None:
        _record_timing(
            timings,
            "inline_query_tree_build",
            "将 query 字符串解析为 RawBlock，并构建临时 DocumentTree",
            stage_started,
            nodes=len(tree.nodes),
            blocks=len(tree.blocks),
        )
    tree_path = work_dir / "tree.json"
    save_tree(tree, str(tree_path))

    stage_started = time.perf_counter()
    try:
        manifest = build_retrieval_index(
            tree,
            output_dir=str(work_dir),
            embedding_model_path=embedding_options["embedding_model_path"],
            embedding_provider=embedding_options["embedding_provider"],
            embedding_base_url=embedding_options["embedding_base_url"],
            embedding_api_key_env=embedding_options["embedding_api_key_env"],
            build_embeddings=embedding_options["build_embeddings"],
            batch_size=DEFAULT_BATCH_SIZE,
        )
        manifest.metadata["inline_query"] = True
        if timings is not None:
            _record_timing(
                timings,
                "inline_query_retrieval_index_build",
                "为临时 query 构建 SectionCard/UnitCard、BM25 索引和可选 embedding 索引",
                stage_started,
                embeddings_enabled=bool(manifest.indexes.get("embeddings_enabled")),
                section_count=len(manifest.section_cards),
                unit_count=len(manifest.unit_cards),
            )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        if timings is not None:
            _record_timing(
                timings,
                "inline_query_retrieval_index_build",
                "为临时 query 构建 SectionCard/UnitCard、BM25 索引和可选 embedding 索引",
                stage_started,
                status="failed",
                error=str(exc),
            )
        if not embedding_options["build_embeddings"]:
            raise
        warnings.append(f"Inline query embedding build failed and fell back to BM25-only retrieval: {exc}")
        stage_started = time.perf_counter()
        manifest = build_retrieval_index(
            tree,
            output_dir=str(work_dir),
            embedding_provider="openai",
            embedding_model_path=DEFAULT_OPENAI_EMBEDDING_MODEL,
            build_embeddings=False,
            batch_size=DEFAULT_BATCH_SIZE,
        )
        manifest.metadata["inline_query"] = True
        if timings is not None:
            _record_timing(
                timings,
                "inline_query_retrieval_index_build_fallback",
                "临时 query embedding 构建失败后，降级构建 BM25-only 索引",
                stage_started,
                embeddings_enabled=False,
                section_count=len(manifest.section_cards),
                unit_count=len(manifest.unit_cards),
            )

    source_hash_path.write_text(source_hash, encoding="utf-8")
    source_size_path.write_text(str(source_size), encoding="utf-8")
    return manifest, True


def _manifest_needs_rebuild(manifest: RetrievalIndexManifest, embedding_options: dict) -> bool:
    desired_embeddings = bool(embedding_options["build_embeddings"])
    current_embeddings = bool(manifest.indexes.get("embeddings_enabled"))
    if desired_embeddings != current_embeddings:
        return True
    if not desired_embeddings:
        return False
    if manifest.indexes.get("embedding_provider") != embedding_options["embedding_provider"]:
        return True
    if manifest.indexes.get("embedding_model") != embedding_options["embedding_model_path"]:
        return True
    return False


def _auto_embedding_options() -> dict:
    provider = (WEB_EMBEDDING_PROVIDER or "none").lower()
    if provider in {"none", "bm25", "off", "false", "0"}:
        return {
            "build_embeddings": False,
            "embedding_provider": "openai",
            "embedding_model_path": DEFAULT_OPENAI_EMBEDDING_MODEL,
            "embedding_base_url": resolve_embedding_base_url(model_name=DEFAULT_OPENAI_EMBEDDING_MODEL),
            "embedding_api_key_env": DEFAULT_EMBEDDING_API_KEY_ENV,
        }
    if provider == "local":
        return {
            "build_embeddings": True,
            "embedding_provider": "local",
            "embedding_model_path": DEFAULT_EMBEDDING_MODEL_PATH,
            "embedding_base_url": None,
            "embedding_api_key_env": DEFAULT_EMBEDDING_API_KEY_ENV,
        }
    if provider == "openai":
        model_name = DEFAULT_OPENAI_EMBEDDING_MODEL
        return {
            "build_embeddings": bool(resolve_embedding_api_key(api_key_env=DEFAULT_EMBEDDING_API_KEY_ENV)),
            "embedding_provider": "openai",
            "embedding_model_path": model_name,
            "embedding_base_url": resolve_embedding_base_url(model_name=model_name),
            "embedding_api_key_env": DEFAULT_EMBEDDING_API_KEY_ENV,
        }
    if provider == "auto":
        api_key = resolve_embedding_api_key(api_key_env=DEFAULT_EMBEDDING_API_KEY_ENV)
        model_name = DEFAULT_OPENAI_EMBEDDING_MODEL
        return {
            "build_embeddings": bool(api_key),
            "embedding_provider": "openai",
            "embedding_model_path": model_name,
            "embedding_base_url": resolve_embedding_base_url(model_name=model_name),
            "embedding_api_key_env": DEFAULT_EMBEDDING_API_KEY_ENV,
        }
    raise ValueError("DOCUMENT_RETRIEVAL_WEB_EMBEDDING_PROVIDER must be one of: none, local, openai, auto.")


def _load_cached_manifest_by_size(
    work_dir: Path,
    expected_size: int | None,
    embedding_options: dict,
) -> RetrievalIndexManifest | None:
    if expected_size is None:
        return None
    manifest_path = work_dir / "retrieval_index_manifest.json"
    source_size_path = work_dir / "source.size"
    if not manifest_path.exists() or not source_size_path.exists():
        return None
    try:
        previous_size = int(source_size_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None
    if previous_size != expected_size:
        return None
    try:
        manifest = RetrievalIndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if _manifest_needs_rebuild(manifest, embedding_options):
        return None
    if not _index_files_exist(work_dir, manifest):
        return None
    return manifest


def _index_files_exist(work_dir: Path, manifest: RetrievalIndexManifest) -> bool:
    required_keys = ["bm25_sections", "bm25_units"]
    if manifest.indexes.get("embeddings_enabled"):
        required_keys.extend(["embedding_sections", "embedding_units"])
    for key in required_keys:
        relative_path = manifest.indexes.get(key)
        if not relative_path or not (work_dir / relative_path).exists():
            return False
    return True


def _download_or_copy(file_url: str, file_name: str, work_dir: Path) -> tuple[Path, str, int]:
    ext = _extension_from_name_or_url(file_name, file_url)
    work_dir.mkdir(parents=True, exist_ok=True)
    source_path = _source_path_for(work_dir, ext)
    parsed = urlparse(file_url)
    if parsed.scheme in {"http", "https"}:
        with httpx.Client(follow_redirects=True, timeout=WEB_DOWNLOAD_TIMEOUT_SECONDS) as client:
            try:
                response = client.get(file_url)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ValueError(f"Failed to download file_url: {exc}") from exc
            source_path.write_bytes(response.content)
    elif parsed.scheme == "file":
        local_path = Path(unquote(parsed.path)).expanduser()
        _copy_local_file(local_path, source_path)
    elif parsed.scheme == "":
        _copy_local_file(Path(file_url).expanduser(), source_path)
    else:
        raise ValueError(f"Unsupported file_url scheme: {parsed.scheme}. Use http(s), file://, or a local path.")
    return source_path, _sha256_file(source_path), source_path.stat().st_size


def _copy_local_file(source: Path, target: Path) -> None:
    source = source.resolve()
    if not source.exists() or not source.is_file():
        raise ValueError(f"file_url local path does not exist or is not a file: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if source == target.resolve():
        return
    shutil.copyfile(source, target)


def _save_uploaded_base64_file(file_name: str, file_content_base64: str) -> Path:
    safe_file_name = _safe_file_name(file_name)
    ext = Path(safe_file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file extension: {ext or '<none>'}. Supported extensions: {supported}")
    content = file_content_base64.strip()
    if "," in content and content[:40].lower().startswith("data:"):
        content = content.split(",", 1)[1]
    try:
        data = base64.b64decode(content, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("file_content_base64 is not valid base64.") from exc
    if not data:
        raise ValueError("uploaded file is empty.")
    if len(data) > WEB_UPLOAD_MAX_BYTES:
        raise ValueError(f"uploaded file is too large. Max bytes: {WEB_UPLOAD_MAX_BYTES}.")
    WEB_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    target = WEB_UPLOAD_ROOT / safe_file_name
    target.write_bytes(data)
    return target


def _probe_file_size(file_url: str) -> int | None:
    parsed = urlparse(file_url)
    if parsed.scheme in {"http", "https"}:
        with httpx.Client(follow_redirects=True, timeout=WEB_DOWNLOAD_TIMEOUT_SECONDS) as client:
            try:
                response = client.head(file_url)
            except httpx.HTTPError:
                return None
        if response.status_code >= 400:
            return None
        content_length = response.headers.get("content-length")
        if not content_length:
            return None
        try:
            return int(content_length)
        except ValueError:
            return None
    if parsed.scheme == "file":
        local_path = Path(unquote(parsed.path)).expanduser()
    elif parsed.scheme == "":
        local_path = Path(file_url).expanduser()
    else:
        return None
    try:
        return local_path.resolve().stat().st_size
    except OSError:
        return None


def _extension_from_name_or_url(file_name: str, file_url: str) -> str:
    return Path(file_name).suffix.lower() or _extension_from_url(file_url)


def _extension_from_url(file_url: str) -> str:
    parsed = urlparse(file_url)
    path = unquote(parsed.path if parsed.scheme else file_url)
    return Path(path).suffix.lower()


def _source_path_for(work_dir: Path, ext: str) -> Path:
    return work_dir / f"source{'.md' if ext == '.markdown' else ext}"


def _safe_file_name(file_name: str) -> str:
    name = Path(unquote(file_name.strip())).name.replace("\x00", "")
    safe = "".join(ch if ch.isalnum() or ch in " ._-[](){}" else "_" for ch in name).strip(" .")
    if not safe:
        raise ValueError("file_name cannot be empty.")
    if len(safe) <= 180:
        return safe
    path = Path(safe)
    suffix = path.suffix
    stem_budget = max(1, 180 - len(suffix))
    return f"{path.stem[:stem_budget]}{suffix}"


def _infer_safe_file_name(file_url: str, file_name: str | None) -> str:
    if file_name:
        return _safe_file_name(file_name)
    parsed = urlparse(file_url)
    raw_path = parsed.path if parsed.scheme else file_url
    inferred = Path(unquote(raw_path)).name
    if inferred:
        return _safe_file_name(inferred)
    digest = hashlib.sha256(file_url.encode("utf-8")).hexdigest()[:12]
    return f"document_{digest}"


def _work_dir_for(file_name: str) -> Path:
    return WEB_OUTPUT_ROOT / file_name


def _inline_query_work_dir(source_hash: str, embedding_options: dict) -> Path:
    signature = "|".join(
        [
            source_hash,
            str(bool(embedding_options["build_embeddings"])),
            str(embedding_options.get("embedding_provider") or ""),
            str(embedding_options.get("embedding_model_path") or ""),
            str(embedding_options.get("embedding_base_url") or ""),
        ]
    )
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:24]
    return WEB_QUERY_OUTPUT_ROOT / digest


def _read_text_if_exists(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").strip() or None


async def _embedding_cleanup_loop() -> None:
    if EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS > 0:
        await asyncio.sleep(EMBEDDING_CLEANUP_INITIAL_DELAY_SECONDS)
    while True:
        try:
            cleanup_expired_embedding_outputs(
                output_root=OUTPUT_CLEANUP_ROOT,
                max_age_days=EMBEDDING_CLEANUP_MAX_AGE_DAYS,
            )
        except Exception as exc:
            print(f"[EmbeddingCleanup] failed: {exc}", flush=True)
        await asyncio.sleep(EMBEDDING_CLEANUP_INTERVAL_SECONDS)


def cleanup_expired_embedding_outputs(
    output_root: Path = OUTPUT_CLEANUP_ROOT,
    max_age_days: int = EMBEDDING_CLEANUP_MAX_AGE_DAYS,
    now: float | None = None,
) -> list[Path]:
    root = Path(output_root)
    if not root.exists():
        print(f"[EmbeddingCleanup] output root not found: {root}", flush=True)
        return []
    cutoff = (now if now is not None else time.time()) - max_age_days * 86400
    candidates = _expired_embedding_output_dirs(root, cutoff)
    if not candidates:
        print(f"[EmbeddingCleanup] no expired embedding output dirs under {root}", flush=True)
        return []

    print("[EmbeddingCleanup] deleting expired embedding output dirs:", flush=True)
    for directory in candidates:
        print(f"  - {directory}", flush=True)
    deleted: list[Path] = []
    for directory in candidates:
        shutil.rmtree(directory)
        deleted.append(directory)
    print(f"[EmbeddingCleanup] deleted_count={len(deleted)}", flush=True)
    return deleted


def _expired_embedding_output_dirs(root: Path, cutoff: float) -> list[Path]:
    root = root.resolve()
    candidates: list[Path] = []
    for manifest_path in root.rglob("retrieval_index_manifest.json"):
        output_dir = manifest_path.parent.resolve()
        if output_dir == root or not _is_relative_to(output_dir, root):
            continue
        embedding_files = [
            path
            for path in (
                output_dir / "indexes" / "embedding_sections.npz",
                output_dir / "indexes" / "embedding_units.npz",
            )
            if path.exists()
        ]
        if not embedding_files:
            continue
        newest_embedding_mtime = max(path.stat().st_mtime for path in embedding_files)
        if newest_embedding_mtime < cutoff:
            candidates.append(output_dir)
    candidates.sort(key=lambda path: (len(path.parts), str(path)), reverse=True)
    return candidates


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_llm_api_key() -> str | None:
    return resolve_llm_api_key(api_key_env=LLM_API_KEY_ENV)


def _create_llm_client(api_key: str) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(
        api_key=api_key,
        base_url=DEFAULT_LLM_BASE_URL,
        model=DEFAULT_LLM_MODEL,
        max_tokens=WEB_LLM_MAX_TOKENS,
        temperature=WEB_LLM_TEMPERATURE,
    )


def _call_count_or_zero(llm: OpenAICompatibleLLM | None) -> int:
    if llm is None:
        return 0
    return int(getattr(llm, "call_count", 0))


def _preview_one_line(text: str, max_chars: int = 120) -> str:
    return " ".join(text.split())[:max_chars]


def _llm_usage(trace: dict) -> list[dict]:
    usage: list[dict] = []
    for step in trace.get("llm_steps", []):
        metadata = step.get("response_metadata") or {}
        usage.append(
            {
                "stage": step.get("stage"),
                "purpose": step.get("purpose"),
                "status": step.get("status"),
                "elapsed_ms": step.get("elapsed_ms"),
                "call_count_before": step.get("call_count_before"),
                "call_count_after": step.get("call_count_after"),
                "finish_reason": metadata.get("finish_reason"),
                "tokens": metadata.get("usage") or {},
                "max_tokens": metadata.get("max_tokens"),
            }
        )
    return usage


def _manual_llm_step(
    stage: str,
    purpose: str,
    call_before: int,
    call_after: int,
    started: float,
    input_summary: dict,
    output_summary: dict,
    metadata: dict,
    status: str = "ok",
    error: str | None = None,
) -> dict:
    step = {
        "stage": stage,
        "purpose": purpose,
        "used_llm": True,
        "status": status,
        "elapsed_ms": _elapsed_ms(started),
        "call_count_before": call_before,
        "call_count_after": call_after,
        "response_metadata": dict(metadata or {}),
        "input_summary": input_summary,
        "output_summary": output_summary,
    }
    if error:
        step["error"] = error
    return step


def _record_timing(timings: dict, stage: str, purpose: str, started: float, **metadata) -> None:
    step = {
        "stage": stage,
        "purpose": purpose,
        "elapsed_ms": _elapsed_ms(started),
    }
    step.update({key: value for key, value in metadata.items() if value is not None})
    timings.setdefault("web_steps", []).append(step)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _retrieval_timings(trace: dict) -> list[dict]:
    results: list[dict] = []
    for step in trace.get("retrieval_steps", []):
        if "elapsed_ms" not in step:
            continue
        stage = step.get("stage", "")
        item = {
            "stage": stage,
            "purpose": _retrieval_stage_purpose(stage),
            "elapsed_ms": step.get("elapsed_ms"),
        }
        if "per_query" in step:
            per_query = step.get("per_query") or []
            item["query_count"] = len(per_query)
            item["per_query"] = [
                {
                    "query": entry.get("query"),
                    "elapsed_ms": entry.get("elapsed_ms"),
                    "raw_hit_count": entry.get("raw_hit_count"),
                }
                for entry in per_query
            ]
        for key in ("requested_top_k", "hybrid_top_k_per_query", "primary_count", "fallback_count"):
            if key in step:
                item[key] = step.get(key)
        results.append(item)
    return results


def _llm_timings(trace: dict) -> list[dict]:
    results: list[dict] = []
    for step in trace.get("llm_steps", []):
        metadata = step.get("response_metadata") or {}
        results.append(
            {
                "stage": step.get("stage"),
                "purpose": step.get("purpose"),
                "status": step.get("status"),
                "elapsed_ms": step.get("elapsed_ms"),
                "call_count_before": step.get("call_count_before"),
                "call_count_after": step.get("call_count_after"),
                "finish_reason": metadata.get("finish_reason"),
                "tokens": metadata.get("usage") or {},
            }
        )
    return results


def _retrieval_stage_purpose(stage: str) -> str:
    purposes = {
        "section_recall": "查询 section BM25/embedding/title 索引，召回候选章节",
        "section_rerank": "快速模式下按本地检索分数选择 section，未调用 LLM rerank",
        "unit_recall": "查询 unit BM25/embedding/title 索引，召回候选证据片段",
        "neighbor_expansion_and_evidence_build": "补充相邻 retrieval_unit，构建最终 evidence 候选",
        "evidence_after_judge": "快速模式下保留本地 evidence 排序，未调用 LLM evidence judge",
    }
    return purposes.get(stage, stage)


def _print_server_timing_report(timings: dict, answer: str | None = None) -> None:
    file_name = timings.get("file_name", "")
    question_preview = timings.get("question_preview", "")
    print("\n[DocumentRetrievalTiming]", flush=True)
    print(f"file_name={file_name}", flush=True)
    print(f"question={question_preview}", flush=True)

    print("Web stages:", flush=True)
    for step in timings.get("web_steps", []):
        extra = _timing_extra(step, skip={"stage", "purpose", "elapsed_ms"})
        print(
            f"  - {step.get('stage')}: {step.get('elapsed_ms')} ms | {step.get('purpose')}{extra}",
            flush=True,
        )

    retrieval_steps = timings.get("retrieval_steps", [])
    if retrieval_steps:
        query_total = sum(
            float(step.get("elapsed_ms") or 0)
            for step in retrieval_steps
            if step.get("stage") in {"section_recall", "unit_recall"}
        )
        print(f"查询索引总耗时: {round(query_total, 3)} ms", flush=True)
        for step in retrieval_steps:
            print(
                f"  - {step.get('stage')}: {step.get('elapsed_ms')} ms | {step.get('purpose')} "
                f"| queries={step.get('query_count', '-')}",
                flush=True,
            )

    llm_steps = timings.get("llm_steps", [])
    if llm_steps:
        print("LLM 请求响应耗时:", flush=True)
        for step in llm_steps:
            tokens = step.get("tokens") or {}
            token_text = (
                f"prompt={tokens.get('prompt_tokens', '')}, "
                f"completion={tokens.get('completion_tokens', '')}, "
                f"total={tokens.get('total_tokens', '')}"
            )
            print(
                f"  - {step.get('stage')}: {step.get('elapsed_ms')} ms | 目的: {step.get('purpose')} "
                f"| calls={step.get('call_count_before')}->{step.get('call_count_after')} "
                f"| finish={step.get('finish_reason')} | tokens({token_text})",
                flush=True,
            )

    print(f"总耗时: {timings.get('total_elapsed_ms')} ms", flush=True)
    if answer is not None:
        print("Answer:", flush=True)
        print(answer, flush=True)


def _timing_extra(step: dict, skip: set[str]) -> str:
    items = [(key, value) for key, value in step.items() if key not in skip]
    if not items:
        return ""
    text = ", ".join(f"{key}={value}" for key, value in items)
    return f" | {text}"


def _evidence_response(item) -> EvidenceResponse:
    return EvidenceResponse(
        evidence_id=item.evidence_id,
        item_id=item.item_id,
        title=item.title,
        title_path=item.title_path,
        pages=_pages(item.start_page, item.end_page),
        score=float(item.score),
        source=item.source,
        selected_by=item.metadata.get("selected_by"),
        text_preview=boundary_preview(item.text, max_chars=700, min_chars=120),
        metadata={
            "parent_section_id": item.metadata.get("parent_section_id"),
            "prev_unit_id": item.metadata.get("prev_unit_id"),
            "next_unit_id": item.metadata.get("next_unit_id"),
            "evidence_label": item.metadata.get("evidence_label"),
            "evidence_reason": item.metadata.get("evidence_reason"),
            "selection_reason": item.metadata.get("selection_reason"),
            "is_table": item.metadata.get("is_table"),
            "caption": item.metadata.get("caption"),
            "row_count": item.metadata.get("row_count"),
            "column_count": item.metadata.get("column_count"),
            "columns": item.metadata.get("columns"),
        },
    )


def _pages(start_page: int | None, end_page: int | None) -> str | None:
    if start_page is None:
        return None
    if end_page is None or start_page == end_page:
        return str(start_page)
    return f"{start_page}-{end_page}"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.web:app", host="0.0.0.0", port=8000, reload=False)
