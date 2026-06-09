from __future__ import annotations

import base64
import os
import time

from fastapi.testclient import TestClient
from pydantic import BaseModel

from app import web
from app.config import LLM_API_KEY_ENV
from app.llm.schemas import EvidenceJudge, QueryPlan, SectionRerank


class FakeLLMClient:
    def __init__(self, *args, **kwargs) -> None:
        self.call_count = 0
        self.last_response_metadata = {}

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
        self.call_count += 1
        self.last_response_metadata = {
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "max_tokens": 4096,
        }
        if schema is QueryPlan:
            return QueryPlan(
                intent="解释零 LLM 边界",
                key_terms=["零", "LLM", "边界"],
                semantic_queries=["为什么构建阶段不调用 LLM"],
                keyword_queries=["llm_call_count 0"],
                section_hints=["零 LLM 边界"],
                must_include=["LLM"],
            )
        if schema is SectionRerank:
            return SectionRerank(selected_section_ids=[])
        if schema is EvidenceJudge:
            return EvidenceJudge(decisions=[])
        raise AssertionError(f"Unexpected schema: {schema}")

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        self.call_count += 1
        self.last_response_metadata = {
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            "max_tokens": 4096,
        }
        return "当前阶段构建 DocumentTree 和 RetrievalIndex 时保持 0 LLM；Web 问答阶段的 LLM 调用次数单独返回。"


def test_web_health(monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    client = TestClient(web.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_web_ui_page(monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    client = TestClient(web.app)

    response = client.get("/")

    assert response.status_code == 200
    assert "Document Retrieval Builder" in response.text
    assert "/ask-upload" in response.text
    assert "上传文档" in response.text


def test_web_ask_local_markdown_bm25_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "WEB_OUTPUT_ROOT", tmp_path / "web")
    monkeypatch.setattr(web, "WEB_EMBEDDING_PROVIDER", "none")
    monkeypatch.setattr(web, "OpenAICompatibleLLM", FakeLLMClient)
    monkeypatch.setenv(LLM_API_KEY_ENV, "test-key")
    monkeypatch.delenv("DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    sample = tmp_path / "sample.md"
    sample.write_text(
        "# 零 LLM 边界\n\n"
        "当前阶段只构建 DocumentTree 和 RetrievalIndex，不调用任何 LLM，manifest 中 llm_call_count 永远是 0。\n",
        encoding="utf-8",
    )
    client = TestClient(web.app)

    response = client.post(
        "/ask",
        json={"file_url": str(sample), "file_name": "用户样例.md", "question": "为什么当前阶段要保持 0 LLM？"},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert "0 LLM" in data["answer"]
    assert data["llm_call_count"] == 2
    assert data["build"]["manifest_llm_call_count"] == 0
    assert data["build"]["file_name"] == "用户样例.md"
    assert data["build"]["index_dir"].endswith("/用户样例.md")
    assert data["build"]["source_size"] == sample.stat().st_size
    assert data["build"]["cache_hit"] is False
    assert data["retrieval"]["embeddings_enabled"] is False
    assert data["retrieval"]["include_citations"] is False
    assert data["retrieval"]["use_section_rerank"] is False
    assert data["retrieval"]["use_evidence_judge"] is False
    assert data["retrieval"]["final_evidence_max_items"] == web.WEB_FINAL_EVIDENCE_MAX_ITEMS
    assert data["retrieval"]["section_top_k"] == web.WEB_SECTION_TOP_K
    assert len(data["llm_usage"]) == 2
    assert [step["stage"] for step in data["llm_usage"]] == ["query_plan", "answer_generation"]
    assert all("elapsed_ms" in step for step in data["llm_usage"])
    assert all("purpose" in step for step in data["llm_usage"])
    assert data["timings"]["web_steps"]
    assert data["timings"]["retrieval_steps"]
    assert data["timings"]["llm_steps"]
    assert data["timings"]["total_elapsed_ms"] >= 0
    assert data["evidence"]
    assert data["trace"]["final_context"]
    captured = capsys.readouterr()
    assert "[DocumentRetrievalTiming]" in captured.out
    assert "retrieval_index_build" in captured.out
    assert "查询索引总耗时" in captured.out
    assert "LLM 请求响应耗时" in captured.out
    assert "query_plan" in captured.out
    assert "Answer:" in captured.out
    assert data["answer"] in captured.out
    assert "answer_generation" in captured.out
    assert "evidence_judge" not in [step["stage"] for step in data["llm_usage"]]

    def fail_build(*args, **kwargs):
        raise AssertionError("Document tree should not be rebuilt when cached size matches.")

    monkeypatch.setattr(web, "build_document_tree", fail_build)
    response = client.post(
        "/ask",
        json={"file_url": str(sample), "file_name": "用户样例.md", "question": "再解释一次 0 LLM"},
    )
    assert response.status_code == 200, response.text
    cached = response.json()
    assert cached["build"]["rebuilt"] is False
    assert cached["build"]["cache_hit"] is True
    assert cached["build"]["size_matched_cache"] is True
    captured = capsys.readouterr()
    assert "缓存命中，跳过构建索引" in captured.out


def test_web_ask_upload_base64_markdown(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "WEB_OUTPUT_ROOT", tmp_path / "web")
    monkeypatch.setattr(web, "WEB_UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(web, "OpenAICompatibleLLM", FakeLLMClient)
    monkeypatch.setenv(LLM_API_KEY_ENV, "test-key")
    monkeypatch.delenv("DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    content = "# 零 LLM 边界\n\n构建 DocumentTree 和 RetrievalIndex 时保持 0 LLM。"
    encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
    client = TestClient(web.app)

    response = client.post(
        "/ask-upload",
        json={"file_name": "upload.md", "file_content_base64": encoded, "question": "为什么保持 0 LLM？"},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["mode"] == "document_qa"
    assert data["llm_call_count"] == 2
    assert data["build"]["file_name"] == "upload.md"
    assert (tmp_path / "uploads" / "upload.md").exists()


def test_web_ask_without_document_short_query_direct_answer(monkeypatch, capsys):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "OpenAICompatibleLLM", FakeLLMClient)
    monkeypatch.setenv(LLM_API_KEY_ENV, "test-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = TestClient(web.app)

    response = client.post(
        "/ask",
        json={"query": "当前阶段构建索引时保持 0 LLM。", "prompt": "请解释这句话。"},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["mode"] == "inline_query_direct_answer"
    assert data["llm_call_count"] == 1
    assert data["document"] == {}
    assert data["evidence"] == []
    assert data["retrieval"]["used_index"] is False
    assert [step["stage"] for step in data["llm_usage"]] == ["inline_query_direct_answer"]
    captured = capsys.readouterr()
    assert "inline_query_direct_answer" in captured.out


def test_web_ask_without_document_long_query_uses_temp_index(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "WEB_QUERY_OUTPUT_ROOT", tmp_path / "web_query")
    monkeypatch.setattr(web, "WEB_EMBEDDING_PROVIDER", "none")
    monkeypatch.setattr(web, "INLINE_QUERY_DIRECT_ANSWER_MAX_CHARS", 120)
    monkeypatch.setattr(web, "OpenAICompatibleLLM", FakeLLMClient)
    monkeypatch.setenv(LLM_API_KEY_ENV, "test-key")
    monkeypatch.delenv("DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    client = TestClient(web.app)

    query = "\n\n".join(
        [
            "# 零 LLM 边界",
            "当前阶段只构建 DocumentTree 和 RetrievalIndex，不调用任何 LLM，manifest 中 llm_call_count 永远是 0。",
            *[f"背景段落 {index}：这是长 query 临时索引测试内容。" for index in range(20)],
        ]
    )
    response = client.post(
        "/ask",
        json={"query": query, "prompt": "为什么当前阶段要保持 0 LLM？"},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["mode"] == "inline_query_indexed_answer"
    assert data["llm_call_count"] == 2
    assert data["build"]["used_index"] is True
    assert data["retrieval"]["used_index"] is True
    assert data["retrieval"]["embeddings_enabled"] is False
    assert [step["stage"] for step in data["llm_usage"]] == ["query_plan", "answer_generation"]
    assert data["evidence"]


def test_web_ask_without_document_rejects_long_prompt(monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "INLINE_PROMPT_MAX_CHARS", 10)
    client = TestClient(web.app)

    response = client.post("/ask", json={"query": "材料", "prompt": "这是一个超过限制的 prompt"})

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["mode"] == "prompt_too_long"
    assert data["llm_call_count"] == 0
    assert "prompt 过长" in data["answer"]


def test_web_ask_document_rejects_long_question(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "DOCUMENT_QUESTION_MAX_CHARS", 10)
    sample = tmp_path / "sample.md"
    sample.write_text("# 标题\n\n正文", encoding="utf-8")
    client = TestClient(web.app)

    response = client.post("/ask", json={"file_url": str(sample), "question": "这是一个超过限制的问题"})

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["mode"] == "question_too_long"
    assert data["llm_call_count"] == 0
    assert "问题过长" in data["answer"]


def test_web_ask_infers_file_name_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "WEB_OUTPUT_ROOT", tmp_path / "web")
    monkeypatch.setattr(web, "OpenAICompatibleLLM", FakeLLMClient)
    monkeypatch.setenv(LLM_API_KEY_ENV, "test-key")
    monkeypatch.delenv("DOCUMENT_RETRIEVAL_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("JINA_API_KEY", raising=False)
    sample = tmp_path / "inferred.md"
    sample.write_text("# 标题\n\n这是一个用于测试文件名推断的文档。", encoding="utf-8")
    client = TestClient(web.app)

    response = client.post("/ask", json={"file_url": str(sample), "question": "文档讲了什么？"})

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["build"]["file_name"] == "inferred.md"
    assert data["build"]["index_dir"].endswith("/inferred.md")


def test_web_ask_rejects_user_selected_parameters(tmp_path, monkeypatch):
    monkeypatch.setattr(web, "EMBEDDING_CLEANUP_ENABLED", False)
    monkeypatch.setattr(web, "WEB_OUTPUT_ROOT", tmp_path / "web")
    monkeypatch.setenv(LLM_API_KEY_ENV, "test-key")
    client = TestClient(web.app)

    response = client.post(
        "/ask",
        json={"file_url": "examples/sample.md", "file_name": "sample.md", "question": "讲了什么？", "top_k": 99},
    )

    assert response.status_code == 422


def test_cleanup_expired_embedding_outputs(tmp_path):
    now = time.time()
    old = now - 15 * 86400
    fresh = now - 2 * 86400

    expired = _make_embedding_output(tmp_path, "expired", old)
    active = _make_embedding_output(tmp_path, "active", fresh)
    bm25_only = tmp_path / "bm25_only"
    (bm25_only / "indexes").mkdir(parents=True)
    (bm25_only / "retrieval_index_manifest.json").write_text("{}", encoding="utf-8")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()

    deleted = web.cleanup_expired_embedding_outputs(tmp_path, max_age_days=14, now=now)

    assert deleted == [expired]
    assert not expired.exists()
    assert active.exists()
    assert bm25_only.exists()
    assert unrelated.exists()


def _make_embedding_output(root, name: str, mtime: float):
    directory = root / name
    indexes = directory / "indexes"
    indexes.mkdir(parents=True)
    (directory / "retrieval_index_manifest.json").write_text("{}", encoding="utf-8")
    for filename in ("embedding_sections.npz", "embedding_units.npz"):
        path = indexes / filename
        path.write_bytes(b"embedding")
        os.utime(path, (mtime, mtime))
    return directory
