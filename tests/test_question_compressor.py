from __future__ import annotations

import json

from pydantic import BaseModel

from app.llm.question_compressor import QuestionCompressor, clean_question_by_rules
from app.llm.schemas import CompressedQuestion, QuestionCompressionFragment


class FakeCompressionLLM:
    def __init__(self, fail_once_chunk_index: int | None = None) -> None:
        self.call_count = 0
        self.last_response_metadata = {}
        self.fail_once_chunk_index = fail_once_chunk_index
        self._failed_chunks: set[int] = set()

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
        self.call_count += 1
        self.last_response_metadata = {
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            "max_tokens": 4096,
        }
        payload = json.loads(user_prompt)
        if schema is QuestionCompressionFragment:
            chunk_index = payload["chunk_index"]
            if self.fail_once_chunk_index == chunk_index and chunk_index not in self._failed_chunks:
                self._failed_chunks.add(chunk_index)
                raise RuntimeError("429 rate limit")
            return QuestionCompressionFragment(
                compressed_fragment=f"片段{chunk_index}:{payload['chunk_text'][:18]}",
                key_terms=["压缩"],
            )
        if schema is CompressedQuestion:
            if "fragments" in payload:
                text = "；".join(item["compressed_fragment"] for item in payload["fragments"])
                return CompressedQuestion(compressed_question=f"合并后的问题：{text}", key_terms=["压缩"])
            return CompressedQuestion(compressed_question=f"压缩后的问题：{payload['question'][:30]}", key_terms=["压缩"])
        raise AssertionError(f"Unexpected schema: {schema}")


def test_rule_dedup_removes_exact_repeated_paragraphs_without_llm():
    text = "你好\n\n请帮我压缩这个问题，需要保留接口名 /api/v1/test。\n\n请帮我压缩这个问题，需要保留接口名 /api/v1/test。"

    cleaned, trace = clean_question_by_rules(text)
    outcome = QuestionCompressor(threshold_chars=2000).compress(text)

    assert "你好" not in cleaned
    assert cleaned.count("/api/v1/test") == 1
    assert trace["removed_exact_paragraphs"] == 1
    assert outcome.llm_call_count == 0
    assert outcome.method == "rule_dedup"


def test_question_compressor_uses_chunked_llm_for_very_long_question():
    question = "。".join(
        f"第{i}项需求需要保留 id={1000 + i}、接口 /api/v1/resource/{i}、阈值 threshold={i}，并说明这个约束和输出格式的关系"
        for i in range(30)
    )
    llm = FakeCompressionLLM()

    outcome = QuestionCompressor(
        llm_client=llm,
        threshold_chars=50,
        chunk_chars=120,
        chunk_overlap_chars=0,
        max_concurrency=3,
    ).compress(question)

    assert outcome.method == "llm_chunked"
    assert outcome.chunk_trace["chunk_count"] > 1
    assert outcome.llm_call_count == outcome.chunk_trace["chunk_count"] + 1
    assert "合并后的问题" in outcome.compressed_question
    assert [step["stage"] for step in outcome.llm_steps][-1] == "question_compression_merge"


def test_question_compressor_reduces_concurrency_after_retryable_error():
    question = "。".join(
        f"第{i}项需求需要保留 id={2000 + i}、接口 /api/v1/retry/{i}、阈值 threshold={i}，并说明这个约束和输出格式的关系"
        for i in range(30)
    )
    llm = FakeCompressionLLM(fail_once_chunk_index=2)

    outcome = QuestionCompressor(
        llm_client=llm,
        threshold_chars=50,
        chunk_chars=120,
        chunk_overlap_chars=0,
        max_concurrency=3,
        max_retries=2,
    ).compress(question)

    assert outcome.method == "llm_chunked"
    assert outcome.chunk_trace["retry_events"]
    retry = outcome.chunk_trace["retry_events"][0]
    assert retry["chunk_index"] == 2
    assert retry["old_concurrency"] == 3
    assert retry["new_concurrency"] == 1
