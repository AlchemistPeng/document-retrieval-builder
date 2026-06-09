from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

from app.config import (
    QUESTION_COMPRESSION_CHUNK_CHARS,
    QUESTION_COMPRESSION_CHUNK_OVERLAP_CHARS,
    QUESTION_COMPRESSION_MAX_CHARS,
    QUESTION_COMPRESSION_MAX_CONCURRENCY,
    QUESTION_COMPRESSION_MAX_RETRIES,
    QUESTION_COMPRESSION_MIN_CONCURRENCY,
    QUESTION_COMPRESSION_TARGET_CHARS,
    QUESTION_COMPRESSION_THRESHOLD_CHARS,
)
from app.llm.prompts import (
    QUESTION_CHUNK_COMPRESSOR_SYSTEM,
    QUESTION_COMPRESSOR_SYSTEM,
    QUESTION_MERGE_SYSTEM,
)
from app.llm.schemas import CompressedQuestion, QuestionCompressionFragment


class LLMClient(Protocol):
    call_count: int
    last_response_metadata: dict

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
        ...


@dataclass
class QuestionCompressionOutcome:
    original_question: str
    cleaned_question: str
    compressed_question: str
    compressed: bool
    method: str
    threshold_chars: int
    original_char_count: int
    cleaned_char_count: int
    compressed_char_count: int
    llm_call_count: int = 0
    rule_trace: dict = field(default_factory=dict)
    chunk_trace: dict = field(default_factory=dict)
    llm_steps: list[dict] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def model_dump(self) -> dict:
        return {
            "compressed": self.compressed,
            "method": self.method,
            "threshold_chars": self.threshold_chars,
            "original_char_count": self.original_char_count,
            "cleaned_char_count": self.cleaned_char_count,
            "compressed_char_count": self.compressed_char_count,
            "llm_call_count": self.llm_call_count,
            "compressed_question": self.compressed_question,
            "rule_trace": self.rule_trace,
            "chunk_trace": self.chunk_trace,
            "elapsed_ms": self.elapsed_ms,
        }


class QuestionCompressionLLMError(RuntimeError):
    def __init__(self, message: str, retryable: bool, step: dict) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.step = step


class QuestionCompressor:
    def __init__(
        self,
        llm_client: LLMClient | None = None,
        threshold_chars: int = QUESTION_COMPRESSION_THRESHOLD_CHARS,
        chunk_chars: int = QUESTION_COMPRESSION_CHUNK_CHARS,
        chunk_overlap_chars: int = QUESTION_COMPRESSION_CHUNK_OVERLAP_CHARS,
        target_chars: int = QUESTION_COMPRESSION_TARGET_CHARS,
        max_chars: int = QUESTION_COMPRESSION_MAX_CHARS,
        max_concurrency: int = QUESTION_COMPRESSION_MAX_CONCURRENCY,
        min_concurrency: int = QUESTION_COMPRESSION_MIN_CONCURRENCY,
        max_retries: int = QUESTION_COMPRESSION_MAX_RETRIES,
    ) -> None:
        self.llm_client = llm_client
        self.threshold_chars = max(1, threshold_chars)
        self.chunk_chars = max(800, chunk_chars)
        self.chunk_overlap_chars = max(0, chunk_overlap_chars)
        self.target_chars = max(100, target_chars)
        self.max_chars = max(self.target_chars, max_chars)
        self.max_concurrency = max(1, max_concurrency)
        self.min_concurrency = max(1, min(min_concurrency, self.max_concurrency))
        self.max_retries = max(0, max_retries)

    def compress(self, question: str) -> QuestionCompressionOutcome:
        started = time.perf_counter()
        original = question or ""
        normalized = normalize_question_text(original)
        cleaned, rule_trace = clean_question_by_rules(normalized)
        call_before = _call_count(self.llm_client)
        llm_steps: list[dict] = []

        if len(cleaned) <= self.threshold_chars:
            method = "rule_dedup" if cleaned != normalized else "none"
            return QuestionCompressionOutcome(
                original_question=original,
                cleaned_question=cleaned,
                compressed_question=cleaned,
                compressed=cleaned != original,
                method=method,
                threshold_chars=self.threshold_chars,
                original_char_count=len(original),
                cleaned_char_count=len(cleaned),
                compressed_char_count=len(cleaned),
                llm_call_count=0,
                rule_trace=rule_trace,
                elapsed_ms=_elapsed_ms(started),
            )

        if self.llm_client is None:
            raise RuntimeError("Question exceeds compression threshold, but no LLM client was provided.")

        if len(cleaned) <= self.chunk_chars:
            compressed, step = self._compress_single(cleaned)
            llm_steps.append(step)
            method = "llm_single"
            chunk_trace: dict = {"chunk_count": 1, "used_chunking": False}
        else:
            compressed, chunk_trace, chunk_steps = self._compress_chunked(cleaned)
            llm_steps.extend(chunk_steps)
            method = "llm_chunked"

        compressed_question = _final_compressed_question(compressed, cleaned)
        return QuestionCompressionOutcome(
            original_question=original,
            cleaned_question=cleaned,
            compressed_question=compressed_question,
            compressed=compressed_question != original,
            method=method,
            threshold_chars=self.threshold_chars,
            original_char_count=len(original),
            cleaned_char_count=len(cleaned),
            compressed_char_count=len(compressed_question),
            llm_call_count=max(0, _call_count(self.llm_client) - call_before),
            rule_trace=rule_trace,
            chunk_trace=chunk_trace,
            llm_steps=llm_steps,
            elapsed_ms=_elapsed_ms(started),
        )

    def _compress_single(self, question: str) -> tuple[CompressedQuestion, dict]:
        payload = {
            "question": question,
            "target_chars": self.target_chars,
            "max_chars": self.max_chars,
            "output_schema": CompressedQuestion.model_json_schema(),
        }
        return self._complete_json_step(
            stage="question_compression",
            purpose="对无文档或文档问答中的长问题进行保真压缩",
            system_prompt=QUESTION_COMPRESSOR_SYSTEM,
            payload=payload,
            schema=CompressedQuestion,
            output_summary_keys=("compressed_question", "intent", "key_terms", "constraints", "output_requirements"),
        )

    def _compress_chunked(self, question: str) -> tuple[CompressedQuestion, dict, list[dict]]:
        chunks = split_question_chunks(question, self.chunk_chars, self.chunk_overlap_chars)
        if not chunks:
            return CompressedQuestion(compressed_question=question), {"chunk_count": 0, "used_chunking": False}, []

        fragments, chunk_steps, retry_trace = self._compress_chunks_with_adaptive_concurrency(chunks)
        merge_payload = {
            "original_cleaned_question_char_count": len(question),
            "target_chars": self.target_chars,
            "max_chars": self.max_chars,
            "fragments": [fragment.model_dump() for fragment in fragments],
            "output_schema": CompressedQuestion.model_json_schema(),
        }
        merged, merge_step = self._complete_json_step(
            stage="question_compression_merge",
            purpose="合并多个压缩片段，生成最终压缩问题",
            system_prompt=QUESTION_MERGE_SYSTEM,
            payload=merge_payload,
            schema=CompressedQuestion,
            output_summary_keys=("compressed_question", "intent", "key_terms", "constraints", "output_requirements"),
        )
        chunk_steps.append(merge_step)
        chunk_trace = {
            "chunk_count": len(chunks),
            "used_chunking": True,
            "chunk_chars": self.chunk_chars,
            "chunk_overlap_chars": self.chunk_overlap_chars,
            "initial_concurrency": min(self.max_concurrency, len(chunks)),
            "min_concurrency": self.min_concurrency,
            "max_concurrency": self.max_concurrency,
            "retry_events": retry_trace,
            "chunk_lengths": [len(chunk) for chunk in chunks],
        }
        return merged, chunk_trace, chunk_steps

    def _compress_chunks_with_adaptive_concurrency(
        self,
        chunks: list[str],
    ) -> tuple[list[QuestionCompressionFragment], list[dict], list[dict]]:
        pending: list[tuple[int, str]] = list(enumerate(chunks))
        attempts: dict[int, int] = {index: 0 for index in range(len(chunks))}
        results: dict[int, QuestionCompressionFragment] = {}
        steps: list[dict] = []
        retry_events: list[dict] = []
        concurrency = min(self.max_concurrency, max(self.min_concurrency, len(pending)))

        while pending:
            batch = pending[:concurrency]
            pending = pending[concurrency:]
            failed_retryable: list[tuple[int, str, QuestionCompressionLLMError]] = []
            batch_successes = 0
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(self._compress_chunk_once, index, chunk, len(chunks), concurrency): (index, chunk)
                    for index, chunk in batch
                }
                for future in as_completed(futures):
                    index, chunk = futures[future]
                    try:
                        fragment, step = future.result()
                    except QuestionCompressionLLMError as exc:
                        steps.append(exc.step)
                        if not exc.retryable:
                            raise RuntimeError(f"Question chunk compression failed permanently: {exc}") from exc
                        failed_retryable.append((index, chunk, exc))
                        continue
                    results[index] = fragment
                    steps.append(step)
                    batch_successes += 1

            if failed_retryable:
                old_concurrency = concurrency
                concurrency = max(self.min_concurrency, max(1, concurrency // 2))
                for index, chunk, exc in failed_retryable:
                    attempts[index] += 1
                    retry_events.append(
                        {
                            "chunk_index": index + 1,
                            "attempt": attempts[index],
                            "old_concurrency": old_concurrency,
                            "new_concurrency": concurrency,
                            "error": str(exc),
                        }
                    )
                    if attempts[index] > self.max_retries:
                        raise RuntimeError(
                            f"Question chunk {index + 1} failed after {self.max_retries} retries: {exc}"
                        ) from exc
                    pending.insert(0, (index, chunk))
                time.sleep(min(0.2 * max(attempts.values(), default=1), 1.0))
            elif batch_successes == len(batch) and pending and concurrency < self.max_concurrency:
                concurrency += 1

        return [results[index] for index in range(len(chunks))], steps, retry_events

    def _compress_chunk_once(
        self,
        chunk_index: int,
        chunk: str,
        chunk_count: int,
        concurrency: int,
    ) -> tuple[QuestionCompressionFragment, dict]:
        payload = {
            "chunk_index": chunk_index + 1,
            "chunk_count": chunk_count,
            "chunk_text": chunk,
            "target_chars": max(180, min(500, self.target_chars // max(1, chunk_count))),
            "output_schema": QuestionCompressionFragment.model_json_schema(),
        }
        try:
            fragment, step = self._complete_json_step(
                stage="question_chunk_compression",
                purpose=f"压缩第 {chunk_index + 1}/{chunk_count} 个长问题片段",
                system_prompt=QUESTION_CHUNK_COMPRESSOR_SYSTEM,
                payload=payload,
                schema=QuestionCompressionFragment,
                output_summary_keys=("compressed_fragment", "key_terms", "entities", "constraints", "output_requirements"),
                input_extra={"chunk_index": chunk_index + 1, "chunk_count": chunk_count, "concurrency": concurrency, "chunk_chars": len(chunk)},
            )
            return fragment, step
        except QuestionCompressionLLMError:
            raise
        except Exception as exc:
            raise self._error_from_exception(
                exc,
                stage="question_chunk_compression",
                purpose=f"压缩第 {chunk_index + 1}/{chunk_count} 个长问题片段",
                input_summary={"chunk_index": chunk_index + 1, "chunk_count": chunk_count, "concurrency": concurrency, "chunk_chars": len(chunk)},
                started=time.perf_counter(),
                call_before=_call_count(self.llm_client),
            ) from exc

    def _complete_json_step(
        self,
        stage: str,
        purpose: str,
        system_prompt: str,
        payload: dict,
        schema: type[BaseModel],
        output_summary_keys: tuple[str, ...],
        input_extra: dict | None = None,
    ):
        started = time.perf_counter()
        call_before = _call_count(self.llm_client)
        input_summary = {
            "payload_char_count": len(json.dumps(payload, ensure_ascii=False)),
            "schema": schema.__name__,
        }
        if input_extra:
            input_summary.update(input_extra)
        try:
            raw = self.llm_client.complete_json(system_prompt, json.dumps(payload, ensure_ascii=False), schema)  # type: ignore[union-attr]
        except Exception as exc:
            raise self._error_from_exception(exc, stage, purpose, input_summary, started, call_before) from exc
        result = raw if isinstance(raw, schema) else schema.model_validate(raw)
        output = result.model_dump()
        output_summary = {key: output.get(key) for key in output_summary_keys if key in output}
        step = _llm_step(
            stage=stage,
            purpose=purpose,
            call_before=call_before,
            call_after=_call_count(self.llm_client),
            started=started,
            input_summary=input_summary,
            output_summary=output_summary,
            metadata=deepcopy(getattr(self.llm_client, "last_response_metadata", {})),
        )
        return result, step

    def _error_from_exception(
        self,
        exc: Exception,
        stage: str,
        purpose: str,
        input_summary: dict,
        started: float,
        call_before: int,
    ) -> QuestionCompressionLLMError:
        message = str(exc)
        retryable = _is_retryable_llm_error(message)
        step = _llm_step(
            stage=stage,
            purpose=purpose,
            call_before=call_before,
            call_after=_call_count(self.llm_client),
            started=started,
            input_summary=input_summary,
            output_summary={},
            metadata=deepcopy(getattr(self.llm_client, "last_response_metadata", {})),
            status="retryable_error" if retryable else "error",
            error=message,
        )
        return QuestionCompressionLLMError(message, retryable=retryable, step=step)


def normalize_question_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", " ")
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_question_by_rules(text: str) -> tuple[str, dict]:
    started = time.perf_counter()
    normalized = normalize_question_text(text)
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    kept: list[tuple[str, bool, set[str]]] = []
    exact_seen: set[str] = set()
    trace = {
        "original_char_count": len(text),
        "normalized_char_count": len(normalized),
        "paragraph_count": len(paragraphs),
        "protected_blocks": 0,
        "removed_greeting_paragraphs": 0,
        "removed_exact_paragraphs": 0,
        "removed_near_duplicate_paragraphs": 0,
        "replaced_with_longer_near_duplicate": 0,
        "removed_repeated_sentences": 0,
    }

    for paragraph in paragraphs:
        protected = _is_protected_paragraph(paragraph)
        if protected:
            trace["protected_blocks"] += 1
        if _is_greeting_paragraph(paragraph):
            trace["removed_greeting_paragraphs"] += 1
            continue

        candidate = paragraph if protected else _dedupe_sentences(paragraph, trace)
        fingerprint = _paragraph_fingerprint(candidate)
        if fingerprint in exact_seen:
            trace["removed_exact_paragraphs"] += 1
            continue

        if not protected and len(fingerprint) >= 60:
            candidate_ngrams = _char_ngrams(fingerprint)
            duplicate_index: int | None = None
            for index, (previous, previous_protected, previous_ngrams) in enumerate(kept):
                if previous_protected or not previous_ngrams:
                    continue
                if _jaccard(candidate_ngrams, previous_ngrams) >= 0.92:
                    duplicate_index = index
                    if len(candidate) > len(previous) * 1.15:
                        kept[index] = (candidate, protected, candidate_ngrams)
                        trace["replaced_with_longer_near_duplicate"] += 1
                    else:
                        trace["removed_near_duplicate_paragraphs"] += 1
                    break
            if duplicate_index is not None:
                exact_seen.add(fingerprint)
                continue

        exact_seen.add(fingerprint)
        kept.append((candidate, protected, _char_ngrams(fingerprint) if not protected else set()))

    cleaned = "\n\n".join(paragraph for paragraph, _, _ in kept).strip()
    trace["cleaned_char_count"] = len(cleaned)
    trace["elapsed_ms"] = _elapsed_ms(started)
    return cleaned, trace


def split_question_chunks(text: str, chunk_chars: int, overlap_chars: int = 0) -> list[str]:
    if len(text) <= chunk_chars:
        return [text]
    pieces = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for piece in pieces:
        subpieces = [piece] if len(piece) <= chunk_chars else _split_long_piece(piece, chunk_chars)
        for subpiece in subpieces:
            extra = len(subpiece) + (2 if current else 0)
            if current and current_len + extra > chunk_chars:
                chunks.append("\n\n".join(current).strip())
                current = []
                current_len = 0
            current.append(subpiece)
            current_len += extra
    if current:
        chunks.append("\n\n".join(current).strip())

    if overlap_chars <= 0 or len(chunks) <= 1:
        return chunks
    overlapped = [chunks[0]]
    for index in range(1, len(chunks)):
        tail = _tail_text(chunks[index - 1], overlap_chars)
        overlapped.append(f"{tail}\n\n{chunks[index]}".strip() if tail else chunks[index])
    return overlapped


def _split_long_piece(piece: str, chunk_chars: int) -> list[str]:
    sentences = _split_sentences(piece)
    if len(sentences) <= 1:
        return [piece[index : index + chunk_chars] for index in range(0, len(piece), chunk_chars)]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > chunk_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(sentence[index : index + chunk_chars] for index in range(0, len(sentence), chunk_chars))
            continue
        if current and len(current) + len(sentence) > chunk_chars:
            chunks.append(current.strip())
            current = sentence
        else:
            current += sentence
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _dedupe_sentences(paragraph: str, trace: dict) -> str:
    sentences = _split_sentences(paragraph)
    if len(sentences) <= 1:
        return paragraph
    seen: set[str] = set()
    kept: list[str] = []
    for sentence in sentences:
        fingerprint = _sentence_fingerprint(sentence)
        if len(fingerprint) < 12 or _sentence_has_fragile_content(sentence):
            kept.append(sentence)
            continue
        if fingerprint in seen:
            trace["removed_repeated_sentences"] += 1
            continue
        seen.add(fingerprint)
        kept.append(sentence)
    return "".join(kept).strip() or paragraph


def _split_sentences(text: str) -> list[str]:
    return [item for item in re.findall(r".+?(?:[。！？!?；;]|\n|$)", text, flags=re.S) if item]


def _is_protected_paragraph(paragraph: str) -> bool:
    stripped = paragraph.strip()
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if "```" in stripped or "~~~" in stripped:
        return True
    if _looks_like_json_or_xml(stripped):
        return True
    if len(lines) >= 2 and sum(1 for line in lines if "|" in line) >= 2:
        return True
    log_markers = ("traceback", "error", "exception", "warning", "failed", "timeout", "http/", "status_code")
    if len(lines) >= 2 and any(marker in stripped.lower() for marker in log_markers):
        return True
    if len(lines) >= 2 and sum(1 for line in lines if re.search(r"\b(GET|POST|PUT|DELETE|PATCH)\b|/api/|curl ", line)) >= 1:
        return True
    return False


def _looks_like_json_or_xml(text: str) -> bool:
    stripped = text.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        return True
    if stripped.startswith("<") and stripped.endswith(">") and re.search(r"</\w+>", stripped):
        return True
    return False


def _is_greeting_paragraph(paragraph: str) -> bool:
    fingerprint = _paragraph_fingerprint(paragraph)
    greetings = {
        "你好",
        "您好",
        "谢谢",
        "感谢",
        "麻烦了",
        "辛苦了",
        "请问一下",
        "帮我看看",
        "麻烦看一下",
    }
    return fingerprint in greetings


def _paragraph_fingerprint(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[，。！？、,.!?;；:：\"'“”‘’（）()\[\]{}<>《》`~\-_=+*/\\|#]", "", text)
    return text


def _sentence_fingerprint(text: str) -> str:
    return _paragraph_fingerprint(text)


def _sentence_has_fragile_content(sentence: str) -> bool:
    if any(marker in sentence for marker in ("`", "{", "}", "[", "]", "/api/", "http://", "https://")):
        return True
    if len(re.findall(r"\d", sentence)) >= 3:
        return True
    if re.search(r"\b[A-Za-z]:\\|/[\w./-]+", sentence):
        return True
    return False


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    if not text:
        return set()
    if len(text) <= n:
        return {text}
    return {text[index : index + n] for index in range(len(text) - n + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _tail_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[-max_chars:].strip()


def _final_compressed_question(result: CompressedQuestion, fallback: str) -> str:
    value = normalize_question_text(result.compressed_question or "")
    return value or fallback


def _llm_step(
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
        "response_metadata": metadata,
        "input_summary": input_summary,
        "output_summary": output_summary,
    }
    if error:
        step["error"] = error
    return step


def _call_count(llm_client: LLMClient | None) -> int:
    if llm_client is None:
        return 0
    return int(getattr(llm_client, "call_count", 0))


def _is_retryable_llm_error(message: str) -> bool:
    lowered = message.lower()
    if any(code in lowered for code in ("401", "403", "unauthorized", "forbidden", "invalid api key")):
        return False
    return any(
        marker in lowered
        for marker in (
            "429",
            "rate limit",
            "timeout",
            "timed out",
            "temporarily",
            "overloaded",
            "503",
            "502",
            "500",
            "connection",
        )
    )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
