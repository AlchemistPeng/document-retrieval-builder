from __future__ import annotations

import json
import time
from collections import OrderedDict
from copy import deepcopy
from typing import Any, Protocol

from pydantic import BaseModel

from app.indexing.cards import boundary_preview
from app.indexing.tokenizer import tokenize
from app.llm.prompts import (
    ANSWER_CITATIONS_OFF,
    ANSWER_CITATIONS_ON,
    ANSWER_SYSTEM,
    EVIDENCE_JUDGE_SYSTEM,
    QUERY_PLANNER_SYSTEM,
    SECTION_RERANK_SYSTEM,
)
from app.llm.schemas import AnswerResult, EvidenceItem, EvidenceJudge, QueryPlan, SectionRerank
from app.models.retrieval import RetrievalIndexManifest, SearchResult, SectionCard, UnitCard
from app.search.hybrid_ranker import HybridRetriever

BROAD_SECTION_LEVELS = {"document"}
LLM_STAGE_PURPOSES = {
    "query_plan": "分析用户问题，生成检索意图、关键词、语义查询和 section hints",
    "section_rerank": "根据用户问题和候选 section，选择最相关的章节范围",
    "evidence_judge": "判断候选 evidence 的相关性，筛掉明显无关片段",
    "answer_generation": "基于最终 evidence context 生成答案",
}


class LLMClient(Protocol):
    call_count: int

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
        ...

    def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        ...


class LLMDocumentReader:
    def __init__(self, retriever: HybridRetriever, llm_client: LLMClient) -> None:
        self.retriever = retriever
        self.manifest = retriever.manifest
        self.llm_client = llm_client
        self._trace: dict[str, Any] | None = None

    @classmethod
    def load(
        cls,
        index_dir: str,
        llm_client: LLMClient,
        embedding_model_path: str | None = None,
        embedding_provider: str | None = None,
        embedding_base_url: str | None = None,
        embedding_api_key_env: str | None = None,
        embedding_api_key: str | None = None,
    ) -> "LLMDocumentReader":
        return cls(
            HybridRetriever.load(
                index_dir,
                embedding_model_path=embedding_model_path,
                embedding_provider=embedding_provider,
                embedding_base_url=embedding_base_url,
                embedding_api_key_env=embedding_api_key_env,
                embedding_api_key=embedding_api_key,
            ),
            llm_client,
        )

    def answer(
        self,
        question: str,
        section_top_k: int = 8,
        unit_top_k: int = 12,
        global_fallback_k: int = 4,
        include_neighbors: bool = True,
        include_citations: bool = False,
        use_section_rerank: bool = False,
        use_evidence_judge: bool = False,
        final_evidence_max_items: int | None = None,
        answer_context_chars: int = 1200,
    ) -> AnswerResult:
        evidence_max_items = final_evidence_max_items or min(max(unit_top_k, 1), 8)
        self._start_trace(
            question,
            {
                "section_top_k": section_top_k,
                "unit_top_k": unit_top_k,
                "global_fallback_k": global_fallback_k,
                "include_neighbors": include_neighbors,
                "section_hybrid_top_k_per_query": max(section_top_k * 4, 20),
                "unit_hybrid_top_k_per_query": max(unit_top_k * 5, 30),
                "final_evidence_max_items": evidence_max_items,
                "include_citations": include_citations,
                "use_section_rerank": use_section_rerank,
                "use_evidence_judge": use_evidence_judge,
                "answer_context_chars": answer_context_chars,
            },
        )
        plan = self.plan_query(question)
        self._record_retrieval_step(
            "query_expansion",
            {"queries": self._queries(question, plan), "query_count": len(self._queries(question, plan))},
        )
        section_candidates = self.recall_sections(question, plan, top_k=section_top_k)
        if use_section_rerank:
            selected_section_ids = self.rerank_sections(question, plan, section_candidates, top_k=section_top_k)
        else:
            selected_section_ids = self.select_sections_locally(section_candidates, top_k=section_top_k)
        unit_results = self.recall_units(
            question,
            plan,
            selected_section_ids,
            top_k=unit_top_k,
            global_fallback_k=global_fallback_k,
        )
        evidence = self.build_evidence(unit_results, include_neighbors=include_neighbors, max_items=evidence_max_items)
        if use_evidence_judge:
            evidence = self.judge_evidence(question, plan, evidence, max_items=evidence_max_items)
        else:
            evidence = self.skip_evidence_judge(evidence, max_items=evidence_max_items)
        answer = self.generate_answer(question, plan, evidence, include_citations=include_citations, max_chars_per_evidence=answer_context_chars)
        trace = deepcopy(self._trace) if self._trace else {}
        return AnswerResult(
            question=question,
            answer=answer,
            query_plan=plan,
            selected_section_ids=selected_section_ids,
            evidence=evidence,
            llm_call_count=getattr(self.llm_client, "call_count", 0),
            metadata={
                "section_candidates": [result.item_id for result in section_candidates],
                "unit_candidates": [result.item_id for result in unit_results],
                "trace": trace,
            },
        )

    def plan_query(self, question: str) -> QueryPlan:
        section_catalog = self._section_catalog(max_sections=60, include_preview=False)
        payload = {
            "question": question,
            "document_title": self.manifest.title,
            "sections": section_catalog,
            "output_schema": QueryPlan.model_json_schema(),
        }
        call_before = getattr(self.llm_client, "call_count", 0)
        call_started = time.perf_counter()
        try:
            result = self.llm_client.complete_json(
                QUERY_PLANNER_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                QueryPlan,
            )
            plan = result if isinstance(result, QueryPlan) else QueryPlan.model_validate(result)
            self._record_llm_step(
                "query_plan",
                call_before,
                input_summary={
                    "question": question,
                    "document_title": self.manifest.title,
                    "section_catalog_count": len(section_catalog),
                    "section_catalog_preview": section_catalog[:10],
                },
                output_summary=plan.model_dump(),
                elapsed_ms=_elapsed_ms(call_started),
            )
            return plan
        except Exception as exc:
            plan = QueryPlan(
                intent=question,
                key_terms=[],
                semantic_queries=[question],
                keyword_queries=[question],
                answer_style="grounded_answer",
            )
            self._record_llm_step(
                "query_plan",
                call_before,
                input_summary={
                    "question": question,
                    "document_title": self.manifest.title,
                    "section_catalog_count": len(section_catalog),
                },
                output_summary=plan.model_dump(),
                status="fallback",
                error=str(exc),
                elapsed_ms=_elapsed_ms(call_started),
            )
            return plan

    def recall_sections(self, question: str, plan: QueryPlan, top_k: int = 8) -> list[SearchResult]:
        stage_started = time.perf_counter()
        scores: OrderedDict[str, SearchResult] = OrderedDict()
        per_query: list[dict] = []
        hybrid_top_k = max(top_k * 4, 20)
        for query in self._queries(question, plan):
            query_started = time.perf_counter()
            raw_results = self.retriever.search(query, top_k=hybrid_top_k, include_neighbors=False)
            query_elapsed_ms = _elapsed_ms(query_started)
            section_hits = [result for result in raw_results if result.item_type == "section"]
            per_query.append(
                {
                    "query": query,
                    "hybrid_top_k": hybrid_top_k,
                    "elapsed_ms": query_elapsed_ms,
                    "raw_hit_count": len(raw_results),
                    "section_hit_count": len(section_hits),
                    "section_hits": [self._search_result_payload(result) for result in section_hits[:10]],
                }
            )
            for result in section_hits:
                if result.item_type != "section":
                    continue
                existing = scores.get(result.item_id)
                if existing is None or result.score > existing.score:
                    scores[result.item_id] = result
        for result in self._section_hint_matches(plan):
            existing = scores.get(result.item_id)
            if existing is None or result.score > existing.score:
                scores[result.item_id] = result
        all_ranked = sorted(scores.values(), key=lambda item: item.score, reverse=True)
        selected = _prefer_narrow_sections(self.manifest, all_ranked)[:top_k]
        self._record_retrieval_step(
            "section_recall",
            {
                "requested_top_k": top_k,
                "hybrid_top_k_per_query": hybrid_top_k,
                "per_query": per_query,
                "broad_section_policy": f"prefer non-{sorted(BROAD_SECTION_LEVELS)} sections when available",
                "section_hint_matches": [self._search_result_payload(result) for result in self._section_hint_matches(plan)],
                "selected_candidates": [self._search_result_payload(result) for result in selected],
                "elapsed_ms": _elapsed_ms(stage_started),
            },
        )
        return selected

    def rerank_sections(
        self,
        question: str,
        plan: QueryPlan,
        candidates: list[SearchResult],
        top_k: int = 8,
    ) -> list[str]:
        fallback = [candidate.item_id for candidate in candidates[:top_k]]
        if not candidates:
            self._record_retrieval_step("section_rerank", {"selected_section_ids": fallback, "reason": "no_candidates"})
        return fallback
        payload = {
            "question": question,
            "query_plan": plan.model_dump(),
            "section_candidates": [self._section_payload(result.item_id, preview_chars=160) for result in candidates],
            "output_schema": SectionRerank.model_json_schema(),
        }
        call_before = getattr(self.llm_client, "call_count", 0)
        call_started = time.perf_counter()
        try:
            result = self.llm_client.complete_json(
                SECTION_RERANK_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                SectionRerank,
            )
            rerank = result if isinstance(result, SectionRerank) else SectionRerank.model_validate(result)
            valid = [section_id for section_id in rerank.selected_section_ids if section_id in self.manifest.section_cards]
            selected = valid[:top_k] or fallback
            self._record_llm_step(
                "section_rerank",
                call_before,
                input_summary={
                    "candidate_count": len(candidates),
                    "candidate_sections": [self._section_payload(result.item_id, preview_chars=160) for result in candidates],
                },
                output_summary={"selected_section_ids": selected, "llm_selected_section_ids": rerank.selected_section_ids},
                elapsed_ms=_elapsed_ms(call_started),
            )
            self._record_retrieval_step("section_rerank", {"selected_section_ids": selected})
            return selected
        except Exception as exc:
            self._record_llm_step(
                "section_rerank",
                call_before,
                input_summary={"candidate_count": len(candidates)},
                output_summary={"selected_section_ids": fallback},
                status="fallback",
                error=str(exc),
                elapsed_ms=_elapsed_ms(call_started),
            )
            self._record_retrieval_step("section_rerank", {"selected_section_ids": fallback, "reason": "fallback"})
            return fallback

    def select_sections_locally(self, candidates: list[SearchResult], top_k: int = 8) -> list[str]:
        started = time.perf_counter()
        selected = [candidate.item_id for candidate in candidates[:top_k]]
        self._record_retrieval_step(
            "section_rerank",
            {
                "selected_section_ids": selected,
                "reason": "llm_section_rerank_disabled",
                "method": "local_retrieval_score_order",
                "elapsed_ms": _elapsed_ms(started),
            },
        )
        return selected

    def recall_units(
        self,
        question: str,
        plan: QueryPlan,
        selected_section_ids: list[str],
        top_k: int = 12,
        global_fallback_k: int = 4,
    ) -> list[SearchResult]:
        stage_started = time.perf_counter()
        selected = set(selected_section_ids)
        section_results: OrderedDict[str, SearchResult] = OrderedDict()
        global_results: OrderedDict[str, SearchResult] = OrderedDict()
        per_query: list[dict] = []
        hybrid_top_k = max(top_k * 5, 30)
        for query in self._queries(question, plan):
            query_started = time.perf_counter()
            raw_results = self.retriever.search(query, top_k=hybrid_top_k, include_neighbors=False)
            query_elapsed_ms = _elapsed_ms(query_started)
            unit_hits = [result for result in raw_results if result.item_type == "unit"]
            inside_hits: list[SearchResult] = []
            fallback_hits: list[SearchResult] = []
            for result in unit_hits:
                if result.item_type != "unit":
                    continue
                unit = self.manifest.unit_cards.get(result.item_id)
                if unit is None:
                    continue
                if unit.parent_section_id in selected:
                    tagged = self._tag_result(
                        result,
                        selected_by="selected_section",
                        selection_reason=f"parent_section_id {unit.parent_section_id} selected by section rerank",
                        parent_section_id=unit.parent_section_id,
                    )
                    _keep_best(section_results, tagged)
                    inside_hits.append(tagged)
                else:
                    tagged = self._tag_result(
                        result,
                        selected_by="global_fallback",
                        selection_reason="kept as global fallback outside selected sections",
                        parent_section_id=unit.parent_section_id,
                    )
                    _keep_best(global_results, tagged)
                    fallback_hits.append(tagged)
            per_query.append(
                {
                    "query": query,
                    "hybrid_top_k": hybrid_top_k,
                    "elapsed_ms": query_elapsed_ms,
                    "raw_hit_count": len(raw_results),
                    "unit_hit_count": len(unit_hits),
                    "inside_selected_sections": [self._search_result_payload(result) for result in inside_hits[:10]],
                    "global_fallback_candidates": [self._search_result_payload(result) for result in fallback_hits[:10]],
                }
            )
        if _should_consider_tables(question, plan):
            table_results = self._table_unit_candidates(question, plan, selected, top_k=max(top_k, global_fallback_k))
            for result in table_results:
                unit = self.manifest.unit_cards.get(result.item_id)
                if unit is None:
                    continue
                if unit.parent_section_id in selected:
                    _keep_best(section_results, result)
                else:
                    _keep_best(global_results, result)
        primary = sorted(section_results.values(), key=lambda item: item.score, reverse=True)
        fallback = sorted(global_results.values(), key=lambda item: item.score, reverse=True)[:global_fallback_k]
        merged: OrderedDict[str, SearchResult] = OrderedDict()
        for result in primary + fallback:
            _keep_best(merged, result)
        selected_results = list(merged.values())[:top_k]
        self._record_retrieval_step(
            "unit_recall",
            {
                "requested_top_k": top_k,
                "hybrid_top_k_per_query": hybrid_top_k,
                "global_fallback_k": global_fallback_k,
                "selected_section_ids": selected_section_ids,
                "per_query": per_query,
                "primary_count": len(primary),
                "fallback_count": len(fallback),
                "selected_units": [self._search_result_payload(result) for result in selected_results],
                "elapsed_ms": _elapsed_ms(stage_started),
            },
        )
        return selected_results

    def build_evidence(
        self,
        results: list[SearchResult],
        include_neighbors: bool = True,
        max_items: int = 12,
    ) -> list[EvidenceItem]:
        stage_started = time.perf_counter()
        item_ids: OrderedDict[str, float] = OrderedDict()
        sources: dict[str, str] = {}
        selection_metadata: dict[str, dict] = {}
        neighbor_edges: list[dict] = []
        for result in results:
            if result.item_id not in self.manifest.unit_cards:
                continue
            item_ids[result.item_id] = max(item_ids.get(result.item_id, 0.0), result.score)
            sources[result.item_id] = str(result.metadata.get("selected_by") or result.source)
            selection_metadata[result.item_id] = {
                "retrieval_source": result.source,
                "selected_by": result.metadata.get("selected_by") or "retrieval",
                "selection_reason": result.metadata.get("selection_reason"),
            }
            if include_neighbors:
                unit = self.manifest.unit_cards[result.item_id]
                for neighbor_id in (unit.prev_unit_id, unit.next_unit_id):
                    if neighbor_id and neighbor_id in self.manifest.unit_cards and neighbor_id not in item_ids:
                        item_ids[neighbor_id] = result.score * 0.35
                        sources[neighbor_id] = "neighbor"
                        selection_metadata[neighbor_id] = {
                            "retrieval_source": "neighbor",
                            "selected_by": "neighbor",
                            "selection_reason": f"adjacent to retrieved unit {result.item_id}",
                        }
                        neighbor_edges.append({"from": result.item_id, "neighbor": neighbor_id, "score": result.score * 0.35})
        evidence: list[EvidenceItem] = []
        for index, (item_id, score) in enumerate(item_ids.items(), start=1):
            if len(evidence) >= max_items:
                break
            unit = self.manifest.unit_cards[item_id]
            evidence.append(
                self._evidence_from_unit(
                    f"E{index}",
                    item_id,
                    unit,
                    score,
                    sources.get(item_id, "retrieval"),
                    extra_metadata=selection_metadata.get(item_id),
                )
            )
        self._record_retrieval_step(
            "neighbor_expansion_and_evidence_build",
            {
                "input_units": [result.item_id for result in results],
                "include_neighbors": include_neighbors,
                "neighbor_edges": neighbor_edges,
                "max_items": max_items,
                "evidence_before_judge": [self._evidence_payload(item, max_chars=300) for item in evidence],
                "elapsed_ms": _elapsed_ms(stage_started),
            },
        )
        return evidence

    def judge_evidence(self, question: str, plan: QueryPlan, evidence: list[EvidenceItem], max_items: int = 12) -> list[EvidenceItem]:
        if not evidence:
            return []
        payload = {
            "question": question,
            "query_plan": plan.model_dump(),
            "evidence": [self._evidence_payload(item) for item in evidence],
            "output_schema": EvidenceJudge.model_json_schema(),
        }
        call_before = getattr(self.llm_client, "call_count", 0)
        call_started = time.perf_counter()
        try:
            result = self.llm_client.complete_json(
                EVIDENCE_JUDGE_SYSTEM,
                json.dumps(payload, ensure_ascii=False),
                EvidenceJudge,
            )
            judge = result if isinstance(result, EvidenceJudge) else EvidenceJudge.model_validate(result)
            self._record_llm_step(
                "evidence_judge",
                call_before,
                input_summary={"evidence_count": len(evidence), "evidence": payload["evidence"]},
                output_summary=judge.model_dump(),
                elapsed_ms=_elapsed_ms(call_started),
            )
        except Exception as exc:
            self._record_llm_step(
                "evidence_judge",
                call_before,
                input_summary={"evidence_count": len(evidence)},
                output_summary={"kept_evidence_ids": [item.evidence_id for item in evidence[:max_items]]},
                status="fallback",
                error=str(exc),
                elapsed_ms=_elapsed_ms(call_started),
            )
            self._record_retrieval_step(
                "evidence_after_judge",
                {"kept_evidence": [self._evidence_payload(item, max_chars=300) for item in evidence[:max_items]], "reason": "fallback"},
            )
            return evidence[:max_items]

        decisions = {decision.evidence_id: decision for decision in judge.decisions}
        kept: list[EvidenceItem] = []
        for item in evidence:
            decision = decisions.get(item.evidence_id)
            if decision is None:
                kept.append(item)
                continue
            if decision.label == "irrelevant" or decision.relevance_score < 0.25:
                continue
            metadata = dict(item.metadata)
            metadata["evidence_label"] = decision.label
            metadata["evidence_reason"] = decision.reason
            kept.append(item.model_copy(update={"score": max(item.score, decision.relevance_score), "metadata": metadata}))
        kept.sort(key=lambda item: item.score, reverse=True)
        final_evidence = (kept or evidence[:max_items])[:max_items]
        self._record_retrieval_step(
            "evidence_after_judge",
            {"kept_evidence": [self._evidence_payload(item, max_chars=300) for item in final_evidence]},
        )
        return final_evidence

    def skip_evidence_judge(self, evidence: list[EvidenceItem], max_items: int = 12) -> list[EvidenceItem]:
        started = time.perf_counter()
        kept = evidence[:max_items]
        self._record_retrieval_step(
            "evidence_after_judge",
            {
                "kept_evidence": [self._evidence_payload(item, max_chars=300) for item in kept],
                "reason": "llm_evidence_judge_disabled",
                "elapsed_ms": _elapsed_ms(started),
            },
        )
        return kept

    def generate_answer(
        self,
        question: str,
        plan: QueryPlan,
        evidence: list[EvidenceItem],
        include_citations: bool = False,
        max_chars_per_evidence: int = 1200,
    ) -> str:
        context = [self._evidence_payload(item, max_chars=max_chars_per_evidence) for item in evidence]
        payload = {
            "question": question,
            "query_plan": plan.model_dump(),
            "evidence": context,
        }
        call_before = getattr(self.llm_client, "call_count", 0)
        citation_prompt = ANSWER_CITATIONS_ON if include_citations else ANSWER_CITATIONS_OFF
        call_started = time.perf_counter()
        answer = self.llm_client.complete_text(f"{ANSWER_SYSTEM}\n\n{citation_prompt}", json.dumps(payload, ensure_ascii=False))
        self._record_llm_step(
            "answer_generation",
            call_before,
            input_summary={
                "evidence_count": len(evidence),
                "context_items": context,
                "context_char_count": sum(len(item["text"]) for item in context),
                "include_citations": include_citations,
            },
            output_summary={"answer_preview": boundary_preview(answer, max_chars=500, min_chars=120)},
            elapsed_ms=_elapsed_ms(call_started),
        )
        if self._trace is not None:
            self._trace["final_context"] = context
        return answer

    def _queries(self, question: str, plan: QueryPlan) -> list[str]:
        queries = [question]
        queries.extend(plan.semantic_queries)
        queries.extend(plan.keyword_queries)
        if plan.key_terms:
            queries.append(" ".join(plan.key_terms))
        if plan.must_include:
            queries.append(" ".join(plan.must_include))
        unique: list[str] = []
        for query in queries:
            query = " ".join(str(query).split())
            if query and query not in unique:
                unique.append(query)
        return unique

    def _section_catalog(self, max_sections: int, include_preview: bool = True) -> list[dict]:
        sections = sorted(
            [card for card in self.manifest.section_cards.values() if card.level not in BROAD_SECTION_LEVELS],
            key=lambda card: (card.start_order is None, card.start_order or 0, card.section_id),
        )
        if not sections:
            sections = sorted(
                self.manifest.section_cards.values(),
                key=lambda card: (card.start_order is None, card.start_order or 0, card.section_id),
            )
        return [self._section_payload(card.section_id, preview_chars=160, include_preview=include_preview) for card in sections[:max_sections]]

    def _section_payload(self, section_id: str, preview_chars: int = 700, include_preview: bool = True) -> dict:
        card = self.manifest.section_cards[section_id]
        preview = "\n".join(
            part for part in (card.preview_beginning, card.preview_middle, card.preview_ending) if part
        )
        payload = {
            "section_id": card.section_id,
            "title": card.title,
            "title_path": card.title_path,
            "level": card.level,
            "pages": _pages(card.start_page, card.end_page),
            "top_terms": card.top_terms[:10],
        }
        if include_preview:
            payload["preview"] = boundary_preview(preview, max_chars=preview_chars, min_chars=min(80, preview_chars))
        return payload

    def _section_hint_matches(self, plan: QueryPlan) -> list[SearchResult]:
        hints = [hint.lower() for hint in plan.section_hints if hint]
        if not hints:
            return []
        results: list[SearchResult] = []
        for section_id, card in self.manifest.section_cards.items():
            if card.level in BROAD_SECTION_LEVELS:
                continue
            haystack = " ".join([card.title or "", *card.title_path, " ".join(card.top_terms)]).lower()
            if any(hint in haystack or haystack in hint for hint in hints):
                results.append(
                    SearchResult(
                        item_id=section_id,
                        item_type="section",
                        score=1.25,
                        source="llm_section_hint",
                        title=card.title,
                        text_preview=card.preview_beginning,
                        metadata={"title_path": card.title_path, "start_page": card.start_page, "end_page": card.end_page},
                    )
                )
        return results

    def _evidence_from_unit(
        self,
        evidence_id: str,
        item_id: str,
        unit: UnitCard,
        score: float,
        source: str,
        extra_metadata: dict | None = None,
    ) -> EvidenceItem:
        metadata = {
            "parent_section_id": unit.parent_section_id,
            "prev_unit_id": unit.prev_unit_id,
            "next_unit_id": unit.next_unit_id,
        }
        metadata.update(unit.metadata)
        if extra_metadata:
            metadata.update(extra_metadata)
        return EvidenceItem(
            evidence_id=evidence_id,
            item_id=item_id,
            item_type="unit",
            title=unit.title,
            title_path=unit.title_path,
            start_page=unit.start_page,
            end_page=unit.end_page,
            text=unit.normalized_text,
            score=float(score),
            source=source,
            metadata=metadata,
        )

    def _evidence_payload(self, item: EvidenceItem, max_chars: int = 900) -> dict:
        return {
            "evidence_id": item.evidence_id,
            "item_id": item.item_id,
            "title_path": item.title_path,
            "pages": _pages(item.start_page, item.end_page),
            "source": item.source,
            "selected_by": item.metadata.get("selected_by"),
            "selection_reason": item.metadata.get("selection_reason"),
            "table": _table_metadata_for_payload(item.metadata),
            "text": boundary_preview(item.text, max_chars=max_chars, min_chars=min(300, max_chars)),
        }

    def _search_result_payload(self, result: SearchResult) -> dict:
        return {
            "item_id": result.item_id,
            "item_type": result.item_type,
            "score": round(float(result.score), 6),
            "source": result.source,
            "selected_by": result.metadata.get("selected_by"),
            "selection_reason": result.metadata.get("selection_reason"),
            "title": result.title,
            "title_path": result.metadata.get("title_path", []),
            "pages": _pages(result.metadata.get("start_page"), result.metadata.get("end_page")),
            "preview": boundary_preview(result.text_preview or "", max_chars=220, min_chars=60),
        }

    def _tag_result(self, result: SearchResult, **metadata: Any) -> SearchResult:
        merged = dict(result.metadata)
        merged.update(metadata)
        return result.model_copy(update={"metadata": merged})

    def _table_unit_candidates(self, question: str, plan: QueryPlan, selected_section_ids: set[str], top_k: int) -> list[SearchResult]:
        query_text = " ".join(self._queries(question, plan))
        query_tokens = set(tokenize(query_text))
        candidates: list[SearchResult] = []
        for unit_id, unit in self.manifest.unit_cards.items():
            if unit.metadata.get("is_table") is not True and unit.metadata.get("level") not in {"table_region", "sheet", "table"}:
                continue
            haystack = " ".join([unit.title or "", " ".join(unit.title_path), unit.normalized_text])
            unit_tokens = set(tokenize(haystack))
            overlap = len(query_tokens & unit_tokens)
            section_bonus = 0.25 if unit.parent_section_id in selected_section_ids else 0.0
            score = 0.45 + min(overlap, 8) * 0.08 + section_bonus
            candidates.append(
                SearchResult(
                    item_id=unit_id,
                    item_type="unit",
                    score=score,
                    source="table_hint",
                    title=unit.title,
                    text_preview=boundary_preview(unit.normalized_text, max_chars=500),
                    metadata={
                        "title_path": unit.title_path,
                        "start_page": unit.start_page,
                        "end_page": unit.end_page,
                        "parent_section_id": unit.parent_section_id,
                        "selected_by": "selected_section" if unit.parent_section_id in selected_section_ids else "global_fallback",
                        "selection_reason": "table-like query matched a table unit",
                    },
                )
            )
        candidates.sort(key=lambda result: result.score, reverse=True)
        return candidates[:top_k]

    def _start_trace(self, question: str, parameters: dict) -> None:
        self._trace = {
            "question": question,
            "parameters": parameters,
            "llm_steps": [],
            "retrieval_steps": [],
            "final_context": [],
        }

    def _record_llm_step(
        self,
        stage: str,
        call_before: int,
        input_summary: dict,
        output_summary: dict,
        status: str = "ok",
        error: str | None = None,
        elapsed_ms: float | None = None,
    ) -> None:
        if self._trace is None:
            return
        step = {
            "stage": stage,
            "purpose": LLM_STAGE_PURPOSES.get(stage, stage),
            "used_llm": True,
            "status": status,
            "elapsed_ms": elapsed_ms,
            "call_count_before": call_before,
            "call_count_after": getattr(self.llm_client, "call_count", call_before),
            "response_metadata": deepcopy(getattr(self.llm_client, "last_response_metadata", {})),
            "input_summary": input_summary,
            "output_summary": output_summary,
        }
        if error:
            step["error"] = error
        self._trace["llm_steps"].append(step)

    def _record_retrieval_step(self, stage: str, payload: dict) -> None:
        if self._trace is None:
            return
        self._trace["retrieval_steps"].append({"stage": stage, **payload})


def _keep_best(results: OrderedDict[str, SearchResult], result: SearchResult) -> None:
    existing = results.get(result.item_id)
    if existing is None or result.score > existing.score:
        results[result.item_id] = result


def _prefer_narrow_sections(manifest: RetrievalIndexManifest, results: list[SearchResult]) -> list[SearchResult]:
    narrow = [result for result in results if manifest.section_cards.get(result.item_id) and manifest.section_cards[result.item_id].level not in BROAD_SECTION_LEVELS]
    return narrow or results


def _pages(start_page: int | None, end_page: int | None) -> str | None:
    if start_page is None:
        return None
    if end_page is None or start_page == end_page:
        return str(start_page)
    return f"{start_page}-{end_page}"


def _should_consider_tables(question: str, plan: QueryPlan) -> bool:
    text = " ".join([question, *plan.key_terms, *plan.semantic_queries, *plan.keyword_queries, *plan.section_hints])
    return any(term in text for term in ("表", "表格", "数据", "指标", "统计", "次数", "时长", "合计", "单位", "本月", "今年", "运行概况"))


def _table_metadata_for_payload(metadata: dict) -> dict | None:
    keys = ("caption", "columns", "row_count", "column_count", "table_index", "is_table", "sheet_name", "used_range")
    table = {key: metadata.get(key) for key in keys if key in metadata}
    return table or None


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
