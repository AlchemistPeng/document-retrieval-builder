from __future__ import annotations

from pydantic import BaseModel, Field


class QueryPlan(BaseModel):
    intent: str
    key_terms: list[str] = Field(default_factory=list)
    semantic_queries: list[str] = Field(default_factory=list)
    keyword_queries: list[str] = Field(default_factory=list)
    section_hints: list[str] = Field(default_factory=list)
    must_include: list[str] = Field(default_factory=list)
    answer_style: str = "grounded_answer"


class CompressedQuestion(BaseModel):
    compressed_question: str
    intent: str | None = None
    key_terms: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    output_requirements: list[str] = Field(default_factory=list)
    dropped_context: str | None = None


class QuestionCompressionFragment(BaseModel):
    compressed_fragment: str
    intent_fragments: list[str] = Field(default_factory=list)
    key_terms: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    output_requirements: list[str] = Field(default_factory=list)
    unresolved_references: list[str] = Field(default_factory=list)


class SectionRerank(BaseModel):
    selected_section_ids: list[str] = Field(default_factory=list)
    reason: str | None = None


class EvidenceDecision(BaseModel):
    evidence_id: str
    label: str = "background"
    relevance_score: float = 0.0
    reason: str | None = None


class EvidenceJudge(BaseModel):
    decisions: list[EvidenceDecision] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    evidence_id: str
    item_id: str
    item_type: str = "unit"
    title: str | None = None
    title_path: list[str] = Field(default_factory=list)
    start_page: int | None = None
    end_page: int | None = None
    text: str
    score: float = 0.0
    source: str = "retrieval"
    metadata: dict = Field(default_factory=dict)


class AnswerResult(BaseModel):
    question: str
    answer: str
    query_plan: QueryPlan
    selected_section_ids: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    llm_call_count: int = 0
    metadata: dict = Field(default_factory=dict)
