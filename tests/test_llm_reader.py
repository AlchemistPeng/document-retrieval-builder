from __future__ import annotations

from pydantic import BaseModel

from app.indexing.retrieval_index_builder import build_retrieval_index
from app.llm.reader import LLMDocumentReader
from app.llm.schemas import EvidenceJudge, QueryPlan, SectionRerank
from app.models.block import RawBlock
from app.search.hybrid_ranker import HybridRetriever
from app.structure.tree_builder import DocumentTreeBuilder


class FakeLLMClient:
    def __init__(self) -> None:
        self.call_count = 0
        self.text_prompts: list[str] = []

    def complete_json(self, system_prompt: str, user_prompt: str, schema: type[BaseModel]) -> BaseModel:
        self.call_count += 1
        if schema is QueryPlan:
            return QueryPlan(
                intent="解释零 LLM 边界",
                key_terms=["零", "LLM", "边界"],
                semantic_queries=["为什么当前阶段不调用 LLM"],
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
        self.text_prompts.append(system_prompt)
        return "当前阶段构建索引时不调用 LLM，并要求 llm_call_count 保持为 0。[E1]"


def test_llm_document_reader_answer_with_fake_client(tmp_path):
    blocks = [
        RawBlock(block_id="b1", document_id="doc", order=0, text="零 LLM 边界", block_type="heading", heading_level=1),
        RawBlock(
            block_id="b2",
            document_id="doc",
            order=1,
            text="当前阶段只构建 DocumentTree 和 RetrievalIndex，不调用任何 LLM，manifest 中 llm_call_count 永远是 0。",
            block_type="paragraph",
        ),
    ]
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/sample.md", "md", title="Sample")
    build_retrieval_index(tree, str(tmp_path), build_embeddings=False)
    retriever = HybridRetriever.load(str(tmp_path))
    fake_llm = FakeLLMClient()
    reader = LLMDocumentReader(retriever, fake_llm)

    result = reader.answer("为什么当前阶段要保持 0 LLM？", unit_top_k=4)

    assert "llm_call_count" in result.answer
    assert result.evidence
    assert result.llm_call_count == 2
    trace = result.metadata["trace"]
    assert trace["parameters"]["section_top_k"] == 8
    assert trace["parameters"]["unit_top_k"] == 4
    assert trace["parameters"]["use_section_rerank"] is False
    assert trace["parameters"]["use_evidence_judge"] is False
    assert [step["stage"] for step in trace["llm_steps"]] == [
        "query_plan",
        "answer_generation",
    ]
    assert any(step["stage"] == "unit_recall" for step in trace["retrieval_steps"])
    assert any(step.get("reason") == "llm_section_rerank_disabled" for step in trace["retrieval_steps"])
    assert any(step.get("reason") == "llm_evidence_judge_disabled" for step in trace["retrieval_steps"])
    assert trace["final_context"]
    assert any(item.metadata.get("selected_by") for item in result.evidence)
    assert "不要输出 [E1]" in fake_llm.text_prompts[-1]
    assert trace["parameters"]["include_citations"] is False


def test_llm_document_reader_can_enable_citations(tmp_path):
    blocks = [
        RawBlock(block_id="b1", document_id="doc", order=0, text="零 LLM 边界", block_type="heading", heading_level=1),
        RawBlock(
            block_id="b2",
            document_id="doc",
            order=1,
            text="当前阶段只构建 DocumentTree 和 RetrievalIndex，不调用任何 LLM，manifest 中 llm_call_count 永远是 0。",
            block_type="paragraph",
        ),
    ]
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/sample.md", "md", title="Sample")
    build_retrieval_index(tree, str(tmp_path), build_embeddings=False)
    retriever = HybridRetriever.load(str(tmp_path))
    fake_llm = FakeLLMClient()
    reader = LLMDocumentReader(retriever, fake_llm)

    result = reader.answer("为什么当前阶段要保持 0 LLM？", unit_top_k=4, include_citations=True)

    assert "关键结论后使用 [E1]" in fake_llm.text_prompts[-1]
    assert result.metadata["trace"]["parameters"]["include_citations"] is True


def test_llm_document_reader_can_enable_rerank_and_evidence_judge(tmp_path):
    blocks = [
        RawBlock(block_id="b1", document_id="doc", order=0, text="零 LLM 边界", block_type="heading", heading_level=1),
        RawBlock(
            block_id="b2",
            document_id="doc",
            order=1,
            text="当前阶段只构建 DocumentTree 和 RetrievalIndex，不调用任何 LLM，manifest 中 llm_call_count 永远是 0。",
            block_type="paragraph",
        ),
    ]
    tree = DocumentTreeBuilder().build(blocks, "doc", "/tmp/sample.md", "md", title="Sample")
    build_retrieval_index(tree, str(tmp_path), build_embeddings=False)
    retriever = HybridRetriever.load(str(tmp_path))
    fake_llm = FakeLLMClient()
    reader = LLMDocumentReader(retriever, fake_llm)

    result = reader.answer(
        "为什么当前阶段要保持 0 LLM？",
        unit_top_k=4,
        use_section_rerank=True,
        use_evidence_judge=True,
    )

    stages = [step["stage"] for step in result.metadata["trace"]["llm_steps"]]
    assert result.llm_call_count == len(stages)
    assert stages[0] == "query_plan"
    assert "evidence_judge" in stages
    assert stages[-1] == "answer_generation"
    assert result.metadata["trace"]["parameters"]["use_section_rerank"] is True
    assert result.metadata["trace"]["parameters"]["use_evidence_judge"] is True
