from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    filename: str
    filepath: str
    file_type: Literal["pdf", "csv", "txt", "md", "unknown"]
    size_bytes: int
    page_or_row_count: int = 0
    columns: list[str] = Field(default_factory=list)
    preview: str = ""


class CorpusInventory(BaseModel):
    folder_path: str
    documents: list[DocumentSummary] = Field(default_factory=list)
    total_chars: int = 0
    has_csv: bool = False
    has_pdf: bool = False


class GapAssessmentItem(BaseModel):
    requested_capability: str
    status: Literal["grounded", "partially_grounded", "ungrounded"]
    evidence: str = ""
    action: str = ""


class RequirementsDoc(BaseModel):
    project_name: str
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    clarifying_qa: list[dict[str, str]] = Field(default_factory=list)
    groundability_status: Literal["grounded", "partial_with_guards", "blocked_ungroundable"]
    groundability_notes: str = ""
    gap_assessments: list[GapAssessmentItem] = Field(default_factory=list)
    recommended_tools: list[str] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    chunk_size: int = 550
    chunk_overlap: int = 90
    top_k: int = 3
    bm25_weight: float = 0.55
    tfidf_weight: float = 0.45
    min_score_threshold: float = 0.08
    include_neighbor_chunks: bool = False
    multi_query: bool = False
    max_context_chars: int = 2400


class OutputContract(BaseModel):
    citations_required: bool = True
    refusal_policy: str = (
        "If the retrieved documents and tools do not contain enough evidence to answer, "
        "explicitly state what is missing and refuse to guess."
    )
    max_words: int = 220
    format_style: Literal["concise_prose", "structured_bullets", "json_summary"] = "concise_prose"
    require_exact_numbers: bool = True


class AgentDefinition(BaseModel):
    name: str
    version: str = "1.0.0"
    docs_folder: str
    model: str
    system_prompt: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[str] = Field(default_factory=list)
    tool_justifications: dict[str, str] = Field(default_factory=dict)
    output_contract: OutputContract = Field(default_factory=OutputContract)


class EvalCase(BaseModel):
    case_id: str
    category: Literal["answerable", "out_of_scope", "edge_case"]
    subcategory: Literal["single_doc", "multi_doc", "ambiguous_phrasing", "out_of_scope", "tool_use"]
    question: str
    must_refuse: bool = False
    expected_source_docs: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    notes: str = ""


class FactCheckResult(BaseModel):
    fact: str
    supported: bool
    evidence_quote: str = ""


class CaseEvalResult(BaseModel):
    case_id: str
    category: str
    subcategory: str
    question: str
    must_refuse: bool
    agent_answer: str
    retrieved_sources: list[str] = Field(default_factory=list)
    tool_calls_made: list[dict[str, Any]] = Field(default_factory=list)
    context_recall: float = 0.0
    refused: bool = False
    refusal_correct: bool = False
    grounded: bool = False
    fact_recall: float = 0.0
    fact_checks: list[FactCheckResult] = Field(default_factory=list)
    deterministic_flags: list[str] = Field(default_factory=list)
    passed: bool = False
    failure_category: Literal[
        "none", "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"
    ] = "none"
    judge_reasoning: str = ""
    latency_sec: float = 0.0


class IterationScorecard(BaseModel):
    iteration: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    grounded_rate: float
    avg_fact_recall: float
    refusal_accuracy: float
    avg_context_recall: float
    failure_counts: dict[str, int] = Field(default_factory=dict)
    avg_latency_sec: float = 0.0


class PatchLogEntry(BaseModel):
    iteration: int
    target_category: str
    what_changed: str
    why: str
    failures_addressed: list[str] = Field(default_factory=list)
    score_before: float
    score_after: float
    kept: bool = True
    details: dict[str, Any] = Field(default_factory=dict)


class TournamentCandidateResult(BaseModel):
    candidate_name: str
    style_note: str
    pass_rate: float
    grounded_rate: float
    avg_fact_recall: float
    refusal_accuracy: float
    sample_size: int
    selected: bool = False


class Chunk(BaseModel):
    chunk_id: str
    doc_name: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
