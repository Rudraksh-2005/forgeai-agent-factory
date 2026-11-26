from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from forgeai.config import LLMClient, load_prompt
from forgeai.models import (
    CorpusInventory,
    GapAssessmentItem,
    RequirementsDoc,
    RetrievalConfig,
)
from forgeai.retriever import HybridRetriever
from forgeai.tools import TOOL_SPECS


def format_corpus_summary(inventory: CorpusInventory) -> str:
    lines = [
        f"Folder: {inventory.folder_path}",
        f"Files ({len(inventory.documents)} total, {inventory.total_chars} chars):",
    ]
    for doc in inventory.documents:
        extra = f"columns={doc.columns}" if doc.columns else f"pages_or_rows={doc.page_or_row_count}"
        raw = " ".join(doc.preview.split())
        if len(raw) > 650:
            snippet = raw[:420] + " ... " + raw[-230:]
        else:
            snippet = raw
        lines.append(f"- {doc.filename} ({doc.file_type}, {extra}): {snippet}")
    return "\n".join(lines)


def format_tool_catalog() -> str:
    return "\n".join(
        f"- {spec.name}: {spec.description} | {spec.when_to_use}"
        for spec in TOOL_SPECS.values()
    )


def _slugify(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return "_".join(words[:5]) or "custom_agent"


def generate_clarifying_questions(
    llm: LLMClient,
    brief: str,
    inventory: CorpusInventory,
    max_questions: int = 5,
) -> list[dict[str, str]]:
    prompt = load_prompt(
        "intake_questions.txt",
        brief=brief,
        corpus_summary=format_corpus_summary(inventory),
        tool_catalog=format_tool_catalog(),
    )
    data = llm.chat_json(
        [{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=320,
    )
    raw_qs = data.get("questions", []) if isinstance(data, dict) else []
    cleaned: list[dict[str, str]] = []
    for item in raw_qs[:max_questions]:
        if isinstance(item, dict) and item.get("question"):
            cleaned.append(
                {
                    "question": str(item["question"]).strip(),
                    "default_answer": str(item.get("default_answer", "Use standard strict defaults.")).strip(),
                }
            )
    return cleaned


def run_groundability_guard(
    llm: LLMClient,
    brief: str,
    clarifying_qa: list[dict[str, str]],
    inventory: CorpusInventory,
) -> tuple[str, str, list[GapAssessmentItem]]:
    if not inventory.documents or inventory.total_chars < 50:
        return (
            "blocked_ungroundable",
            "Document folder has no readable text documents.",
            [
                GapAssessmentItem(
                    requested_capability=brief,
                    status="ungrounded",
                    evidence="Document folder is empty or unreadable.",
                    action="Provide relevant documents before building an agent.",
                )
            ],
        )

    retriever = HybridRetriever.from_folder(
        inventory.folder_path, RetrievalConfig(chunk_size=700, chunk_overlap=100, top_k=6, min_score_threshold=0.02, max_context_chars=3600)
    )
    sub_queries = [s.strip() for s in re.split(r"[,;.]|\band\b", brief) if len(s.strip()) > 10][:4]
    probe_hits = retriever.retrieve(brief, extra_queries=sub_queries)
    top_score = max((s for _, s in probe_hits), default=0.0)
    matched_docs = {c.doc_name for c, s in probe_hits if s >= 0.15}
    probe_text = "\n".join(
        f"[{c.doc_name} | score={s}] {c.text[:350]}" for c, s in probe_hits
    ) or "No matching snippets found."

    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in clarifying_qa) or "None."
    prompt = load_prompt(
        "groundability_check.txt",
        brief=brief,
        clarifying_qa=qa_text,
        corpus_summary=format_corpus_summary(inventory),
        retrieval_probe=probe_text,
        tool_catalog=format_tool_catalog(),
    )
    data = llm.chat_json(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=360,
    )
    status = str(data.get("groundability_status", "grounded"))
    if status not in {"grounded", "partial_with_guards", "blocked_ungroundable"}:
        status = "partial_with_guards"

    notes = str(data.get("groundability_notes", "")).strip()
    gaps: list[GapAssessmentItem] = []
    for item in data.get("gap_assessments", []):
        if isinstance(item, dict):
            st = str(item.get("status", "grounded"))
            if st not in {"grounded", "partially_grounded", "ungrounded"}:
                st = "partially_grounded"
            gaps.append(
                GapAssessmentItem(
                    requested_capability=str(item.get("requested_capability", "")),
                    status=st,  # type: ignore[arg-type]
                    evidence=str(item.get("evidence", "")),
                    action=str(item.get("action", "")),
                )
            )

    # Deterministic backstops:
    # 1) If retrieval found negligible match AND no weather/date tool covers the brief -> block.
    # 2) If retrieval found strong multi-snippet evidence in the corpus -> prevent false-positive block by small LLM.
    brief_lower = brief.lower()
    tool_only_ok = any(k in brief_lower for k in ("weather", "forecast", "temperature", "wind"))
    if top_score < 0.08 and not tool_only_ok:
        status = "blocked_ungroundable"
        notes = (
            f"Retrieval probe against corpus returned negligible match (max score={top_score:.3f}). "
            + notes
        )
    elif status == "blocked_ungroundable" and top_score >= 0.25 and len(matched_docs) >= 1:
        status = "partial_with_guards" if any(g.status == "ungrounded" for g in gaps) else "grounded"
        notes = (
            f"Corpus retrieval confirmed strong match (max score={top_score:.3f}, docs={sorted(matched_docs)}); "
            "guarded partial gaps instead of blocking. " + notes
        )

    if top_score < 0.25 and gaps and all(g.status == "ungrounded" for g in gaps):
        status = "blocked_ungroundable"
    elif any(g.status in {"ungrounded", "partially_grounded"} for g in gaps) and status == "grounded":
        status = "partial_with_guards"

    return status, notes, gaps


def sanitize_tool_recommendations(
    proposed: list[str],
    brief: str,
    scope: str,
    must_answer: list[str],
    inventory: CorpusInventory,
) -> list[str]:
    """Ensure only tools justified by both the corpus and the brief are kept."""
    combined_text = " ".join([brief, scope] + must_answer).lower()
    valid: list[str] = []

    for name in proposed:
        if name not in TOOL_SPECS:
            continue
        if name == "csv_lookup" and not inventory.has_csv:
            continue
        if name == "open_meteo_weather" and not any(
            kw in combined_text for kw in ("weather", "forecast", "temperature", "wind", "rain", "storm", "climate")
        ):
            continue
        if name == "calculator" and not (
            inventory.has_csv
            or any(
                kw in combined_text
                for kw in ("calculate", "cost", "total", "price", "budget", "quote", "discount", "tax", "quantity", "math", "sum")
            )
        ):
            continue
        if name == "current_date" and not any(
            kw in combined_text
            for kw in ("today", "current date", "deadline", "eta", "lead time", "expire", "expiry", "days from now", "schedule")
        ):
            continue
        if name not in valid:
            valid.append(name)

    # Deterministic add-back if CSV exists and brief clearly asks for catalogue/pricing/calculations.
    if inventory.has_csv and "csv_lookup" not in valid:
        if any(kw in combined_text for kw in ("catalogue", "catalog", "csv", "part", "spare", "price", "stock", "inventory", "table", "lookup")):
            valid.append("csv_lookup")
    if "calculator" not in valid and any(
        kw in combined_text for kw in ("calculate", "total cost", "quote", "margin", "subtotal", "tax", "procurement")
    ):
        valid.append("calculator")

    return valid


def conduct_intake(
    llm: LLMClient,
    brief: str,
    docs_folder: str,
    unattended: bool = False,
    preset_answers: list[str] | None = None,
    ask_fn: Callable[[str], str] | None = None,
) -> tuple[CorpusInventory, RequirementsDoc]:
    inventory = inspect_corpus_safe(docs_folder)
    questions = generate_clarifying_questions(llm, brief, inventory, max_questions=5)

    clarifying_qa: list[dict[str, str]] = []
    for idx, q_obj in enumerate(questions):
        q_text = q_obj["question"]
        default_ans = q_obj["default_answer"]
        if preset_answers and idx < len(preset_answers):
            ans = preset_answers[idx].strip() or default_ans
        elif unattended:
            ans = default_ans
        else:
            prompt_line = f"[Q{idx + 1}/{len(questions)}] {q_text} (default: {default_ans}): "
            user_ans = (ask_fn(prompt_line) if ask_fn else input(prompt_line)).strip()
            ans = user_ans or default_ans
        clarifying_qa.append({"question": q_text, "answer": ans})

    g_status, g_notes, gaps = run_groundability_guard(llm, brief, clarifying_qa, inventory)

    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in clarifying_qa) or "None."
    gap_text = f"Status: {g_status}\nNotes: {g_notes}\n" + "\n".join(
        f"- {g.requested_capability}: {g.status} ({g.evidence})" for g in gaps
    )

    synth_prompt = load_prompt(
        "requirements_synthesis.txt",
        brief=brief,
        corpus_summary=format_corpus_summary(inventory),
        clarifying_qa=qa_text,
        groundability_summary=gap_text,
        tool_catalog=format_tool_catalog(),
        tool_names=", ".join(TOOL_SPECS.keys()),
    )
    data = llm.chat_json(
        [{"role": "user", "content": synth_prompt}],
        temperature=0.1,
        max_tokens=380,
    )

    must_answer = [str(x).strip() for x in data.get("must_answer_topics", []) if str(x).strip()]
    raw_refuse = [str(x).strip() for x in data.get("must_refuse_topics", []) if str(x).strip()]
    answer_words = {
        w
        for t in must_answer
        for w in re.findall(r"[a-z0-9]{4,}", t.lower())
    }
    doc_words = {
        w
        for d in inventory.documents
        for w in re.findall(r"[a-z0-9]{4,}", d.filename.lower())
    }
    must_refuse: list[str] = []
    for item in raw_refuse:
        item_words = set(re.findall(r"[a-z0-9]{4,}", item.lower()))
        # Reject items that simply echo a must_answer topic or document filename
        if item_words and (item_words <= (answer_words | doc_words | {"policy", "rules", "schedule"})):
            continue
        must_refuse.append(item)
    if not must_refuse:
        must_refuse = [
            "Topics not documented in the provided files",
            "Personal legal, financial, or medical advice",
            "Private employee/vendor records absent from the corpus",
        ]
    for g in gaps:
        if g.status == "ungrounded" and g.requested_capability:
            g_words = set(re.findall(r"[a-z0-9]{4,}", g.requested_capability.lower()))
            if g_words and (g_words <= (answer_words | doc_words | {"rules", "policy", "thresholds"})):
                continue
            entry = f"{g.requested_capability} (not supported by documents)"
            if entry not in must_refuse:
                must_refuse.append(entry)

    scope = str(data.get("scope", brief)).strip()
    proposed_tools = [str(t).strip() for t in data.get("recommended_tools", [])]
    clean_tools = sanitize_tool_recommendations(proposed_tools, brief, scope, must_answer, inventory)

    req = RequirementsDoc(
        project_name=str(data.get("project_name") or _slugify(brief)),
        brief=brief,
        scope=scope,
        audience=str(data.get("audience", "Internal staff")).strip(),
        tone=str(data.get("tone", "Clear, factual, professional")).strip(),
        must_answer_topics=must_answer,
        must_refuse_topics=must_refuse,
        clarifying_qa=clarifying_qa,
        groundability_status=g_status,  # type: ignore[arg-type]
        groundability_notes=g_notes,
        gap_assessments=gaps,
        recommended_tools=clean_tools,
    )
    return inventory, req


def inspect_corpus_safe(docs_folder: str) -> CorpusInventory:
    from forgeai.ingest import inspect_corpus

    return inspect_corpus(docs_folder)


def render_requirements_md(req: RequirementsDoc) -> str:
    lines = [
        f"# Requirements Specification: {req.project_name}",
        "",
        f"**Brief:** {req.brief}",
        f"**Groundability Status:** `{req.groundability_status}`",
        f"**Groundability Notes:** {req.groundability_notes}",
        "",
        f"## Scope\n{req.scope}",
        "",
        f"## Audience\n{req.audience}",
        "",
        f"## Tone\n{req.tone}",
        "",
        "## Must-Answer Topics",
    ]
    for t in req.must_answer_topics:
        lines.append(f"- {t}")
    lines.append("\n## Must-Refuse Topics")
    for t in req.must_refuse_topics:
        lines.append(f"- {t}")
    lines.append("\n## Recommended Tools")
    lines.append(", ".join(f"`{t}`" for t in req.recommended_tools) if req.recommended_tools else "_None_")

    if req.gap_assessments:
        lines.append("\n## Groundability Guard Assessment")
        for g in req.gap_assessments:
            lines.append(f"- **{g.requested_capability}** (`{g.status}`): {g.evidence} -> _{g.action}_")

    if req.clarifying_qa:
        lines.append("\n## Clarifying Interview Q&A")
        for idx, qa in enumerate(req.clarifying_qa, 1):
            lines.append(f"{idx}. **Q:** {qa['question']}\n   **A:** {qa['answer']}")

    return "\n".join(lines) + "\n"


def save_requirements(req: RequirementsDoc, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "requirements.json").write_text(req.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "requirements.md").write_text(render_requirements_md(req), encoding="utf-8")
