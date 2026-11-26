from __future__ import annotations

import json
from typing import Any

from forgeai.config import LLMClient, load_prompt
from forgeai.intake import format_corpus_summary, sanitize_tool_recommendations
from forgeai.models import (
    AgentDefinition,
    CorpusInventory,
    EvalCase,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
    TournamentCandidateResult,
)
from forgeai.tools import TOOL_SPECS


def select_tools_with_justifications(
    req: RequirementsDoc,
    inventory: CorpusInventory,
) -> tuple[list[str], dict[str, str]]:
    selected = sanitize_tool_recommendations(
        req.recommended_tools,
        req.brief,
        req.scope,
        req.must_answer_topics,
        inventory,
    )
    justifications: dict[str, str] = {}
    for name in selected:
        spec = TOOL_SPECS[name]
        if name == "csv_lookup":
            justifications[name] = "CSV catalogue/table files exist in corpus and brief requires structured item/row lookups."
        elif name == "calculator":
            justifications[name] = "Brief/domain involves exact price, quantity, tax, or total calculations."
        elif name == "current_date":
            justifications[name] = "Brief requires date-relative calculations or deadline checks."
        elif name == "open_meteo_weather":
            justifications[name] = "Brief explicitly asks for live weather/forecast information."
        else:
            justifications[name] = spec.when_to_use
    return selected, justifications


def choose_initial_retrieval_config(inventory: CorpusInventory) -> RetrievalConfig:
    if inventory.has_csv and not inventory.has_pdf:
        return RetrievalConfig(chunk_size=750, chunk_overlap=90, top_k=4, bm25_weight=0.65, tfidf_weight=0.35, max_context_chars=2600)
    if inventory.total_chars > 45_000:
        return RetrievalConfig(chunk_size=600, chunk_overlap=100, top_k=4, bm25_weight=0.55, tfidf_weight=0.45, max_context_chars=2600)
    return RetrievalConfig(chunk_size=550, chunk_overlap=90, top_k=3, bm25_weight=0.55, tfidf_weight=0.45, max_context_chars=2400)


def generate_agent_definition(
    llm: LLMClient,
    req: RequirementsDoc,
    inventory: CorpusInventory,
) -> AgentDefinition:
    tools, tool_justifications = select_tools_with_justifications(req, inventory)
    retrieval_cfg = choose_initial_retrieval_config(inventory)

    prompt = load_prompt(
        "agent_generation.txt",
        requirements_json=req.model_dump_json(indent=2),
        corpus_summary=format_corpus_summary(inventory),
        selected_tools=json.dumps(
            {t: tool_justifications[t] for t in tools}, indent=2
        )
        if tools
        else "None (pure document RAG, no external tools attached)",
    )
    try:
        data = llm.chat_json(
            [{"role": "user", "content": prompt}],
            temperature=0.15,
            max_tokens=560,
        )
    except ValueError:
        data = {}

    sys_prompt = str(data.get("system_prompt", "")).strip()
    if not sys_prompt:
        sys_prompt = (
            f"You are an assistant for {req.audience}. Scope: {req.scope}. Tone: {req.tone}. "
            "Answer strictly from the provided source passages and tool outputs, citing filenames in [brackets]. "
            "If the documents do not contain the answer, clearly refuse and state what is missing."
        )

    contract_raw = data.get("output_contract") if isinstance(data.get("output_contract"), dict) else {}
    style = str(contract_raw.get("format_style", "concise_prose"))
    if style not in {"concise_prose", "structured_bullets", "json_summary"}:
        style = "concise_prose"

    contract = OutputContract(
        citations_required=bool(contract_raw.get("citations_required", True)),
        refusal_policy=str(
            contract_raw.get(
                "refusal_policy",
                "If the retrieved documents do not support an answer, state what is missing and refuse to guess.",
            )
        ),
        max_words=int(contract_raw.get("max_words", 200) or 200),
        format_style=style,  # type: ignore[arg-type]
        require_exact_numbers=bool(contract_raw.get("require_exact_numbers", True)),
    )

    return AgentDefinition(
        name=req.project_name,
        version="1.0.0",
        docs_folder=inventory.folder_path,
        model=llm.model,
        system_prompt=sys_prompt,
        retrieval_config=retrieval_cfg,
        tools=tools,
        tool_justifications=tool_justifications,
        output_contract=contract,
    )


def run_prompt_tournament(
    llm: LLMClient,
    base_agent: AgentDefinition,
    req: RequirementsDoc,
    eval_cases: list[EvalCase],
    sample_size: int = 8,
) -> tuple[AgentDefinition, list[TournamentCandidateResult]]:
    """Stretch goal: propose 2 alternative system prompts, eval all 3 on a stratified sample, pick winner."""
    from forgeai.judge import evaluate_agent_on_cases

    prompt = load_prompt(
        "tournament_variants.txt",
        requirements_json=req.model_dump_json(indent=2),
        baseline_prompt=base_agent.system_prompt,
    )
    data = llm.chat_json(
        [{"role": "user", "content": prompt}],
        temperature=0.25,
        max_tokens=480,
    )
    candidates: list[tuple[str, str, str]] = [
        ("baseline", "Initial generated prompt", base_agent.system_prompt)
    ]
    for v in data.get("variants", [])[:2]:
        if isinstance(v, dict) and v.get("system_prompt"):
            candidates.append(
                (
                    str(v.get("name", f"variant_{len(candidates)}")),
                    str(v.get("style_note", "")),
                    str(v["system_prompt"]).strip(),
                )
            )

    # Stratified pick across categories
    by_cat: dict[str, list[EvalCase]] = {}
    for c in eval_cases:
        by_cat.setdefault(c.subcategory, []).append(c)
    sample: list[EvalCase] = []
    idx = 0
    while len(sample) < min(sample_size, len(eval_cases)):
        added = False
        for key in sorted(by_cat):
            if idx < len(by_cat[key]):
                sample.append(by_cat[key][idx])
                added = True
                if len(sample) >= sample_size:
                    break
        if not added:
            break
        idx += 1

    results: list[TournamentCandidateResult] = []
    best_idx = 0
    best_score = -1.0

    for i, (cname, note, sys_p) in enumerate(candidates):
        cand_def = base_agent.model_copy(update={"system_prompt": sys_p})
        _, scorecard = evaluate_agent_on_cases(llm, cand_def, sample, iteration=0)
        composite = 0.6 * scorecard.pass_rate + 0.25 * scorecard.grounded_rate + 0.15 * scorecard.avg_fact_recall
        results.append(
            TournamentCandidateResult(
                candidate_name=cname,
                style_note=note,
                pass_rate=scorecard.pass_rate,
                grounded_rate=scorecard.grounded_rate,
                avg_fact_recall=scorecard.avg_fact_recall,
                refusal_accuracy=scorecard.refusal_accuracy,
                sample_size=len(sample),
                selected=False,
            )
        )
        if composite > best_score:
            best_score = composite
            best_idx = i

    results[best_idx].selected = True
    winner_prompt = candidates[best_idx][2]
    winner_def = base_agent.model_copy(update={"system_prompt": winner_prompt})
    return winner_def, results
