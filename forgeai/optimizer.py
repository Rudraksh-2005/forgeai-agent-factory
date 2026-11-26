from __future__ import annotations

from collections import Counter
from typing import Any

from forgeai.config import LLMClient, RunBudget, load_prompt
from forgeai.judge import evaluate_agent_on_cases
from forgeai.models import (
    AgentDefinition,
    CaseEvalResult,
    EvalCase,
    IterationScorecard,
    PatchLogEntry,
    RequirementsDoc,
)
from forgeai.runner import AgentRuntime


def _apply_targeted_retrieval_fix(
    agent_def: AgentDefinition,
    failures: list[CaseEvalResult],
) -> tuple[AgentDefinition, str, str, dict[str, Any]]:
    cfg = agent_def.retrieval_config.model_copy()
    changes: list[str] = []

    if cfg.top_k < 7:
        old_k = cfg.top_k
        cfg.top_k = min(7, cfg.top_k + 2)
        changes.append(f"top_k: {old_k} -> {cfg.top_k}")
    if not cfg.include_neighbor_chunks:
        cfg.include_neighbor_chunks = True
        changes.append("include_neighbor_chunks: False -> True")
    elif not cfg.multi_query:
        cfg.multi_query = True
        changes.append("multi_query: False -> True")
    elif cfg.chunk_size > 520:
        old_cs = cfg.chunk_size
        cfg.chunk_size = 500
        cfg.chunk_overlap = 140
        changes.append(f"chunk_size: {old_cs} -> 500, chunk_overlap -> 140")
    if cfg.min_score_threshold > 0.03:
        old_th = cfg.min_score_threshold
        cfg.min_score_threshold = round(max(0.02, cfg.min_score_threshold - 0.03), 3)
        changes.append(f"min_score_threshold: {old_th} -> {cfg.min_score_threshold}")
    if cfg.max_context_chars < 8500:
        cfg.max_context_chars = 8500

    what_changed = "Updated retrieval_config (" + ", ".join(changes) + ")"
    why = (
        f"Context recall averaged "
        f"{sum(f.context_recall for f in failures) / max(1, len(failures)):.2f} across "
        f"{len(failures)} retrieval_miss cases."
    )
    updated = agent_def.model_copy(update={"retrieval_config": cfg})
    return updated, what_changed, why, cfg.model_dump()


def _apply_targeted_prompt_fix(
    llm: LLMClient,
    agent_def: AgentDefinition,
    req: RequirementsDoc,
    target_category: str,
    failures: list[CaseEvalResult],
) -> tuple[AgentDefinition, str, str, dict[str, Any]]:
    failure_lines = []
    for f in failures[:5]:
        missed = [fc.fact for fc in f.fact_checks if not fc.supported]
        failure_lines.append(
            f"- {f.case_id} ({f.subcategory}): Q='{f.question}' | "
            f"retrieved={f.retrieved_sources} | ctx_recall={f.context_recall} | "
            f"missed_facts={missed[:3]} | flags={f.deterministic_flags} | judge={f.judge_reasoning}"
        )

    prompt = load_prompt(
        "critic_patch.txt",
        scope=req.scope,
        system_prompt=agent_def.system_prompt,
        target_category=target_category,
        failure_details="\n".join(failure_lines),
    )

    data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=280)
    action = str(data.get("action", "append_rule"))
    target_sub = str(data.get("target_substring", "")).strip()
    repl_sub = str(data.get("replacement_substring", "")).strip()
    why = str(data.get("why", f"Targeted fix for {target_category}")).strip()

    old_prompt = agent_def.system_prompt
    new_prompt = old_prompt
    what_changed = ""

    if action == "replace_section" and target_sub and target_sub in old_prompt and repl_sub:
        new_prompt = old_prompt.replace(target_sub, repl_sub, 1)
        what_changed = f"Replaced prompt section '{target_sub[:60]}...' -> '{repl_sub[:60]}...'"
    elif repl_sub:
        if repl_sub not in old_prompt:
            new_prompt = old_prompt.rstrip() + "\n\nTargeted Rule:\n" + repl_sub
            what_changed = f"Appended rule to system_prompt: '{repl_sub[:90]}'"
    else:
        # Deterministic targeted fallback rule based on failure category
        fallback_rules = {
            "hallucination": (
                "STRICT GROUNDING CHECK: Never output any number, date, dollar amount, or policy clause "
                "not verbatim in the retrieved context or tool output. If asked about an uncovered topic, refuse explicitly."
            ),
            "wrong_refusal": (
                "PARTIAL EVIDENCE RULE: Do not refuse if relevant facts exist in the retrieved context. "
                "Answer the supported part directly with citations, and note only missing details if any."
            ),
            "prompt_defect": (
                "COMPLETENESS & SYNTHESIS RULE: Check every retrieved chunk and tool result, include all relevant "
                "figures/conditions, and combine facts across multiple source documents when needed."
            ),
        }
        rule = fallback_rules.get(target_category, fallback_rules["prompt_defect"])
        if rule not in old_prompt:
            new_prompt = old_prompt.rstrip() + "\n\n" + rule
        what_changed = f"Appended {target_category} guard rule to system_prompt."

    updated = agent_def.model_copy(update={"system_prompt": new_prompt})
    return updated, what_changed, why, {"action": action, "added_chars": len(new_prompt) - len(old_prompt)}


def run_critic_optimizer_loop(
    llm: LLMClient,
    initial_agent: AgentDefinition,
    req: RequirementsDoc,
    eval_cases: list[EvalCase],
    budget: RunBudget,
    max_iterations: int = 3,
    target_pass_rate: float = 0.95,
    log_fn: Any = None,
) -> tuple[
    AgentDefinition,
    list[IterationScorecard],
    list[PatchLogEntry],
    list[CaseEvalResult],
    str,
]:
    log = log_fn or (lambda msg: None)
    scorecards: list[IterationScorecard] = []
    patch_logs: list[PatchLogEntry] = []

    runtime = AgentRuntime(initial_agent, llm=llm)
    current_results, base_sc = evaluate_agent_on_cases(
        llm, initial_agent, eval_cases, iteration=0, runtime=runtime
    )
    scorecards.append(base_sc)
    log(
        f"      Iter 0 baseline: {base_sc.passed_cases}/{base_sc.total_cases} ({base_sc.pass_rate:.1%}) | "
        f"grounded={base_sc.grounded_rate:.1%} | failures={base_sc.failure_counts}",
    )

    best_agent = initial_agent
    best_scorecard = base_sc
    best_results = current_results
    working_agent = initial_agent
    stop_reason = "completed_max_iterations"

    for it in range(1, max_iterations + 1):
        if best_scorecard.pass_rate >= target_pass_rate:
            stop_reason = f"target_pass_rate_reached ({best_scorecard.pass_rate:.1%})"
            break

        exhausted, msg = budget.exhausted()
        if exhausted:
            stop_reason = msg
            break

        failures = [r for r in best_results if not r.passed]
        if not failures:
            stop_reason = "all_cases_passed"
            break

        cat_counts = Counter(f.failure_category for f in failures if f.failure_category != "none")
        if not cat_counts:
            stop_reason = "no_actionable_failures"
            break

        # Prioritize retrieval misses first if they dominate or tie, else highest-count defect
        top_cat, _ = cat_counts.most_common(1)[0]
        if cat_counts.get("retrieval_miss", 0) >= max(2, cat_counts[top_cat] - 1):
            target_cat = "retrieval_miss"
        else:
            target_cat = top_cat

        target_failures = [f for f in failures if f.failure_category == target_cat]
        score_before = best_scorecard.pass_rate

        if target_cat == "retrieval_miss":
            candidate_agent, what_changed, why, details = _apply_targeted_retrieval_fix(
                working_agent, target_failures
            )
        else:
            candidate_agent, what_changed, why, details = _apply_targeted_prompt_fix(
                llm, working_agent, req, target_cat, target_failures
            )

        cand_runtime = AgentRuntime(candidate_agent, llm=llm)
        cand_results, cand_sc = evaluate_agent_on_cases(
            llm, candidate_agent, eval_cases, iteration=it, runtime=cand_runtime
        )
        scorecards.append(cand_sc)
        log(
            f"      Iter {it} ({target_cat}): {score_before:.1%} -> {cand_sc.pass_rate:.1%} | "
            f"grounded={cand_sc.grounded_rate:.1%} | failures={cand_sc.failure_counts}",
        )

        kept = cand_sc.pass_rate > best_scorecard.pass_rate or (
            cand_sc.pass_rate == best_scorecard.pass_rate
            and (cand_sc.grounded_rate + cand_sc.avg_fact_recall)
            > (best_scorecard.grounded_rate + best_scorecard.avg_fact_recall)
        )

        patch_logs.append(
            PatchLogEntry(
                iteration=it,
                target_category=target_cat,
                what_changed=what_changed,
                why=why,
                failures_addressed=[f.case_id for f in target_failures],
                score_before=score_before,
                score_after=cand_sc.pass_rate,
                kept=kept,
                details=details,
            )
        )

        if kept:
            gain = cand_sc.pass_rate - best_scorecard.pass_rate
            best_agent = candidate_agent.model_copy(update={"version": f"1.{it}.0"})
            best_scorecard = cand_sc
            best_results = cand_results
            working_agent = best_agent
            if it >= 2 and gain < budget.min_gain_per_iter and best_scorecard.pass_rate >= 0.75:
                stop_reason = f"diminishing_returns (gain={gain:.3f} < {budget.min_gain_per_iter})"
                break
        else:
            # Keep working_agent at best_agent so a bad patch doesn't compound,
            # while still recording the unsuccessful attempt honestly.
            working_agent = best_agent

    return best_agent, scorecards, patch_logs, best_results, stop_reason
