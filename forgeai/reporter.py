from __future__ import annotations

import json
from pathlib import Path

from forgeai.config import RunBudget
from forgeai.models import (
    AgentDefinition,
    CaseEvalResult,
    EvalCase,
    IterationScorecard,
    PatchLogEntry,
    RequirementsDoc,
    TournamentCandidateResult,
)


def render_honest_report(
    req: RequirementsDoc,
    final_agent: AgentDefinition,
    scorecards: list[IterationScorecard],
    patch_logs: list[PatchLogEntry],
    final_results: list[CaseEvalResult],
    stop_reason: str,
    budget: RunBudget,
    tournament_results: list[TournamentCandidateResult] | None = None,
) -> str:
    final_sc = scorecards[-1] if scorecards else None
    best_sc = max(scorecards, key=lambda s: (s.pass_rate, s.grounded_rate, s.avg_fact_recall)) if scorecards else None

    lines: list[str] = [
        f"# ForgeAI Quality Report: {final_agent.name}",
        "",
        f"**Brief:** {req.brief}",
        f"**Model:** `{final_agent.model}`",
        f"**Groundability Status:** `{req.groundability_status}`",
        f"**Tools Attached:** {', '.join(f'`{t}`' for t in final_agent.tools) if final_agent.tools else '_None_'}",
        f"**Optimizer Stop Reason:** `{stop_reason}`",
        f"**Resource Usage:** {budget.llm_calls} LLM calls, ~{budget.tokens_used:,} tokens, {budget.elapsed_seconds():.1f}s elapsed",
        "",
    ]

    if final_agent.tool_justifications:
        lines.append("## Tool Selection Rationale")
        for tool_name, reason in final_agent.tool_justifications.items():
            lines.append(f"- `{tool_name}`: {reason}")
        lines.append("")

    if tournament_results:
        lines.extend(
            [
                "## Prompt Tournament Results",
                "| Candidate | Style | Pass Rate | Grounded | Fact Recall | Refusal Acc | Selected |",
                "|---|---|---:|---:|---:|---:|:---:|",
            ]
        )
        for tr in tournament_results:
            mark = "YES" if tr.selected else ""
            lines.append(
                f"| `{tr.candidate_name}` | {tr.style_note} | {tr.pass_rate:.1%} | "
                f"{tr.grounded_rate:.1%} | {tr.avg_fact_recall:.1%} | {tr.refusal_accuracy:.1%} | {mark} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Per-Iteration Scorecard",
            "| Iter | Passed | Pass Rate | Grounded | Fact Recall | Refusal Acc | Ctx Recall | Retrieval Miss | Prompt Defect | Hallucination | Wrong Refusal |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sc in scorecards:
        fc = sc.failure_counts
        lines.append(
            f"| {sc.iteration} | {sc.passed_cases}/{sc.total_cases} | {sc.pass_rate:.1%} | "
            f"{sc.grounded_rate:.1%} | {sc.avg_fact_recall:.1%} | {sc.refusal_accuracy:.1%} | "
            f"{sc.avg_context_recall:.1%} | {fc.get('retrieval_miss', 0)} | "
            f"{fc.get('prompt_defect', 0)} | {fc.get('hallucination', 0)} | {fc.get('wrong_refusal', 0)} |"
        )
    lines.append("")

    if patch_logs:
        lines.append("## Critic-Optimizer Patch Log")
        for p in patch_logs:
            status = "KEPT" if p.kept else "REVERTED (did not improve)"
            lines.append(
                f"### Iteration {p.iteration} — Target: `{p.target_category}` [{status}]\n"
                f"- **Score:** {p.score_before:.1%} -> {p.score_after:.1%}\n"
                f"- **Failures addressed:** {', '.join(p.failures_addressed)}\n"
                f"- **What changed:** {p.what_changed}\n"
                f"- **Why:** {p.why}\n"
            )
    else:
        lines.append("## Critic-Optimizer Patch Log\nNo optimization patches were needed.\n")

    failures = [r for r in final_results if not r.passed]
    lines.append("## What Still Fails and Why (Best Retained Agent)")
    if best_sc:
        lines.append(
            f"Final retained agent (`v{final_agent.version}`) achieved **{best_sc.passed_cases}/{best_sc.total_cases} "
            f"({best_sc.pass_rate:.1%})** pass rate, **{best_sc.grounded_rate:.1%}** groundedness, and "
            f"**{best_sc.avg_fact_recall:.1%}** fact recall.\n"
        )
    if not failures:
        lines.append("All generated evaluation cases passed on the retained build.\n")
    else:
        for f in failures:
            missed = [fc.fact for fc in f.fact_checks if not fc.supported]
            lines.append(
                f"- **{f.case_id}** (`{f.category}/{f.subcategory}` -> **`{f.failure_category}`**)\n"
                f"  - **Question:** {f.question}\n"
                f"  - **Retrieved Sources:** {f.retrieved_sources or 'None'} (ctx_recall={f.context_recall:.2f})\n"
                f"  - **Missed Expected Facts:** {missed if missed else 'N/A'}\n"
                f"  - **Deterministic Flags:** {f.deterministic_flags or 'None'}\n"
                f"  - **Judge Reasoning:** {f.judge_reasoning or 'N/A'}\n"
                f"  - **Agent Answer Excerpt:** {f.agent_answer[:240].replace(chr(10), ' ')}\n"
            )

    if req.gap_assessments:
        partial_or_ungrounded = [g for g in req.gap_assessments if g.status != "grounded"]
        if partial_or_ungrounded:
            lines.append("## Known Groundability Gaps")
            for g in partial_or_ungrounded:
                lines.append(f"- **{g.requested_capability}** (`{g.status}`): {g.evidence}")
            lines.append("")

    return "\n".join(lines)


def save_run_artifacts(
    out_dir: Path,
    req: RequirementsDoc,
    final_agent: AgentDefinition,
    eval_cases: list[EvalCase],
    scorecards: list[IterationScorecard],
    patch_logs: list[PatchLogEntry],
    final_results: list[CaseEvalResult],
    stop_reason: str,
    budget: RunBudget,
    tournament_results: list[TournamentCandidateResult] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "agent_definition.json").write_text(
        final_agent.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_dir / "eval_set.json").write_text(
        json.dumps([c.model_dump() for c in eval_cases], indent=2), encoding="utf-8"
    )
    (out_dir / "scorecard.json").write_text(
        json.dumps([s.model_dump() for s in scorecards], indent=2), encoding="utf-8"
    )
    (out_dir / "iteration_logs.json").write_text(
        json.dumps([p.model_dump() for p in patch_logs], indent=2), encoding="utf-8"
    )
    (out_dir / "eval_results.json").write_text(
        json.dumps([r.model_dump() for r in final_results], indent=2), encoding="utf-8"
    )
    if tournament_results:
        (out_dir / "tournament.json").write_text(
            json.dumps([t.model_dump() for t in tournament_results], indent=2), encoding="utf-8"
        )
    report_md = render_honest_report(
        req=req,
        final_agent=final_agent,
        scorecards=scorecards,
        patch_logs=patch_logs,
        final_results=final_results,
        stop_reason=stop_reason,
        budget=budget,
        tournament_results=tournament_results,
    )
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
