from __future__ import annotations

import json
from pathlib import Path

from forgeai.config import LLMClient
from forgeai.judge import evaluate_agent_on_cases
from forgeai.models import AgentDefinition, CaseEvalResult, EvalCase


def run_regression_check(
    run_dir: str | Path,
    new_docs_folder: str | Path,
    model: str | None = None,
) -> tuple[str, list[CaseEvalResult]]:
    """Stretch goal: re-run existing eval set when documents change and report regressions."""
    rdir = Path(run_dir)
    agent_def = AgentDefinition.model_validate_json(
        (rdir / "agent_definition.json").read_text(encoding="utf-8")
    )
    old_results = [
        CaseEvalResult.model_validate(x)
        for x in json.loads((rdir / "eval_results.json").read_text(encoding="utf-8"))
    ]
    eval_cases = [
        EvalCase.model_validate(x)
        for x in json.loads((rdir / "eval_set.json").read_text(encoding="utf-8"))
    ]

    updated_agent = agent_def.model_copy(
        update={
            "docs_folder": str(Path(new_docs_folder).resolve()),
            "model": model or agent_def.model,
        }
    )
    llm = LLMClient(model=updated_agent.model)
    new_results, new_sc = evaluate_agent_on_cases(llm, updated_agent, eval_cases, iteration=0)

    old_by_id = {r.case_id: r for r in old_results}
    regressions: list[tuple[CaseEvalResult, CaseEvalResult]] = []
    improvements: list[tuple[CaseEvalResult, CaseEvalResult]] = []
    still_failing: list[CaseEvalResult] = []

    for nr in new_results:
        old = old_by_id.get(nr.case_id)
        if old and old.passed and not nr.passed:
            regressions.append((old, nr))
        elif old and not old.passed and nr.passed:
            improvements.append((old, nr))
        elif not nr.passed:
            still_failing.append(nr)

    old_pass = sum(1 for r in old_results if r.passed)
    lines = [
        f"# Regression Report: {agent_def.name}",
        "",
        f"**Previous Docs:** `{agent_def.docs_folder}` ({old_pass}/{len(old_results)} passed)",
        f"**Updated Docs:** `{updated_agent.docs_folder}` ({new_sc.passed_cases}/{new_sc.total_cases} passed, {new_sc.pass_rate:.1%})",
        "",
        f"## Regressions (Passed Before -> Failed Now): {len(regressions)}",
    ]
    if not regressions:
        lines.append("No regressions detected.")
    for old_r, new_r in regressions:
        lines.append(
            f"- **{new_r.case_id}** (`{new_r.failure_category}`): {new_r.question}\n"
            f"  - Previous answer: {old_r.agent_answer[:180].replace(chr(10), ' ')}\n"
            f"  - New answer: {new_r.agent_answer[:180].replace(chr(10), ' ')}\n"
            f"  - Judge: {new_r.judge_reasoning}"
        )

    lines.append(f"\n## Newly Passing (Failed Before -> Passed Now): {len(improvements)}")
    for _, new_r in improvements:
        lines.append(f"- **{new_r.case_id}**: {new_r.question}")

    lines.append(f"\n## Persistent Failures: {len(still_failing)}")
    for nr in still_failing:
        lines.append(f"- **{nr.case_id}** (`{nr.failure_category}`): {nr.question}")

    report = "\n".join(lines) + "\n"
    (rdir / "regression_report.md").write_text(report, encoding="utf-8")
    return report, new_results
