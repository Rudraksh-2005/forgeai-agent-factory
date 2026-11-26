"""Compare the ForgeAI-generated HR agent against the hand-written human baseline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forgeai.config import LLMClient
from forgeai.judge import evaluate_agent_on_cases
from forgeai.models import AgentDefinition, EvalCase


def main() -> None:
    run_dir = Path("runs/demo_hr_assistant")
    factory_agent = AgentDefinition.model_validate_json(
        (run_dir / "agent_definition.json").read_text(encoding="utf-8")
    )
    manual_agent = AgentDefinition.model_validate_json(
        Path("baselines/hr_manual_agent.json").read_text(encoding="utf-8")
    ).model_copy(update={"model": factory_agent.model, "docs_folder": factory_agent.docs_folder})

    eval_cases = [
        EvalCase.model_validate(x)
        for x in json.loads((run_dir / "eval_set.json").read_text(encoding="utf-8"))
    ]
    factory_results = json.loads((run_dir / "eval_results.json").read_text(encoding="utf-8"))
    factory_sc = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))[-1]

    llm = LLMClient(model=factory_agent.model)
    manual_results, manual_sc = evaluate_agent_on_cases(llm, manual_agent, eval_cases, iteration=0)

    f_by_id = {r["case_id"]: r for r in factory_results}
    m_by_id = {r.case_id: r for r in manual_results}

    factory_wins = [cid for cid in f_by_id if f_by_id[cid]["passed"] and not m_by_id[cid].passed]
    manual_wins = [cid for cid in f_by_id if (not f_by_id[cid]["passed"]) and m_by_id[cid].passed]

    lines = [
        "# Factory vs Human Baseline Comparison (HR Policy Assistant)",
        "",
        f"Evaluated on identical auto-generated test set (`{len(eval_cases)}` cases) using `{factory_agent.model}`.",
        "",
        "| Metric | Factory Agent (`v" + factory_agent.version + "`) | Hand-Written Baseline |",
        "|---|---:|---:|",
        f"| Pass Rate | {factory_sc['pass_rate']:.1%} ({factory_sc['passed_cases']}/{factory_sc['total_cases']}) | {manual_sc.pass_rate:.1%} ({manual_sc.passed_cases}/{manual_sc.total_cases}) |",
        f"| Grounded Rate | {factory_sc['grounded_rate']:.1%} | {manual_sc.grounded_rate:.1%} |",
        f"| Avg Fact Recall | {factory_sc['avg_fact_recall']:.1%} | {manual_sc.avg_fact_recall:.1%} |",
        f"| Refusal Accuracy | {factory_sc['refusal_accuracy']:.1%} | {manual_sc.refusal_accuracy:.1%} |",
        f"| Avg Context Recall | {factory_sc['avg_context_recall']:.1%} | {manual_sc.avg_context_recall:.1%} |",
        "",
        f"## Where the Factory Beats the Human Baseline ({len(factory_wins)} cases)",
    ]
    if not factory_wins:
        lines.append("- None on this run.")
    for cid in factory_wins:
        mr = m_by_id[cid]
        lines.append(f"- **{cid}** (`{mr.subcategory}`): Baseline failed with `{mr.failure_category}` — {mr.question}")

    lines.append(f"\n## Where the Human Baseline Beats the Factory ({len(manual_wins)} cases)")
    if not manual_wins:
        lines.append("- None on this run.")
    for cid in manual_wins:
        fr = f_by_id[cid]
        lines.append(f"- **{cid}** (`{fr['subcategory']}`): Factory failed with `{fr['failure_category']}` — {fr['question']}")

    report = "\n".join(lines) + "\n"
    Path("baselines/comparison_report.md").write_text(report, encoding="utf-8")
    Path("baselines/manual_results.json").write_text(
        json.dumps({"scorecard": manual_sc.model_dump(), "results": [r.model_dump() for r in manual_results]}, indent=2),
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
