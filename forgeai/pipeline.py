from __future__ import annotations

from pathlib import Path
from typing import Callable

from forgeai.config import LLMClient, RunBudget
from forgeai.eval_gen import generate_eval_set
from forgeai.generator import generate_agent_definition, run_prompt_tournament
from forgeai.intake import conduct_intake, render_requirements_md, save_requirements
from forgeai.models import RequirementsDoc
from forgeai.optimizer import run_critic_optimizer_loop
from forgeai.reporter import save_run_artifacts


def run_factory_pipeline(
    brief: str,
    docs_folder: str,
    out_dir: str | Path,
    model: str | None = None,
    unattended: bool = False,
    preset_answers: list[str] | None = None,
    enable_tournament: bool = False,
    max_iterations: int = 3,
    max_tokens: int = 300_000,
    max_seconds: float = 2400.0,
    target_eval_cases: int = 22,
    force_on_blocked: bool = False,
    log_fn: Callable[[str], None] | None = None,
    ask_fn: Callable[[str], str] | None = None,
    checkpoint_fn: Callable[[RequirementsDoc, Path], RequirementsDoc | None] | None = None,
) -> dict[str, object]:
    log = log_fn or print
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    budget = RunBudget(max_tokens=max_tokens, max_seconds=max_seconds)
    llm = LLMClient(model=model, budget=budget)

    log(f"[1/6] Inspecting corpus '{docs_folder}' and running intake interview...")
    inventory, req = conduct_intake(
        llm=llm,
        brief=brief,
        docs_folder=docs_folder,
        unattended=unattended,
        preset_answers=preset_answers,
        ask_fn=ask_fn,
    )
    save_requirements(req, out_path)
    log(f"      Groundability status: {req.groundability_status} | Tools: {req.recommended_tools}")

    if req.groundability_status == "blocked_ungroundable" and not force_on_blocked:
        log("[!] Groundability guard BLOCKED agent generation: brief is not supported by documents.")
        blocked_report = (
            f"# ForgeAI Quality Report: BLOCKED (Ungroundable)\n\n"
            f"**Brief:** {req.brief}\n\n"
            f"**Reason:** {req.groundability_notes}\n\n"
            f"No agent definition was generated because doing so would force hallucination.\n"
        )
        (out_path / "report.md").write_text(blocked_report, encoding="utf-8")
        return {"status": "blocked_ungroundable", "requirements": req, "out_dir": str(out_path)}

    # Optional Human Checkpoint (interactive)
    if checkpoint_fn is not None and not unattended:
        edited = checkpoint_fn(req, out_path)
        if edited is None:
            return {"status": "aborted_at_checkpoint", "requirements": req, "out_dir": str(out_path)}
        req = edited
        save_requirements(req, out_path)

    log("[2/6] Generating initial declarative agent definition...")
    agent_def = generate_agent_definition(llm, req, inventory)
    log(f"      Attached tools: {agent_def.tools} | Chunking: {agent_def.retrieval_config.chunk_size}/{agent_def.retrieval_config.chunk_overlap}")

    log(f"[3/6] Auto-generating evaluation set (>=20 cases) from '{docs_folder}'...")
    eval_cases = generate_eval_set(llm, req, inventory, target_total=target_eval_cases)
    log(f"      Generated {len(eval_cases)} verified eval cases.")

    tournament_results = None
    if enable_tournament and not budget.exhausted()[0]:
        log("[4/6] Running Prompt Tournament across 3 candidate system prompts...")
        agent_def, tournament_results = run_prompt_tournament(
            llm, agent_def, req, eval_cases, sample_size=min(6, len(eval_cases))
        )
        winner = next((t.candidate_name for t in tournament_results if t.selected), "baseline")
        log(f"      Tournament winner: {winner}")
    else:
        log("[4/6] Skipping prompt tournament (disabled or budget constraint).")

    log(f"[5/6] Running Critic-Optimizer loop (max {max_iterations} iterations)...")
    final_agent, scorecards, patch_logs, final_results, stop_reason = run_critic_optimizer_loop(
        llm=llm,
        initial_agent=agent_def,
        req=req,
        eval_cases=eval_cases,
        budget=budget,
        max_iterations=max_iterations,
        log_fn=log,
    )

    log("[6/6] Saving artifacts and honest quality report...")
    save_run_artifacts(
        out_dir=out_path,
        req=req,
        final_agent=final_agent,
        eval_cases=eval_cases,
        scorecards=scorecards,
        patch_logs=patch_logs,
        final_results=final_results,
        stop_reason=stop_reason,
        budget=budget,
        tournament_results=tournament_results,
    )

    best_sc = max(scorecards, key=lambda s: (s.pass_rate, s.grounded_rate))
    log(
        f"Done! Retained v{final_agent.version} -> {best_sc.passed_cases}/{best_sc.total_cases} "
        f"({best_sc.pass_rate:.1%}) | Stop: {stop_reason}"
    )
    return {
        "status": "completed",
        "requirements": req,
        "agent_definition": final_agent,
        "scorecards": scorecards,
        "patch_logs": patch_logs,
        "eval_cases": eval_cases,
        "final_results": final_results,
        "tournament_results": tournament_results,
        "stop_reason": stop_reason,
        "out_dir": str(out_path),
    }
