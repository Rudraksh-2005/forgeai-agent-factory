from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forgeai.config import LLMClient
from forgeai.intake import render_requirements_md
from forgeai.judge import evaluate_agent_on_cases
from forgeai.models import AgentDefinition, EvalCase, RequirementsDoc
from forgeai.pipeline import run_factory_pipeline
from forgeai.regress import run_regression_check
from forgeai.runner import AgentRuntime

app = typer.Typer(help="ForgeAI: autonomous agent factory, evaluator, and generic runner.")
console = Console()


def _interactive_checkpoint(req: RequirementsDoc, out_path: Path) -> RequirementsDoc | None:
    console.print(Panel(render_requirements_md(req), title="Requirements Checkpoint", expand=False))
    choice = typer.prompt(
        "Approve requirements? [y]es / [e]dit in file & reload / [n]o (abort)",
        default="y",
    ).strip().lower()
    if choice.startswith("n"):
        return None
    if choice.startswith("e"):
        req_file = out_path / "requirements.json"
        console.print(f"Edit [bold]{req_file}[/bold] and press Enter when ready...")
        input()
        return RequirementsDoc.model_validate_json(req_file.read_text(encoding="utf-8"))
    return req


@app.command()
def build(
    brief: str = typer.Option(..., "--brief", "-b", help="One-paragraph brief describing the desired agent."),
    docs: Path = typer.Option(..., "--docs", "-d", help="Path to the folder of documents."),
    out: Path = typer.Option(Path("runs/latest"), "--out", "-o", help="Output directory for all run artifacts."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Ollama model name (default: mistral:latest)."),
    unattended: bool = typer.Option(False, "--unattended", help="Run without interactive prompts."),
    answers_file: Optional[Path] = typer.Option(None, "--answers-file", help="Optional JSON list of preset answers."),
    tournament: bool = typer.Option(False, "--tournament", help="Run 3-way prompt tournament before optimizing."),
    max_iters: int = typer.Option(3, "--max-iters", help="Maximum critic-optimizer iterations."),
    max_tokens: int = typer.Option(300_000, "--max-tokens", help="Token budget per run."),
    max_seconds: float = typer.Option(2400.0, "--max-seconds", help="Wall-clock time budget in seconds."),
    eval_cases: int = typer.Option(22, "--eval-cases", help="Target number of generated eval cases (>=20)."),
    checkpoint: bool = typer.Option(False, "--checkpoint", help="Pause for human approval/edit of requirements."),
) -> None:
    """Autonomously interview, audit groundability, build, test, and optimize an agent."""
    preset = None
    if answers_file and answers_file.exists():
        preset = json.loads(answers_file.read_text(encoding="utf-8"))

    res = run_factory_pipeline(
        brief=brief,
        docs_folder=str(docs),
        out_dir=out,
        model=model,
        unattended=unattended,
        preset_answers=preset,
        enable_tournament=tournament,
        max_iterations=max_iters,
        max_tokens=max_tokens,
        max_seconds=max_seconds,
        target_eval_cases=max(20, eval_cases),
        log_fn=lambda msg: console.print(msg),
        checkpoint_fn=_interactive_checkpoint if checkpoint else None,
    )
    if res["status"] == "blocked_ungroundable":
        raise typer.Exit(code=2)


@app.command()
def chat(
    agent_path: Path = typer.Argument(..., help="Path to agent_definition.json (or a run directory)."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override model name."),
    show_sources: bool = typer.Option(True, "--sources/--no-sources", help="Show retrieved sources & tool calls."),
) -> None:
    """Minimal generic CLI chat runner that loads any produced agent definition."""
    target = agent_path / "agent_definition.json" if agent_path.is_dir() else agent_path
    agent_def = AgentDefinition.model_validate_json(target.read_text(encoding="utf-8"))
    if model:
        agent_def = agent_def.model_copy(update={"model": model})

    runtime = AgentRuntime(agent_def)
    console.print(
        Panel(
            f"Loaded [bold]{agent_def.name}[/bold] v{agent_def.version}\n"
            f"Docs: {agent_def.docs_folder}\n"
            f"Tools: {agent_def.tools or 'None'} | Model: {agent_def.model}\n"
            "Type 'exit' or 'quit' to stop.",
            title="ForgeAI Generic Agent Runner",
        )
    )

    history: list[dict[str, str]] = []
    while True:
        try:
            q = console.input("[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        out = runtime.answer(q, history=history)
        console.print(f"\n[bold green]Agent>[/bold green] {out['answer']}\n")
        if show_sources:
            console.print(
                f"[dim]Sources: {out['retrieved_sources']} | "
                f"Tools: {[t['tool'] for t in out['tool_calls_made']]} | "
                f"{out['latency_sec']}s[/dim]\n"
            )
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": out["answer"]})


@app.command("eval")
def eval_cmd(
    agent_path: Path = typer.Argument(..., help="Path to agent_definition.json"),
    eval_set: Path = typer.Option(..., "--eval-set", "-e", help="Path to eval_set.json"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Optional path to save eval results JSON."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override model name."),
) -> None:
    """Evaluate any declarative agent definition (including manual baselines) on an eval set."""
    agent_def = AgentDefinition.model_validate_json(agent_path.read_text(encoding="utf-8"))
    if model:
        agent_def = agent_def.model_copy(update={"model": model})
    cases = [EvalCase.model_validate(x) for x in json.loads(eval_set.read_text(encoding="utf-8"))]
    llm = LLMClient(model=agent_def.model)
    results, sc = evaluate_agent_on_cases(llm, agent_def, cases, iteration=0)

    tbl = Table(title=f"Evaluation: {agent_def.name}")
    tbl.add_column("Metric")
    tbl.add_column("Value")
    tbl.add_row("Passed", f"{sc.passed_cases}/{sc.total_cases} ({sc.pass_rate:.1%})")
    tbl.add_row("Grounded Rate", f"{sc.grounded_rate:.1%}")
    tbl.add_row("Avg Fact Recall", f"{sc.avg_fact_recall:.1%}")
    tbl.add_row("Refusal Accuracy", f"{sc.refusal_accuracy:.1%}")
    tbl.add_row("Failures", json.dumps(sc.failure_counts))
    console.print(tbl)

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"scorecard": sc.model_dump(), "results": [r.model_dump() for r in results]}, indent=2),
            encoding="utf-8",
        )


@app.command()
def regress(
    run_dir: Path = typer.Argument(..., help="Existing run directory containing agent_definition.json and eval_set.json"),
    new_docs: Path = typer.Option(..., "--new-docs", help="Updated document folder to test against."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override model name."),
) -> None:
    """Regression mode: re-run saved evals against updated documents and report what broke."""
    report, _ = run_regression_check(run_dir, new_docs, model=model)
    console.print(report)


if __name__ == "__main__":
    app()
