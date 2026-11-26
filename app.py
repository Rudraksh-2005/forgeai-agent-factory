from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from forgeai.models import AgentDefinition, RequirementsDoc
from forgeai.pipeline import run_factory_pipeline
from forgeai.runner import AgentRuntime

st.set_page_config(page_title="ForgeAI — Agent Factory & Runner", layout="wide")
st.title("ForgeAI: Autonomous Agent Factory")

RUNS_ROOT = Path("runs")


def list_run_dirs() -> list[Path]:
    if not RUNS_ROOT.exists():
        return []
    return sorted(
        [p for p in RUNS_ROOT.iterdir() if p.is_dir() and (p / "agent_definition.json").exists()]
    )


tab_chat, tab_build, tab_reports = st.tabs(["Chat Runner", "Build New Agent", "Inspect Run Artifacts"])

with tab_chat:
    st.subheader("Generic Agent Chat Runner")
    run_dirs = list_run_dirs()
    if not run_dirs:
        st.info("No built agents found under `runs/`. Build one in the 'Build New Agent' tab or via CLI.")
    else:
        selected_dir = st.selectbox("Select built agent run", run_dirs, format_func=lambda p: p.name)
        agent_def = AgentDefinition.model_validate_json(
            (selected_dir / "agent_definition.json").read_text(encoding="utf-8")
        )
        col1, col2 = st.columns([2, 1])
        with col2:
            st.markdown("**Agent Configuration**")
            st.write(f"- **Name:** `{agent_def.name}` (v{agent_def.version})")
            st.write(f"- **Model:** `{agent_def.model}`")
            st.write(f"- **Tools:** `{agent_def.tools or ['None']}`")
            st.write(f"- **Docs:** `{agent_def.docs_folder}`")
            with st.expander("System Prompt"):
                st.code(agent_def.system_prompt)
            with st.expander("Retrieval & Output Contract"):
                st.json(
                    {
                        "retrieval_config": agent_def.retrieval_config.model_dump(),
                        "output_contract": agent_def.output_contract.model_dump(),
                    }
                )

        with col1:
            key = f"history_{selected_dir.name}"
            if key not in st.session_state:
                st.session_state[key] = []

            for msg in st.session_state[key]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg.get("meta"):
                        st.caption(msg["meta"])

            user_q = st.chat_input("Ask the agent a question...")
            if user_q:
                st.session_state[key].append({"role": "user", "content": user_q})
                with st.chat_message("user"):
                    st.markdown(user_q)

                runtime = AgentRuntime(agent_def)
                with st.chat_message("assistant"):
                    try:
                        with st.spinner("Retrieving & generating..."):
                            out = runtime.answer(user_q, history=st.session_state[key][:-1])
                    except Exception as exc:
                        st.error(
                            f"Could not reach local Ollama server ({exc}). "
                            "Make sure Ollama is running (`ollama serve` or launch the Ollama app)."
                        )
                        st.stop()
                    st.markdown(out["answer"])
                    meta = (
                        f"Sources: {out['retrieved_sources']} | "
                        f"Tools: {[t['tool'] for t in out['tool_calls_made']]} | "
                        f"{out['latency_sec']}s"
                    )
                    st.caption(meta)
                    st.session_state[key].append(
                        {"role": "assistant", "content": out["answer"], "meta": meta}
                    )

with tab_build:
    st.subheader("Run ForgeAI Factory")
    brief_in = st.text_area(
        "One-paragraph brief",
        value="I need an assistant that answers HR policy questions for shore staff.",
        height=100,
    )
    docs_in = st.text_input("Document folder path", value="data/demo_hr_docs")
    out_in = st.text_input("Output run folder", value="runs/ui_run")
    c1, c2, c3 = st.columns(3)
    with c1:
        max_iters_in = st.number_input("Max optimizer iterations", min_value=1, max_value=3, value=3)
    with c2:
        eval_count_in = st.number_input("Eval cases", min_value=20, max_value=40, value=20)
    with c3:
        tournament_in = st.checkbox("Enable prompt tournament", value=False)

    if st.button("Build & Test Agent (Unattended)", type="primary"):
        log_box = st.empty()
        logs: list[str] = []

        def ui_log(msg: str) -> None:
            logs.append(msg)
            log_box.code("\n".join(logs))

        try:
            with st.spinner("Running ForgeAI factory pipeline..."):
                res = run_factory_pipeline(
                    brief=brief_in,
                    docs_folder=docs_in,
                    out_dir=out_in,
                    unattended=True,
                    enable_tournament=tournament_in,
                    max_iterations=int(max_iters_in),
                    target_eval_cases=int(eval_count_in),
                    log_fn=ui_log,
                )
        except Exception as exc:
            st.error(
                f"Factory run failed ({exc}). "
                "Make sure Ollama is running (`ollama serve` or launch the Ollama app)."
            )
            st.stop()
        if res["status"] == "blocked_ungroundable":
            st.error("Groundability Guard blocked generation! See report in output folder.")
        else:
            st.success("Factory run completed!")

with tab_reports:
    st.subheader("Scorecards, Iteration Logs & Honest Report")
    all_runs = [p for p in RUNS_ROOT.iterdir() if p.is_dir()] if RUNS_ROOT.exists() else []
    if not all_runs:
        st.info("No runs found yet.")
    else:
        chosen = st.selectbox("Select run folder", sorted(all_runs), format_func=lambda p: p.name, key="rep_sel")
        report_file = chosen / "report.md"
        req_file = chosen / "requirements.md"
        scorecard_file = chosen / "scorecard.json"
        if report_file.exists():
            st.markdown(report_file.read_text(encoding="utf-8"))
        if scorecard_file.exists():
            with st.expander("Raw Scorecard JSON"):
                st.json(json.loads(scorecard_file.read_text(encoding="utf-8")))
        if req_file.exists():
            with st.expander("Requirements Document"):
                st.markdown(req_file.read_text(encoding="utf-8"))
