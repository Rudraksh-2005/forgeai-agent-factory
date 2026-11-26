# ForgeAI

ForgeAI takes a one-paragraph agent brief plus a folder of documents (`.pdf`, `.csv`, `.txt`, `.md`) and autonomously builds, evaluates, diagnoses, and refines a grounded assistant without manual prompt hand-crafting.

## Architecture

1. **Intake & Groundability Guard (`forgeai/intake.py`)**
   - Inspects the document folder (file types, page/row counts, CSV columns, text previews).
   - Generates up to 5 targeted clarifying questions (`--unattended` falls back to sensible defaults; interactive mode supports CLI Q&A and an optional `--checkpoint` review).
   - Runs a retrieval-backed Groundability Guard before generation: if the brief asks for capabilities absent from both the documents and tool registry, it either blocks generation (`blocked_ungroundable`) or injects explicit refusal rules (`partial_with_guards`).
2. **Agent Generator & Prompt Tournament (`forgeai/generator.py`)**
   - Selects tools strictly from `forgeai/tools.py` (`csv_lookup`, `calculator`, `open_meteo_weather`, `current_date`) using LLM reasoning plus deterministic guards (e.g., `csv_lookup` requires `.csv` files; `open_meteo_weather` requires weather intent).
   - Produces a declarative `agent_definition.json` containing `system_prompt`, `retrieval_config`, `tools`, and `output_contract`.
   - With `--tournament`, proposes 2 alternative prompt styles alongside the baseline, scores all 3 on a stratified eval subset, and promotes the winner.
3. **Hybrid Retriever (`forgeai/retriever.py`)**
   - Combines Okapi BM25, word/char TF-IDF cosine similarity, and Reciprocal Rank Fusion (RRF) with lexical noise gating and optional neighbor-chunk or multi-query expansion. Runs completely offline with zero external embedding server dependency.
4. **Eval Generator (`forgeai/eval_gen.py`)**
   - Generates >= 20 test cases directly from sampled document chunks across single-doc answerable, cross-document multi-hop, ambiguous phrasing, and out-of-scope refusal categories.
   - Verifies generated `expected_facts` against source text and filters out-of-scope candidates against the corpus index to prevent noisy ground-truth labels.
5. **Debiased Hybrid Judge (`forgeai/judge.py`)**
   - Combines deterministic checks (refusal pattern detection, out-of-context numeric hallucination detection, unretrieved filename citation detection, word-limit checks, and context recall) with a blind atomic-fact LLM rubric (`forgeai/prompts/judge_rubric.txt`) that penalizes verbosity and prevents model self-preference.
6. **Critic-Optimizer Loop (`forgeai/optimizer.py`)**
   - Classifies every failure into `retrieval_miss`, `prompt_defect`, `hallucination`, or `wrong_refusal`.
   - Applies targeted edits (retrieval parameter tuning for `retrieval_miss`; surgical prompt rule additions/replacements via `critic_patch.txt` for prompt/grounding defects) for up to 3 iterations.
   - Reverts patches that hurt the score while keeping full iteration logs, token/time budget tracking, and an honest `report.md` detailing remaining failures.
7. **Generic Runner, Regression Mode & UI (`forgeai/runner.py`, `forgeai/regress.py`, `app.py`)**
   - `forgeai chat <run_dir>` or Streamlit UI (`streamlit run app.py`) loads any produced `agent_definition.json` and runs live RAG + tool execution.
   - `forgeai regress <run_dir> --new-docs <folder>` re-evaluates saved tests when documents change and reports regressions.

## Quickstart

```bash
pip install -r requirements.txt
```

Build an agent (unattended):

```bash
python -m forgeai.cli build \
  --brief "I need an assistant that answers HR policy questions for shore staff." \
  --docs data/demo_hr_docs \
  --out runs/demo_hr_assistant \
  --unattended
```

Chat with any built agent:

```bash
python -m forgeai.cli chat runs/demo_hr_assistant
```

Run the Streamlit UI:

```bash
python -m streamlit run app.py
```

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

## Committed Artifacts

- `forgeai/prompts/`: all externalized generation, judge, and critic prompts.
- `data/synthesize_docs.py` and `data/synthesis_prompts/`: document synthesis script and prompts for both demos.
- `runs/demo_hr_assistant/`: Demo 1 (Shore-Staff HR Policy Assistant) — `tools: []`, 24 eval cases, 3-way prompt tournament, 3 critic-optimizer iterations, retained `v1.0.0` at **20/24 (83.3%)** pass rate and **100.0%** groundedness.
- `runs/demo_spares_procurement/`: Demo 2 (Ship-Spares Procurement Assistant) — `tools: ["calculator", "csv_lookup"]`, 23 eval cases, improved from 16/23 (69.6%) to **17/23 (73.9%)** over 2 optimizer iterations (`v1.2.0`), plus `regression_report.md` against `data/demo_spares_docs_v2/`.
- `runs/groundability_guard_demo/`: verification run showing the Groundability Guard blocking an unsupported brief (`blocked_ungroundable`).
- `baselines/`: hand-written manual HR baseline (`baselines/hr_manual_agent.json`) and comparison report (`baselines/comparison_report.md`) showing 20/24 vs 20/24 with per-case trade-offs.
