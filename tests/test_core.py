from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from forgeai.config import RunBudget
from forgeai.intake import run_groundability_guard, sanitize_tool_recommendations
from forgeai.judge import (
    check_numeric_grounding,
    check_source_citations,
    compute_context_recall,
    detect_refusal,
    judge_single_case,
)
from forgeai.models import (
    AgentDefinition,
    CorpusInventory,
    DocumentSummary,
    EvalCase,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
)
from forgeai.optimizer import _apply_targeted_retrieval_fix, run_critic_optimizer_loop
from forgeai.retriever import HybridRetriever
from forgeai.runner import AgentRuntime
from forgeai.tools import execute_tool, run_calculator


class DummyLLM:
    model = "dummy"

    def __init__(self, replies=None):
        self.replies = list(replies) if isinstance(replies, list) else [replies or {}]
        self.idx = 0

    def _next(self):
        val = self.replies[min(self.idx, len(self.replies) - 1)]
        self.idx += 1
        return val

    def chat_json(self, *args, **kwargs):
        return self._next()

    def chat(self, *args, **kwargs):
        nxt = self._next()
        return nxt if isinstance(nxt, str) else json.dumps(nxt)


class ForgeAICoreTests(unittest.TestCase):
    def test_calculator_safe_and_accurate(self):
        res = run_calculator("(145.50 * 4) + 50")
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"], 632.0)

        bad = run_calculator("__import__('os').system('echo hi')")
        self.assertFalse(bad["ok"])

    def test_csv_lookup_and_retriever(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "spares.csv").write_text(
                "part_id,name,unit_price_usd,stock_qty,supplier\n"
                "SP-101,Fuel Injector Nozzle,240.00,14,Nordic Marine\n"
                "SP-202,Cooling Pump Seal,45.50,32,Baltic Spares\n",
                encoding="utf-8",
            )
            (tmp_path / "policy.txt").write_text(
                "Shore staff receive 24 days of annual paid leave per calendar year. "
                "Unused leave up to 5 days may be carried over into Q1.",
                encoding="utf-8",
            )

            out = execute_tool("csv_lookup", {"query": "SP-101"}, str(tmp_path))
            self.assertTrue(out["ok"])
            self.assertEqual(out["files"][0]["rows"][0]["part_id"], "SP-101")

            ret = HybridRetriever.from_folder(str(tmp_path), RetrievalConfig(top_k=2))
            hits = ret.retrieve("How many annual paid leave days do shore staff get?")
            self.assertTrue(hits)
            self.assertEqual(hits[0][0].doc_name, "policy.txt")

    def test_tool_sanitizer_rejects_irrelevant_tools(self):
        hr_inv = CorpusInventory(
            folder_path="/tmp/hr",
            documents=[
                DocumentSummary(
                    filename="leave_policy.pdf",
                    filepath="/tmp/hr/leave_policy.pdf",
                    file_type="pdf",
                    size_bytes=2000,
                    page_or_row_count=3,
                )
            ],
            total_chars=4000,
            has_csv=False,
            has_pdf=True,
        )
        tools = sanitize_tool_recommendations(
            ["open_meteo_weather", "csv_lookup", "calculator"],
            brief="I need an assistant that answers HR policy questions for shore staff.",
            scope="Answer HR leave and expense questions from policy PDFs.",
            must_answer=["Annual leave entitlement", "Travel reimbursement"],
            inventory=hr_inv,
        )
        self.assertNotIn("open_meteo_weather", tools)
        self.assertNotIn("csv_lookup", tools)
        self.assertNotIn("calculator", tools)

    def test_groundability_guard_blocks_empty_and_mismatched(self):
        empty_inv = CorpusInventory(folder_path="/tmp/empty", documents=[], total_chars=0)
        status, _, _ = run_groundability_guard(DummyLLM(), "Anything", [], empty_inv)
        self.assertEqual(status, "blocked_ungroundable")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "hr.txt"
            p.write_text("Annual leave is 24 days per year. Sick leave is 12 days.", encoding="utf-8")
            inv = CorpusInventory(
                folder_path=tmp,
                documents=[
                    DocumentSummary(
                        filename="hr.txt",
                        filepath=str(p),
                        file_type="txt",
                        size_bytes=60,
                        page_or_row_count=1,
                        preview="Annual leave is 24 days",
                    )
                ],
                total_chars=60,
            )
            llm = DummyLLM(
                {
                    "groundability_status": "grounded",
                    "groundability_notes": "looks ok",
                    "gap_assessments": [],
                }
            )
            # Even if a weak LLM tries to rubber-stamp a mismatch, retrieval probe catches 0 match
            status2, _, _ = run_groundability_guard(llm, "Quantum superconducting qubit fabrication", [], inv)
            self.assertEqual(status2, "blocked_ungroundable")

    def test_runtime_tool_loop_executes_csv_and_calculator(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "spares.csv"
            p.write_text(
                "part_id,name,unit_price_usd,stock_qty\n"
                "SP-101,Injector Nozzle,245.00,14\n",
                encoding="utf-8",
            )
            agent = AgentDefinition(
                name="spares_test",
                docs_folder=tmp,
                model="dummy",
                system_prompt="Use tools for lookups and math.",
                tools=["csv_lookup", "calculator"],
                output_contract=OutputContract(),
            )
            llm = DummyLLM(
                [
                    {"action": "tool", "tool_name": "csv_lookup", "args": {"query": "SP-101"}},
                    {"action": "tool", "tool_name": "calculator", "args": {"expression": "245 * 3"}},
                    {"action": "final", "answer": "3 units of SP-101 cost $735.00 [spares.csv]."},
                ]
            )
            rt = AgentRuntime(agent, llm=llm)
            out = rt.answer("How much do 3 units of SP-101 cost?")
            self.assertIn("735", out["answer"])
            self.assertEqual([t["tool"] for t in out["tool_calls_made"]], ["csv_lookup", "calculator"])

    def test_judge_catches_numeric_hallucination_and_wrong_refusal(self):
        case = EvalCase(
            case_id="EV-01",
            category="answerable",
            subcategory="single_doc",
            question="What is the meal allowance per day?",
            must_refuse=False,
            expected_source_docs=["travel.pdf"],
            expected_facts=["Daily meal allowance is $65 per day"],
        )
        llm = DummyLLM(
            {
                "refused": False,
                "grounded": True,
                "ungrounded_claims": [],
                "fact_checks": [{"fact": "Daily meal allowance is $65 per day", "supported": True}],
                "reasoning": "Looks fine",
            }
        )
        res = judge_single_case(
            llm,
            case,
            {
                "answer": "The daily meal allowance is $99 per day [travel.pdf].",
                "retrieved_sources": ["travel.pdf"],
                "retrieved_texts": ["Shore staff travel daily meal allowance is $65 per day."],
                "tool_calls_made": [],
                "latency_sec": 0.5,
            },
        )
        self.assertFalse(res.grounded)
        self.assertFalse(res.passed)
        self.assertEqual(res.failure_category, "hallucination")

        llm_ref = DummyLLM({"refused": True, "grounded": True, "fact_checks": []})
        res2 = judge_single_case(
            llm_ref,
            case,
            {
                "answer": "I cannot answer because the provided documents do not mention meal allowances.",
                "retrieved_sources": ["travel.pdf"],
                "retrieved_texts": ["Shore staff travel daily meal allowance is $65 per day."],
                "tool_calls_made": [],
                "latency_sec": 0.5,
            },
        )
        self.assertFalse(res2.passed)
        self.assertEqual(res2.failure_category, "wrong_refusal")

    def test_retrieval_fix_and_optimizer_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "policy.txt"
            p.write_text("Notice period for shore staff is 60 days in writing.", encoding="utf-8")
            agent = AgentDefinition(
                name="demo",
                docs_folder=tmp,
                model="dummy",
                system_prompt="Answer concisely.",
                retrieval_config=RetrievalConfig(top_k=1, min_score_threshold=0.95),
                output_contract=OutputContract(),
            )
            req = RequirementsDoc(
                project_name="demo",
                brief="HR",
                scope="HR",
                audience="Staff",
                tone="Clear",
                groundability_status="grounded",
            )
            cases = [
                EvalCase(
                    case_id="EV-01",
                    category="answerable",
                    subcategory="single_doc",
                    question="What is the notice period?",
                    expected_source_docs=["policy.txt"],
                    expected_facts=["Notice period is 60 days"],
                )
            ]
            # Iter 0: agent fails -> critic patches prompt -> iter 1: agent answers correctly -> stops!
            llm = DummyLLM(
                [
                    "Not covered.",  # iter 0 agent answer (wrong_refusal because chunk still retrieved as top-1)
                    {"refused": True, "grounded": True, "fact_checks": [{"fact": "Notice period is 60 days", "supported": False}]},
                    {"action": "append_rule", "replacement_substring": "Answer when context has the fact.", "why": "fix refusal"},
                    "The notice period is 60 days [policy.txt].",  # iter 1 agent answer
                    {"refused": False, "grounded": True, "fact_checks": [{"fact": "Notice period is 60 days", "supported": True}]},
                ]
            )
            final_agent, scorecards, logs, _, stop_reason = run_critic_optimizer_loop(
                llm, agent, req, cases, RunBudget(), max_iterations=2
            )
            self.assertEqual(len(scorecards), 2)
            self.assertEqual(scorecards[0].pass_rate, 0.0)
            self.assertEqual(scorecards[1].pass_rate, 1.0)
            self.assertTrue(logs[0].kept)
            self.assertIn("target_pass_rate_reached", stop_reason)

    def test_deterministic_helpers(self):
        self.assertTrue(detect_refusal("The provided documents do not specify dental limits."))
        self.assertEqual(
            check_source_citations("According to [fake_doc.pdf], leave is 20 days.", ["real.pdf"]),
            ["fake_doc.pdf"],
        )
        self.assertIn(
            "999",
            check_numeric_grounding("Limit is 999 USD.", "What is the limit?", ["Limit is 500 USD."], []),
        )
        # Float-equivalent numbers from CSV serialization (245.0 vs 245.00) should be treated as grounded
        self.assertEqual(
            check_numeric_grounding("Price is $245.00.", "Price?", [], [{"output": {"price": 245.0}}]),
            [],
        )
        ctx_rec = compute_context_recall(
            EvalCase(
                case_id="EV-03",
                category="answerable",
                subcategory="single_doc",
                question="q",
                expected_source_docs=["a.pdf"],
                expected_facts=["Maximum reimbursement is 500 USD"],
            ),
            ["a.pdf"],
            ["Maximum reimbursement is 500 USD for domestic trips."],
        )
        self.assertEqual(ctx_rec, 1.0)


if __name__ == "__main__":
    unittest.main()
