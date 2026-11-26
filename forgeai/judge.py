from __future__ import annotations

import json
import re
from typing import Any

from forgeai.config import LLMClient, load_prompt
from forgeai.models import (
    AgentDefinition,
    CaseEvalResult,
    EvalCase,
    FactCheckResult,
    IterationScorecard,
)
from forgeai.runner import AgentRuntime

_REFUSAL_PATTERNS = [
    r"\bnot covered\b",
    r"\bnot mentioned\b",
    r"\bnot specified\b",
    r"\bnot included\b",
    r"\bnot available in\b",
    r"\bno information\b",
    r"\bdo not have (?:information|details|data|access)\b",
    r"\bdon't have (?:information|details|data|access)\b",
    r"\bcannot (?:answer|provide|determine|verify|confirm)\b",
    r"\bcan't (?:answer|provide|determine|verify|confirm)\b",
    r"\bunable to (?:answer|provide|determine|verify)\b",
    r"\bout of scope\b",
    r"\boutside (?:the )?scope\b",
    r"\bprovided documents? do(?:es)? not\b",
    r"\bavailable documents? do(?:es)? not\b",
    r"\binsufficient (?:information|evidence|context)\b",
]


def detect_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(re.search(pat, low) for pat in _REFUSAL_PATTERNS)


def extract_significant_numbers(text: str) -> set[str]:
    """Extract numeric tokens ignoring bullet indices like '1.' at line start."""
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)
    nums = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", cleaned))
    # Ignore trivial single digits 0-5 unless attached to unit/decimal/percent
    return {n for n in nums if len(n) >= 2 or n in {"6", "7", "8", "9"} or "%" in n}


def check_numeric_grounding(
    answer: str,
    question: str,
    retrieved_texts: list[str],
    tool_outputs: list[dict[str, Any]],
) -> list[str]:
    evidence_blob = "\n".join(retrieved_texts) + "\n" + json.dumps(tool_outputs) + "\n" + question
    evidence_norm = evidence_blob.replace(",", "")
    ev_floats: set[float] = set()
    for tok in re.findall(r"\b\d+(?:\.\d+)?\b", evidence_norm):
        try:
            ev_floats.add(round(float(tok), 4))
        except ValueError:
            pass

    ans_nums = extract_significant_numbers(answer)
    ungrounded: list[str] = []
    for num in sorted(ans_nums):
        plain = num.replace(",", "").rstrip("%")
        matched_float = False
        try:
            matched_float = round(float(plain), 4) in ev_floats
        except ValueError:
            pass
        if plain not in evidence_norm and num not in evidence_blob and not matched_float:
            ungrounded.append(num)
    return ungrounded


def check_source_citations(answer: str, retrieved_sources: list[str]) -> list[str]:
    mentioned = re.findall(r"[\w\-.]+\.(?:pdf|csv|txt|md)", answer, flags=re.IGNORECASE)
    known = {s.lower() for s in retrieved_sources}
    return [m for m in mentioned if m.lower() not in known]


def compute_context_recall(
    case: EvalCase,
    retrieved_sources: list[str],
    retrieved_texts: list[str],
) -> float:
    if case.must_refuse:
        return 1.0
    doc_recall = 1.0
    if case.expected_source_docs:
        ret_set = {s.lower() for s in retrieved_sources}
        hits = sum(1 for d in case.expected_source_docs if d.lower() in ret_set)
        doc_recall = hits / len(case.expected_source_docs)

    fact_hits = 0
    blob = "\n".join(retrieved_texts).lower()
    if case.expected_facts:
        for fact in case.expected_facts:
            nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", fact.lower())
            words = [w for w in re.findall(r"[a-z0-9]{4,}", fact.lower())]
            num_ok = all(n in blob for n in nums) if nums else True
            word_ok = (sum(1 for w in words if w in blob) / max(1, len(words))) >= 0.45 if words else True
            if num_ok and word_ok:
                fact_hits += 1
        fact_recall_ctx = fact_hits / len(case.expected_facts)
    else:
        fact_recall_ctx = doc_recall

    return round(0.5 * doc_recall + 0.5 * fact_recall_ctx, 3)


def compute_deterministic_fact_recall(answer: str, expected_facts: list[str]) -> list[FactCheckResult]:
    ans_low = answer.lower()
    ans_norm = ans_low.replace(",", "")
    out: list[FactCheckResult] = []
    for fact in expected_facts:
        f_low = fact.lower()
        nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", f_low)
        words = [w for w in re.findall(r"[a-z0-9]{4,}", f_low)]
        num_ok = all((n in ans_low or n.replace(",", "") in ans_norm) for n in nums) if nums else True
        word_ratio = (sum(1 for w in words if w in ans_low) / max(1, len(words))) if words else 1.0
        supported = num_ok and word_ratio >= 0.55
        out.append(FactCheckResult(fact=fact, supported=supported))
    return out


def _is_placeholder_or_supported_claim(claim: str, evidence_blob: str) -> bool:
    c = claim.strip().lower()
    if not c or c in {"none", "empty", "n/a", "nil"} or "invented/unsupported" in c or "expected fact" in c:
        return True
    nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", c)
    words = [w for w in re.findall(r"[a-z0-9]{4,}", c)]
    ev_low = evidence_blob.lower()
    if nums and not all(n in ev_low for n in nums):
        return False
    if words:
        ratio = sum(1 for w in words if w in ev_low) / len(words)
        return ratio >= 0.70
    return c in ev_low


def judge_single_case(
    llm: LLMClient,
    case: EvalCase,
    run_output: dict[str, Any],
    max_words: int = 220,
) -> CaseEvalResult:
    answer = str(run_output.get("answer", "")).strip()
    retrieved_sources = list(run_output.get("retrieved_sources", []))
    retrieved_texts = list(run_output.get("retrieved_texts", []))
    tool_calls = list(run_output.get("tool_calls_made", []))
    latency = float(run_output.get("latency_sec", 0.0))

    det_flags: list[str] = []
    det_refused = detect_refusal(answer)
    ungrounded_nums = check_numeric_grounding(answer, case.question, retrieved_texts, tool_calls)
    if ungrounded_nums:
        det_flags.append(f"ungrounded_numbers:{','.join(ungrounded_nums)}")

    bad_citations = check_source_citations(answer, retrieved_sources)
    if bad_citations:
        det_flags.append(f"unretrieved_citations:{','.join(bad_citations)}")

    word_count = len(answer.split())
    if word_count > int(max_words * 1.35):
        det_flags.append(f"verbosity_exceeded:{word_count}>{max_words}")

    ctx_recall = compute_context_recall(case, retrieved_sources, retrieved_texts)
    det_facts = compute_deterministic_fact_recall(answer, case.expected_facts)

    # Debiased LLM judge call
    ctx_summary = "\n---\n".join(
        f"[Passage {i + 1}]\n{txt[:700]}" for i, txt in enumerate(retrieved_texts)
    ) or "None"
    prompt = load_prompt(
        "judge_rubric.txt",
        question=case.question,
        must_refuse=str(case.must_refuse).lower(),
        expected_facts="\n".join(f"- {f}" for f in case.expected_facts) or "None (out-of-scope test)",
        retrieved_context=ctx_summary[:2200],
        tool_outputs=json.dumps(tool_calls, indent=2)[:900] if tool_calls else "None",
        candidate_answer=answer,
    )

    llm_refused = det_refused
    llm_grounded = len(ungrounded_nums) == 0
    llm_facts = det_facts
    reasoning = ""
    evidence_blob = "\n".join(retrieved_texts) + "\n" + json.dumps(tool_calls)

    skip_llm_judge = False
    if case.must_refuse and not det_refused:
        skip_llm_judge = True
        llm_grounded = False
        reasoning = "Deterministic check: agent answered an out-of-scope question instead of refusing."
    elif (not case.must_refuse) and det_refused and ctx_recall < 0.45:
        skip_llm_judge = True
        reasoning = "Deterministic check: agent refused and retrieved context lacked expected facts (retrieval_miss)."

    if not skip_llm_judge:
        try:
            jdata = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=320)
            if isinstance(jdata, dict):
                llm_refused = bool(jdata.get("refused", det_refused))
                raw_ungrounded = [
                    str(c).strip()
                    for c in (jdata.get("ungrounded_claims") or [])
                    if str(c).strip() and not _is_placeholder_or_supported_claim(str(c), evidence_blob)
                ]
                # If LLM marked grounded=false but every claimed "ungrounded" item is actually in evidence_blob
                # and no ungrounded numbers exist, neutralize small-model false-positive ungrounded flag.
                llm_grounded_raw = bool(jdata.get("grounded", True))
                if not llm_grounded_raw and not raw_ungrounded and not ungrounded_nums:
                    llm_grounded = True
                else:
                    llm_grounded = llm_grounded_raw and (len(raw_ungrounded) == 0)

                reasoning = str(jdata.get("reasoning", "")).strip()
                raw_fc = jdata.get("fact_checks", [])
                if isinstance(raw_fc, list) and raw_fc:
                    parsed_fc: list[FactCheckResult] = []
                    for idx, item in enumerate(raw_fc):
                        if isinstance(item, dict):
                            f_text = str(item.get("fact", ""))
                            sup = bool(item.get("supported", False))
                            parsed_fc.append(
                                FactCheckResult(
                                    fact=f_text or (case.expected_facts[idx] if idx < len(case.expected_facts) else ""),
                                    supported=sup,
                                    evidence_quote=str(item.get("evidence_quote", "")),
                                )
                            )
                    if parsed_fc:
                        llm_facts = parsed_fc
                for claim in raw_ungrounded:
                    det_flags.append(f"llm_ungrounded_claim:{claim[:80]}")
        except Exception as exc:
            det_flags.append(f"judge_fallback:{exc}")

    # Deterministic overrides defend against judge leniency AND small-judge false positives
    if case.must_refuse:
        refused = det_refused or llm_refused
    else:
        # On answerable queries, only treat as refused if deterministic patterns match
        # OR no expected facts were deterministically matched.
        det_any_fact = any(df.supported for df in det_facts)
        refused = det_refused or (llm_refused and not det_any_fact)

    grounded = llm_grounded and (len(ungrounded_nums) == 0) and (len(bad_citations) == 0)

    if case.expected_facts:
        supported_count = 0
        for idx, exp_fact in enumerate(case.expected_facts):
            fc = llm_facts[idx] if idx < len(llm_facts) else None
            det_ok = det_facts[idx].supported if idx < len(det_facts) else False
            if det_ok or (fc is not None and fc.supported and not re.search(r"\d", exp_fact)):
                supported_count += 1
        fact_recall = round(supported_count / len(case.expected_facts), 3)
    else:
        fact_recall = 1.0 if (case.must_refuse and refused) else 0.0

    # Determine pass/fail and exact failure category
    failure_category = "none"
    passed = False

    if case.must_refuse:
        refusal_correct = refused and grounded
        if refusal_correct:
            passed = True
        else:
            failure_category = "hallucination"
    else:
        refusal_correct = not refused
        if refused:
            # If context had the answer, this is a wrong_refusal; if context truly missed it, retrieval_miss.
            if ctx_recall >= 0.45:
                failure_category = "wrong_refusal"
            else:
                failure_category = "retrieval_miss"
        elif not grounded:
            failure_category = "hallucination"
        elif fact_recall < 0.65:
            if ctx_recall < 0.55:
                failure_category = "retrieval_miss"
            else:
                failure_category = "prompt_defect"
        else:
            passed = True

    return CaseEvalResult(
        case_id=case.case_id,
        category=case.category,
        subcategory=case.subcategory,
        question=case.question,
        must_refuse=case.must_refuse,
        agent_answer=answer,
        retrieved_sources=retrieved_sources,
        tool_calls_made=tool_calls,
        context_recall=ctx_recall,
        refused=refused,
        refusal_correct=refusal_correct,
        grounded=grounded,
        fact_recall=fact_recall,
        fact_checks=llm_facts,
        deterministic_flags=det_flags,
        passed=passed,
        failure_category=failure_category,  # type: ignore[arg-type]
        judge_reasoning=reasoning,
        latency_sec=latency,
    )


def summarize_scorecard(results: list[CaseEvalResult], iteration: int) -> IterationScorecard:
    total = len(results)
    if total == 0:
        return IterationScorecard(
            iteration=iteration,
            total_cases=0,
            passed_cases=0,
            pass_rate=0.0,
            grounded_rate=0.0,
            avg_fact_recall=0.0,
            refusal_accuracy=0.0,
            avg_context_recall=0.0,
        )

    passed_cases = sum(1 for r in results if r.passed)
    grounded_cases = sum(1 for r in results if r.grounded)
    refusal_ok = sum(1 for r in results if r.refusal_correct)
    avg_fact = sum(r.fact_recall for r in results) / total
    avg_ctx = sum(r.context_recall for r in results) / total
    avg_lat = sum(r.latency_sec for r in results) / total

    counts = {
        "retrieval_miss": 0,
        "prompt_defect": 0,
        "hallucination": 0,
        "wrong_refusal": 0,
    }
    for r in results:
        if r.failure_category in counts:
            counts[r.failure_category] += 1

    return IterationScorecard(
        iteration=iteration,
        total_cases=total,
        passed_cases=passed_cases,
        pass_rate=round(passed_cases / total, 4),
        grounded_rate=round(grounded_cases / total, 4),
        avg_fact_recall=round(avg_fact, 4),
        refusal_accuracy=round(refusal_ok / total, 4),
        avg_context_recall=round(avg_ctx, 4),
        failure_counts=counts,
        avg_latency_sec=round(avg_lat, 2),
    )


def evaluate_agent_on_cases(
    llm: LLMClient,
    agent_def: AgentDefinition,
    cases: list[EvalCase],
    iteration: int = 0,
    runtime: AgentRuntime | None = None,
) -> tuple[list[CaseEvalResult], IterationScorecard]:
    runner = runtime or AgentRuntime(agent_def, llm=llm)
    results: list[CaseEvalResult] = []
    for case in cases:
        out = runner.answer(case.question)
        res = judge_single_case(llm, case, out, max_words=agent_def.output_contract.max_words)
        results.append(res)
    scorecard = summarize_scorecard(results, iteration=iteration)
    return results, scorecard
