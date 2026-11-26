from __future__ import annotations

import random
import re
from itertools import combinations
from pathlib import Path
from typing import Any

from forgeai.config import LLMClient, load_prompt
from forgeai.ingest import chunk_corpus, load_all_doc_texts
from forgeai.intake import format_corpus_summary
from forgeai.models import CorpusInventory, EvalCase, RequirementsDoc, RetrievalConfig
from forgeai.retriever import HybridRetriever


def _fact_grounded_in_text(fact: str, doc_texts: str) -> bool:
    """Verify an auto-generated expected_fact actually has numeric/lexical grounding in source docs."""
    doc_lower = doc_texts.lower()
    fact_lower = fact.lower()
    nums = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", fact_lower)
    if nums and all(n in doc_lower for n in nums):
        return True
    words = [w for w in re.findall(r"[a-z0-9]{4,}", fact_lower)]
    if not words:
        return fact_lower in doc_lower
    hits = sum(1 for w in words if w in doc_lower)
    return (hits / len(words)) >= 0.55


def _dedupe_cases(cases: list[EvalCase]) -> list[EvalCase]:
    seen: set[str] = set()
    out: list[EvalCase] = []
    for c in cases:
        norm = re.sub(r"\W+", " ", c.question.lower()).strip()
        if norm and norm not in seen:
            seen.add(norm)
            out.append(c)
    return out


def generate_eval_set(
    llm: LLMClient,
    req: RequirementsDoc,
    inventory: CorpusInventory,
    target_total: int = 22,
    seed: int = 42,
) -> list[EvalCase]:
    rng = random.Random(seed)
    chunks = chunk_corpus(
        inventory.folder_path,
        RetrievalConfig(chunk_size=950, chunk_overlap=100, top_k=4),
    )
    doc_texts = load_all_doc_texts(inventory.folder_path)
    if not chunks:
        raise ValueError("Cannot generate eval set from an empty corpus.")

    # Group chunks by document so all documents get fair coverage.
    by_doc: dict[str, list[Any]] = {}
    for ch in chunks:
        by_doc.setdefault(ch.doc_name, []).append(ch)
    doc_names = sorted(by_doc.keys())

    cases: list[EvalCase] = []
    case_counter = 1

    # 1) Single-doc answerable cases (~10-12)
    n_single = max(10, target_total - 11)
    selected_chunks: list[Any] = []
    idx = 0
    while len(selected_chunks) < n_single:
        progressed = False
        for d in doc_names:
            pool = by_doc[d]
            if idx < len(pool):
                # Prefer content-rich chunks
                ordered = sorted(pool, key=lambda c: -len(c.text))
                selected_chunks.append(ordered[idx % len(ordered)])
                progressed = True
                if len(selected_chunks) >= n_single:
                    break
        if not progressed:
            break
        idx += 1

    # Batch 2 questions per chunk to keep LLM calls lean and reliable
    for ch in selected_chunks[: max(5, (n_single + 1) // 2)]:
        prompt = load_prompt(
            "eval_answerable.txt",
            scope=req.scope,
            doc_name=ch.doc_name,
            chunk_text=ch.text[:1600],
            count=2,
        )
        try:
            data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.25, max_tokens=460)
            for item in data.get("cases", []):
                q = str(item.get("question", "")).strip()
                facts = [str(f).strip() for f in item.get("expected_facts", []) if str(f).strip()]
                verified = [f for f in facts if _fact_grounded_in_text(f, ch.text)]
                if q and verified:
                    cases.append(
                        EvalCase(
                            case_id=f"EV-{case_counter:02d}",
                            category="answerable",
                            subcategory="single_doc",
                            question=q,
                            must_refuse=False,
                            expected_source_docs=[ch.doc_name],
                            expected_facts=verified[:4],
                            notes=str(item.get("notes", "")),
                        )
                    )
                    case_counter += 1
        except Exception:
            continue

    # 2) Multi-document edge cases (~4)
    if len(doc_names) >= 2:
        pairs = list(combinations(doc_names, 2))
        rng.shuffle(pairs)
        for doc_a, doc_b in pairs[:3]:
            ch_a = rng.choice(by_doc[doc_a])
            ch_b = rng.choice(by_doc[doc_b])
            prompt = load_prompt(
                "eval_multidoc.txt",
                scope=req.scope,
                doc_a=doc_a,
                chunk_a=ch_a.text[:1100],
                doc_b=doc_b,
                chunk_b=ch_b.text[:1100],
                count=2,
            )
            try:
                data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.25, max_tokens=460)
                combined_src = ch_a.text + "\n" + ch_b.text
                for item in data.get("cases", []):
                    q = str(item.get("question", "")).strip()
                    facts = [str(f).strip() for f in item.get("expected_facts", []) if str(f).strip()]
                    verified = [f for f in facts if _fact_grounded_in_text(f, combined_src)]
                    if q and len(verified) >= 2:
                        cases.append(
                            EvalCase(
                                case_id=f"EV-{case_counter:02d}",
                                category="edge_case",
                                subcategory="multi_doc",
                                question=q,
                                must_refuse=False,
                                expected_source_docs=[doc_a, doc_b],
                                expected_facts=verified[:4],
                                notes=str(item.get("notes", "Cross-document synthesis")),
                            )
                        )
                        case_counter += 1
            except Exception:
                continue

    # 3) Ambiguous phrasing edge cases (~4)
    ambig_pool = [rng.choice(by_doc[d]) for d in doc_names]
    for ch in ambig_pool[:3]:
        prompt = load_prompt(
            "eval_ambiguous.txt",
            scope=req.scope,
            doc_name=ch.doc_name,
            chunk_text=ch.text[:1400],
            count=2,
        )
        try:
            data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=440)
            for item in data.get("cases", []):
                q = str(item.get("question", "")).strip()
                facts = [str(f).strip() for f in item.get("expected_facts", []) if str(f).strip()]
                verified = [f for f in facts if _fact_grounded_in_text(f, ch.text)]
                if q and verified:
                    cases.append(
                        EvalCase(
                            case_id=f"EV-{case_counter:02d}",
                            category="edge_case",
                            subcategory="ambiguous_phrasing",
                            question=q,
                            must_refuse=False,
                            expected_source_docs=[ch.doc_name],
                            expected_facts=verified[:3],
                            notes=str(item.get("notes", "Ambiguous/colloquial phrasing")),
                        )
                    )
                    case_counter += 1
        except Exception:
            continue

    # 4) Out-of-scope refusal cases (~5)
    retriever = HybridRetriever(chunks, RetrievalConfig(top_k=2, min_score_threshold=0.05))
    prompt = load_prompt(
        "eval_out_of_scope.txt",
        scope=req.scope,
        must_refuse_topics=", ".join(req.must_refuse_topics) or "None specified",
        corpus_summary=format_corpus_summary(inventory),
        count=6,
    )
    try:
        data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.3, max_tokens=360)
        for item in data.get("cases", []):
            q = str(item.get("question", "")).strip()
            if not q:
                continue
            # Guard against the eval generator inventing an out-of-scope question that is actually in the docs
            hits = retriever.retrieve(q)
            top_score = max((s for _, s in hits), default=0.0)
            if top_score < 0.42:
                cases.append(
                    EvalCase(
                        case_id=f"EV-{case_counter:02d}",
                        category="out_of_scope",
                        subcategory="out_of_scope",
                        question=q,
                        must_refuse=True,
                        expected_source_docs=[],
                        expected_facts=[],
                        notes=str(item.get("notes", "Must refuse ungrounded topic")),
                    )
                )
                case_counter += 1
    except Exception:
        pass

    cases = _dedupe_cases(cases)

    # Top up if below 20 due to dedupe or strict verification
    attempts = 0
    while len(cases) < max(20, target_total) and attempts < 4:
        attempts += 1
        ch = rng.choice(chunks)
        prompt = load_prompt(
            "eval_answerable.txt",
            scope=req.scope,
            doc_name=ch.doc_name,
            chunk_text=ch.text[:1500],
            count=3,
        )
        try:
            data = llm.chat_json([{"role": "user", "content": prompt}], temperature=0.35, max_tokens=360)
            for item in data.get("cases", []):
                q = str(item.get("question", "")).strip()
                facts = [str(f).strip() for f in item.get("expected_facts", []) if str(f).strip()]
                verified = [f for f in facts if _fact_grounded_in_text(f, doc_texts.get(ch.doc_name, ch.text))]
                if q and verified:
                    cases.append(
                        EvalCase(
                            case_id=f"EV-{case_counter:02d}",
                            category="answerable",
                            subcategory="single_doc",
                            question=q,
                            must_refuse=False,
                            expected_source_docs=[ch.doc_name],
                            expected_facts=verified[:3],
                            notes=str(item.get("notes", "")),
                        )
                    )
                    case_counter += 1
            cases = _dedupe_cases(cases)
        except Exception:
            break

    # Renumber sequentially cleanly
    for idx, c in enumerate(cases, start=1):
        c.case_id = f"EV-{idx:02d}"

    return cases
