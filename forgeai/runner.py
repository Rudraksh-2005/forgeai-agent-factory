from __future__ import annotations

import json
import time
from typing import Any

from forgeai.config import LLMClient, extract_json
from forgeai.models import AgentDefinition, Chunk
from forgeai.retriever import HybridRetriever
from forgeai.tools import execute_tool, format_tools_for_prompt


class AgentRuntime:
    """Generic runner that loads any AgentDefinition and executes RAG + tools + output contract."""

    def __init__(self, agent_def: AgentDefinition, llm: LLMClient | None = None) -> None:
        self.agent_def = agent_def
        self.llm = llm or LLMClient(model=agent_def.model)
        self.retriever = HybridRetriever.from_folder(
            agent_def.docs_folder, agent_def.retrieval_config
        )

    def rebuild_index(self) -> None:
        self.retriever = HybridRetriever.from_folder(
            self.agent_def.docs_folder, self.agent_def.retrieval_config
        )

    def _expand_queries(self, question: str) -> list[str]:
        if not self.agent_def.retrieval_config.multi_query:
            return []
        try:
            data = self.llm.chat_json(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Rewrite this query into 2 short keyword search variations for document lookup.\n"
                            f"Query: {question}\nReturn JSON: {{\"queries\": [\"...\", \"...\"]}}"
                        ),
                    }
                ],
                temperature=0.0,
                max_tokens=120,
            )
            qs = data.get("queries", []) if isinstance(data, dict) else []
            return [str(q) for q in qs[:2] if str(q).strip()]
        except Exception:
            return []

    def _format_context(self, hits: list[tuple[Chunk, float]]) -> str:
        if not hits:
            return "No relevant passages retrieved."
        blocks: list[str] = []
        for chunk, score in hits:
            blocks.append(f"[Source: {chunk.doc_name} | chunk={chunk.chunk_id} | score={score:.3f}]\n{chunk.text}")
        return "\n\n---\n\n".join(blocks)

    def _contract_instructions(self) -> str:
        c = self.agent_def.output_contract
        rules = [
            f"- Word limit: keep response under {c.max_words} words.",
            f"- Style: {c.format_style}.",
            f"- Refusal rule: {c.refusal_policy}",
        ]
        if c.citations_required:
            rules.append("- Cite exact filenames in brackets like [filename.pdf] or [catalogue.csv] for facts used.")
        if c.require_exact_numbers:
            rules.append("- Preserve exact numbers, codes, percentages, and currency figures from sources/tools.")
        return "\n".join(rules)

    def answer(self, question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
        t0 = time.time()
        extra_qs = self._expand_queries(question)
        hits = self.retriever.retrieve(question, extra_queries=extra_qs)
        context_text = self._format_context(hits)
        retrieved_sources = sorted({c.doc_name for c, _ in hits})
        retrieved_texts = [c.text for c, _ in hits]
        tool_calls_made: list[dict[str, Any]] = []

        base_system = (
            f"{self.agent_def.system_prompt}\n\n"
            f"Output Contract:\n{self._contract_instructions()}"
        )

        if not self.agent_def.tools:
            messages: list[dict[str, str]] = [{"role": "system", "content": base_system}]
            if history:
                messages.extend(history[-4:])
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Retrieved Context:\n{context_text}\n\n"
                        f"User Question: {question}\n\n"
                        "Answer using ONLY the Retrieved Context above. If the answer is missing or out of scope, refuse clearly."
                    ),
                }
            )
            reply = self.llm.chat(messages, temperature=0.1, max_tokens=180)
            return {
                "answer": reply,
                "retrieved_sources": retrieved_sources,
                "retrieved_texts": retrieved_texts,
                "retrieved_hits": [(c.chunk_id, c.doc_name, s) for c, s in hits],
                "tool_calls_made": tool_calls_made,
                "latency_sec": round(time.time() - t0, 2),
            }

        # Structured tool loop for small local models
        tools_doc = format_tools_for_prompt(self.agent_def.tools)
        tool_system = (
            f"{base_system}\n\n"
            f"Attached Tools:\n{tools_doc}\n\n"
            "You may either call ONE tool or give your final answer.\n"
            'To call a tool, respond with JSON: {"action": "tool", "tool_name": "<name>", "args": {...}}\n'
            'To give the final answer, respond with JSON: {"action": "final", "answer": "<your final grounded answer>"}\n'
            "Use csv_lookup when exact table rows/prices/part numbers are needed. "
            "Use calculator for any arithmetic instead of doing mental math."
        )
        loop_msgs: list[dict[str, str]] = [{"role": "system", "content": tool_system}]
        if history:
            loop_msgs.extend(history[-4:])
        loop_msgs.append(
            {
                "role": "user",
                "content": (
                    f"Retrieved Context:\n{context_text}\n\n"
                    f"User Question: {question}"
                ),
            }
        )

        final_answer = ""
        for step in range(3):
            raw = self.llm.chat(loop_msgs, temperature=0.1, max_tokens=200, json_mode=True)
            try:
                parsed = extract_json(raw)
            except ValueError:
                final_answer = raw
                break

            if isinstance(parsed, dict) and parsed.get("action") == "tool" and parsed.get("tool_name"):
                t_name = str(parsed["tool_name"]).strip()
                t_args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
                if t_name not in self.agent_def.tools:
                    t_res = {"ok": False, "error": f"Tool '{t_name}' is not attached to this agent."}
                else:
                    t_res = execute_tool(t_name, t_args, self.agent_def.docs_folder)
                tool_calls_made.append({"tool": t_name, "args": t_args, "output": t_res})
                loop_msgs.append({"role": "assistant", "content": json.dumps(parsed)})
                loop_msgs.append(
                    {
                        "role": "user",
                        "content": (
                            f"Tool Output ({t_name}):\n{json.dumps(t_res, indent=2)[:2200]}\n\n"
                            "Now call another tool if needed (e.g. calculator), or return action='final' with your grounded answer."
                        ),
                    }
                )
            elif isinstance(parsed, dict) and (parsed.get("action") == "final" or "answer" in parsed):
                final_answer = str(parsed.get("answer", "")).strip()
                break
            else:
                final_answer = raw
                break

        if not final_answer:
            # Force final natural answer after max tool steps
            loop_msgs.append(
                {
                    "role": "user",
                    "content": 'Respond now with JSON {"action": "final", "answer": "..."} using the retrieved context and tool outputs.',
                }
            )
            try:
                parsed = self.llm.chat_json(loop_msgs, temperature=0.1, max_tokens=200)
                final_answer = str(parsed.get("answer", "")) if isinstance(parsed, dict) else str(parsed)
            except Exception:
                final_answer = "Unable to complete response within tool step budget."

        return {
            "answer": final_answer,
            "retrieved_sources": retrieved_sources,
            "retrieved_texts": retrieved_texts,
            "retrieved_hits": [(c.chunk_id, c.doc_name, s) for c, s in hits],
            "tool_calls_made": tool_calls_made,
            "latency_sec": round(time.time() - t0, 2),
        }
