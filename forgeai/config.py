from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ollama


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def load_prompt(name: str, **kwargs: Any) -> str:
    path = PROMPTS_DIR / name
    template = path.read_text(encoding="utf-8")
    if kwargs:
        return template.format(**kwargs)
    return template


@dataclass
class RunBudget:
    max_tokens: int = 300_000
    max_seconds: float = 2400.0
    min_gain_per_iter: float = 0.02
    start_time: float = field(default_factory=time.time)
    tokens_used: int = 0
    llm_calls: int = 0

    def record(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        self.tokens_used += max(0, prompt_tokens) + max(0, completion_tokens)
        self.llm_calls += 1

    def elapsed_seconds(self) -> float:
        return time.time() - self.start_time

    def exhausted(self) -> tuple[bool, str]:
        if self.tokens_used >= self.max_tokens:
            return True, f"token budget exhausted ({self.tokens_used}/{self.max_tokens})"
        elapsed = self.elapsed_seconds()
        if elapsed >= self.max_seconds:
            return True, f"time budget exhausted ({elapsed:.1f}s/{self.max_seconds:.1f}s)"
        return False, ""


def _default_model(client: ollama.Client) -> str:
    env_model = os.getenv("FORGE_MODEL")
    if env_model:
        return env_model
    try:
        listed = client.list()
        names = [getattr(m, "model", None) or m.get("name", "") for m in getattr(listed, "models", [])]
        for preferred in ("qwen2.5:1.5b", "qwen2.5:3b", "llama3.2:3b", "mistral:latest"):
            if preferred in names:
                return preferred
        if names:
            return names[0]
    except Exception:
        pass
    return "mistral:latest"


class LLMClient:
    """Thin wrapper over Ollama local models with JSON repair and budget tracking."""

    def __init__(
        self,
        model: str | None = None,
        budget: RunBudget | None = None,
        timeout_sec: float = 300.0,
    ) -> None:
        self.budget = budget or RunBudget()
        self.client = ollama.Client(
            host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
            timeout=timeout_sec,
        )
        self.model = model or _default_model(self.client)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 300,
        json_mode: bool = False,
    ) -> str:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 2048,
        }
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": options,
        }
        if json_mode:
            kwargs["format"] = "json"

        resp = self.client.chat(**kwargs)
        p_tok = int(resp.get("prompt_eval_count") or 0)
        c_tok = int(resp.get("eval_count") or 0)
        if p_tok == 0 and c_tok == 0:
            approx_in = sum(len(m.get("content", "")) // 4 for m in messages)
            approx_out = len(resp["message"]["content"]) // 4
            self.budget.record(approx_in, approx_out)
        else:
            self.budget.record(p_tok, c_tok)
        return resp["message"]["content"].strip()

    def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 380,
        retries: int = 2,
    ) -> dict[str, Any] | list[Any]:
        last_err: Exception | None = None
        current_msgs = list(messages)
        for attempt in range(retries + 1):
            raw = self.chat(
                current_msgs,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
            )
            try:
                return extract_json(raw)
            except ValueError as exc:
                last_err = exc
                if attempt < retries:
                    current_msgs = list(messages) + [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": (
                                f"Invalid/truncated JSON ({exc}). "
                                "Return compact single-line valid JSON matching the schema."
                            ),
                        },
                    ]
        raise ValueError(f"Failed to parse JSON after {retries + 1} attempts: {last_err}")


def extract_json(text: str) -> dict[str, Any] | list[Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, (dict, list)):
            return parsed
    except json.JSONDecodeError:
        pass

    for start_ch, end_ch in [("{", "}"), ("[", "]")]:
        start = cleaned.find(start_ch)
        end = cleaned.rfind(end_ch)
        if start != -1 and end > start:
            snippet = cleaned[start : end + 1]
            try:
                parsed = json.loads(snippet)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except json.JSONDecodeError:
                pass

    raise ValueError(f"Could not extract valid JSON from response: {text[:240]}")
