import json
import logging
import re
import subprocess
from typing import Any, Optional

from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel

from .base_client import BaseLLMClient


class _CodexResponse:
    """Duck-typed response object matching langchain's AIMessage interface."""

    def __init__(self, content: str):
        self.content = content


class _StructuredCodexLLM(Runnable):
    """Runnable wrapper that enforces a Pydantic schema via prompt-level JSON instruction."""

    def __init__(self, parent: "_CodexLLM", schema: type, agent_name: str):
        super().__init__()
        self._parent = parent
        self._schema = schema
        self._agent_name = agent_name

    def _schema_json(self) -> str:
        try:
            return json.dumps(self._schema.model_json_schema())
        except AttributeError:
            return json.dumps(self._schema.schema())

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> BaseModel:
        if isinstance(input, str):
            text = input
        elif isinstance(input, list):
            parts = []
            for msg in input:
                content = getattr(msg, "content", None) or (
                    msg.get("content", "") if isinstance(msg, dict) else ""
                )
                parts.append(str(content))
            text = "\n\n".join(parts)
        else:
            text = str(input)

        schema_json = self._schema_json()
        instruction = (
            f"Respond ONLY with valid JSON conforming to this schema:\n"
            f"{schema_json}\n"
            f"Do not include any text before or after the JSON object."
        )
        full_text = f"{instruction}\n\n{text}"
        raw = self._parent._run_codex(full_text)

        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise ValueError(
                f"{self._agent_name}: no JSON object found in structured output response"
            )
        try:
            data = json.loads(m.group())
            return self._schema.model_validate(data)
        except Exception:
            raise


class _CodexLLM:
    """LangChain-compatible LLM backed by `codex exec` subprocess.

    Calls `codex exec "<prompt>"` and parses `agent_message` items from the
    NDJSON stream. Session state is stateless per call — the debate history
    is carried in the prompt string itself (same pattern as the existing
    LangGraph nodes).
    """

    def __init__(self, reasoning_effort: str = "high", timeout: int = 300):
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout

    def invoke(self, prompt: Any) -> _CodexResponse:
        # Accept either a plain string or a langchain HumanMessage list
        if isinstance(prompt, str):
            text = prompt
        elif isinstance(prompt, list):
            parts = []
            for msg in prompt:
                content = getattr(msg, "content", None) or (
                    msg.get("content", "") if isinstance(msg, dict) else ""
                )
                parts.append(str(content))
            text = "\n\n".join(parts)
        else:
            text = str(prompt)

        result = self._run_codex(text)
        return _CodexResponse(content=result)

    def _run_codex(self, prompt: str) -> str:
        cmd = [
            "codex", "exec", prompt,
            "-s", "read-only",
            "-c", f"model_reasoning_effort=\"{self.reasoning_effort}\"",
            "--json",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"codex exec timed out after {self.timeout}s"
            )
        except FileNotFoundError:
            raise RuntimeError(
                "codex CLI not found. Install via: npm install -g @openai/codex"
            )

        return self._parse_ndjson(proc.stdout)

    @staticmethod
    def _parse_ndjson(raw: str) -> str:
        lines = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "item.completed":
                item = obj.get("item", {})
                if item.get("type") == "agent_message":
                    text = item.get("text", "")
                    if text:
                        lines.append(text)
        return "\n".join(lines).strip()

    def with_structured_output(self, schema: type, **kwargs: Any) -> Runnable:
        """Return a runnable that enforces the Pydantic schema via prompt-level instruction."""
        return _StructuredCodexLLM(parent=self, schema=schema, agent_name="CodexCLI")


class CodexClient(BaseLLMClient):
    """LLM client that routes to OpenAI via the Codex CLI subprocess.

    Requires `codex` CLI installed and authenticated (~/.codex/auth.json).
    Does not require OPENAI_API_KEY — uses Codex's own session auth.
    """

    def __init__(self, model: str = "gpt-5.4", base_url: Optional[str] = None, **kwargs):
        super().__init__(model, base_url, **kwargs)
        self._reasoning_effort = kwargs.get("reasoning_effort", "high")
        self._timeout = int(kwargs.get("timeout", 300))

    def get_llm(self) -> Any:
        return _CodexLLM(
            reasoning_effort=self._reasoning_effort,
            timeout=self._timeout,
        )

    def validate_model(self) -> bool:
        return self.model.startswith("gpt-")
