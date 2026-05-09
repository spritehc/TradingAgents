import json
import logging
import os
import re
import subprocess
import uuid
from typing import Any, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import Runnable, RunnableConfig

from pydantic import BaseModel

from .base_client import BaseLLMClient

logger = logging.getLogger(__name__)


class _ClaudeResponse:
    """Duck-typed response object matching langchain's AIMessage interface."""

    def __init__(self, content: str):
        self.content = content


class _StructuredClaudeLLM(Runnable):
    """Runnable wrapper that enforces a Pydantic schema via prompt-level JSON instruction.

    The wrapped LLM is a subprocess (no native structured-output API), so this
    adds the schema to the prompt preamble and parses the JSON result.
    """

    def __init__(self, parent: "_ClaudeLLM", schema: type, agent_name: str):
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
        # Get raw text from the LLM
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
        raw = self._parent._run_claude(full_text)

        # Try to extract JSON from response
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            raise ValueError(
                f"{self._agent_name}: no JSON object found in structured output response"
            )
        try:
            data = json.loads(m.group())
            return self._schema.model_validate(data)
        except Exception as exc:
            logger.warning(
                "%s: structured-output parse failed (%s); falling back to free-text",
                self._agent_name, exc,
            )
            raise


class _ClaudeLLM:
    """LangChain-compatible LLM backed by `claude -p` subprocess.

    Auth strategy (automatic):
    - ANTHROPIC_API_KEY present → --bare (launchd headless, MiniMax routing)
    - ANTHROPIC_API_KEY absent  → OAuth/keychain (interactive shell)
    With ANTHROPIC_BASE_URL set (e.g. MiniMax), routes through that endpoint.
    """

    def __init__(self, model: str, timeout: int = 120):
        self.model = model
        self.timeout = timeout

    def with_structured_output(self, schema: type, **kwargs: Any) -> Runnable:
        """Return a runnable that enforces the Pydantic schema via prompt-level instruction."""
        return _StructuredClaudeLLM(parent=self, schema=schema, agent_name="ClaudeCLI")

    def bind_tools(self, tools: list) -> "_BoundClaudeLLM":
        return _BoundClaudeLLM(parent=self, tools=list(tools))

    def invoke(self, prompt: Any) -> _ClaudeResponse:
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

        result = self._run_claude(text)
        return _ClaudeResponse(content=result)

    def _run_claude(self, prompt: str) -> str:
        cmd = ["claude", "-p", prompt]
        # --bare skips keychain/OAuth and reads only ANTHROPIC_API_KEY from env.
        # Required in launchd (keychain denied); harmless to skip in interactive shells.
        if os.environ.get("ANTHROPIC_API_KEY"):
            cmd.append("--bare")
        cmd += [
            "--model", self.model,
            "--output-format", "text",
            "--no-session-persistence",
            "--dangerously-skip-permissions",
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
                f"claude -p timed out after {self.timeout}s"
            )
        except FileNotFoundError:
            raise RuntimeError(
                "claude CLI not found. Install via: npm install -g @anthropic-ai/claude-code"
            )
        if proc.returncode != 0 and not proc.stdout.strip():
            raise RuntimeError(
                f"claude -p failed (exit {proc.returncode}): {proc.stderr.strip()[:200]}"
            )
        return proc.stdout.strip()


class _BoundClaudeLLM(Runnable):
    """Runnable wrapping _ClaudeLLM with bound tools for LangGraph analyst nodes.

    Injects tool schemas into the prompt preamble, calls _run_claude, and
    parses <tool_call> blocks from the output into AIMessage.tool_calls.
    """

    def __init__(self, parent: _ClaudeLLM, tools: list):
        super().__init__()
        self._parent = parent
        self._tools = tools

    def _serialize_tool_schemas(self) -> str:
        if not self._tools:
            return ""
        lines = ["Available tools:\n"]
        for tool in self._tools:
            schema: dict = {}
            if hasattr(tool, "args_schema") and tool.args_schema is not None:
                try:
                    schema = tool.args_schema.model_json_schema()
                except AttributeError:
                    schema = tool.args_schema.schema()
            elif hasattr(tool, "tool_call_schema") and tool.tool_call_schema is not None:
                try:
                    schema = tool.tool_call_schema.model_json_schema()
                except AttributeError:
                    schema = tool.tool_call_schema.schema()
            entry = {
                "name": tool.name,
                "parameters": schema,
            }
            if getattr(tool, "description", ""):
                entry["description"] = tool.description
            lines.append(json.dumps(entry))
        lines.append(
            '\nWhen you need to call a tool, output exactly: '
            '<tool_call>{"name": "TOOL_NAME", "arguments": {"arg": "value"}}</tool_call> '
            'Do not describe calling a tool — emit the tag directly.'
        )
        return "\n".join(lines)

    def _normalize_input(self, prompt: Any) -> list:
        if isinstance(prompt, ChatPromptValue):
            return prompt.to_messages()
        if isinstance(prompt, list):
            return prompt
        if isinstance(prompt, str):
            return [HumanMessage(content=prompt)]
        return [HumanMessage(content=str(prompt))]

    def _messages_to_text(self, messages: list) -> str:
        parts = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                parts.append(f"System: {msg.content}")
            elif isinstance(msg, HumanMessage):
                parts.append(f"Human: {msg.content}")
            elif isinstance(msg, ToolMessage):
                parts.append(f"Tool result ({msg.tool_call_id}): {msg.content}")
            elif isinstance(msg, AIMessage):
                if msg.tool_calls:
                    parts.append(f"Assistant: {msg.content}\n[Called: {msg.tool_calls}]")
                else:
                    parts.append(f"Assistant: {msg.content}")
            else:
                parts.append(f"{type(msg).__name__}: {msg.content}")
        return "\n\n".join(parts)

    def _parse_tool_calls(self, output: str) -> tuple:
        tool_calls = []
        blocks = list(re.finditer(r"<tool_call>(.*?)</tool_call>", output, re.DOTALL))
        for match in blocks:
            raw = match.group(1).strip()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed <tool_call> block: %r", raw[:100])
                continue
            name = data.get("name", "")
            args = data.get("arguments") or data.get("input") or {}
            if not isinstance(args, dict):
                args = {}
            tool_calls.append({"name": name, "args": args, "id": str(uuid.uuid4())})
        residual = re.sub(r"<tool_call>.*?</tool_call>", "", output, flags=re.DOTALL).strip()
        return residual, tool_calls

    def invoke(self, input: Any, config: RunnableConfig | None = None, **kwargs: Any) -> AIMessage:
        messages = self._normalize_input(input)
        text = self._messages_to_text(messages)
        preamble = self._serialize_tool_schemas()
        full_prompt = f"{preamble}\n\n{text}" if preamble else text
        raw = self._parent._run_claude(full_prompt)
        prose, tool_calls = self._parse_tool_calls(raw)
        if tool_calls:
            return AIMessage(content=prose, tool_calls=tool_calls)
        return AIMessage(content=raw, tool_calls=[])


class ClaudeClient(BaseLLMClient):
    """LLM client that routes to Claude via the Claude Code CLI subprocess.

    Auth is automatic: --bare (API key) when ANTHROPIC_API_KEY is set,
    OAuth otherwise. Works in both launchd headless and interactive shells.
    """

    def __init__(self, model: str = "claude-sonnet-4-6", base_url: Optional[str] = None, **kwargs):
        super().__init__(model, base_url, **kwargs)
        self._timeout = int(kwargs.get("timeout", 120))

    def get_llm(self) -> Any:
        return _ClaudeLLM(
            model=self.model,
            timeout=self._timeout,
        )

    def validate_model(self) -> bool:
        return self.model.startswith("claude-")
