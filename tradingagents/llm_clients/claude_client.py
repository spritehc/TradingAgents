import subprocess
from typing import Any, Optional

from .base_client import BaseLLMClient


class _ClaudeResponse:
    """Duck-typed response object matching langchain's AIMessage interface."""

    def __init__(self, content: str):
        self.content = content


class _ClaudeLLM:
    """LangChain-compatible LLM backed by `claude -p --bare` subprocess.

    Uses Claude Code CLI in --bare mode: strictly reads ANTHROPIC_API_KEY from
    env (no keychain, no OAuth) — safe for launchd headless execution.
    With ANTHROPIC_BASE_URL set (e.g. MiniMax), routes through that endpoint.
    """

    def __init__(self, model: str, effort: str = "high", timeout: int = 120):
        self.model = model
        self.effort = effort
        self.timeout = timeout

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
        cmd = [
            "claude", "-p", prompt,
            "--bare",
            "--model", self.model,
            "--effort", self.effort,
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


class ClaudeClient(BaseLLMClient):
    """LLM client that routes to Claude via the Claude Code CLI subprocess.

    Uses --bare mode: auth strictly from ANTHROPIC_API_KEY env var.
    Respects ANTHROPIC_BASE_URL if set (e.g. MiniMax routing).
    Does not touch keychain — safe in launchd headless context.
    """

    def __init__(self, model: str = "claude-sonnet-4-6", base_url: Optional[str] = None, **kwargs):
        super().__init__(model, base_url, **kwargs)
        self._effort = kwargs.get("effort", "high")
        self._timeout = int(kwargs.get("timeout", 120))

    def get_llm(self) -> Any:
        return _ClaudeLLM(
            model=self.model,
            effort=self._effort,
            timeout=self._timeout,
        )

    def validate_model(self) -> bool:
        return self.model.startswith("claude-")
