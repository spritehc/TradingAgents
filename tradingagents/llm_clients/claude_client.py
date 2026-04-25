import os
import subprocess
from typing import Any, Optional

from .base_client import BaseLLMClient


class _ClaudeResponse:
    """Duck-typed response object matching langchain's AIMessage interface."""

    def __init__(self, content: str):
        self.content = content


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
