"""Specialist agents for the ECHOME action pillar.

Security note
-------------
``BashAgent`` executes only a fixed allowlist of read-only commands. Input is
parsed with :mod:`shlex` and dispatched via ``subprocess.run(..., shell=False)``
on an argv list -- ``shell=True`` is never used, so shell metacharacters cannot
spawn chained commands. File-bearing arguments must resolve inside one of the
configured sandbox roots.
"""

import shlex
import subprocess
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: Commands the BashAgent is allowed to execute. Read-only inspection tools only.
ALLOWED_COMMANDS = frozenset({"ls", "pwd", "cat", "grep"})

#: Characters that indicate shell syntax and are never legitimate arguments here.
_SHELL_METACHARACTERS = frozenset(";|&`$><\n\r")

#: Upper bound on raw command length, as cheap protection against pathological input.
MAX_COMMAND_LENGTH = 500


class CommandRejected(ValueError):
    """Raised when a command fails allowlist or sandbox validation."""


class SpecialistAgent:
    """Base class for ECHOME specialist agents."""

    def __init__(self, name: str):
        self.name = name


class BashAgent(SpecialistAgent):
    """Executes a restricted set of read-only shell commands safely.

    Args:
        allowed_roots: Directories whose contents commands may access.
            Defaults to the current working directory at validation time.
        timeout: Per-command wall-clock timeout in seconds.
    """

    def __init__(
        self,
        allowed_roots: Optional[Sequence[Path | str]] = None,
        timeout: int = 30,
    ):
        super().__init__("BashAgent")
        self.allowed_roots: Optional[List[Path]] = (
            [Path(root).resolve() for root in allowed_roots]
            if allowed_roots is not None
            else None
        )
        self.timeout = timeout

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _executable_name(token: str) -> str:
        """Normalizes a command token to a bare executable name.

        Tolerates absolute paths (``/bin/ls``) and Windows suffixes
        (``ls.exe``) so the allowlist stays portable across platforms.
        """
        return Path(token).name.removesuffix(".exe").lower()

    def _resolve_sandbox_roots(self) -> List[Path]:
        if self.allowed_roots is not None:
            return self.allowed_roots
        return [Path.cwd().resolve()]

    def _ensure_within_roots(self, raw_path: str) -> None:
        """Rejects any path argument that escapes the sandbox roots."""
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        resolved = candidate.resolve()
        for root in self._resolve_sandbox_roots():
            if resolved.is_relative_to(root):
                return
        raise CommandRejected(
            f"Path '{raw_path}' resolves outside the sandbox "
            f"({[str(r) for r in self._resolve_sandbox_roots()]})."
        )

    def validate_command(self, command: str) -> List[str]:
        """Parses and validates a command string.

        Returns:
            The argv list to pass to ``subprocess.run``.

        Raises:
            CommandRejected: If the command violates the allowlist or sandbox.
        """
        if not command or not command.strip():
            raise CommandRejected("Empty command.")
        if len(command) > MAX_COMMAND_LENGTH:
            raise CommandRejected(
                f"Command exceeds maximum length of {MAX_COMMAND_LENGTH} characters."
            )

        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            raise CommandRejected(f"Malformed command string: {exc}") from exc

        if not tokens:
            raise CommandRejected("Empty command.")

        executable = self._executable_name(tokens[0])
        if executable not in ALLOWED_COMMANDS:
            raise CommandRejected(
                f"Command '{tokens[0]}' is not allowed. "
                f"Allowlist: {sorted(ALLOWED_COMMANDS)}."
            )

        for token in tokens[1:]:
            if any(char in _SHELL_METACHARACTERS for char in token):
                raise CommandRejected(
                    f"Shell metacharacter detected in argument: {token!r}."
                )
            if not token.startswith("-"):
                # Non-flag tokens on these read-only commands are paths
                # (or, for grep, a search pattern); both are confined to
                # the sandbox roots to keep the surface minimal.
                self._ensure_within_roots(token)

        return tokens

    # ------------------------------------------------------------------ #
    # Execution
    # ------------------------------------------------------------------ #

    def execute_command(self, command: str) -> str:
        """Executes an allowlisted, read-only command and returns its output.

        No shell is involved: the command is tokenized with :mod:`shlex` and
        passed to ``subprocess.run`` as an argv list with ``shell=False``.

        Returns:
            stdout on success, stderr on non-zero exit, or a descriptive
            rejection/error message prefixed with ``[REJECTED]``/``[ERROR]``.
        """
        logger.info("Executing bash command: %s", command)
        try:
            argv = self.validate_command(command)
        except CommandRejected as exc:
            logger.warning("Rejected bash command '%s': %s", command, exc)
            return f"[REJECTED] {exc}"

        try:
            result = subprocess.run(  # noqa: S603 - argv list, no shell, allowlisted
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except FileNotFoundError:
            return f"[ERROR] Executable '{argv[0]}' not found on this system."
        except subprocess.TimeoutExpired:
            return f"[ERROR] Command timed out after {self.timeout}s."
        except OSError as exc:
            return f"[ERROR] Failed to execute command: {exc}"

        return result.stdout if result.returncode == 0 else result.stderr

    def to_langchain_tool(self) -> Any:
        """Exposes :meth:`execute_command` as a langchain tool bound to this instance.

        The import is lazy so this module works in environments where
        langchain is not installed.
        """
        try:
            from langchain.tools import tool
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "langchain is required for to_langchain_tool(); "
                "install it or call BashAgent.execute_command directly."
            ) from exc

        agent = self

        @tool
        def bash_execute(command: str) -> str:
            """Executes an allowlisted, read-only shell command (ls/pwd/cat/grep)."""
            return agent.execute_command(command)

        return bash_execute


class TechAgent(SpecialistAgent):
    """Answers engineering and architecture questions via a local LLM.

    The agent composes its prompt from the user's question plus memories
    retrieved by the orchestrator (episodic hits, semantic facts, procedural
    patterns). When no LLM client is supplied -- or the LLM is unreachable --
    it degrades to a static acknowledgement so callers never crash.
    """

    _SYSTEM_PROMPT = (
        "You are TechAgent, the engineering specialist of the ECHOME system. "
        "Answer architecture and technology questions concisely and concretely. "
        "Use the provided long-term memories about the user when relevant."
    )

    def __init__(self):
        super().__init__("TechAgent")

    @staticmethod
    def _format_memories(memories: Optional[Dict[str, Any]]) -> str:
        """Renders retrieved memory context as prompt lines."""
        if not memories:
            return ""
        lines: List[str] = []
        for episode in memories.get("episodic", []):
            lines.append(
                f"- earlier exchange: user said {episode.get('input', '')!r}, "
                f"assistant replied {episode.get('output', '')!r}"
            )
        for value in (memories.get("semantic") or {}).values():
            lines.append(f"- known fact: {value}")
        for entry in memories.get("procedural", []):
            pattern = entry.get("pattern")
            rendered = (
                " -> ".join(pattern) if isinstance(pattern, list) else str(pattern)
            )
            lines.append(f"- recurring behaviour pattern: {rendered}")
        return "\n".join(lines)

    def analyze_architecture(
        self,
        context: str,
        llm: Optional[Any] = None,
        memories: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Answers a technical question using the LLM plus memory context.

        Args:
            context: The user's question / technical request.
            llm: Optional local LLM client exposing ``generate``.
            memories: Optional retrieval payload from ``MemoryManager``.

        Returns:
            The LLM answer, or a static fallback string when no LLM is
            available or the call fails.
        """
        memory_block = self._format_memories(memories)
        if llm is None:
            logger.info("TechAgent has no LLM; returning fallback response.")
            return f"Analyzing technical context for: {context}"

        prompt = f"Question: {context}"
        if memory_block:
            prompt += f"\n\nLong-term memories:\n{memory_block}"
        try:
            return llm.generate(prompt, system=self._SYSTEM_PROMPT, temperature=0.3)
        except Exception as exc:  # noqa: BLE001 - LLM is optional
            logger.warning("TechAgent LLM call failed (%s); using fallback.", exc)
            return f"Analyzing technical context for: {context}"


# Registry of agents
AGENT_REGISTRY: Dict[str, SpecialistAgent] = {
    "bash": BashAgent(),
    "tech": TechAgent(),
}
