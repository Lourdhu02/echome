"""Unit tests for the LLM-driven orchestrator.

All tests are offline: the LLM is faked, embeddings use the deterministic
hashing backend, and Qdrant runs in in-memory mode.
"""

import subprocess
from typing import Optional

import pytest

from src.agents.specialist_agents import BashAgent, TechAgent
from src.llm import LLMError
from src.memory_manager import HashingEmbeddingBackend, MemoryManager
from src.orchestrator import Orchestrator


class LabelLLM:
    """Always classifies as a fixed intent label."""

    def __init__(self, label: str):
        self.label = label
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system=None, temperature: float = 0.2) -> str:
        self.prompts.append(prompt)
        return self.label


class RecordingLLM:
    """Returns a canned answer and records every prompt."""

    def __init__(self, reply: str = "ANSWER"):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system=None, temperature: float = 0.2) -> str:
        self.prompts.append(prompt)
        return self.reply


class BoomLLM:
    """Simulates an unreachable Ollama server."""

    def generate(self, prompt: str, *, system=None, temperature: float = 0.2) -> str:
        raise LLMError("Ollama is down")


@pytest.fixture
def memory() -> MemoryManager:
    return MemoryManager(embedding_backend=HashingEmbeddingBackend(dim=64))


def _fake_completed(argv, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=argv, returncode=0, stdout="fake-stdout", stderr=""
    )


# --------------------------------------------------------------------------- #
# Classification & routing
# --------------------------------------------------------------------------- #

def test_llm_classification_routes_to_bash(
    memory: MemoryManager, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "run", _fake_completed)
    llm = LabelLLM("system_task")
    orch = Orchestrator(memory_manager=memory, llm=llm)

    output = orch.run("list the files here", session_id="s1")

    assert output == "fake-stdout"
    assert len(llm.prompts) == 1  # exactly one classification call


def test_keyword_fallback_when_llm_unreachable(
    memory: MemoryManager, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "run", _fake_completed)
    orch = Orchestrator(memory_manager=memory, llm=BoomLLM())

    # 'ls' trigger -> bash agent; sandboxed execution via faked subprocess.
    assert orch.run("ls the project directory") == "fake-stdout"

    chat_output = orch.run("tell me about software architecture")
    assert chat_output.startswith("Analyzing technical context")


def test_no_llm_uses_keywords_directly(memory: MemoryManager) -> None:
    orch = Orchestrator(memory_manager=memory, llm=None)
    # 'grep' trigger routes to bash without any LLM involvement.
    output = orch.run("grep TODO in notes")
    assert isinstance(output, str)


def test_unparseable_llm_label_falls_back_to_keywords(
    memory: MemoryManager,
) -> None:
    """Classifier ignores an unparseable LLM label but TechAgent still uses the LLM."""
    llm = LabelLLM("garbage-response")
    orch = Orchestrator(memory_manager=memory, llm=llm)
    # No keyword triggers -> conversation -> tech agent answers via the LLM.
    assert orch.run("hello there friend") == "garbage-response"


# --------------------------------------------------------------------------- #
# Memory integration
# --------------------------------------------------------------------------- #

def test_episode_stored_after_turn(
    memory: MemoryManager, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "run", _fake_completed)
    orch = Orchestrator(
        memory_manager=memory, llm=LabelLLM("system_task"), agents={"bash": BashAgent()}
    )
    orch.run("show files", session_id="sess-42")

    assert memory.count_episodes() == 1
    hits = memory.retrieve_relevant("show files")["episodic"]
    assert hits[0]["session_id"] == "sess-42"
    assert hits[0]["metadata"]["agent"] == "bash"


def test_memories_injected_into_tech_agent_prompt(
    memory: MemoryManager,
) -> None:
    memory.update_semantic("fact_abc", "The user prefers FastAPI")
    llm = RecordingLLM(reply="Use FastAPI with Docker.")
    orch = Orchestrator(memory_manager=memory, llm=llm)

    output = orch.run("what framework should I pick?")

    assert output == "Use FastAPI with Docker."
    tech_prompt = llm.prompts[-1]
    assert "what framework should I pick?" in tech_prompt
    assert "known fact: The user prefers FastAPI" in tech_prompt


def test_orchestrator_works_without_memory(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(subprocess, "run", _fake_completed)
    orch = Orchestrator(llm=LabelLLM("system_task"))
    assert orch.run("list files") == "fake-stdout"


def test_missing_agent_handled_gracefully(memory: MemoryManager) -> None:
    orch = Orchestrator(memory_manager=memory, llm=LabelLLM("system_task"), agents={})
    output = orch.run("run something")
    assert "No agent registered" in output


# --------------------------------------------------------------------------- #
# TechAgent behaviour (direct)
# --------------------------------------------------------------------------- #

def test_techagent_builds_prompt_from_context_and_memories() -> None:
    llm = RecordingLLM(reply="arch answer")
    agent = TechAgent()
    memories = {
        "episodic": [
            {"input": "I deploy on Fridays", "output": "Noted.", "score": 0.9}
        ],
        "semantic": {"fact_1": "Prefers Postgres"},
        "procedural": [{"pattern": ["system_task", "conversation"], "support": 3}],
    }
    answer = agent.analyze_architecture("review my stack", llm=llm, memories=memories)

    assert answer == "arch answer"
    prompt = llm.prompts[0]
    assert "review my stack" in prompt
    assert "Prefers Postgres" in prompt
    assert "system_task -> conversation" in prompt


def test_techagent_fallback_without_llm() -> None:
    agent = TechAgent()
    assert agent.analyze_architecture("design a cache") == (
        "Analyzing technical context for: design a cache"
    )


def test_techagent_fallback_on_llm_failure() -> None:
    agent = TechAgent()
    result = agent.analyze_architecture("design a cache", llm=BoomLLM())
    assert result.startswith("Analyzing technical context")


def test_procedural_pattern_rendering_handles_string_patterns() -> None:
    memories = {"episodic": [], "semantic": {}, "procedural": [{"pattern": "confirm first"}]}
    rendered = TechAgent._format_memories(memories)
    assert "confirm first" in rendered
