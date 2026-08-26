"""Unit tests for the Qdrant-backed three-tier memory system.

All tests are offline and deterministic: they use the hashing embedding
backend, an in-memory Qdrant instance, and an injectable fake LLM. No model
downloads, no network, no external services.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from src.memory_manager import (
    HashingEmbeddingBackend,
    MemoryManager,
    _cosine,
    _extractive_summary,
)


class FakeLLM:
    """Records prompts and returns a canned completion."""

    def __init__(self, reply: str = "The user prefers FastAPI for services."):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str, *, system=None, temperature: float = 0.2) -> str:
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def manager() -> MemoryManager:
    return MemoryManager(embedding_backend=HashingEmbeddingBackend(dim=64))


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


def _iso(days_ago: float = 0.0) -> str:
    dt = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return dt.isoformat()


# --------------------------------------------------------------------------- #
# Construction / validation
# --------------------------------------------------------------------------- #

def test_unknown_qdrant_mode_rejected() -> None:
    with pytest.raises(ValueError, match="qdrant_mode"):
        MemoryManager(qdrant_mode="nonsense")


def test_path_mode_requires_path() -> None:
    with pytest.raises(ValueError, match="qdrant_path"):
        MemoryManager(qdrant_mode="path")


def test_url_mode_requires_url() -> None:
    with pytest.raises(ValueError, match="qdrant_url"):
        MemoryManager(qdrant_mode="url")


# --------------------------------------------------------------------------- #
# Hashing embedder
# --------------------------------------------------------------------------- #

def test_hashing_embedding_is_deterministic_and_normalized() -> None:
    backend = HashingEmbeddingBackend(dim=64)
    a1 = backend.embed("docker compose deployment")
    a2 = backend.embed("docker compose deployment")
    assert a1 == a2
    norm = sum(x * x for x in a1) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-9)
    assert len(a1) == 64


def test_cosine_helper() -> None:
    assert _cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert _cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert _cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


# --------------------------------------------------------------------------- #
# Episodic storage & retrieval
# --------------------------------------------------------------------------- #

def test_store_and_count(manager: MemoryManager) -> None:
    manager.store_episode("hello", "hi there", {"category": "chat"})
    manager.store_episode("deploy?", "use docker", {"category": "tech"})
    assert manager.count_episodes() == 2


def test_retrieve_ranks_relevant_episode_first(manager: MemoryManager) -> None:
    manager.store_episode(
        "How do I deploy the service?",
        "Use Docker Compose with the provided file.",
        {"category": "tech"},
    )
    manager.store_episode(
        "What should I cook tonight?",
        "Pasta with garlic and olive oil.",
        {"category": "life"},
    )
    result = manager.retrieve_relevant("deploying with docker compose")
    assert len(result["episodic"]) >= 1
    assert "docker" in result["episodic"][0]["output"].lower()


def test_retrieve_respects_top_k(manager: MemoryManager) -> None:
    for i in range(8):
        manager.store_episode(f"question number {i}", f"answer number {i}")
    result = manager.retrieve_relevant("question", top_k=3)
    assert len(result["episodic"]) == 3


def test_recency_decay_downranks_old_memories(manager: MemoryManager) -> None:
    text = "My deployment pipeline runs GitHub Actions on every push."
    manager.store_episode(text, "Noted.", timestamp=_iso(days_ago=30))
    manager.store_episode(text, "Noted.", timestamp=_iso(days_ago=0))
    result = manager.retrieve_relevant(text, top_k=2)
    scores = [ep["score"] for ep in result["episodic"]]
    assert scores[0] > scores[1]
    assert result["episodic"][0]["recency_weight"] > result["episodic"][1]["recency_weight"]


def test_similarity_component_present_in_scores(manager: MemoryManager) -> None:
    manager.store_episode("I use FastAPI daily.", "Noted.")
    result = manager.retrieve_relevant("FastAPI usage")
    episode = result["episodic"][0]
    assert 0.0 <= episode["similarity"] <= 1.0
    assert 0.0 < episode["recency_weight"] <= 1.0
    assert episode["score"] == pytest.approx(
        episode["similarity"] * episode["recency_weight"]
    )


def test_retrieval_disabled_returns_empty_episodic() -> None:
    manager = MemoryManager(
        embedding_backend=HashingEmbeddingBackend(dim=64),
        retrieval_enabled=False,
    )
    manager.update_semantic("pref", "dark mode")
    manager.store_episode("hello", "hi")
    result = manager.retrieve_relevant("hello")
    assert result["episodic"] == []
    assert result["semantic"] == {"pref": "dark mode"}


def test_retrieve_on_empty_store_returns_tiers_only(manager: MemoryManager) -> None:
    result = manager.retrieve_relevant("anything")
    assert result["episodic"] == []
    assert result["semantic"] == {}
    assert result["procedural"] == []


# --------------------------------------------------------------------------- #
# Semantic tier
# --------------------------------------------------------------------------- #

def test_update_semantic_visible_in_retrieval(manager: MemoryManager) -> None:
    manager.update_semantic("editor", "neovim")
    result = manager.retrieve_relevant("what editor?")
    assert result["semantic"]["editor"] == "neovim"


def test_consolidation_uses_llm_when_available(
    manager: MemoryManager, llm: FakeLLM
) -> None:
    manager.llm = llm
    for i in range(4):
        manager.store_episode(
            f"How do I run the FastAPI service {i}?",
            "Start it with uvicorn and Docker Compose.",
            {"category": "tech"},
        )
    facts = manager.consolidate_to_semantic(min_cluster_size=2, similarity_threshold=0.2)
    assert len(llm.prompts) >= 1
    assert len(facts) >= 1
    assert any("FastAPI" in fact for fact in facts)
    keys = [k for k in manager.semantic_memory if k.startswith("fact_")]
    assert len(keys) >= 1


def test_consolidation_extractive_fallback_without_llm(
    manager: MemoryManager,
) -> None:
    for i in range(4):
        manager.store_episode(
            f"Sprint retro meeting notes part {i}",
            "The team ships Docker images every Friday.",
            {"category": "work"},
        )
    facts = manager.consolidate_to_semantic(min_cluster_size=2, similarity_threshold=0.2)
    assert len(facts) >= 1
    assert all(isinstance(fact, str) and fact for fact in facts)


def test_small_clusters_are_discarded(manager: MemoryManager) -> None:
    manager.store_episode("one off question", "one off answer")
    facts = manager.consolidate_to_semantic(min_cluster_size=2)
    assert facts == []
    assert manager.semantic_memory == {}


def test_extractive_summary_picks_content_words() -> None:
    episodes = [
        {"input": "What database?", "output": "Postgres for storage."},
        {"input": "Which database again?", "output": "Postgres, always Postgres."},
    ]
    summary = _extractive_summary(episodes)
    assert "postgres" in summary.lower()


# --------------------------------------------------------------------------- #
# Procedural tier
# --------------------------------------------------------------------------- #

def test_mining_finds_recurring_intent_sequence(manager: MemoryManager) -> None:
    sequence = ["system_task", "conversation"]
    for i in range(3):
        for intent in sequence:
            manager.store_episode(
                f"input {intent} {i}",
                f"output {intent} {i}",
                {"intent": intent},
            )
    mined = manager.mine_procedural_patterns(min_support=2)
    pair_supports = {
        tuple(entry["pattern"]): entry["support"]
        for entry in mined
        if len(entry["pattern"]) == 2
    }
    assert pair_supports[("system_task", "conversation")] >= 2


def test_manual_patterns_survive_mining(manager: MemoryManager) -> None:
    manager.add_procedure("always confirm before rm")
    manager.store_episode("a", "b", {"intent": "system_task"})
    manager.mine_procedural_patterns(min_support=5)  # nothing qualifies
    patterns = [entry["pattern"] for entry in manager.procedural_memory]
    assert "always confirm before rm" in patterns


def test_mining_requires_min_support(manager: MemoryManager) -> None:
    manager.store_episode("a", "b", {"intent": "system_task"})
    mined = manager.mine_procedural_patterns(min_support=2)
    assert mined == []


# --------------------------------------------------------------------------- #
# Persistence (path mode + JSON tiers)
# --------------------------------------------------------------------------- #

def test_path_mode_roundtrip(tmp_path) -> None:
    storage = tmp_path / "tiers"
    db_path = tmp_path / "qdrant_db"

    first = MemoryManager(
        qdrant_mode="path",
        qdrant_path=db_path,
        embedding_backend=HashingEmbeddingBackend(dim=64),
        storage_dir=storage,
    )
    first.update_semantic("stack", "pytorch")
    first.store_episode("favourite framework?", "FastAPI", session_id="s1")
    first.close()

    second = MemoryManager(
        qdrant_mode="path",
        qdrant_path=db_path,
        embedding_backend=HashingEmbeddingBackend(dim=64),
        storage_dir=storage,
    )
    try:
        assert second.count_episodes() == 1
        assert second.semantic_memory["stack"] == "pytorch"
        hits = second.retrieve_relevant("favourite framework")["episodic"]
        assert len(hits) == 1
        assert hits[0]["session_id"] == "s1"
    finally:
        second.close()


def test_tier_files_are_valid_json(tmp_path) -> None:
    storage = tmp_path / "tiers"
    manager = MemoryManager(
        embedding_backend=HashingEmbeddingBackend(dim=64),
        storage_dir=storage,
    )
    manager.update_semantic("k", "v")
    manager.add_procedure("p")
    semantic = json.loads((storage / "semantic_memory.json").read_text("utf-8"))
    procedural = json.loads((storage / "procedural_memory.json").read_text("utf-8"))
    assert semantic == {"k": "v"}
    assert procedural[0]["pattern"] == "p"
