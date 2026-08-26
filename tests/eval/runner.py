"""Benchmark runner for the ECHOME memory system.

Executes scripted scenarios (see ``scenarios.py``) against three agent
memory configurations and measures whether the correct fact is retrieved:

* **full** -- episodic + semantic consolidation + procedural mining.
* **episodic-only** -- episodic vectors only; no consolidation/mining runs.
* **no-memory** -- retrieval disabled; simulates a memory-less agent.

The harness measures *retrieval quality*: responses are simulated from the
retrieved context, so a "hit" means the responder would have been supplied
the fact it needed. Generation quality is out of scope.

Everything runs offline: hashing embeddings, in-memory Qdrant, no LLM.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from src.memory_manager import HashingEmbeddingBackend, MemoryManager
from tests.eval.metrics import (
    episodic_recall_hit,
    markdown_table,
    mean,
    semantic_hit,
    success_rate,
)
from tests.eval.scenarios import SCENARIOS, Scenario, filler_turns

CONFIG_FULL = "full"
CONFIG_EPISODIC_ONLY = "episodic-only"
CONFIG_NO_MEMORY = "no-memory"

#: The ablation axis of the paper's main results table.
ABLATION_CONFIGS: Tuple[str, ...] = (
    CONFIG_FULL,
    CONFIG_EPISODIC_ONLY,
    CONFIG_NO_MEMORY,
)


@dataclass
class ScenarioResult:
    """Outcome of one scenario under one configuration."""

    scenario_id: str
    config: str
    delay_turns: int
    store_size: int
    episodic_hit: bool
    context_hit: bool  # episodic hit OR semantic-fact hit
    latency_ms: float


class EvalRunner:
    """Runs scenarios against memory configurations.

    Args:
        embedding_dim: Dimensionality of the offline hashing embedder.
        top_k: Number of episodes retrieved per probe.
        decay_half_life_days: Recency half-life used during the benchmark.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        top_k: int = 5,
        decay_half_life_days: float = 30.0,
    ):
        self.embedding_backend = HashingEmbeddingBackend(dim=embedding_dim)
        self.top_k = top_k
        self.decay_half_life_days = decay_half_life_days

    def _build_manager(self, config: str) -> MemoryManager:
        if config not in ABLATION_CONFIGS:
            raise ValueError(f"Unknown config: {config!r}")
        return MemoryManager(
            embedding_backend=self.embedding_backend,
            retrieval_enabled=(config != CONFIG_NO_MEMORY),
            decay_half_life_days=self.decay_half_life_days,
        )

    def run_scenario(self, scenario: Scenario, config: str) -> ScenarioResult:
        """Feeds all sessions, then probes recall of the planted fact."""
        manager = self._build_manager(config)
        try:
            for s_idx, session in enumerate(scenario.sessions):
                for turn in session:
                    manager.store_episode(
                        turn.user,
                        turn.assistant,
                        metadata={"intent": "conversation"},
                        session_id=f"{scenario.scenario_id}-s{s_idx}",
                    )
                if config == CONFIG_FULL:
                    # Between-session housekeeping only exists in the full config.
                    manager.consolidate_to_semantic(
                        min_cluster_size=3, similarity_threshold=0.55
                    )
                    manager.mine_procedural_patterns()

            start = time.perf_counter()
            retrieved = manager.retrieve_relevant(
                scenario.probe_query, top_k=self.top_k
            )
            latency_ms = (time.perf_counter() - start) * 1000.0

            episodic = episodic_recall_hit(
                retrieved["episodic"], scenario.expected_keywords
            )
            semantic = semantic_hit(
                retrieved["semantic"], scenario.expected_keywords
            )
            return ScenarioResult(
                scenario_id=scenario.scenario_id,
                config=config,
                delay_turns=scenario.delay_turns,
                store_size=manager.count_episodes(),
                episodic_hit=episodic,
                context_hit=episodic or semantic,
                latency_ms=latency_ms,
            )
        finally:
            manager.close()

    def run_ablation(
        self,
        scenarios: Sequence[Scenario] = SCENARIOS,
        configs: Sequence[str] = ABLATION_CONFIGS,
    ) -> Dict[str, List[ScenarioResult]]:
        """Runs every scenario under every configuration."""
        return {
            config: [self.run_scenario(scenario, config) for scenario in scenarios]
            for config in configs
        }


def summarize_ablation(
    results_by_config: Dict[str, List[ScenarioResult]]
) -> List[List[str]]:
    """Builds the paper-facing ablation rows (percentages, mean latency)."""
    rows: List[List[str]] = []
    for config, results in results_by_config.items():
        rows.append(
            [
                config,
                str(len(results)),
                f"{success_rate(r.episodic_hit for r in results) * 100:.0f}%",
                f"{success_rate(r.context_hit for r in results) * 100:.0f}%",
                f"{mean([r.latency_ms for r in results]):.2f}",
            ]
        )
    return rows


def measure_latency_vs_store_size(
    sizes: Sequence[int] = (25, 50, 100, 200),
    repeats: int = 3,
    embedding_dim: int = 64,
    top_k: int = 5,
) -> List[Tuple[int, float]]:
    """Mean retrieval latency (ms) as the episodic store grows."""
    backend = HashingEmbeddingBackend(dim=embedding_dim)
    pool = filler_turns(max(sizes), start_index=500)
    rows: List[Tuple[int, float]] = []
    for size in sizes:
        manager = MemoryManager(embedding_backend=backend)
        try:
            for i in range(size):
                turn = pool[i % len(pool)]
                manager.store_episode(
                    turn.user, turn.assistant, metadata={"intent": "conversation"}
                )
            manager.retrieve_relevant("warmup query", top_k=top_k)  # warm-up
            timings: List[float] = []
            for _ in range(repeats):
                start = time.perf_counter()
                manager.retrieve_relevant(
                    "what was the hiking recommendation?", top_k=top_k
                )
                timings.append((time.perf_counter() - start) * 1000.0)
            rows.append((size, round(mean(timings), 2)))
        finally:
            manager.close()
    return rows


def build_report(
    top_k: int = 5,
    runner: EvalRunner | None = None,
    scenarios: Sequence[Scenario] = SCENARIOS,
) -> str:
    """Produces the full markdown report (ablation + scaling tables)."""
    runner = runner or EvalRunner(top_k=top_k)
    results_by_config = runner.run_ablation(scenarios)

    per_scenario_rows: List[List[str]] = []
    for config, results in results_by_config.items():
        for result in results:
            per_scenario_rows.append(
                [
                    config,
                    result.scenario_id,
                    str(result.delay_turns),
                    str(result.store_size),
                    "hit" if result.episodic_hit else "miss",
                    f"{result.latency_ms:.2f}",
                ]
            )

    sections = [
        "# ECHOME Memory Benchmark Report",
        "",
        "> Generated by `tests/eval/run_eval.py`. Responses are simulated from",
        "> retrieved context: a *hit* means the responder would have been given",
        "> the fact it needed. Generation quality is not evaluated here.",
        "",
        "## Main ablation",
        "",
        "Task success = target fact retrievable within the top-"
        f"{runner.top_k} episodes.",
        "",
        markdown_table(
            ["Configuration", "Scenarios", "Episodic recall", "Context hit", "Mean retrieval (ms)"],
            summarize_ablation(results_by_config),
        ),
        "",
        "## Per-scenario detail",
        "",
        markdown_table(
            ["Configuration", "Scenario", "Delay (turns)", "Store size", "Recall", "Latency (ms)"],
            per_scenario_rows,
        ),
    ]

    latency_rows = measure_latency_vs_store_size(top_k=runner.top_k)
    sections += [
        "",
        "## Retrieval latency vs. store size",
        "",
        markdown_table(["Episodes stored", "Mean retrieval latency (ms)"], latency_rows),
        "",
    ]
    return "\n".join(sections)


__all__ = [
    "ABLATION_CONFIGS",
    "CONFIG_EPISODIC_ONLY",
    "CONFIG_FULL",
    "CONFIG_NO_MEMORY",
    "EvalRunner",
    "ScenarioResult",
    "build_report",
    "measure_latency_vs_store_size",
    "summarize_ablation",
]
