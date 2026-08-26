"""Unit tests for the evaluation harness (metrics, scenarios, runner smoke).

Offline and deterministic by design: hashing embeddings, in-memory Qdrant,
no LLM.
"""

import pytest

from tests.eval.metrics import (
    episodic_recall_hit,
    markdown_table,
    mean,
    semantic_hit,
    success_rate,
)
from tests.eval.runner import (
    ABLATION_CONFIGS,
    CONFIG_FULL,
    CONFIG_NO_MEMORY,
    EvalRunner,
    build_report,
    measure_latency_vs_store_size,
)
from tests.eval.scenarios import SCENARIOS


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def test_episodic_recall_hit_detects_keyword() -> None:
    episodes = [
        {"input": "what about dinner?", "output": "Pasta is good."},
        {"input": "my sister Priya visited", "output": "Noted."},
    ]
    assert episodic_recall_hit(episodes, ("priya",)) is True


def test_episodic_recall_hit_misses_without_keyword() -> None:
    episodes = [{"input": "unrelated", "output": "nothing here"}]
    assert episodic_recall_hit(episodes, ("priya",)) is False


def test_episodic_recall_hit_respects_depth_k() -> None:
    episodes = [
        {"input": "filler one", "output": "a"},
        {"input": "filler two", "output": "b"},
        {"input": "target priya", "output": "c"},
    ]
    assert episodic_recall_hit(episodes, ("priya",), k=2) is False
    assert episodic_recall_hit(episodes, ("priya",), k=3) is True
    assert episodic_recall_hit(episodes, ("priya",)) is True


def test_semantic_hit() -> None:
    memory = {"fact_1": "The user's sister is called Priya."}
    assert semantic_hit(memory, ("priya",)) is True
    assert semantic_hit({"fact_1": "nothing"}, ("priya",)) is False
    assert semantic_hit({}, ("priya",)) is False


def test_success_rate_and_mean() -> None:
    assert success_rate([True, True, False, True]) == pytest.approx(0.75)
    assert success_rate([]) == 0.0
    assert mean([1.0, 3.0]) == pytest.approx(2.0)
    assert mean([]) == 0.0


def test_markdown_table_structure() -> None:
    table = markdown_table(["A", "B"], [[1, 2], [3, 4]])
    lines = table.splitlines()
    assert lines[0] == "| A | B |"
    assert lines[1] == "| --- | --- |"
    assert lines[2] == "| 1 | 2 |"
    assert len(lines) == 4


# --------------------------------------------------------------------------- #
# Scenario integrity
# --------------------------------------------------------------------------- #

def test_scenarios_have_unique_ids() -> None:
    ids = [scenario.scenario_id for scenario in SCENARIOS]
    assert len(ids) == len(set(ids))


def test_scenario_delays_span_required_range() -> None:
    delays = sorted(scenario.delay_turns for scenario in SCENARIOS)
    assert delays[0] <= 5          # short-horizon recall
    assert delays[-1] >= 50        # long-horizon recall
    assert len(SCENARIOS) >= 10


def test_every_scenario_has_keywords_and_turns() -> None:
    for scenario in SCENARIOS:
        assert scenario.expected_keywords, scenario.scenario_id
        assert scenario.total_turns >= 3, scenario.scenario_id
        assert all(session for session in scenario.sessions)
        # The planted fact must actually exist somewhere in the dialogue.
        blob = " ".join(
            f"{turn.user} {turn.assistant}"
            for session in scenario.sessions
            for turn in session
        ).lower()
        assert any(kw.lower() in blob for kw in scenario.expected_keywords)


def test_filler_pool_avoids_target_keywords() -> None:
    from tests.eval.scenarios import FILLER

    filler_blob = " ".join(f"{u} {a}" for u, a in FILLER).lower()
    for scenario in SCENARIOS:
        for keyword in scenario.expected_keywords:
            assert keyword.lower() not in filler_blob, (
                f"Filler pool leaks keyword '{keyword}' "
                f"(needed by {scenario.scenario_id})"
            )


# --------------------------------------------------------------------------- #
# Runner smoke tests
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def ablation_results():
    runner = EvalRunner(embedding_dim=64, top_k=5)
    return runner.run_ablation()


def test_ablation_covers_all_configs(ablation_results) -> None:
    assert set(ablation_results) == set(ABLATION_CONFIGS)
    for results in ablation_results.values():
        assert len(results) == len(SCENARIOS)


def test_no_memory_config_never_retrieves(ablation_results) -> None:
    for result in ablation_results[CONFIG_NO_MEMORY]:
        assert result.episodic_hit is False
        assert result.context_hit is False


def test_full_config_recalls_short_horizon_fact(ablation_results) -> None:
    by_id = {r.scenario_id: r for r in ablation_results[CONFIG_FULL]}
    assert by_id["s01"].episodic_hit is True   # delay = 2 turns
    assert by_id["s02"].episodic_hit is True   # delay = 4 turns


def test_report_builds_with_tables() -> None:
    report = build_report(runner=EvalRunner(embedding_dim=64))
    assert "# ECHOME Memory Benchmark Report" in report
    assert "| Configuration |" in report
    assert "## Retrieval latency vs. store size" in report


def test_latency_probe_runs_on_tiny_store() -> None:
    rows = measure_latency_vs_store_size(sizes=(4,), repeats=1, embedding_dim=64)
    assert rows == [(4, rows[0][1])]
    assert rows[0][1] >= 0.0
