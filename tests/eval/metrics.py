"""Metrics for the ECHOME memory benchmark.

All metrics operate on plain Python structures so they can be unit-tested
without Qdrant, embeddings, or an LLM.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence


def episodic_recall_hit(
    episodes: Sequence[Dict[str, Any]],
    keywords: Sequence[str],
    k: int | None = None,
) -> bool:
    """True if any of the top-``k`` retrieved episodes contains a keyword.

    Args:
        episodes: Retrieved episodic payloads (best first), each with
            ``input``/``output`` fields.
        keywords: Distinctive substrings identifying the target fact.
        k: Depth limit; ``None`` means all provided episodes.
    """
    window = episodes if k is None else episodes[:k]
    for episode in window:
        blob = f"{episode.get('input', '')} {episode.get('output', '')}".lower()
        if any(keyword.lower() in blob for keyword in keywords):
            return True
    return False


def semantic_hit(semantic_memory: Dict[str, Any], keywords: Sequence[str]) -> bool:
    """True if any stored semantic fact contains a target keyword."""
    for value in semantic_memory.values():
        text = str(value).lower()
        if any(keyword.lower() in text for keyword in keywords):
            return True
    return False


def success_rate(flags: Iterable[bool]) -> float:
    """Fraction of True flags; 0.0 for an empty sequence."""
    flags = list(flags)
    if not flags:
        return 0.0
    return sum(1.0 for flag in flags if flag) / len(flags)


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean; 0.0 for an empty sequence."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Renders a GitHub-flavoured markdown table.

    The output is suitable for direct inclusion in a paper's results
    section or a README.
    """
    header_line = "| " + " | ".join(str(h) for h in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([header_line, separator, *body])


__all__ = [
    "episodic_recall_hit",
    "markdown_table",
    "mean",
    "semantic_hit",
    "success_rate",
]
