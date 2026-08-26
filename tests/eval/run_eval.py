"""CLI entry point for the ECHOME memory benchmark.

Run from the repository root:

    python -m tests.eval.run_eval

Writes ``results/eval_report.md`` (git-ignored) and prints the report.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tests.eval.runner import build_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the ECHOME memory benchmark.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of episodes retrieved per probe (default: 5).",
    )
    parser.add_argument(
        "--output",
        default="results/eval_report.md",
        help="Path of the markdown report to write.",
    )
    args = parser.parse_args(argv)

    report = build_report(top_k=args.top_k)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")

    print(report)
    print(f"\nReport written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
