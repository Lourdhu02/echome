# 3. Phased plan

## Phase 0 — Credibility fixes (~1–2 days) — ✅ DONE (`fix/credibility-pass`)
1. Remove the unverified metrics from README (90% recall / 85% match / <500ms) or relabel them explicitly as *targets*, not measured results.
2. Sandbox `BashAgent`: allowlist of safe commands, or run in a locked-down subprocess environment. Never raw `shell=True` on arbitrary strings.
3. Add a status table to the README (implemented vs. planned) — this makes the repo look *more* credible, not less.

## Phase 1 — Build real memory (~1–2 weeks) — this is the paper's core — ✅ DONE (`feat/real-memory`)
1. Replace `MemoryManager`'s in-memory lists with real Qdrant-backed storage + a real embedding model (e.g. `sentence-transformers/all-MiniLM-L6-v2`) for episodic memory.
2. Implement actual vector similarity retrieval, replacing `[-5:]`.
3. Build a consolidation job: periodically cluster/summarize episodic memories into semantic facts (this is the part of "CoALA" that doesn't exist yet).
4. Define procedural memory concretely: extract recurring decision/tool-use patterns (e.g. cluster repeated action sequences) instead of an unstructured append-only list.
5. Add a recency/decay weighting policy to retrieval — this is what differentiates it from naive RAG and gives you something to ablate later.

## Phase 2 — Make the orchestrator real (~3–5 days) — ✅ DONE (`feat/real-orchestrator`)
1. Replace keyword-based intent classification with a real local LLM call (e.g. via Ollama — consistent with your "100% local" positioning).
2. Wire `TechAgent` (and any new agents) to actually call the LLM with retrieved memory context instead of returning a template string.

## Phase 3 — Evaluation harness (~1–2 weeks) — this is what makes it a paper, not a demo — ✅ DONE (`feat/eval-harness`)
1. Build a benchmark: scripted multi-session conversations where the correct response requires recalling something N turns/sessions earlier.
2. Metrics: recall@k on episodic retrieval, task success rate, latency vs. memory-store size.
3. **Ablation table: full 3-tier memory vs. episodic-only vs. no-memory.** This single table is the most important artifact for both the paper and interviews — it's the evidence that the architecture actually matters.

## Phase 4 — Paper writing (~1–2 weeks) — ⬜ NOT STARTED
Sections: Motivation → Related work → Architecture → Consolidation policy → Evaluation harness & ablations → Limitations → open-source release positioning.

---

> **Status note (2026-08-26):** Phases 0–3 are implemented on stacked branches
> and pushed. Tests have not been executed yet — run `pytest -v` before
> merging anything.
