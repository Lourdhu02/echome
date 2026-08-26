# 1. Honest audit

Repo: github.com/Lourdhu02/echome
Generated from an actual clone + read of the code (not the README) on 2026-08-25.

---

| Component | Claimed (README) | Actual (code) |
|---|---|---|
| Mind (CAT/IRT) | Fisher-info CAT, MAP estimation, GRM | **Real.** `cat_engine.py` is rigorous, correct, has unit tests. 80-item bank. Standard psychometrics — solid engineering, not novel research. |
| Voice | Local Whisper ASR + XTTSv2 cloning | **Real but thin.** Correct wrapper around existing pretrained models. No novel contribution. |
| Action (orchestrator) | LangGraph intent routing | **Stub.** `_classify_intent` is keyword matching (`if "run"/"ls"/"pwd" in message`), not the "lightweight LLM call" the code comment says it should be. |
| Action (agents) | Specialist bash/tech agents | **Stub + security issue.** `TechAgent.analyze_architecture()` returns a hardcoded f-string, no LLM call. `BashAgent.execute_command()` runs `subprocess.run(command, shell=True)` on raw input with zero allowlist/sandboxing — real risk on a public repo, independent of the paper question. |
| Memory (CoALA, 3-tier) | Persistent episodic/semantic/procedural memory in Qdrant | **Stub.** In-memory Python lists, wiped on restart. `retrieve_relevant()` is literally `episodic_memory[-5:]`. `qdrant-client` is in `requirements.txt` but never imported anywhere. No embeddings, no vector search, no consolidation, no procedural-pattern extraction logic. |
| Performance numbers | 90%+ memory recall, 85%+ personality match, <500ms latency | **Unverified.** No eval code anywhere in the repo computes any of these. |

**Bottom line:** the memory/agent layer — which is the part worth publishing on — is the least-built part of the repo. The CAT engine is the most complete part, but it's not the research contribution; it should become a supporting subsystem.

---

> **Status note (2026-08-26):** every gap identified above has since been
> addressed across the `fix/credibility-pass`, `feat/real-memory`,
> `feat/real-orchestrator`, and `feat/eval-harness` branches. This file is
> preserved as the original audit record.
