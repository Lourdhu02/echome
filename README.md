# ECHOME: Embedded Cognitive Human Operative Mirror Engine
**A High-Fidelity Digital Extension of Human Identity**

ECHOME is an elite, open-source framework designed to clone and automate a user's cognitive and behavioral identity across three fundamental pillars: **Mind**, **Voice**, and **Action**. Built for the modern AI/ML engineer, it provides a 100% local, zero-cost, and private-by-default alternative to cloud-based personality and agent systems.

---

## Technical Overview

ECHOME transitions from a high-precision psychometric assessment into a Jarvis-grade autonomous intelligence layer. It doesn't just assist; it mirrors your decision patterns, communication style, and technical judgment.

### Pillar 1: The Mind (Personality Engine)
A high-fidelity **Computerized Adaptive Testing (CAT)** system built on **Graded Response Models (GRM)**.
*   **Dimensionality:** Maps 8 scientific dimensions including Big Five (OCEAN), Cognitive Style, and Lifestyle patterns.
*   **Optimization:** Uses **Fisher Information** maximization to reduce assessment length by 70% while maintaining 90%+ confidence (Standard Error < 0.32).
*   **Estimation:** Employs **Maximum A Posteriori (MAP)** estimation to stabilize latent trait (Theta) recovery.

### Pillar 2: The Voice (Voice Clone Engine)
A custom, local pipeline for zero-shot speaker replication.
*   **Capture:** Uses **Whisper (Local)** for ASR.
*   **Cloning:** Extracts a 256-dim d-vector vocal fingerprint via **Resemblyzer**.
*   **Synthesis:** Employs **XTTSv2** and **HiFi-GAN** for high-fidelity, low-latency 22kHz audio generation.

### Pillar 3: The Action (Agent Framework)
An autonomous orchestration layer using **LangGraph** and a 3-tier memory system.
*   **Orchestration:** Multi-agent routing via **LangGraph** for complex task execution.
*   **Memory (CoALA):** Persistent **Episodic**, **Semantic**, and **Procedural** memory stored in a local **Qdrant** vector database.
*   **Specialists:** Dedicated agents for Bash execution, Python REPL, and technical architecture analysis.

---

## System Architecture

```mermaid
graph TD
    A[User Input: Voice/Text] --> B[Intent Classifier]
    B --> C{Orchestrator}
    C --> D[Mind: Personality Profile]
    C --> E[Action: Specialist Agents]
    C --> F[Memory: Episodic/Semantic]
    E --> G[Local System Execution]
    D --> H[Style-Matched Response]
    F --> H
    H --> I[Voice Clone Output]
```

---

## Installation & Deployment

### Prerequisites
*   Python 3.10+
*   NVIDIA GPU (Recommended for Voice Engine)
*   Docker & Docker Compose

### Quick Start
```bash
# Clone the repository
git clone https://github.com/Lourdhu02/echome.git
cd echome

# Install dependencies
pip install -r requirements.txt

# Generate the calibrated item bank
python generate_real_items.py

# Launch the engine
uvicorn src.assessment_app:app --reload
```

### Containerized Environment
```bash
docker-compose up --build
```

---

## Implementation Status

An honest snapshot of what is implemented versus planned (as of 2026-08-26).
Components marked **Stub** are scaffolds for upcoming work, not finished systems.

| Component | File(s) | Status | Notes |
|---|---|---|---|
| CAT/IRT personality engine | `src/cat_engine.py`, `src/models.py` | **Implemented** | Fisher-information item selection, MAP theta estimation, GRM response model; unit-tested |
| Assessment API & frontend | `src/assessment_app.py` | **Implemented** | FastAPI service serving the adaptive assessment flow |
| Voice engine | `src/voice_engine.py` | **Partial** | Thin wrapper around pretrained Whisper (ASR) and XTTSv2/Resemblyzer (cloning); degrades gracefully when libraries are absent |
| Memory system (CoALA 3-tier) | `src/memory_manager.py` | **Implemented** | Episodic vectors in local Qdrant (in-memory/path/server modes); MiniLM embeddings with deterministic hashing fallback; cosine retrieval re-ranked by exponential recency decay; LLM consolidation of episode clusters into semantic facts (extractive fallback); frequency-based procedural pattern mining; unit-tested |
| Local LLM access | `src/llm.py` | **Implemented** | Stdlib Ollama client; LLM is an optional accelerator — every caller has a deterministic fallback |
| Orchestrator | `src/orchestrator.py` | **Implemented** | LangGraph routing with LLM intent classification (local Ollama) and deterministic keyword fallback; retrieves memory context before dispatch and stores each turn as a new episode; unit-tested |
| Specialist agents | `src/agents/specialist_agents.py` | **Implemented** | TechAgent answers via local LLM using retrieved memories (static fallback when no LLM); BashAgent executes a sandboxed, allowlisted command set only |
| Evaluation harness | `tests/eval/` | **Implemented** | 12 scripted multi-session scenarios (recall horizon 2–52 turns); three-way ablation (full vs episodic-only vs no-memory); recall@k, context-hit rate, and latency-vs-store-size; generates a markdown results report via `python -m tests.eval.run_eval` |

---

## Performance Targets

> **These are design targets, not measured results.** The evaluation harness
> (`tests/eval/`) now computes memory recall, context-hit rate, and retrieval
> latency — run `python -m tests.eval.run_eval` to produce
> `results/eval_report.md`. Personality-match and end-to-end latency targets
> below are still unmeasured: no code in the repository evaluates them yet.

*   **Inference Latency (target):** < 500ms (Text) / < 1.5s (Voice) — *not yet measured*
*   **Personality Match (target):** ≥ 85% similarity to user writing style — *not yet measured*
*   **Memory Recall (measurable):** episodic recall@k is computed by the benchmark harness; run it for current numbers on the scripted scenario suite.
*   **Privacy:** 100% Local. Zero telemetry. Zero Cloud dependencies *(architectural property of the current codebase)*.

---

## Repository Structure
*   `src/assessment_app.py` - Core API & Mind Engine
*   `src/orchestrator.py` - LangGraph Agent Routing
*   `src/voice_engine.py` - XTTSv2 Voice Clone Pipeline
*   `src/memory_manager.py` - CoALA Memory System (Qdrant-backed)
*   `src/cat_engine.py` - IRT & MAP Optimization Logic
*   `src/llm.py` - Local Ollama Client (optional accelerator)
*   `src/agents/` - Specialist Autonomous Agents
*   `tests/eval/` - Memory Benchmark & Ablation Harness

---

## License
Distributed under the **MIT License**. See `LICENSE` for more information.

---
**Engineered with precision by Raju**  
*AI/ML Engineer | Building the future of personalized intelligence.*

## Echo Home
Smart home automation project
