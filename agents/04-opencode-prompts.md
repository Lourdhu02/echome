# 4. opencode prompts — run in order

> Note: `.opencode/agent/developer.md` in the repo is configured to commit and
> push straight to `main`. For this work, tell it explicitly to use a branch —
> add that instruction to whichever prompt you run first if you want a safety net.

## Prompt 1 — Phase 0 (credibility fixes) — ✅ EXECUTED

```
Work on a new branch `fix/credibility-pass`, do not push to main.

In this repo:
1. In README.md, remove or clearly relabel the "Performance Targets" section
   (Inference Latency, Personality Match, Memory Recall) as unverified TARGETS,
   not measured results, since no eval code currently computes them.
2. In src/agents/specialist_agents.py, replace BashAgent.execute_command's
   raw `subprocess.run(command, shell=True, ...)` with a safe version that
   only allows a fixed allowlist of commands (ls, pwd, cat with restricted
   paths, grep) and rejects anything else with a clear error. No shell=True
   on arbitrary strings.
3. Add a "Implementation Status" table to README.md distinguishing which
   components are fully implemented vs. stubbed/planned, based on an honest
   read of src/memory_manager.py, src/orchestrator.py, and
   src/agents/specialist_agents.py.

Open a PR when done, do not merge.
```

## Prompt 2 — Phase 1 (real memory system) — ✅ EXECUTED

```
Work on branch `feat/real-memory`, based on fix/credibility-pass.

Replace src/memory_manager.py's in-memory implementation with a real one:
1. Add sentence-transformers to requirements.txt. Use it to embed episodic
   memory entries.
2. Use the existing qdrant-client dependency to persist episodic memory
   vectors in a local Qdrant instance (add qdrant to docker-compose.yml
   if not already there).
3. Replace retrieve_relevant()'s `episodic_memory[-5:]` with real cosine
   similarity search against the Qdrant collection, top-k configurable.
4. Add a consolidate_to_semantic() method: given a cluster of episodic
   memories (simple recency+similarity clustering is fine to start), use
   an LLM call to summarize them into a semantic fact and store it in
   semantic_memory.
5. Add a mine_procedural_patterns() method: identify recurring
   input->action sequences from episodic memory (start with simple
   frequency-based pattern detection) and store as procedural memory,
   replacing the current unstructured append-only list.
6. Add a recency-decay weight to retrieval scoring so older, less-relevant
   memories rank lower.
7. Write unit tests for all of the above, following the style already
   used in tests/test_cat_engine.py.

Open a PR when done, do not merge.
```

## Prompt 3 — Phase 2 (real orchestrator) — ✅ EXECUTED

```
Work on branch `feat/real-orchestrator`, based on feat/real-memory.

1. In src/orchestrator.py, replace the keyword-based _classify_intent
   with a real local LLM call (assume Ollama is available at
   localhost:11434, use a small model like llama3.2:3b or similar) that
   classifies intent and selects the next agent.
2. In src/agents/specialist_agents.py, wire TechAgent.analyze_architecture
   to actually call the local LLM with the provided context plus relevant
   memories retrieved from MemoryManager, instead of returning a static
   string.
3. Update tests accordingly.

Open a PR when done, do not merge.
```

## Prompt 4 — Phase 3 (evaluation harness) — ✅ EXECUTED

```
Work on branch `feat/eval-harness`.

Build a benchmark suite in a new tests/eval/ directory:
1. Create 10-15 scripted multi-session conversation scenarios where a
   correct response requires recalling a fact mentioned N turns/sessions
   earlier (vary N from 2 to 50+ turns).
2. Implement a runner that executes each scenario against three agent
   configurations: (a) full 3-tier memory, (b) episodic-only memory,
   (c) no memory.
3. Compute and report: recall@k for episodic retrieval, task success rate
   per configuration, and latency vs. memory-store size as the store grows.
4. Output results as a markdown table suitable for direct inclusion in a
   paper's results section.

Open a PR when done, do not merge.
```
