"""ECHOME persistent three-tier memory system (CoALA-style).

Tiers
-----
Episodic:
    Individual interaction events (input/output pairs) embedded and persisted
    as vectors in a local Qdrant collection. Retrieval combines cosine
    similarity with an exponential recency-decay weight so stale memories
    rank below fresh, equally relevant ones.

Semantic:
    Stable facts about the user ("prefers FastAPI", "deploys with Docker")
    produced by :meth:`MemoryManager.consolidate_to_semantic`, which clusters
    related episodes and summarises each cluster. Summarisation uses a local
    LLM (Ollama) when available and falls back to a deterministic extractive
    summariser otherwise.

Procedural:
    Recurring input->action n-gram patterns mined from the episodic stream by
    frequency via :meth:`MemoryManager.mine_procedural_patterns`. Patterns
    added manually through :meth:`MemoryManager.add_procedure` survive
    re-mining.

Degradation policy
------------------
* Qdrant is required for episodic storage (in-memory mode needs no external
  services; path/url modes persist across restarts).
* Embeddings default to ``sentence-transformers/all-MiniLM-L6-v2``; if the
  model cannot be loaded (offline machine, first-run download blocked), a
  deterministic hashing embedder keeps the system functional.
* Without Ollama, consolidation still produces facts via extraction.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

logger = logging.getLogger(__name__)

#: Default embedding model for the semantic-embedding backend.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_STOPWORDS = frozenset(
    "a an and are as at be but by for from has have i in is it its of on or "
    "that the this to was were will with you your me my we our they he she "
    "do does did not no yes so if then than too very can could should would".split()
)


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #

class EmbeddingBackend(Protocol):
    """Structural interface for text embedders."""

    dim: int

    def embed(self, text: str) -> List[float]:
        ...


class HashingEmbeddingBackend:
    """Deterministic feature-hashing embedder (offline fallback).

    Maps word unigrams and bigrams into a fixed-size vector using an
    MD5-based hash with signed buckets, then L2-normalises. Not semantically
    rich, but stable across processes and machines, dependency-free, and good
    enough to exercise retrieval logic in tests and offline demos.
    """

    def __init__(self, dim: int = 256, use_bigrams: bool = True):
        self.dim = dim
        self.use_bigrams = use_bigrams

    def _features(self, text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        features = list(tokens)
        if self.use_bigrams:
            features += [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        return features

    def embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        for feature in self._features(text):
            digest = int(hashlib.md5(feature.encode("utf-8")).hexdigest(), 16)
            index = digest % self.dim
            sign = 1.0 if (digest >> 64) & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(component * component for component in vector))
        if norm == 0.0:
            return vector
        return [component / norm for component in vector]


class SentenceTransformerBackend:
    """Embedder backed by ``sentence-transformers`` (lazy heavy import)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer  # lazy: heavy

        self._model = SentenceTransformer(model_name)
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            raise ValueError(f"Model '{model_name}' reports no embedding dimension.")
        self.dim = int(dimension)

    def embed(self, text: str) -> List[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return [float(component) for component in vector]


def create_embedding_backend(
    kind: str = "auto", model_name: str = DEFAULT_EMBEDDING_MODEL
) -> EmbeddingBackend:
    """Builds an embedding backend by name.

    Args:
        kind: ``"minilm"`` forces the transformer model (raises on failure),
            ``"hashing"`` forces the offline fallback, ``"auto"`` tries MiniLM
            first and falls back to hashing with a warning.
        model_name: Transformer model tag used by the MiniLM backend.
    """
    if kind == "hashing":
        return HashingEmbeddingBackend()
    if kind in {"minilm", "auto"}:
        try:
            return SentenceTransformerBackend(model_name)
        except Exception as exc:  # noqa: BLE001 - any load failure degrades
            if kind == "minilm":
                raise
            logger.warning(
                "sentence-transformers backend unavailable (%s); "
                "falling back to HashingEmbeddingBackend.",
                exc,
            )
            return HashingEmbeddingBackend()
    raise ValueError(f"Unknown embedding backend kind: {kind!r}")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _parse_timestamp(raw: Optional[str]) -> datetime:
    """Parses an ISO timestamp; naive values are assumed UTC."""
    if not raw:
        return datetime.now(timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        logger.warning("Unparseable timestamp %r; assuming now.", raw)
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length vectors (0.0 on zero norm)."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extractive_summary(episodes: Sequence[Dict[str, Any]], max_sentences: int = 2) -> str:
    """Deterministic extractive summary used when no LLM is available.

    Scores sentences by the frequency of their non-stopword terms within the
    cluster and returns the highest-scoring unique sentences.
    """
    sentences: List[str] = []
    for episode in episodes:
        blob = f"{episode.get('input', '')} {episode.get('output', '')}"
        sentences += [s.strip() for s in re.split(r"[.!?\n]+", blob) if s.strip()]

    frequencies: Dict[str, int] = {}
    tokenized: List[Tuple[str, List[str]]] = []
    for sentence in sentences:
        tokens = [
            t for t in re.findall(r"[a-z0-9]+", sentence.lower()) if t not in _STOPWORDS
        ]
        tokenized.append((sentence, tokens))
        for token in set(tokens):
            frequencies[token] = frequencies.get(token, 0) + 1

    def score(item: Tuple[str, List[str]]) -> float:
        _, tokens = item
        if not tokens:
            return 0.0
        return sum(frequencies[t] for t in tokens) / len(tokens)

    ranked = sorted(tokenized, key=score, reverse=True)
    picked: List[str] = []
    seen: set = set()
    for sentence, _ in ranked:
        key = sentence.lower()
        if key not in seen:
            seen.add(key)
            picked.append(sentence)
        if len(picked) >= max_sentences:
            break
    return " ".join(picked) if picked else "Recurring user interactions."


# --------------------------------------------------------------------------- #
# Memory manager
# --------------------------------------------------------------------------- #

class MemoryManager:
    """Persistent Episodic / Semantic / Procedural memory (CoALA-inspired).

    Args:
        collection_name: Qdrant collection holding episodic vectors.
        qdrant_mode: ``":memory:"`` (ephemeral, tests/dev), ``"path"``
            (embedded local persistence), or ``"url"`` (Qdrant server).
        qdrant_path: Storage directory for ``mode="path"``.
        qdrant_url: Server URL for ``mode="url"`` (e.g. docker-compose).
        embedding_backend: Explicit backend instance; overrides ``embedding_kind``.
        embedding_kind: ``"auto"`` | ``"minilm"`` | ``"hashing"``.
        llm: Optional :class:`~src.llm.LLMClient` used for consolidation
            summaries; extraction is used when absent or unreachable.
        top_k: Default number of episodes returned by retrieval.
        candidate_multiplier: Oversampling factor applied before re-ranking,
            so recency weighting sees more than ``top_k`` candidates.
        decay_half_life_days: Recency half-life; an episode ``h`` days old is
            weighted ``0.5 ** (h / half_life)``.
        similarity_threshold: Cosine threshold for consolidation clustering.
        storage_dir: Optional directory persisting semantic/procedural tiers
            as JSON files.
        retrieval_enabled: Disable to emulate a memory-less agent (ablations).
    """

    def __init__(
        self,
        collection_name: str = "echome_episodic",
        qdrant_mode: str = ":memory:",
        qdrant_path: Optional[Path | str] = None,
        qdrant_url: Optional[str] = None,
        embedding_backend: Optional[EmbeddingBackend] = None,
        embedding_kind: str = "auto",
        llm: Optional[Any] = None,
        top_k: int = 5,
        candidate_multiplier: int = 4,
        decay_half_life_days: float = 7.0,
        similarity_threshold: float = 0.5,
        storage_dir: Optional[Path | str] = None,
        retrieval_enabled: bool = True,
    ):
        if qdrant_mode not in {":memory:", "path", "url"}:
            raise ValueError(f"Unknown qdrant_mode: {qdrant_mode!r}")
        if qdrant_mode == "path" and qdrant_path is None:
            raise ValueError("qdrant_mode='path' requires qdrant_path.")
        if qdrant_mode == "url" and qdrant_url is None:
            raise ValueError("qdrant_mode='url' requires qdrant_url.")

        self.qdrant_mode = qdrant_mode
        self.qdrant_path = Path(qdrant_path) if qdrant_path else None
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.embedding: EmbeddingBackend = (
            embedding_backend
            if embedding_backend is not None
            else create_embedding_backend(embedding_kind)
        )
        self.llm = llm
        self.top_k = top_k
        self.candidate_multiplier = max(1, candidate_multiplier)
        self.decay_half_life_days = max(1e-6, decay_half_life_days)
        self.similarity_threshold = similarity_threshold
        self.retrieval_enabled = retrieval_enabled

        self.semantic_memory: Dict[str, Any] = {}
        self.procedural_memory: List[Dict[str, Any]] = []

        self._storage_dir = Path(storage_dir) if storage_dir else None
        if self._storage_dir:
            self._storage_dir.mkdir(parents=True, exist_ok=True)

        # Chronological mirror of stored episodes (payload + id). Kept in
        # process for clustering/mining; rebuilt from Qdrant on restart.
        self._episode_cache: List[Dict[str, Any]] = []

        self._init_qdrant()
        if self._storage_dir:
            self._load_persisted_tiers()

    # ------------------------------------------------------------------ #
    # Qdrant setup / teardown
    # ------------------------------------------------------------------ #

    def _init_qdrant(self) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError(
                "qdrant-client is required for MemoryManager. "
                "Install it with: pip install qdrant-client"
            ) from exc
        from qdrant_client import models as qmodels

        if self.qdrant_mode == ":memory:":
            self._client = QdrantClient(":memory:")
        elif self.qdrant_mode == "path":
            self._client = QdrantClient(path=str(self.qdrant_path))
        else:
            self._client = QdrantClient(url=self.qdrant_url)

        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.embedding.dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )
        self._qmodels = qmodels
        self._reload_episode_cache()

    def close(self) -> None:
        """Releases the underlying Qdrant client (important in path mode)."""
        try:
            self._client.close()
        except Exception:  # noqa: BLE001 - close is best-effort
            pass

    def _reload_episode_cache(self) -> None:
        points, _offset = self._client.scroll(
            collection_name=self.collection_name,
            limit=10_000,
            with_payload=True,
        )
        cache = [dict(point.payload or {}) for point in points]
        cache.sort(key=lambda ep: ep.get("timestamp") or "")
        self._episode_cache = cache

    # ------------------------------------------------------------------ #
    # Persistence of semantic / procedural tiers
    # ------------------------------------------------------------------ #

    def _load_persisted_tiers(self) -> None:
        assert self._storage_dir is not None
        semantic_path = self._storage_dir / "semantic_memory.json"
        procedural_path = self._storage_dir / "procedural_memory.json"
        if semantic_path.exists():
            self.semantic_memory = json.loads(semantic_path.read_text("utf-8"))
        if procedural_path.exists():
            self.procedural_memory = json.loads(procedural_path.read_text("utf-8"))

    def _persist_tiers(self) -> None:
        if self._storage_dir is None:
            return
        assert self._storage_dir is not None
        (self._storage_dir / "semantic_memory.json").write_text(
            json.dumps(self.semantic_memory, indent=2), encoding="utf-8"
        )
        (self._storage_dir / "procedural_memory.json").write_text(
            json.dumps(self.procedural_memory, indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------------ #
    # Episodic tier
    # ------------------------------------------------------------------ #

    @staticmethod
    def _episode_text(user_input: str, agent_output: str) -> str:
        return f"input: {user_input}\noutput: {agent_output}"

    def store_episode(
        self,
        user_input: str,
        agent_output: str,
        metadata: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> str:
        """Embeds and persists one interaction event.

        Args:
            user_input: What the user said.
            agent_output: What the assistant replied / produced.
            metadata: Free-form annotations (intent, category, ...).
            session_id: Groups episodes belonging to one conversation session.
            timestamp: ISO override (tests/backfills); defaults to now (UTC).

        Returns:
            The Qdrant point id for the stored episode.
        """
        point_id = str(uuid.uuid4())
        iso_ts = timestamp or datetime.now(timezone.utc).isoformat()
        payload = {
            "input": user_input,
            "output": agent_output,
            "timestamp": iso_ts,
            "metadata": dict(metadata or {}),
            "session_id": session_id,
        }
        vector = self.embedding.embed(self._episode_text(user_input, agent_output))
        self._client.upsert(
            collection_name=self.collection_name,
            points=[
                self._qmodels.PointStruct(id=point_id, vector=vector, payload=payload)
            ],
        )
        self._episode_cache.append(payload)
        self._episode_cache.sort(key=lambda ep: ep.get("timestamp") or "")
        logger.info("Stored episodic memory %s: %.50s...", point_id, user_input)
        return point_id

    def count_episodes(self) -> int:
        """Number of episodic memories currently stored."""
        return len(self._episode_cache)

    def _recency_weight(self, timestamp: datetime, now: datetime) -> float:
        age_days = max(0.0, (now - timestamp).total_seconds()) / 86_400.0
        return 0.5 ** (age_days / self.decay_half_life_days)

    def retrieve_relevant(
        self, query: str, top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """Retrieves context relevant to ``query`` from all three tiers.

        Episodic hits are scored ``cosine_similarity * recency_weight`` and
        ranked by that combined score.

        Returns:
            Dict with keys ``episodic`` (list of payload dicts enriched with
            ``similarity``, ``recency_weight``, ``score``), ``semantic``
            (dict of facts), and ``procedural`` (list of patterns).
        """
        result: Dict[str, Any] = {
            "episodic": [],
            "semantic": dict(self.semantic_memory),
            "procedural": list(self.procedural_memory),
        }
        if not self.retrieval_enabled or not self._episode_cache:
            return result

        k = top_k or self.top_k
        limit = min(len(self._episode_cache), k * self.candidate_multiplier)
        query_vector = self.embedding.embed(query)
        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
        )

        now = datetime.now(timezone.utc)
        scored: List[Dict[str, Any]] = []
        for hit in response.points:
            payload = dict(hit.payload or {})
            similarity = float(hit.score)
            recency = self._recency_weight(_parse_timestamp(payload.get("timestamp")), now)
            scored.append(
                {
                    **payload,
                    "similarity": similarity,
                    "recency_weight": recency,
                    "score": similarity * recency,
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        result["episodic"] = scored[:k]
        return result

    # ------------------------------------------------------------------ #
    # Semantic tier
    # ------------------------------------------------------------------ #

    def update_semantic(self, key: str, value: Any) -> None:
        """Stores/updates a stable fact and persists the tier."""
        self.semantic_memory[key] = value
        self._persist_tiers()
        logger.info("Updated semantic memory: %s", key)

    def consolidate_to_semantic(
        self,
        cluster_size: int = 8,
        min_cluster_size: int = 3,
        similarity_threshold: Optional[float] = None,
    ) -> List[str]:
        """Clusters recent episodes and summarises each cluster into facts.

        Greedy online clustering: each episode joins the first cluster whose
        running centroid is within ``similarity_threshold`` cosine distance,
        otherwise seeds a new cluster. Clusters smaller than
        ``min_cluster_size`` are discarded (singletons are not knowledge).

        Returns:
            The list of fact strings that were added to semantic memory.
        """
        threshold = (
            self.similarity_threshold
            if similarity_threshold is None
            else similarity_threshold
        )
        window = max(cluster_size * 3, cluster_size)
        candidates = self._episode_cache[-window:]

        clusters: List[Dict[str, Any]] = []
        for episode in candidates:
            vector = self.embedding.embed(
                self._episode_text(episode["input"], episode["output"])
            )
            for cluster in clusters:
                if _cosine(vector, cluster["centroid"]) >= threshold:
                    cluster["members"].append(episode)
                    cluster["vectors"].append(vector)
                    dim = len(cluster["centroid"])
                    count = len(cluster["vectors"])
                    cluster["centroid"] = [
                        sum(v[i] for v in cluster["vectors"]) / count
                        for i in range(dim)
                    ]
                    break
            else:
                clusters.append(
                    {"members": [episode], "vectors": [vector], "centroid": list(vector)}
                )

        facts: List[str] = []
        for cluster in clusters:
            members = cluster["members"]
            if len(members) < min_cluster_size:
                continue
            fact = self._summarize_cluster(members)
            if not fact:
                continue
            key = f"fact_{hashlib.sha1(fact.encode('utf-8')).hexdigest()[:12]}"
            self.update_semantic(key, fact)
            facts.append(fact)
        if facts:
            logger.info("Consolidated %d cluster(s) into semantic facts.", len(facts))
        return facts

    def _summarize_cluster(self, members: Sequence[Dict[str, Any]]) -> str:
        """Summarises a cluster via LLM, falling back to extraction."""
        if self.llm is not None:
            excerpts = "\n".join(
                f"- user: {m.get('input', '')}\n  assistant: {m.get('output', '')}"
                for m in members
            )
            prompt = (
                "Summarise these related interaction excerpts from a long-running "
                "assistant into at most two short semantic facts about the user.\n"
                "Reply with only the facts, one per line, no numbering.\n\n"
                f"{excerpts}"
            )
            try:
                reply = self.llm.generate(prompt, temperature=0.2)
                lines = [line.strip("-• ").strip() for line in reply.splitlines()]
                facts = [line for line in lines if line]
                if facts:
                    return facts[0]
            except Exception as exc:  # noqa: BLE001 - LLM is optional
                logger.warning("LLM consolidation failed (%s); using extraction.", exc)
        return _extractive_summary(members)

    # ------------------------------------------------------------------ #
    # Procedural tier
    # ------------------------------------------------------------------ #

    def add_procedure(self, pattern: str) -> None:
        """Adds a manually-authored decision pattern (survives re-mining)."""
        self.procedural_memory.append({"pattern": pattern, "manual": True})
        self._persist_tiers()
        logger.info("Added manual procedural pattern: %s", pattern)

    def mine_procedural_patterns(
        self,
        min_support: int = 2,
        max_pattern_length: int = 3,
    ) -> List[Dict[str, Any]]:
        """Mines recurring action n-grams from the episodic stream.

        Each episode contributes one symbol: its ``metadata.intent`` if
        present, else ``metadata.category``, else ``"unknown"``. N-grams
        (length 2..``max_pattern_length``) occurring at least
        ``min_support`` times become procedural patterns. Previously mined
        patterns are replaced; manual ones are preserved.

        Returns:
            The freshly mined patterns, sorted by descending support.
        """

        def symbol_for(episode: Dict[str, Any]) -> str:
            meta = episode.get("metadata") or {}
            return str(meta.get("intent") or meta.get("category") or "unknown")

        symbols = [symbol_for(ep) for ep in self._episode_cache]

        counts: Dict[Tuple[str, ...], int] = {}
        for length in range(2, max_pattern_length + 1):
            for start in range(len(symbols) - length + 1):
                gram = tuple(symbols[start : start + length])
                counts[gram] = counts.get(gram, 0) + 1

        mined = [
            {"pattern": list(gram), "support": support}
            for gram, support in counts.items()
            if support >= min_support
        ]
        mined.sort(key=lambda item: (-item["support"], len(item["pattern"]), item["pattern"]))

        manual = [entry for entry in self.procedural_memory if entry.get("manual")]
        self.procedural_memory = manual + mined
        self._persist_tiers()
        logger.info("Mined %d procedural pattern(s).", len(mined))
        return mined


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    manager = MemoryManager(embedding_kind="hashing")
    manager.update_semantic("tech_preference", "FastAPI")
    manager.store_episode("How do I deploy this?", "Use Docker Compose.", {"category": "tech"})
    manager.store_episode("What CI should I use?", "GitHub Actions works well.", {"category": "tech"})
    manager.store_episode("Deploy again?", "Docker Compose, same flow.", {"category": "tech"})
    print(manager.consolidate_to_semantic(min_cluster_size=2))
    print(manager.mine_procedural_patterns())
    print(json.dumps(manager.retrieve_relevant("deployment"), indent=2))
