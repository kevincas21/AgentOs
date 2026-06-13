"""
AgentOS — memory/vector_store.py  (v3)
Vector memory with REAL embeddings — three tiers:

  Tier 1 (best):  OpenAI text-embedding-3-small  → 1536 dims, real semantics
  Tier 2 (good):  Voyage AI voyage-3-lite         → 512 dims, Anthropic-friendly
  Tier 3 (fallback): SHA-256 hash pseudo-embedding → works offline, no API needed

The store auto-selects the best available tier at startup and logs which one it's using.
ChromaDB persists all collections to disk across sessions.

Usage (from any agent):
    await self.remember_semantic("user prefers typed Python code")
    results = await self.recall_semantic("coding style preferences", n=3)
"""

import os
import hashlib
import logging
import struct
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

VECTOR_DIR = Path(".agentos/vectors")

# Embedding dimensions per provider
DIMS = {
    "openai":   1536,
    "voyage":   512,
    "hash":     384,
}


class EmbeddingProvider:
    """Auto-selects and caches the best available embedding provider."""

    def __init__(self, openai_api_key: Optional[str] = None, voyage_api_key: Optional[str] = None):
        self.openai_key  = openai_api_key  or os.getenv("OPENAI_API_KEY")
        self.voyage_key  = voyage_api_key  or os.getenv("VOYAGE_API_KEY")
        self._provider   = None  # set on first call
        self._dims       = None

    async def embed(self, text: str) -> list[float]:
        if self._provider is None:
            await self._detect_provider()
        if self._provider == "openai":
            return await self._openai(text)
        if self._provider == "voyage":
            return await self._voyage(text)
        return self._hash(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch embed — more efficient when storing many docs at once."""
        if self._provider is None:
            await self._detect_provider()
        if self._provider == "openai":
            return await self._openai_batch(texts)
        # Fallback: embed one by one
        return [await self.embed(t) for t in texts]

    async def _detect_provider(self):
        """Try providers in order, pick the first that works."""
        if self.openai_key:
            try:
                await self._openai("test")
                self._provider = "openai"
                self._dims = DIMS["openai"]
                logger.info("[Embeddings] ✓ Using OpenAI text-embedding-3-small (1536 dims)")
                return
            except Exception as e:
                logger.warning(f"[Embeddings] OpenAI failed: {e}")

        if self.voyage_key:
            try:
                await self._voyage("test")
                self._provider = "voyage"
                self._dims = DIMS["voyage"]
                logger.info("[Embeddings] ✓ Using Voyage AI voyage-3-lite (512 dims)")
                return
            except Exception as e:
                logger.warning(f"[Embeddings] Voyage failed: {e}")

        self._provider = "hash"
        self._dims = DIMS["hash"]
        logger.warning(
            "[Embeddings] ⚠ No API keys found — using hash pseudo-embeddings (384 dims).\n"
            "  Set OPENAI_API_KEY for real semantic search.\n"
            "  Set VOYAGE_API_KEY for Anthropic-compatible embeddings."
        )

    # ── OpenAI ────────────────────────────────────────────────────────────
    async def _openai(self, text: str) -> list[float]:
        import aiohttp
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json",
        }
        body = {"model": "text-embedding-3-small", "input": text}
        async with aiohttp.ClientSession() as s:
            async with s.post(
                "https://api.openai.com/v1/embeddings",
                headers=headers, json=body, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return data["data"][0]["embedding"]

    async def _openai_batch(self, texts: list[str]) -> list[list[float]]:
        import aiohttp
        headers = {
            "Authorization": f"Bearer {self.openai_key}",
            "Content-Type": "application/json",
        }
        body = {"model": "text-embedding-3-small", "input": texts}
        async with aiohttp.ClientSession() as s:
            async with s.post(
                "https://api.openai.com/v1/embeddings",
                headers=headers, json=body, timeout=aiohttp.ClientTimeout(total=30)
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]

    # ── Voyage AI ─────────────────────────────────────────────────────────
    async def _voyage(self, text: str) -> list[float]:
        import aiohttp
        headers = {
            "Authorization": f"Bearer {self.voyage_key}",
            "Content-Type": "application/json",
        }
        body = {"model": "voyage-3-lite", "input": [text]}
        async with aiohttp.ClientSession() as s:
            async with s.post(
                "https://api.voyageai.com/v1/embeddings",
                headers=headers, json=body, timeout=aiohttp.ClientTimeout(total=15)
            ) as resp:
                resp.raise_for_status()
                data = await resp.json()
                return data["data"][0]["embedding"]

    # ── Hash fallback ─────────────────────────────────────────────────────
    def _hash(self, text: str, dims: int = 384) -> list[float]:
        """
        Deterministic pseudo-embedding. Consistent across runs.
        NOT semantically meaningful — "cat" and "feline" get different vectors.
        But it works offline and allows basic exact-match retrieval.
        """
        result = []
        seed = text.lower().strip()
        for i in range(dims):
            h = hashlib.sha256(f"{seed}:{i}".encode()).digest()
            val = struct.unpack("f", h[:4])[0]
            result.append(max(-1.0, min(1.0, val)))
        norm = (sum(v * v for v in result) ** 0.5) or 1.0
        return [v / norm for v in result]

    @property
    def provider_name(self) -> str:
        return self._provider or "unknown"

    @property
    def dims(self) -> int:
        return self._dims or DIMS["hash"]


class VectorStore:
    """
    Persistent semantic memory for all agents.
    Each agent gets its own isolated ChromaDB collection.

    Key methods:
        await store.store("dev_agent", "user prefers typed Python")
        results = await store.search("dev_agent", "coding style", n_results=5)
        context = await store.search_text("dev_agent", "coding style")  # formatted for LLM
    """

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        openai_api_key: Optional[str] = None,
        voyage_api_key: Optional[str] = None,
    ):
        self.persist_dir = (persist_dir or VECTOR_DIR).resolve()
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._embedder = EmbeddingProvider(openai_api_key, voyage_api_key)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collections: dict[str, chromadb.Collection] = {}
        logger.info(f"[VectorStore] Initialized at {self.persist_dir}")

    # ── Collections ───────────────────────────────────────────────────────
    def _col(self, agent_name: str) -> chromadb.Collection:
        safe = agent_name.replace("-", "_").replace("/", "_")
        if safe not in self._collections:
            self._collections[safe] = self._client.get_or_create_collection(
                name=safe,
                metadata={"agent": agent_name, "hnsw:space": "cosine"},
            )
        return self._collections[safe]

    # ── Store ─────────────────────────────────────────────────────────────
    async def store(
        self,
        agent_name: str,
        text: str,
        metadata: Optional[dict] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        if not text.strip():
            return ""
        doc_id = doc_id or self._make_id(text)
        embedding = await self._embedder.embed(text)
        meta = {
            "agent": agent_name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": self._embedder.provider_name,
            **(metadata or {}),
        }
        self._col(agent_name).upsert(
            ids=[doc_id], embeddings=[embedding],
            documents=[text], metadatas=[meta],
        )
        logger.debug(f"[VectorStore] {agent_name}: stored '{text[:60]}'")
        return doc_id

    async def store_batch(
        self,
        agent_name: str,
        texts: list[str],
        metadata: Optional[dict] = None,
    ) -> list[str]:
        """Store multiple texts efficiently using batch embedding."""
        if not texts:
            return []
        embeddings = await self._embedder.embed_batch(texts)
        ids, metas = [], []
        for text in texts:
            ids.append(self._make_id(text))
            metas.append({
                "agent": agent_name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "provider": self._embedder.provider_name,
                **(metadata or {}),
            })
        self._col(agent_name).upsert(
            ids=ids, embeddings=embeddings,
            documents=texts, metadatas=metas,
        )
        logger.debug(f"[VectorStore] {agent_name}: batch stored {len(texts)} docs")
        return ids

    # ── Search ────────────────────────────────────────────────────────────
    async def search(
        self,
        agent_name: str,
        query: str,
        n_results: int = 5,
        min_score: float = 0.3,
        filter_metadata: Optional[dict] = None,
    ) -> list[dict]:
        """
        Semantic search. Returns [{text, score, metadata}] sorted by relevance.
        min_score filters out irrelevant results (0.0 = no filter, 1.0 = exact match only).
        """
        col = self._col(agent_name)
        count = col.count()
        if count == 0:
            return []

        n = min(n_results, count)
        embedding = await self._embedder.embed(query)

        kwargs = dict(
            query_embeddings=[embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        if filter_metadata:
            kwargs["where"] = filter_metadata

        try:
            results = col.query(**kwargs)
        except Exception as e:
            logger.warning(f"[VectorStore] Query error: {e}")
            return []

        docs  = results.get("documents",  [[]])[0]
        dists = results.get("distances",  [[]])[0]
        metas = results.get("metadatas",  [[]])[0]

        output = []
        for doc, dist, meta in zip(docs, dists, metas):
            # ChromaDB cosine distance: 0=identical, 2=opposite
            score = max(0.0, 1.0 - (dist / 2.0))
            if score >= min_score:
                output.append({"text": doc, "score": round(score, 3), "metadata": meta})

        return sorted(output, key=lambda x: x["score"], reverse=True)

    async def search_text(
        self,
        agent_name: str,
        query: str,
        n_results: int = 3,
        min_score: float = 0.3,
    ) -> str:
        """Search and return as formatted string ready for LLM context injection."""
        results = await self.search(agent_name, query, n_results, min_score)
        if not results:
            return ""
        lines = ["[Contexto relevante de memoria:]"]
        for r in results:
            lines.append(f"  • {r['text']} (relevancia: {r['score']})")
        return "\n".join(lines)

    # ── Delete ────────────────────────────────────────────────────────────
    async def delete(self, agent_name: str, doc_id: str):
        self._col(agent_name).delete(ids=[doc_id])

    async def clear(self, agent_name: str):
        safe = agent_name.replace("-", "_")
        try:
            self._client.delete_collection(safe)
            self._collections.pop(safe, None)
            logger.info(f"[VectorStore] Cleared: {agent_name}")
        except Exception:
            pass

    # ── Stats ─────────────────────────────────────────────────────────────
    def count(self, agent_name: str) -> int:
        return self._col(agent_name).count()

    def stats(self) -> dict:
        cols = self._client.list_collections()
        return {
            "provider": self._embedder.provider_name,
            "dims": self._embedder.dims,
            "collections": [c.name for c in cols],
            "persist_dir": str(self.persist_dir),
            "total_docs": sum(c.count() for c in cols),
        }

    def _make_id(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()[:16]
