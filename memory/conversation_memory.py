"""
AgentOS — memory/conversation_memory.py
Unified memory: key-value + conversation history + vector semantic search.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)
MEMORY_DIR = Path(".agentos/memory")


class ConversationMemory:
    def __init__(self, max_turns: int = 50, persist: bool = True):
        self.max_turns = max_turns
        self.persist = persist
        self._conversations: dict[str, list[dict]] = defaultdict(list)
        if persist:
            MEMORY_DIR.mkdir(parents=True, exist_ok=True)
            self._load_all()

    def add_turn(self, agent_name: str, role: str, content: str):
        turn = {"role": role, "content": content, "timestamp": datetime.now(timezone.utc).isoformat()}
        self._conversations[agent_name].append(turn)
        if len(self._conversations[agent_name]) > self.max_turns:
            self._conversations[agent_name] = self._conversations[agent_name][-self.max_turns:]
        if self.persist:
            self._save(agent_name)

    def get_history(self, agent_name: str, last_n: Optional[int] = None) -> list[dict]:
        history = self._conversations.get(agent_name, [])
        return history[-last_n:] if last_n else history

    def get_messages_for_llm(self, agent_name: str, last_n: int = 10) -> list[dict]:
        return [{"role": t["role"], "content": t["content"]}
                for t in self.get_history(agent_name, last_n)]

    def clear(self, agent_name: str):
        self._conversations[agent_name] = []
        if self.persist:
            self._save(agent_name)

    def _save(self, agent_name: str):
        path = MEMORY_DIR / f"{agent_name}_conversation.json"
        path.write_text(json.dumps(self._conversations[agent_name], indent=2, ensure_ascii=False))

    def _load_all(self):
        for f in MEMORY_DIR.glob("*_conversation.json"):
            agent_name = f.stem.replace("_conversation", "")
            try:
                self._conversations[agent_name] = json.loads(f.read_text())
            except Exception as e:
                logger.warning(f"[Memory] Failed to load {f}: {e}")


class AgentMemory:
    def __init__(self, persist: bool = True):
        self.persist = persist
        self._store: dict[str, dict] = defaultdict(dict)
        if persist:
            MEMORY_DIR.mkdir(parents=True, exist_ok=True)
            self._load_all()

    async def set(self, agent_name: str, key: str, value: Any):
        self._store[agent_name][key] = {"value": value, "updated_at": datetime.now(timezone.utc).isoformat()}
        if self.persist:
            self._save(agent_name)

    async def get(self, agent_name: str, key: str) -> Optional[Any]:
        entry = self._store.get(agent_name, {}).get(key)
        return entry["value"] if entry else None

    async def delete(self, agent_name: str, key: str):
        self._store.get(agent_name, {}).pop(key, None)
        if self.persist:
            self._save(agent_name)

    async def all(self, agent_name: str) -> dict:
        return {k: v["value"] for k, v in self._store.get(agent_name, {}).items()}

    def _save(self, agent_name: str):
        path = MEMORY_DIR / f"{agent_name}_memory.json"
        path.write_text(json.dumps(self._store[agent_name], indent=2, ensure_ascii=False))

    def _load_all(self):
        for f in MEMORY_DIR.glob("*_memory.json"):
            agent_name = f.stem.replace("_memory", "")
            try:
                self._store[agent_name] = json.loads(f.read_text())
            except Exception as e:
                logger.warning(f"[Memory] Failed to load {f}: {e}")


class Memory:
    """
    Unified memory facade used by ServiceManager and agents.
    Combines key-value, conversation history, and vector search.
    """

    def __init__(self, persist: bool = True, vector_store=None):
        self.agent = AgentMemory(persist=persist)
        self.conversation = ConversationMemory(persist=persist)
        self.vector = vector_store  # Optional VectorStore instance

    async def set(self, agent_name: str, key: str, value: Any):
        await self.agent.set(agent_name, key, value)

    async def get(self, agent_name: str, key: str) -> Optional[Any]:
        return await self.agent.get(agent_name, key)

    async def remember_semantic(self, agent_name: str, text: str, metadata: dict = None):
        """Store text in vector memory for semantic search."""
        if self.vector:
            await self.vector.store(agent_name, text, metadata)

    async def recall_semantic(self, agent_name: str, query: str, n: int = 3) -> str:
        """Search vector memory and return formatted string for LLM context."""
        if self.vector:
            return await self.vector.search_text(agent_name, query, n)
        return ""
