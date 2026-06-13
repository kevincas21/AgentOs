"""
AgentOS — agent_base.py  (v2)
Base class for all agents. Now includes:
  - Vector memory (semantic recall)
  - Topic pub/sub via message bus
  - Auto-injection of context from vector search
"""

from abc import ABC, abstractmethod
from typing import Any, Optional
from datetime import datetime, timezone
import asyncio
import logging

logger = logging.getLogger(__name__)


class AgentBase(ABC):
    """
    Every agent in AgentOS extends this class.

    Minimal agent:
        class MyAgent(AgentBase):
            NAME = "my_agent"
            DESCRIPTION = "Does something useful"

            async def handle(self, message: str, context: dict) -> str:
                return await self.ask_llm(message)
    """

    NAME: str = "unnamed_agent"
    DESCRIPTION: str = "No description."
    VERSION: str = "0.1.0"
    TOOLS: list[str] = []
    CAPABILITIES: list[str] = []

    def __init__(self, llm_router=None, message_bus=None, memory=None):
        self._llm_router = llm_router
        self._message_bus = message_bus
        self._memory = memory
        self._tools: dict[str, Any] = {}
        self._running = False
        self._started_at: Optional[datetime] = None
        self._request_count = 0
        self._setup_tools()
        logger.info(f"[{self.NAME}] Initialized v{self.VERSION}")

    # ------------------------------------------------------------------ #
    #  Abstract                                                            #
    # ------------------------------------------------------------------ #

    @abstractmethod
    async def handle(self, message: str, context: dict) -> str: ...

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    async def start(self):
        self._running = True
        self._started_at = datetime.now(timezone.utc)
        await self.on_start()
        logger.info(f"[{self.NAME}] Started")

    async def stop(self):
        self._running = False
        await self.on_stop()
        logger.info(f"[{self.NAME}] Stopped")

    async def on_start(self): pass
    async def on_stop(self): pass

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------ #
    #  LLM                                                                #
    # ------------------------------------------------------------------ #

    async def ask_llm(
        self,
        prompt: str,
        task_type: str = "general",
        complexity: str = "medium",
        system_prompt: Optional[str] = None,
        inject_memory: bool = True,  # auto-inject relevant vector memories
    ) -> str:
        if not self._llm_router:
            raise RuntimeError(f"[{self.NAME}] No LLM router.")

        # Inject relevant memories into prompt context
        if inject_memory and self._memory and self._memory.vector:
            semantic_ctx = await self._memory.recall_semantic(self.NAME, prompt, n=3)
            if semantic_ctx:
                prompt = f"{semantic_ctx}\n\n{prompt}"

        self._request_count += 1
        response = await self._llm_router.ask(
            prompt=prompt,
            task_type=task_type,
            complexity=complexity,
            system_prompt=system_prompt or self._default_system_prompt(),
            agent_name=self.NAME,
        )

        # Auto-store interaction in vector memory
        if self._memory and self._memory.vector:
            await self._memory.remember_semantic(
                self.NAME,
                f"Q: {prompt[:200]} A: {response[:200]}",
                metadata={"type": "interaction", "task": task_type},
            )

        return response

    def _default_system_prompt(self) -> str:
        return (
            f"You are {self.NAME}, an AI agent running inside AgentOS.\n"
            f"Description: {self.DESCRIPTION}\n"
            f"Tools available: {', '.join(self.TOOLS) or 'none'}.\n"
            "Be concise, accurate, and clarify when uncertain."
        )

    # ------------------------------------------------------------------ #
    #  Message Bus                                                        #
    # ------------------------------------------------------------------ #

    async def send(self, target_agent: str, message: str, context: dict = None):
        """Send a message to another agent and await response."""
        if not self._message_bus:
            raise RuntimeError(f"[{self.NAME}] No message bus.")
        return await self._message_bus.send(
            sender=self.NAME, target=target_agent,
            content=message, context=context or {},
        )

    async def emit(self, topic: str, content: str, context: dict = None):
        """Fire-and-forget event to topic subscribers."""
        if not self._message_bus:
            raise RuntimeError(f"[{self.NAME}] No message bus.")
        await self._message_bus.emit(topic, content, sender=self.NAME, context=context or {})

    async def broadcast(self, message: str, context: dict = None):
        """Send to all agents simultaneously."""
        if not self._message_bus:
            raise RuntimeError(f"[{self.NAME}] No message bus.")
        return await self._message_bus.broadcast(self.NAME, message, context or {})

    def subscribe(self, topic_pattern: str, callback):
        """Subscribe to topic events matching a pattern."""
        if self._message_bus:
            self._message_bus.on(topic_pattern, callback)

    # ------------------------------------------------------------------ #
    #  Memory                                                             #
    # ------------------------------------------------------------------ #

    async def remember(self, key: str, value: Any):
        if self._memory:
            await self._memory.set(self.NAME, key, value)

    async def recall(self, key: str) -> Optional[Any]:
        if self._memory:
            return await self._memory.get(self.NAME, key)
        return None

    async def remember_semantic(self, text: str, metadata: dict = None):
        """Store text in vector memory for semantic search."""
        if self._memory:
            await self._memory.remember_semantic(self.NAME, text, metadata)

    async def recall_semantic(self, query: str, n: int = 3) -> str:
        """Retrieve semantically relevant memories as formatted string."""
        if self._memory:
            return await self._memory.recall_semantic(self.NAME, query, n)
        return ""

    # ------------------------------------------------------------------ #
    #  Tools                                                              #
    # ------------------------------------------------------------------ #

    def _setup_tools(self):
        try:
            from tools import TOOL_REGISTRY
            for tool_name in self.TOOLS:
                if tool_name in TOOL_REGISTRY:
                    self._tools[tool_name] = TOOL_REGISTRY[tool_name]()
                else:
                    logger.warning(f"[{self.NAME}] Tool '{tool_name}' not in registry.")
        except ImportError:
            pass

    def use_tool(self, tool_name: str):
        if tool_name not in self._tools:
            raise ValueError(f"[{self.NAME}] Tool '{tool_name}' not loaded.")
        return self._tools[tool_name]

    # ------------------------------------------------------------------ #
    #  Status                                                             #
    # ------------------------------------------------------------------ #

    def status(self) -> dict:
        return {
            "name": self.NAME,
            "description": self.DESCRIPTION,
            "version": self.VERSION,
            "running": self._running,
            "started_at": self._started_at.isoformat() if self._started_at else None,
            "request_count": self._request_count,
            "tools": self.TOOLS,
            "capabilities": self.CAPABILITIES,
        }

    def __repr__(self):
        return f"<Agent:{self.NAME} running={self._running}>"
