"""
AgentOS — message_bus.py  (v2)
Async pub/sub message bus with:
  - Auto-routing: agents subscribe to topic patterns
  - Event system: lifecycle events (agent_started, agent_created, etc.)
  - Fire-and-forget publish + request-response send
  - Full message history with metadata

Flow:
  Agent A → bus.send("dev_agent", msg)          # direct, awaits response
  Agent A → bus.publish("topic:code_ready", msg) # fire-and-forget
  Agent B → bus.subscribe_topic("topic:code_*")  # receives all code_ events
"""

import asyncio
import fnmatch
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass
class Message:
    id: str = field(default_factory=lambda: str(uuid4())[:8])
    sender: str = ""
    target: str = ""        # agent name OR topic (e.g. "topic:agent_created")
    content: str = ""
    context: dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    reply_to: Optional[str] = None
    is_event: bool = False  # True = broadcast event, not a direct message

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sender": self.sender,
            "target": self.target,
            "content": self.content,
            "context": self.context,
            "timestamp": self.timestamp.isoformat(),
            "is_event": self.is_event,
        }


@dataclass
class MessageResult:
    message_id: str
    response: str
    agent: str
    duration_ms: float
    success: bool = True
    error: Optional[str] = None


# Type alias for async handler
AsyncHandler = Callable[[Message], Coroutine]


class MessageBus:
    """
    Central message bus for all agent communication.

    Three communication patterns:
    ┌─────────────────────────────────────────────────────┐
    │ 1. Direct (request-response)                        │
    │    result = await bus.send("A", "B", "do something")│
    │                                                     │
    │ 2. Event (fire-and-forget to topic subscribers)     │
    │    await bus.emit("topic:agent_created", data)      │
    │    bus.on("topic:agent_*", my_callback)             │
    │                                                     │
    │ 3. Broadcast (to all agents)                        │
    │    await bus.broadcast("system", "shutting down")   │
    └─────────────────────────────────────────────────────┘
    """

    def __init__(self):
        self._agents: dict[str, Any] = {}                    # name → agent instance
        self._topic_handlers: list[tuple[str, AsyncHandler]] = []  # (pattern, callback)
        self._history: list[Message] = []
        self._history_limit = 500
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self._running = False
        self._dispatch_task: Optional[asyncio.Task] = None
        logger.info("[MessageBus] Initialized v2")

    # ------------------------------------------------------------------ #
    #  Registration                                                        #
    # ------------------------------------------------------------------ #

    def register(self, agent_name: str, agent_instance: Any):
        self._agents[agent_name] = agent_instance
        logger.info(f"[Bus] ✓ Registered: {agent_name}")

    def unregister(self, agent_name: str):
        self._agents.pop(agent_name, None)
        logger.info(f"[Bus] Unregistered: {agent_name}")

    def on(self, topic_pattern: str, callback: AsyncHandler):
        """
        Subscribe to topic events matching a pattern (supports * wildcard).
        Example:
            bus.on("topic:agent_*", handle_agent_events)
            bus.on("topic:code_ready", handle_code_ready)
        """
        self._topic_handlers.append((topic_pattern, callback))
        logger.debug(f"[Bus] Subscribed to pattern: {topic_pattern}")

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    async def start(self):
        """Start the background event dispatcher."""
        self._running = True
        self._dispatch_task = asyncio.create_task(self._event_dispatcher())
        logger.info("[Bus] Event dispatcher started")

    async def stop(self):
        """Stop the bus gracefully."""
        self._running = False
        if self._dispatch_task:
            self._dispatch_task.cancel()
            try:
                await self._dispatch_task
            except asyncio.CancelledError:
                pass
        logger.info("[Bus] Stopped")

    async def _event_dispatcher(self):
        """Background task: drain the event queue and notify topic subscribers."""
        while self._running:
            try:
                msg: Message = await asyncio.wait_for(self._event_queue.get(), timeout=1.0)
                await self._dispatch_to_subscribers(msg)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[Bus] Dispatcher error: {e}")

    async def _dispatch_to_subscribers(self, msg: Message):
        """Send an event message to all matching topic subscribers."""
        matched = [
            cb for pattern, cb in self._topic_handlers
            if fnmatch.fnmatch(msg.target, pattern)
        ]
        if matched:
            await asyncio.gather(*[cb(msg) for cb in matched], return_exceptions=True)

    # ------------------------------------------------------------------ #
    #  Communication patterns                                              #
    # ------------------------------------------------------------------ #

    async def send(
        self,
        sender: str,
        target: str,
        content: str,
        context: dict = None,
        reply_to: str = None,
        timeout: float = 180.0,
    ) -> MessageResult:
        """
        Direct request-response to a specific agent.
        Awaits the response (bounded by `timeout`) before returning.
        Without the timeout, one hung agent.handle() froze every caller
        (and broadcast() with it).
        """
        msg = Message(sender=sender, target=target, content=content,
                      context=context or {}, reply_to=reply_to)
        self._record(msg)

        if target not in self._agents:
            err = f"Agent '{target}' not on the bus."
            logger.warning(f"[Bus] {err}")
            return MessageResult(msg.id, "", target, 0, False, err)

        agent = self._agents[target]
        t0 = asyncio.get_event_loop().time()
        try:
            response = await asyncio.wait_for(
                agent.handle(message=msg.content, context=msg.context),
                timeout=timeout,
            )
            ms = (asyncio.get_event_loop().time() - t0) * 1000
            logger.debug(f"[Bus] {sender}→{target} ({ms:.0f}ms): '{content[:50]}'")
            return MessageResult(msg.id, response, target, ms)
        except asyncio.TimeoutError:
            ms = (asyncio.get_event_loop().time() - t0) * 1000
            err = f"{target}.handle() timed out after {timeout:.0f}s"
            logger.error(f"[Bus] {err}")
            return MessageResult(msg.id, "", target, ms, False, err)
        except Exception as e:
            ms = (asyncio.get_event_loop().time() - t0) * 1000
            logger.error(f"[Bus] Error in {target}.handle(): {e}")
            return MessageResult(msg.id, "", target, ms, False, str(e))

    async def emit(self, topic: str, content: str, sender: str = "system", context: dict = None):
        """
        Fire-and-forget event. All subscribers matching the topic pattern are notified.
        Does NOT await responses.
        Example topics: "topic:agent_created", "topic:code_ready", "topic:task_done"
        """
        msg = Message(sender=sender, target=topic, content=content,
                      context=context or {}, is_event=True)
        self._record(msg)
        await self._event_queue.put(msg)
        logger.debug(f"[Bus] Event emitted: {topic} from {sender}")

    async def broadcast(
        self, sender: str, content: str, context: dict = None
    ) -> list[MessageResult]:
        """Send to ALL registered agents simultaneously. Returns all responses."""
        targets = [n for n in self._agents if n != sender]
        logger.info(f"[Bus] Broadcast from {sender} to {targets}: '{content[:50]}'")
        results = await asyncio.gather(
            *[self.send(sender, t, content, context) for t in targets],
            return_exceptions=True,
        )
        return [r for r in results if isinstance(r, MessageResult)]

    # ------------------------------------------------------------------ #
    #  Internals                                                           #
    # ------------------------------------------------------------------ #

    def _record(self, msg: Message):
        self._history.append(msg)
        if len(self._history) > self._history_limit:
            self._history = self._history[-self._history_limit:]

    # ------------------------------------------------------------------ #
    #  Introspection                                                       #
    # ------------------------------------------------------------------ #

    def registered_agents(self) -> list[str]:
        return list(self._agents.keys())

    def history(self, last_n: int = 20) -> list[dict]:
        return [m.to_dict() for m in self._history[-last_n:]]

    def status(self) -> dict:
        return {
            "registered_agents": self.registered_agents(),
            "message_count": len(self._history),
            "topic_subscriptions": len(self._topic_handlers),
            "queue_size": self._event_queue.qsize(),
        }

    def __repr__(self):
        return f"<MessageBus agents={self.registered_agents()} subs={len(self._topic_handlers)}>"
