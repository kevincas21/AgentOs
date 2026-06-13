"""Shared fixtures for the AgentOS test suite."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pytest
from core.agent_base import AgentBase


class FakeRouter:
    """LLM router stand-in: echoes a canned reply, records calls."""
    def __init__(self, reply="fake-llm-reply"):
        self.reply = reply
        self.calls = []

    async def ask(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return self.reply

    def stats(self):
        return {"calls": len(self.calls)}

    async def close(self):
        pass


class EchoAgent(AgentBase):
    NAME = "echo"
    DESCRIPTION = "Echoes messages back (test agent)"
    TOOLS = []

    async def handle(self, message: str, context: dict) -> str:
        if context.get("healthcheck"):
            return "ok"
        return f"echo: {message}"


class CrashyAgent(AgentBase):
    NAME = "crashy"
    DESCRIPTION = "Raises on every message (test agent)"
    TOOLS = []

    async def handle(self, message: str, context: dict) -> str:
        raise RuntimeError("boom")


@pytest.fixture
def fake_router():
    return FakeRouter()


@pytest.fixture
async def bus():
    from core.message_bus import MessageBus
    b = MessageBus()
    await b.start()
    yield b
    await b.stop()
