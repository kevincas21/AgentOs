"""Tests for core/message_bus.py and core/service_manager.py."""
import asyncio
import pytest

from conftest import EchoAgent, CrashyAgent, FakeRouter
from core.message_bus import MessageBus
from core.service_manager import ServiceManager


# ================================================================ #
#  MessageBus                                                       #
# ================================================================ #

@pytest.mark.asyncio
async def test_send_to_registered_agent(bus):
    agent = EchoAgent(message_bus=bus)
    await agent.start()
    bus.register("echo", agent)

    result = await bus.send(sender="test", target="echo", content="hola")
    assert result.success
    assert "hola" in result.response


@pytest.mark.asyncio
async def test_send_to_unknown_agent_fails_gracefully(bus):
    result = await bus.send(sender="test", target="ghost", content="hi")
    assert not result.success
    assert result.error


@pytest.mark.asyncio
async def test_agent_exception_is_captured_not_raised(bus):
    agent = CrashyAgent(message_bus=bus)
    await agent.start()
    bus.register("crashy", agent)

    result = await bus.send(sender="test", target="crashy", content="hi")
    assert not result.success
    assert "boom" in (result.error or "")


@pytest.mark.asyncio
async def test_topic_subscription_receives_emit(bus):
    received = []

    async def on_event(msg):
        received.append(msg.content)

    bus.on("topic:test_*", on_event)
    await bus.emit("topic:test_alpha", "payload-1")
    await asyncio.sleep(0.15)  # let the dispatcher run

    assert received == ["payload-1"]


@pytest.mark.asyncio
async def test_history_records_traffic(bus):
    agent = EchoAgent(message_bus=bus)
    await agent.start()
    bus.register("echo", agent)
    await bus.send(sender="test", target="echo", content="uno")
    history = bus.history(last_n=5)
    assert any("uno" in str(h) for h in history)


# ================================================================ #
#  ServiceManager                                                   #
# ================================================================ #

@pytest.fixture
async def manager(bus, fake_router):
    m = ServiceManager(llm_router=fake_router, message_bus=bus, memory=None)
    yield m
    await m.stop_all()


@pytest.mark.asyncio
async def test_start_stop_lifecycle(manager):
    manager.register_class(EchoAgent)
    assert await manager.start_agent("echo")
    assert manager.get_agent("echo") is not None

    assert await manager.stop_agent("echo")
    assert manager.get_agent("echo") is None


@pytest.mark.asyncio
async def test_restart_replaces_instance(manager):
    manager.register_class(EchoAgent)
    await manager.start_agent("echo")
    first = manager.get_agent("echo")
    assert await manager.restart_agent("echo")
    second = manager.get_agent("echo")
    assert second is not None and second is not first


@pytest.mark.asyncio
async def test_unregistered_agent_cannot_start(manager):
    assert not await manager.start_agent("nope")


@pytest.mark.asyncio
async def test_chat_routes_through_bus(manager):
    manager.register_class(EchoAgent)
    await manager.start_agent("echo")
    reply = await manager.chat("echo", "ping")
    assert "ping" in reply


@pytest.mark.asyncio
async def test_status_reports_services(manager):
    manager.register_class(EchoAgent)
    await manager.start_agent("echo")
    status = manager.status()
    assert "echo" in status["services"]
    assert status["services"]["echo"]["status"] == "running"
