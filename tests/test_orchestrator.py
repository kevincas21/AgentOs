"""Tests for the Level-1 orchestrator (router)."""
import json
import pytest

from conftest import EchoAgent, FakeRouter
from agents.orchestrator.agent import OrchestratorAgent, MAX_HOPS


class RoutingFakeRouter(FakeRouter):
    """Returns a canned routing decision as the LLM would."""
    def __init__(self, agent="echo", confidence=0.95, raw=None):
        super().__init__()
        self.raw = raw if raw is not None else json.dumps(
            {"agent": agent, "confidence": confidence, "reason": "test"})

    async def ask(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return self.raw


@pytest.fixture
async def orch(bus):
    """Orchestrator + a live echo agent on the bus."""
    echo = EchoAgent(message_bus=bus)
    await echo.start()
    bus.register("echo", echo)

    o = OrchestratorAgent(llm_router=RoutingFakeRouter(), message_bus=bus)
    await o.start()
    bus.register("orchestrator", o)
    # Inject a fake manifest table (real load_all reads agents/ from disk)
    from core.manifest import AgentManifest
    o._manifests = {"echo": AgentManifest(
        name="echo", description="Echoes things", examples=["repite hola"])}
    return o


# ---------------------------------------------------------------- #

@pytest.mark.asyncio
async def test_mention_fast_path_skips_llm(orch):
    reply = await orch.handle("@echo hola directa", {})
    assert "hola directa" in reply and "[→ echo]" in reply
    assert len(orch._llm_router.calls) == 0     # no LLM used


@pytest.mark.asyncio
async def test_llm_routing_forwards_to_chosen_agent(orch):
    reply = await orch.handle("repite esto por favor", {})
    assert "[→ echo]" in reply
    assert len(orch._llm_router.calls) == 1
    # the routing table (manifest data) reached the prompt
    assert "Echoes things" in orch._llm_router.calls[0]["prompt"]


@pytest.mark.asyncio
async def test_low_confidence_asks_user_instead_of_guessing(orch):
    orch._llm_router = RoutingFakeRouter(agent="echo", confidence=0.3)
    reply = await orch.handle("algo ambiguo", {})
    assert "[→" not in reply                     # did NOT forward
    assert "echo" in reply                       # suggested the candidate


@pytest.mark.asyncio
async def test_unknown_agent_falls_back_gracefully(orch):
    orch._llm_router = RoutingFakeRouter(agent="ghost", confidence=0.99)
    reply = await orch.handle("haz magia", {})
    assert "[→" not in reply
    assert "dev_agent" in reply                  # suggests creating one


@pytest.mark.asyncio
async def test_malformed_llm_output_fails_safe(orch):
    orch._llm_router = RoutingFakeRouter(raw="lo siento, no puedo")
    reply = await orch.handle("lo que sea", {})
    assert "[→" not in reply                     # no blind forwarding


@pytest.mark.asyncio
async def test_hop_limit_stops_loops(orch):
    reply = await orch.handle("@echo bucle", {"hops": MAX_HOPS})
    assert "loop" in reply.lower() or "saltos" in reply
    assert "[→" not in reply


@pytest.mark.asyncio
async def test_hop_counter_increments_on_forward(orch, bus):
    seen = {}

    class SpyAgent(EchoAgent):
        NAME = "spy"
        async def handle(self, message, context):
            seen.update(context or {})
            return "spied"

    spy = SpyAgent(message_bus=bus)
    await spy.start()
    bus.register("spy", spy)
    from core.manifest import AgentManifest
    orch._manifests["spy"] = AgentManifest(name="spy", description="spy")

    await orch.handle("@spy mira", {"hops": 1})
    assert seen.get("hops") == 2
    assert seen.get("routed_by") == "orchestrator"


@pytest.mark.asyncio
async def test_healthcheck_is_instant(orch):
    assert await orch.handle("__healthcheck__", {"healthcheck": True}) == "ok"


@pytest.mark.asyncio
async def test_help_lists_agents_without_llm(orch):
    reply = await orch.handle("agentes", {})
    assert "echo" in reply
    assert len(orch._llm_router.calls) == 0
