"""
AgentOS — agents/orchestrator/agent.py  (Nivel 1: Router)

The single front door of AgentOS. You talk to it in plain language;
it decides which agent should handle the request and forwards it.

Design rules (deliberate, see INTEGRACION_V8.md):
  - ROUTES, never does the work itself. No business logic lives here.
  - Cheap by design: classification uses tier-low models; the routing
    table comes free from the agents' manifests (description + examples).
  - Deterministic fast-path: "@dev_agent haz X" skips the LLM entirely.
  - Honest under uncertainty: low confidence → asks you instead of guessing.
  - Loop-proof: a hop counter travels in the message context; chains
    longer than MAX_HOPS are refused.
  - It's a normal agent: the watchdog monitors and revives it like any other.
"""

import json
import logging
import re
from pathlib import Path

from core.agent_base import AgentBase
from core.manifest import load_all

logger = logging.getLogger(__name__)

MAX_HOPS = 4                 # max agent→agent forwards for one task
CONFIDENCE_THRESHOLD = 0.6   # below this, ask the user instead of guessing
MENTION = re.compile(r"^@([a-z0-9_]+)\s+(.+)$", re.IGNORECASE | re.DOTALL)

ROUTING_PROMPT = """You are the router of AgentOS. Given a user request and a table of \
available agents, pick the single best agent to handle it.

AGENTS:
{table}

USER REQUEST:
{message}

Respond with ONLY a JSON object, no markdown, no explanation:
{{"agent": "<agent_name>", "confidence": <0.0-1.0>, "reason": "<max 10 words>"}}

If no agent fits, use "agent": "none"."""


class OrchestratorAgent(AgentBase):
    NAME = "orchestrator"
    DESCRIPTION = "Front door of the system: routes any request to the right agent."
    VERSION = "0.1.0"
    TOOLS = []
    CAPABILITIES = [
        "Classify user intent against the live agent registry",
        "Forward requests to the best-fit agent (cheap model, manifest-driven)",
        "Deterministic @mention fast-path",
        "Hop-limited forwarding to prevent agent loops",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._manifests = {}
        self._route_log: list[dict] = []

    async def on_start(self):
        self.reload_routes()
        # When dev_agent creates a new agent, it becomes routable instantly
        if self._message_bus:
            try:
                self._message_bus.on("topic:agent_created", self._on_agent_created)
            except Exception:
                pass

    async def _on_agent_created(self, msg):
        self.reload_routes()

    # ------------------------------------------------------------------ #
    #  Routing table                                                       #
    # ------------------------------------------------------------------ #

    def reload_routes(self):
        """(Re)load manifests. Called at start and on topic:agent_created."""
        root = Path(__file__).parent.parent  # agents/
        self._manifests = load_all(root)
        self._manifests.pop(self.NAME, None)        # never route to itself
        logger.info(f"[orchestrator] Routing table: {sorted(self._manifests)}")

    def _live_targets(self) -> set[str]:
        """Agents that are actually reachable on the bus right now."""
        if not self._message_bus:
            return set(self._manifests)
        try:
            live = set(self._message_bus.registered_agents())
        except Exception:
            return set(self._manifests)
        live.discard(self.NAME)
        return live

    def _routing_table(self) -> str:
        live = self._live_targets()
        rows = []
        for name, m in sorted(self._manifests.items()):
            if name not in live:
                continue
            row = f"- {name}: {m.description or '(no description)'}"
            if m.examples:
                row += "\n  typical requests: " + " | ".join(m.examples[:3])
            rows.append(row)
        # Live agents without a manifest still deserve a row
        for name in sorted(live - set(self._manifests)):
            rows.append(f"- {name}: (no manifest)")
        return "\n".join(rows) or "(no agents available)"

    # ------------------------------------------------------------------ #
    #  Handle                                                              #
    # ------------------------------------------------------------------ #

    async def handle(self, message: str, context: dict) -> str:
        context = context or {}
        if context.get("healthcheck") or message == "__healthcheck__":
            return "ok"

        # Loop protection: refuse over-long chains
        hops = int(context.get("hops", 0))
        if hops >= MAX_HOPS:
            return (f"Cadena de agentes demasiado larga ({hops} saltos) — "
                    f"detenida para evitar un loop. Tarea: '{message[:80]}'")

        msg = message.strip()

        # Meta commands answered locally (routing is the ONLY job done here)
        low = msg.lower()
        if low in ("agents", "agentes", "routes", "rutas", "help", "ayuda"):
            return self._format_help()
        if low in ("reload", "recarga"):
            self.reload_routes()
            return f"Tabla de ruteo recargada: {', '.join(sorted(self._manifests))}"

        # Saludos y small talk se atienden aquí — no tiene sentido rutearlos
        if low.rstrip("!¡.?¿ ") in ("hola", "hello", "hi", "hey", "buenas", "buenos dias",
                                     "buenos días", "buenas tardes", "buenas noches",
                                     "que tal", "qué tal", "como estas", "cómo estás"):
            return ("¡Hola! Soy el orquestador de AgentOS — dime qué necesitas y lo dirijo "
                    "al agente correcto. Por ejemplo: 'cómo está la salud del sistema', "
                    "'mi pc va lenta', o '@dev_agent crea un agente que...'. "
                    "Escribe 'agentes' para ver quién está disponible.")

        # FAST-PATH: "@agent message" → deterministic, no LLM
        m = MENTION.match(msg)
        if m:
            target, payload = m.group(1).lower(), m.group(2)
            if target in self._live_targets():
                return await self._forward(target, payload, context, hops,
                                           confidence=1.0, reason="@mention")
            return f"No conozco al agente '@{target}'. Disponibles: {', '.join(sorted(self._live_targets()))}"

        # LLM ROUTING (cheap tier — this runs on every message)
        decision = await self._classify(msg)
        agent = decision.get("agent", "none")
        confidence = float(decision.get("confidence", 0.0))

        if agent in (None, "", "none") or agent not in self._live_targets():
            return self._format_no_route(msg)

        if confidence < CONFIDENCE_THRESHOLD:
            return (f"No estoy seguro de a quién dirigir esto (mejor candidato: "
                    f"{agent}, confianza {confidence:.0%}).\n"
                    f"Puedes forzarlo con '@{agent} {msg[:60]}...' o reformular.\n"
                    f"Agentes disponibles: {', '.join(sorted(self._live_targets()))}")

        return await self._forward(agent, msg, context, hops,
                                   confidence=confidence,
                                   reason=decision.get("reason", ""))

    # ------------------------------------------------------------------ #
    #  Pieces                                                              #
    # ------------------------------------------------------------------ #

    async def _classify(self, message: str) -> dict:
        prompt = ROUTING_PROMPT.format(table=self._routing_table(), message=message)
        try:
            raw = await self.ask_llm(
                prompt=prompt,
                task_type="classification",
                complexity="low",            # routing must be cheap and fast
                inject_memory=False,
            )
            cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(cleaned)
            if not isinstance(data, dict):
                raise ValueError("not a dict")
            return data
        except Exception as e:
            logger.warning(f"[orchestrator] Classification failed ({e}) — raw: {raw[:120] if 'raw' in dir() else '?'}")
            return {"agent": "none", "confidence": 0.0, "reason": f"classifier error: {e}"}

    async def _forward(self, target: str, message: str, context: dict,
                       hops: int, confidence: float, reason: str) -> str:
        fwd_context = {
            **context,
            "hops": hops + 1,
            "routed_by": self.NAME,
            "route_reason": reason,
            "original_sender": context.get("original_sender", context.get("sender", "user")),
        }
        self._route_log.append({
            "target": target, "confidence": confidence,
            "reason": reason, "preview": message[:60],
        })
        if len(self._route_log) > 100:
            self._route_log = self._route_log[-100:]

        logger.info(f"[orchestrator] → {target} ({confidence:.0%}: {reason})")
        result = await self._message_bus.send(
            sender=self.NAME, target=target, content=message, context=fwd_context,
        )
        if result and result.success:
            return f"[→ {target}] {result.response}"
        err = getattr(result, "error", "sin respuesta")
        return (f"Ruteé tu petición a '{target}' pero falló: {err}\n"
                f"El watchdog debería detectarlo; puedes reintentar o usar '@{target} ...' directamente.")

    def _format_help(self) -> str:
        lines = ["Soy la puerta de entrada de AgentOS. Háblame normal y yo dirijo tu petición.",
                 "Atajo determinista: '@agente mensaje' (sin LLM).", "", "Agentes disponibles:"]
        live = self._live_targets()
        for name, mf in sorted(self._manifests.items()):
            mark = "●" if name in live else "○"
            lines.append(f"  {mark} {name} — {mf.description}")
        return "\n".join(lines)

    def _format_no_route(self, message: str) -> str:
        return (f"Ningún agente actual puede atender: '{message[:80]}'\n"
                f"Disponibles: {', '.join(sorted(self._live_targets()))}\n"
                f"Tip: pídele a dev_agent que cree uno — '@dev_agent crea un agente que...'")

    def routes(self, last_n: int = 10) -> list[dict]:
        return self._route_log[-last_n:]
