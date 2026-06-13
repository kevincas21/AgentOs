"""
AgentOS — agents/watchdog/agent.py

The agent that keeps the system alive. This is the piece that turns
"a framework with agents" into "agents that run the system".

What it does:
  1. MONITOR   — polls service health every N seconds + health pings via bus
  2. DIAGNOSE  — on crash, gathers evidence (status, logs, bus history)
                 and asks the LLM for a root-cause hypothesis
  3. HEAL      — restarts with exponential backoff (max 3 attempts)
  4. QUARANTINE — if it keeps crashing, stops trying and broadcasts
                  'topic:watchdog_quarantine' so dev_agent (or you) can fix it
  5. REPORT    — chat with it: "status", "diagnose pc_performance", etc.

Integration (cli/main.py, after building the ServiceManager):
    wd = manager.get_agent("watchdog")
    if wd: wd.attach(manager)
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from core.agent_base import AgentBase
from agents.watchdog.resources import ResourceMonitor

logger = logging.getLogger(__name__)

CHECK_INTERVAL = 15          # seconds between health sweeps
PING_TIMEOUT = 10            # seconds an agent has to answer a health ping
MAX_RESTART_ATTEMPTS = 3
BACKOFF_BASE = 2             # 2s, 4s, 8s


class WatchdogAgent(AgentBase):
    NAME = "watchdog"
    DESCRIPTION = "Monitors all services, diagnoses failures with AI, and self-heals the system."
    VERSION = "0.1.0"
    TOOLS = []
    CAPABILITIES = [
        "Detect crashed or unresponsive agents",
        "Diagnose failures using logs and message-bus history",
        "Restart services with exponential backoff",
        "Quarantine repeatedly-failing services and alert the system",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sm = None                      # ServiceManager, injected via attach()
        self._loop_task: Optional[asyncio.Task] = None
        self._restart_attempts: dict[str, int] = {}
        self._quarantined: set[str] = set()
        self._incidents: list[dict] = []     # incident log (diagnosis included)
        self._resources = ResourceMonitor()  # proactive layer (psutil)
        self._alerted: set[str] = set()      # dedup of active resource alerts

    # ------------------------------------------------------------------ #
    #  Wiring                                                              #
    # ------------------------------------------------------------------ #

    def attach(self, service_manager):
        """Give the watchdog eyes and hands. Called once from cli/main.py."""
        self._sm = service_manager
        logger.info("[watchdog] Attached to ServiceManager")

    async def on_start(self):
        self._loop_task = asyncio.create_task(self._patrol_loop())
        if self._message_bus:
            # React instantly to lifecycle events instead of waiting for the sweep
            try:
                self._message_bus.subscribe_topic("topic:agent_*", self._on_lifecycle_event)
            except Exception:
                pass  # older bus versions without topic subscribe

    async def on_stop(self):
        if self._loop_task:
            self._loop_task.cancel()

    # ------------------------------------------------------------------ #
    #  Patrol loop                                                         #
    # ------------------------------------------------------------------ #

    async def _patrol_loop(self):
        await asyncio.sleep(CHECK_INTERVAL)  # let the system boot first
        while True:
            try:
                await self._sweep()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"[watchdog] Sweep error: {e}")
            await asyncio.sleep(CHECK_INTERVAL)

    async def _sweep(self):
        if not self._sm:
            return
        # --- Proactive layer: sample resources & raise alerts early ----- #
        self._resources.sample()
        await self._check_resource_alerts()

        status = self._sm.status()
        for name, svc in status.get("services", {}).items():
            if name == self.NAME or name in self._quarantined:
                continue
            if svc.get("status") == "crashed":
                await self._handle_failure(name, evidence_status=svc, reason="status=crashed")
            elif svc.get("status") == "running":
                healthy = await self._ping(name)
                if not healthy:
                    await self._handle_failure(name, evidence_status=svc, reason="unresponsive to health ping")
                else:
                    self._restart_attempts.pop(name, None)  # healthy → reset counter

    async def _check_resource_alerts(self):
        """Publish each new resource alert once; clear when it resolves."""
        alerts = self._resources.alerts()
        active_keys = set()
        for a in alerts:
            key = a["kind"] + ":" + a.get("agent", "")
            active_keys.add(key)
            if key in self._alerted:
                continue  # already announced, don't spam the bus
            self._alerted.add(key)
            logger.warning(f"[watchdog] RESOURCE ALERT ({a['severity']}): {a['detail']}")
            self._incidents.append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "agent": a.get("agent", "system"),
                "reason": a["kind"],
                "attempt": 0,
                "diagnosis": a["detail"],
                "action": "alert_published",
            })
            if self._message_bus:
                try:
                    await self._message_bus.emit(
                        topic="topic:watchdog_resource_alert",
                        content=a["detail"],
                        sender=self.NAME,
                        context=a,
                    )
                except Exception:
                    pass
        # Alerts that disappeared → allow re-announcing if they come back
        self._alerted &= active_keys

    async def _ping(self, name: str) -> bool:
        """An agent is healthy if it answers a trivial message in time.
        Latency is recorded so the proactive layer can spot degradation."""
        if not self._message_bus:
            return True
        import time as _time
        start = _time.perf_counter()
        try:
            result = await asyncio.wait_for(
                self._message_bus.send(
                    sender=self.NAME, target=name,
                    content="__healthcheck__",
                    context={"healthcheck": True},
                ),
                timeout=PING_TIMEOUT,
            )
            self._resources.record_latency(name, (_time.perf_counter() - start) * 1000)
            return bool(result and result.success)
        except (asyncio.TimeoutError, Exception):
            self._resources.record_latency(name, PING_TIMEOUT * 1000)
            return False

    async def _on_lifecycle_event(self, message):
        """Instant reaction to bus events like topic:agent_crashed."""
        if "crashed" in (message.target or "") and self._sm:
            name = message.context.get("agent") or message.content
            if name and name != self.NAME:
                await self._handle_failure(name, evidence_status={}, reason="crash event on bus")

    # ------------------------------------------------------------------ #
    #  Diagnose & heal                                                     #
    # ------------------------------------------------------------------ #

    async def _handle_failure(self, name: str, evidence_status: dict, reason: str):
        attempts = self._restart_attempts.get(name, 0)

        # --- 1. Gather evidence -------------------------------------- #
        bus_history = []
        if self._message_bus:
            try:
                bus_history = [
                    m for m in self._message_bus.history(last_n=30)
                    if m.get("sender") == name or m.get("target") == name
                ][-8:]
            except Exception:
                pass

        # --- 2. AI diagnosis (cheap model — this runs often) ---------- #
        diagnosis = "(no diagnosis available)"
        try:
            diagnosis = await self.ask_llm(
                prompt=(
                    f"Service '{name}' failed. Reason detected: {reason}.\n"
                    f"Service status: {evidence_status}\n"
                    f"Recent messages involving it: {bus_history}\n\n"
                    "In 3 lines max: (1) most likely root cause, "
                    "(2) is a restart likely to fix it? yes/no, "
                    "(3) what should a developer check if it keeps failing."
                ),
                task_type="analysis",
                complexity="low",
                inject_memory=False,
            )
        except Exception as e:
            logger.warning(f"[watchdog] Diagnosis LLM call failed: {e}")

        incident = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "agent": name,
            "reason": reason,
            "attempt": attempts + 1,
            "diagnosis": diagnosis,
            "action": None,
        }

        # --- 3. Heal or quarantine ------------------------------------ #
        if attempts >= MAX_RESTART_ATTEMPTS:
            self._quarantined.add(name)
            incident["action"] = "quarantined"
            logger.error(f"[watchdog] QUARANTINED '{name}' after {attempts} failed restarts")
            if self._message_bus:
                try:
                    await self._message_bus.publish(
                        sender=self.NAME,
                        target="topic:watchdog_quarantine",
                        content=f"{name} quarantined. Diagnosis: {diagnosis}",
                        context={"agent": name},
                    )
                except Exception:
                    pass
        else:
            delay = BACKOFF_BASE ** (attempts + 1)
            self._restart_attempts[name] = attempts + 1
            incident["action"] = f"restart (backoff {delay}s)"
            logger.warning(f"[watchdog] Restarting '{name}' in {delay}s (attempt {attempts + 1})")
            await asyncio.sleep(delay)
            ok = await self._sm.restart_agent(name)
            incident["restart_success"] = ok
            if ok and self._message_bus:
                try:
                    await self._message_bus.publish(
                        sender=self.NAME,
                        target="topic:watchdog_recovered",
                        content=f"{name} restarted successfully",
                        context={"agent": name, "diagnosis": diagnosis},
                    )
                except Exception:
                    pass

        self._incidents.append(incident)
        # Persist incident to semantic memory so future diagnoses learn from it
        if self._memory and getattr(self._memory, "vector", None):
            try:
                await self._memory.remember_semantic(
                    self.NAME,
                    f"Incident {name}: {reason}. Diagnosis: {diagnosis[:300]}. Action: {incident['action']}",
                    metadata={"type": "incident", "agent": name},
                )
            except Exception:
                pass

    # ------------------------------------------------------------------ #
    #  Chat interface                                                      #
    # ------------------------------------------------------------------ #

    async def handle(self, message: str, context: dict) -> str:
        # Answer health pings from other watchdogs / tests instantly
        if context.get("healthcheck") or message == "__healthcheck__":
            return "ok"

        msg = message.strip().lower()

        if msg in ("status", "estado", "salud", "health"):
            return self._format_status()

        if msg in ("resources", "recursos", "memoria", "ram"):
            r = self._resources.report()
            if not r["available"]:
                return "psutil no está instalado — `pip install psutil` para activar la capa proactiva."
            cur = r["current"]
            lines = [
                f"AgentOS RSS: {cur.get('rss_mb', '?')} MB (tendencia: {r['rss_trend_mb_per_min']:+.2f} MB/min)",
                f"Sistema — CPU: {cur.get('sys_cpu', '?')}%  RAM: {cur.get('sys_ram', '?')}%  Disco: {cur.get('sys_disk', '?')}%",
            ]
            if r["latency_ms_avg"]:
                lines.append("Latencia de health-pings (ms): " +
                             ", ".join(f"{a}={v:.0f}" for a, v in r["latency_ms_avg"].items()))
            active = self._resources.alerts()
            lines.append(f"Alertas activas: {len(active)}" +
                         ("".join(f"\n  ⚠ {a['detail']}" for a in active) if active else " — todo sano"))
            return "\n".join(lines)

        if msg.startswith(("diagnose", "diagnostica")):
            parts = message.split()
            target = parts[-1] if len(parts) > 1 else ""
            recent = [i for i in self._incidents if i["agent"] == target][-3:]
            if not recent:
                return f"No tengo incidentes registrados de '{target}'. Servicios en cuarentena: {sorted(self._quarantined) or 'ninguno'}."
            return "\n\n".join(
                f"[{i['ts']}] intento {i['attempt']} — {i['reason']}\n{i['diagnosis']}\n→ acción: {i['action']}"
                for i in recent
            )

        if msg.startswith(("release", "libera")):
            target = message.split()[-1]
            if target in self._quarantined:
                self._quarantined.discard(target)
                self._restart_attempts.pop(target, None)
                return f"'{target}' liberado de cuarentena. Lo volveré a vigilar y reiniciar si falla."
            return f"'{target}' no está en cuarentena."

        # Anything else → LLM with the live health report as context
        return await self.ask_llm(
            prompt=f"System health report:\n{self._format_status()}\n\nUser question: {message}",
            task_type="analysis",
            complexity="low",
        )

    def _format_status(self) -> str:
        if not self._sm:
            return "Watchdog activo pero sin acceso al ServiceManager (falta llamar attach())."
        lines = []
        for svc in self._sm.list_agents():
            name = svc["name"]
            flag = " [QUARANTINED]" if name in self._quarantined else ""
            attempts = self._restart_attempts.get(name)
            retry = f" (restarts: {attempts})" if attempts else ""
            lines.append(f"  {name:<18} {svc['status']}{retry}{flag}")
        lines.append(f"\nIncidentes registrados: {len(self._incidents)}")
        return "\n".join(lines)
