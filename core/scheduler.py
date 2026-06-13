"""
AgentOS — core/scheduler.py  (Mejora: cron interno)

Turns reactive agents into agents that WORK ON THEIR OWN.

Reads `schedule` entries from each agent's manifest and delivers the
declared message to the agent at the declared interval, through the
normal message bus (so the watchdog sees this traffic like any other).

    schedule:
      - every: 1h
        message: "run backup cycle"
      - every: 30m
        message: "check disk usage"

Wiring (cli/main.py):
    scheduler = Scheduler(message_bus=bus, manifests=manifests)
    await scheduler.start()
    ...
    await scheduler.stop()
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from core.manifest import AgentManifest

logger = logging.getLogger(__name__)


class Scheduler:
    SENDER = "scheduler"

    def __init__(self, message_bus, manifests: dict[str, AgentManifest]):
        self._bus = message_bus
        self._manifests = manifests
        self._tasks: list[asyncio.Task] = []
        self._runs: list[dict] = []          # execution log
        self._running = False

    # ------------------------------------------------------------------ #

    async def start(self):
        if self._running:
            return
        self._running = True
        count = 0
        for name, manifest in self._manifests.items():
            for entry in manifest.schedule:
                task = asyncio.create_task(
                    self._loop(name, entry.every_seconds, entry.message),
                    name=f"sched:{name}:{entry.every_seconds}s",
                )
                self._tasks.append(task)
                count += 1
        logger.info(f"[Scheduler] Started with {count} scheduled job(s)")

    async def stop(self):
        self._running = False
        for t in self._tasks:
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    # ------------------------------------------------------------------ #

    async def _loop(self, agent_name: str, every_seconds: int, message: str):
        # Stagger first run so 10 hourly jobs don't all fire at boot
        await asyncio.sleep(min(every_seconds, 30))
        while self._running:
            started = datetime.now(timezone.utc)
            record = {
                "ts": started.isoformat(),
                "agent": agent_name,
                "message": message,
                "ok": None,
                "error": None,
            }
            try:
                result = await self._bus.send(
                    sender=self.SENDER,
                    target=agent_name,
                    content=message,
                    context={"scheduled": True, "interval_s": every_seconds},
                )
                record["ok"] = bool(result and result.success)
                if not record["ok"]:
                    record["error"] = getattr(result, "error", "unknown")
                    logger.warning(f"[Scheduler] {agent_name} job failed: {record['error']}")
            except asyncio.CancelledError:
                raise
            except Exception as e:
                record["ok"] = False
                record["error"] = str(e)
                logger.error(f"[Scheduler] Error delivering job to {agent_name}: {e}")

            self._runs.append(record)
            if len(self._runs) > 200:
                self._runs = self._runs[-200:]

            await asyncio.sleep(every_seconds)

    # ------------------------------------------------------------------ #

    def jobs(self) -> list[dict]:
        out = []
        for name, manifest in self._manifests.items():
            for e in manifest.schedule:
                out.append({"agent": name, "every_seconds": e.every_seconds, "message": e.message})
        return out

    def history(self, last_n: int = 20) -> list[dict]:
        return self._runs[-last_n:]

    def status(self) -> dict:
        ok = sum(1 for r in self._runs if r["ok"])
        return {
            "jobs": self.jobs(),
            "runs_total": len(self._runs),
            "runs_ok": ok,
            "runs_failed": len(self._runs) - ok,
        }
