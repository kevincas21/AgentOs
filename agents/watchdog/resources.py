"""
AgentOS — agents/watchdog/resources.py

Proactive layer for the watchdog: detect problems BEFORE they become
crashes. Honest scope note: AgentOS agents are asyncio tasks inside one
process, so per-agent RSS doesn't exist — what we CAN measure reliably:

  - AgentOS process memory (RSS) and its trend → leak detection
  - System-wide CPU / RAM / disk pressure
  - Per-agent responsiveness (health-ping latency trend)

A sustained upward RSS trend (linear regression over a sliding window)
triggers `topic:watchdog_resource_alert` long before the OOM killer does.
"""

import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

WINDOW = 40                 # samples kept (at 15s/sample ≈ 10 min of history)
LEAK_MB_PER_MIN = 2.0       # sustained growth above this = suspected leak
LEAK_MIN_SAMPLES = 12       # don't judge trends on thin data (≈3 min)
CPU_ALERT = 90.0            # sustained system CPU %
RAM_ALERT = 92.0            # system RAM %
DISK_ALERT = 95.0           # disk usage %
LATENCY_ALERT_MS = 5000     # an agent answering pings this slowly is degrading


@dataclass
class ResourceSnapshot:
    ts: float
    rss_mb: float
    sys_cpu: float
    sys_ram: float
    sys_disk: float

    def to_dict(self) -> dict:
        return {
            "ts": self.ts, "rss_mb": round(self.rss_mb, 1),
            "sys_cpu": self.sys_cpu, "sys_ram": self.sys_ram, "sys_disk": self.sys_disk,
        }


@dataclass
class ResourceMonitor:
    samples: list = field(default_factory=list)
    latencies: dict = field(default_factory=dict)   # agent → list[ms]
    _proc: object = None

    def available(self) -> bool:
        return psutil is not None

    # ------------------------------------------------------------------ #
    #  Sampling                                                            #
    # ------------------------------------------------------------------ #

    def sample(self) -> "ResourceSnapshot | None":
        if not self.available():
            return None
        if self._proc is None:
            self._proc = psutil.Process()
        snap = ResourceSnapshot(
            ts=time.time(),
            rss_mb=self._proc.memory_info().rss / (1024 * 1024),
            sys_cpu=psutil.cpu_percent(interval=None),
            sys_ram=psutil.virtual_memory().percent,
            sys_disk=psutil.disk_usage("/").percent,
        )
        self.samples.append(snap)
        if len(self.samples) > WINDOW:
            self.samples = self.samples[-WINDOW:]
        return snap

    def record_latency(self, agent: str, ms: float):
        buf = self.latencies.setdefault(agent, [])
        buf.append(ms)
        if len(buf) > 20:
            self.latencies[agent] = buf[-20:]

    # ------------------------------------------------------------------ #
    #  Analysis                                                            #
    # ------------------------------------------------------------------ #

    def rss_trend_mb_per_min(self) -> float:
        """Least-squares slope of RSS over the window, in MB/min."""
        pts = self.samples
        if len(pts) < LEAK_MIN_SAMPLES:
            return 0.0
        xs = [(p.ts - pts[0].ts) / 60.0 for p in pts]   # minutes
        ys = [p.rss_mb for p in pts]
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        denom = sum((x - mean_x) ** 2 for x in xs)
        if denom == 0:
            return 0.0
        return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom

    def alerts(self) -> list[dict]:
        """Evaluate current state → list of alert dicts (empty = all good)."""
        out = []
        if not self.samples:
            return out
        last = self.samples[-1]

        slope = self.rss_trend_mb_per_min()
        if slope > LEAK_MB_PER_MIN:
            out.append({
                "kind": "memory_leak_suspected",
                "detail": f"AgentOS RSS growing {slope:.1f} MB/min "
                          f"(now {last.rss_mb:.0f} MB) — sustained over ~{len(self.samples) * 15 // 60} min",
                "severity": "warning",
            })
        if last.sys_cpu >= CPU_ALERT:
            out.append({"kind": "cpu_pressure", "detail": f"system CPU at {last.sys_cpu:.0f}%", "severity": "warning"})
        if last.sys_ram >= RAM_ALERT:
            out.append({"kind": "ram_pressure", "detail": f"system RAM at {last.sys_ram:.0f}%", "severity": "critical"})
        if last.sys_disk >= DISK_ALERT:
            out.append({"kind": "disk_pressure", "detail": f"disk at {last.sys_disk:.0f}%", "severity": "critical"})

        for agent, lats in self.latencies.items():
            if len(lats) >= 3 and sum(lats[-3:]) / 3 >= LATENCY_ALERT_MS:
                out.append({
                    "kind": "agent_degraded",
                    "agent": agent,
                    "detail": f"'{agent}' health-ping latency avg {sum(lats[-3:]) / 3:.0f}ms over last 3 pings",
                    "severity": "warning",
                })
        return out

    def report(self) -> dict:
        last = self.samples[-1].to_dict() if self.samples else {}
        return {
            "available": self.available(),
            "current": last,
            "rss_trend_mb_per_min": round(self.rss_trend_mb_per_min(), 2),
            "samples": len(self.samples),
            "latency_ms_avg": {
                a: round(sum(v) / len(v), 0) for a, v in self.latencies.items() if v
            },
        }
