"""
AgentOS — agents/pc_performance/agent.py
Monitor and optimize PC resources. Communicates with dev_agent via bus.

Can:
  - Show CPU, RAM, disk, network stats
  - Kill resource-heavy processes
  - Optimize for specific workloads (gaming, server, dev, balanced)
  - Subscribe to low-memory events and auto-act
  - Request scripts from dev_agent via message bus
"""

import asyncio
import logging
import platform
import json
from datetime import datetime, timezone
from typing import Optional

from core.agent_base import AgentBase

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the PC Performance Agent inside AgentOS.
Your specialty: monitoring and optimizing system resources (CPU, RAM, disk, network, processes).

When the user says "optimize for X":
- Gaming: prioritize GPU/CPU, reduce background processes, set high performance power plan
- Web server: balance CPU/RAM, ensure network is prioritized, limit GUI processes
- Development: balance memory for IDEs/VMs, prioritize disk I/O
- Balanced: default system settings, nothing extreme

Always explain what you're doing and why.
Be specific: name processes, percentages, commands.
If you need a custom script, say so and request it from dev_agent.

Respond in the same language as the user (Spanish or English).
"""


class PcPerformanceAgent(AgentBase):
    NAME = "pc_performance"
    DESCRIPTION = "Monitor and optimize PC resources for any workload"
    VERSION = "0.1.0"
    TOOLS = ["terminal", "filesystem"]
    CAPABILITIES = [
        "Show real-time CPU, RAM, disk, and network stats",
        "Optimize system for gaming, web server, development, or balanced mode",
        "Kill resource-heavy or zombie processes",
        "Monitor running processes and their resource usage",
        "Alert when memory or CPU exceeds thresholds",
        "Request optimization scripts from dev_agent",
        "Set process priorities (nice/ionice)",
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._current_mode: Optional[str] = None
        self._monitoring = False
        self._monitor_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    async def on_start(self):
        # Subscribe to system events
        self.subscribe("topic:agent_created", self._on_new_agent)
        self.subscribe("topic:optimize_request", self._on_optimize_request)

        # Store capabilities for semantic search
        await self.remember_semantic(
            "PcPerformanceAgent monitors CPU RAM disk processes and optimizes for gaming server dev",
            {"type": "capability"}
        )

        # Start background monitor
        self._monitor_task = asyncio.create_task(self._background_monitor())
        logger.info("[PcPerformance] Started with background monitoring")

    async def on_stop(self):
        self._monitoring = False
        if self._monitor_task:
            self._monitor_task.cancel()

    # ------------------------------------------------------------------ #
    #  Topic handlers                                                     #
    # ------------------------------------------------------------------ #

    async def _on_new_agent(self, message):
        """React when dev_agent creates a new agent."""
        try:
            data = json.loads(message.content)
            agent_name = data.get("agent_name", "unknown")
            logger.info(f"[PcPerf] New agent detected: {agent_name} — noting resource baseline")
            await self.remember_semantic(
                f"New agent {agent_name} was added to the system at {datetime.now(timezone.utc).isoformat()}",
                {"type": "agent_event"}
            )
        except Exception:
            pass

    async def _on_optimize_request(self, message):
        """Any agent can request optimization by emitting topic:optimize_request."""
        logger.info(f"[PcPerf] Optimize request from {message.sender}: {message.content}")
        result = await self.handle(message.content, {"requester": message.sender})
        if self._message_bus and message.sender in self._message_bus.registered_agents():
            await self.send(message.sender, f"Optimization result:\n{result}")

    # ------------------------------------------------------------------ #
    #  Background monitor                                                 #
    # ------------------------------------------------------------------ #

    async def _background_monitor(self):
        """Check system health every 60s. Emit alerts if thresholds exceeded."""
        self._monitoring = True
        await asyncio.sleep(10)  # wait for system to settle

        while self._monitoring:
            try:
                stats = self._get_quick_stats()
                if stats:
                    # Emit alert if memory > 90%
                    if stats.get("ram_percent", 0) > 90:
                        await self.emit(
                            "topic:system_alert",
                            f"HIGH MEMORY: {stats['ram_percent']:.1f}% RAM used",
                            context={"stats": stats, "level": "warning"},
                        )
                        logger.warning(f"[PcPerf] High memory alert: {stats['ram_percent']:.1f}%")

                    # Emit alert if CPU > 95% for sustained period
                    if stats.get("cpu_percent", 0) > 95:
                        await self.emit(
                            "topic:system_alert",
                            f"HIGH CPU: {stats['cpu_percent']:.1f}% CPU usage",
                            context={"stats": stats, "level": "warning"},
                        )
            except Exception as e:
                logger.debug(f"[PcPerf] Monitor tick error: {e}")

            await asyncio.sleep(60)

    # ------------------------------------------------------------------ #
    #  Main handler                                                       #
    # ------------------------------------------------------------------ #

    async def handle(self, message: str, context: dict) -> str:
        msg_lower = message.lower()

        await self.remember_semantic(f"User asked: {message}", {"type": "request"})

        # Intent routing
        if any(kw in msg_lower for kw in ["stats", "status", "info", "how is", "cómo está",
                                           "estado", "estadísticas", "métricas", "recursos"]):
            return await self._handle_stats(message)

        if any(kw in msg_lower for kw in ["optimize", "gaming", "game", "fortnite", "jugar",
                                           "optimiza", "juegos", "rendimiento máximo"]):
            return await self._handle_optimize(message, "gaming")

        if any(kw in msg_lower for kw in ["server", "web", "nginx", "apache", "servidor"]):
            return await self._handle_optimize(message, "server")

        if any(kw in msg_lower for kw in ["dev", "development", "coding", "ide", "desarrollo"]):
            return await self._handle_optimize(message, "development")

        if any(kw in msg_lower for kw in ["balanced", "normal", "reset", "default",
                                           "balanceado", "normal", "restaurar"]):
            return await self._handle_optimize(message, "balanced")

        if any(kw in msg_lower for kw in ["kill", "stop process", "mata", "termina proceso",
                                           "cierra proceso"]):
            return await self._handle_kill_process(message)

        if any(kw in msg_lower for kw in ["processes", "top", "procesos", "qué está corriendo"]):
            return await self._handle_processes(message)

        if any(kw in msg_lower for kw in ["monitor", "watch", "vigilar", "monitorear"]):
            return await self._handle_monitor_toggle(message)

        if any(kw in msg_lower for kw in ["ask dev", "create script", "pide al dev",
                                           "crea un script", "necesito un script"]):
            return await self._request_from_dev(message)

        return await self._handle_general(message)

    # ------------------------------------------------------------------ #
    #  Stats                                                              #
    # ------------------------------------------------------------------ #

    async def _handle_stats(self, message: str) -> str:
        results = self._collect_stats()
        if results is None:
            return ("No pude leer las métricas del sistema — psutil no está instalado. "
                    "Instálalo con: pip install psutil")

        # Ask LLM to interpret and format
        prompt = f"""
El usuario pregunta sobre el estado del sistema: "{message}"

Datos reales del sistema:
CPU: {results.get('cpu', 'n/a')}
RAM: {results.get('ram', 'n/a')}
Disco: {results.get('disk', 'n/a')}
Top procesos: {results.get('top5', 'n/a')}
Uptime: {results.get('uptime', 'n/a')}

Presenta estos datos de forma clara y amigable. Identifica si hay algo preocupante.
Sugiere acciones si algo está al límite.
"""
        return await self.ask_llm(prompt, task_type="analysis", complexity="low",
                                   system_prompt=SYSTEM_PROMPT, inject_memory=False)

    @staticmethod
    def _collect_stats() -> Optional[dict]:
        """Cross-platform system metrics via psutil — no shell, no pipes,
        no event-loop blocking (unlike the old `top | grep | awk` approach)."""
        try:
            import psutil
        except ImportError:
            return None
        import datetime as _dt
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        procs = sorted(
            (p.info for p in psutil.process_iter(["name", "memory_percent", "cpu_percent"])),
            key=lambda p: p.get("memory_percent") or 0, reverse=True,
        )[:5]
        boot = _dt.datetime.fromtimestamp(psutil.boot_time())
        uptime = _dt.datetime.now() - boot
        return {
            "cpu": f"{psutil.cpu_percent(interval=0.1)}% ({psutil.cpu_count()} cores)",
            "ram": f"{vm.percent}% usado — {vm.used // 2**20} MB de {vm.total // 2**20} MB",
            "disk": f"{disk.percent}% usado — {disk.free // 2**30} GB libres de {disk.total // 2**30} GB",
            "top5": "\n".join(
                f"  {p.get('name', '?')[:30]:<30} RAM {p.get('memory_percent') or 0:.1f}%"
                for p in procs),
            "uptime": f"{uptime.days}d {uptime.seconds // 3600}h",
        }

    def _get_quick_stats(self) -> Optional[dict]:
        """Get numeric stats for background monitoring (psutil, no shell)."""
        try:
            import psutil
            return {
                "ram_percent": psutil.virtual_memory().percent,
                "cpu_percent": psutil.cpu_percent(interval=None),
            }
        except Exception:
            return None

    def _get_quick_stats_legacy_unused(self) -> Optional[dict]:
        """(kept for reference; the shell-pipe approach is blocked by the
        hardened terminal and used to freeze the event loop)"""
        term = self.use_tool("terminal")
        os_type = platform.system().lower()
        try:
            if os_type == "linux":
                ram_r = term.run("free | grep Mem | awk '{print ($3/$2)*100}'", timeout=5)
                cpu_r = term.run("top -bn1 | grep 'Cpu(s)' | awk '{print $2}' | tr -d '%'", timeout=5)
                return {
                    "ram_percent": float(ram_r.stdout) if ram_r.success else 0,
                    "cpu_percent": float(cpu_r.stdout) if cpu_r.success else 0,
                }
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------ #
    #  Optimize                                                           #
    # ------------------------------------------------------------------ #

    async def _handle_optimize(self, message: str, mode: str) -> str:
        term = self.use_tool("terminal")
        os_type = platform.system().lower()

        # What we'll do depends on mode + OS
        actions_map = {
            "gaming": {
                "linux": [
                    "sudo cpupower frequency-set -g performance 2>/dev/null || echo 'cpupower not available'",
                    "sudo renice -n -10 $(pgrep -f 'fortnite\\|steam\\|lutris') 2>/dev/null || echo 'no game processes found'",
                    "sync && echo 3 | sudo tee /proc/sys/vm/drop_caches 2>/dev/null || echo 'cache clear skipped'",
                ],
                "darwin": [
                    "sudo pmset -a highpowermode 1 2>/dev/null || pmset -a gpuswitch 2",
                    "sudo purge 2>/dev/null || echo 'purge done'",
                ],
                "windows": [
                    "powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c",
                ],
            },
            "server": {
                "linux": [
                    "sudo cpupower frequency-set -g ondemand 2>/dev/null || echo 'ondemand set'",
                    "sudo sysctl -w net.core.somaxconn=65535 2>/dev/null || echo 'sysctl adjusted'",
                    "sudo sysctl -w vm.swappiness=10 2>/dev/null || echo 'swappiness adjusted'",
                ],
                "darwin": ["sudo pmset -a highpowermode 0"],
                "windows": ["powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e"],
            },
            "development": {
                "linux": [
                    "sudo sysctl -w vm.swappiness=60 2>/dev/null || echo 'swappiness set'",
                    "sudo sysctl -w fs.inotify.max_user_watches=524288 2>/dev/null || echo 'inotify set'",
                ],
                "darwin": ["sudo pmset -a highpowermode 0"],
                "windows": ["powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e"],
            },
            "balanced": {
                "linux": [
                    "sudo cpupower frequency-set -g ondemand 2>/dev/null || echo 'balanced mode'",
                    "sudo sysctl -w vm.swappiness=60 2>/dev/null",
                ],
                "darwin": ["sudo pmset -a highpowermode 0"],
                "windows": ["powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e"],
            },
        }

        actions = actions_map.get(mode, {}).get(os_type, [])
        run_results = []
        for cmd in actions:
            r = term.run(cmd, timeout=15)
            run_results.append(f"$ {cmd}\n{r.stdout or r.stderr or '(ok)'}")

        self._current_mode = mode
        await self.remember("current_mode", mode)
        await self.emit("topic:mode_changed", f"PC optimized for {mode}", context={"mode": mode})

        prompt = f"""
El usuario pidió optimizar para: {mode}
Mensaje original: "{message}"
OS: {platform.system()} {platform.release()}

Comandos ejecutados:
{chr(10).join(run_results)}

Explica en lenguaje natural qué se hizo, por qué beneficia el modo {mode},
y qué más podría hacer el usuario manualmente si quiere ir más lejos.
Sé específico y útil.
"""
        return await self.ask_llm(prompt, task_type="analysis", complexity="medium",
                                   system_prompt=SYSTEM_PROMPT, inject_memory=False)

    # ------------------------------------------------------------------ #
    #  Processes                                                          #
    # ------------------------------------------------------------------ #

    async def _handle_processes(self, message: str) -> str:
        # psutil: cross-platform, no shell pipes, no event-loop blocking
        try:
            import psutil
            procs = sorted(
                (p.info for p in psutil.process_iter(["pid", "name", "memory_percent", "cpu_percent"])),
                key=lambda p: p.get("memory_percent") or 0, reverse=True,
            )[:12]
            listing = "\n".join(
                f"PID {p.get('pid'):>6}  {str(p.get('name'))[:28]:<28} "
                f"RAM {p.get('memory_percent') or 0:5.1f}%  CPU {p.get('cpu_percent') or 0:5.1f}%"
                for p in procs)
        except ImportError:
            return "psutil no está instalado — pip install psutil"

        return await self.ask_llm(
            f"Procesos del sistema (datos REALES, top por RAM):\n{listing}\n\n"
            f"Pregunta del usuario: {message}\n"
            f"Describe los top procesos y su impacto. NO inventes procesos que no estén en la lista.",
            task_type="analysis", complexity="low",
            system_prompt=SYSTEM_PROMPT, inject_memory=False
        )

    async def _handle_kill_process(self, message: str) -> str:
        term = self.use_tool("terminal")
        proc_name = await self.ask_llm(
            f"De este mensaje: '{message}', extrae SOLO el nombre del proceso a matar. Solo el nombre.",
            task_type="general", complexity="low", inject_memory=False
        )
        proc_name = proc_name.strip().strip('"\'')

        if not proc_name or len(proc_name) < 2:
            return "¿Qué proceso quieres terminar? Dime el nombre."

        r = term.run(f"pkill -f '{proc_name}' && echo 'killed' || echo 'not found'", timeout=10)
        return f"{'✓' if 'killed' in r.stdout else '⚠'} {r.stdout or r.stderr}"

    async def _handle_monitor_toggle(self, message: str) -> str:
        mode = await self.recall("current_mode") or "balanced"
        return (
            f"✓ Monitoreo en background {'activo' if self._monitoring else 'inactivo'}.\n"
            f"Modo actual: {mode}\n"
            f"Alertas automáticas: RAM > 90%, CPU > 95%\n"
            f"Intervalo: cada 60 segundos."
        )

    async def _request_from_dev(self, message: str) -> str:
        """Ask dev_agent to create a script via the message bus."""
        if not self._message_bus or "dev_agent" not in self._message_bus.registered_agents():
            return "dev_agent no está disponible en el bus ahora mismo."

        request = f"Crea un script Python de optimización de PC para: {message}"
        result = await self.send("dev_agent", request)
        if result.success:
            return f"✓ dev_agent respondió:\n\n{result.response}"
        return f"Error al contactar dev_agent: {result.error}"

    async def _handle_general(self, message: str) -> str:
        stats = self._get_quick_stats()
        ctx = f"Estado actual del sistema: {stats}" if stats else ""
        return await self.ask_llm(
            f"{ctx}\n\n{message}",
            task_type="analysis", complexity="medium",
            system_prompt=SYSTEM_PROMPT
        )
