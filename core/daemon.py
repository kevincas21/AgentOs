"""
AgentOS — core/daemon.py
Background daemon that keeps agents alive independently of the CLI.

Architecture:
  agentos daemon start    → forks a background process, writes PID to .agentos/daemon.pid
  agentos daemon stop     → reads PID, sends SIGTERM, waits
  agentos daemon status   → reads PID, checks if alive
  CLI attaches to daemon  → communicates via Unix socket (.agentos/daemon.sock)

The daemon:
  - Loads and starts all configured agents
  - Runs the message bus
  - Listens on a Unix socket for CLI commands (start/stop/chat/status)
  - Auto-restarts crashed agents (with backoff)
  - Writes structured logs to .agentos/daemon.log
"""

import asyncio
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger("agentos.daemon")

AGENTOS_DIR  = Path(".agentos")
PID_FILE     = AGENTOS_DIR / "daemon.pid"
SOCK_FILE    = AGENTOS_DIR / "daemon.sock"
LOG_FILE     = AGENTOS_DIR / "daemon.log"

MAX_RESTART_ATTEMPTS = 5
RESTART_BACKOFF      = [2, 5, 10, 30, 60]  # seconds between restarts


# ══════════════════════════════════════════════════════════════════════════
#  DAEMON PROCESS
# ══════════════════════════════════════════════════════════════════════════

class AgentOSDaemon:
    """
    The background process. Runs the full AgentOS system independently
    of any CLI session. Listens for commands via Unix socket.
    """

    def __init__(self, config: dict):
        self.config         = config
        self.manager        = None
        self._server        = None
        self._running       = False
        self._restart_counts: dict[str, int] = {}
        self._crash_times:   dict[str, list]  = {}

    async def start(self):
        """Boot the daemon: start agents, open socket."""
        AGENTOS_DIR.mkdir(exist_ok=True)
        self._setup_logging()

        logger.info(f"AgentOS Daemon starting (pid={os.getpid()})")

        # Write PID
        PID_FILE.write_text(str(os.getpid()))

        # Setup signal handlers
        loop = asyncio.get_event_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, lambda: asyncio.create_task(self.shutdown()))

        # Bootstrap core
        await self._bootstrap()

        # Start socket server
        await self._start_socket_server()

        self._running = True
        logger.info("AgentOS Daemon ready — listening on socket")

        # Keep alive
        try:
            while self._running:
                await asyncio.sleep(5)
                await self._health_check()
        except asyncio.CancelledError:
            pass
        finally:
            await self.shutdown()

    async def _bootstrap(self):
        """Import and start all components."""
        sys.path.insert(0, str(Path(__file__).parent.parent))

        from core.llm_router import LLMRouter
        from core.message_bus import MessageBus
        from core.service_manager import ServiceManager
        from memory.conversation_memory import Memory
        from memory.vector_store import VectorStore

        vector = VectorStore(
            persist_dir=AGENTOS_DIR / "vectors",
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )
        memory  = Memory(persist=True, vector_store=vector)
        router  = LLMRouter.from_env()
        bus     = MessageBus()
        self.manager = ServiceManager(router, bus, memory)
        self.manager._memory = memory

        # Subscribe to alerts
        bus.on("topic:system_alert", self._on_alert)
        bus.on("topic:agent_failed", self._on_agent_failed)

        await bus.start()

        # Auto-discover agents
        import importlib, inspect
        from core.agent_base import AgentBase

        agents_dir = Path(__file__).parent.parent / "agents"
        for d in sorted(agents_dir.iterdir()):
            if d.is_dir() and not d.name.startswith("_") and (d / "agent.py").exists():
                try:
                    mod = importlib.import_module(f"agents.{d.name}.agent")
                    for _, cls in inspect.getmembers(mod, inspect.isclass):
                        if issubclass(cls, AgentBase) and cls is not AgentBase:
                            self.manager.register_class(cls)
                            break
                except Exception as e:
                    logger.warning(f"Could not load agent {d.name}: {e}")

        # Start configured agents
        for name in self.config.get("activated_agents", ["dev_agent"]):
            ok = await self.manager.start_agent(name)
            logger.info(f"  {'✓' if ok else '✗'} {name}")

    # ── Unix socket server ────────────────────────────────────────────────

    async def _start_socket_server(self):
        if SOCK_FILE.exists():
            SOCK_FILE.unlink()
        self._server = await asyncio.start_unix_server(
            self._handle_connection, path=str(SOCK_FILE)
        )
        SOCK_FILE.chmod(0o600)

    async def _handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        """Handle a single CLI command over the socket."""
        try:
            raw = await asyncio.wait_for(reader.read(65536), timeout=30)
            cmd = json.loads(raw.decode())
            response = await self._dispatch_command(cmd)
            writer.write(json.dumps(response).encode())
            await writer.drain()
        except Exception as e:
            error_resp = json.dumps({"ok": False, "error": str(e)})
            writer.write(error_resp.encode())
            await writer.drain()
        finally:
            writer.close()

    async def _dispatch_command(self, cmd: dict) -> dict:
        action = cmd.get("action", "")

        if action == "ping":
            return {"ok": True, "pong": True, "pid": os.getpid()}

        if action == "status":
            return {"ok": True, "status": self.manager.status()}

        if action == "chat":
            agent  = cmd.get("agent", "dev_agent")
            msg    = cmd.get("message", "")
            ctx    = cmd.get("context", {})
            result = await self.manager.chat(agent, msg, ctx)
            return {"ok": True, "response": result}

        if action == "start":
            name = cmd.get("agent", "")
            ok   = await self.manager.start_agent(name)
            return {"ok": ok, "agent": name}

        if action == "stop":
            name = cmd.get("agent", "")
            ok   = await self.manager.stop_agent(name)
            return {"ok": ok, "agent": name}

        if action == "list":
            return {"ok": True, "agents": self.manager.list_agents()}

        if action == "shutdown":
            asyncio.create_task(self.shutdown())
            return {"ok": True, "message": "Daemon shutting down"}

        return {"ok": False, "error": f"Unknown action: {action}"}

    # ── Health check + auto-restart ───────────────────────────────────────

    async def _health_check(self):
        """Check all services; restart crashed ones with backoff."""
        for svc in self.manager.list_agents():
            name   = svc["name"]
            status = svc.get("status", "stopped")

            if status == "crashed":
                count = self._restart_counts.get(name, 0)
                if count >= MAX_RESTART_ATTEMPTS:
                    logger.error(f"[Daemon] {name} exceeded max restarts ({MAX_RESTART_ATTEMPTS})")
                    continue

                wait = RESTART_BACKOFF[min(count, len(RESTART_BACKOFF) - 1)]
                times = self._crash_times.get(name, [])
                if times and (time.time() - times[-1]) < wait:
                    continue  # still in backoff window

                logger.warning(f"[Daemon] Restarting crashed agent: {name} (attempt {count+1})")
                ok = await self.manager.restart_agent(name)
                self._restart_counts[name] = count + 1
                self._crash_times.setdefault(name, []).append(time.time())
                logger.info(f"[Daemon] Restart {'succeeded' if ok else 'failed'}: {name}")

    async def _on_alert(self, msg):
        logger.warning(f"[ALERT] {msg.content}")

    async def _on_agent_failed(self, msg):
        logger.error(f"[AGENT FAILED] {msg.content}")

    async def shutdown(self):
        logger.info("[Daemon] Shutting down...")
        self._running = False
        await self.manager.stop_all()
        await self.manager.message_bus.stop()
        if self._server:
            self._server.close()
        if SOCK_FILE.exists():
            SOCK_FILE.unlink()
        if PID_FILE.exists():
            PID_FILE.unlink()
        logger.info("[Daemon] Stopped.")

    def _setup_logging(self):
        AGENTOS_DIR.mkdir(exist_ok=True)
        fh = logging.FileHandler(LOG_FILE)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
        ))
        logging.getLogger().addHandler(fh)
        logging.getLogger().setLevel(logging.INFO)


# ══════════════════════════════════════════════════════════════════════════
#  DAEMON CLIENT — used by CLI to talk to running daemon
# ══════════════════════════════════════════════════════════════════════════

class DaemonClient:
    """
    Thin client the CLI uses to talk to a running daemon.
    Falls back gracefully if no daemon is running.
    """

    def __init__(self, sock_path: Path = SOCK_FILE):
        self.sock = sock_path

    def is_running(self) -> bool:
        if not PID_FILE.exists():
            return False
        try:
            pid = int(PID_FILE.read_text().strip())
            os.kill(pid, 0)  # signal 0 = existence check
            return True
        except (ValueError, ProcessLookupError, PermissionError):
            return False

    def pid(self) -> Optional[int]:
        try:
            return int(PID_FILE.read_text().strip()) if PID_FILE.exists() else None
        except ValueError:
            return None

    async def send(self, command: dict, timeout: float = 30.0) -> dict:
        """Send a command to the daemon and return the response."""
        if not self.sock.exists():
            return {"ok": False, "error": "Daemon socket not found. Is the daemon running?"}
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self.sock)), timeout=5.0
            )
            writer.write(json.dumps(command).encode())
            await writer.drain()
            writer.write_eof()

            raw = await asyncio.wait_for(reader.read(1048576), timeout=timeout)
            writer.close()
            return json.loads(raw.decode())
        except asyncio.TimeoutError:
            return {"ok": False, "error": "Daemon timeout"}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    async def ping(self) -> bool:
        r = await self.send({"action": "ping"}, timeout=3.0)
        return r.get("pong", False)

    async def chat(self, agent: str, message: str, context: dict = None) -> str:
        r = await self.send({
            "action": "chat", "agent": agent,
            "message": message, "context": context or {}
        })
        return r.get("response", r.get("error", "No response"))

    async def status(self) -> dict:
        r = await self.send({"action": "status"})
        return r.get("status", {})

    async def list_agents(self) -> list:
        r = await self.send({"action": "list"})
        return r.get("agents", [])

    async def start_agent(self, name: str) -> bool:
        r = await self.send({"action": "start", "agent": name})
        return r.get("ok", False)

    async def stop_agent(self, name: str) -> bool:
        r = await self.send({"action": "stop", "agent": name})
        return r.get("ok", False)

    async def shutdown(self):
        await self.send({"action": "shutdown"})


# ══════════════════════════════════════════════════════════════════════════
#  DAEMON MANAGEMENT FUNCTIONS (called from CLI)
# ══════════════════════════════════════════════════════════════════════════

def daemon_start(config: dict) -> bool:
    """Fork and start the daemon as a background process."""
    if DaemonClient().is_running():
        print("  Daemon already running.")
        return False

    # Double-fork to fully detach from terminal
    try:
        pid = os.fork()
        if pid > 0:
            # Parent: wait briefly then check
            time.sleep(1.0)
            client = DaemonClient()
            if client.is_running():
                print(f"  ✓ Daemon started (pid={client.pid()})")
                return True
            else:
                print("  ✗ Daemon failed to start. Check .agentos/daemon.log")
                return False
    except AttributeError:
        # Windows — no fork(), use subprocess instead
        return _daemon_start_subprocess(config)

    # Child process
    os.setsid()  # new session
    try:
        pid2 = os.fork()
        if pid2 > 0:
            os._exit(0)  # intermediate parent exits
    except AttributeError:
        pass

    # Grandchild: run the daemon
    sys.stdin  = open(os.devnull, "r")
    sys.stdout = open(LOG_FILE, "a")
    sys.stderr = sys.stdout

    _load_env()
    asyncio.run(AgentOSDaemon(config).start())
    os._exit(0)


def _daemon_start_subprocess(config: dict) -> bool:
    """Windows fallback — start daemon as subprocess."""
    import subprocess
    script = Path(__file__).parent.parent / "cli" / "daemon_runner.py"
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
        start_new_session=True,
    )
    time.sleep(1.5)
    return DaemonClient().is_running()


def daemon_stop() -> bool:
    """Send SIGTERM to the daemon."""
    client = DaemonClient()
    if not client.is_running():
        print("  Daemon is not running.")
        return False
    pid = client.pid()
    try:
        os.kill(pid, signal.SIGTERM)
        # Wait up to 5s for clean shutdown
        for _ in range(10):
            time.sleep(0.5)
            if not client.is_running():
                print(f"  ✓ Daemon stopped (was pid={pid})")
                return True
        os.kill(pid, signal.SIGKILL)
        print(f"  ✓ Daemon killed (pid={pid})")
        return True
    except ProcessLookupError:
        print("  Daemon was not running.")
        PID_FILE.unlink(missing_ok=True)
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def daemon_status() -> dict:
    client = DaemonClient()
    if not client.is_running():
        return {"running": False, "pid": None}
    return {"running": True, "pid": client.pid(), "sock": str(SOCK_FILE)}


def _load_env():
    env_file = Path(".env")
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())
