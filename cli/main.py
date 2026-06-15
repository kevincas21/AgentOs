#!/usr/bin/env python3
"""
AgentOS CLI — main.py  (v3)

Modes:
  python cli/main.py               → interactive shell (local, no daemon)
  python cli/main.py daemon start  → start background daemon
  python cli/main.py daemon stop   → stop daemon
  python cli/main.py daemon status → daemon health
  python cli/main.py daemon attach → shell that talks to running daemon
  python cli/main.py chat dev      → direct chat with specific agent

The shell auto-detects if a daemon is running and routes through it.
Falls back to local mode if not.
"""

import asyncio, importlib, inspect, json, logging, os, sys, argparse
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from core.agent_base import AgentBase
from core.llm_router import LLMRouter
from core.message_bus import MessageBus
from core.service_manager import ServiceManager
from core.daemon import DaemonClient, daemon_start, daemon_stop, daemon_status
from memory.conversation_memory import Memory
from memory.vector_store import VectorStore

logging.basicConfig(level=logging.WARNING,
                    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("agentos.cli")

# ── ANSI ─────────────────────────────────────────────────────────────────
R="\033[0m"; BOLD="\033[1m"; DIM="\033[2m"
CY="\033[96m"; GR="\033[92m"; YE="\033[93m"; RE="\033[91m"; MA="\033[95m"

def co(t,c): return f"{c}{t}{R}"
def bold(t): return co(t,BOLD)
def dim(t):  return co(t,DIM)

ENV_FILE    = ROOT / ".env"
CONFIG_FILE = ROOT / ".agentos" / "config.json"
AGENTS_DIR  = ROOT / "agents"

BANNER = f"""
{CY}{BOLD}   _                    _    ___  ____
  /_\\  __ _ ___ _ _| |_ / _ \\/ ___|
 / _ \\/ _` / -_) ' \\  _| (_) \\__ \\
/_/ \\_\\__, \\___|_||_\\__|\\___/|___/
      |___/{R}{DIM}  AI Agent Operating System v0.3{R}
"""

_alert_queue: asyncio.Queue = asyncio.Queue()


# ══════════════════════════════════════════════════════════════════════════
#  SETUP WIZARD
# ══════════════════════════════════════════════════════════════════════════

def run_setup_wizard() -> dict:
    print(BANNER)
    print(bold("  Bienvenido a AgentOS — Configuración inicial\n"))

    print(f"""  {bold('¿Cómo quieres correr el LLM?')}

  {co('1',CY)} ☁️  Anthropic Claude  {dim('(recomendado)')}
  {co('2',CY)} ☁️  OpenAI GPT
  {co('3',CY)} 🏠 Ollama local       {dim('(gratis, sin internet)')}
  {co('4',CY)} 🔀 Híbrido            {dim('(local simple, cloud complejo)')}
""")
    while True:
        c = input(co("  Elige [1-4]: ", BOLD)).strip()
        if c in "1234": break

    pm = {"1":"anthropic","2":"openai","3":"ollama","4":"anthropic"}
    provider = pm[c]
    env = [f"AGENTOS_LLM_PROVIDER={provider}",
           f"AGENTOS_LLM_FALLBACK={'true' if c=='4' else 'false'}"]

    if c in ("1","4"):
        print(f"\n  {bold('Anthropic API Key')}  {dim('→ console.anthropic.com')}")
        k = input(co("  ANTHROPIC_API_KEY: ", BOLD)).strip()
        if k: env.append(f"ANTHROPIC_API_KEY={k}")

    if c in ("2","4"):
        print(f"\n  {bold('OpenAI API Key')}  {dim('(también para embeddings reales)')}")
        k = input(co("  OPENAI_API_KEY: ", BOLD)).strip()
        if k: env.append(f"OPENAI_API_KEY={k}")
        print(f"  {dim('Con esta key, la memoria vectorial usará text-embedding-3-small ✓')}")

    if c in ("3","4"):
        url = input(co("  OLLAMA_URL [enter=http://localhost:11434]: ", BOLD)).strip()
        env.append(f"OLLAMA_URL={url or 'http://localhost:11434'}")

    env.append(f"AGENTOS_WORKSPACE={ROOT}")
    ENV_FILE.write_text("\n".join(env)+"\n")
    print(co("  ✓ .env guardado", GR))

    # Daemon choice
    print(f"\n  {bold('¿Iniciar como daemon en background?')}")
    print(f"  {dim('El daemon mantiene los agentes activos aunque cierres el terminal.')}")
    use_daemon = input(co("  ¿Usar daemon? [Y/n]: ", BOLD)).strip().lower() in ("","y","yes")

    # Which agents
    available = discover_agent_classes()
    print(f"\n  {bold('¿Qué agentes activar?')}")
    activated = []
    for cls in available:
        ans = input(co(f"  [Y/n] {cls.NAME:20} — {cls.DESCRIPTION[:45]}: ", BOLD)).strip().lower()
        if ans in ("","y","yes"):
            activated.append(cls.NAME)
            print(co(f"      ✓ {cls.NAME}", GR))

    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps({
        "activated_agents": activated,
        "use_daemon": use_daemon,
        "version": "0.3.0"
    }, indent=2))

    print(co("\n  ✓ Configurado. Iniciando...\n", GR+BOLD))
    return {"activated": activated, "use_daemon": use_daemon}


# ══════════════════════════════════════════════════════════════════════════
#  AGENT DISCOVERY
# ══════════════════════════════════════════════════════════════════════════

def discover_agent_classes() -> list[type]:
    found = []
    if not AGENTS_DIR.exists():
        return found
    for d in sorted(AGENTS_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("_"): continue
        if not (d / "agent.py").exists(): continue
        try:
            mp = f"agents.{d.name}.agent"
            if mp in sys.modules: del sys.modules[mp]
            mod = importlib.import_module(mp)
            for _, obj in inspect.getmembers(mod, inspect.isclass):
                if issubclass(obj, AgentBase) and obj is not AgentBase and obj.__module__ == mp:
                    found.append(obj)
                    break
        except Exception as e:
            logger.warning(f"[Discovery] {d.name}: {e}")
    return found


# ══════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════

def load_env():
    if not ENV_FILE.exists(): return
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

def load_config() -> dict:
    if not CONFIG_FILE.exists():
        return {"activated_agents": ["dev_agent"], "use_daemon": False}
    try:    return json.loads(CONFIG_FILE.read_text())
    except: return {"activated_agents": ["dev_agent"], "use_daemon": False}

async def _global_alert(msg):
    await _alert_queue.put(f"{co('⚠ ALERTA', YE)} [{msg.sender}] {msg.content}")

def _flush_alerts():
    while not _alert_queue.empty():
        try:   print(f"\n  {_alert_queue.get_nowait()}")
        except: break


# ══════════════════════════════════════════════════════════════════════════
#  DAEMON SHELL (routes to running daemon via socket)
# ══════════════════════════════════════════════════════════════════════════

async def daemon_shell(client: DaemonClient, default_agent: str):
    """Interactive shell that proxies all commands to the background daemon."""
    print(f"\n{co('  AgentOS Shell', CY+BOLD)} {dim('— conectado al daemon')}")
    print(f"  {dim('Agente activo: '+default_agent+'  |  help para comandos  |  exit para salir')}\n")
    current = default_agent

    while True:
        _flush_alerts()
        try:
            user_input = input(
                f"  {co(f'[{current}]', GR+BOLD)} {co('›', BOLD)} "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{dim('  Desconectado del daemon (sigue corriendo en background).')}\n")
            break

        if not user_input: continue
        cmd = user_input.lower(); tok = user_input.split()

        if cmd in ("exit","quit","q","detach"):
            print(f"\n{dim('  Sesión terminada. El daemon sigue corriendo.')}\n")
            break

        if cmd == "help":          _print_help(daemon=True); continue
        if cmd == "agents":        await _daemon_agents(client); continue
        if cmd == "status":        await _daemon_status_cmd(client); continue
        if cmd == "bus":           await _daemon_bus(client); continue

        if cmd.startswith("switch ") and len(tok) > 1:
            current = tok[1]
            print(co(f"  ✓ Hablando con {current}", GR)); continue

        if cmd.startswith("start ") and len(tok) > 1:
            ok = await client.start_agent(tok[1])
            print(co(f"  ✓ {tok[1]} iniciado", GR) if ok else co("  ✗ Error", RE)); continue

        if cmd.startswith("stop ") and len(tok) > 1:
            ok = await client.stop_agent(tok[1])
            print(co(f"  ✓ {tok[1]} detenido", GR) if ok else co("  ✗ Error", RE)); continue

        if cmd.startswith("create agent ") and len(user_input) > 13:
            desc = user_input[13:]
            print(f"  {dim('Creando agente...')} ", end="", flush=True)
            resp = await client.chat("dev_agent", f"Crea un agente: {desc}")
            print(f"\n  {co('dev_agent', CY+BOLD)}: {resp}\n"); continue

        if cmd == "daemon stop":
            await client.shutdown()
            print(co("  ✓ Daemon detenido.", GR)); break

        # Default: chat
        print(f"  {dim('Procesando...')}", end="\r", flush=True)
        resp = await client.chat(current, user_input)
        print(" " * 30, end="\r")
        print(f"\n  {co(current, CY+BOLD)}: {resp}\n")


# ══════════════════════════════════════════════════════════════════════════
#  LOCAL SHELL (in-process, no daemon)
# ══════════════════════════════════════════════════════════════════════════

async def local_shell(manager: ServiceManager, default_agent: str):
    """Interactive shell with local in-process service manager."""
    print(f"\n{co('  AgentOS Shell', CY+BOLD)} {dim('— modo local (sin daemon)')}")
    print(f"  {dim('help para comandos · exit para salir · daemon start para modo persistente')}\n")
    current = default_agent
    session_start = datetime.now()

    while True:
        _flush_alerts()
        running = [a["name"] for a in manager.list_agents() if a.get("status") == "running"]
        acolor = GR if current in running else RE
        try:
            user_input = input(
                f"  {co(f'[{current}]', acolor+BOLD)} {co('›', BOLD)} "
            ).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{dim('  Apagando AgentOS...')}\n"); break

        if not user_input: continue
        cmd = user_input.lower(); tok = user_input.split()

        if cmd in ("exit","quit","q"):
            print(f"\n{dim('  Goodbye.')}\n"); break

        if cmd == "help":    _print_help(daemon=False); continue
        if cmd == "clear":   os.system("clear" if os.name!="nt" else "cls"); continue
        if cmd == "agents":  _print_agents(manager); continue
        if cmd == "status":  _print_status(manager, session_start); continue
        if cmd == "reload":
            new = discover_agent_classes()
            for c in new: manager.register_class(c)
            print(co(f"  ✓ {len(new)} agentes descubiertos", GR)); continue

        if cmd == "bus":
            s = manager.message_bus.status()
            print(f"\n  {bold('Message Bus')}")
            print(f"  Agentes:      {co(', '.join(s['registered_agents']), CY)}")
            print(f"  Mensajes:     {s['message_count']}")
            print(f"  Suscripciones:{s['topic_subscriptions']}")
            print(f"  Cola eventos: {s['queue_size']}\n"); continue

        if cmd == "memory":
            mem = getattr(manager, '_memory', None)
            if mem and mem.vector:
                st = mem.vector.stats()
                print(f"\n  {bold('Memoria Vectorial')}")
                print(f"  Provider:    {co(st['provider'], CY)}")
                print(f"  Dims:        {st['dims']}")
                print(f"  Colecciones: {st['collections']}")
                print(f"  Total docs:  {st['total_docs']}\n")
            continue

        if cmd == "history":
            for m in manager.message_bus.history(last_n=12):
                ts = m["timestamp"][:19]
                ev = co(" [event]", MA) if m.get("is_event") else ""
                ct = m["content"][:55]+("…" if len(m["content"])>55 else "")
                print(f"  {dim(ts)}  {co(m['sender'],CY)}→{co(m['target'],YE)}{ev}: {ct}")
            print(); continue

        if cmd.startswith("switch ") and len(tok) > 1:
            t = tok[1]
            if t in running:
                current = t; print(co(f"  ✓ Ahora con {current}", GR))
            else:
                avail = [a["name"] for a in manager.list_agents()]
                if t in avail:
                    print(f"  {dim(f'{t} registrado pero no iniciado. Usa: start {t}')}")
                else:
                    print(co(f"  ✗ {t} no encontrado", RE))
            continue

        if cmd.startswith("start ") and len(tok) > 1:
            print(f"  {dim(f'Iniciando {tok[1]}...')}", end="\r")
            ok = await manager.start_agent(tok[1])
            print(co(f"  ✓ {tok[1]} iniciado         ", GR) if ok else co("  ✗ Falló",RE))
            if ok and not running: current = tok[1]
            continue

        if cmd.startswith("stop ") and len(tok) > 1:
            ok = await manager.stop_agent(tok[1])
            print(co(f"  ✓ {tok[1]} detenido",GR) if ok else co("  ✗ Error",RE))
            if tok[1] == current:
                rem = [a for a in running if a != tok[1]]
                current = rem[0] if rem else "dev_agent"
                print(f"  {dim(f'Cambiado a: {current}')}")
            continue

        if cmd.startswith("create agent ") and len(user_input) > 13:
            desc = user_input[13:]
            if "dev_agent" in running:
                print(f"  {dim('Creando agente...')} {co('(dev_agent)', CY)}")
                resp = await manager.chat("dev_agent", f"Crea un agente: {desc}")
                print(f"\n  {co('dev_agent', CY+BOLD)}: {resp}\n")
                new = discover_agent_classes()
                for c in new: manager.register_class(c)
            else:
                print(co("  ✗ dev_agent no está corriendo", RE))
            continue

        if cmd == "daemon start":
            cfg = load_config()
            daemon_start(cfg)
            continue

        if cmd == "daemon stop":
            daemon_stop(); continue

        if cmd == "daemon status":
            ds = daemon_status()
            color = GR if ds["running"] else DIM
            pid_part = f" (pid={ds['pid']})" if ds.get("pid") else ""
            print(co(f"  Daemon: {'running' if ds['running'] else 'stopped'}{pid_part}", color)); continue

        # Chat
        if current not in running:
            print(co(f"  ✗ {current} no está corriendo. Usa: start {current}", RE)); continue

        print(f"  {dim('Procesando...')}", end="\r", flush=True)
        try:
            resp = await manager.chat(current, user_input)
            print(" " * 30, end="\r")
            print(f"\n  {co(current, CY+BOLD)}: {resp}\n")
            if current == "dev_agent" and ("creado" in resp or "created" in resp):
                new = discover_agent_classes()
                for c in new: manager.register_class(c)
        except Exception as e:
            print(" " * 30, end="\r")
            print(co(f"  ✗ Error: {e}", RE))


# ── Print helpers ─────────────────────────────────────────────────────────

def _print_help(daemon: bool):
    mode = "daemon" if daemon else "local"
    print(f"""
  {bold(f'AgentOS Shell ({mode} mode)')}

  {co('help',CY)}                   Este mensaje
  {co('agents',CY)}                 Lista agentes y estado
  {co('switch <agent>',CY)}         Cambiar agente activo
  {co('start <agent>',CY)}          Iniciar un agente
  {co('stop <agent>',CY)}           Detener un agente
  {co('create agent <desc>',CY)}    Crear nuevo agente via dev_agent
  {co('bus',CY)}                    Estado del message bus
  {co('memory',CY)}                 Estadísticas de memoria vectorial
  {co('history',CY)}                Últimos mensajes del bus
  {co('status',CY)}                 Estado general del sistema
  {co('daemon start',CY)}           Iniciar daemon en background
  {co('daemon stop',CY)}            Detener daemon
  {co('daemon status',CY)}          Estado del daemon
  {co('reload',CY)}                 Re-descubrir agentes en disco
  {co('exit',CY)}                   Salir{'  (daemon sigue corriendo)' if daemon else ''}

  {bold('Ejemplos de conversación:')}
  {dim('› Crea un agente de ventas que gestione leads')}
  {dim('› Optimiza mi PC para jugar Fortnite')}
  {dim('› Muéstrame el uso de CPU y RAM')}
  {dim('› Lee core/agent_base.py y explícalo')}
  {dim('› Corre los tests')}
""")

def _print_agents(manager):
    print(f"\n  {bold('Agentes:')}")
    for a in manager.list_agents():
        st = a.get("status","stopped")
        c  = GR if st=="running" else DIM
        print(co(f"  • {a['name']:22}{st:10}| reqs:{a.get('request_count',0):3} | {a.get('description','')[:40]}", c))
    print()

def _print_status(manager, session_start):
    up = datetime.now() - session_start
    s  = manager.status()
    bus = s["bus"]; llm = s["llm_stats"]
    mem = getattr(manager, '_memory', None)
    vs  = mem.vector.stats() if (mem and mem.vector) else {}
    print(f"\n  {bold('AgentOS Status')}  {dim(str(up).split('.')[0])}")
    print(f"  LLM:    {co(llm['primary_provider'],CY)} | anthropic={llm.get('anthropic',0)} openai={llm.get('openai',0)} ollama={llm.get('ollama',0)}")
    print(f"  Bus:    {len(bus['registered_agents'])} agentes | {bus['message_count']} msgs | {bus['topic_subscriptions']} subs")
    if vs: print(f"  Vector: {co(vs.get('provider','?'),CY)} {vs.get('dims','?')}dims | {vs.get('total_docs',0)} docs")
    _print_agents(manager)

async def _daemon_agents(client):
    agents = await client.list_agents()
    print(f"\n  {bold('Agentes (daemon):')}")
    for a in agents:
        st = a.get("status","stopped")
        c  = GR if st=="running" else DIM
        print(co(f"  • {a['name']:22}{st:10}| {a.get('description','')[:40]}", c))
    print()

async def _daemon_status_cmd(client):
    st = await client.status()
    if st:
        bus = st.get("bus", {}); llm = st.get("llm_stats", {})
        print(f"\n  {bold('Daemon Status')}")
        print(f"  LLM:  {llm.get('primary_provider','?')}")
        print(f"  Bus:  {len(bus.get('registered_agents',[]))} agentes | {bus.get('message_count',0)} msgs")
    else:
        print(co("  ✗ No se pudo obtener estado del daemon", RE))

async def _daemon_bus(client):
    st = await client.status()
    if st:
        bus = st.get("bus", {})
        print(f"\n  {bold('Bus (daemon):')}")
        print(f"  Agentes: {', '.join(bus.get('registered_agents', []))}")
        print(f"  Msgs:    {bus.get('message_count', 0)}")
        print(f"  Subs:    {bus.get('topic_subscriptions', 0)}\n")


# ══════════════════════════════════════════════════════════════════════════
#  BOOTSTRAP
# ══════════════════════════════════════════════════════════════════════════

async def main():
    parser = argparse.ArgumentParser(description="AgentOS v0.8")
    parser.add_argument("--skip-setup", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-dashboard", action="store_true", help="arrancar sin dashboard web")
    parser.add_argument("--dashboard-port", type=int, default=8400)
    parser.add_argument("cmd1", nargs="?", help="daemon | chat")
    parser.add_argument("cmd2", nargs="?", help="start | stop | status | attach | <agent_name>")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # ── Daemon sub-commands ────────────────────────────────────────────
    if args.cmd1 == "daemon":
        load_env()
        cfg = load_config()
        if args.cmd2 == "start":
            daemon_start(cfg); return
        if args.cmd2 == "stop":
            daemon_stop(); return
        if args.cmd2 == "status":
            ds = daemon_status()
            pid_part = f" pid={ds['pid']}" if ds.get("pid") else ""
            print(co(f"Daemon {'running' if ds['running'] else 'stopped'}{pid_part}",
                     GR if ds["running"] else DIM))
            return
        if args.cmd2 == "attach":
            client = DaemonClient()
            if not client.is_running():
                print(co("  ✗ No hay daemon corriendo. Usa: python cli/main.py daemon start", RE))
                return
            ok = await client.ping()
            if not ok:
                print(co("  ✗ Daemon no responde.", RE)); return
            await daemon_shell(client, "dev_agent")
            return

    # ── Setup if needed ────────────────────────────────────────────────
    needs_setup = not ENV_FILE.exists() or not CONFIG_FILE.exists()
    if needs_setup and not args.skip_setup:
        run_setup_wizard()

    load_env()
    cfg = load_config()

    # ── Check if daemon is running → attach to it ──────────────────────
    client = DaemonClient()
    if client.is_running():
        ok = await client.ping()
        if ok:
            print(BANNER)
            print(co(f"  ✓ Daemon activo (pid={client.pid()}) — conectando...", GR))
            default = args.cmd2 if args.cmd1 == "chat" and args.cmd2 else "dev_agent"
            await daemon_shell(client, default)
            return
        else:
            print(co("  ⚠ Daemon PID existe pero no responde — iniciando modo local", YE))

    # ── Local mode ─────────────────────────────────────────────────────
    if not needs_setup: print(BANNER)

    print(f"  {dim('Inicializando modo local...')}")

    vector  = VectorStore(persist_dir=ROOT/".agentos"/"vectors",
                          openai_api_key=os.getenv("OPENAI_API_KEY"))
    memory  = Memory(persist=True, vector_store=vector)
    router  = LLMRouter.from_env()
    bus     = MessageBus()
    manager = ServiceManager(router, bus, memory)
    manager._memory = memory

    bus.on("topic:system_alert", _global_alert)
    await bus.start()

    all_cls = discover_agent_classes()
    for cls in all_cls: manager.register_class(cls)
    print(co(f"  ✓ Descubiertos: {', '.join(c.NAME for c in all_cls)}", GR))

    activated = cfg.get("activated_agents", ["dev_agent"])
    # v8: el sistema completo necesita estos tres siempre activos
    for core_agent in ("watchdog", "orchestrator"):
        if core_agent in [c.NAME for c in all_cls] and core_agent not in activated:
            activated.append(core_agent)
    for name in activated:
        ok = await manager.start_agent(name)
        print(f"  {co('✓',GR) if ok else co('✗',RE)} {name}")

    # ── v8: manifiestos + scheduler + watchdog + dashboard ─────────────
    from core.manifest import load_all
    from core.scheduler import Scheduler
    manifests = load_all(ROOT / "agents")
    scheduler = Scheduler(message_bus=bus, manifests=manifests)
    await scheduler.start()
    if scheduler.jobs():
        print(co(f"  ✓ Scheduler: {len(scheduler.jobs())} tarea(s) programada(s)", GR))

    wd = manager.get_agent("watchdog")
    if wd and hasattr(wd, "attach"):
        wd.attach(manager)
        print(co("  ✓ Watchdog vigilando el sistema", GR))

    dash_task = None
    if not args.no_dashboard:
        from dashboard.app import start_dashboard
        last_err = None
        for port_try in range(args.dashboard_port, args.dashboard_port + 10):
            try:
                dash_task = await start_dashboard(manager, scheduler=scheduler, port=port_try)
                extra = "" if port_try == args.dashboard_port else co(f"  (el {args.dashboard_port} estaba ocupado)", YE)
                print(co(f"  ✓ Dashboard: http://127.0.0.1:{port_try}", GR) + extra)
                break
            except Exception as e:
                last_err = e
        else:
            print(co(f"  ✗ Dashboard NO arrancó: {last_err}", RE))
            print(co("    → instala deps con: pip install fastapi uvicorn", YE))

    providers = router.available_providers()
    vs_stats  = vector.stats()
    print(co(f"  ✓ LLM: {', '.join(providers)}", GR))
    print(co(f"  ✓ Embeddings: {vs_stats['provider']} ({vs_stats['dims']} dims)", GR))

    running = [a["name"] for a in manager.list_agents() if a.get("status")=="running"]
    if not running:
        print(co("  ✗ No hay agentes activos.", RE))
        await bus.stop(); return

    default = args.cmd2 if args.cmd1 == "chat" and args.cmd2 in running else \
              ("orchestrator" if "orchestrator" in running else
               "dev_agent" if "dev_agent" in running else running[0])

    print(f"\n  {bold('Listo.')} Agente activo: {co(default, CY+BOLD)} · {co('help',CY)} para comandos\n")
    if not client.is_running():
        print(f"  {dim('Tip: escribe daemon start para mantener agentes activos en background')}\n")

    try:
        await local_shell(manager, default)
    finally:
        print(f"  {dim('Deteniendo servicios...')}")
        try:
            await scheduler.stop()
        except Exception:
            pass
        if dash_task:
            dash_task.cancel()
        await manager.stop_all()
        await bus.stop()
        print(co("  ✓ AgentOS apagado.", GR))


def run() -> None:
    """Synchronous entry point for the `agentos` console script."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
