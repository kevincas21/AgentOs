"""
AgentOS — dashboard/app.py  (Mejora: dashboard web mínimo)

Live web view of the system: service map, watchdog incidents,
resource gauges, scheduler jobs and LLM usage stats.

Zero-config wiring (cli/main.py, after building everything):

    from dashboard.app import start_dashboard
    dash = start_dashboard(manager, scheduler=scheduler, port=8400)
    # → http://localhost:8400

Runs uvicorn inside the existing event loop (no extra process).
"""

import asyncio
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse
    import uvicorn
    AVAILABLE = True
except ImportError:  # pragma: no cover
    AVAILABLE = False

INDEX_HTML = (Path(__file__).parent / "index.html")


def _snapshot(manager, scheduler=None) -> dict:
    """One JSON-safe snapshot of the whole system."""
    snap = {"services": [], "llm": {}, "bus": {}, "incidents": [], "resources": {}, "scheduler": {}}
    try:
        status = manager.status()
        snap["llm"] = status.get("llm_stats", {})
        snap["bus"] = status.get("bus", {})
        snap["services"] = manager.list_agents()
    except Exception as e:
        snap["error"] = str(e)

    # Watchdog extras (if present)
    try:
        wd = manager.get_agent("watchdog")
        if wd:
            snap["incidents"] = list(getattr(wd, "_incidents", []))[-15:]
            res = getattr(wd, "_resources", None)
            if res:
                snap["resources"] = res.report()
            snap["quarantined"] = sorted(getattr(wd, "_quarantined", set()))
    except Exception:
        pass

    if scheduler is not None:
        try:
            snap["scheduler"] = scheduler.status()
        except Exception:
            pass
    return snap


def create_app(manager, scheduler=None) -> "FastAPI":
    app = FastAPI(title="AgentOS Dashboard", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return INDEX_HTML.read_text()

    @app.get("/api/status")
    async def api_status():
        return _snapshot(manager, scheduler)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                await websocket.send_text(json.dumps(_snapshot(manager, scheduler), default=str))
                await asyncio.sleep(2)
        except WebSocketDisconnect:
            pass
        except Exception as e:
            logger.debug(f"[Dashboard] ws closed: {e}")

    return app


async def start_dashboard(manager, scheduler=None, host: str = "127.0.0.1", port: int = 8400):
    """Start the dashboard and WAIT until it's actually listening.
    Returns the asyncio.Task, or raises with the real error if it failed."""
    if not AVAILABLE:
        raise RuntimeError("fastapi/uvicorn no instalados — pip install fastapi uvicorn")
    app = create_app(manager, scheduler)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning", lifespan="off")
    server = uvicorn.Server(config)

    async def _serve_guarded():
        # uvicorn calls sys.exit(1) on bind failure; SystemExit would kill
        # the WHOLE event loop (asyncio re-raises it). Convert it here.
        try:
            await server.serve()
        except SystemExit:
            raise RuntimeError(f"no pudo enlazar el puerto {port} (ocupado)")
        except KeyboardInterrupt:
            pass  # uvicorn re-raises captured Ctrl+C at shutdown — already handled

    task = asyncio.get_running_loop().create_task(_serve_guarded(), name="dashboard")

    # Confirm it's listening (up to 5s) instead of assuming
    for _ in range(50):
        if server.started:
            logger.info(f"[Dashboard] http://{host}:{port}")
            return task
        if task.done():
            try:
                exc = task.exception()
            except BaseException as e:   # uvicorn dies with SystemExit on busy port
                exc = e
            raise RuntimeError(f"el servidor murió al arrancar (¿puerto {port} ocupado?): {exc!r}")
        await asyncio.sleep(0.1)
    task.cancel()
    raise RuntimeError("el servidor no llegó a escuchar en 5s")
