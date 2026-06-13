# AgentOS v7 — Las 6 mejoras

47 tests pasando · 0 warnings de deprecación · dashboard probado en vivo

## Qué hay de nuevo

| # | Mejora | Archivos |
|---|--------|----------|
| 1 | Suite de tests | `tests/` (47 tests), `pytest.ini` |
| 2 | Manifiesto declarativo | `core/manifest.py` + `manifest.yaml` en cada agente |
| 3 | Watchdog proactivo | `agents/watchdog/resources.py` + agent.py actualizado |
| 4 | Review gate | `core/review_gate.py` + dev_agent actualizado |
| 5 | Dashboard web | `dashboard/app.py` + `dashboard/index.html` |
| 6 | Cron interno | `core/scheduler.py` |

## Wiring en cli/main.py

```python
from pathlib import Path
from core.manifest import load_all
from core.scheduler import Scheduler
from dashboard.app import start_dashboard

# ... después de crear bus, router, manager y arrancar agentes:

manifests = load_all(Path("agents"))
scheduler = Scheduler(message_bus=bus, manifests=manifests)
await scheduler.start()

wd = manager.get_agent("watchdog")
if wd:
    wd.attach(manager)

start_dashboard(manager, scheduler=scheduler, port=8400)
# → abre http://localhost:8400

# al apagar:
await scheduler.stop()
```

## Cómo usar cada pieza

**Tests** — `python -m pytest` (1.7s). Cubren: 14 tests de seguridad del
terminal (inyección, allowlist, secretos, jail), bus, service manager,
manifiestos, scheduler y review gate (7 payloads maliciosos rechazados).

**Manifiesto** — cada agente declara en `manifest.yaml` sus binarios
permitidos, tier de modelo, topics y tareas programadas. Sin manifiesto =
defaults más seguros posibles (cero binarios, cero installs). Para darle
su política al terminal: `manifest.security_policy()`.

**Watchdog proactivo** — además de revivir crasheados, ahora muestrea
RSS/CPU/RAM/disco cada sweep, calcula la tendencia de memoria por regresión
lineal (~10 min de ventana) y publica `topic:watchdog_resource_alert` si
detecta fuga (>2 MB/min sostenido), presión de recursos o un agente cuyos
health-pings se degradan. Nuevo comando de chat: `resources`.

**Review gate** — dev_agent ya lo llama solo. Pipeline: AST → escaneo
estático (eval/exec, shell=True, os.system, sockets, lectura de API keys,
manipulación de la política del terminal) → ruff → import en subproceso
aislado SIN secretos en el env. Si falla, el agente no se instala y el
motivo entra al historial de desarrollo. Falla cerrado.

**Dashboard** — un solo HTML por websocket: mapa de servicios en vivo,
gauges de recursos con la tendencia de RSS, incidentes del watchdog,
jobs del scheduler y uso del LLM. Reconexión automática.

**Scheduler** — lee `schedule:` de los manifiestos y entrega el mensaje por
el bus (el watchdog ve ese tráfico como cualquier otro). Primer disparo
escalonado para no saturar el boot. `pc_performance` ya trae un job cada 30m.
