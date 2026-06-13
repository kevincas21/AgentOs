# AgentOS v8 — Orquestador (Nivel 1: Router)

56 tests pasando · ruteo probado: fast-path, LLM, baja confianza, loops

## Qué es
La puerta de entrada única del sistema. Le hablas normal; clasifica tu
intención con un modelo barato y reenvía al agente correcto.

## Archivos nuevos
- agents/orchestrator/           (agent.py, manifest.yaml, knowledge/)
- tests/test_orchestrator.py     (9 tests)
- core/manifest.py               (+campo `examples` para ruteo)
- manifests de dev_agent/watchdog/pc_performance (+ejemplos típicos)

## Uso
- "mi pc va lenta"            → clasifica → [→ pc_performance] ...
- "@watchdog status"          → atajo determinista, cero LLM
- "agentes" / "ayuda"          → tabla de rutas en vivo
- "reload"                     → recarga manifiestos

## Decisiones de diseño (las que acordamos)
- SOLO rutea: cero lógica de negocio dentro.
- Tier low para clasificar — costo por mensaje ≈ centavos de centavo.
- Confianza < 0.6 → te pregunta en vez de adivinar.
- hops >= 4 en context → corta la cadena (anti-loop). El contador viaja
  en context["hops"] y se incrementa en cada forward.
- Se suscribe a topic:agent_created: un agente nuevo de dev_agent es
  ruteable al instante sin reiniciar.
- Es un agente normal: el watchdog lo vigila y lo revive.

## Wiring
Auto-discovery lo registra solo. Para que sea el agente por defecto del
CLI, en cli/main.py donde defines el agente inicial:
    DEFAULT_AGENT = "orchestrator"

## Camino al Nivel 2 (cuando tengas 5+ agentes)
El forward ya propaga hops, routed_by y original_sender en el context —
exactamente el estado que el planificador necesitará para encadenar
agentes con contexto compartido. El Nivel 2 se construye encima sin
tocar lo de hoy.
