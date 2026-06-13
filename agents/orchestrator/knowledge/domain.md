# Orchestrator — Domain Knowledge

## Mission
Route, never work. The orchestrator owns ZERO business logic.

## Rules
- @mention → deterministic forward, no LLM call.
- Classification: tier-low model, manifest table (description + examples).
- confidence < 0.6 → ask the user, never guess.
- hops >= 4 → refuse (loop protection). The counter travels in context["hops"].
- Unknown target → list available agents + suggest dev_agent.
- Reload routing table on `reload` or topic:agent_created.
