# AgentOS

**AI Agent Operating System** — run AI agents as services on your machine, communicate between them, and let them create each other.

## Concept

```
Your PC
├── dev_agent        ← Creates and manages other agents
├── pc_performance   ← Optimizes system resources
├── web_server       ← Manages web servers
└── ...              ← Whatever you build next
```

Each agent is a **service**: it starts, runs, receives messages, and can talk to other agents through a message bus — completely decoupled.

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/kevincas21/agentOS
cd agentOS
pip install -r requirements.txt

# 2. Launch (setup wizard runs automatically on first start)
python cli/main.py
```

The setup wizard will ask:
- ☁️ Cloud LLM (Anthropic / OpenAI) or 🏠 Local (Ollama)?
- Your API key
- Which agents to activate

## First Session

```
  [dev_agent] › Create a new agent called Sales Agent that manages leads

  dev_agent: ✓ Agent sales_agent created!
             Files created:
               • agents/sales_agent/__init__.py
               • agents/sales_agent/agent.py
               • agents/sales_agent/knowledge/domain.md
```

## Architecture

```
agentOS/
├── core/
│   ├── agent_base.py       # Base class every agent inherits
│   ├── llm_router.py       # Routes to Anthropic / OpenAI / Ollama
│   ├── message_bus.py      # Pub/sub between agents
│   └── service_manager.py  # Start / stop / restart agents
│
├── memory/
│   └── conversation_memory.py  # Key-value + conversation history
│
├── tools/
│   ├── filesystem.py       # Safe file read/write
│   └── terminal.py         # Safe command execution
│
├── agents/
│   └── dev_agent/          # The meta-agent that creates others
│       ├── agent.py
│       └── knowledge/      # Framework docs the agent reads
│
└── cli/
    └── main.py             # Entry point
```

## Creating an Agent Manually

```python
from core.agent_base import AgentBase

class SalesAgent(AgentBase):
    NAME = "sales_agent"
    DESCRIPTION = "Manages sales leads and pipeline"
    VERSION = "0.1.0"
    TOOLS = ["filesystem"]
    CAPABILITIES = [
        "Track and qualify leads",
        "Generate follow-up emails",
    ]

    async def handle(self, message: str, context: dict) -> str:
        return await self.ask_llm(message, task_type="analysis")
```

Register it in `cli/main.py`:
```python
from agents.sales_agent.agent import SalesAgent
manager.register_class(SalesAgent)
```

## Agent-to-Agent Communication

```python
# Inside any agent's handle():
result = await self.send("dev_agent", "write a unit test for my function")
print(result.response)

# Broadcast to all agents
await self.broadcast("system is going into maintenance mode")
```

## LLM Routing

The router picks the best model automatically:

| complexity | provider=anthropic     | provider=openai | provider=ollama    |
|------------|------------------------|-----------------|-------------------|
| low        | claude-haiku           | gpt-4o-mini     | llama3.2 (local)  |
| medium     | claude-sonnet          | gpt-4o-mini     | llama3.1          |
| high       | claude-opus            | gpt-4o          | llama3.1:70b      |

```python
# In your agent:
response = await self.ask_llm(
    prompt="Refactor this class...",
    task_type="code",       # affects provider preference
    complexity="high",      # affects model tier
)
```

## CLI Commands

```
help              Show all commands
status            Show service status and LLM stats
agents            List all registered agents
switch <agent>    Switch active agent
start <agent>     Start a service
stop <agent>      Stop a service
history           Recent message bus activity
exit              Shutdown
```

## Roadmap

- [x] `pc_performance` agent — optimize CPU/RAM for gaming or servers
- [x] `orchestrator` agent — routes messages to the right agent automatically
- [x] `watchdog` agent — proactive resource monitoring
- [x] Vector memory (ChromaDB, with embedding fallback for offline use)
- [x] Web dashboard (FastAPI/uvicorn — live service map, incidents, LLM stats)
- [ ] `web_server` agent — manage nginx, Docker, deployments
- [ ] `testing_agent` — auto-run tests when dev_agent creates code
- [ ] `documentation_agent` — auto-generate docs for new agents
- [ ] Browser tool (Playwright)
- [ ] SSH tool for remote servers

## Environment Variables

See `.env.example`.

## License

MIT — see [LICENSE](LICENSE).
