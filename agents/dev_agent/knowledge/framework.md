# AgentOS Framework Knowledge Base
# The Dev Agent reads this to understand the entire system.

## Project Structure

```
agentOS/
├── core/
│   ├── __init__.py           # Public API exports
│   ├── agent_base.py         # Base class all agents inherit
│   ├── llm_router.py         # Routes requests to Anthropic/OpenAI/Ollama
│   ├── message_bus.py        # Pub/sub between agents
│   └── service_manager.py    # Lifecycle management (start/stop/restart)
│
├── memory/
│   ├── __init__.py
│   └── conversation_memory.py  # Key-value + conversation history
│
├── tools/
│   ├── __init__.py           # TOOL_REGISTRY dict
│   ├── filesystem.py         # Safe file read/write
│   └── terminal.py           # Safe command execution
│
├── agents/
│   ├── __init__.py
│   └── dev_agent/            # ← Example of a complete agent
│       ├── __init__.py
│       ├── agent.py           # Main agent class
│       ├── knowledge/         # Agent-specific knowledge files
│       │   └── framework.md   # This file
│       └── templates/         # Jinja2 templates for code generation
│           ├── agent.py.j2
│           └── README.md.j2
│
├── cli/
│   └── main.py               # Entry point: `python cli/main.py`
│
├── .agentos/                  # Runtime data (auto-created)
│   ├── memory/                # Persisted agent memory
│   └── config.json            # Active configuration
│
├── .env                       # API keys (never commit)
├── requirements.txt
└── README.md
```

## How to Create a New Agent

### 1. Create the folder structure

```
agents/
└── your_agent_name/
    ├── __init__.py
    ├── agent.py
    └── knowledge/
        └── domain_knowledge.md    (optional but recommended)
```

### 2. Write agent.py

```python
from core.agent_base import AgentBase

class YourAgent(AgentBase):
    NAME = "your_agent"              # snake_case, unique
    DESCRIPTION = "What this agent does in one line"
    VERSION = "0.1.0"
    TOOLS = ["filesystem", "terminal"]  # tools from TOOL_REGISTRY
    CAPABILITIES = [
        "capability one",
        "capability two",
    ]

    async def on_start(self):
        """Optional: runs once when service starts."""
        await self.remember("started", True)

    async def handle(self, message: str, context: dict) -> str:
        """Required: process a message and return a response."""
        # Use the LLM
        response = await self.ask_llm(
            prompt=message,
            task_type="general",      # see TASK_PREFERENCES in llm_router.py
            complexity="medium",      # "low", "medium", "high"
        )

        # Use a tool
        fs = self.use_tool("filesystem")
        fs.write_file("output.txt", response)

        # Talk to another agent
        result = await self.send("dev_agent", "create a test for this")

        # Use memory
        await self.remember("last_response", response)

        return response
```

### 3. Register in cli/main.py

```python
from agents.your_agent.agent import YourAgent
manager.register_class(YourAgent)
```

### 4. Run it

```bash
python cli/main.py
# Then: agentos start your_agent
# Then: agentos chat your_agent "hello"
```

## Core Concepts

### AgentBase
Every agent extends AgentBase. The three things every agent needs:
- `NAME` (str): unique identifier, used in message bus routing
- `DESCRIPTION` (str): what this agent does
- `handle(message, context)` (async): the main method

### LLM Router
Agents never call LLM APIs directly. They call `self.ask_llm()`.
The router decides which model based on:
- `task_type`: "code", "analysis", "creative", "summarize", etc.
- `complexity`: "low" (→ local/cheap), "medium", "high" (→ best model)

### Message Bus
Agents communicate via the bus — never holding direct references to each other:
```python
# Send and wait for response
result = await self.send("target_agent", "your message here")

# Fire and forget
await self.broadcast("all agents: system restarting")
```

### Tools
Tools are loaded by name from TOOL_REGISTRY in tools/__init__.py.
```python
# In your agent class:
TOOLS = ["filesystem", "terminal"]

# In handle():
fs = self.use_tool("filesystem")
content = fs.read_file("some/file.py")
fs.write_file("output/result.py", content)

term = self.use_tool("terminal")
result = term.run("pytest tests/")
```

### Memory
```python
# Store
await self.remember("key", value)

# Retrieve
value = await self.recall("key")
```

## Adding a New Tool

1. Create `tools/your_tool.py` with a class that has `NAME = "your_tool"`
2. Add to `TOOL_REGISTRY` in `tools/__init__.py`
3. Any agent can now use it with `TOOLS = ["your_tool"]`

## Environment Variables

```env
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
OLLAMA_URL=http://localhost:11434
AGENTOS_LLM_PROVIDER=anthropic        # default provider
AGENTOS_LLM_FALLBACK=true             # fallback on failure
AGENTOS_WORKSPACE=/path/to/workspace  # filesystem tool root
```

## Naming Conventions

- Agent folders: `snake_case/` (e.g., `sales_agent/`, `pc_performance/`)
- Agent classes: `PascalCase` (e.g., `SalesAgent`, `PcPerformanceAgent`)
- Agent NAME constant: `snake_case` matching folder name
- Tool names: `snake_case` matching TOOL_REGISTRY keys
- Knowledge files: `.md` in agent's `knowledge/` folder

## Common Patterns

### Agent that generates code
```python
async def handle(self, message: str, context: dict) -> str:
    code = await self.ask_llm(message, task_type="code", complexity="high")
    fs = self.use_tool("filesystem")
    fs.write_file(context.get("output_path", "output.py"), code)
    return f"Code written to {context.get('output_path')}"
```

### Agent that runs and verifies
```python
term = self.use_tool("terminal")
result = term.run("pytest tests/ -v")
if not result.success:
    # Ask LLM to fix
    fix = await self.ask_llm(f"Fix these test failures:\n{result.stderr}")
```

### Agent coordinating others
```python
code_result = await self.send("dev_agent", f"implement: {message}")
test_result = await self.send("testing_agent", f"test this:\n{code_result.response}")
```
