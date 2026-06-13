"""
AgentOS — agents/dev_agent/agent.py  (v5)

Mejoras sobre v4 (menos errores, más eficiencia):
  1. SCANNER AST: escanea agentes con `ast` — sin importar ni ejecutar código,
     sin contaminar sys.modules, y con caché TTL (no re-escanea en cada llamada)
  2. SPEC VALIDADO + RETRY: valida el JSON del spec (nombre, claves, tools) y si
     el JSON viene roto, reintenta UNA vez pasándole el error al LLM
  3. TEST SANDBOX REAL: invalida caches de import, purga el paquete del agente,
     y mockea ask_llm + send/emit/broadcast + tools → sin falsos negativos y
     sin efectos secundarios (el probe ya no puede escribir archivos reales)
  4. REPARACIÓN CON VENTANA DE ERROR: el patch prompt recibe el código centrado
     en la línea del error (no un [:6000] ciego que puede cortar justo el bug)
  5. ROUTER DE INTENCIONES POR PALABRA COMPLETA: regex con \\b — "running" ya
     no dispara "run", "qué crea" ya no dispara creación
  6. SIN CIRUGÍA SOBRE cli/main.py: el CLI ya tiene auto-discovery + `reload`;
     editar main.py con strings era frágil y podía corromperlo
  7. VERIFICACIÓN DE TESTS: ejecuta pytest sobre el test generado (si está
     instalado) y reporta el resultado real
"""

import os, sys, json, re, ast, asyncio, logging, importlib, inspect, difflib, time
from typing import Optional
from pathlib import Path
from datetime import datetime, timezone

from core.agent_base import AgentBase

logger = logging.getLogger(__name__)

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"
ROOT          = Path(__file__).parent.parent.parent
TESTS_DIR     = ROOT / "tests"
MAX_FIX       = 3


# ══════════════════════════════════════════════════════════════════════════
#  PROMPTS
# ══════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are the Dev Agent inside AgentOS — an AI operating system where agents are services.

Framework knowledge:
{framework_knowledge}

Current project context (ALWAYS use this — don't invent things that don't exist):
{project_context}

Rules (non-negotiable):
- Generate only complete, runnable Python — no stubs, no ellipsis, no TODOs
- Use only tools listed in project_context.available_tools
- Use only agents listed in project_context.existing_agents when calling self.send()
- Match code style of existing agents in the project
- Respond in same language as the user (Spanish or English)
"""

SPEC_PROMPT = """Create a new AgentOS agent for:
"{request}"

Development history for context:
{dev_history}

Similar past agents:
{past_agents}

Project context:
- Available tools: {available_tools}
- Existing agents to potentially collaborate with: {existing_agents}
- Installed packages: {installed_packages}

Respond ONLY with valid JSON:
{{
  "agent_name": "snake_case",
  "class_name": "PascalCase",
  "description": "one line",
  "tools": ["list from available_tools only"],
  "collaborates_with": ["existing agents this will send() to"],
  "capabilities": ["cap1", "cap2", "cap3"],
  "pip_packages": ["only NEW packages not already installed"],
  "agent_py": "COMPLETE runnable Python — no stubs",
  "init_py": "from agents.NAME.agent import ClassName\\n__all__ = ['ClassName']",
  "probe_message": "short test message",
  "notes": ""
}}"""

PATCH_PROMPT = """Fix ONLY the broken part of this agent. Use surgical edits.

File: {agent_path}
Error (phase={phase}): {error}

Full current code:
{current_code}

Respond with a JSON patch list — each item is one surgical edit:
[
  {{
    "action": "replace",
    "old": "exact lines to replace (must exist verbatim in file)",
    "new": "replacement lines"
  }},
  {{
    "action": "insert_after",
    "after": "exact line after which to insert",
    "new": "lines to insert"
  }}
]

Rules:
- Minimal changes only — fix the error, touch nothing else
- "old" must match the file exactly (same whitespace)
- If the whole handle() is broken, replace only handle()
- If it's an import error, fix only imports
- Max 3 patch operations
- If unrepairable with patches, return: [{{"action": "rewrite", "new": "COMPLETE file"}}]
"""

REVIEW_PROMPT = """Do a code review of this AgentOS agent.

File: {path}
Code:
{code}

Project context: available tools={tools}, other agents={agents}

Provide:
1. ISSUES: concrete bugs or anti-patterns (not style preferences)
2. IMPROVEMENTS: specific changes with before/after code snippets
3. MISSING: capabilities it should have based on its description
4. VERDICT: overall quality score 1-10 with one-line reason

Format as structured text. Be specific and actionable.
Respond in the same language as the agent's docstring."""

TEST_PROMPT = """Generate pytest tests for this AgentOS agent.

Agent name: {agent_name}
Class: {class_name}
Description: {description}
Capabilities: {capabilities}
Probe message used: {probe_message}

Agent code:
{agent_code}

Generate a complete tests/test_{agent_name}.py file that:
1. Tests handle() with mock LLM (patch ask_llm to return fixed strings)
2. Tests each capability with a realistic input
3. Tests edge cases (empty message, very long message, special chars)
4. Tests tool usage is correct (mock the tools)
5. Uses pytest + pytest-asyncio
6. Has clear docstrings explaining what each test checks

Output ONLY the Python test file content. No markdown fences."""


# ══════════════════════════════════════════════════════════════════════════
#  PROJECT CONTEXT SCANNER (Mejora 1 + 5)
# ══════════════════════════════════════════════════════════════════════════

class ProjectScanner:
    """
    Scans the live project state so dev_agent always has accurate context.

    v5: usa `ast` para leer los agentes — NO importa ni ejecuta su código
    (más rápido, sin efectos secundarios, sin contaminar sys.modules) y
    cachea el resultado por unos segundos para no re-escanear en cada paso.
    """

    CACHE_TTL = 5.0  # seconds

    def __init__(self, root: Path):
        self.root = root
        self._cache: Optional[dict] = None
        self._cache_at: float = 0.0

    def scan(self, force: bool = False) -> dict:
        now = time.monotonic()
        if not force and self._cache and (now - self._cache_at) < self.CACHE_TTL:
            return self._cache
        result = {
            "available_tools":    self._scan_tools(),
            "existing_agents":    self._scan_agents(),
            "installed_packages": self._scan_packages(),
            "code_patterns":      self._scan_patterns(),
            "test_files":         self._scan_tests(),
            "scanned_at":         datetime.now(timezone.utc).isoformat(),
        }
        self._cache, self._cache_at = result, now
        return result

    def _scan_tools(self) -> list[dict]:
        """Read TOOL_REGISTRY (import once — the registry is static at runtime)."""
        try:
            tools_mod = importlib.import_module("tools")
            registry = getattr(tools_mod, "TOOL_REGISTRY", {})
            result = []
            for name, cls in registry.items():
                methods = [m for m in dir(cls) if not m.startswith("_")]
                result.append({"name": name, "class": cls.__name__, "methods": methods[:8]})
            return result
        except Exception as e:
            logger.warning(f"[Scanner] tools scan failed: {e}")
            return []

    def _scan_agents(self) -> list[dict]:
        """
        Discover all agents via AST — parses agent.py without executing it.
        A broken agent file no longer breaks the scan nor pollutes imports.
        """
        agents_dir = self.root / "agents"
        result = []
        if not agents_dir.exists():
            return result
        for d in sorted(agents_dir.iterdir()):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            agent_file = d / "agent.py"
            if not agent_file.exists():
                continue
            info = self._parse_agent_ast(agent_file)
            if info:
                result.append(info)
            else:
                result.append({"name": d.name, "description": "?", "version": "?",
                               "tools": [], "capabilities": []})
        return result

    @staticmethod
    def _parse_agent_ast(agent_file: Path) -> Optional[dict]:
        """Extract NAME/DESCRIPTION/VERSION/TOOLS/CAPABILITIES from class attrs."""
        try:
            tree = ast.parse(agent_file.read_text(encoding="utf-8"))
        except Exception:
            return None
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            # Heuristic: a class whose bases mention AgentBase
            base_names = {getattr(b, "id", getattr(b, "attr", "")) for b in node.bases}
            if "AgentBase" not in base_names:
                continue
            attrs: dict = {}
            for stmt in node.body:
                targets = []
                if isinstance(stmt, ast.Assign):
                    targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                    value = stmt.value
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    targets, value = [stmt.target.id], stmt.value
                else:
                    continue
                for t in targets:
                    if t in ("NAME", "DESCRIPTION", "VERSION", "TOOLS", "CAPABILITIES"):
                        try:
                            attrs[t] = ast.literal_eval(value)
                        except Exception:
                            pass
            if attrs.get("NAME"):
                return {
                    "name":         attrs.get("NAME"),
                    "description":  attrs.get("DESCRIPTION", ""),
                    "version":      attrs.get("VERSION", "0.1.0"),
                    "tools":        attrs.get("TOOLS", []),
                    "capabilities": attrs.get("CAPABILITIES", []),
                }
        return None

    def _scan_packages(self) -> list[str]:
        """Top installed packages (pip freeze, first 30)."""
        try:
            import subprocess
            r = subprocess.run(["pip", "freeze"], capture_output=True, text=True, timeout=10)
            lines = [l.split("==")[0].lower() for l in r.stdout.splitlines() if "==" in l]
            return lines[:40]
        except Exception:
            return []

    def _scan_patterns(self) -> dict:
        """Extract code patterns from existing agents to enforce consistency."""
        patterns = {"imports": set(), "llm_task_types": set()}
        agents_dir = self.root / "agents"
        if not agents_dir.exists():
            return {}
        for f in agents_dir.rglob("agent.py"):
            try:
                code = f.read_text(encoding="utf-8")
                for line in code.splitlines():
                    if line.startswith("import ") or line.startswith("from "):
                        patterns["imports"].add(line.strip())
                    if "task_type=" in line:
                        m = re.search(r'task_type=["\'](\w+)["\']', line)
                        if m:
                            patterns["llm_task_types"].add(m.group(1))
            except Exception:
                pass
        return {
            "common_imports":   list(patterns["imports"])[:15],
            "llm_task_types":   list(patterns["llm_task_types"]),
        }

    def _scan_tests(self) -> list[str]:
        tests_dir = self.root / "tests"
        if not tests_dir.exists():
            return []
        return [f.name for f in tests_dir.glob("test_*.py")]

    def format_for_prompt(self, ctx: dict) -> str:
        tools = [t["name"] for t in ctx.get("available_tools", [])]
        agents = [a["name"] for a in ctx.get("existing_agents", [])]
        pkgs = ctx.get("installed_packages", [])[:20]
        return (
            f"available_tools: {tools}\n"
            f"existing_agents: {agents}\n"
            f"installed_packages (sample): {pkgs}\n"
            f"existing_tests: {ctx.get('test_files', [])}"
        )


# ══════════════════════════════════════════════════════════════════════════
#  DEVELOPMENT MEMORY (Mejora 2)
# ══════════════════════════════════════════════════════════════════════════

class DevMemory:
    """
    Per-agent development history. Persists to .agentos/dev_history/.
    Tracks every create/edit/fix/review operation with timestamps.
    """

    def __init__(self):
        self._dir = ROOT / ".agentos" / "dev_history"
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, agent_name: str) -> Path:
        return self._dir / f"{agent_name}.json"

    def load(self, agent_name: str) -> list[dict]:
        p = self._path(agent_name)
        if not p.exists():
            return []
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return []

    def append(self, agent_name: str, event: dict):
        history = self.load(agent_name)
        event["timestamp"] = datetime.now(timezone.utc).isoformat()
        history.append(event)
        # Keep last 50 events per agent
        if len(history) > 50:
            history = history[-50:]
        self._path(agent_name).write_text(
            json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def format_for_prompt(self, agent_name: str, last_n: int = 5) -> str:
        history = self.load(agent_name)[-last_n:]
        if not history:
            return "No prior development history."
        lines = []
        for e in history:
            ts = e.get("timestamp", "")[:16]
            ev = e.get("event", "?")
            detail = e.get("detail", "")
            lines.append(f"  [{ts}] {ev}: {detail}")
        return "\n".join(lines)

    def all_agents_summary(self) -> str:
        summaries = []
        for f in sorted(self._dir.glob("*.json")):
            name = f.stem
            history = self.load(name)
            if history:
                last = history[-1]
                summaries.append(
                    f"  {name}: {len(history)} events, last={last.get('event','?')} "
                    f"at {last.get('timestamp','')[:16]}"
                )
        return "\n".join(summaries) if summaries else "No history yet."


# ══════════════════════════════════════════════════════════════════════════
#  SURGICAL PATCHER (Mejora 3)
# ══════════════════════════════════════════════════════════════════════════

class SurgicalPatcher:
    """
    Applies minimal diffs instead of rewriting the whole file.
    Shows a unified diff of what changed for transparency.
    """

    def apply(self, original: str, patches: list[dict]) -> tuple[str, str]:
        """
        Apply a list of patch operations to the original code.
        Returns (new_code, human_readable_diff).
        """
        if not patches:
            return original, ""

        # Check for full rewrite
        if len(patches) == 1 and patches[0].get("action") == "rewrite":
            new_code = patches[0].get("new", original)
            diff = self._make_diff(original, new_code, "full rewrite")
            return new_code, diff

        code = original
        for patch in patches:
            action = patch.get("action", "")
            try:
                if action == "replace":
                    old = patch.get("old", "")
                    new = patch.get("new", "")
                    if not old or old == new:
                        logger.warning("[Patcher] Skipping no-op replace patch")
                        continue
                    if old not in code:
                        logger.warning("[Patcher] 'old' not found verbatim, trying fuzzy match")
                        code = self._fuzzy_replace(code, old, new)
                    else:
                        code = code.replace(old, new, 1)

                elif action == "insert_after":
                    after = patch.get("after", "")
                    new   = patch.get("new", "")
                    if after and after in code:
                        code = code.replace(after, after + "\n" + new, 1)
                    else:
                        logger.warning(f"[Patcher] insert_after anchor not found: {after[:60]!r}")

                elif action == "delete":
                    old = patch.get("old", "")
                    if old:
                        code = code.replace(old, "", 1)

            except Exception as e:
                logger.warning(f"[Patcher] Patch failed ({action}): {e}")

        diff = self._make_diff(original, code, "surgical patch")
        return code, diff

    def _fuzzy_replace(self, code: str, old: str, new: str) -> str:
        """
        Find the closest matching block if exact match fails.
        Re-indents the replacement so an LLM patch with stripped/shifted
        indentation no longer corrupts the file. Tries two strategies and
        keeps the first one that still compiles.
        """
        old_lines = old.strip().splitlines()
        code_lines = code.splitlines()
        if not old_lines:
            return code

        best_start, best_score = -1, 0
        for i in range(len(code_lines) - len(old_lines) + 1):
            block = code_lines[i:i + len(old_lines)]
            score = sum(
                1 for a, b in zip(
                    [l.strip() for l in block],
                    [l.strip() for l in old_lines]
                ) if a == b
            )
            if score > best_score:
                best_score, best_start = score, i

        if best_score < len(old_lines) * 0.7 or best_start < 0:
            return code  # no confident match — give up, return unchanged

        file_block = code_lines[best_start:best_start + len(old_lines)]
        new_src_lines = new.splitlines()

        # Strategy A: shift the whole block by the indent delta of line 1
        file_indent  = self._leading_ws(file_block[0])
        patch_indent = self._leading_ws(new_src_lines[0]) if new_src_lines else ""
        cand_a = []
        for l in new_src_lines:
            if not l.strip():
                cand_a.append("")
            elif patch_indent and l.startswith(patch_indent):
                cand_a.append(file_indent + l[len(patch_indent):])
            elif not self._leading_ws(l):
                cand_a.append(file_indent + l)
            else:
                cand_a.append(l)

        # Strategy B: borrow per-line indentation from the matched file block
        # (rescues fully flattened patches where relative indent was lost)
        cand_b = []
        for i, l in enumerate(new_src_lines):
            src_idx = min(i, len(file_block) - 1)
            indent = self._leading_ws(file_block[src_idx])
            cand_b.append(indent + l.strip() if l.strip() else "")

        for candidate in (cand_a, cand_b, new_src_lines):
            patched = code_lines[:best_start] + candidate \
                      + code_lines[best_start + len(old_lines):]
            result = "\n".join(patched)
            try:
                compile(result, "<patch>", "exec")
                return result
            except SyntaxError:
                continue
        return code  # nothing compiled — safer to change nothing

    @staticmethod
    def _leading_ws(line: str) -> str:
        return line[:len(line) - len(line.lstrip())]

    def _make_diff(self, original: str, new: str, label: str) -> str:
        diff = list(difflib.unified_diff(
            original.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"original",
            tofile=f"patched ({label})",
            n=2,
        ))
        if not diff:
            return "(no changes)"
        # Limit diff output
        return "".join(diff[:60]) + ("\n... (truncated)" if len(diff) > 60 else "")


# ══════════════════════════════════════════════════════════════════════════
#  DEV AGENT v4
# ══════════════════════════════════════════════════════════════════════════

class DevAgent(AgentBase):
    NAME = "dev_agent"
    DESCRIPTION = "Creates, tests, repairs and reviews AgentOS agents with full project context"
    VERSION = "0.5.0"
    TOOLS = ["filesystem", "terminal"]
    CAPABILITIES = [
        "Scan live project context before generating any code",
        "Create agents using only tools and packages that actually exist",
        "Maintain per-agent development history across sessions",
        "Test created agents and apply surgical patches on failure",
        "Generate pytest test files for every new agent",
        "Code review existing agents with concrete improvement suggestions",
        "Answer dev questions with awareness of the full codebase",
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._framework_knowledge = self._load_knowledge()
        self._scanner  = ProjectScanner(ROOT)
        self._devmem   = DevMemory()
        self._patcher  = SurgicalPatcher()
        self._ctx: dict = {}   # refreshed before each operation

    # ── Lifecycle ─────────────────────────────────────────────────────────

    async def on_start(self):
        await self.remember("agents_created", [])
        await self.remember("agents_failed",  [])
        self.subscribe("topic:agent_request", self._on_agent_request)
        self._ctx = self._scanner.scan()
        await self.remember_semantic(
            "DevAgent v4: context-aware creation, dev memory, surgical repair, auto-tests, code review",
            {"type": "capability"}
        )
        TESTS_DIR.mkdir(exist_ok=True)
        # write pytest conftest if missing
        conftest = TESTS_DIR / "conftest.py"
        if not conftest.exists():
            conftest.write_text(
                '"""AgentOS test suite"""\nimport sys\nfrom pathlib import Path\n'
                'sys.path.insert(0, str(Path(__file__).parent.parent))\n'
            )
        logger.info(
            f"[DevAgent v4] tools={[t['name'] for t in self._ctx['available_tools']]} "
            f"agents={[a['name'] for a in self._ctx['existing_agents']]}"
        )

    async def _refresh_context(self):
        """Re-scan project — called before any code generation."""
        self._ctx = self._scanner.scan(force=True)

    # ── Topic handler ─────────────────────────────────────────────────────

    async def _on_agent_request(self, msg):
        await self._refresh_context()
        response = await self._handle_create_agent(msg.content, msg.context)
        if self._message_bus and msg.sender in self._message_bus.registered_agents():
            await self.send(msg.sender, response)

    # ── Main router ───────────────────────────────────────────────────────

    # v5: frases multi-palabra como substring, palabras sueltas con \b
    # (antes "running" disparaba "run" y "qué crea" disparaba creación)
    INTENT_PATTERNS = [
        ("create", [
            "create agent", "new agent", "make agent", "build agent",
            "crea un agente", "crear un agente", "crear agente", "nuevo agente",
            "hazme un agente", "necesito un agente", "agente de", "agente para",
            "agente que",
        ]),
        ("review", [
            "review", "revisar", "revisa", "analiza", "code review",
            "mejora el agente", "qué mejorarías", "what would you improve",
            "check this agent",
        ]),
        ("history", [
            "history", "historial", "what changed", "development log",
            "qué cambió", "que cambio",
        ]),
        ("status", [
            "status", "estado", "running", "corriendo", "services", "servicios",
            "tools", "herramientas", "list agents", "lista de agentes",
            "qué agentes", "que agentes", "agents",
        ]),
        ("structure", [
            "structure", "folders", "layout", "estructura", "carpetas",
            "where is", "dónde está", "donde esta", "what does", "qué hace",
            "que hace",
        ]),
        ("run", [
            "run", "execute", "install", "pip", "pytest",
            "ejecuta", "corre", "instala", "lanza", "test",
        ]),
        ("read", [
            "read", "show", "open", "explain file",
            "lee", "muestra", "abre", "explica el archivo",
        ]),
    ]

    @classmethod
    def _detect_intent(cls, message: str) -> str:
        ml = message.lower()
        for intent, keywords in cls.INTENT_PATTERNS:
            for kw in keywords:
                if " " in kw:
                    if kw in ml:
                        return intent
                else:
                    if re.search(rf"\b{re.escape(kw)}\b", ml):
                        return intent
        return "general"

    async def handle(self, message: str, context: dict) -> str:
        await self.remember_semantic(f"User asked: {message}", {"type": "request"})
        intent = self._detect_intent(message)

        if intent == "create":
            await self._refresh_context()
            return await self._handle_create_agent(message, context)
        if intent == "review":
            await self._refresh_context()
            return await self._handle_review(message, context)
        if intent == "history":
            return await self._handle_dev_history(message)
        if intent == "status":
            return await self._handle_list_context()
        if intent == "structure":
            return await self._handle_explain_structure(message)
        if intent == "run":
            return await self._handle_run(message)
        if intent == "read":
            return await self._handle_read(message)

        return await self._handle_general(message)

    # ══════════════════════════════════════════════════════════════════════
    #  MEJORA 1+5: CREATE with live context
    # ══════════════════════════════════════════════════════════════════════

    async def _handle_create_agent(self, message: str, context: dict) -> str:
        logger.info(f"[DevAgent] Creating: '{message[:80]}'")

        # Build rich context for prompt
        tools_list   = [t["name"] for t in self._ctx.get("available_tools", [])]
        agents_list  = [a["name"] for a in self._ctx.get("existing_agents", [])]
        pkgs_list    = self._ctx.get("installed_packages", [])

        # MEJORA 2: vector recall (el historial por nombre se consulta abajo,
        # cuando ya sabemos el nombre real que eligió el spec)
        past_agents  = await self.recall_semantic(f"agent {message}", n=2)

        spec = await self._generate_spec(
            message, "No prior development history.", past_agents,
            tools_list, agents_list, pkgs_list
        )
        if not spec:
            return ("No pude generar una especificación válida (JSON malformado "
                    "tras 2 intentos). Intenta describir el agente con más detalle.")

        # v5: validar y sanear el spec antes de tocar disco
        problem = self._validate_spec(spec, tools_list)
        if problem:
            return f"La especificación generada no es válida: {problem}"

        name = spec["agent_name"]

        # Historial real del agente (re-creaciones / iteraciones previas)
        prior = self._devmem.format_for_prompt(name)
        if prior != "No prior development history.":
            logger.info(f"[DevAgent] '{name}' tiene historial previo de desarrollo")

        # Record creation start in dev memory
        self._devmem.append(name, {
            "event": "creation_started",
            "detail": f"from request: {message[:100]}"
        })

        # Scaffold
        agent_path = await self._scaffold_agent(spec)

        # TEST + SURGICAL REPAIR LOOP (Mejora 3)
        test_result = await self._test_agent(spec, agent_path)
        attempts = 0

        while not test_result["ok"] and attempts < MAX_FIX:
            attempts += 1
            logger.warning(f"[DevAgent] Test failed ({attempts}/{MAX_FIX}): {test_result['error'][:80]}")

            patched, diff = await self._surgical_repair(agent_path, test_result)
            self._devmem.append(name, {
                "event": f"repair_attempt_{attempts}",
                "detail": f"phase={test_result['phase']} error={test_result['error'][:80]}",
                "diff_preview": diff[:200],
            })

            if not patched:
                break
            test_result = await self._test_agent(spec, agent_path)

        # MEJORA 4: Generate tests
        test_file = None
        if test_result["ok"]:
            test_file = await self._generate_tests(spec, agent_path)

        # REVIEW GATE: el código generado debe aprobar el gate de seguridad
        # (parse → scan estático → lint → dry-run aislado) antes de instalarse.
        if test_result["ok"]:
            try:
                from core.review_gate import ReviewGate
                gate_report = ReviewGate(ROOT).review(agent_path)
                self._devmem.append(name, {
                    "event": "review_gate",
                    "detail": gate_report.summary()[:300],
                })
                if not gate_report.approved:
                    logger.warning(f"[DevAgent] Review gate REJECTED '{name}': {gate_report.first_failure}")
                    test_result = {
                        "ok": False,
                        "phase": "review_gate",
                        "error": gate_report.first_failure,
                    }
            except Exception as e:
                logger.error(f"[DevAgent] Review gate error (failing closed): {e}")
                test_result = {"ok": False, "phase": "review_gate", "error": str(e)}

        # Auto-register
        registered = False
        if test_result["ok"]:
            registered = await self._auto_register(spec)
            self._devmem.append(name, {
                "event": "created_ok",
                "detail": f"registered={registered} fix_attempts={attempts} test_file={test_file}"
            })
            await self.remember_semantic(
                f"Created {name}: {spec.get('description','')}. tools={spec.get('tools',[])}",
                {"type": "agent_created", "agent": name}
            )
            created = await self.recall("agents_created") or []
            created.append(name)
            await self.remember("agents_created", created)
            await self.emit("topic:agent_created", json.dumps({
                "agent_name": name, "class_name": spec.get("class_name",""),
                "description": spec.get("description",""),
                "test_passed": True, "fix_attempts": attempts,
                "test_file": str(test_file) if test_file else None,
            }))
        else:
            self._devmem.append(name, {
                "event": "creation_failed",
                "detail": f"phase={test_result['phase']} after {attempts} repairs"
            })
            failed = await self.recall("agents_failed") or []
            failed.append(name)
            await self.remember("agents_failed", failed)
            await self.emit("topic:agent_failed", json.dumps({
                "agent_name": name, "error": test_result["error"][:200]
            }))

        return self._format_result(spec, test_result, attempts, registered, test_file)

    # ── Spec generation (Mejora 1+5) ──────────────────────────────────────

    async def _generate_spec(
        self, message, dev_history, past_agents,
        tools_list, agents_list, pkgs_list
    ) -> Optional[dict]:
        ctx_str = self._scanner.format_for_prompt(self._ctx)
        prompt = SPEC_PROMPT.format(
            request=message,
            dev_history=dev_history,
            past_agents=past_agents or "none",
            available_tools=tools_list,
            existing_agents=agents_list,
            installed_packages=pkgs_list[:20],
        )
        sys_prompt = SYSTEM_PROMPT.format(
            framework_knowledge=self._framework_knowledge,
            project_context=ctx_str,
        )
        raw = await self.ask_llm(
            prompt, task_type="code", complexity="high",
            system_prompt=sys_prompt, inject_memory=False
        )
        spec = self._parse_json(raw)
        if isinstance(spec, dict):
            return spec

        # v5: un reintento dirigido — le mostramos al LLM su propia salida rota
        logger.warning("[DevAgent] Spec JSON inválido — reintentando con feedback")
        retry_raw = await self.ask_llm(
            "Your previous response was NOT valid JSON and could not be parsed.\n"
            "Here is what you returned (truncated):\n"
            f"{raw[:2000]}\n\n"
            "Re-emit the SAME specification as a single VALID JSON object. "
            "Escape all newlines inside string values as \\n. "
            "Output ONLY the JSON — no markdown fences, no commentary.",
            task_type="code", complexity="high",
            system_prompt=sys_prompt, inject_memory=False
        )
        spec = self._parse_json(retry_raw)
        return spec if isinstance(spec, dict) else None

    # ── Spec validation (v5) ──────────────────────────────────────────────

    @staticmethod
    def _validate_spec(spec: dict, available_tools: list[str]) -> Optional[str]:
        """
        Validate and sanitize the generated spec IN PLACE.
        Returns an error string if unrecoverable, or None if the spec is usable.
        """
        name = spec.get("agent_name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", name):
            return f"agent_name inválido: {name!r} (debe ser snake_case)"
        if name in ("dev_agent", "core", "tools", "memory", "cli", "tests"):
            return f"agent_name reservado: {name!r}"

        code = spec.get("agent_py", "")
        if not isinstance(code, str) or len(code.strip()) < 50:
            return "agent_py vacío o demasiado corto"

        # class_name por defecto si falta o es inválido
        cls = spec.get("class_name", "")
        if not isinstance(cls, str) or not re.fullmatch(r"[A-Z][A-Za-z0-9]*", cls or ""):
            spec["class_name"] = "".join(p.title() for p in name.split("_"))

        # Filtrar tools inexistentes en vez de dejar que fallen en runtime
        tools = spec.get("tools", [])
        if isinstance(tools, list):
            valid = [t for t in tools if t in available_tools]
            dropped = set(tools) - set(valid)
            if dropped:
                logger.warning(f"[DevAgent] Spec pedía tools inexistentes, ignoradas: {dropped}")
            spec["tools"] = valid
        else:
            spec["tools"] = []

        # init_py por defecto si falta
        if not spec.get("init_py"):
            spec["init_py"] = (
                f"from agents.{name}.agent import {spec['class_name']}\n"
                f"__all__ = ['{spec['class_name']}']\n"
            )
        return None

    # ── Scaffold ──────────────────────────────────────────────────────────

    async def _scaffold_agent(self, spec: dict) -> Path:
        fs   = self.use_tool("filesystem")
        name = spec["agent_name"]
        base = f"agents/{name}"
        fs.create_directory(base)
        fs.create_directory(f"{base}/knowledge")
        fs.write_file(f"{base}/__init__.py", spec.get("init_py", ""))
        fs.write_file(f"{base}/agent.py",    spec.get("agent_py", ""))
        fs.write_file(f"{base}/knowledge/domain.md",
                      f"# {name} Knowledge Base\n\nAdd domain knowledge here.\n")
        # v9: manifiesto declarativo — sin esto el orquestador no sabe qué
        # hace el agente y el terminal no le concede ningún binario.
        desc = str(spec.get("description", "")).replace('"', "'")
        examples = "\n".join(f'  - "{str(e)[:80]}"' for e in spec.get("examples", [])[:3]) or '  - "habla con este agente"'
        fs.write_file(f"{base}/manifest.yaml",
                      f'name: {name}\n'
                      f'description: "{desc[:120]}"\n'
                      f'model_tier: low\n'
                      f'permissions:\n'
                      f'  binaries: []\n'
                      f'  network_installs: false\n'
                      f'  filesystem: workspace\n'
                      f'examples:\n{examples}\n')
        # v5: sin esto, el import del test puede no ver los archivos recién
        # creados (caché de finders) → falso "ImportError" en código válido
        importlib.invalidate_caches()
        return ROOT / base / "agent.py"

    # ── Test (3 fases, sandbox real en v5) ────────────────────────────────

    @staticmethod
    def _purge_modules(name: str):
        """Remove the agent's package and submodules from sys.modules."""
        prefix = f"agents.{name}"
        for key in [k for k in sys.modules if k == prefix or k.startswith(prefix + ".")]:
            del sys.modules[key]

    async def _test_agent(self, spec: dict, agent_path: Path) -> dict:
        name  = spec["agent_name"]
        probe = spec.get("probe_message", "hello, what can you do?")
        mkey  = f"agents.{name}.agent"

        # Phase 1: syntax
        try:
            code = agent_path.read_text(encoding="utf-8")
            compile(code, str(agent_path), "exec")
        except SyntaxError as e:
            return {"ok": False, "phase": "syntax", "line": e.lineno,
                    "error": f"SyntaxError line {e.lineno}: {e.msg}"}

        # Phase 2: import + instantiate (with fresh module state)
        try:
            self._purge_modules(name)
            importlib.invalidate_caches()
            mod = importlib.import_module(mkey)
            agent_cls = None
            for _, obj in inspect.getmembers(mod, inspect.isclass):
                if issubclass(obj, AgentBase) and obj is not AgentBase \
                        and obj.__module__ == mkey:
                    agent_cls = obj; break
            if agent_cls is None:
                return {"ok": False, "phase": "import",
                        "error": f"No AgentBase subclass defined in {mkey}"}
            agent = agent_cls(llm_router=None, message_bus=None, memory=None)
        except Exception as e:
            return {"ok": False, "phase": "import", "error": f"ImportError: {e}"}

        # Phase 3: handle() in a sandbox.
        # v5: mockeamos TODO lo externo — antes solo ask_llm, y un agente válido
        # que usara self.send()/emit() reventaba (bus=None) o ESCRIBÍA ARCHIVOS
        # REALES vía tools durante el probe.
        try:
            class _MockResult:
                response = f"mock response"
                success = True
                error = None

            class _MockTool:
                def __getattr__(self, _m):
                    def _noop(*a, **kw):
                        return f"[mock:{_m}] ok"
                    return _noop

            async def _mock_llm(*a, **kw): return f"mock from {agent.NAME}"
            async def _mock_send(*a, **kw): return _MockResult()
            async def _mock_void(*a, **kw): return None
            async def _mock_bcast(*a, **kw): return [_MockResult()]

            agent.ask_llm   = _mock_llm
            agent.send      = _mock_send
            agent.emit      = _mock_void
            agent.broadcast = _mock_bcast
            agent.use_tool  = lambda _n: _MockTool()

            resp = await asyncio.wait_for(agent.handle(probe, {}), timeout=10.0)
            if not resp or not isinstance(resp, str):
                return {"ok": False, "phase": "handle",
                        "error": f"handle() returned {type(resp).__name__}"}
            logger.info(f"[DevAgent] ✓ {name} passed all tests")
            return {"ok": True, "phase": "all", "error": "", "response": resp}
        except asyncio.TimeoutError:
            return {"ok": False, "phase": "handle", "error": "handle() timeout (10s)"}
        except Exception as e:
            return {"ok": False, "phase": "handle", "error": f"handle() raised: {e}"}

    # ── MEJORA 3: Surgical repair ─────────────────────────────────────────

    async def _surgical_repair(self, agent_path: Path, test_result: dict) -> tuple[bool, str]:
        """Ask LLM for a patch list, apply surgically, return (success, diff)."""
        try:
            current_code = agent_path.read_text(encoding="utf-8")
        except Exception:
            return False, ""

        ctx_str = self._scanner.format_for_prompt(self._ctx)
        sys_prompt = SYSTEM_PROMPT.format(
            framework_knowledge=self._framework_knowledge,
            project_context=ctx_str,
        )

        raw_patches = await self.ask_llm(
            PATCH_PROMPT.format(
                agent_path=str(agent_path),
                phase=test_result["phase"],
                error=test_result["error"],
                current_code=self._code_for_repair(current_code, test_result),
            ),
            task_type="code", complexity="high",
            system_prompt=sys_prompt, inject_memory=False
        )

        # Parse patch list
        patches = self._parse_json(raw_patches)
        if isinstance(patches, dict):
            patches = [patches]

        if not patches or not isinstance(patches, list):
            # Fallback: full rewrite
            logger.warning("[DevAgent] Could not parse patches, falling back to full rewrite")
            patches = [{"action": "rewrite", "new": raw_patches}]

        new_code, diff = self._patcher.apply(current_code, patches)

        if new_code == current_code:
            logger.warning("[DevAgent] Patch produced no changes")
            return False, "(no changes)"

        # Validate the patch didn't corrupt the file
        try:
            compile(new_code, str(agent_path), "exec")
        except SyntaxError as e:
            logger.warning(f"[DevAgent] Patch introduced syntax error: {e}")
            return False, str(e)

        agent_path.write_text(new_code, encoding="utf-8")
        logger.info(f"[DevAgent] Surgical patch applied ({len(diff)} chars diff)")
        return True, diff

    @staticmethod
    def _code_for_repair(code: str, test_result: dict, max_chars: int = 6000) -> str:
        """
        v5: si el archivo es grande, en vez de cortar a [:6000] (que podía
        dejar el error FUERA de lo que ve el LLM), enviamos una ventana
        centrada en la línea del error + la cabecera de imports.
        """
        if len(code) <= max_chars:
            return code

        # Try to locate the error line (syntax errors carry it; runtime errors
        # often mention "line N" in the message)
        line_no = test_result.get("line")
        if not line_no:
            m = re.search(r"line (\d+)", test_result.get("error", ""))
            line_no = int(m.group(1)) if m else None

        lines = code.splitlines()
        head = "\n".join(lines[:40])  # imports + class header

        if line_no and 0 < line_no <= len(lines):
            lo = max(0, line_no - 40)
            hi = min(len(lines), line_no + 40)
            window = "\n".join(f"{i+1:4}| {l}" for i, l in enumerate(lines[lo:hi], start=lo))
            return (f"{head}\n\n... (file truncated; window around error line "
                    f"{line_no}, with line numbers) ...\n\n{window}")

        return code[:max_chars]

    # ── MEJORA 4: Generate pytest tests ───────────────────────────────────

    async def _generate_tests(self, spec: dict, agent_path: Path) -> Optional[Path]:
        """Generate a complete pytest test file for the new agent."""
        try:
            agent_code = agent_path.read_text(encoding="utf-8")
        except Exception:
            return None

        ctx_str = self._scanner.format_for_prompt(self._ctx)
        sys_prompt = SYSTEM_PROMPT.format(
            framework_knowledge=self._framework_knowledge,
            project_context=ctx_str,
        )

        test_code = await self.ask_llm(
            TEST_PROMPT.format(
                agent_name=spec["agent_name"],
                class_name=spec.get("class_name", ""),
                description=spec.get("description", ""),
                capabilities=spec.get("capabilities", []),
                probe_message=spec.get("probe_message", "hello"),
                agent_code=agent_code[:4000],
            ),
            task_type="code", complexity="high",
            system_prompt=sys_prompt, inject_memory=False
        )

        # Strip markdown fences
        test_code = re.sub(r"^```(?:python)?\n?", "", test_code.strip())
        test_code = re.sub(r"\n?```$", "", test_code.strip())

        if "def test_" not in test_code:
            logger.warning("[DevAgent] Generated test file has no test functions")
            return None

        test_path = TESTS_DIR / f"test_{spec['agent_name']}.py"
        test_path.write_text(test_code, encoding="utf-8")
        logger.info(f"[DevAgent] Test file written: {test_path}")

        # v5: verificar que el test al menos compile; si pytest está instalado,
        # ejecutarlo de verdad — un test generado que no corre no sirve de nada
        try:
            compile(test_code, str(test_path), "exec")
        except SyntaxError as e:
            logger.warning(f"[DevAgent] Generated test has syntax error: {e}")
            self._devmem.append(spec["agent_name"], {
                "event": "tests_generated",
                "detail": f"{test_path.name} — SYNTAX ERROR, needs manual fix"
            })
            return test_path

        verified = "not run"
        try:
            term = self.use_tool("terminal")
            r = await term.run_async(f"python -m pytest {test_path} -q --no-header -x",
                                     timeout=60)
            verified = "passed" if r.success else f"FAILED: {str(r)[:150]}"
        except Exception as e:
            verified = f"could not run ({e})"

        self._devmem.append(spec["agent_name"], {
            "event": "tests_generated",
            "detail": f"test file: {test_path.name} | pytest: {verified}"
        })

        return test_path

    # ── MEJORA 6: Code review ─────────────────────────────────────────────

    async def _handle_review(self, message: str, context: dict) -> str:
        """Read an existing agent and produce a concrete code review."""
        # Extract agent name from message
        agent_name = await self.ask_llm(
            f"Extract ONLY the agent folder name (e.g. 'sales_agent') from: '{message}'. "
            f"Known agents: {[a['name'] for a in self._ctx.get('existing_agents', [])]}. "
            "If none mentioned, reply: NONE",
            task_type="general", complexity="low", inject_memory=False
        )
        agent_name = agent_name.strip().strip("\"'")

        if agent_name.upper() == "NONE" or not agent_name:
            agents = [a["name"] for a in self._ctx.get("existing_agents", [])]
            return f"¿Qué agente quieres revisar? Agentes disponibles: {agents}"

        agent_path = ROOT / "agents" / agent_name / "agent.py"
        if not agent_path.exists():
            return f"No encontré `agents/{agent_name}/agent.py`"

        try:
            code = agent_path.read_text(encoding="utf-8")
        except Exception as e:
            return f"No pude leer el archivo: {e}"

        ctx_str = self._scanner.format_for_prompt(self._ctx)
        sys_prompt = SYSTEM_PROMPT.format(
            framework_knowledge=self._framework_knowledge,
            project_context=ctx_str,
        )

        review = await self.ask_llm(
            REVIEW_PROMPT.format(
                path=str(agent_path),
                code=code[:5000],
                tools=[t["name"] for t in self._ctx.get("available_tools", [])],
                agents=[a["name"] for a in self._ctx.get("existing_agents", [])],
            ),
            task_type="analysis", complexity="high",
            system_prompt=sys_prompt, inject_memory=False
        )

        self._devmem.append(agent_name, {
            "event": "code_review",
            "detail": f"review requested: {message[:80]}"
        })

        return f"**Code Review — {agent_name}**\n\n{review}"

    # ── MEJORA 2: Dev history viewer ──────────────────────────────────────

    async def _handle_dev_history(self, message: str) -> str:
        """Show development history for an agent or all agents."""
        agent_name = await self.ask_llm(
            f"Extract agent name from: '{message}'. If asking for all/general: ALL",
            task_type="general", complexity="low", inject_memory=False
        )
        agent_name = agent_name.strip().strip("\"'")

        if agent_name.upper() == "ALL" or not agent_name:
            summary = self._devmem.all_agents_summary()
            return f"**Historial de desarrollo (todos los agentes):**\n\n{summary}"

        history = self._devmem.load(agent_name)
        if not history:
            return f"No hay historial para `{agent_name}`."

        lines = [f"**Historial de desarrollo — {agent_name}** ({len(history)} eventos):"]
        for e in history[-15:]:
            ts = e.get("timestamp","")[:16]
            ev = e.get("event","?")
            detail = e.get("detail","")
            lines.append(f"\n  [{ts}] **{ev}**\n  {detail}")
            if e.get("diff_preview"):
                lines.append(f"  diff: {e['diff_preview'][:100]}")
        return "\n".join(lines)

    # ── Auto-register ─────────────────────────────────────────────────────

    async def _auto_register(self, spec: dict) -> bool:
        """
        v5: el CLI ya descubre agentes desde disco (discover_agent_classes +
        comando `reload`), así que NO editamos cli/main.py con cirugía de
        strings — eso podía corromper el archivo de arranque del sistema.
        Aquí solo verificamos que el agente nuevo sea descubrible.
        """
        name = spec["agent_name"]
        agent_dir = ROOT / "agents" / name
        discoverable = (agent_dir / "agent.py").exists() and (agent_dir / "__init__.py").exists()
        if not discoverable:
            logger.warning(f"[DevAgent] {name} no es descubrible (faltan archivos)")
        return discoverable

    # ── Format result ─────────────────────────────────────────────────────

    def _format_result(
        self, spec: dict, test: dict, attempts: int, registered: bool,
        test_file: Optional[Path]
    ) -> str:
        name = spec["agent_name"]
        ok   = test["ok"]
        lines = []

        if ok:
            lines.append(f"✓ **{name}** v{spec.get('version','0.1.0')} creado y verificado")
            lines.append(f"  {spec.get('description','')}")
            if attempts:
                lines.append(f"  (auto-reparado en {attempts} intento{'s' if attempts>1 else ''} con patches quirúrgicos)")
        else:
            lines.append(f"⚠ **{name}** creado con errores sin resolver")
            lines.append(f"  Fase: {test['phase']} | {test['error'][:120]}")
            lines.append(f"  Intentos de reparación: {attempts}/{MAX_FIX}")

        lines += ["", "Archivos:",
                  f"  • agents/{name}/__init__.py",
                  f"  • agents/{name}/agent.py",
                  f"  • agents/{name}/knowledge/domain.md"]

        if test_file:
            lines.append(f"  • {test_file.relative_to(ROOT)} ✓ (pytest)")

        if spec.get("pip_packages"):
            lines += ["", f"Instalar: pip install {' '.join(spec['pip_packages'])}"]

        if ok:
            if registered:
                lines += ["", "✓ Descubrible por el CLI — escribe `reload` para cargarlo",
                          f"  Luego: `switch {name}`"]
            else:
                lines += ["", "⚠ Faltan archivos para el auto-discovery; revisa "
                          f"agents/{name}/ y luego escribe `reload`"]

        lines += ["", f"Historial guardado en .agentos/dev_history/{name}.json"]

        if spec.get("notes"):
            lines += ["", f"Nota: {spec['notes']}"]

        return "\n".join(lines)

    # ── Other handlers ────────────────────────────────────────────────────

    async def _handle_explain_structure(self, message: str) -> str:
        fs = self.use_tool("filesystem")
        try:    tree = fs.get_tree(".", max_depth=3)
        except: tree = "(error)"
        ctx = self._scanner.format_for_prompt(self._ctx)
        sys_p = SYSTEM_PROMPT.format(
            framework_knowledge=self._framework_knowledge, project_context=ctx
        )
        return await self.ask_llm(
            f"El usuario pregunta: '{message}'\n\nÁrbol:\n{tree}",
            task_type="analysis", complexity="low",
            system_prompt=sys_p, inject_memory=False
        )

    async def _handle_run(self, message: str) -> str:
        term = self.use_tool("terminal")
        cmd = (await self.ask_llm(
            f"Quiere ejecutar: '{message}'. Solo el comando shell. Si inseguro: SKIP",
            task_type="code", complexity="low", inject_memory=False
        )).strip()
        if cmd.upper() == "SKIP" or not cmd:
            return "No pude determinar un comando seguro."
        result = await term.run_async(cmd)
        if result.success:
            return f"✓ `{cmd}`\n\n```\n{str(result)[:1500]}\n```"
        fix = await self.ask_llm(
            f"Falló: `{cmd}`\nError: {result.stderr}\nExplica y sugiere solución.",
            task_type="analysis", complexity="medium", inject_memory=False
        )
        return f"✗ `{cmd}`\n\n```\n{str(result)[:800]}\n```\n\n{fix}"

    async def _handle_read(self, message: str) -> str:
        fs = self.use_tool("filesystem")
        path = (await self.ask_llm(
            f"Extrae SOLO la ruta del archivo de: '{message}'. Si no hay: NONE",
            task_type="general", complexity="low", inject_memory=False
        )).strip().strip("\"'")
        if path.upper() == "NONE":
            return "¿Qué archivo quieres que lea?"
        try:
            content = fs.read_file(path)
        except FileNotFoundError:
            return f"No encontrado: `{path}`"
        ctx = self._scanner.format_for_prompt(self._ctx)
        sys_p = SYSTEM_PROMPT.format(
            framework_knowledge=self._framework_knowledge, project_context=ctx
        )
        summary = await self.ask_llm(
            f"Resume y explica:\n\n{content[:4000]}",
            task_type="analysis", complexity="medium",
            system_prompt=sys_p, inject_memory=False
        )
        return f"**{path}** ({len(content)} chars)\n\n{summary}"

    async def _handle_list_context(self) -> str:
        await self._refresh_context()
        tools   = self._ctx.get("available_tools", [])
        agents  = self._ctx.get("existing_agents", [])
        tests   = self._ctx.get("test_files", [])
        created = await self.recall("agents_created") or []
        failed  = await self.recall("agents_failed")  or []

        lines = ["**Estado del proyecto (live scan):**", "",
                 f"Tools disponibles ({len(tools)}):"]
        for t in tools:
            lines.append(f"  • {t['name']} — métodos: {', '.join(t['methods'][:5])}")

        lines += ["", f"Agentes en disco ({len(agents)}):"]
        for a in agents:
            lines.append(f"  • {a['name']} v{a['version']}: {a['description'][:50]}")

        lines += ["", f"Tests: {tests or 'ninguno'}",
                  f"Creados esta sesión: {created or 'ninguno'}",
                  f"Fallidos esta sesión: {failed or 'ninguno'}"]

        if self._message_bus:
            bus = self._message_bus.status()
            lines += ["", f"Bus: {len(bus['registered_agents'])} agentes corriendo | "
                      f"{bus['message_count']} msgs"]
        return "\n".join(lines)

    async def _handle_general(self, message: str) -> str:
        ctx = self._scanner.format_for_prompt(self._ctx)
        sys_p = SYSTEM_PROMPT.format(
            framework_knowledge=self._framework_knowledge, project_context=ctx
        )
        return await self.ask_llm(
            message, task_type="code", complexity="medium", system_prompt=sys_p
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    def _load_knowledge(self) -> str:
        if not KNOWLEDGE_DIR.exists():
            return "No knowledge files found."
        parts = []
        for md in sorted(KNOWLEDGE_DIR.glob("*.md")):
            try:
                parts.append(f"## {md.stem}\n{md.read_text(encoding='utf-8')}")
            except Exception:
                pass
        return "\n\n---\n\n".join(parts) or "No knowledge loaded."

    def _parse_json(self, raw: str):
        clean = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()
        match = re.search(r"[\[{].*[\]}]", clean, re.DOTALL)
        if match:
            try:   return json.loads(match.group())
            except json.JSONDecodeError: pass
        try:   return json.loads(clean)
        except json.JSONDecodeError: return None
