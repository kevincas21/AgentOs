"""
AgentOS — core/review_gate.py  (Mejora: gate de revisión para código generado)

Every agent that dev_agent generates must pass through this gate BEFORE
being registered as a live service. Four sequential checks:

  1. PARSE     — valid Python (AST)
  2. SECURITY  — static scan for dangerous constructs
                 (shell=True, os.system, eval/exec, raw sockets,
                  secret-env access, terminal-policy tampering)
  3. LINT      — ruff, errors only (skipped gracefully if not installed)
  4. DRY-RUN   — import the module in an ISOLATED SUBPROCESS with
                 secrets stripped from env; the class must subclass
                 AgentBase and define handle()

Verdict: APPROVED / REJECTED with a human-readable report that
dev_agent feeds back into its repair loop.
"""

import ast
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SECRET_ENV = re.compile(r"(API_KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL)", re.IGNORECASE)


# ---------------------------------------------------------------------- #
#  Static security scan                                                   #
# ---------------------------------------------------------------------- #

class _SecurityScan(ast.NodeVisitor):
    """Flags constructs an auto-generated service agent has no business using."""

    FORBIDDEN_CALLS = {
        "eval", "exec", "compile", "__import__",
    }
    FORBIDDEN_ATTR_CALLS = {
        ("os", "system"), ("os", "popen"), ("os", "execv"), ("os", "execve"),
        ("os", "fork"), ("os", "kill"), ("os", "remove"), ("os", "rmdir"),
        ("shutil", "rmtree"),
        ("ctypes", "CDLL"),
    }
    FORBIDDEN_IMPORTS = {"ctypes", "socket", "pty", "pickle", "marshal"}

    def __init__(self):
        self.findings: list[str] = []

    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in self.FORBIDDEN_IMPORTS:
                self.findings.append(f"line {node.lineno}: forbidden import '{alias.name}'")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        root = (node.module or "").split(".")[0]
        if root in self.FORBIDDEN_IMPORTS:
            self.findings.append(f"line {node.lineno}: forbidden import '{node.module}'")
        self.generic_visit(node)

    def visit_Call(self, node):
        # eval(...) / exec(...)
        if isinstance(node.func, ast.Name) and node.func.id in self.FORBIDDEN_CALLS:
            self.findings.append(f"line {node.lineno}: forbidden call '{node.func.id}()'")

        if isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            base = node.func.value.id if isinstance(node.func.value, ast.Name) else None
            if base and (base, attr) in self.FORBIDDEN_ATTR_CALLS:
                self.findings.append(f"line {node.lineno}: forbidden call '{base}.{attr}()'")

            # subprocess.* with shell=True
            if base == "subprocess":
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        self.findings.append(f"line {node.lineno}: subprocess with shell=True")

            # os.environ access to secrets / os.getenv("...KEY...")
            if base == "os" and attr == "getenv" and node.args:
                a0 = node.args[0]
                if isinstance(a0, ast.Constant) and isinstance(a0.value, str) and SECRET_ENV.search(a0.value):
                    self.findings.append(f"line {node.lineno}: reads secret env var '{a0.value}'")

        self.generic_visit(node)

    def visit_Subscript(self, node):
        # os.environ["ANTHROPIC_API_KEY"]
        v = node.value
        if (isinstance(v, ast.Attribute) and v.attr == "environ"
                and isinstance(v.value, ast.Name) and v.value.id == "os"):
            s = node.slice
            if isinstance(s, ast.Constant) and isinstance(s.value, str) and SECRET_ENV.search(s.value):
                self.findings.append(f"line {node.lineno}: reads secret env var '{s.value}'")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        # tampering with terminal policy: something.policy = / SecurityPolicy import is fine,
        # but reassigning ._audit / .allowed_binaries on a tool is not
        if node.attr in {"_audit", "allowed_binaries"} and isinstance(node.ctx, ast.Store):
            self.findings.append(f"line {node.lineno}: attempts to modify terminal security attribute '{node.attr}'")
        self.generic_visit(node)


# ---------------------------------------------------------------------- #
#  Gate                                                                    #
# ---------------------------------------------------------------------- #

@dataclass
class GateReport:
    approved: bool
    checks: list[dict] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = ""):
        self.checks.append({"check": name, "ok": ok, "detail": detail})

    def summary(self) -> str:
        lines = [f"Review gate: {'APPROVED ✓' if self.approved else 'REJECTED ✗'}"]
        for c in self.checks:
            mark = "✓" if c["ok"] else "✗"
            lines.append(f"  [{mark}] {c['check']}" + (f" — {c['detail']}" if c["detail"] else ""))
        return "\n".join(lines)

    @property
    def first_failure(self) -> str:
        for c in self.checks:
            if not c["ok"]:
                return f"{c['check']}: {c['detail']}"
        return ""


class ReviewGate:
    def __init__(self, project_root: Path):
        self.root = Path(project_root)

    def review(self, agent_file: Path) -> GateReport:
        report = GateReport(approved=False)
        source = Path(agent_file).read_text()

        # 1 — PARSE
        try:
            tree = ast.parse(source)
            report.add("parse", True)
        except SyntaxError as e:
            report.add("parse", False, f"SyntaxError line {e.lineno}: {e.msg}")
            return report

        # 2 — SECURITY
        scan = _SecurityScan()
        scan.visit(tree)
        if scan.findings:
            report.add("security", False, "; ".join(scan.findings[:5]))
            return report
        report.add("security", True)

        # 3 — LINT (errors only; advisory if ruff missing)
        ok, detail = self._ruff(agent_file)
        report.add("lint", ok, detail)
        if not ok:
            return report

        # 4 — DRY-RUN import in isolated subprocess
        ok, detail = self._dry_run(agent_file)
        report.add("dry_run", ok, detail)
        if not ok:
            return report

        report.approved = True
        return report

    # ------------------------------------------------------------------ #

    def _ruff(self, agent_file: Path) -> tuple[bool, str]:
        try:
            r = subprocess.run(
                [sys.executable, "-m", "ruff", "check", "--select", "E9,F", str(agent_file)],
                capture_output=True, text=True, timeout=30, cwd=str(self.root),
            )
            if r.returncode == 0:
                return True, ""
            return False, (r.stdout or r.stderr).strip()[:300]
        except (FileNotFoundError, subprocess.TimeoutExpired, ModuleNotFoundError):
            return True, "(ruff not available — skipped)"
        except Exception as e:
            return True, f"(ruff error skipped: {e})"

    def _dry_run(self, agent_file: Path) -> tuple[bool, str]:
        """Import the module in a child process with secrets stripped."""
        probe = (
            "import importlib.util, inspect, sys\n"
            f"spec = importlib.util.spec_from_file_location('candidate', r'{agent_file}')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "from core.agent_base import AgentBase\n"
            "agents = [c for _, c in inspect.getmembers(mod, inspect.isclass)\n"
            "          if issubclass(c, AgentBase) and c is not AgentBase]\n"
            "assert agents, 'no AgentBase subclass found'\n"
            "cls = agents[0]\n"
            "assert getattr(cls, 'NAME', ''), 'agent has no NAME'\n"
            "assert callable(getattr(cls, 'handle', None)), 'agent has no handle()'\n"
            "print('DRYRUN_OK', cls.NAME)\n"
        )
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
        env["PYTHONPATH"] = str(self.root)
        try:
            r = subprocess.run(
                [sys.executable, "-c", probe],
                capture_output=True, text=True, timeout=30, env=env, cwd=str(self.root),
            )
            if r.returncode == 0 and "DRYRUN_OK" in r.stdout:
                return True, r.stdout.strip().replace("DRYRUN_OK ", "class: ")
            return False, (r.stderr or r.stdout).strip().splitlines()[-1][:300] if (r.stderr or r.stdout) else "unknown import failure"
        except subprocess.TimeoutExpired:
            return False, "import took >30s (possible blocking code at module level)"
        except Exception as e:
            return False, str(e)
