"""
AgentOS — tools/terminal.py  (v3 — hardened)

Security model (deny-by-default):
  1. ALLOWLIST  — only explicitly allowed binaries can run.
  2. NO SHELL   — commands run with shell=False (no `;`, `&&`, `|`, `$()` injection).
  3. SECRET SCRUB — API keys never reach child processes.
  4. ARG GUARDS — dangerous flags blocked even for allowed binaries.
  5. AUDIT LOG  — every allow/deny decision is recorded.

Agents call (API unchanged):
    term = self.use_tool("terminal")
    result = term.run("pip install requests")
    result = term.run_python("print('hello')")
"""

import asyncio
import logging
import os
import re
import shlex
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

WORKSPACE_ROOT = Path(os.getenv("AGENTOS_WORKSPACE", ".")).resolve()

# ------------------------------------------------------------------ #
#  Security policy                                                    #
# ------------------------------------------------------------------ #

# Binaries any agent may run unless its policy says otherwise.
DEFAULT_ALLOWED_BINARIES = {
    "python", "python3", "pip", "pip3",
    "git", "ls", "cat", "head", "tail", "grep", "find", "wc",
    "echo", "pwd", "which", "env", "mkdir", "touch", "cp", "mv",
    "pytest", "black", "node", "npm",
}

# Flags/patterns that are dangerous even on allowed binaries.
DANGEROUS_ARG_PATTERNS = [
    re.compile(r"^-{1,2}force$"),
    re.compile(r"^--hard$"),          # git reset --hard
    re.compile(r"^-rf?$|^-fr$"),      # rm-style recursive force (cp/mv misuse)
]

# Shell metacharacters → we run with shell=False, but reject them anyway
# so an LLM-built command can't smuggle a second command into an argument
# that some tool later evaluates.
SHELL_METACHARS = re.compile(r"[;&|`$<>\n]")

# Env vars that must NEVER reach a child process.
SECRET_ENV_PATTERNS = re.compile(
    r"(API_KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL)", re.IGNORECASE
)


class SecurityPolicy:
    """
    Per-agent execution policy. Deny by default.

        policy = SecurityPolicy(
            allowed_binaries={"python", "pip"},
            allow_network_installs=False,
        )
    """

    def __init__(
        self,
        allowed_binaries: Optional[set[str]] = None,
        extra_binaries: Optional[set[str]] = None,
        allow_network_installs: bool = True,
        max_timeout: int = 300,
    ):
        base = set(allowed_binaries) if allowed_binaries is not None else set(DEFAULT_ALLOWED_BINARIES)
        if extra_binaries:
            base |= set(extra_binaries)
        self.allowed_binaries = base
        self.allow_network_installs = allow_network_installs
        self.max_timeout = max_timeout

    def check(self, argv: list[str]) -> tuple[bool, str]:
        if not argv:
            return False, "Empty command"

        binary = Path(argv[0]).name  # normalize /usr/bin/python → python
        if binary not in self.allowed_binaries:
            return False, f"Binary '{binary}' is not in this agent's allowlist"

        if not self.allow_network_installs and binary in {"pip", "pip3", "npm"}:
            if any(a in ("install", "i", "download") for a in argv[1:]):
                return False, "Network installs are disabled for this agent"

        for arg in argv[1:]:
            for pat in DANGEROUS_ARG_PATTERNS:
                if pat.match(arg):
                    return False, f"Dangerous flag blocked: '{arg}'"

        return True, ""


class CommandResult:
    def __init__(self, command, stdout, stderr, returncode, duration_ms):
        self.command = command
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode
        self.duration_ms = duration_ms
        self.success = returncode == 0

    def __str__(self):
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr and not self.success:
            parts.append(f"[stderr] {self.stderr}")
        if not self.success:
            parts.append(f"[exit code: {self.returncode}]")
        return "\n".join(parts) or "(no output)"

    def to_dict(self):
        return {
            "command": self.command,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "returncode": self.returncode,
            "duration_ms": self.duration_ms,
            "success": self.success,
        }


class TerminalTool:
    """
    Hardened terminal access for agents.

    Key differences vs v2:
      - shell=False always (argv list, parsed via shlex)
      - deny-by-default allowlist via SecurityPolicy
      - secrets scrubbed from child env
      - full audit trail (.audit())
    """

    NAME = "terminal"

    def __init__(
        self,
        workspace_root: Optional[Path] = None,
        timeout: int = 60,
        policy: Optional[SecurityPolicy] = None,
        # Back-compat with v2 signature:
        allowed_commands: Optional[list[str]] = None,
    ):
        self.root = (workspace_root or WORKSPACE_ROOT).resolve()
        self.timeout = timeout
        if policy is None and allowed_commands is not None:
            policy = SecurityPolicy(allowed_binaries=set(allowed_commands))
        self.policy = policy or SecurityPolicy()
        self._history: list[CommandResult] = []
        self._audit: list[dict] = []

    # ------------------------------------------------------------------ #
    #  Safety pipeline                                                     #
    # ------------------------------------------------------------------ #

    def _parse(self, command: str) -> tuple[Optional[list[str]], str]:
        """Parse to argv; reject shell metacharacters and bad quoting."""
        if SHELL_METACHARS.search(command):
            return None, "Shell metacharacters (;|&`$<>) are not allowed — run one command at a time"
        try:
            argv = shlex.split(command)
        except ValueError as e:
            return None, f"Could not parse command safely: {e}"
        if not argv:
            return None, "Empty command"
        return argv, ""

    def _gate(self, command: str) -> tuple[Optional[list[str]], str]:
        """Full pipeline: parse → policy. Records audit entry."""
        argv, reason = self._parse(command)
        if argv is not None:
            ok, reason = self.policy.check(argv)
            if not ok:
                argv = None
        self._audit.append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "command": command,
            "allowed": argv is not None,
            "reason": reason,
        })
        if argv is None:
            logger.warning(f"[TerminalTool] DENIED: {command!r} — {reason}")
        return argv, reason

    def _child_env(self, extra: Optional[dict] = None) -> dict:
        """Environment for children with all secrets removed."""
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV_PATTERNS.search(k)}
        if extra:
            env.update({k: v for k, v in extra.items() if not SECRET_ENV_PATTERNS.search(k)})
        return env

    def _resolve_cwd(self, cwd: Optional[str]) -> str:
        if not cwd:
            return str(self.root)
        resolved = (self.root / cwd).resolve()
        if not resolved.is_relative_to(self.root):
            logger.warning(f"[TerminalTool] cwd '{cwd}' escapes workspace — using root")
            return str(self.root)
        return str(resolved)

    def _cap_timeout(self, timeout: Optional[int]) -> int:
        t = timeout or self.timeout
        return min(t, self.policy.max_timeout)

    # ------------------------------------------------------------------ #
    #  Execution                                                           #
    # ------------------------------------------------------------------ #

    def run(self, command: str, cwd: Optional[str] = None,
            env: Optional[dict] = None, timeout: Optional[int] = None) -> CommandResult:
        argv, reason = self._gate(command)
        if argv is None:
            return CommandResult(command, "", reason, -1, 0)

        work_dir = self._resolve_cwd(cwd)
        effective_timeout = self._cap_timeout(timeout)
        start = time.perf_counter()

        try:
            result = subprocess.run(
                argv,                      # ← list, shell=False: no injection
                capture_output=True,
                text=True,
                cwd=work_dir,
                timeout=effective_timeout,
                env=self._child_env(env),
            )
            duration_ms = (time.perf_counter() - start) * 1000
            cmd_result = CommandResult(
                command, result.stdout.strip(), result.stderr.strip(),
                result.returncode, duration_ms,
            )
            level = logging.DEBUG if cmd_result.success else logging.WARNING
            logger.log(level, f"[TerminalTool] [{result.returncode}] {command[:60]} ({duration_ms:.0f}ms)")
            self._history.append(cmd_result)
            return cmd_result

        except subprocess.TimeoutExpired:
            logger.error(f"[TerminalTool] Timeout after {effective_timeout}s: {command}")
            r = CommandResult(command, "", f"Timed out after {effective_timeout}s", -1, effective_timeout * 1000)
            self._history.append(r)
            return r
        except FileNotFoundError:
            r = CommandResult(command, "", f"Binary not found: {argv[0]}", -1, 0)
            self._history.append(r)
            return r
        except Exception as e:
            logger.error(f"[TerminalTool] Error running {command!r}: {e}")
            r = CommandResult(command, "", str(e), -1, 0)
            self._history.append(r)
            return r

    async def run_async(self, command: str, cwd: Optional[str] = None,
                        timeout: Optional[int] = None) -> CommandResult:
        argv, reason = self._gate(command)
        if argv is None:
            return CommandResult(command, "", reason, -1, 0)

        work_dir = self._resolve_cwd(cwd)
        effective_timeout = self._cap_timeout(timeout)
        start = time.perf_counter()

        try:
            proc = await asyncio.create_subprocess_exec(   # ← exec, not shell
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=work_dir,
                env=self._child_env(),
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=effective_timeout)
            except asyncio.TimeoutError:
                proc.kill()
                return CommandResult(command, "", f"Timed out after {effective_timeout}s", -1, 0)

            duration_ms = (time.perf_counter() - start) * 1000
            r = CommandResult(command, stdout.decode().strip(), stderr.decode().strip(),
                              proc.returncode, duration_ms)
            self._history.append(r)
            return r
        except FileNotFoundError:
            return CommandResult(command, "", f"Binary not found: {argv[0]}", -1, 0)
        except Exception as e:
            return CommandResult(command, "", str(e), -1, 0)

    # ------------------------------------------------------------------ #
    #  Convenience (API-compatible with v2)                                #
    # ------------------------------------------------------------------ #

    def run_python(self, code: str, timeout: int = 30) -> CommandResult:
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False,
                                         dir=self.root) as f:
            f.write(code)
            tmp = f.name
        try:
            return self.run(f"python {shlex.quote(tmp)}", timeout=timeout)
        finally:
            os.unlink(tmp)

    def install_package(self, package: str) -> CommandResult:
        # Validate the package name so an LLM can't inject pip flags.
        if not re.fullmatch(r"[A-Za-z0-9._\-\[\]=<>,]+", package):
            return CommandResult(f"pip install {package}", "",
                                 "Invalid package name", -1, 0)
        return self.run(f"pip install {package} -q")

    def git(self, args: str, cwd: Optional[str] = None) -> CommandResult:
        return self.run(f"git {args}", cwd=cwd)

    # ------------------------------------------------------------------ #
    #  History & audit                                                     #
    # ------------------------------------------------------------------ #

    def history(self, last_n: int = 10) -> list[dict]:
        return [r.to_dict() for r in self._history[-last_n:]]

    def audit(self, last_n: int = 20) -> list[dict]:
        """Every allow/deny decision — useful for the watchdog and debugging."""
        return self._audit[-last_n:]

    def last(self) -> Optional[CommandResult]:
        return self._history[-1] if self._history else None
