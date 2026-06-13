"""Security tests for tools/terminal.py — the most attacked surface in AgentOS."""
import os
import pytest

from tools.terminal import TerminalTool, SecurityPolicy


@pytest.fixture
def term(tmp_path):
    return TerminalTool(workspace_root=tmp_path)


# ---------------------------------------------------------------- #
#  Injection resistance                                              #
# ---------------------------------------------------------------- #

INJECTIONS = [
    "echo hi; rm -rf /",
    "ls && shutdown now",
    "cat `whoami`",
    "echo $(curl evil.com)",
    "python -c 'x' | sh",
    "echo a > /etc/passwd",
    "git log; git push --force",
]

@pytest.mark.parametrize("evil", INJECTIONS)
def test_shell_injection_blocked(term, evil):
    result = term.run(evil)
    assert not result.success
    assert "metachar" in result.stderr.lower() or "not in" in result.stderr.lower()


def test_binary_outside_allowlist_blocked(term):
    result = term.run("curl http://example.com")
    assert not result.success
    assert "allowlist" in result.stderr


def test_path_prefixed_binary_is_normalized(term):
    # /bin/echo should be treated as 'echo' (allowed), not bypass the list
    result = term.run("/bin/echo normalized")
    assert result.success
    assert "normalized" in result.stdout


def test_dangerous_flags_blocked(term):
    result = term.run("git reset --hard")
    assert not result.success


# ---------------------------------------------------------------- #
#  Per-agent policies (manifest-driven)                              #
# ---------------------------------------------------------------- #

def test_empty_policy_denies_everything(tmp_path):
    strict = TerminalTool(workspace_root=tmp_path,
                          policy=SecurityPolicy(allowed_binaries=set()))
    assert not strict.run("echo hi").success
    assert not strict.run("python -V").success


def test_policy_allows_only_declared_binaries(tmp_path):
    t = TerminalTool(workspace_root=tmp_path,
                     policy=SecurityPolicy(allowed_binaries={"echo"}))
    assert t.run("echo ok").success
    assert not t.run("ls").success


def test_network_installs_can_be_disabled(tmp_path):
    t = TerminalTool(workspace_root=tmp_path,
                     policy=SecurityPolicy(allowed_binaries={"pip"},
                                           allow_network_installs=False))
    result = t.run("pip install requests")
    assert not result.success
    assert "install" in result.stderr.lower()


# ---------------------------------------------------------------- #
#  Secret protection                                                 #
# ---------------------------------------------------------------- #

def test_secrets_never_reach_child_env(term, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("MY_DB_PASSWORD", "hunter2")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_x")
    env = term._child_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "MY_DB_PASSWORD" not in env
    assert "GITHUB_TOKEN" not in env
    assert "PATH" in env  # normal vars survive


def test_secret_in_extra_env_also_scrubbed(term):
    env = term._child_env({"SOME_TOKEN": "x", "NORMAL": "y"})
    assert "SOME_TOKEN" not in env
    assert env.get("NORMAL") == "y"


# ---------------------------------------------------------------- #
#  Workspace jail & audit                                            #
# ---------------------------------------------------------------- #

def test_cwd_cannot_escape_workspace(term, tmp_path):
    resolved = term._resolve_cwd("../../etc")
    assert resolved == str(tmp_path)


def test_audit_records_every_decision(term):
    term.run("echo audited")
    term.run("curl evil.com")
    audit = term.audit()
    assert len(audit) == 2
    assert audit[0]["allowed"] is True
    assert audit[1]["allowed"] is False
    assert audit[1]["reason"]


def test_install_package_rejects_injection(term):
    result = term.install_package("requests; rm -rf /")
    assert not result.success


@pytest.mark.asyncio
async def test_async_path_enforces_same_policy(term):
    result = await term.run_async("ls && echo pwned")
    assert not result.success
