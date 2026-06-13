"""Tests for core/manifest.py, core/scheduler.py and core/review_gate.py."""
import asyncio
import textwrap
import pytest

from core.manifest import AgentManifest, ScheduleEntry, load_all
from core.review_gate import ReviewGate
from core.scheduler import Scheduler
from conftest import EchoAgent, ROOT


# ================================================================ #
#  Manifest                                                         #
# ================================================================ #

def test_defaults_are_the_safest_possible():
    m = AgentManifest.default_for("mystery")
    assert m.binaries == set()            # nothing executable
    assert m.network_installs is False
    assert m.model_tier == "low"


def test_manifest_loads_from_yaml(tmp_path):
    d = tmp_path / "backup_agent"
    d.mkdir()
    (d / "agent.py").write_text("# stub")
    (d / "manifest.yaml").write_text(textwrap.dedent("""\
        description: test agent
        model_tier: medium
        permissions:
          binaries: [git, ls]
          network_installs: true
        schedule:
          - every: 1h
            message: "do the thing"
    """))
    m = AgentManifest.load(d)
    assert m.name == "backup_agent"
    assert m.binaries == {"git", "ls"}
    assert m.network_installs is True
    assert m.schedule[0].every_seconds == 3600


def test_invalid_manifest_falls_back_to_safe_defaults(tmp_path):
    d = tmp_path / "bad_agent"
    d.mkdir()
    (d / "agent.py").write_text("# stub")
    (d / "manifest.yaml").write_text("model_tier: galactic\n")
    m = AgentManifest.load(d)
    assert m.binaries == set()            # fail closed, not open


def test_schedule_rejects_garbage():
    with pytest.raises(ValueError):
        ScheduleEntry.parse({"every": "soon", "message": "x"})
    with pytest.raises(ValueError):
        ScheduleEntry.parse({"every": "5s", "message": "too fast"})  # <10s
    with pytest.raises(ValueError):
        ScheduleEntry.parse({"every": "1h", "message": ""})


def test_security_policy_bridge():
    m = AgentManifest(name="x", binaries={"echo"}, network_installs=False)
    policy = m.security_policy()
    assert policy.check(["echo", "hi"])[0]
    assert not policy.check(["python", "-V"])[0]


def test_load_all_finds_real_agents():
    manifests = load_all(ROOT / "agents")
    assert "watchdog" in manifests
    assert manifests["watchdog"].binaries == set()   # watchdog runs nothing


# ================================================================ #
#  Scheduler                                                        #
# ================================================================ #

@pytest.mark.asyncio
async def test_scheduler_delivers_jobs(bus, monkeypatch):
    agent = EchoAgent(message_bus=bus)
    await agent.start()
    bus.register("echo", agent)

    m = AgentManifest(name="echo",
                      schedule=[ScheduleEntry(every_seconds=10, message="tick")])
    sched = Scheduler(message_bus=bus, manifests={"echo": m})

    # Shrink waits so the test runs in milliseconds
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: real_sleep(min(s, 0.05)))

    await sched.start()
    await real_sleep(0.3)
    await sched.stop()

    runs = sched.history()
    assert runs and runs[0]["ok"] is True
    assert runs[0]["agent"] == "echo"


@pytest.mark.asyncio
async def test_scheduler_records_failures(bus, monkeypatch):
    m = AgentManifest(name="ghost",
                      schedule=[ScheduleEntry(every_seconds=10, message="tick")])
    sched = Scheduler(message_bus=bus, manifests={"ghost": m})

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda s: real_sleep(min(s, 0.05)))

    await sched.start()
    await real_sleep(0.3)
    await sched.stop()

    assert sched.status()["runs_failed"] >= 1


# ================================================================ #
#  Review gate                                                      #
# ================================================================ #

GOOD_AGENT = textwrap.dedent("""\
    from core.agent_base import AgentBase

    class GoodAgent(AgentBase):
        NAME = "good"
        DESCRIPTION = "A well-behaved agent"
        TOOLS = []

        async def handle(self, message: str, context: dict) -> str:
            return "ok"
""")


@pytest.fixture
def gate():
    return ReviewGate(ROOT)


def _write(tmp_path, code):
    f = tmp_path / "candidate.py"
    f.write_text(code)
    return f


def test_gate_approves_clean_agent(gate, tmp_path):
    report = gate.review(_write(tmp_path, GOOD_AGENT))
    assert report.approved, report.summary()


def test_gate_rejects_syntax_error(gate, tmp_path):
    report = gate.review(_write(tmp_path, "def broken(:\n  pass"))
    assert not report.approved
    assert report.checks[0]["check"] == "parse"


@pytest.mark.parametrize("payload", [
    "import os\nos.system('rm -rf /')",
    "eval(input())",
    "import subprocess\nsubprocess.run('ls', shell=True)",
    "import socket",
    "import os\nkey = os.getenv('ANTHROPIC_API_KEY')",
    "import os\nkey = os.environ['OPENAI_API_KEY']",
    "import shutil\nshutil.rmtree('/')",
])
def test_gate_rejects_dangerous_code(gate, tmp_path, payload):
    code = GOOD_AGENT + "\n" + payload
    report = gate.review(_write(tmp_path, code))
    assert not report.approved, f"NOT REJECTED:\n{payload}"
    assert any(c["check"] == "security" and not c["ok"] for c in report.checks)


def test_gate_rejects_non_agent_module(gate, tmp_path):
    report = gate.review(_write(tmp_path, "x = 42\n"))
    assert not report.approved
    # passes parse/security/lint, fails dry-run (no AgentBase subclass)
    assert report.checks[-1]["check"] == "dry_run"
