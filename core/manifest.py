"""
AgentOS — core/manifest.py  (Mejora: manifiesto declarativo por agente)

Each agent folder may contain a `manifest.yaml` declaring what the agent
IS and what it MAY do. Humans audit an agent in 10 seconds; the watchdog,
the scheduler and the review gate reason over it programmatically.

Example — agents/backup_agent/manifest.yaml:

    name: backup_agent
    description: Commits project changes to git every hour
    model_tier: low                  # low | medium | high
    permissions:
      binaries: [git, ls]            # terminal allowlist (deny-by-default)
      network_installs: false        # may it run `pip install`?
      filesystem: workspace          # workspace | none
    topics:
      - "topic:agent_created"
    schedule:
      - every: 1h
        message: "run backup cycle"

Everything is optional; missing fields fall back to safe defaults
(SAFEST possible: no binaries, no installs, low tier).
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

VALID_TIERS = {"low", "medium", "high"}
VALID_FS = {"workspace", "none"}

# Suffix → seconds for schedule parsing ("30s", "15m", "2h", "1d")
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


@dataclass
class ScheduleEntry:
    every_seconds: int
    message: str

    @classmethod
    def parse(cls, raw: dict) -> "ScheduleEntry":
        every = str(raw.get("every", "")).strip().lower()
        if not every or every[-1] not in _UNITS or not every[:-1].isdigit():
            raise ValueError(f"Invalid schedule interval: '{every}' (use e.g. 30s, 15m, 2h, 1d)")
        seconds = int(every[:-1]) * _UNITS[every[-1]]
        if seconds < 10:
            raise ValueError(f"Schedule interval too short: {every} (minimum 10s)")
        message = str(raw.get("message", "")).strip()
        if not message:
            raise ValueError("Schedule entry needs a 'message'")
        return cls(every_seconds=seconds, message=message)


@dataclass
class AgentManifest:
    name: str
    description: str = ""
    model_tier: str = "low"
    binaries: set[str] = field(default_factory=set)       # deny-by-default
    network_installs: bool = False
    filesystem: str = "workspace"
    topics: list[str] = field(default_factory=list)
    schedule: list[ScheduleEntry] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)   # typical requests, used by the orchestrator
    source_path: Optional[Path] = None

    # ------------------------------------------------------------------ #

    @classmethod
    def default_for(cls, name: str) -> "AgentManifest":
        """Safe defaults when an agent ships no manifest."""
        return cls(name=name)

    @classmethod
    def load(cls, agent_dir: Path) -> "AgentManifest":
        """Load manifest.yaml from an agent folder. Falls back to defaults."""
        name = agent_dir.name
        path = agent_dir / "manifest.yaml"
        if yaml is None or not path.exists():
            return cls.default_for(name)
        try:
            raw = yaml.safe_load(path.read_text()) or {}
            return cls.from_dict(raw, name=name, source_path=path)
        except Exception as e:
            logger.error(f"[Manifest] Invalid manifest for '{name}': {e} — using safe defaults")
            return cls.default_for(name)

    @classmethod
    def from_dict(cls, raw: dict, name: str = "", source_path: Optional[Path] = None) -> "AgentManifest":
        errors = []

        m_name = str(raw.get("name") or name).strip()
        if not m_name:
            errors.append("missing 'name'")

        tier = str(raw.get("model_tier", "low")).lower()
        if tier not in VALID_TIERS:
            errors.append(f"model_tier must be one of {sorted(VALID_TIERS)}")

        perms = raw.get("permissions") or {}
        binaries = set(str(b) for b in (perms.get("binaries") or []))
        fs = str(perms.get("filesystem", "workspace")).lower()
        if fs not in VALID_FS:
            errors.append(f"filesystem must be one of {sorted(VALID_FS)}")

        schedule = []
        for entry in raw.get("schedule") or []:
            try:
                schedule.append(ScheduleEntry.parse(entry))
            except ValueError as e:
                errors.append(str(e))

        if errors:
            raise ValueError("; ".join(errors))

        return cls(
            name=m_name,
            description=str(raw.get("description", "")),
            model_tier=tier,
            binaries=binaries,
            network_installs=bool(perms.get("network_installs", False)),
            filesystem=fs,
            topics=[str(t) for t in (raw.get("topics") or [])],
            schedule=schedule,
            examples=[str(e) for e in (raw.get("examples") or [])][:5],
            source_path=source_path,
        )

    # ------------------------------------------------------------------ #
    #  Bridges to the rest of the system                                   #
    # ------------------------------------------------------------------ #

    def security_policy(self):
        """Build the TerminalTool policy this agent is entitled to."""
        from tools.terminal import SecurityPolicy
        return SecurityPolicy(
            allowed_binaries=self.binaries,          # empty set = nothing allowed
            allow_network_installs=self.network_installs,
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "model_tier": self.model_tier,
            "permissions": {
                "binaries": sorted(self.binaries),
                "network_installs": self.network_installs,
                "filesystem": self.filesystem,
            },
            "topics": self.topics,
            "examples": self.examples,
            "schedule": [{"every_seconds": s.every_seconds, "message": s.message} for s in self.schedule],
        }


def load_all(agents_root: Path) -> dict[str, AgentManifest]:
    """Load manifests for every agent folder under agents/."""
    manifests = {}
    if not agents_root.exists():
        return manifests
    for d in sorted(agents_root.iterdir()):
        if d.is_dir() and (d / "agent.py").exists():
            manifests[d.name] = AgentManifest.load(d)
    return manifests
