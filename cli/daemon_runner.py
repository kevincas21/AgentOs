#!/usr/bin/env python3
"""
AgentOS — cli/daemon_runner.py
Entry point for the background daemon process.
Called by daemon_start() on Windows or as a standalone script.

Usage: python cli/daemon_runner.py [--config path/to/config.json]
"""
import sys, os, json, asyncio
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

def load_env():
    ef = ROOT / ".env"
    if not ef.exists(): return
    for line in ef.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

def load_config() -> dict:
    cfg_file = ROOT / ".agentos" / "config.json"
    if cfg_file.exists():
        try: return json.loads(cfg_file.read_text())
        except: pass
    return {"activated_agents": ["dev_agent"]}

if __name__ == "__main__":
    load_env()
    config = load_config()
    from core.daemon import AgentOSDaemon
    asyncio.run(AgentOSDaemon(config).start())
