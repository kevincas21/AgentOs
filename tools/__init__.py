"""
AgentOS — tools/__init__.py
Tool registry: maps string names to tool classes.

When an agent declares:
    TOOLS = ["filesystem", "terminal"]

agent_base._setup_tools() looks up each name here.
"""

from tools.filesystem import FilesystemTool
from tools.terminal import TerminalTool

TOOL_REGISTRY = {
    "filesystem": FilesystemTool,
    "terminal":   TerminalTool,
}

__all__ = ["TOOL_REGISTRY", "FilesystemTool", "TerminalTool"]
