"""
AgentOS — tools/filesystem.py
Safe filesystem operations for agents.

Agents call:
    fs = self.use_tool("filesystem")
    fs.write_file("agents/sales/agent.py", content)
    fs.read_file("agents/dev_agent/knowledge/framework.md")
    fs.create_directory("agents/sales")
    fs.list_directory("agents/")
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Agents can only write inside this root (safety boundary)
WORKSPACE_ROOT = Path(os.getenv("AGENTOS_WORKSPACE", ".")).resolve()


class FilesystemTool:
    """
    Safe filesystem access for agents.
    All paths are resolved relative to WORKSPACE_ROOT.
    Agents cannot read/write outside the workspace.
    """

    NAME = "filesystem"

    def __init__(self, workspace_root: Optional[Path] = None):
        self.root = (workspace_root or WORKSPACE_ROOT).resolve()
        logger.debug(f"[FilesystemTool] Workspace root: {self.root}")

    def _resolve(self, path: str) -> Path:
        """Resolve a relative path safely inside workspace."""
        resolved = (self.root / path).resolve()
        # NOTE: str.startswith was vulnerable — "/workspace-evil" passes a
        # startswith("/workspace") check. is_relative_to compares path PARTS.
        if not resolved.is_relative_to(self.root):
            raise PermissionError(
                f"Path '{path}' resolves outside workspace root. "
                f"Agents cannot access files outside {self.root}"
            )
        return resolved

    # ------------------------------------------------------------------ #
    #  Read operations                                                     #
    # ------------------------------------------------------------------ #

    def read_file(self, path: str) -> str:
        """Read a text file and return its contents."""
        full_path = self._resolve(path)
        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not full_path.is_file():
            raise IsADirectoryError(f"Path is a directory: {path}")
        content = full_path.read_text(encoding="utf-8")
        logger.debug(f"[FilesystemTool] Read {path} ({len(content)} chars)")
        return content

    def file_exists(self, path: str) -> bool:
        """Check if a file exists."""
        return self._resolve(path).is_file()

    def directory_exists(self, path: str) -> bool:
        """Check if a directory exists."""
        return self._resolve(path).is_dir()

    def list_directory(self, path: str = ".", recursive: bool = False) -> list[dict]:
        """
        List files in a directory.
        Returns list of {name, type, size, path} dicts.
        """
        full_path = self._resolve(path)
        if not full_path.exists():
            raise FileNotFoundError(f"Directory not found: {path}")

        results = []
        if recursive:
            for item in sorted(full_path.rglob("*")):
                rel = item.relative_to(self.root)
                results.append({
                    "name": item.name,
                    "type": "file" if item.is_file() else "dir",
                    "size": item.stat().st_size if item.is_file() else None,
                    "path": str(rel),
                })
        else:
            for item in sorted(full_path.iterdir()):
                rel = item.relative_to(self.root)
                results.append({
                    "name": item.name,
                    "type": "file" if item.is_file() else "dir",
                    "size": item.stat().st_size if item.is_file() else None,
                    "path": str(rel),
                })
        return results

    def get_tree(self, path: str = ".", max_depth: int = 3) -> str:
        """Return a text tree representation of a directory."""
        full_path = self._resolve(path)
        lines = [str(full_path.name) + "/"]
        self._tree_recursive(full_path, lines, "", max_depth, 0)
        return "\n".join(lines)

    def _tree_recursive(self, path: Path, lines: list, prefix: str, max_depth: int, depth: int):
        if depth >= max_depth:
            return
        items = sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name))
        for i, item in enumerate(items):
            is_last = i == len(items) - 1
            connector = "└── " if is_last else "├── "
            suffix = "/" if item.is_dir() else ""
            lines.append(f"{prefix}{connector}{item.name}{suffix}")
            if item.is_dir():
                extension = "    " if is_last else "│   "
                self._tree_recursive(item, lines, prefix + extension, max_depth, depth + 1)

    # ------------------------------------------------------------------ #
    #  Write operations                                                    #
    # ------------------------------------------------------------------ #

    def write_file(self, path: str, content: str, overwrite: bool = True) -> str:
        """Write content to a file. Creates parent directories if needed."""
        full_path = self._resolve(path)
        if full_path.exists() and not overwrite:
            raise FileExistsError(f"File already exists: {path}")

        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")
        logger.info(f"[FilesystemTool] Wrote {path} ({len(content)} chars)")
        return f"Written: {path}"

    def append_to_file(self, path: str, content: str) -> str:
        """Append content to a file."""
        full_path = self._resolve(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        with open(full_path, "a", encoding="utf-8") as f:
            f.write(content)
        logger.debug(f"[FilesystemTool] Appended to {path}")
        return f"Appended to: {path}"

    def create_directory(self, path: str) -> str:
        """Create a directory (and all parents)."""
        full_path = self._resolve(path)
        full_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"[FilesystemTool] Created directory: {path}")
        return f"Directory created: {path}"

    def copy_file(self, source: str, destination: str) -> str:
        """Copy a file from source to destination."""
        src = self._resolve(source)
        dst = self._resolve(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        logger.info(f"[FilesystemTool] Copied {source} → {destination}")
        return f"Copied: {source} → {destination}"

    def delete_file(self, path: str) -> str:
        """Delete a file (not a directory)."""
        full_path = self._resolve(path)
        if not full_path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        full_path.unlink()
        logger.info(f"[FilesystemTool] Deleted: {path}")
        return f"Deleted: {path}"

    # ------------------------------------------------------------------ #
    #  Utility                                                             #
    # ------------------------------------------------------------------ #

    def find_files(self, pattern: str, search_path: str = ".") -> list[str]:
        """Find files matching a glob pattern."""
        full_path = self._resolve(search_path)
        return [
            str(p.relative_to(self.root))
            for p in full_path.rglob(pattern)
            if p.is_file()
        ]

    def workspace_info(self) -> dict:
        return {
            "root": str(self.root),
            "exists": self.root.exists(),
        }
