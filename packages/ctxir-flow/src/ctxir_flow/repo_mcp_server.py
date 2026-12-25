"""Zero-dependency read-only Git & Repository MCP stdio server for `ctxir-flow`.

Exposes deterministic, sandboxed tools over JSON-RPC 2.0 stdio:
  - `git_diff_stat`: concise `git diff --stat` for a ref range
  - `git_recent_commits`: recent commit subjects & hashes
  - `read_repo_file`: safely read a bounded slice of any file inside the repo root
  - `search_repo_files`: list files matching a substring pattern inside the repo

Run directly (typically launched by `Flow.mount_mcp_stdio`):
    python -m ctxir_flow.repo_mcp_server --repo .
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "git_diff_stat",
        "description": "Return git diff --stat for a revision range (e.g. HEAD~1..HEAD).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rev_range": {"type": "string"},
            },
            "required": [],
        },
    },
    {
        "name": "git_recent_commits",
        "description": "Return the N most recent commit hashes and subjects.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer"},
            },
            "required": [],
        },
    },
    {
        "name": "read_repo_file",
        "description": "Read a bounded line range from a file inside the repository root.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "max_lines": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "search_repo_files",
        "description": "Find relative repository file paths containing a query substring.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
]


def _safe_resolve(repo_root: Path, rel_path: str) -> Path:
    root = repo_root.resolve()
    target = (root / rel_path).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes repository root: {rel_path}") from exc
    return target


def _run_git(repo_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15.0,
        check=False,
    )
    out = (proc.stdout or "").strip()
    if proc.returncode != 0 and not out:
        return f"git error: {(proc.stderr or '').strip()}"
    return out or "(empty)"


def dispatch_tool(repo_root: Path, name: str, args: dict[str, Any]) -> str:
    if name == "git_diff_stat":
        rev_range = str(args.get("rev_range") or "HEAD~1..HEAD").strip()
        if rev_range.startswith("-"):
            raise ValueError("rev_range must not start with '-'")
        return _run_git(repo_root, ["diff", "--stat", rev_range])

    if name == "git_recent_commits":
        limit = max(1, min(20, int(args.get("limit") or 5)))
        return _run_git(repo_root, ["log", "--oneline", f"-n{limit}"])

    if name == "read_repo_file":
        rel = str(args.get("path") or "").strip()
        if not rel:
            raise ValueError("missing required argument: path")
        target = _safe_resolve(repo_root, rel)
        if not target.is_file():
            return f"error: file not found: {rel}"
        start_line = max(1, int(args.get("start_line") or 1))
        max_lines = max(1, min(120, int(args.get("max_lines") or 60)))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        sliced = lines[start_line - 1 : start_line - 1 + max_lines]
        return "\n".join(f"{i}: {ln}" for i, ln in enumerate(sliced, start=start_line)) or "(empty file)"

    if name == "search_repo_files":
        query = str(args.get("query") or "").strip().lower()
        limit = max(1, min(50, int(args.get("limit") or 20)))
        tracked = _run_git(repo_root, ["ls-files"]).splitlines()
        matches = [p for p in tracked if query in p.lower()][:limit]
        return "\n".join(matches) if matches else "(no matching files)"

    raise ValueError(f"unknown MCP tool: {name}")


def serve_stdio(repo_root: Path) -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(msg, dict) or "id" not in msg:
            continue
        req_id = msg["id"]
        method = msg.get("method")
        params = msg.get("params") or {}
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "ctxir-repo-mcp", "version": "0.3.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS_SPEC}
            elif method == "tools/call":
                t_name = str(params.get("name") or "")
                t_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
                text = dispatch_tool(repo_root, t_name, t_args)
                result = {"content": [{"type": "text", "text": text}]}
            else:
                result = {}
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Read-only Git/Repo MCP stdio server for ctxir-flow")
    parser.add_argument("--repo", default=".", help="Path to repository root")
    args = parser.parse_args(argv)
    serve_stdio(Path(args.repo).resolve())


if __name__ == "__main__":
    main()
