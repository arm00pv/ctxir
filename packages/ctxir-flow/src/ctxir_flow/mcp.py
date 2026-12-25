"""Live MCP stdio & Streamable HTTP tool mounting built on `ctxir` canonicalization."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import ctxir
from ctxir_flow.tools import ToolSpec


class McpDriftError(RuntimeError):
    """Raised when a mounted MCP server's tool schemas drifted from a strict lockfile."""

    def __init__(self, report: ctxir.McpDriftReport) -> None:
        self.report = report
        super().__init__(
            f"MCP server `{report.server_name}` drifted from lockfile: "
            f"added={report.added_tools}, removed={report.removed_tools}, modified={report.modified_tools}"
        )


@dataclass(frozen=True)
class McpMountResult:
    """Summary returned when mounting an MCP server onto a `Flow`."""

    server_name: str
    transport: str
    fingerprint_blake3: str
    tool_names: tuple[str, ...]
    drift_report: ctxir.McpDriftReport | None = None


def _extract_mcp_call_text(result: Any) -> str:
    """Convert an MCP `tools/call` JSON-RPC result into a deterministic string."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text" and "text" in item:
                        parts.append(str(item["text"]))
                    else:
                        parts.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
                else:
                    parts.append(str(item))
            if parts:
                return "\n".join(parts)
        return json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)
    return json.dumps(result, ensure_ascii=False, sort_keys=True, default=str)


class McpHttpClient:
    """Zero-dependency JSON-RPC 2.0 Streamable HTTP MCP client."""

    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.url = url
        self.headers = dict(headers or {})
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._next_id = 0
        self._initialized = False

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self.headers,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):
            if data.get("id") is not None and data.get("id") != req_id:
                raise RuntimeError(f"MCP HTTP response id mismatch: expected {req_id}, got {data.get('id')}")
            if data.get("error"):
                err = data["error"]
                raise RuntimeError(f"MCP HTTP error ({method}): {err}")
            return data.get("result")
        return data

    def initialize(self) -> None:
        if self._initialized:
            return
        try:
            self._rpc(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "ctxir-flow", "version": "0.2.0"},
                },
            )
        except Exception:
            # Some lightweight MCP HTTP servers expose tools/list directly without initialize.
            pass
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        self.initialize()
        res = self._rpc("tools/list", {})
        if isinstance(res, dict) and isinstance(res.get("tools"), list):
            return list(res["tools"])
        if isinstance(res, list):
            return list(res)
        return []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.initialize()
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return _extract_mcp_call_text(res)

    def close(self) -> None:
        return None


class McpStdioClient:
    """Zero-dependency JSON-RPC 2.0 stdio subprocess MCP client."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        if not command:
            raise ValueError("MCP stdio command must be non-empty")
        self.command = list(command)
        self.timeout_s = float(timeout_s)
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=merged_env,
            cwd=str(cwd) if cwd is not None else None,
        )
        self._lock = threading.Lock()
        self._next_id = 0
        self._initialized = False

    def _send_line(self, obj: dict[str, Any]) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("MCP stdio subprocess stdin is closed")
        line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(line)
        self._proc.stdin.flush()

    def _read_response(self, expected_id: int) -> dict[str, Any]:
        if self._proc.stdout is None:
            raise RuntimeError("MCP stdio subprocess stdout is closed")
        while True:
            raw_line = self._proc.stdout.readline()
            if not raw_line:
                stderr_txt = ""
                if self._proc.stderr is not None:
                    try:
                        stderr_txt = self._proc.stderr.read(400).decode("utf-8", errors="replace").strip()
                    except Exception:
                        pass
                raise RuntimeError(f"MCP stdio subprocess exited unexpectedly. {stderr_txt}".strip())
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                msg = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("id") == expected_id:
                return msg

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            self._send_line(payload)
            msg = self._read_response(req_id)
        if msg.get("error"):
            raise RuntimeError(f"MCP stdio error ({method}): {msg['error']}")
        return msg.get("result")

    def initialize(self) -> None:
        if self._initialized:
            return
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "ctxir-flow", "version": "0.2.0"},
            },
        )
        with self._lock:
            self._send_line({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        self.initialize()
        res = self._rpc("tools/list", {})
        if isinstance(res, dict) and isinstance(res.get("tools"), list):
            return list(res["tools"])
        if isinstance(res, list):
            return list(res)
        return []

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.initialize()
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return _extract_mcp_call_text(res)

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass

    def __enter__(self) -> McpStdioClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def discover_and_wrap_mcp_tools(
    client: McpHttpClient | McpStdioClient,
    *,
    server_name: str,
    transport: str,
    lockfile: str | Path | None = None,
    strict_lock: bool = False,
) -> tuple[list[ToolSpec], McpMountResult]:
    """Discover MCP tools, canonicalize via `ctxir`, check optional lockfile, and return `ToolSpec`s."""
    raw_tools = client.list_tools()
    snapshot = ctxir.canonicalize_mcp_tools(raw_tools, server_name=server_name)

    drift_report: ctxir.McpDriftReport | None = None
    if lockfile is not None:
        lock_path = Path(lockfile)
        if lock_path.exists():
            registry = ctxir.McpSchemaRegistry.load_lockfile(lock_path)
            drift_report = registry.check_drift(snapshot)
            if strict_lock and drift_report.drifted:
                raise McpDriftError(drift_report)
        elif strict_lock:
            raise FileNotFoundError(f"MCP lockfile not found for strict_lock=True: {lock_path}")

    specs: list[ToolSpec] = []
    for canonical in snapshot.tools:
        t_name = str(canonical["name"])
        t_desc = str(canonical.get("description") or f"MCP tool {t_name}")
        t_schema = dict(canonical.get("inputSchema") or {"type": "object", "properties": {}})

        def _make_caller(tool_name: str) -> Any:
            def _invoke(**kwargs: Any) -> str:
                return client.call_tool(tool_name, kwargs)

            return _invoke

        specs.append(
            ToolSpec(
                name=t_name,
                description=t_desc,
                parameters=t_schema,
                fn=_make_caller(t_name),
            )
        )

    mount_res = McpMountResult(
        server_name=server_name,
        transport=transport,
        fingerprint_blake3=snapshot.fingerprint_blake3,
        tool_names=tuple(s.name for s in specs),
        drift_report=drift_report,
    )
    return specs, mount_res
