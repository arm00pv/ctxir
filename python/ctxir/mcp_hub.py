"""ctxir-mcp: Deterministic MCP Tool Canonicalizer, Lockfile & Live Stdio/HTTP Proxy Bridge.

Prevents MCP servers from silently busting LLM KV-cache prefixes by:
  - Sorting tools deterministically by name and recursively sorting JSON Schema keys.
  - Computing a canonical BLAKE3 prefix fingerprint matching `ctxir-core`'s `ToolSet` hash.
  - Pinning tool inventories to `ctxir-mcp.lock.json` and pinpointing exact tool additions,
    removals, or schema mutations (`McpDriftReport`).
  - Providing a drop-in JSON-RPC 2.0 `tools/list` canonicalizing interceptor (`McpJsonRpcInterceptor`)
    with optional strict lock enforcement (returning JSON-RPC error `-32001` on drift).
  - Running a live transparent MCP stdio subprocess proxy (`run_mcp_stdio_proxy`) for Claude Desktop,
    Cursor, and Windsurf, plus an HTTP JSON-RPC proxy (`McpHttpProxyServer`) for Streamable HTTP MCP.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from ctxir._core import ContextFrame, ToolDef


def _canonicalize_json_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_value(val[k]) for k in sorted(val.keys(), key=str)}
    if isinstance(val, list):
        return [_canonicalize_json_value(item) for item in val]
    return val


def _extract_raw_tools(raw: Any) -> list[dict[str, Any]]:
    """Accept an MCP `tools/list` JSON-RPC envelope, `{"tools": [...]}`, or bare list."""
    if isinstance(raw, list):
        return [t for t in raw if isinstance(t, dict)]
    if isinstance(raw, dict):
        if isinstance(raw.get("result"), dict) and isinstance(raw["result"].get("tools"), list):
            return [t for t in raw["result"]["tools"] if isinstance(t, dict)]
        if isinstance(raw.get("tools"), list):
            return [t for t in raw["tools"] if isinstance(t, dict)]
    raise ValueError("Expected a list of tools, {'tools': [...]}, or MCP JSON-RPC tools/list payload")


def _normalize_single_tool(raw: dict[str, Any]) -> tuple[dict[str, Any], ToolDef]:
    if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
        fn = raw["function"]
        name = str(fn["name"])
        desc = str(fn.get("description", ""))
        schema = _canonicalize_json_value(fn.get("parameters") or {"type": "object", "properties": {}})
    else:
        name = str(raw["name"])
        desc = str(raw.get("description", ""))
        raw_schema = (
            raw.get("inputSchema")
            or raw.get("input_schema")
            or raw.get("parameters")
            or {"type": "object", "properties": {}}
        )
        schema = _canonicalize_json_value(raw_schema)

    canonical_dict: dict[str, Any] = {
        "name": name,
        "description": desc,
        "inputSchema": schema,
    }
    return canonical_dict, ToolDef(name, desc, schema)


@dataclass(frozen=True)
class McpSchemaSnapshot:
    """Canonicalized, fingerprinted snapshot of an MCP server's tool definitions."""

    server_name: str
    fingerprint_blake3: str
    tool_count: int
    tools: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> McpSchemaSnapshot:
        return McpSchemaSnapshot(
            server_name=str(raw["server_name"]),
            fingerprint_blake3=str(raw["fingerprint_blake3"]),
            tool_count=int(raw["tool_count"]),
            tools=list(raw["tools"]),
        )


@dataclass(frozen=True)
class McpDriftReport:
    """Comparison between a pinned MCP schema snapshot and a live candidate snapshot."""

    server_name: str
    drifted: bool
    cache_busting: bool
    pinned_fingerprint: str
    candidate_fingerprint: str
    added_tools: list[str] = field(default_factory=list)
    removed_tools: list[str] = field(default_factory=list)
    modified_tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonicalize_mcp_tools(
    raw: Any,
    *,
    server_name: str = "default",
    deduplicate: bool = True,
) -> McpSchemaSnapshot:
    """Canonicalize MCP / OpenAI / Anthropic tool payloads and compute their BLAKE3 prefix fingerprint."""
    entries = _extract_raw_tools(raw)
    by_name: dict[str, tuple[dict[str, Any], ToolDef]] = {}
    for item in entries:
        canon_dict, tdef = _normalize_single_tool(item)
        name = canon_dict["name"]
        if name in by_name and not deduplicate:
            raise ValueError(f"duplicate MCP tool `{name}`")
        by_name[name] = (canon_dict, tdef)

    sorted_names = sorted(by_name.keys())
    canon_tools = [by_name[n][0] for n in sorted_names]
    tool_defs = [by_name[n][1] for n in sorted_names]

    if tool_defs:
        frame = ContextFrame().with_tool_set(f"mcp:{server_name}", tool_defs)
        fingerprint = frame.stable_prefix_hash() or frame.root_prefix_hash() or ""
    else:
        fingerprint = "empty"

    return McpSchemaSnapshot(
        server_name=server_name,
        fingerprint_blake3=fingerprint,
        tool_count=len(canon_tools),
        tools=canon_tools,
    )


class McpSchemaRegistry:
    """Lockfile-backed registry pinning canonical MCP tool schemas and detecting cache-busting drift."""

    def __init__(self, pinned: dict[str, McpSchemaSnapshot] | None = None) -> None:
        self._pinned: dict[str, McpSchemaSnapshot] = dict(pinned or {})

    def pin(self, snapshot: McpSchemaSnapshot) -> McpSchemaRegistry:
        self._pinned[snapshot.server_name] = snapshot
        return self

    def get(self, server_name: str) -> McpSchemaSnapshot | None:
        return self._pinned.get(server_name)

    def server_names(self) -> list[str]:
        return sorted(self._pinned.keys())

    def check_drift(self, candidate: McpSchemaSnapshot) -> McpDriftReport:
        pinned = self._pinned.get(candidate.server_name)
        if pinned is None:
            return McpDriftReport(
                server_name=candidate.server_name,
                drifted=True,
                cache_busting=True,
                pinned_fingerprint="",
                candidate_fingerprint=candidate.fingerprint_blake3,
                added_tools=[t["name"] for t in candidate.tools],
            )

        p_map = {t["name"]: json.dumps(t, sort_keys=True, separators=(",", ":")) for t in pinned.tools}
        c_map = {t["name"]: json.dumps(t, sort_keys=True, separators=(",", ":")) for t in candidate.tools}

        added = sorted(set(c_map.keys()) - set(p_map.keys()))
        removed = sorted(set(p_map.keys()) - set(c_map.keys()))
        modified = sorted(k for k in (set(p_map.keys()) & set(c_map.keys())) if p_map[k] != c_map[k])
        drifted = bool(added or removed or modified or pinned.fingerprint_blake3 != candidate.fingerprint_blake3)
        return McpDriftReport(
            server_name=candidate.server_name,
            drifted=drifted,
            cache_busting=drifted,
            pinned_fingerprint=pinned.fingerprint_blake3,
            candidate_fingerprint=candidate.fingerprint_blake3,
            added_tools=added,
            removed_tools=removed,
            modified_tools=modified,
        )

    def save_lockfile(self, path: str | Path) -> None:
        payload = {
            "schema_version": 1,
            "servers": {name: self._pinned[name].to_dict() for name in sorted(self._pinned.keys())},
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @staticmethod
    def load_lockfile(path: str | Path) -> McpSchemaRegistry:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        servers_raw = raw.get("servers")
        if not isinstance(servers_raw, dict):
            raise ValueError(f"Invalid ctxir-mcp lockfile {path}: missing 'servers' object")
        pinned = {
            name: McpSchemaSnapshot.from_dict(snap) for name, snap in servers_raw.items() if isinstance(snap, dict)
        }
        return McpSchemaRegistry(pinned)


class McpJsonRpcInterceptor:
    """Drop-in interceptor for MCP JSON-RPC 2.0 `tools/list` responses.

    Rewrites `result.tools` into deterministic canonical order with sorted JSON Schema keys,
    attaches `result._ctxir_fingerprint`, and optionally rejects drifted schemas with
    JSON-RPC error `-32001` when `strict_lock=True`.
    """

    def __init__(
        self,
        registry: McpSchemaRegistry | None = None,
        *,
        strict_lock: bool = False,
    ) -> None:
        self.registry = registry or McpSchemaRegistry()
        self.strict_lock = strict_lock

    def process_tools_list_response(
        self,
        rpc_response: dict[str, Any],
        *,
        server_name: str = "default",
    ) -> tuple[dict[str, Any], McpSchemaSnapshot, McpDriftReport | None]:
        result = rpc_response.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
            raise ValueError("Expected JSON-RPC 2.0 response with result.tools array")

        snapshot = canonicalize_mcp_tools(result["tools"], server_name=server_name)
        drift: McpDriftReport | None = None
        if self.registry.get(server_name) is not None or self.strict_lock:
            drift = self.registry.check_drift(snapshot)
            if self.strict_lock and drift.drifted:
                err_resp = {
                    "jsonrpc": rpc_response.get("jsonrpc", "2.0"),
                    "id": rpc_response.get("id"),
                    "error": {
                        "code": -32001,
                        "message": f"MCP schema drift blocked for server `{server_name}`",
                        "data": drift.to_dict(),
                    },
                }
                return err_resp, snapshot, drift

        healed_result = dict(result)
        healed_result["tools"] = snapshot.tools
        healed_result["_ctxir_fingerprint"] = snapshot.fingerprint_blake3
        healed_resp = {
            **rpc_response,
            "result": healed_result,
        }
        return healed_resp, snapshot, drift


def _is_tools_list_response(msg: Any, pending_ids: set[Any]) -> bool:
    if not isinstance(msg, dict):
        return False
    res = msg.get("result")
    if not isinstance(res, dict) or not isinstance(res.get("tools"), list):
        return False
    msg_id = msg.get("id")
    if msg_id in pending_ids:
        return True
    # Also canonicalize unsolicited/untracked tools/list payloads with tool objects
    return True


def run_mcp_stdio_proxy(
    command: Sequence[str],
    *,
    registry: McpSchemaRegistry | None = None,
    server_name: str = "default",
    strict_lock: bool = False,
    auto_pin_path: str | Path | None = None,
    client_in: BinaryIO | None = None,
    client_out: BinaryIO | None = None,
) -> int:
    """Transparent newline-delimited JSON-RPC 2.0 stdio proxy for live MCP servers.

    Drop-in wrapper for Claude Desktop, Cursor, and Windsurf `mcpServers` entries:
    spawns `command`, forwards client stdin -> server stdin, intercepts server stdout
    `tools/list` responses through `McpJsonRpcInterceptor` to canonicalize tool/schema
    order (and optionally block drift with `-32001`), and emits canonical responses to
    `client_out`.
    """
    if not command:
        raise ValueError("run_mcp_stdio_proxy requires a non-empty MCP server command")

    reg = registry or McpSchemaRegistry()
    interceptor = McpJsonRpcInterceptor(reg, strict_lock=strict_lock)
    cin = client_in if client_in is not None else sys.stdin.buffer
    cout = client_out if client_out is not None else sys.stdout.buffer

    proc = subprocess.Popen(
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
    )
    assert proc.stdin is not None and proc.stdout is not None

    pending_tools_list_ids: set[Any] = set()
    lock = threading.Lock()

    def _pump_client_to_server() -> None:
        try:
            while True:
                line = cin.readline()
                if not line:
                    break
                try:
                    parsed = json.loads(line.decode("utf-8"))
                    if isinstance(parsed, dict) and parsed.get("method") == "tools/list" and "id" in parsed:
                        with lock:
                            pending_tools_list_ids.add(parsed["id"])
                except Exception:
                    pass
                proc.stdin.write(line)
                proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    reader_thread = threading.Thread(target=_pump_client_to_server, daemon=True)
    reader_thread.start()

    try:
        while True:
            raw_line = proc.stdout.readline()
            if not raw_line:
                break
            out_bytes = raw_line
            try:
                msg = json.loads(raw_line.decode("utf-8"))
                with lock:
                    should_intercept = _is_tools_list_response(msg, pending_tools_list_ids)
                    if should_intercept and isinstance(msg, dict) and msg.get("id") in pending_tools_list_ids:
                        pending_tools_list_ids.discard(msg.get("id"))
                if should_intercept:
                    healed, snap, _drift = interceptor.process_tools_list_response(msg, server_name=server_name)
                    if auto_pin_path is not None and reg.get(server_name) is None and "error" not in healed:
                        reg.pin(snap)
                        reg.save_lockfile(auto_pin_path)
                    out_bytes = (json.dumps(healed, separators=(",", ":")) + "\n").encode("utf-8")
            except Exception:
                out_bytes = raw_line
            cout.write(out_bytes)
            cout.flush()
    finally:
        reader_thread.join(timeout=2.0)
        try:
            proc.stdout.close()
        except OSError:
            pass

    return int(proc.wait(timeout=10))


@dataclass
class McpHttpProxyConfig:
    """Configuration for the transparent HTTP JSON-RPC MCP canonicalizing proxy."""

    upstream_url: str
    host: str = "127.0.0.1"
    port: int = 8792
    server_name: str = "default"
    strict_lock: bool = False
    lockfile_path: str | None = None
    timeout_secs: float = 30.0


class McpHttpProxyServer:
    """Zero-dependency HTTP JSON-RPC 2.0 canonicalizing reverse proxy for Streamable HTTP MCP servers."""

    def __init__(
        self,
        config: McpHttpProxyConfig,
        registry: McpSchemaRegistry | None = None,
    ) -> None:
        self.config = config
        if registry is not None:
            self.registry = registry
        elif config.lockfile_path and Path(config.lockfile_path).is_file():
            self.registry = McpSchemaRegistry.load_lockfile(config.lockfile_path)
        else:
            self.registry = McpSchemaRegistry()
        self.interceptor = McpJsonRpcInterceptor(self.registry, strict_lock=config.strict_lock)

        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "requests_total": 0,
            "tools_list_healed": 0,
            "drift_blocked": 0,
            "last_fingerprint": None,
        }

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _write_json(self, status: int, obj: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for hk, hv in (extra_headers or {}).items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                clean = self.path.split("?", 1)[0].rstrip("/") or "/"
                if clean == "/health":
                    self._write_json(
                        200,
                        {
                            "status": "ok",
                            "service": "ctxir-mcp-proxy",
                            "server_name": parent.config.server_name,
                            "strict_lock": parent.config.strict_lock,
                            "upstream": parent.config.upstream_url,
                        },
                    )
                    return
                if clean == "/metrics":
                    with parent._stats_lock:
                        snap = dict(parent._stats)
                    self._write_json(200, snap)
                    return
                self._write_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b""
                with parent._stats_lock:
                    parent._stats["requests_total"] += 1

                target = parent.config.upstream_url.rstrip("/")
                if self.path and self.path != "/":
                    target = f"{target}{self.path}"

                fwd_headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
                for passthrough in ("Accept", "Authorization", "Mcp-Session-Id"):
                    val = self.headers.get(passthrough)
                    if val:
                        fwd_headers[passthrough] = val

                req = urllib.request.Request(target, data=body, headers=fwd_headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=parent.config.timeout_secs) as resp:
                        status = resp.status
                        resp_bytes = resp.read()
                        ctype = resp.headers.get("Content-Type", "application/json")
                except urllib.error.HTTPError as err:
                    status = err.code
                    resp_bytes = err.read()
                    ctype = err.headers.get("Content-Type", "application/json")
                except Exception as exc:  # noqa: BLE001
                    self._write_json(502, {"error": "upstream_unreachable", "detail": str(exc)})
                    return

                extra_hdrs: dict[str, str] = {}
                if "json" in ctype.lower() and resp_bytes.strip().startswith(b"{"):
                    try:
                        parsed = json.loads(resp_bytes.decode("utf-8"))
                        if isinstance(parsed, dict) and isinstance(parsed.get("result"), dict) and isinstance(
                            parsed["result"].get("tools"), list
                        ):
                            healed, snap, drift = parent.interceptor.process_tools_list_response(
                                parsed, server_name=parent.config.server_name
                            )
                            extra_hdrs["X-Ctxir-Mcp-Fingerprint"] = snap.fingerprint_blake3
                            with parent._stats_lock:
                                parent._stats["last_fingerprint"] = snap.fingerprint_blake3
                                if "error" in healed:
                                    parent._stats["drift_blocked"] += 1
                                else:
                                    parent._stats["tools_list_healed"] += 1
                            if drift is not None:
                                extra_hdrs["X-Ctxir-Mcp-Drifted"] = "true" if drift.drifted else "false"
                            self._write_json(status, healed, extra_headers=extra_hdrs)
                            return
                    except Exception:
                        pass

                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(resp_bytes)))
                for hk, hv in extra_hdrs.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(resp_bytes)

        self._httpd = ThreadingHTTPServer((config.host, config.port), _Handler)
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def start(self) -> McpHttpProxyServer:
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> McpHttpProxyServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
