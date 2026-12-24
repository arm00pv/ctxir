"""ctxir-mcp: Deterministic MCP Tool Canonicalizer, Lockfile & Drift-Detection Proxy.

Prevents MCP servers from silently busting LLM KV-cache prefixes by:
  - Sorting tools deterministically by name and recursively sorting JSON Schema keys.
  - Computing a canonical BLAKE3 prefix fingerprint matching `ctxir-core`'s `ToolSet` hash.
  - Pinning tool inventories to `ctxir-mcp.lock.json` and pinpointing exact tool additions,
    removals, or schema mutations (`McpDriftReport`).
  - Providing a drop-in JSON-RPC 2.0 `tools/list` canonicalizing interceptor (`McpJsonRpcInterceptor`)
    with optional strict lock enforcement (returning JSON-RPC error `-32001` on drift).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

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
