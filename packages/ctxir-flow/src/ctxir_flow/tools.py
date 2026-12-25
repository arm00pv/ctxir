"""Deterministic, BLAKE3-pinned `@tool` decorator built on `ctxir`."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

import ctxir
from ctxir_flow.schema import _python_type_to_schema, _sort_keys


@dataclass(frozen=True)
class ToolSpec:
    """Callable Python function paired with its canonical sorted JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any]

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_ctxir_tool_def(self) -> ctxir.ToolDef:
        return ctxir.ToolDef(self.name, self.description, json.dumps(self.parameters))

    def invoke(self, raw_args: str | dict[str, Any]) -> str:
        if isinstance(raw_args, str):
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            parsed = {}
        result = self.fn(**parsed)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, sort_keys=True)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Turn a typed Python function into a cache-safe, deterministic `ToolSpec`.

    Supports both `@tool` and `@tool(name="...", description="...")`.
    """

    def _wrap(func: Callable[..., Any]) -> ToolSpec:
        sig = inspect.signature(func)
        try:
            hints = get_type_hints(func)
        except Exception:
            hints = {}

        props: dict[str, Any] = {}
        required: list[str] = []
        for param_name, param in sig.parameters.items():
            if param_name in ("self", "cls"):
                continue
            p_type = hints.get(param_name, str)
            props[param_name] = _python_type_to_schema(p_type)
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        schema = _sort_keys(
            {
                "type": "object",
                "properties": props,
                "required": sorted(required),
                "additionalProperties": False,
            }
        )
        doc = (description or inspect.getdoc(func) or f"Execute tool {func.__name__}.").strip()
        return ToolSpec(
            name=(name or func.__name__).strip(),
            description=doc,
            parameters=schema,
            fn=func,
        )

    if fn is not None:
        return _wrap(fn)
    return _wrap


def fingerprint_tools(tools: list[ToolSpec]) -> str:
    """Return the deterministic BLAKE3 fingerprint of a tool inventory via `ctxir.canonicalize_mcp_tools`."""
    if not tools:
        return ""
    raw = [t.to_openai_dict() for t in tools]
    snap = ctxir.canonicalize_mcp_tools(raw, server_name="ctxir-flow")
    return snap.fingerprint_blake3
