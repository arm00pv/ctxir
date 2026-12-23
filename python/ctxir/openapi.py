"""OpenAPI 3.1.0 specification provider for `ctxir proxy` (`GET /openapi.json`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_SPEC_SOURCE_PATH = Path(__file__).resolve().parents[2] / "crates" / "ctxir-proxy" / "src" / "openapi.json"
_DOCS_SPEC_PATH = Path(__file__).resolve().parents[2] / "docs" / "openapi.json"

_FALLBACK_OPENAPI_SPEC: dict[str, Any] = {
    "openapi": "3.1.0",
    "info": {
        "title": "ctxir Prefix-Cache Reverse Proxy API",
        "version": "1.6.0",
        "license": {
            "name": "Apache-2.0",
            "url": "https://www.apache.org/licenses/LICENSE-2.0.html",
        },
    },
    "paths": {
        "/health": {"get": {"operationId": "getHealth", "summary": "Health status"}},
        "/openapi.json": {"get": {"operationId": "getOpenApiSpec", "summary": "OpenAPI 3.1 spec"}},
        "/metrics": {"get": {"operationId": "getMetrics", "summary": "Live JSON metrics"}},
        "/metrics/prometheus": {"get": {"operationId": "getPrometheusMetrics", "summary": "Prometheus metrics"}},
        "/ui": {"get": {"operationId": "getDashboardUi", "summary": "Built-in Web UI"}},
        "/ui/inspect": {"post": {"operationId": "inspectPayload", "summary": "Dry-run auto-heal"}},
        "/v1/chat/completions": {"post": {"operationId": "proxyChatCompletions", "summary": "OpenAI Chat proxy"}},
        "/v1/responses": {"post": {"operationId": "proxyOpenAiResponses", "summary": "OpenAI Responses proxy"}},
        "/v1/messages": {"post": {"operationId": "proxyAnthropicMessages", "summary": "Anthropic Messages proxy"}},
    },
}


def get_openapi_json() -> str:
    """Return the OpenAPI 3.1.0 JSON string served at `GET /openapi.json`."""
    for candidate in (_SPEC_SOURCE_PATH, _DOCS_SPEC_PATH):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    return json.dumps(_FALLBACK_OPENAPI_SPEC, indent=2)


__all__ = ["get_openapi_json"]
