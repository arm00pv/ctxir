"""Phase 8: Structured JSONL Trace Telemetry for `ctxir` sessions and multi-agent fan-out."""

from __future__ import annotations

import datetime as _dt
import json
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TraceEvent:
    """Single structured telemetry record emitted by `ctxir` runtime/orchestrator calls."""

    event: str
    timestamp_utc: str
    model: str | None = None
    provider: str | None = None
    tier: str | None = None
    action: str | None = None
    stable_prefix_hash: str | None = None
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    ttft_ms: int | None = None
    latency_ms: int = 0
    cost_usd: float = 0.0
    budget_pressure: float = 0.0
    verified: bool = True
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_json_line(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


class TraceRecorder:
    """In-memory and optional JSONL file recorder for `ctxir` execution traces."""

    def __init__(self, jsonl_path: str | Path | None = None) -> None:
        self._path = Path(jsonl_path) if jsonl_path is not None else None
        self.events: list[TraceEvent] = []

    def record(
        self,
        event: str,
        *,
        model: str | None = None,
        provider: str | None = None,
        tier: str | None = None,
        action: str | None = None,
        stable_prefix_hash: str | None = None,
        input_tokens: int = 0,
        cached_tokens: int = 0,
        output_tokens: int = 0,
        ttft_ms: int | None = None,
        latency_ms: int = 0,
        cost_usd: float = 0.0,
        budget_pressure: float = 0.0,
        verified: bool = True,
        attributes: dict[str, Any] | None = None,
    ) -> TraceEvent:
        ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        ev = TraceEvent(
            event=event,
            timestamp_utc=ts,
            model=model,
            provider=provider,
            tier=tier,
            action=action,
            stable_prefix_hash=stable_prefix_hash,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            ttft_ms=ttft_ms,
            latency_ms=latency_ms,
            cost_usd=cost_usd,
            budget_pressure=budget_pressure,
            verified=verified,
            attributes=dict(attributes or {}),
        )
        self.events.append(ev)
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(ev.to_json_line() + "\n")
        return ev

    def summary(self) -> dict[str, Any]:
        total_in = sum(e.input_tokens for e in self.events)
        total_cached = sum(e.cached_tokens for e in self.events)
        total_out = sum(e.output_tokens for e in self.events)
        total_cost = sum(e.cost_usd for e in self.events)
        ttfts = [e.ttft_ms for e in self.events if e.ttft_ms is not None]
        return {
            "event_count": len(self.events),
            "total_input_tokens": total_in,
            "total_cached_tokens": total_cached,
            "total_output_tokens": total_out,
            "cache_hit_ratio": (total_cached / total_in) if total_in > 0 else 0.0,
            "total_cost_usd": total_cost,
            "avg_ttft_ms": (sum(ttfts) / len(ttfts)) if ttfts else None,
            "avg_latency_ms": (
                sum(e.latency_ms for e in self.events) / len(self.events)
                if self.events
                else 0.0
            ),
        }

    def to_otlp_payload(self, service_name: str = "ctxir") -> dict[str, Any]:
        """Export recorded events as an OpenTelemetry OTLP/JSON `resourceSpans` document."""
        spans: list[dict[str, Any]] = []
        trace_id = (
            (self.events[0].stable_prefix_hash or "0" * 32)[:32].ljust(32, "0")
            if self.events
            else "0" * 32
        )
        for idx, ev in enumerate(self.events):
            dt = _dt.datetime.strptime(ev.timestamp_utc, "%Y-%m-%dT%H:%M:%S.%fZ").replace(
                tzinfo=_dt.timezone.utc
            )
            end_ns = int(dt.timestamp() * 1_000_000_000)
            start_ns = max(0, end_ns - (ev.latency_ms * 1_000_000))
            attrs: list[dict[str, Any]] = [
                {"key": "ctxir.event", "value": {"stringValue": ev.event}},
                {"key": "gen_ai.request.model", "value": {"stringValue": ev.model or ""}},
                {"key": "gen_ai.system", "value": {"stringValue": ev.provider or ""}},
                {"key": "gen_ai.usage.input_tokens", "value": {"intValue": str(ev.input_tokens)}},
                {"key": "gen_ai.usage.cached_tokens", "value": {"intValue": str(ev.cached_tokens)}},
                {"key": "gen_ai.usage.output_tokens", "value": {"intValue": str(ev.output_tokens)}},
                {"key": "ctxir.cost_usd", "value": {"doubleValue": ev.cost_usd}},
                {"key": "ctxir.budget_pressure", "value": {"doubleValue": ev.budget_pressure}},
                {"key": "ctxir.verified", "value": {"boolValue": ev.verified}},
            ]
            if ev.ttft_ms is not None:
                attrs.append({"key": "ctxir.ttft_ms", "value": {"intValue": str(ev.ttft_ms)}})
            if ev.stable_prefix_hash:
                attrs.append(
                    {
                        "key": "ctxir.stable_prefix_hash",
                        "value": {"stringValue": ev.stable_prefix_hash},
                    }
                )
            if ev.action:
                attrs.append({"key": "ctxir.routing.action", "value": {"stringValue": ev.action}})
            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": f"{idx + 1:016x}",
                    "name": f"ctxir.{ev.event}",
                    "kind": 3,  # SPAN_KIND_CLIENT
                    "startTimeUnixNano": str(start_ns),
                    "endTimeUnixNano": str(end_ns),
                    "attributes": attrs,
                    "status": {"code": 1 if ev.verified else 2},
                }
            )
        from ctxir import __version__

        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": service_name}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "ctxir.telemetry", "version": __version__},
                            "spans": spans,
                        }
                    ],
                }
            ]
        }

    def export_otlp_json(self, path: str | Path, service_name: str = "ctxir") -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_otlp_payload(service_name=service_name), indent=2),
            encoding="utf-8",
        )
        return out_path

    def push_otlp(
        self,
        endpoint_url: str,
        *,
        service_name: str = "ctxir",
        headers: dict[str, str] | None = None,
        timeout_secs: float = 15.0,
        transport: Any | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Push OTLP/JSON spans over HTTP POST to an OpenTelemetry collector (`/v1/traces`)."""
        payload = self.to_otlp_payload(service_name=service_name)
        body = json.dumps(payload).encode("utf-8")
        req_headers = {"content-type": "application/json"}
        if headers:
            req_headers.update(headers)
        if transport is not None:
            return transport.post_json(endpoint_url, req_headers, body, timeout_secs)
        req = urllib.request.Request(endpoint_url, data=body, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_secs) as resp:
                status = int(getattr(resp, "status", 200))
                raw_text = resp.read().decode("utf-8", errors="replace").strip()
                parsed = json.loads(raw_text) if raw_text else {}
                return status, parsed
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OTLP push HTTP {exc.code} to {endpoint_url}: {detail}") from exc
