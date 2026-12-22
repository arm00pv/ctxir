"""Phase 8: Structured JSONL Trace Telemetry for `ctxir` sessions and multi-agent fan-out."""

from __future__ import annotations

import datetime as _dt
import json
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
