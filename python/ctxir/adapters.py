"""Phase 10: Drop-In Middleware & Legacy Pipeline Auto-Healing Adapters.

Allows existing OpenAI, Anthropic, LangGraph, PydanticAI, or CrewAI codebases to
adopt `ctxir` without rewriting prompt assembly:
  - `messages_to_frame(...)`: converts legacy OpenAI/Anthropic `messages` + `tools`
    lists into a canonical `ContextFrame`, optionally auto-extracting volatile
    timestamp / request_id lines out of `system` prompts into `Stratum::Ephemeral`!
  - `ContextMiddleware`: drop-in wrapper enforcing `lint()`, budget compaction,
    prefix-cache tracking, and provider compilation around any callable client.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ctxir._core import (
    BudgetPolicy,
    CompactionResult,
    CompactionStrategy,
    CompileOptions,
    CompiledRequest,
    ContextFrame,
    LintReport,
    PrefixCacheSimulator,
    PricingModel,
    ToolDef,
)
from ctxir.runtime import (
    HttpTransport,
    ProviderEndpoint,
    ProviderResponse,
    execute_compiled,
    execute_compiled_stream,
)
from ctxir.telemetry import TraceRecorder

# Matches volatile timestamp / request_id / Request ID / UUID lines inside legacy system prompts
_VOLATILE_LINE_RE = re.compile(
    r"(?i)("
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?\b"
    r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
    r"|\b(?:request[ _-]id|req[ _-]id|trace[ _-]id|span[ _-]id|session[ _-]id|correlation[ _-]id|current[ _-]time|timestamp|unix_ts|epoch|nonce)\s*[:=]\s*['\"]?[\w.-]*\d[\w.-]*"
    r")"
)


def _normalize_tool_dict(raw: dict[str, Any]) -> ToolDef:
    """Convert an OpenAI, Anthropic, or MCP tool dict into a canonical `ToolDef`."""
    if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
        fn = raw["function"]
        return ToolDef(
            str(fn["name"]),
            str(fn.get("description", "")),
            fn.get("parameters") or {"type": "object", "properties": {}},
        )
    schema = raw.get("input_schema") or raw.get("inputSchema") or raw.get("parameters") or {
        "type": "object",
        "properties": {},
    }
    return ToolDef(str(raw["name"]), str(raw.get("description", "")), schema)


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content or "")


def _split_volatile_lines(text: str) -> tuple[str, list[str]]:
    stable_lines: list[str] = []
    volatile_lines: list[str] = []
    for line in text.splitlines():
        if _VOLATILE_LINE_RE.search(line):
            volatile_lines.append(line.strip())
        else:
            stable_lines.append(line)
    return "\n".join(stable_lines).strip(), volatile_lines


def messages_to_frame(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any] | ToolDef] | None = None,
    memory_ordering: str = "sort_by_id",
    extract_volatile_ephemerals: bool = True,
) -> tuple[ContextFrame, list[str]]:
    """Convert a legacy OpenAI/Anthropic/LangGraph `messages` list (+ optional `tools`) into
    a prefix-cache-safe [`ContextFrame`].

    When `extract_volatile_ephemerals=True` (default), lines containing volatile timestamps,
    UUIDs, or request/trace IDs inside leading `system` messages are automatically relocated
    into `Stratum::Ephemeral` at the tail — auto-healing broken prompts without app rewrites.

    Returns `(frame, extracted_volatile_lines)`.
    """
    frame = ContextFrame(memory_ordering=memory_ordering)
    extracted_volatile: list[str] = []

    if tools:
        deduped_tools: dict[str, ToolDef] = {}
        for t in tools:
            td = t if isinstance(t, ToolDef) else _normalize_tool_dict(t)
            deduped_tools[td.name] = td
        if deduped_tools:
            frame = frame.with_tool_set("adapted-tools", list(deduped_tools.values()))

    seen_non_system = False
    sys_idx = 0
    turn_idx = 0

    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        if role == "model":
            role = "assistant"
        elif role == "developer":
            role = "system"
        text = _extract_content_text(msg.get("content", ""))

        if role == "system" and not seen_non_system:
            if extract_volatile_ephemerals:
                clean_text, vol = _split_volatile_lines(text)
                extracted_volatile.extend(vol)
            else:
                clean_text = text
            if clean_text:
                frame = frame.with_pinned_prefix(f"sys-{sys_idx}", clean_text)
                sys_idx += 1
        else:
            seen_non_system = True
            valid_role = role if role in ("system", "user", "assistant", "tool") else "user"
            tool_call_id = msg.get("tool_call_id") or msg.get("tool_use_id")
            name = msg.get("name")
            turn_text = text
            raw_tcs = msg.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                tc_json = json.dumps(raw_tcs, sort_keys=True, separators=(",", ":"))
                turn_text = f"{turn_text}\n{tc_json}" if turn_text else tc_json
            frame = frame.with_turn(
                f"turn-{turn_idx}",
                valid_role,  # type: ignore[arg-type]
                turn_text,
                tool_call_id=str(tool_call_id) if tool_call_id else None,
                name=str(name) if name else None,
            )
            turn_idx += 1

    if extracted_volatile:
        frame = frame.upsert_ephemeral(
            "auto-extracted-ephemeral", "\n".join(extracted_volatile)
        )

    return frame, extracted_volatile


@dataclass(frozen=True)
class MiddlewareAudit:
    """Observability metadata produced on each [`ContextMiddleware.prepare`] / `.invoke` call."""

    frame: ContextFrame
    compiled: CompiledRequest
    lint_report: LintReport
    extracted_volatile_lines: list[str]
    compaction: CompactionResult | None
    simulated_cache_hit_ratio: float
    estimated_cost_usd: float = 0.0
    estimated_savings_usd: float = 0.0
    cached_tokens: int = 0
    prefill_tokens: int = 0


class ContextMiddleware:
    """Drop-in prefix-cache middleware for legacy message-list LLM clients & frameworks
    (OpenAI SDK, Anthropic SDK, LangGraph, PydanticAI, CrewAI, or `ctxir` runtime)."""

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        anthropic_cache_ttl: str | None = None,
        extract_volatile_ephemerals: bool = True,
        strict_lint: bool = False,
        budget_policy: BudgetPolicy | None = None,
        compaction_strategy: CompactionStrategy | None = None,
        pricing: PricingModel | None = None,
        kv_capacity_tokens: int = 500_000,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.anthropic_cache_ttl = anthropic_cache_ttl
        self.extract_volatile_ephemerals = extract_volatile_ephemerals
        self.strict_lint = strict_lint
        self.budget_policy = budget_policy
        self.compaction_strategy = (
            compaction_strategy or CompactionStrategy.checkpoint_batch(batch_size=4, keep_recent=2)
        )
        self.pricing = pricing or PricingModel.vllm_cluster()
        self._simulator = PrefixCacheSimulator(
            capacity_tokens=kv_capacity_tokens, pricing=self.pricing
        )
        self.trace_recorder = trace_recorder

    def prepare(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        extra_ephemeral: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        anthropic_cache_ttl: str | None = None,
    ) -> MiddlewareAudit:
        """Convert legacy `messages`/`tools` into a linted, compacted, compiled request."""
        frame, extracted = messages_to_frame(
            messages,
            tools=tools,
            extract_volatile_ephemerals=self.extract_volatile_ephemerals,
        )
        if extra_ephemeral:
            frame = frame.upsert_ephemeral("middleware-ephemeral", extra_ephemeral)

        lint_rep = frame.lint()
        if self.strict_lint and lint_rep.has_errors:
            raise ValueError(
                f"strict_lint blocked middleware dispatch: {[f.code for f in lint_rep.findings]}"
            )

        compaction: CompactionResult | None = None
        if self.budget_policy is not None:
            chk = frame.check_budget(self.budget_policy, self.pricing)
            if not chk.within_budget:
                compaction = frame.compact(
                    self.budget_policy, self.compaction_strategy, self.pricing
                )
                frame = compaction.frame

        sim_res = self._simulator.eval_request(frame)
        eff_model = model or self.model
        eff_provider = provider or self.provider
        eff_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        eff_temperature = temperature if temperature is not None else self.temperature
        eff_ttl = (
            anthropic_cache_ttl
            if anthropic_cache_ttl is not None
            else self.anthropic_cache_ttl
        )
        opts = CompileOptions(
            eff_model,
            max_tokens=eff_max_tokens,
            temperature=eff_temperature,
            anthropic_cache_ttl=eff_ttl,
        )
        compiled = frame.compile(eff_provider, opts)  # type: ignore[arg-type]

        return MiddlewareAudit(
            frame=frame,
            compiled=compiled,
            lint_report=lint_rep,
            extracted_volatile_lines=extracted,
            compaction=compaction,
            simulated_cache_hit_ratio=sim_res.cache_hit_ratio,
            estimated_cost_usd=float(sim_res.actual_cost_usd),
            estimated_savings_usd=float(sim_res.saved_usd),
            cached_tokens=int(sim_res.cached_tokens),
            prefill_tokens=int(sim_res.prefill_tokens),
        )

    def invoke(
        self,
        messages: Sequence[dict[str, Any]],
        endpoint: ProviderEndpoint,
        *,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        extra_ephemeral: str | None = None,
        stream: bool = False,
        transport: HttpTransport | None = None,
    ) -> tuple[ProviderResponse, MiddlewareAudit]:
        """Prepare + execute against `endpoint`, returning `(ProviderResponse, MiddlewareAudit)`."""
        audit = self.prepare(messages, tools=tools, extra_ephemeral=extra_ephemeral)
        if stream:
            resp = execute_compiled_stream(audit.compiled, endpoint, transport=transport)
        else:
            resp = execute_compiled(audit.compiled, endpoint, transport=transport)

        if self.trace_recorder is not None:
            self.trace_recorder.record(
                "middleware_invoke",
                model=resp.model,
                provider=self.provider,
                action="auto_healed" if audit.extracted_volatile_lines else "passthrough",
                stable_prefix_hash=audit.frame.stable_prefix_hash(),
                input_tokens=resp.input_tokens,
                cached_tokens=resp.cached_tokens,
                output_tokens=resp.output_tokens,
                ttft_ms=resp.ttft_ms,
                latency_ms=resp.latency_ms,
                verified=not audit.lint_report.has_errors,
                attributes={"extracted_volatile_count": len(audit.extracted_volatile_lines)},
            )
        return resp, audit

    def wrap_callable(
        self,
        fn: Callable[[dict[str, Any]], Any],
    ) -> Callable[..., tuple[Any, MiddlewareAudit]]:
        """Wrap an arbitrary SDK call (`lambda payload: openai_client.chat.completions.create(**payload)`)."""

        def _wrapped(
            messages: Sequence[dict[str, Any]],
            *,
            tools: Sequence[dict[str, Any] | ToolDef] | None = None,
            extra_ephemeral: str | None = None,
        ) -> tuple[Any, MiddlewareAudit]:
            audit = self.prepare(messages, tools=tools, extra_ephemeral=extra_ephemeral)
            return fn(audit.compiled.payload), audit

        return _wrapped


__all__ = ["ContextMiddleware", "MiddlewareAudit", "messages_to_frame"]
