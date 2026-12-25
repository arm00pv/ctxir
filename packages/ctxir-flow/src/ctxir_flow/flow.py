"""Core prefix-native multi-agent `Flow` runtime built on `ctxir >= 1.18.0`."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, Literal, Sequence, TypeVar

import ctxir
from ctxir_flow.mcp import (
    McpHttpClient,
    McpMountResult,
    McpStdioClient,
    discover_and_wrap_mcp_tools,
)
from ctxir_flow.models import BaseModel, ModelResponse
from ctxir_flow.schema import schema_for, validate_output
from ctxir_flow.tools import ToolSpec, fingerprint_tools, tool as make_tool

T = TypeVar("T")


class BudgetExceededError(RuntimeError):
    """Raised when a flow run exceeds its configured `max_cost_usd` guard."""


class CacheGateError(AssertionError):
    """Raised when `assert_cache_budget(...)` detects a KV-cache or cost regression."""


@dataclass(frozen=True)
class StepRecord:
    agent: str
    model: str
    provider: str
    text: str
    output: Any
    root_prefix_hash: str
    stable_prefix_hash: str
    sim_cache_hit_ratio: float
    real_cache_hit_ratio: float | None
    prompt_tokens: int
    cached_tokens: int
    est_cost_usd: float
    est_savings_usd: float
    latency_ms: float
    ttft_ms: float | None = None
    tool_calls_executed: int = 0
    retries: int = 0
    spillover_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        # Ensure arbitrary dataclass output serializes cleanly
        if hasattr(self.output, "__dataclass_fields__"):
            out["output"] = asdict(self.output)
        return out


@dataclass
class FlowRunResult:
    flow_name: str
    task: str
    root_prefix_hash: str
    tools_fingerprint: str
    steps: list[StepRecord] = field(default_factory=list)
    total_cost_usd: float = 0.0
    total_savings_usd: float = 0.0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    avg_sim_cache_hit_ratio: float = 0.0
    avg_warm_sim_cache_hit_ratio: float = 0.0
    root_prefix_preserved: bool = True

    @property
    def final_text(self) -> str:
        return self.steps[-1].text if self.steps else ""

    @property
    def final_output(self) -> Any:
        return self.steps[-1].output if self.steps else None

    def output_of(self, agent_name: str) -> Any:
        for step in reversed(self.steps):
            if step.agent == agent_name:
                return step.output
        raise KeyError(f"no step recorded for agent {agent_name!r}")

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "schema": "ctxir-flow.trace.v1",
            "flow_name": self.flow_name,
            "task": self.task,
            "root_prefix_hash": self.root_prefix_hash,
            "tools_fingerprint": self.tools_fingerprint,
            "root_prefix_preserved": self.root_prefix_preserved,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_savings_usd": round(self.total_savings_usd, 6),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "avg_sim_cache_hit_ratio": round(self.avg_sim_cache_hit_ratio, 6),
            "avg_warm_sim_cache_hit_ratio": round(self.avg_warm_sim_cache_hit_ratio, 6),
            "steps": [s.to_dict() for s in self.steps],
        }

    def save_trace(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_trace_dict(), indent=2), encoding="utf-8")
        return p

    def assert_cache_budget(
        self,
        *,
        min_warm_hit_ratio: float = 0.70,
        max_cost_usd: float | None = None,
        require_root_preserved: bool = True,
    ) -> None:
        """CI regression gate: raises `CacheGateError` on prefix drift, low cache hit, or cost overrun."""
        violations: list[str] = []
        if require_root_preserved and not self.root_prefix_preserved:
            violations.append("root KV prefix diverged across steps")
        if len(self.steps) >= 2 and self.avg_warm_sim_cache_hit_ratio + 1e-9 < min_warm_hit_ratio:
            violations.append(
                f"warm cache hit ratio {self.avg_warm_sim_cache_hit_ratio * 100:.1f}% "
                f"< required {min_warm_hit_ratio * 100:.1f}%"
            )
        if max_cost_usd is not None and self.total_cost_usd > max_cost_usd + 1e-9:
            violations.append(
                f"total cost ${self.total_cost_usd:.6f} exceeded max_cost_usd ${max_cost_usd:.6f}"
            )
        if violations:
            raise CacheGateError("ctxir-flow gate failed: " + "; ".join(violations))


StreamEventKind = Literal["agent_start", "token", "tool_call", "tool_result", "agent_done", "flow_done"]


@dataclass(frozen=True)
class StreamEvent:
    """Real-time event emitted by `Flow.stream(...)`."""

    kind: StreamEventKind
    agent: str
    text: str = ""
    ttft_ms: float | None = None
    tool_name: str | None = None
    step: StepRecord | None = None
    result: FlowRunResult | None = None


@dataclass
class AgentContext:
    task: str
    shared_state: dict[str, Any]
    previous_outputs: dict[str, Any]
    root_prefix_hash: str


@dataclass
class AgentDef(Generic[T]):
    name: str
    instructions: str
    output_type: type[T] | None = None
    model: BaseModel | None = None
    max_tool_rounds: int = 4
    max_retries: int = 2
    temperature: float = 0.0
    max_tokens: int | None = None
    prompt_builder: Callable[[AgentContext], str] | None = None


def _resolve_pricing(profile: str) -> ctxir.PricingModel:
    norm = profile.strip().lower()
    if norm in ("openai", "openai_like"):
        return ctxir.PricingModel.openai_like()
    if norm in ("anthropic", "anthropic_like"):
        return ctxir.PricingModel.anthropic_like()
    return ctxir.PricingModel.vllm_cluster()


class Flow:
    """Prefix-native multi-agent workflow engine powered by `ctxir` (`ctxir-core`).

    Every registered agent and parallel branch forks from a single immutable root
    `ctxir.ContextFrame` (`ToolSet` + `PinnedPrefix` + `MemorySlice`), making accidental
    KV-cache invalidation impossible by construction.
    """

    def __init__(
        self,
        name: str,
        *,
        shared_context: str,
        model: BaseModel,
        shared_docs: dict[str, str] | None = None,
        tools: list[ToolSpec] | None = None,
        pricing_profile: str = "vllm",
        kv_capacity_tokens: int = 500_000,
        compact_tool_chars: int = 0,
        max_cost_usd: float | None = None,
        tenant: str = "default",
        pulse_url: str | None = None,
    ) -> None:
        self.name = name
        self.shared_context = shared_context.strip()
        self.model = model
        self.shared_docs = dict(shared_docs or {})
        self._tools: list[ToolSpec] = list(tools or [])
        self._agents: list[AgentDef[Any]] = []
        self.pricing_profile = pricing_profile
        self.kv_capacity_tokens = int(kv_capacity_tokens)
        self.compact_tool_chars = int(compact_tool_chars)
        self.max_cost_usd = max_cost_usd
        self.tenant = tenant
        self.pulse_url = pulse_url
        self._mcp_clients: list[Any] = []
        self._diff_healer = ctxir.PrefixDiffHealer()
        self._sim_lock = threading.Lock()
        self._simulator = ctxir.PrefixCacheSimulator(
            self.kv_capacity_tokens, _resolve_pricing(self.pricing_profile)
        )

    def tool(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> Any:
        """Register a typed Python function as a deterministic, BLAKE3-pinned flow tool."""

        def _register(func: Callable[..., Any]) -> ToolSpec:
            spec = make_tool(func, name=name, description=description)
            self._tools.append(spec)
            return spec

        if fn is not None:
            return _register(fn)
        return _register

    def mount_mcp_http(
        self,
        url: str,
        *,
        server_name: str = "mcp-http",
        headers: dict[str, str] | None = None,
        lockfile: str | Path | None = None,
        strict_lock: bool = False,
        timeout_s: float = 30.0,
    ) -> McpMountResult:
        """Mount a live Streamable HTTP MCP server with deterministic `ctxir` tool canonicalization."""
        client = McpHttpClient(url, headers=headers, timeout_s=timeout_s)
        specs, mount_res = discover_and_wrap_mcp_tools(
            client,
            server_name=server_name,
            transport="http",
            lockfile=lockfile,
            strict_lock=strict_lock,
        )
        self._mcp_clients.append(client)
        self._tools.extend(specs)
        return mount_res

    def mount_mcp_stdio(
        self,
        command: Sequence[str],
        *,
        server_name: str = "mcp-stdio",
        env: dict[str, str] | None = None,
        cwd: str | Path | None = None,
        lockfile: str | Path | None = None,
        strict_lock: bool = False,
        timeout_s: float = 30.0,
    ) -> McpMountResult:
        """Mount a live stdio subprocess MCP server with deterministic `ctxir` tool canonicalization."""
        client = McpStdioClient(command, env=env, cwd=cwd, timeout_s=timeout_s)
        try:
            specs, mount_res = discover_and_wrap_mcp_tools(
                client,
                server_name=server_name,
                transport="stdio",
                lockfile=lockfile,
                strict_lock=strict_lock,
            )
        except Exception:
            client.close()
            raise
        self._mcp_clients.append(client)
        self._tools.extend(specs)
        return mount_res

    def close(self) -> None:
        """Close any mounted MCP stdio/HTTP clients cleanly."""
        while self._mcp_clients:
            client = self._mcp_clients.pop()
            try:
                client.close()
            except Exception:
                pass

    def __enter__(self) -> Flow:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def agent(
        self,
        fn: Callable[[AgentContext], str | None] | None = None,
        *,
        name: str | None = None,
        instructions: str | None = None,
        output_type: type[Any] | None = None,
        model: BaseModel | None = None,
        max_tool_rounds: int = 4,
        max_retries: int = 2,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> Any:
        """Register an agent step sharing this flow's immutable root KV prefix."""

        def _register(func: Callable[[AgentContext], str | None]) -> AgentDef[Any]:
            agent_name = (name or func.__name__).strip()
            doc = (instructions or (func.__doc__ or f"You are the {agent_name} agent.")).strip()

            def _builder(ctx: AgentContext) -> str:
                custom = func(ctx)
                if custom is not None and str(custom).strip():
                    return str(custom).strip()
                return ctx.task

            spec = AgentDef(
                name=agent_name,
                instructions=doc,
                output_type=output_type,
                model=model,
                max_tool_rounds=max_tool_rounds,
                max_retries=max_retries,
                temperature=temperature,
                max_tokens=max_tokens,
                prompt_builder=_builder,
            )
            self._agents.append(spec)
            return spec

        if fn is not None:
            return _register(fn)
        return _register

    def add_agent(self, agent: AgentDef[Any]) -> AgentDef[Any]:
        self._agents.append(agent)
        return agent

    def build_root_frame(self) -> ctxir.ContextFrame:
        """Construct the immutable shared root `ContextFrame` (`ToolSet` + `PinnedPrefix` + `MemorySlice`)."""
        clean_sys, _ = self._diff_healer.heal_system_text(self.shared_context)
        frame = ctxir.ContextFrame()
        if self._tools:
            sorted_tools = sorted(self._tools, key=lambda t: t.name)
            frame = frame.with_tool_set("flow-tools", [t.to_ctxir_tool_def() for t in sorted_tools])
        frame = frame.with_pinned_prefix("flow-shared-root", clean_sys or self.shared_context)
        for doc_id in sorted(self.shared_docs.keys()):
            frame = frame.with_memory_slice(f"doc-{doc_id}", self.shared_docs[doc_id])
        return frame

    @property
    def root_prefix_hash(self) -> str:
        return self.build_root_frame().fork_through("memory_slice").root_prefix_hash() or ""

    @property
    def tools_fingerprint(self) -> str:
        return fingerprint_tools(self._tools)

    def _emit_pulse_span(self, step: StepRecord, start_ns: int, end_ns: int) -> None:
        if not self.pulse_url:
            return
        attrs: list[dict[str, Any]] = [
            {"key": "ctxir.tenant", "value": {"stringValue": self.tenant}},
            {"key": "gen_ai.system", "value": {"stringValue": step.provider}},
            {"key": "gen_ai.request.model", "value": {"stringValue": step.model}},
            {"key": "ctxir.flow.name", "value": {"stringValue": self.name}},
            {"key": "ctxir.flow.agent", "value": {"stringValue": step.agent}},
            {"key": "ctxir.input_tokens", "value": {"intValue": str(step.prompt_tokens)}},
            {"key": "ctxir.sim_cache_hit_ratio", "value": {"doubleValue": float(step.sim_cache_hit_ratio)}},
            {"key": "ctxir.est_cost_usd", "value": {"doubleValue": float(step.est_cost_usd)}},
            {"key": "ctxir.est_savings_usd", "value": {"doubleValue": float(step.est_savings_usd)}},
        ]
        if step.real_cache_hit_ratio is not None:
            attrs.append({"key": "ctxir.upstream_prompt_tokens", "value": {"intValue": str(step.prompt_tokens)}})
            attrs.append({"key": "ctxir.upstream_cached_tokens", "value": {"intValue": str(step.cached_tokens)}})
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [{"key": "service.name", "value": {"stringValue": f"ctxir-flow:{self.name}"}}]
                    },
                    "scopeSpans": [
                        {
                            "spans": [
                                {
                                    "traceId": (step.root_prefix_hash[:32]).ljust(32, "0"),
                                    "spanId": f"{int(time.time_ns()) & ((1 << 64) - 1):016x}",
                                    "name": f"ctxir_flow.{step.agent}",
                                    "startTimeUnixNano": str(start_ns),
                                    "endTimeUnixNano": str(max(start_ns, end_ns)),
                                    "attributes": attrs,
                                }
                            ]
                        }
                    ],
                }
            ]
        }
        try:
            req = urllib.request.Request(
                self.pulse_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=2.0).close()
        except Exception:
            pass

    def _run_single_agent(
        self,
        agent: AgentDef[Any],
        root_frame: ctxir.ContextFrame,
        root_hash: str,
        ctx: AgentContext,
    ) -> StepRecord:
        start_ns = time.time_ns()
        active_model = agent.model or self.model
        fork = root_frame.fork_through("memory_slice")
        user_prompt = agent.prompt_builder(ctx) if agent.prompt_builder else ctx.task

        # Put role-specific instructions + optional typed output schema in the appended turn
        # so the shared root system prompt stays 100% byte-identical across ALL agents!
        turn_lines = [f"[Agent: {agent.name}]", agent.instructions, "", f"Task:\n{user_prompt}"]
        if ctx.previous_outputs:
            prior_json = json.dumps(
                {
                    k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v)
                    for k, v in ctx.previous_outputs.items()
                },
                sort_keys=True,
            )
            turn_lines.append(f"\nPrior agent outputs:\n{prior_json}")
        if agent.output_type is not None:
            schema_json = json.dumps(schema_for(agent.output_type), sort_keys=True)
            turn_lines.append(
                f"\nRespond ONLY with valid JSON conforming to this schema:\n{schema_json}"
            )

        fork = fork.with_turn(f"{agent.name}-task", "user", "\n".join(turn_lines))
        compiled = fork.compile("openai", active_model.model_name)
        wire_messages: list[dict[str, Any]] = list(compiled.payload.get("messages") or [])
        wire_tools = [t.to_openai_dict() for t in sorted(self._tools, key=lambda x: x.name)] or None
        tool_by_name = {t.name: t for t in self._tools}

        with self._sim_lock:
            sim_res = self._simulator.eval_request(fork)

        total_tool_calls = 0
        tool_rounds_used = 0
        retries = 0
        resp: ModelResponse | None = None
        parsed_output: Any = None
        turn_seq = 0

        for _round in range(max(1, agent.max_tool_rounds + agent.max_retries + 2)):
            dispatch_msgs = wire_messages
            if self.compact_tool_chars > 0:
                dispatch_msgs, _, _ = ctxir.compact_tool_outputs_checkpoint(
                    wire_messages, max_tool_chars=self.compact_tool_chars
                )
            allow_tools = wire_tools if (wire_tools and tool_rounds_used < agent.max_tool_rounds) else None
            resp = active_model.complete(
                dispatch_msgs,
                tools=allow_tools,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                extra_headers={"X-Ctxir-Affinity-Key": root_hash} if root_hash else None,
            )

            if resp.tool_calls and allow_tools is not None:
                tool_rounds_used += 1
                wire_messages.append(
                    {
                        "role": "assistant",
                        "content": resp.text or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments},
                            }
                            for tc in resp.tool_calls
                        ],
                    }
                )
                for tc in resp.tool_calls:
                    total_tool_calls += 1
                    spec = tool_by_name.get(tc.name)
                    if spec is None:
                        t_out = f"error: unknown tool `{tc.name}`"
                    else:
                        try:
                            t_out = spec.invoke(tc.arguments)
                        except Exception as exc:
                            t_out = f"error executing tool `{tc.name}`: {exc}"
                    wire_messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": t_out}
                    )
                    turn_seq += 1
                    fork = fork.with_turn(f"{agent.name}-tool-{turn_seq}", "tool", t_out, tc.id, tc.name)
                if tool_rounds_used >= agent.max_tool_rounds:
                    wire_messages.append(
                        {
                            "role": "user",
                            "content": "Tool lookup complete. Now produce your final answer without calling any more tools.",
                        }
                    )
                continue

            if agent.output_type is not None:
                try:
                    parsed_output = validate_output(agent.output_type, resp.text)
                    break
                except Exception as exc:
                    if retries >= agent.max_retries:
                        raise ValueError(
                            f"agent `{agent.name}` failed output validation after {retries + 1} attempts: {exc}"
                        ) from exc
                    retries += 1
                    wire_messages.append({"role": "assistant", "content": resp.text})
                    wire_messages.append(
                        {
                            "role": "user",
                            "content": f"Validation error: {exc}. Return ONLY valid JSON matching the schema.",
                        }
                    )
                    continue
            else:
                parsed_output = resp.text
                break

        assert resp is not None
        end_ns = time.time_ns()
        real_pt = resp.prompt_tokens or fork.estimated_tokens()
        real_ct = resp.cached_tokens if resp.cached_tokens is not None else sim_res.cached_tokens
        real_hr = (
            round(resp.cached_tokens / resp.prompt_tokens, 6)
            if (resp.cached_tokens is not None and resp.prompt_tokens > 0)
            else None
        )
        step = StepRecord(
            agent=agent.name,
            model=resp.model,
            provider=resp.provider,
            text=resp.text,
            output=parsed_output,
            root_prefix_hash=fork.fork_through("memory_slice").root_prefix_hash() or "",
            stable_prefix_hash=fork.stable_prefix_hash() or "",
            sim_cache_hit_ratio=round(float(sim_res.cache_hit_ratio), 6),
            real_cache_hit_ratio=real_hr,
            prompt_tokens=real_pt,
            cached_tokens=real_ct,
            est_cost_usd=round(float(sim_res.actual_cost_usd), 6),
            est_savings_usd=round(float(sim_res.saved_usd), 6),
            latency_ms=resp.latency_ms,
            ttft_ms=resp.ttft_ms,
            tool_calls_executed=total_tool_calls,
            retries=retries,
            spillover_reason=resp.spillover_reason,
        )
        self._emit_pulse_span(step, start_ns, end_ns)
        return step

    def _stream_single_agent(
        self,
        agent: AgentDef[Any],
        root_frame: ctxir.ContextFrame,
        root_hash: str,
        ctx: AgentContext,
    ) -> Iterator[StreamEvent]:
        start_ns = time.time_ns()
        active_model = agent.model or self.model
        fork = root_frame.fork_through("memory_slice")
        user_prompt = agent.prompt_builder(ctx) if agent.prompt_builder else ctx.task

        turn_lines = [f"[Agent: {agent.name}]", agent.instructions, "", f"Task:\n{user_prompt}"]
        if ctx.previous_outputs:
            prior_json = json.dumps(
                {
                    k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v)
                    for k, v in ctx.previous_outputs.items()
                },
                sort_keys=True,
            )
            turn_lines.append(f"\nPrior agent outputs:\n{prior_json}")
        if agent.output_type is not None:
            schema_json = json.dumps(schema_for(agent.output_type), sort_keys=True)
            turn_lines.append(
                f"\nRespond ONLY with valid JSON conforming to this schema:\n{schema_json}"
            )

        fork = fork.with_turn(f"{agent.name}-task", "user", "\n".join(turn_lines))
        compiled = fork.compile("openai", active_model.model_name)
        wire_messages: list[dict[str, Any]] = list(compiled.payload.get("messages") or [])
        wire_tools = [t.to_openai_dict() for t in sorted(self._tools, key=lambda x: x.name)] or None
        tool_by_name = {t.name: t for t in self._tools}

        with self._sim_lock:
            sim_res = self._simulator.eval_request(fork)

        yield StreamEvent(kind="agent_start", agent=agent.name)

        total_tool_calls = 0
        tool_rounds_used = 0
        retries = 0
        resp: ModelResponse | None = None
        parsed_output: Any = None
        turn_seq = 0
        first_ttft: float | None = None

        for _round in range(max(1, agent.max_tool_rounds + agent.max_retries + 2)):
            dispatch_msgs = wire_messages
            if self.compact_tool_chars > 0:
                dispatch_msgs, _, _ = ctxir.compact_tool_outputs_checkpoint(
                    wire_messages, max_tool_chars=self.compact_tool_chars
                )
            allow_tools = wire_tools if (wire_tools and tool_rounds_used < agent.max_tool_rounds) else None
            round_t0 = time.perf_counter()
            round_resp: ModelResponse | None = None
            for delta, final in active_model.stream_complete(
                dispatch_msgs,
                tools=allow_tools,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                extra_headers={"X-Ctxir-Affinity-Key": root_hash} if root_hash else None,
            ):
                if delta:
                    if first_ttft is None:
                        first_ttft = round((time.perf_counter() - round_t0) * 1000.0, 2)
                    yield StreamEvent(kind="token", agent=agent.name, text=delta, ttft_ms=first_ttft)
                if final is not None:
                    round_resp = final
            assert round_resp is not None
            resp = round_resp
            if first_ttft is None and resp.ttft_ms is not None:
                first_ttft = resp.ttft_ms

            if resp.tool_calls and allow_tools is not None:
                tool_rounds_used += 1
                wire_messages.append(
                    {
                        "role": "assistant",
                        "content": resp.text or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments},
                            }
                            for tc in resp.tool_calls
                        ],
                    }
                )
                for tc in resp.tool_calls:
                    total_tool_calls += 1
                    yield StreamEvent(kind="tool_call", agent=agent.name, tool_name=tc.name, text=tc.arguments)
                    spec = tool_by_name.get(tc.name)
                    if spec is None:
                        t_out = f"error: unknown tool `{tc.name}`"
                    else:
                        try:
                            t_out = spec.invoke(tc.arguments)
                        except Exception as exc:
                            t_out = f"error executing tool `{tc.name}`: {exc}"
                    yield StreamEvent(kind="tool_result", agent=agent.name, tool_name=tc.name, text=t_out)
                    wire_messages.append({"role": "tool", "tool_call_id": tc.id, "content": t_out})
                    turn_seq += 1
                    fork = fork.with_turn(f"{agent.name}-tool-{turn_seq}", "tool", t_out, tc.id, tc.name)
                if tool_rounds_used >= agent.max_tool_rounds:
                    wire_messages.append(
                        {
                            "role": "user",
                            "content": "Tool lookup complete. Now produce your final answer without calling any more tools.",
                        }
                    )
                continue

            if agent.output_type is not None:
                try:
                    parsed_output = validate_output(agent.output_type, resp.text)
                    break
                except Exception as exc:
                    if retries >= agent.max_retries:
                        raise ValueError(
                            f"agent `{agent.name}` failed output validation after {retries + 1} attempts: {exc}"
                        ) from exc
                    retries += 1
                    wire_messages.append({"role": "assistant", "content": resp.text})
                    wire_messages.append(
                        {
                            "role": "user",
                            "content": f"Validation error: {exc}. Return ONLY valid JSON matching the schema.",
                        }
                    )
                    continue
            else:
                parsed_output = resp.text
                break

        assert resp is not None
        end_ns = time.time_ns()
        real_pt = resp.prompt_tokens or fork.estimated_tokens()
        real_ct = resp.cached_tokens if resp.cached_tokens is not None else sim_res.cached_tokens
        real_hr = (
            round(resp.cached_tokens / resp.prompt_tokens, 6)
            if (resp.cached_tokens is not None and resp.prompt_tokens > 0)
            else None
        )
        step = StepRecord(
            agent=agent.name,
            model=resp.model,
            provider=resp.provider,
            text=resp.text,
            output=parsed_output,
            root_prefix_hash=fork.fork_through("memory_slice").root_prefix_hash() or "",
            stable_prefix_hash=fork.stable_prefix_hash() or "",
            sim_cache_hit_ratio=round(float(sim_res.cache_hit_ratio), 6),
            real_cache_hit_ratio=real_hr,
            prompt_tokens=real_pt,
            cached_tokens=real_ct,
            est_cost_usd=round(float(sim_res.actual_cost_usd), 6),
            est_savings_usd=round(float(sim_res.saved_usd), 6),
            latency_ms=resp.latency_ms,
            ttft_ms=resp.ttft_ms if resp.ttft_ms is not None else first_ttft,
            tool_calls_executed=total_tool_calls,
            retries=retries,
            spillover_reason=resp.spillover_reason,
        )
        self._emit_pulse_span(step, start_ns, end_ns)
        yield StreamEvent(kind="agent_done", agent=agent.name, text=step.text, ttft_ms=step.ttft_ms, step=step)

    def _finalize(
        self,
        task: str,
        root_hash: str,
        steps: list[StepRecord],
    ) -> FlowRunResult:
        total_cost = sum(s.est_cost_usd for s in steps)
        total_sav = sum(s.est_savings_usd for s in steps)
        total_pt = sum(s.prompt_tokens for s in steps)
        total_ct = sum(s.cached_tokens for s in steps)
        avg_hit = (sum(s.sim_cache_hit_ratio for s in steps) / len(steps)) if steps else 0.0
        warm = steps[1:] if len(steps) > 1 else steps
        avg_warm = (sum(s.sim_cache_hit_ratio for s in warm) / len(warm)) if warm else 0.0
        preserved = all(s.root_prefix_hash == root_hash for s in steps)
        return FlowRunResult(
            flow_name=self.name,
            task=task,
            root_prefix_hash=root_hash,
            tools_fingerprint=self.tools_fingerprint,
            steps=steps,
            total_cost_usd=round(total_cost, 6),
            total_savings_usd=round(total_sav, 6),
            total_prompt_tokens=total_pt,
            total_cached_tokens=total_ct,
            avg_sim_cache_hit_ratio=round(avg_hit, 6),
            avg_warm_sim_cache_hit_ratio=round(avg_warm, 6),
            root_prefix_preserved=preserved,
        )

    def run(
        self,
        task: str,
        *,
        agents: list[AgentDef[Any]] | None = None,
        shared_state: dict[str, Any] | None = None,
    ) -> FlowRunResult:
        """Execute agents sequentially while guaranteeing 100% shared immutable root KV prefix."""
        active_agents = list(agents if agents is not None else self._agents)
        if not active_agents:
            raise ValueError("no agents registered on flow; decorate with @flow.agent first")

        root_frame = self.build_root_frame()
        root_hash = root_frame.fork_through("memory_slice").root_prefix_hash() or ""
        state = dict(shared_state or {})
        prev_outputs: dict[str, Any] = {}
        steps: list[StepRecord] = []
        running_cost = 0.0

        for ag in active_agents:
            ctx = AgentContext(
                task=task,
                shared_state=state,
                previous_outputs=dict(prev_outputs),
                root_prefix_hash=root_hash,
            )
            step = self._run_single_agent(ag, root_frame, root_hash, ctx)
            steps.append(step)
            prev_outputs[ag.name] = step.output
            running_cost += step.est_cost_usd
            if self.max_cost_usd is not None and running_cost > self.max_cost_usd + 1e-9:
                raise BudgetExceededError(
                    f"flow `{self.name}` exceeded max_cost_usd=${self.max_cost_usd:.6f} "
                    f"(spent ${running_cost:.6f} after agent `{ag.name}`)"
                )

        return self._finalize(task, root_hash, steps)

    def stream(
        self,
        task: str,
        *,
        agents: list[AgentDef[Any]] | None = None,
        shared_state: dict[str, Any] | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream agents sequentially in real time, yielding token deltas, TTFT, and the final `FlowRunResult`."""
        active_agents = list(agents if agents is not None else self._agents)
        if not active_agents:
            raise ValueError("no agents registered on flow; decorate with @flow.agent first")

        root_frame = self.build_root_frame()
        root_hash = root_frame.fork_through("memory_slice").root_prefix_hash() or ""
        state = dict(shared_state or {})
        prev_outputs: dict[str, Any] = {}
        steps: list[StepRecord] = []
        running_cost = 0.0

        for ag in active_agents:
            ctx = AgentContext(
                task=task,
                shared_state=state,
                previous_outputs=dict(prev_outputs),
                root_prefix_hash=root_hash,
            )
            step: StepRecord | None = None
            for evt in self._stream_single_agent(ag, root_frame, root_hash, ctx):
                yield evt
                if evt.kind == "agent_done" and evt.step is not None:
                    step = evt.step
            assert step is not None
            steps.append(step)
            prev_outputs[ag.name] = step.output
            running_cost += step.est_cost_usd
            if self.max_cost_usd is not None and running_cost > self.max_cost_usd + 1e-9:
                raise BudgetExceededError(
                    f"flow `{self.name}` exceeded max_cost_usd=${self.max_cost_usd:.6f} "
                    f"(spent ${running_cost:.6f} after agent `{ag.name}`)"
                )

        result = self._finalize(task, root_hash, steps)
        yield StreamEvent(kind="flow_done", agent="", text=result.final_text, result=result)

    def run_parallel(
        self,
        task: str,
        *,
        agents: list[AgentDef[Any]] | None = None,
        shared_state: dict[str, Any] | None = None,
        max_workers: int = 4,
    ) -> FlowRunResult:
        """Fan out multiple subagents concurrently sharing the exact same immutable root KV prefix."""
        active_agents = list(agents if agents is not None else self._agents)
        if not active_agents:
            raise ValueError("no agents registered on flow")

        root_frame = self.build_root_frame()
        root_hash = root_frame.fork_through("memory_slice").root_prefix_hash() or ""
        state = dict(shared_state or {})

        # Warm the first step or execute all branches in deterministic order with shared simulator
        def _exec(ag: AgentDef[Any]) -> StepRecord:
            ctx = AgentContext(
                task=task,
                shared_state=dict(state),
                previous_outputs={},
                root_prefix_hash=root_hash,
            )
            return self._run_single_agent(ag, root_frame, root_hash, ctx)

        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(active_agents)))) as pool:
            futures = [pool.submit(_exec, ag) for ag in active_agents]
            steps = [f.result() for f in futures]

        result = self._finalize(task, root_hash, steps)
        if self.max_cost_usd is not None and result.total_cost_usd > self.max_cost_usd + 1e-9:
            raise BudgetExceededError(
                f"parallel flow `{self.name}` exceeded max_cost_usd=${self.max_cost_usd:.6f} "
                f"(spent ${result.total_cost_usd:.6f})"
            )
        return result
