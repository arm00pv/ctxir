"""ctxir-flow: Prefix-Native Multi-Agent Workflow Orchestrator.

Orchestrates sequential, branching, and tool-using specialist agents over a
shared immutable root `ContextFrame` (`PinnedPrefix` + canonical `ToolSet` +
`MemorySlice`). Every agent handoff slices the conversation via
`slice_for_subagent` so specialist role instructions and per-step inputs never
bust the shared KV-cache prefix.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ctxir._core import (
    CompileOptions,
    ContextFrame,
    PrefixCacheSimulator,
    PricingModel,
    SlicePolicy,
)
from ctxir.runtime import HttpTransport, ProviderEndpoint, execute_compiled
from ctxir.telemetry import TraceRecorder
from ctxir.tools import ToolRegistry


def _resolve_flow_pricing(name: str) -> PricingModel:
    key = name.strip().lower()
    if key == "vllm":
        return PricingModel.vllm_cluster()
    if key == "openai":
        return PricingModel.openai_like()
    if key == "anthropic":
        return PricingModel.anthropic_like()
    raise ValueError(f"unknown pricing profile {name!r}; expected vllm, openai, or anthropic")


@dataclass
class FlowState:
    """Mutable workflow state shared across agent handoffs without mutating the root prefix."""

    user_input: str
    artifacts: dict[str, Any] = field(default_factory=dict)
    step_outputs: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FlowStepRecord:
    """Per-step telemetry & prefix-preservation record produced by [`PrefixFlow.run`]."""

    step_index: int
    agent_name: str
    output_text: str
    tool_calls: list[str]
    prefix_hit_ratio: float
    root_prefix_preserved: bool
    est_tokens: int
    cached_tokens: int
    actual_cost_usd: float
    saved_usd: float
    latency_ms: int


@dataclass(frozen=True)
class FlowRunResult:
    """Aggregated result of executing a [`PrefixFlow`] multi-agent graph."""

    final_output: str
    steps: list[FlowStepRecord]
    artifacts: dict[str, Any]
    overall_hit_ratio: float
    total_tokens: int
    total_cached_tokens: int
    total_actual_cost_usd: float
    total_saved_usd: float
    all_root_prefixes_preserved: bool
    halted_by_budget: bool
    budget_reason: str | None = None
    frames: list[ContextFrame] = field(default_factory=list)


FlowHandler = Callable[[ContextFrame, FlowState], str | dict[str, Any]]
FlowRouter = Callable[[str, FlowState], str | None]


@dataclass(frozen=True)
class FlowAgent:
    """Declarative specialist agent node inside a [`PrefixFlow`]."""

    name: str
    role_prompt: str
    endpoint: ProviderEndpoint | None = None
    model: str = "gpt-4o"
    handler: FlowHandler | None = None
    slice_policy: SlicePolicy | None = None
    max_tokens: int = 256
    tool_registry: ToolRegistry | None = None
    max_tool_rounds: int = 3
    next_agent: str | FlowRouter | None = None


class PrefixFlow:
    """Prefix-native multi-agent workflow engine preserving root KV-cache across handoffs."""

    def __init__(
        self,
        root_frame: ContextFrame,
        *,
        pricing: str = "anthropic",
        cache_capacity_tokens: int = 500_000,
        max_steps: int = 12,
        max_cost_usd: float | None = None,
        transport: HttpTransport | None = None,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self.root_frame = root_frame
        self.pricing_name = pricing.strip().lower()
        self._pricing = _resolve_flow_pricing(self.pricing_name)
        self.cache_capacity_tokens = cache_capacity_tokens
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.transport = transport
        self.trace_recorder = trace_recorder
        self._agents: dict[str, FlowAgent] = {}

    def add_agent(self, agent: FlowAgent) -> PrefixFlow:
        if agent.name in self._agents:
            raise ValueError(f"flow agent `{agent.name}` is already registered")
        if agent.endpoint is None and agent.handler is None:
            raise ValueError(f"flow agent `{agent.name}` must provide either `endpoint` or `handler`")
        self._agents[agent.name] = agent
        return self

    def agent(
        self,
        name: str,
        *,
        role_prompt: str,
        next_agent: str | FlowRouter | None = None,
        slice_policy: SlicePolicy | None = None,
    ) -> Callable[[FlowHandler], FlowHandler]:
        """Decorator registering a Python callable as a [`FlowAgent`] node."""

        def _decorator(fn: FlowHandler) -> FlowHandler:
            self.add_agent(
                FlowAgent(
                    name=name,
                    role_prompt=role_prompt,
                    handler=fn,
                    next_agent=next_agent,
                    slice_policy=slice_policy,
                )
            )
            return fn

        return _decorator

    def _build_step_frame(
        self,
        working_frame: ContextFrame,
        agent: FlowAgent,
        task_text: str,
        step_index: int,
    ) -> ContextFrame:
        if agent.slice_policy is not None:
            policy = agent.slice_policy
        else:
            policy = SlicePolicy(
                inherit_through="memory_slice",
                recent_turns=2,
                include_handoff_summary=True,
                max_handoff_chars=500,
                task_prompt=f"[Agent: {agent.name}]\n{agent.role_prompt}\n\nTask:\n{task_text}",
                task_block_id=f"flow-step-{step_index}-{agent.name}",
            )
        return working_frame.slice_for_subagent(policy).frame

    def run(
        self,
        entry_agent: str,
        user_input: str,
        *,
        initial_artifacts: dict[str, Any] | None = None,
    ) -> FlowRunResult:
        if entry_agent not in self._agents:
            raise ValueError(f"unknown entry agent `{entry_agent}`")

        root_block_count = len(self.root_frame)
        sim = PrefixCacheSimulator(
            capacity_tokens=self.cache_capacity_tokens,
            pricing=self._pricing,
        )
        state = FlowState(
            user_input=user_input,
            artifacts=dict(initial_artifacts or {}),
        )
        working_frame = self.root_frame.with_turn("flow-user-input", "user", user_input)

        steps: list[FlowStepRecord] = []
        executed_frames: list[ContextFrame] = []
        current_name: str | None = entry_agent
        current_task = user_input
        total_actual_cost = 0.0
        total_saved = 0.0
        total_tokens = 0
        total_cached = 0
        halted_by_budget = False
        budget_reason: str | None = None
        final_output = ""

        step_index = 0
        while current_name is not None:
            if step_index >= self.max_steps:
                halted_by_budget = True
                budget_reason = f"max_steps ({self.max_steps}) reached"
                break
            if self.max_cost_usd is not None and total_actual_cost >= self.max_cost_usd:
                halted_by_budget = True
                budget_reason = (
                    f"max_cost_usd (${self.max_cost_usd:.6f}) reached "
                    f"(spent ${total_actual_cost:.6f})"
                )
                break

            if current_name not in self._agents:
                raise ValueError(f"flow routed to unknown agent `{current_name}`")
            agent = self._agents[current_name]
            step_frame = self._build_step_frame(working_frame, agent, current_task, step_index)

            t0 = time.perf_counter()
            executed_tools: list[str] = []
            step_actual_cost = 0.0
            step_saved = 0.0
            step_tokens = 0
            step_cached = 0
            step_hit_ratio = 0.0

            if agent.handler is not None:
                sim_res = sim.eval_request(step_frame)
                executed_frames.append(step_frame)
                step_actual_cost = sim_res.actual_cost_usd
                step_saved = sim_res.saved_usd
                step_tokens = sim_res.total_tokens
                step_cached = sim_res.cached_tokens
                step_hit_ratio = sim_res.cache_hit_ratio

                raw_out = agent.handler(step_frame, state)
                if isinstance(raw_out, dict):
                    state.artifacts.update(raw_out)
                    output_text = str(raw_out.get("output", raw_out))
                else:
                    output_text = str(raw_out)
            else:
                assert agent.endpoint is not None
                active_frame = step_frame
                output_text = ""
                for round_idx in range(max(1, agent.max_tool_rounds)):
                    sim_res = sim.eval_request(active_frame)
                    executed_frames.append(active_frame)
                    step_actual_cost += sim_res.actual_cost_usd
                    step_saved += sim_res.saved_usd
                    step_tokens += sim_res.total_tokens
                    step_cached += sim_res.cached_tokens
                    step_hit_ratio = sim_res.cache_hit_ratio

                    compiled = active_frame.compile(
                        agent.endpoint.provider,
                        CompileOptions(
                            model=agent.model,
                            max_tokens=agent.max_tokens,
                        ),
                    )
                    resp = execute_compiled(
                        compiled,
                        agent.endpoint,
                        transport=self.transport,
                    )
                    output_text = resp.text
                    if resp.tool_calls and agent.tool_registry is not None:
                        active_frame = active_frame.with_turn(
                            f"flow-{step_index}-r{round_idx}-asst",
                            "assistant",
                            resp.text or "[tool_calls]",
                        )
                        for call_idx, call in enumerate(resp.tool_calls):
                            executed_tools.append(call.name)
                            tool_out, _ = agent.tool_registry.invoke(call)
                            active_frame = active_frame.with_turn(
                                f"flow-{step_index}-r{round_idx}-tool-{call_idx}",
                                "tool",
                                tool_out,
                                tool_call_id=call.id,
                            )
                        continue
                    break

            latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
            preserved = (
                root_block_count == 0
                or self.root_frame.compare_prefix(step_frame).matched_blocks == root_block_count
            )
            total_actual_cost += step_actual_cost
            total_saved += step_saved
            total_tokens += step_tokens
            total_cached += step_cached

            record = FlowStepRecord(
                step_index=step_index,
                agent_name=agent.name,
                output_text=output_text,
                tool_calls=executed_tools,
                prefix_hit_ratio=step_hit_ratio,
                root_prefix_preserved=preserved,
                est_tokens=step_tokens,
                cached_tokens=step_cached,
                actual_cost_usd=step_actual_cost,
                saved_usd=step_saved,
                latency_ms=latency_ms,
            )
            steps.append(record)
            state.step_outputs[agent.name] = output_text
            final_output = output_text

            if self.trace_recorder is not None:
                self.trace_recorder.record(
                    kind="flow_step",
                    step=step_index,
                    tier=agent.name,
                    model=agent.model if agent.endpoint else "handler",
                    latency_ms=latency_ms,
                    est_tokens=step_tokens,
                    prefix_hit_ratio=step_hit_ratio,
                    actual_cost_usd=step_actual_cost,
                    extra={"agent": agent.name, "root_prefix_preserved": preserved},
                )

            working_frame = working_frame.with_turn(
                f"flow-handoff-{step_index}-{agent.name}",
                "assistant",
                f"[{agent.name}]: {output_text}",
            )
            current_task = output_text

            if callable(agent.next_agent):
                current_name = agent.next_agent(output_text, state)
            else:
                current_name = agent.next_agent
            step_index += 1

        overall_hit = (total_cached / total_tokens) if total_tokens > 0 else 0.0
        return FlowRunResult(
            final_output=final_output,
            steps=steps,
            artifacts=state.artifacts,
            overall_hit_ratio=overall_hit,
            total_tokens=total_tokens,
            total_cached_tokens=total_cached,
            total_actual_cost_usd=total_actual_cost,
            total_saved_usd=total_saved,
            all_root_prefixes_preserved=all(s.root_prefix_preserved for s in steps),
            halted_by_budget=halted_by_budget,
            budget_reason=budget_reason,
            frames=executed_frames,
        )
