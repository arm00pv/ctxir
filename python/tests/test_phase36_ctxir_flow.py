"""Phase 36 tests: ctxir-flow prefix-native multi-agent orchestrator & ctxir-gate composability."""

from __future__ import annotations

import json

from ctxir import (
    ContextFrame,
    FlowAgent,
    GateThresholds,
    MockHttpTransport,
    PrefixFlow,
    ProviderEndpoint,
    ToolDef,
    ToolRegistry,
    evaluate_gate,
)


def _build_root_frame() -> ContextFrame:
    # >1,024 tokens so Anthropic/OpenAI min-cacheable prefix thresholds activate
    sys_prompt = (
        "You are part of an enterprise engineering fleet enforcing deterministic "
        "KV-cache prefix stability, canonical tool schemas, and strict FinOps budgets. "
    ) * 60
    return (
        ContextFrame()
        .with_pinned_prefix("fleet-policy", sys_prompt)
        .with_tool_set(
            "core-tools",
            [
                ToolDef(
                    "lookup_service",
                    "Look up service ownership and SLA",
                    {"type": "object", "properties": {"service": {"type": "string"}}},
                )
            ],
        )
        .with_memory_slice("architecture-doc", "Gateway runs on port 8787 with HRW affinity routing.")
    )


def test_ctxir_flow_multi_agent_branching_preserves_root_prefix_and_composes_with_gate() -> None:
    root = _build_root_frame()
    flow = PrefixFlow(root, pricing="anthropic", max_steps=6)

    @flow.agent(
        "planner",
        role_prompt="Draft an execution plan and decide whether security review is needed.",
        next_agent=lambda out, st: "security" if "SECURITY" in out else "writer",
    )
    def planner(frame: ContextFrame, state) -> dict[str, object]:
        assert root.compare_prefix(frame).matched_blocks == len(root)
        return {"output": "PLAN: update proxy auth -> SECURITY", "plan_ready": True}

    @flow.agent(
        "security",
        role_prompt="Audit the plan for secret leakage or CORS risks.",
        next_agent="writer",
    )
    def security(frame: ContextFrame, state) -> str:
        assert state.artifacts["plan_ready"] is True
        return "SECURITY_OK: keys remain in memory only."

    @flow.agent(
        "writer",
        role_prompt="Produce final release summary.",
        next_agent=None,
    )
    def writer(frame: ContextFrame, state) -> str:
        return f"FINAL SUMMARY ({state.step_outputs['security']})"

    res = flow.run("planner", "Ship v1.13.0 with ctxir-flow and ctxir-gate.")
    assert not res.halted_by_budget
    assert res.all_root_prefixes_preserved is True
    assert [s.agent_name for s in res.steps] == ["planner", "security", "writer"]
    assert res.steps[0].prefix_hit_ratio == 0.0  # cold fill on step 0
    assert res.steps[1].prefix_hit_ratio > 0.85  # hot shared root prefix hit on step 1!
    assert res.steps[2].prefix_hit_ratio > 0.85  # hot shared root prefix hit on step 2!
    assert res.overall_hit_ratio > 0.55
    assert res.total_saved_usd > 0.0
    assert "SECURITY_OK" in res.final_output

    # Direct composability: feed ctxir-flow frames straight into ctxir-gate!
    gate_report = evaluate_gate(
        res.frames,
        pricing="anthropic",
        thresholds=GateThresholds(min_hit_ratio=0.5, max_lint_errors=0),
    )
    assert gate_report.passed is True


def test_ctxir_flow_with_llm_tool_round_and_budget_guard() -> None:
    root = _build_root_frame()
    registry = ToolRegistry().register(
        "lookup_service",
        "Look up service ownership and SLA",
        {"type": "object", "properties": {"service": {"type": "string"}}},
        lambda args: {"service": args.get("service"), "sla": "99.99%"},
    )

    responses = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_service",
                                        "arguments": '{"service":"ctxir-proxy"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 20},
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "ctxir-proxy SLA is 99.99%.",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1240, "completion_tokens": 12},
            },
        ]
    )
    transport = MockHttpTransport(lambda _url, _headers, _payload: next(responses))

    endpoint = ProviderEndpoint(
        provider="openai",
        base_url="http://127.0.0.1:9999",
        api_key="mock-key",
    )
    flow = PrefixFlow(root, pricing="openai", transport=transport, max_steps=4).add_agent(
        FlowAgent(
            name="ops-agent",
            role_prompt="Verify service SLA using lookup_service.",
            endpoint=endpoint,
            model="gpt-4o",
            tool_registry=registry,
            next_agent=None,
        )
    )
    res = flow.run("ops-agent", "What is the SLA of ctxir-proxy?")
    assert res.all_root_prefixes_preserved is True
    assert res.steps[0].tool_calls == ["lookup_service"]
    assert "99.99%" in res.final_output
    assert len(res.frames) == 2
    assert res.steps[0].prefix_hit_ratio > 0.85

    # Hard USD budget guard halts before spending past cap
    capped_flow = PrefixFlow(root, pricing="anthropic", max_cost_usd=0.0001).add_agent(
        FlowAgent(name="a1", role_prompt="Step 1", handler=lambda f, s: "ok", next_agent="a2")
    ).add_agent(
        FlowAgent(name="a2", role_prompt="Step 2", handler=lambda f, s: "never", next_agent=None)
    )
    capped = capped_flow.run("a1", "Test budget cap")
    assert capped.halted_by_budget is True
    assert len(capped.steps) == 1
    assert capped.budget_reason and "max_cost_usd" in capped.budget_reason


def test_v1130_version_sync_across_workspace() -> None:
    import ctxir

    assert ctxir.__version__ >= "1.13.0"
