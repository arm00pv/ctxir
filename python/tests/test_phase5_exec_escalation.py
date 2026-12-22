import pytest

from ctxir import (
    ContextFrame,
    EscalationPolicy,
    EscalationRouter,
    ExecutionBudget,
    ExecutionTracker,
    ModelCandidate,
    PricingModel,
    StepOutcome,
    TaskSignals,
)


def _router():
    return EscalationRouter(
        [
            ModelCandidate(
                "qwen2.5-coder:3b",
                "vllm",
                "fast",
                PricingModel(0.05, 0.005, 0.05, 16),
                max_context_tokens=32_768,
                expected_latency_ms=300,
                supports_tools=True,
            ),
            ModelCandidate(
                "qwen2.5-coder:7b",
                "vllm",
                "balanced",
                PricingModel(0.15, 0.015, 0.15, 16),
                max_context_tokens=32_768,
                expected_latency_ms=800,
                supports_tools=True,
            ),
            ModelCandidate(
                "claude-sonnet-4-20250514",
                "anthropic",
                "frontier",
                PricingModel.anthropic_like(),
                max_context_tokens=200_000,
                expected_latency_ms=2500,
                supports_tools=True,
            ),
        ],
        EscalationPolicy(),
    )


def test_adaptive_escalation_warm_cache_hold_and_compile_bridge():
    router = _router()
    tracker = ExecutionTracker(
        ExecutionBudget(
            max_steps=10,
            max_tool_calls=20,
            max_cost_usd=0.50,
            max_wall_time_ms=30_000,
            max_consecutive_errors=3,
        )
    )
    frame = (
        ContextFrame()
        .with_pinned_prefix("sys", "You are an SRE diagnostics assistant.")
        .with_turn("u1", "user", "Classify pod restart cause as JSON.")
    )

    # 1. Simple task starts on fast tier
    d1 = router.decide(frame, TaskSignals(complexity_score=0.20), tracker)
    assert d1.action == "use_initial_tier"
    assert d1.selected_tier == "fast"
    assert d1.selected_model == "qwen2.5-coder:3b"
    assert d1.can_execute

    # 2. Complexity marginally above balanced threshold (0.50 > 0.45) with warm fast KV cache -> hold
    d_hold = router.decide(
        frame,
        TaskSignals(complexity_score=0.50, cached_tier="fast", cached_prefix_ratio=0.90),
        tracker,
    )
    assert d_hold.action == "hold_warm_cache"
    assert d_hold.selected_tier == "fast"

    # 3. Record verification failure -> escalates to balanced tier & compiles ready wire payload
    tracker.record_step(
        StepOutcome(
            "qwen2.5-coder:3b",
            "fast",
            input_tokens=400,
            cached_tokens=350,
            output_tokens=80,
            cost_usd=0.00005,
            latency_ms=250,
            error_kind="invalid_json",
        )
    )
    d2 = router.decide(
        frame,
        TaskSignals(complexity_score=0.25, verification_failed=True),
        tracker,
    )
    assert d2.action == "escalate"
    assert d2.selected_tier == "balanced"
    assert d2.selected_model == "qwen2.5-coder:7b"

    compiled = d2.compile_for_frame(frame, max_tokens=256)
    assert compiled is not None
    assert compiled.provider == "vllm"
    assert compiled.model == "qwen2.5-coder:7b"
    assert compiled.payload["max_tokens"] == 256


def test_budget_pressure_deescalates_and_typed_breaches_halt_execution():
    router = _router()
    tracker = ExecutionTracker(
        ExecutionBudget(
            max_steps=4,
            max_cost_usd=0.010,
            max_consecutive_errors=2,
            max_subagent_forks=2,
        )
    )
    frame = (
        ContextFrame()
        .with_pinned_prefix("sys", "S" * 4000)
        .with_turn("u1", "user", "Deep architecture analysis")
    )

    # Spend $0.009 / $0.010 -> 90% budget pressure forces de-escalation from frontier to balanced
    state = tracker.record_step(
        StepOutcome(
            "claude-sonnet-4-20250514",
            "frontier",
            input_tokens=2000,
            output_tokens=400,
            cost_usd=0.009,
            latency_ms=1800,
            subagent_forks=1,
        )
    )
    assert state.budget_pressure >= 0.85
    d = router.decide(frame, TaskSignals(complexity_score=0.95), tracker)
    assert d.action == "deescalate_for_budget"
    assert d.selected_tier == "balanced"

    # Breaching subagent_forks + cost raises ValueError and halts further routing
    with pytest.raises(ValueError, match="budget breached"):
        tracker.record_step(
            StepOutcome(
                "claude-sonnet-4-20250514",
                "frontier",
                input_tokens=1000,
                cost_usd=0.004,
                latency_ms=1200,
                subagent_forks=2,
            )
        )

    final_state = tracker.state()
    assert not final_state.can_continue
    breach_kinds = {b.kind for b in final_state.breaches}
    assert "cost_exceeded" in breach_kinds
    assert "subagent_forks_exceeded" in breach_kinds

    halted = router.decide(frame, TaskSignals(complexity_score=0.10), tracker)
    assert halted.action == "halt_budget_exceeded"
    assert not halted.can_execute
    assert halted.compile_for_frame(frame) is None


def test_phase5_validation_errors():
    with pytest.raises(ValueError, match="max_cost_usd"):
        ExecutionBudget(max_cost_usd=-1.0)

    with pytest.raises(ValueError, match="invalid tier"):
        StepOutcome("m", "ultra", 100)

    with pytest.raises(ValueError, match="at least one ModelCandidate"):
        EscalationRouter([])

    with pytest.raises(ValueError, match="complexity_score"):
        TaskSignals(complexity_score=1.5)
