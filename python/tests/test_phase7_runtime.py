import json
import pytest

from ctxir import (
    AdaptiveSession,
    BudgetPolicy,
    CompactionStrategy,
    CompileOptions,
    ContextFrame,
    EscalationPolicy,
    EscalationRouter,
    ExecutionBudget,
    ExecutionTracker,
    MockHttpTransport,
    ModelCandidate,
    PricingModel,
    ProviderEndpoint,
    build_wire_request,
    execute_compiled,
)


def test_build_wire_request_and_response_parsing_for_all_providers():
    frame = (
        ContextFrame()
        .with_pinned_prefix("sys", "Be concise.")
        .with_turn("u1", "user", "Ping")
    )

    # 1. OpenAI
    oa_compiled = frame.compile("openai", CompileOptions("gpt-4o", max_tokens=64))
    oa_ep = ProviderEndpoint.openai(api_key="sk-test")
    url, headers, _ = build_wire_request(oa_compiled, oa_ep)
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers["authorization"] == "Bearer sk-test"

    oa_tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "choices": [{"message": {"content": "pong-oa"}}],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 96},
            },
        }
    )
    oa_resp = execute_compiled(oa_compiled, oa_ep, transport=oa_tx)
    assert oa_resp.text == "pong-oa"
    assert oa_resp.input_tokens == 120
    assert oa_resp.cached_tokens == 96
    assert oa_resp.output_tokens == 5

    # 2. Anthropic
    ant_compiled = frame.compile("anthropic", CompileOptions("claude-sonnet-4-20250514"))
    ant_ep = ProviderEndpoint.anthropic(api_key="ant-test")
    url, headers, _ = build_wire_request(ant_compiled, ant_ep)
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "ant-test"

    ant_tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "content": [{"type": "text", "text": "pong-ant"}],
            "usage": {
                "input_tokens": 20,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 10,
                "output_tokens": 7,
            },
        }
    )
    ant_resp = execute_compiled(ant_compiled, ant_ep, transport=ant_tx)
    assert ant_resp.text == "pong-ant"
    assert ant_resp.input_tokens == 130
    assert ant_resp.cached_tokens == 100
    assert ant_resp.output_tokens == 7

    # 3. Gemini
    gem_compiled = frame.compile("gemini", CompileOptions("gemini-2.5-pro"))
    gem_ep = ProviderEndpoint.gemini(api_key="gem-key")
    url, _, _ = build_wire_request(gem_compiled, gem_ep)
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key=gem-key"

    gem_tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "candidates": [{"content": {"parts": [{"text": "pong-gem"}]}}],
            "usageMetadata": {
                "promptTokenCount": 80,
                "cachedContentTokenCount": 60,
                "candidatesTokenCount": 4,
            },
        }
    )
    gem_resp = execute_compiled(gem_compiled, gem_ep, transport=gem_tx)
    assert gem_resp.text == "pong-gem"
    assert gem_resp.input_tokens == 80
    assert gem_resp.cached_tokens == 60
    assert gem_resp.output_tokens == 4

    # 4. Ollama (via vllm OpenAI-compatible wire format)
    ol_compiled = frame.compile("vllm", "lfm3-omni:latest")
    ol_ep = ProviderEndpoint.ollama()
    url, headers, _ = build_wire_request(ol_compiled, ol_ep)
    assert url == "http://127.0.0.1:11434/v1/chat/completions"
    assert "authorization" not in headers
    assert "x-ctxir-stable-prefix-hash" in headers


def test_adaptive_session_auto_compacts_escalates_on_verify_fail_and_enforces_strict_lint():
    router = EscalationRouter(
        [
            ModelCandidate("lfm3-omni:latest", "vllm", "fast", PricingModel(0.05, 0.005, 0.05, 16)),
            ModelCandidate("lfm3-omni:32k", "vllm", "balanced", PricingModel(0.15, 0.015, 0.15, 16)),
        ],
        EscalationPolicy(),
    )
    tracker = ExecutionTracker(ExecutionBudget(max_steps=8, max_cost_usd=0.25))

    # First call (fast tier) returns invalid JSON -> verifier fails -> auto-escalates to balanced tier
    def responder(_url, _headers, payload):
        if payload["model"] == "lfm3-omni:latest":
            content = "not valid json"
        else:
            content = json.dumps({"status": "ok", "escalated": True})
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 110, "completion_tokens": 18},
        }

    tx = MockHttpTransport(responder)
    base_frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "Return strict JSON only.")
        .with_turn("old-1", "user", "X" * 800)
        .with_turn("old-2", "assistant", "Y" * 800)
        .with_turn("old-3", "user", "Z" * 800)
    )

    session = AdaptiveSession(
        base_frame,
        router,
        tracker,
        {"vllm": ProviderEndpoint.ollama()},
        transport=tx,
        budget_policy=BudgetPolicy(max_tokens=450, min_recent_turns=1),
        compaction_strategy=CompactionStrategy.drop_oldest_turns(keep_recent=1),
        strict_lint=True,
    )

    def is_valid_json(text: str) -> bool:
        try:
            json.loads(text)
            return True
        except json.JSONDecodeError:
            return False

    res = session.step(
        "u-now",
        "Classify incident severity.",
        complexity_score=0.20,
        ephemeral_id="clock",
        ephemeral_text="2026-12-22T15:00:00Z",
        verifier=is_valid_json,
    )

    assert res.compaction is not None
    assert res.compaction.tokens_saved > 0
    assert res.escalated_retry is True
    assert res.verified is True
    assert res.decision.selected_model == "lfm3-omni:32k"
    assert res.decision.action == "escalate"
    assert len(tx.calls) == 2
    assert tx.calls[0]["payload"]["model"] == "lfm3-omni:latest"
    assert tx.calls[1]["payload"]["model"] == "lfm3-omni:32k"
    assert session.tracker.state().steps == 2

    # strict_lint blocks frames that have volatile timestamps injected into pinned_prefix
    bad_session = AdaptiveSession(
        ContextFrame().with_pinned_prefix("sys", "now=2026-12-22T15:00:00Z broken"),
        router,
        ExecutionTracker(ExecutionBudget(max_steps=4)),
        {"vllm": ProviderEndpoint.ollama()},
        transport=tx,
        strict_lint=True,
    )
    with pytest.raises(ValueError, match="strict_lint blocked dispatch"):
        bad_session.step("u1", "Hello")


def test_adaptive_session_predicts_warm_cache_hit_and_holds_fast_tier():
    router = EscalationRouter(
        [
            ModelCandidate("lfm3-omni:latest", "vllm", "fast", PricingModel(0.05, 0.005, 0.05, 16)),
            ModelCandidate("lfm3-omni:32k", "vllm", "balanced", PricingModel(0.15, 0.015, 0.15, 16)),
        ],
        EscalationPolicy(),
    )
    tracker = ExecutionTracker(ExecutionBudget(max_steps=6, max_cost_usd=0.25))
    tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 8},
        }
    )
    session = AdaptiveSession(
        ContextFrame().with_pinned_prefix("sys", "S" * 1600),
        router,
        tracker,
        {"vllm": ProviderEndpoint.ollama()},
        transport=tx,
    )

    r1 = session.step("u1", "First prompt", complexity_score=0.20)
    assert r1.decision.action == "use_initial_tier"
    assert r1.decision.selected_tier == "fast"

    # Step 2 complexity 0.50 is within prefer_warm_cache_margin (0.10) of 0.45 -> holds warm fast tier!
    r2 = session.step("u2", "Follow-up", complexity_score=0.50)
    assert r2.decision.action == "hold_warm_cache"
    assert r2.decision.selected_tier == "fast"
    assert r2.decision.selected_model == "lfm3-omni:latest"
