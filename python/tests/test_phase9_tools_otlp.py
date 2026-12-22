import json

from ctxir import (
    AgentToolLoop,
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
    ToolRegistry,
    TraceRecorder,
    execute_compiled,
)


def test_parse_tool_calls_and_reasoning_across_providers():
    frame = ContextFrame().with_pinned_prefix("sys", "SRE").with_turn("u1", "user", "Check pods")

    # OpenAI / Cloud DeepSeek reasoning + tool_calls
    oa_comp = frame.compile("vllm", CompileOptions("deepseek-v4.1-flash:1214-cloud"))
    oa_tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": "Need to list pods first.",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "kubectl_get",
                                    "arguments": '{"kind":"pods","namespace":"prod"}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 24},
        }
    )
    oa_resp = execute_compiled(oa_comp, ProviderEndpoint.ollama(), transport=oa_tx)
    assert oa_resp.reasoning_text == "Need to list pods first."
    assert len(oa_resp.tool_calls) == 1
    assert oa_resp.tool_calls[0].name == "kubectl_get"
    assert oa_resp.tool_calls[0].arguments == {"kind": "pods", "namespace": "prod"}

    # Anthropic thinking + tool_use
    ant_comp = frame.compile("anthropic", CompileOptions("claude-sonnet-4-20250514"))
    ant_tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "content": [
                {"type": "thinking", "thinking": "Checking prom."},
                {
                    "type": "tool_use",
                    "id": "toolu_9",
                    "name": "prom_query",
                    "input": {"expr": "up"},
                },
            ],
            "usage": {"input_tokens": 50, "cache_read_input_tokens": 150, "output_tokens": 18},
        }
    )
    ant_resp = execute_compiled(ant_comp, ProviderEndpoint.anthropic(api_key="k"), transport=ant_tx)
    assert ant_resp.reasoning_text == "Checking prom."
    assert ant_resp.tool_calls[0].name == "prom_query"
    assert ant_resp.tool_calls[0].arguments == {"expr": "up"}

    # Gemini functionCall
    gem_comp = frame.compile("gemini", CompileOptions("gemini-2.5-pro"))
    gem_tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"functionCall": {"name": "prom_query", "args": {"expr": "kv_hit"}}}
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 10},
        }
    )
    gem_resp = execute_compiled(gem_comp, ProviderEndpoint.gemini(api_key="k"), transport=gem_tx)
    assert gem_resp.tool_calls[0].name == "prom_query"
    assert gem_resp.tool_calls[0].arguments == {"expr": "kv_hit"}


def test_agent_tool_loop_executes_tools_preserves_prefix_and_exports_otlp(tmp_path):
    registry = ToolRegistry()
    registry.register(
        "kubectl_get",
        "List pods in a namespace",
        {"type": "object", "properties": {"namespace": {"type": "string"}}, "required": ["namespace"]},
        lambda args: {"namespace": args.get("namespace"), "pods": ["vllm-worker-3 (OOMKilled)"]},
    )

    round_num = {"n": 0}

    def responder(_url, _headers, payload):
        round_num["n"] += 1
        if round_num["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_pod_1",
                                    "type": "function",
                                    "function": {
                                        "name": "kubectl_get",
                                        "arguments": '{"namespace":"inference"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 220, "completion_tokens": 22},
            }
        # Round 2 sees tool output and finishes
        assert any(m.get("role") == "tool" for m in payload["messages"])
        return {
            "choices": [
                {
                    "message": {
                        "content": "Pod vllm-worker-3 is OOMKilled in namespace inference."
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 270,
                "completion_tokens": 16,
                "prompt_tokens_details": {"cached_tokens": 215},
            },
        }

    router = EscalationRouter(
        [
            ModelCandidate(
                "deepseek-v4.1-flash:1214-cloud",
                "vllm",
                "balanced",
                PricingModel(0.20, 0.02, 0.20, 16),
                max_context_tokens=1_000_000,
                expected_latency_ms=1500,
                supports_tools=True,
            )
        ],
        EscalationPolicy(),
    )
    tracker = ExecutionTracker(ExecutionBudget(max_steps=6, max_tool_calls=4, max_cost_usd=0.25))
    recorder = TraceRecorder()

    loop = AgentToolLoop(
        registry,
        router,
        tracker,
        {"vllm": ProviderEndpoint.ollama()},
        transport=MockHttpTransport(responder),
        stream=True,
        trace_recorder=recorder,
    )

    base = ContextFrame().with_pinned_prefix("sys", "You are an SRE agent.")
    res = loop.run(base, "Inspect the inference namespace.")

    assert res.rounds == 2
    assert res.total_tool_calls == 1
    assert res.executed_tools == ["kubectl_get"]
    assert "vllm-worker-3" in res.final_text
    assert not res.halted_by_budget
    assert tracker.state().tool_calls == 1

    # Prefix stability: pinned_prefix + registered-tools stayed identical between rounds!
    assert base.with_tool_set("registered-tools", registry.tool_defs()).compare_prefix(
        res.final_frame
    ).matched_blocks == 2

    # Export OTLP JSON and validate OpenTelemetry structure
    otlp_path = recorder.export_otlp_json(tmp_path / "trace_otlp.json", service_name="ctxir-test")
    otlp = json.loads(otlp_path.read_text(encoding="utf-8"))
    spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 2
    assert spans[0]["name"] == "ctxir.tool_loop_round"
