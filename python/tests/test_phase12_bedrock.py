from ctxir import (
    CompileOptions,
    ContextFrame,
    MockHttpTransport,
    ProviderEndpoint,
    ToolDef,
    build_wire_request,
    execute_compiled,
    sign_aws_sigv4,
)


def test_bedrock_converse_compiler_sigv4_signing_and_response_parsing():
    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "You are an AWS SRE agent.")
        .with_tool_set(
            "tools",
            [
                ToolDef(
                    "ec2_describe",
                    "List EC2 instances",
                    {"type": "object", "properties": {"region": {"type": "string"}}},
                )
            ],
        )
        .with_turn("u1", "user", "Check GPU instance health.")
        .upsert_ephemeral("clock", "2026-12-22T15:00:00Z")
    )

    model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    compiled = frame.compile("bedrock_converse", CompileOptions(model_id, max_tokens=512, temperature=0.1))
    assert compiled.provider == "bedrock_converse"
    assert compiled.cache_breakpoints_placed == 2  # pinned_prefix cachePoint + toolConfig cachePoint
    assert compiled.payload["system"][1] == {"cachePoint": {"type": "default"}}
    assert compiled.payload["toolConfig"]["tools"][-1] == {"cachePoint": {"type": "default"}}
    assert compiled.payload["inferenceConfig"]["maxTokens"] == 512

    ep = ProviderEndpoint.bedrock(
        region="us-west-2",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        session_token="AQoDYXdzEJr",
    )
    url, headers, body = build_wire_request(compiled, ep)
    assert (
        url
        == "https://bedrock-runtime.us-west-2.amazonaws.com/model/anthropic.claude-3-5-sonnet-20241022-v2%3A0/converse"
    )
    assert headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/")
    assert "/us-west-2/bedrock/aws4_request" in headers["authorization"]
    assert "x-amz-date" in headers
    assert "x-amz-content-sha256" in headers
    assert headers["x-amz-security-token"] == "AQoDYXdzEJr"

    # Verify deterministic SigV4 signature for fixed timestamp
    sig_a = sign_aws_sigv4(
        "POST",
        url,
        {"content-type": "application/json"},
        body,
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="us-west-2",
        amz_date="20261222T180000Z",
    )
    sig_b = sign_aws_sigv4(
        "POST",
        url,
        {"content-type": "application/json"},
        body,
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="us-west-2",
        amz_date="20261222T180000Z",
    )
    assert sig_a["authorization"] == sig_b["authorization"]

    # Execute against MockHttpTransport with realistic Bedrock Converse response
    tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "Calling EC2 API."}}},
                        {"text": "Checking GPU instances now."},
                        {
                            "toolUse": {
                                "toolUseId": "tooluse_123",
                                "name": "ec2_describe",
                                "input": {"region": "us-west-2"},
                            }
                        },
                    ],
                }
            },
            "usage": {
                "inputTokens": 40,
                "cacheReadInputTokens": 320,
                "cacheWriteInputTokens": 15,
                "outputTokens": 28,
            },
        }
    )
    resp = execute_compiled(compiled, ep, transport=tx)
    assert resp.text == "Checking GPU instances now."
    assert resp.reasoning_text == "Calling EC2 API."
    assert resp.input_tokens == 375
    assert resp.cached_tokens == 320
    assert resp.output_tokens == 28
    assert resp.tool_calls[0].name == "ec2_describe"
    assert resp.tool_calls[0].arguments == {"region": "us-west-2"}
