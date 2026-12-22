"""Phase 12 Demo: AWS Bedrock Converse Compiler (`cachePoint`) & Pure-Stdlib SigV4 Signing.

Demonstrates compiling a `ContextFrame` into AWS Bedrock's native Converse wire
format with `cachePoint` breakpoints and signing the HTTP request with SigV4
without `boto3`.

Run:
    python examples/phase12_bedrock_converse_demo.py
"""

from ctxir import (
    CompileOptions,
    ContextFrame,
    MockHttpTransport,
    ProviderEndpoint,
    ToolDef,
    build_wire_request,
    execute_compiled,
)


def main() -> None:
    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "You are an AWS infrastructure reliability assistant.")
        .with_tool_set(
            "aws-tools",
            [
                ToolDef(
                    "ec2_describe_instances",
                    "Describe EC2 GPU instances in a region",
                    {"type": "object", "properties": {"region": {"type": "string"}}},
                )
            ],
        )
        .with_turn("u1", "user", "Summarize p5 GPU instance health in us-west-2.")
        .upsert_ephemeral("clock", "2026-12-22T15:00:00Z")
    )

    model_id = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    compiled = frame.compile(
        "bedrock_converse", CompileOptions(model_id, max_tokens=512, temperature=0.1)
    )
    ep = ProviderEndpoint.bedrock(
        region="us-west-2",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    )
    url, headers, _body = build_wire_request(compiled, ep)
    print(f"Bedrock URL        : {url}")
    print(f"Cache breakpoints  : {compiled.cache_breakpoints_placed} (system + toolConfig cachePoint)")
    print(f"SigV4 Authorization: {headers['authorization'][:76]}...")

    tx = MockHttpTransport(
        lambda _u, _h, _p: {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "All p5 GPU instances in us-west-2 are healthy."}],
                }
            },
            "usage": {"inputTokens": 30, "cacheReadInputTokens": 420, "outputTokens": 12},
        }
    )
    resp = execute_compiled(compiled, ep, transport=tx)
    print(
        f"Mock response      : in={resp.input_tokens} (cached={resp.cached_tokens}), "
        f"out={resp.output_tokens}, text={resp.text}"
    )


if __name__ == "__main__":
    main()
