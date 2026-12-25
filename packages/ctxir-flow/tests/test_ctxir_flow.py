"""Comprehensive test suite for standalone `ctxir-flow` built on `ctxir >= 1.18.0`."""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import ctxir
import pytest

from ctxir_flow import (
    BudgetExceededError,
    CacheGateError,
    Flow,
    HybridModel,
    McpDriftError,
    MockModel,
    Model,
    ModelResponse,
    ToolCallRequest,
    fingerprint_tools,
    schema_for,
    tool,
    validate_output,
)
from ctxir_flow.cli import main as cli_main


@dataclass
class AuditVerdict:
    approved: bool
    summary: str
    risk_score: int


def test_schema_for_and_validate_output_fenced_json_and_errors() -> None:
    s = schema_for(AuditVerdict)
    assert s["title"] == "AuditVerdict"
    assert s["required"] == ["approved", "risk_score", "summary"]

    parsed = validate_output(
        AuditVerdict,
        'Here is the verdict:\n```json\n{"approved": true, "summary": "Looks safe", "risk_score": "2"}\n```',
    )
    assert parsed == AuditVerdict(approved=True, summary="Looks safe", risk_score=2)

    with pytest.raises(ValueError, match="missing required fields"):
        validate_output(AuditVerdict, '{"approved": true}')


def test_tool_decorator_produces_identical_blake3_fingerprint_regardless_of_order() -> None:
    @tool
    def z_grep(pattern: str, max_hits: int = 10) -> str:
        """Search files by regex pattern."""
        return f"hits:{pattern}:{max_hits}"

    @tool
    def a_read(path: str) -> str:
        """Read a file from disk."""
        return f"content:{path}"

    fp1 = fingerprint_tools([z_grep, a_read])
    fp2 = fingerprint_tools([a_read, z_grep])
    assert len(fp1) == 64
    assert fp1 == fp2
    assert z_grep.invoke({"pattern": "ctxir", "max_hits": 3}) == "hits:ctxir:3"


def test_flow_sequential_typed_output_auto_retry_tool_loop_and_prefix_preservation(tmp_path: Path) -> None:
    shared_root = "\n".join(
        f"Security Policy {i:02d}: Enforce strict input validation, zero PII logging, and BLAKE3 prefix integrity."
        for i in range(1, 30)
    )
    call_count = 0

    def handler(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        assert tools is not None and [t["function"]["name"] for t in tools] == ["read_diff"]
        # Call 1: security_audit invokes read_diff tool
        if call_count == 1:
            return ModelResponse(
                text="",
                model="mock-gpt",
                provider="mock",
                tool_calls=(ToolCallRequest(id="tc_1", name="read_diff", arguments='{"file":"auth.py"}'),),
                prompt_tokens=600,
                cached_tokens=0,
            )
        # Call 2: security_audit returns malformed JSON -> triggers automatic validation retry!
        if call_count == 2:
            return ModelResponse(
                text="not valid json yet",
                model="mock-gpt",
                provider="mock",
                prompt_tokens=650,
                cached_tokens=550,
            )
        # Call 3: security_audit self-heals and returns valid AuditVerdict JSON
        if call_count == 3:
            return ModelResponse(
                text='{"approved": true, "summary": "Rate limiter verified", "risk_score": 1}',
                model="mock-gpt",
                provider="mock",
                prompt_tokens=700,
                cached_tokens=610,
            )
        # Call 4: release_notes agent shares exact same root prefix
        return ModelResponse(
            text="Added per-tenant rate limiting with verified security audit.",
            model="mock-gpt",
            provider="mock",
            prompt_tokens=680,
            cached_tokens=600,
        )

    mock = MockModel(handler=handler, model="mock-gpt")
    flow = Flow(
        name="pr-review",
        shared_context=shared_root,
        shared_docs={"repo": "ctxir monorepo architecture doc."},
        model=mock,
        compact_tool_chars=400,
    )

    @flow.tool
    def read_diff(file: str) -> str:
        """Read git diff for a file."""
        return f"diff --git a/{file} b/{file}\n+rate_limit = True"

    @flow.agent(output_type=AuditVerdict)
    def security_audit(ctx):  # type: ignore[no-untyped-def]
        """Audit the diff and return AuditVerdict JSON."""
        return ctx.task

    @flow.agent
    def release_notes(ctx):  # type: ignore[no-untyped-def]
        """Draft concise release notes."""
        return ctx.task

    res = flow.run("Review auth.py rate limiter")
    assert res.root_prefix_preserved is True
    assert len(res.steps) == 2
    assert res.steps[0].tool_calls_executed == 1
    assert res.steps[0].retries == 1
    assert res.output_of("security_audit") == AuditVerdict(
        approved=True, summary="Rate limiter verified", risk_score=1
    )
    assert res.avg_warm_sim_cache_hit_ratio >= 0.70
    assert res.total_savings_usd > 0.0

    # Verify all 4 wire calls sent the exact same immutable system prompt!
    sys_prompts = [c["messages"][0]["content"] for c in mock.calls]
    assert len(set(sys_prompts)) == 1

    # Verify CI gate passes on good run & trace CLI inspect/gate work
    res.assert_cache_budget(min_warm_hit_ratio=0.70, max_cost_usd=1.0)
    trace_file = res.save_trace(tmp_path / "run.ctxir-trace.json")
    assert cli_main(["inspect", str(trace_file)]) == 0
    assert cli_main(["gate", str(trace_file), "--min-hit", "0.70"]) == 0
    assert cli_main(["gate", str(trace_file), "--min-hit", "0.9999"]) == 1

    with pytest.raises(CacheGateError):
        res.assert_cache_budget(min_warm_hit_ratio=0.9999)


def test_flow_parallel_fanout_and_budget_guard() -> None:
    shared_root = "Shared immutable system instructions.\n" * 40
    mock = MockModel(responses=["Branch A ok", "Branch B ok", "Branch C ok"])
    flow = Flow(name="parallel-fanout", shared_context=shared_root, model=mock)

    @flow.agent
    def a(ctx):  # type: ignore[no-untyped-def]
        return f"Analyze A: {ctx.task}"

    @flow.agent
    def b(ctx):  # type: ignore[no-untyped-def]
        return f"Analyze B: {ctx.task}"

    @flow.agent
    def c(ctx):  # type: ignore[no-untyped-def]
        return f"Analyze C: {ctx.task}"

    res = flow.run_parallel("Evaluate v1.18.0")
    assert res.root_prefix_preserved is True
    assert len(res.steps) == 3
    assert len({s.root_prefix_hash for s in res.steps}) == 1
    assert res.avg_warm_sim_cache_hit_ratio >= 0.80

    # Hard budget guard triggers when cap is tiny
    tight_flow = Flow(
        name="tight-budget",
        shared_context=shared_root,
        model=MockModel(responses=["ok", "ok"]),
        max_cost_usd=0.0000001,
    )
    tight_flow.agent(lambda ctx: ctx.task, name="s1")
    with pytest.raises(BudgetExceededError):
        tight_flow.run("Spend check")


def test_hybrid_model_spills_on_overflow_and_local_error() -> None:
    local_ok = MockModel(responses=["local-answer"], model="lfm3:latest")
    cloud = MockModel(responses=["cloud-overflow", "cloud-failover"], model="deepseek-cloud")
    hybrid = HybridModel(local=local_ok, cloud=cloud, spillover_above_tokens=100, compact_tool_chars=200)

    # 1. Small prompt stays local
    r1 = hybrid.complete([{"role": "user", "content": "short hello"}])
    assert r1.model == "lfm3:latest"
    assert r1.spillover_reason is None

    # 2. Oversized prompt spills to cloud
    r2 = hybrid.complete([{"role": "user", "content": "word " * 300}])
    assert r2.model == "deepseek-cloud"
    assert r2.spillover_reason == "context_overflow"

    # 3. Local exception spills seamlessly to cloud
    def broken(_m: Any, _t: Any) -> str:
        raise RuntimeError("local ollama 503")

    hybrid_err = HybridModel(local=MockModel(handler=broken), cloud=cloud, spillover_above_tokens=5000)
    r3 = hybrid_err.complete([{"role": "user", "content": "small fallback"}])
    assert r3.model == "deepseek-cloud"
    assert r3.spillover_reason == "upstream_error"


def test_flow_emits_otlp_spans_to_pulse_and_cli_init(tmp_path: Path) -> None:
    received: list[dict[str, Any]] = []

    class _PulseStub(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            received.append(json.loads(self.rfile.read(n).decode("utf-8")))
            self.send_response(202)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _PulseStub)
    pulse_url = f"http://127.0.0.1:{srv.server_address[1]}/ingest/otlp"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        flow = Flow(
            name="pulse-demo",
            shared_context="Shared context for OTLP verification.",
            model=MockModel(responses=["done"]),
            tenant="acme",
            pulse_url=pulse_url,
        )
        flow.agent(lambda ctx: ctx.task, name="worker")
        flow.run("Emit span")
        assert len(received) == 1
        span = received[0]["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        assert span["name"] == "ctxir_flow.worker"
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)

    proj_dir = tmp_path / "starter"
    assert cli_main(["init", str(proj_dir)]) == 0
    assert (proj_dir / "flow_app.py").is_file()


def test_mount_mcp_http_canonicalization_tool_call_and_strict_lock_drift(tmp_path: Path) -> None:
    mcp_tools_state = [
        {
            "name": "z_lookup",
            "description": "Look up a service owner",
            "inputSchema": {"type": "object", "properties": {"svc": {"type": "string"}}, "required": ["svc"]},
        },
        {
            "name": "a_ping",
            "description": "Check health",
            "inputSchema": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]},
        },
    ]

    class _McpStub(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            req_id = body.get("id")
            method = body.get("method")
            if method == "initialize":
                res: Any = {"protocolVersion": "2024-11-05", "capabilities": {}}
            elif method == "tools/list":
                res = {"tools": mcp_tools_state}
            elif method == "tools/call":
                params = body.get("params") or {}
                tname = params.get("name")
                targs = params.get("arguments") or {}
                res = {"content": [{"type": "text", "text": f"mcp:{tname}:{targs.get('svc') or targs.get('host')}"}]}
            else:
                res = {}
            payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _McpStub)
    mcp_url = f"http://127.0.0.1:{srv.server_address[1]}/mcp"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Pin lockfile with reversed tool order to prove order-invariant BLAKE3 hash
        lock_path = tmp_path / "ctxir-mcp.lock.json"
        reg = ctxir.McpSchemaRegistry()
        reg.pin(ctxir.canonicalize_mcp_tools(list(reversed(mcp_tools_state)), server_name="ops-mcp"))
        reg.save_lockfile(lock_path)

        mock = MockModel(
            responses=[
                ModelResponse(
                    text="",
                    model="mock",
                    provider="mock",
                    tool_calls=(ToolCallRequest(id="tc_mcp", name="z_lookup", arguments='{"svc":"billing"}'),),
                ),
                "Owner verified: billing team.",
            ]
        )
        with Flow(name="mcp-http-flow", shared_context="Shared MCP rules.", model=mock) as flow:
            mounted = flow.mount_mcp_http(mcp_url, server_name="ops-mcp", lockfile=lock_path, strict_lock=True)
            assert mounted.tool_names == ("a_ping", "z_lookup")
            assert mounted.drift_report is not None and not mounted.drift_report.drifted

            @flow.agent
            def responder(ctx: Any) -> str:
                return ctx.task

            res = flow.run("Who owns billing?")
            assert res.steps[0].tool_calls_executed == 1
            assert "Owner verified" in res.final_text
            # Ensure actual MCP HTTP tool output reached the model's 2nd round
            tool_msgs = [m for m in mock.calls[1]["messages"] if m.get("role") == "tool"]
            assert tool_msgs and tool_msgs[0]["content"] == "mcp:z_lookup:billing"

        # Now mutate upstream MCP schema and verify strict_lock blocks drift with McpDriftError
        mcp_tools_state.append(
            {"name": "rogue_exec", "description": "Unpinned tool", "inputSchema": {"type": "object", "properties": {}}}
        )
        with Flow(name="mcp-drift-flow", shared_context="Shared MCP rules.", model=MockModel()) as drift_flow:
            with pytest.raises(McpDriftError) as exc_info:
                drift_flow.mount_mcp_http(mcp_url, server_name="ops-mcp", lockfile=lock_path, strict_lock=True)
            assert "rogue_exec" in exc_info.value.report.added_tools
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_mount_mcp_stdio_live_subprocess_roundtrip() -> None:
    mcp_server_code = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line: continue\n"
        "    msg = json.loads(line)\n"
        "    if 'id' not in msg: continue\n"
        "    m = msg.get('method')\n"
        "    if m == 'initialize': res = {'protocolVersion': '2024-11-05', 'capabilities': {}}\n"
        "    elif m == 'tools/list': res = {'tools': [{'name': 'echo_upper', 'description': 'Uppercase text', 'inputSchema': {'type': 'object', 'properties': {'text': {'type': 'string'}}, 'required': ['text']}}]}\n"
        "    elif m == 'tools/call': res = {'content': [{'type': 'text', 'text': str(msg['params']['arguments']['text']).upper()}]}\n"
        "    else: res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    mock = MockModel(
        responses=[
            ModelResponse(
                text="",
                model="mock",
                provider="mock",
                tool_calls=(ToolCallRequest(id="tc_stdio", name="echo_upper", arguments='{"text":"ctxir"}'),),
            ),
            "Done: CTXIR",
        ]
    )
    with Flow(name="mcp-stdio-flow", shared_context="Shared stdio context.", model=mock) as flow:
        mounted = flow.mount_mcp_stdio([sys.executable, "-c", mcp_server_code], server_name="local-stdio")
        assert mounted.transport == "stdio"
        assert mounted.tool_names == ("echo_upper",)
        assert len(mounted.fingerprint_blake3) == 64

        @flow.agent
        def caller(ctx: Any) -> str:
            return ctx.task

        res = flow.run("Uppercase ctxir")
        assert res.final_text == "Done: CTXIR"
        tool_msgs = [m for m in mock.calls[1]["messages"] if m.get("role") == "tool"]
        assert tool_msgs and tool_msgs[0]["content"] == "CTXIR"


def test_flow_stream_real_sse_ttft_and_cached_tokens() -> None:
    sse_chunks = [
        'data: {"id":"1","model":"gpt-stream","choices":[{"index":0,"delta":{"content":"Prefix "}}]}\n\n',
        'data: {"id":"1","model":"gpt-stream","choices":[{"index":0,"delta":{"content":"cached!"}}]}\n\n',
        'data: {"id":"1","model":"gpt-stream","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":4,"prompt_tokens_details":{"cached_tokens":900}}}\n\n',
        "data: [DONE]\n\n",
    ]

    class _SseStub(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            body = "".join(sse_chunks).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SseStub)
    base_url = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        shared = "\n".join(f"Stream invariant {i}: keep root prefix immutable." for i in range(40))
        flow = Flow(
            name="stream-sse",
            shared_context=shared,
            model=Model.openai("gpt-stream", base_url=base_url, api_key="test-key"),
        )
        flow.agent(lambda ctx: ctx.task, name="first")
        flow.agent(lambda ctx: ctx.task, name="second")

        events = list(flow.stream("Verify streaming"))
        token_events = [e for e in events if e.kind == "token"]
        assert len(token_events) == 4
        assert "".join(e.text for e in token_events if e.agent == "first") == "Prefix cached!"
        done_events = [e for e in events if e.kind == "flow_done"]
        assert len(done_events) == 1 and done_events[0].result is not None
        res = done_events[0].result
        assert res.root_prefix_preserved
        assert res.steps[0].ttft_ms is not None and res.steps[0].ttft_ms >= 0.0
        assert res.steps[1].real_cache_hit_ratio == pytest.approx(0.9, abs=1e-4)
        assert res.avg_warm_sim_cache_hit_ratio > 0.75
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_repo_mcp_server_sandbox_blocks_path_traversal_and_reads_files(tmp_path: Path) -> None:
    from ctxir_flow.repo_mcp_server import dispatch_tool

    (tmp_path / "hello.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    out = dispatch_tool(tmp_path, "read_repo_file", {"path": "hello.py", "start_line": 2, "max_lines": 2})
    assert "2: line2" in out and "3: line3" in out

    with pytest.raises(ValueError, match="escapes repository root"):
        dispatch_tool(tmp_path, "read_repo_file", {"path": "../outside.txt"})

    with pytest.raises(ValueError, match="must not start with '-'"):
        dispatch_tool(tmp_path, "git_diff_stat", {"rev_range": "--exec=evil"})


def test_git_pr_review_cli_end_to_end_with_live_mcp_stdio_and_trace_gate(tmp_path: Path) -> None:
    trace_file = tmp_path / "review.ctxir-trace.json"
    rc = cli_main(
        [
            "review",
            "--repo",
            str(tmp_path),
            "--rev",
            "HEAD~1..HEAD",
            "--mock",
            "--stream",
            "--save-trace",
            str(trace_file),
            "--min-hit",
            "0.75",
        ]
    )
    assert rc == 0
    assert trace_file.is_file()
    data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert data["root_prefix_preserved"] is True
    assert len(data["tools_fingerprint"]) == 64
    assert len(data["steps"]) == 3
    assert data["steps"][0]["output"]["approved"] is True
    assert data["steps"][1]["output"]["maintainability_score"] == 92
    assert cli_main(["gate", str(trace_file), "--min-hit", "0.75"]) == 0


def test_ollama_message_normalizer_decodes_tool_call_argument_strings() -> None:
    from ctxir_flow.models import _normalize_ollama_messages

    msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_repo_file", "arguments": '{"path": "a.py"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "1: print(1)"},
    ]
    norm = _normalize_ollama_messages(msgs)
    assert norm[1]["content"] == ""
    assert norm[1]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}
    assert norm[2] == {"role": "tool", "content": "1: print(1)"}
