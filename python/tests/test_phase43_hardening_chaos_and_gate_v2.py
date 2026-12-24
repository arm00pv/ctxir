"""Phase 43 tests: ctxir-gate v2 (multi-suite/custom pricing/JUnit XML), adversarial fuzzing, and 24-thread chaos tests."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ctxir import (
    BpeTokenizer,
    ContextFrame,
    ContextMiddleware,
    CtxirProxyServer,
    CtxirPulseServer,
    GateThresholds,
    PrefixFlow,
    ProxyConfig,
    PulseConfig,
    ToolDef,
    discover_gate_suite_dir,
    evaluate_gate,
    evaluate_gate_suite,
    heal_proxy_payload,
    load_gate_frames,
    load_gate_suite_config,
    messages_to_frame,
)


def _write_trace(path: Path, *, volatile: bool, prefix_word: str = "policy") -> None:
    sys_base = (
        f"Enterprise {prefix_word} instructions enforcing deterministic KV-cache reuse across turns. "
    ) * 60
    rows = []
    hist: list[dict[str, str]] = []
    for i in range(4):
        s = f"{sys_base}\nrequest_id: req-{i}" if volatile else sys_base
        hist = [*hist, {"role": "user", "content": f"Turn {i} query"}]
        rows.append({"messages": [{"role": "system", "content": s}, *hist]})
        hist = [*hist, {"role": "assistant", "content": f"Turn {i} answer"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_ctxir_gate_v2_multi_suite_config_dir_custom_pricing_and_junit_xml(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    good_trace = traces_dir / "agent_good.jsonl"
    bad_trace = traces_dir / "agent_broken.jsonl"
    _write_trace(good_trace, volatile=False, prefix_word="good")
    _write_trace(bad_trace, volatile=True, prefix_word="bad")

    # 1. Custom per-model pricing check ($15/M uncached, $1.50/M cached)
    good_frames = load_gate_frames(good_trace, auto_heal=False)
    custom_rep = evaluate_gate(
        good_frames,
        input_per_million_usd=15.0,
        cached_input_per_million_usd=1.5,
        min_cache_tokens=16,
        thresholds=GateThresholds(min_hit_ratio=0.5, max_lint_errors=0),
    )
    assert custom_rep.passed is True
    assert custom_rep.pricing_profile.startswith("custom($15.00/$1.50/M)")
    assert custom_rep.candidate.saved_usd > 0.0
    xml_single = ET.fromstring(custom_rep.to_junit_xml(case_name="good"))
    assert xml_single.attrib["failures"] == "0"

    # 2. Directory auto-discovery
    discovered = discover_gate_suite_dir(traces_dir, pricing="anthropic", min_hit_ratio=0.5)
    assert len(discovered) == 2
    dir_rep = evaluate_gate_suite(discovered)
    assert dir_rep.passed is False
    assert dir_rep.passed_cases == 1 and dir_rep.failed_cases == 1
    assert "ctxir-gate-suite-report" in dir_rep.to_markdown()

    # 3. ctxir-gate.json config file + CLI --suite-config + --junit-out
    cfg_path = tmp_path / "ctxir-gate.json"
    cfg_path.write_text(
        json.dumps(
            {
                "defaults": {"pricing": "anthropic", "min_hit_ratio": 0.5, "max_lint_errors": 0},
                "suites": [
                    {
                        "name": "good-custom-frontier",
                        "candidate": "traces/agent_good.jsonl",
                        "input_per_million_usd": 15.0,
                        "cached_input_per_million_usd": 1.5,
                    },
                    {
                        "name": "broken-regression",
                        "candidate": "traces/agent_broken.jsonl",
                        "baseline": "traces/agent_good.jsonl",
                        "max_cost_increase_pct": 10.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_gate_suite_config(cfg_path)
    assert len(loaded) == 2

    junit_out = tmp_path / "junit.xml"
    md_out = tmp_path / "suite.md"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ctxir",
            "gate",
            "--suite-config",
            str(cfg_path),
            "--junit-out",
            str(junit_out),
            "--markdown-out",
            str(md_out),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    parsed = json.loads(proc.stdout)
    assert parsed["passed"] is False
    assert parsed["passed_cases"] == 1 and parsed["failed_cases"] == 1
    root_xml = ET.fromstring(junit_out.read_text(encoding="utf-8"))
    assert root_xml.attrib["tests"] == "2" and root_xml.attrib["failures"] == "1"
    assert md_out.exists() and "**FAIL**" in md_out.read_text(encoding="utf-8")


def test_adversarial_fuzz_ir_tokenizer_healer_and_flow_determinism() -> None:
    rng = random.Random(20261224)
    alphabet = [
        "hello",
        "世界",
        "🚀🔥",
        "العربية",
        '{"k":"v"}',
        "\n\t",
        "request_id: req-9999",
        "timestamp: 2026-12-24T12:34:56Z",
        "null\x00byte",
        "a" * 512,
    ]
    bpe = BpeTokenizer.from_ranks("fuzz_bpe", {bytes([b]): b for b in range(256)})
    mw = ContextMiddleware("openai", "gpt-4o")
    heal_cfg = ProxyConfig(upstream_base_url="http://127.0.0.1:11434")

    for trial in range(60):
        chunks = [rng.choice(alphabet) for _ in range(rng.randint(1, 14))]
        sys_txt = "\n".join(chunks)

        # Build two identical tool sets with shuffled tool order AND shuffled schema key order
        schema_a = {
            "type": "object",
            "properties": {
                "zeta": {"type": "string", "description": chunks[0]},
                "alpha": {"type": "integer", "nested": {"b": 2, "a": 1}},
            },
            "required": ["alpha"],
        }
        schema_b = {
            "required": ["alpha"],
            "properties": {
                "alpha": {"nested": {"a": 1, "b": 2}, "type": "integer"},
                "zeta": {"description": chunks[0], "type": "string"},
            },
            "type": "object",
        }
        tools_order_1 = [
            {"type": "function", "function": {"name": "t_beta", "description": "b", "parameters": schema_a}},
            {"type": "function", "function": {"name": "t_alpha", "description": "a", "parameters": schema_b}},
        ]
        tools_order_2 = [
            {"type": "function", "function": {"name": "t_alpha", "description": "a", "parameters": schema_a}},
            {"type": "function", "function": {"name": "t_beta", "description": "b", "parameters": schema_b}},
        ]

        f1, _ = messages_to_frame(
            [{"role": "system", "content": sys_txt}, {"role": "user", "content": f"q-{trial}"}],
            tools=tools_order_1,
            extract_volatile_ephemerals=True,
        )
        f2, _ = messages_to_frame(
            [{"role": "system", "content": sys_txt}, {"role": "user", "content": f"q-{trial}"}],
            tools=tools_order_2,
            extract_volatile_ephemerals=True,
        )
        # Canonicalization invariant: shuffled tools & JSON schema keys MUST yield identical prefix hash!
        assert f1.stable_prefix_hash() == f2.stable_prefix_hash()
        assert bpe.count_text(sys_txt) == len(sys_txt.encode("utf-8"))

        # Proxy healer must never crash on adversarial OpenAI payloads
        healed = heal_proxy_payload(
            "/v1/chat/completions",
            {"model": "gpt-4o", "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": "ok"}]},
            mw,
            heal_cfg,
        )
        assert healed is not None
        assert isinstance(healed[0], dict) and healed[2].frame.stable_prefix_hash()

    # PrefixFlow determinism check on large root frame
    root = ContextFrame().with_pinned_prefix("p", "Stable policy. " * 20).with_tool_set(
        "t", [ToolDef("ping", "ping", {"type": "object", "properties": {}})]
    )
    flow = PrefixFlow(root, pricing="vllm")
    flow.agent("echo", role_prompt="Echo", next_agent=None)(lambda _f, st: st.user_input)
    res = flow.run("echo", "hello 🚀")
    assert res.all_root_prefixes_preserved is True


def test_24_thread_concurrency_chaos_proxy_and_pulse_sqlite_wal(tmp_path: Path) -> None:
    policy_path = tmp_path / "chaos_policy.json"
    audit_path = tmp_path / "chaos_audit.jsonl"
    pulse_db = str(tmp_path / "chaos_pulse.sqlite3")
    cap_usd = 0.010

    policy_path.write_text(
        json.dumps(
            {
                "model_pricing": {
                    "chaos-model": {
                        "input_per_million_usd": 10.0,
                        "cached_input_per_million_usd": 10.0,
                    }
                },
                "tenants": {"chaos-tenant": {"daily_budget_usd": cap_usd}},
            }
        ),
        encoding="utf-8",
    )

    class _FastUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            body = json.dumps(
                {
                    "id": "chatcmpl-chaos",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 4},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FastUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    try:
        with CtxirPulseServer(
            PulseConfig(host="127.0.0.1", port=0, db_path=pulse_db, admin_api_key="p-key")
        ) as pulse:
            with CtxirProxyServer(
                ProxyConfig(
                    upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                    host="127.0.0.1",
                    port=0,
                    proxy_api_key="edge-key",
                    policy_file=str(policy_path),
                    audit_log_path=str(audit_path),
                    otlp_endpoint=f"{pulse.base_url}/ingest/otlp",
                )
            ) as proxy:

                def _llm_worker(i: int) -> int:
                    req = urllib.request.Request(
                        f"{proxy.base_url}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "chaos-model",
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": f"unique-chaos-{i} " + ("TOP_SECRET_PII " * 55),
                                    }
                                ],
                            }
                        ).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "X-Ctxir-Api-Key": "edge-key",
                            "X-Ctxir-Tenant": "chaos-tenant",
                        },
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            return int(resp.status)
                    except urllib.error.HTTPError as exc:
                        return int(exc.code)

                def _reload_worker(_i: int) -> int:
                    req = urllib.request.Request(
                        f"{proxy.base_url}/admin/policy/reload",
                        data=b"{}",
                        headers={"Content-Type": "application/json", "X-Ctxir-Api-Key": "edge-key"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return int(resp.status)

                def _pulse_ingest_worker(i: int) -> int:
                    req = urllib.request.Request(
                        f"{pulse.base_url}/ingest/audit",
                        data=json.dumps(
                            {
                                "tenant": f"tenant-{i % 3}",
                                "model": "chaos-model",
                                "input_tokens": 500,
                                "hit_ratio": 0.8,
                                "est_cost_usd": 0.001,
                                "est_savings_usd": 0.004,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Ctxir-Api-Key": "p-key"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=10) as resp:
                        return int(resp.status)

                with ThreadPoolExecutor(max_workers=24) as pool:
                    llm_futs = [pool.submit(_llm_worker, i) for i in range(16)]
                    rel_futs = [pool.submit(_reload_worker, i) for i in range(4)]
                    pul_futs = [pool.submit(_pulse_ingest_worker, i) for i in range(8)]
                    llm_codes = [f.result() for f in llm_futs]
                    rel_codes = [f.result() for f in rel_futs]
                    pul_codes = [f.result() for f in pul_futs]

                assert all(c in (200, 429) for c in llm_codes)
                assert 200 in llm_codes and 429 in llm_codes
                assert all(c == 200 for c in rel_codes)
                assert all(c == 202 for c in pul_codes)

                # Atomic USD budget invariant under 16 concurrent threads
                t_req = urllib.request.Request(
                    f"{proxy.base_url}/admin/tenants",
                    headers={"X-Ctxir-Api-Key": "edge-key"},
                )
                with urllib.request.urlopen(t_req, timeout=5) as resp:
                    t_data = json.loads(resp.read().decode("utf-8"))
                entry = next(t for t in t_data["tenants"] if t["tenant"] == "chaos-tenant")
                assert entry["estimated_cost_usd_today"] <= cap_usd + 1e-9

                # Pulse SQLite WAL recorded all 8 direct audit pushes cleanly with zero lock errors
                s_req = urllib.request.Request(
                    f"{pulse.base_url}/api/summary",
                    headers={"X-Ctxir-Api-Key": "p-key"},
                )
                with urllib.request.urlopen(s_req, timeout=5) as resp:
                    p_sum = json.loads(resp.read().decode("utf-8"))
                assert p_sum["total_events"] >= 8

        audit_text = audit_path.read_text(encoding="utf-8")
        assert "TOP_SECRET_PII" not in audit_text
        assert "edge-key" not in audit_text
    finally:
        upstream.shutdown()
        upstream.server_close()
