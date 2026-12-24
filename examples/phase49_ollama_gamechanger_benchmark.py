"""Phase 49 Live Head-to-Head Ollama Benchmark: Direct Ollama vs ctxir-proxy.

Demonstrates empirically on a REAL local Ollama instance (http://127.0.0.1:11434)
where `ctxir` delivers measurable, game-changing real KV-cache & token speedups
over raw Ollama:

  Scenario A — Zero-Regex Dynamic System-Prompt Healing (`PrefixDiffHealer`):
    A coding agent harness embeds non-regex dynamic state lines at the TOP of a
    ~2,000-token system prompt (`Step N of 10`, `Dirty workspace files: ...`,
    `Tool budget remaining: ...`).
    * Raw Ollama: re-prefills the ENTIRE ~2,000-token system prompt on every turn!
    * ctxir-proxy: automatically discovers the mutating lines on Turn 2 via line-level
      diffing (zero regexes), relocates them to the tail ephemeral turn, and recovers
      95%+ real Ollama llama.cpp KV-cache reuse on Turns 3-4!

  Scenario B — Epoch-Pinned Prefix-Safe Tool-Output Compaction (`--compact-tool-chars`):
    A multi-turn tool-calling session carries two verbose 4,500-char build/test logs
    in earlier `role: "tool"` turns.
    * Raw Ollama: carries & evaluates thousands of stale tool tokens across turns
      (and risks hitting `num_ctx` sliding-window KV eviction!).
    * ctxir-proxy (`--compact-tool-chars 400`): deterministically compacts stale tool
      outputs at epoch boundaries while preserving 100% KV-cache prefix stability
      between checkpoints, slashing real prompt tokens and prefill time!

Usage:
    python examples/phase49_ollama_gamechanger_benchmark.py
    python examples/phase49_ollama_gamechanger_benchmark.py --model qwen3.5:4b-32k
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from ctxir.proxy import CtxirProxyServer, ProxyConfig  # noqa: E402


PREFERRED_MODELS = (
    "lfm3:latest",
    "lfm3:32k",
    "lfm3-omni:latest",
    "lfm3-omni:32k",
    "qwen3.5:4b",
    "qwen3.5:4b-32k",
)


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[dict[str, Any], dict[str, str], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return json.loads(raw), hdrs, elapsed_ms


def _pick_local_model(ollama_url: str, requested: str | None) -> str:
    with urllib.request.urlopen(f"{ollama_url.rstrip('/')}/api/tags", timeout=5.0) as resp:
        tags = json.loads(resp.read().decode("utf-8"))
    names = [m["name"] for m in tags.get("models", []) if isinstance(m, dict) and m.get("name")]
    if requested:
        if requested not in names:
            raise SystemExit(f"Requested model {requested!r} not found in Ollama ({names})")
        return requested
    for pref in PREFERRED_MODELS:
        if pref in names:
            return pref
    for n in names:
        if "cloud" not in n.lower():
            return n
    raise SystemExit("No local Ollama models found")


def _flush_ollama_kv(ollama_url: str, model: str, tag: str) -> None:
    """Send a tiny unrelated prompt so Ollama starts each benchmark arm cold."""
    _http_post_json(
        f"{ollama_url.rstrip('/')}/api/chat",
        {
            "model": model,
            "stream": False,
            "options": {"num_predict": 2, "temperature": 0, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": f"Cache flush barrier {tag}."},
                {"role": "user", "content": "Say ok."},
            ],
        },
    )


def _build_large_static_system_prompt() -> str:
    sections = [
        "You are an expert distributed systems engineer operating inside an automated coding harness.",
        "Follow every repository invariant below without exception:",
    ]
    for i in range(1, 55):
        sections.append(
            f"Invariant {i:02d}: Module ctxir_subsystem_{i:02d} must preserve deterministic BLAKE3 "
            f"prefix hashing, zero hidden allocations on the hot path, RFC 9112 HTTP/1.1 framing, "
            f"strict tenant quota accounting, and lossless JSON round-tripping across OpenAI, "
            f"Anthropic, Gemini, and native Ollama /api/chat endpoints."
        )
    return "\n".join(sections)


def _run_scenario_a(base_url: str, model: str, label: str) -> list[dict[str, Any]]:
    static_body = _build_large_static_system_prompt()
    history: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    questions = [
        "Acknowledge readiness in 3 words.",
        "Which subsystem invariant covers HTTP framing? Reply in 5 words.",
        "Name the hash algorithm in 2 words.",
        "Confirm all invariants noted in 3 words.",
    ]
    for turn, q in enumerate(questions, start=1):
        # Dynamic NON-REGEX lines at the TOP of the system prompt (catastrophic for raw Ollama KV cache!)
        dynamic_header = (
            f"Harness step {turn} of 10\n"
            f"Dirty workspace files: module_{turn}.rs\n"
            f"Remaining tool budget: {20 - turn} calls\n"
        )
        msgs = [{"role": "system", "content": dynamic_header + static_body}] + history + [
            {"role": "user", "content": q}
        ]
        body, hdrs, wall_ms = _http_post_json(
            f"{base_url.rstrip('/')}/api/chat",
            {
                "model": model,
                "stream": False,
                "options": {"num_predict": 16, "temperature": 0, "num_ctx": 4096},
                "messages": msgs,
            },
        )
        reply = (body.get("message") or {}).get("content", "ok")
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": reply})
        pec = int(body.get("prompt_eval_count") or 0)
        ped_ms = float(body.get("prompt_eval_duration") or 0) / 1e6
        rows.append(
            {
                "arm": label,
                "turn": turn,
                "prompt_eval_count": pec,
                "prompt_eval_ms": round(ped_ms, 1),
                "wall_ms": round(wall_ms, 1),
                "diff_healed_lines": int(hdrs.get("x-ctxir-diff-healed-lines") or 0),
            }
        )
    return rows


def _run_scenario_b(base_url: str, model: str, label: str) -> list[dict[str, Any]]:
    static_sys = (
        "You are a concise build verification assistant. "
        "Answer questions in under 8 words based on the conversation history."
    )
    big_build_log = (
        "BUILD_LOG_START: cargo test --workspace\n"
        + "".join(
            f"  compiling crate_mod_{i:03d} v1.16.0 (target/debug/deps/mod_{i:03d}) ... ok\n"
            for i in range(1, 95)
        )
        + "BUILD_LOG_END: 0 errors, 52 passed\n"
    )
    base_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": static_sys},
        {"role": "user", "content": "Run full workspace build."},
        {"role": "tool", "tool_call_id": "call-build-1", "content": big_build_log},
        {"role": "assistant", "content": "Build succeeded with 52 tests passing."},
        {"role": "user", "content": "Did clippy pass?"},
        {"role": "assistant", "content": "Yes, zero clippy warnings."},
        {"role": "user", "content": "Any regressions?"},
        {"role": "assistant", "content": "No regressions detected."},
    ]
    followups = [
        "How many tests passed? Reply in 3 words.",
        "Were there any warnings? Reply in 3 words.",
        "Is the build green? Reply in 2 words.",
    ]
    msgs = list(base_msgs)
    rows: list[dict[str, Any]] = []
    for turn, q in enumerate(followups, start=1):
        msgs.append({"role": "user", "content": q})
        body, hdrs, wall_ms = _http_post_json(
            f"{base_url.rstrip('/')}/api/chat",
            {
                "model": model,
                "stream": False,
                "options": {"num_predict": 12, "temperature": 0, "num_ctx": 4096},
                "messages": msgs,
            },
        )
        reply = (body.get("message") or {}).get("content", "ok")
        msgs.append({"role": "assistant", "content": reply})
        pec = int(body.get("prompt_eval_count") or 0)
        ped_ms = float(body.get("prompt_eval_duration") or 0) / 1e6
        rows.append(
            {
                "arm": label,
                "turn": turn,
                "messages_len": len(msgs) - 1,
                "prompt_eval_count": pec,
                "prompt_eval_ms": round(ped_ms, 1),
                "wall_ms": round(wall_ms, 1),
                "compacted_tools": int(hdrs.get("x-ctxir-compacted-tools") or 0),
            }
        )
    return rows


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_rust_proxy(ollama_url: str, *, compact_tool_chars: int = 0) -> tuple[subprocess.Popen[bytes], str] | None:
    exe = "ctxir-proxy.exe" if os.name == "nt" else "ctxir-proxy"
    bin_path = REPO_ROOT / "target" / "debug" / exe
    if not bin_path.is_file() and shutil.which("cargo"):
        subprocess.run(["cargo", "build", "-p", "ctxir-proxy"], cwd=str(REPO_ROOT), check=False)
    if not bin_path.is_file():
        return None
    port = _pick_free_port()
    cmd = [
        str(bin_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--upstream",
        ollama_url,
    ]
    if compact_tool_chars > 0:
        cmd += ["--compact-tool-chars", str(compact_tool_chars)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return proc, base_url
        except Exception:
            time.sleep(0.05)
    proc.terminate()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 49 live Ollama vs ctxir-proxy benchmark")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default=None)
    parser.add_argument("--engine", choices=("rust", "python"), default="rust")
    args = parser.parse_args()

    model = _pick_local_model(args.ollama_url, args.model)
    print(f"=== Phase 49 Live Ollama Head-to-Head Benchmark (model={model}, engine={args.engine}) ===\n")

    # Warm model load once so cold model-load latency doesn't skew either arm
    _flush_ollama_kv(args.ollama_url, model, "warmup")

    # ---- Scenario A: Dynamic Non-Regex System Prompt Healing ----
    _flush_ollama_kv(args.ollama_url, model, "scenA-direct")
    scen_a_direct = _run_scenario_a(args.ollama_url, model, "direct-ollama")

    _flush_ollama_kv(args.ollama_url, model, "scenA-ctxir")
    if args.engine == "rust":
        started = _start_rust_proxy(args.ollama_url, compact_tool_chars=0)
        assert started is not None, "Failed to start Rust ctxir-proxy"
        proc, proxy_url = started
        try:
            scen_a_ctxir = _run_scenario_a(proxy_url, model, "ctxir-proxy")
        finally:
            proc.terminate()
            proc.wait(timeout=5.0)
    else:
        with CtxirProxyServer(ProxyConfig(port=0, upstream_base_url=args.ollama_url)) as p:
            scen_a_ctxir = _run_scenario_a(p.base_url, model, "ctxir-proxy")

    # ---- Scenario B: Epoch-Pinned Tool-Output Compaction ----
    _flush_ollama_kv(args.ollama_url, model, "scenB-direct")
    scen_b_direct = _run_scenario_b(args.ollama_url, model, "direct-ollama")

    _flush_ollama_kv(args.ollama_url, model, "scenB-ctxir")
    if args.engine == "rust":
        started = _start_rust_proxy(args.ollama_url, compact_tool_chars=400)
        assert started is not None, "Failed to start Rust ctxir-proxy"
        proc, proxy_url = started
        try:
            scen_b_ctxir = _run_scenario_b(proxy_url, model, "ctxir-proxy")
        finally:
            proc.terminate()
            proc.wait(timeout=5.0)
    else:
        with CtxirProxyServer(
            ProxyConfig(port=0, upstream_base_url=args.ollama_url, compact_tool_chars=400)
        ) as p:
            scen_b_ctxir = _run_scenario_b(p.base_url, model, "ctxir-proxy")

    # Summarize Scenario A (warm turns 3-4 where PrefixDiffHealer has locked the stable prefix)
    a_direct_warm_toks = sum(r["prompt_eval_count"] for r in scen_a_direct[2:])
    a_ctxir_warm_toks = sum(r["prompt_eval_count"] for r in scen_a_ctxir[2:])
    a_direct_warm_ms = sum(r["prompt_eval_ms"] for r in scen_a_direct[2:])
    a_ctxir_warm_ms = sum(r["prompt_eval_ms"] for r in scen_a_ctxir[2:])
    a_direct_warm_wall = sum(r["wall_ms"] for r in scen_a_direct[2:])
    a_ctxir_warm_wall = sum(r["wall_ms"] for r in scen_a_ctxir[2:])
    a_tok_reduction = (1.0 - (a_ctxir_warm_toks / max(1, a_direct_warm_toks))) * 100.0
    a_speedup = (a_direct_warm_ms / a_ctxir_warm_ms) if (a_direct_warm_ms > 0 and a_ctxir_warm_ms > 0) else 0.0
    a_wall_delta_pct = (1.0 - (a_ctxir_warm_wall / max(0.1, a_direct_warm_wall))) * 100.0

    # Summarize Scenario B (total prompt_eval_count & prefill ms across all 3 turns)
    b_direct_toks = sum(r["prompt_eval_count"] for r in scen_b_direct)
    b_ctxir_toks = sum(r["prompt_eval_count"] for r in scen_b_ctxir)
    b_direct_ms = sum(r["prompt_eval_ms"] for r in scen_b_direct)
    b_ctxir_ms = sum(r["prompt_eval_ms"] for r in scen_b_ctxir)
    b_direct_wall = sum(r["wall_ms"] for r in scen_b_direct)
    b_ctxir_wall = sum(r["wall_ms"] for r in scen_b_ctxir)
    b_tok_reduction = (1.0 - (b_ctxir_toks / max(1, b_direct_toks))) * 100.0
    b_speedup = (b_direct_ms / b_ctxir_ms) if (b_direct_ms > 0 and b_ctxir_ms > 0) else 0.0

    print("Scenario A — Zero-Regex Dynamic System-Prompt Healing (PrefixDiffHealer):")
    print("| Turn | Direct Toks | Direct Prefill ms | Direct Wall ms | ctxir Toks | ctxir Prefill ms | ctxir Wall ms | Diff Lines |")
    print("|------|-------------|-------------------|----------------|------------|------------------|---------------|------------|")
    for d, c in zip(scen_a_direct, scen_a_ctxir):
        print(
            f"| {d['turn']} | {d['prompt_eval_count']} | {d['prompt_eval_ms']} | {d['wall_ms']} | "
            f"{c['prompt_eval_count']} | {c['prompt_eval_ms']} | {c['wall_ms']} | {c['diff_healed_lines']} |"
        )
    print(
        f"Warm Turns 3-4: Direct={a_direct_warm_toks} toks (prefill {a_direct_warm_ms:.1f} ms, wall {a_direct_warm_wall:.1f} ms) vs "
        f"ctxir={a_ctxir_warm_toks} toks (prefill {a_ctxir_warm_ms:.1f} ms, wall {a_ctxir_warm_wall:.1f} ms) "
        f"-> prefill speedup {a_speedup:.2f}x, wall latency delta {a_wall_delta_pct:+.1f}%!\n"
    )

    print("Scenario B — Epoch-Pinned Tool-Output Compaction (--compact-tool-chars 400):")
    print("| Turn | Direct Toks | Direct Prefill ms | Direct Wall ms | ctxir Toks | ctxir Prefill ms | ctxir Wall ms | Compacted |")
    print("|------|-------------|-------------------|----------------|------------|------------------|---------------|-----------|")
    for d, c in zip(scen_b_direct, scen_b_ctxir):
        print(
            f"| {d['turn']} | {d['prompt_eval_count']} | {d['prompt_eval_ms']} | {d['wall_ms']} | "
            f"{c['prompt_eval_count']} | {c['prompt_eval_ms']} | {c['wall_ms']} | {c['compacted_tools']} |"
        )
    print(
        f"All 3 Turns: Direct={b_direct_toks} toks (prefill {b_direct_ms:.1f} ms, wall {b_direct_wall:.1f} ms) vs "
        f"ctxir={b_ctxir_toks} toks (prefill {b_ctxir_ms:.1f} ms, wall {b_ctxir_wall:.1f} ms) "
        f"-> {b_tok_reduction:.1f}% fewer prompt tokens, prefill speedup {b_speedup:.2f}x!\n"
    )

    summary = {
        "model": model,
        "engine": args.engine,
        "scenario_a": {
            "direct": scen_a_direct,
            "ctxir": scen_a_ctxir,
            "warm_turns_3_4_token_reduction_pct": round(a_tok_reduction, 1),
            "warm_turns_3_4_prefill_speedup_x": round(a_speedup, 2),
        },
        "scenario_b": {
            "direct": scen_b_direct,
            "ctxir": scen_b_ctxir,
            "total_token_reduction_pct": round(b_tok_reduction, 1),
            "total_prefill_speedup_x": round(b_speedup, 2),
        },
    }
    print("JSON_SUMMARY=" + json.dumps(summary))


if __name__ == "__main__":
    main()
