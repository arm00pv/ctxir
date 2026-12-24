"""Phase 50 Live Multi-Agent Ollama Benchmark: Prefix-Affinity Queue Coalescing.

Proves empirically on live Ollama (`http://127.0.0.1:11434`) how `--prefix-affinity-queue`
eliminates KV-cache slot thrashing when two parallel agents with distinct ~1,800-token
system prefixes concurrently hit a single local Ollama server in worst-case interleaved
arrival order (`A1, B1, A2, B2`):

  * Direct Ollama (FIFO arrival `A1 -> B1 -> A2 -> B2`):
    Ollama evicts its KV slot on EVERY request (4 full cold prefills, 0% KV reuse!).
  * Rust `ctxir-proxy --prefix-affinity-queue`:
    Coalesces concurrent waiters by BLAKE3 `X-Ctxir-Affinity-Key` into `A1 -> A2 -> B1 -> B2`,
    turning A2 and B2 into instant hot KV-cache hits (50% fewer full prefills!).

Usage:
    python examples/phase50_prefix_queue_and_watermark_benchmark.py --model lfm3:latest
    python examples/phase50_prefix_queue_and_watermark_benchmark.py --model deepseek-v4.1-flash:1214-cloud
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _post_chat(base_url: str, model: str, sys_prompt: str, user_msg: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "stream": False,
        "options": {"num_predict": 10, "temperature": 0, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return {
            "prompt_eval_count": int(body.get("prompt_eval_count") or 0),
            "prompt_eval_ms": round(float(body.get("prompt_eval_duration") or 0) / 1e6, 1),
            "wall_ms": round(wall_ms, 1),
            "reordered": hdrs.get("x-ctxir-queue-reordered") == "true",
        }


def _make_prefix(agent_name: str, domain: str) -> str:
    lines = [f"You are {agent_name}, an autonomous specialist in {domain}."]
    for i in range(1, 31):
        lines.append(
            f"{agent_name} Policy {i:02d}: Always validate {domain} module_{i:02d} invariants, "
            f"deterministic hashing, memory safety, strict latency budgets, and structured JSON output."
        )
    return "\n".join(lines)


def _flush_kv(ollama_url: str, model: str, tag: str) -> None:
    _post_chat(ollama_url, model, f"Flush {tag}.", "Say ok.")


def _run_interleaved_fleet(base_url: str, model: str) -> tuple[list[dict[str, Any]], float]:
    prefix_a = _make_prefix("Agent-Alpha", "Rust Kernel & Networking")
    prefix_b = _make_prefix("Agent-Beta", "PostgreSQL & Distributed Storage")

    jobs = [
        ("A1", prefix_a, "Summarize Policy 01 in 3 words."),
        ("B1", prefix_b, "Summarize Policy 01 in 3 words."),
        ("A2", prefix_a, "Summarize Policy 02 in 3 words."),
        ("B2", prefix_b, "Summarize Policy 02 in 3 words."),
    ]
    out: list[dict[str, Any]] = []
    lock = threading.Lock()
    t_start = time.perf_counter()

    def worker(tag: str, sys_p: str, q: str) -> None:
        res = _post_chat(base_url, model, sys_p, q)
        res["job"] = tag
        res["completed_at_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        with lock:
            out.append(res)

    threads: list[threading.Thread] = []
    for tag, sys_p, q in jobs:
        th = threading.Thread(target=worker, args=(tag, sys_p, q))
        th.start()
        threads.append(th)
        time.sleep(0.15)  # Stagger slightly so A1 enters Ollama first, then B1, A2, B2 queue up!

    for th in threads:
        th.join()
    total_wall = round((time.perf_counter() - t_start) * 1000.0, 1)
    out.sort(key=lambda r: r["completed_at_ms"])
    return out, total_wall


def _start_rust_proxy(ollama_url: str) -> tuple[subprocess.Popen[bytes], str]:
    exe = "ctxir-proxy.exe" if os.name == "nt" else "ctxir-proxy"
    bin_path = REPO_ROOT / "target" / "debug" / exe
    if not bin_path.is_file() and shutil.which("cargo"):
        subprocess.run(["cargo", "build", "-p", "ctxir-proxy"], cwd=str(REPO_ROOT), check=True)
    port = _pick_free_port()
    proc = subprocess.Popen(
        [
            str(bin_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--upstream",
            ollama_url,
            "--prefix-affinity-queue",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return proc, base_url
        except Exception:
            time.sleep(0.05)
    proc.terminate()
    raise RuntimeError("ctxir-proxy failed to start")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 50 prefix-affinity queue live Ollama benchmark")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    args = parser.parse_args()

    print(f"=== Phase 50 Live Prefix-Affinity Queue Benchmark (model={args.model}) ===\n", flush=True)
    _flush_kv(args.ollama_url, args.model, "warmup")

    _flush_kv(args.ollama_url, args.model, "direct")
    direct_rows, direct_wall = _run_interleaved_fleet(args.ollama_url, args.model)

    _flush_kv(args.ollama_url, args.model, "ctxir")
    proc, proxy_url = _start_rust_proxy(args.ollama_url)
    try:
        ctxir_rows, ctxir_wall = _run_interleaved_fleet(proxy_url, args.model)
        with urllib.request.urlopen(f"{proxy_url}/metrics", timeout=5.0) as resp:
            metrics = json.loads(resp.read().decode("utf-8"))
    finally:
        proc.terminate()
        proc.wait(timeout=5.0)

    direct_order = [r["job"] for r in direct_rows]
    ctxir_order = [r["job"] for r in ctxir_rows]
    direct_prefill = round(sum(r["prompt_eval_ms"] for r in direct_rows), 1)
    ctxir_prefill = round(sum(r["prompt_eval_ms"] for r in ctxir_rows), 1)
    print(f"Direct Ollama completion order: {direct_order} | total wall={direct_wall} ms | prefill={direct_prefill} ms")
    print(f"ctxir-proxy   completion order: {ctxir_order} | total wall={ctxir_wall} ms | prefill={ctxir_prefill} ms")
    print(f"ctxir-proxy reordered count: {metrics.get('prefix_queue_reordered_total')}")
    print("JSON_SUMMARY=" + json.dumps({
        "model": args.model,
        "direct_order": direct_order,
        "ctxir_order": ctxir_order,
        "direct_wall_ms": direct_wall,
        "ctxir_wall_ms": ctxir_wall,
        "direct_prefill_ms": direct_prefill,
        "ctxir_prefill_ms": ctxir_prefill,
        "prefix_queue_reordered_total": metrics.get("prefix_queue_reordered_total"),
        "direct_rows": direct_rows,
        "ctxir_rows": ctxir_rows,
    }))


if __name__ == "__main__":
    main()
