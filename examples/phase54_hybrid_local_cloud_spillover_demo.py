"""Phase 54 Live Hybrid Local-to-Cloud Spillover Demo (Local Ollama -> Ollama Cloud).

Demonstrates `ctxir-proxy`'s flagship hybrid routing live against native Ollama:
  * Turn 1 (short prompt, ~30 tokens): stays 100% LOCAL & FREE on `lfm3:latest`!
  * Turn 2 (oversized repo-context prompt, ~900 tokens > `--spillover-above-tokens 300`):
    automatically spills over to `--fallback-model deepseek-v4.1-flash:1214-cloud` (763B cloud),
    emitting `X-Ctxir-Spillover: context_overflow` and incrementing `spillover_requests_total`!

Usage:
    python examples/phase54_hybrid_local_cloud_spillover_demo.py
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

from ctxir.doctor import run_doctor  # noqa: E402


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> tuple[dict[str, Any], dict[str, str], float]:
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
        ms = (time.perf_counter() - t0) * 1000.0
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return json.loads(raw), hdrs, ms


def _start_rust_proxy(
    ollama_url: str,
    *,
    spillover_tokens: int,
    fallback_model: str,
) -> tuple[subprocess.Popen[bytes], str]:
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
            "--fallback-upstream",
            ollama_url,
            "--spillover-above-tokens",
            str(spillover_tokens),
            "--fallback-model",
            fallback_model,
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
    parser = argparse.ArgumentParser(description="Phase 54 live hybrid local-to-cloud spillover demo")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--local-model", default="lfm3:latest")
    parser.add_argument("--fallback-model", default="deepseek-v4.1-flash:1214-cloud")
    parser.add_argument("--spillover-above-tokens", type=int, default=300)
    args = parser.parse_args()

    print(
        f"=== Phase 54 Live Hybrid Local->Cloud Spillover Demo ===\n"
        f"  Local primary: {args.local_model}\n"
        f"  Cloud fallback (> {args.spillover_above_tokens} toks): {args.fallback_model}\n",
        flush=True,
    )
    proc, proxy_url = _start_rust_proxy(
        args.ollama_url,
        spillover_tokens=args.spillover_above_tokens,
        fallback_model=args.fallback_model,
    )
    try:
        # Turn 1: Small prompt -> stays local on lfm3:latest
        b1, h1, ms1 = _post_json(
            f"{proxy_url}/api/chat",
            {
                "model": args.local_model,
                "stream": False,
                "options": {"num_predict": 8, "temperature": 0},
                "messages": [
                    {"role": "system", "content": "You are a concise local coding helper."},
                    {"role": "user", "content": "Say local-ok."},
                ],
            },
        )
        print(
            f"Turn 1 (small): model_used={b1.get('model')} | spillover={h1.get('x-ctxir-spillover') or 'none'} "
            f"| prompt_tokens={b1.get('prompt_eval_count')} | {ms1:.0f}ms",
            flush=True,
        )

        # Turn 2: Large repo-context prompt (> threshold) -> spills seamlessly to 763B cloud!
        big_repo_context = "\n".join(
            f"Architecture Rule {i:02d}: Keep deterministic BLAKE3 prefix hashing and zero hidden allocations in module_{i:02d}."
            for i in range(1, 40)
        )
        b2, h2, ms2 = _post_json(
            f"{proxy_url}/api/chat",
            {
                "model": args.local_model,
                "stream": False,
                "options": {"num_predict": 12, "temperature": 0},
                "messages": [
                    {"role": "system", "content": big_repo_context},
                    {"role": "user", "content": "What hash algorithm is required? Reply in 2 words."},
                ],
            },
        )
        print(
            f"Turn 2 (large): model_used={b2.get('model')} | spillover={h2.get('x-ctxir-spillover') or 'none'} "
            f"| prompt_tokens={b2.get('prompt_eval_count')} | {ms2:.0f}ms",
            flush=True,
        )

        # Run ctxir doctor against the live proxy to verify Active Prefix Intelligence diagnostics
        doc = run_doctor(upstream=args.ollama_url, proxy=proxy_url)
        ai_chk = next((c for c in doc.checks if c.name == "proxy_active_intelligence"), None)
        print(f"ctxir doctor healthy={doc.healthy} | active_intelligence: {ai_chk.detail if ai_chk else 'missing'}")
    finally:
        proc.terminate()
        proc.wait(timeout=5.0)


if __name__ == "__main__":
    main()
