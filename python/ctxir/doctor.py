"""ctxir doctor: Zero-dependency preflight diagnostics for LLM proxies, Ollama, and agent harnesses.

Catches common integration issues before running coding harnesses (`dsh`, Cline, Aider, OpenCode,
Goose, Roo, Codex CLI, Claude Code) through `ctxir-proxy`:
  - IPv4 vs IPv6 / WSL2 `localhost` resolution traps (recommends `127.0.0.1`)
  - Upstream reachability & model discovery (`GET /api/tags` for Ollama, `GET /v1/models` for OpenAI/vLLM)
  - Live `ctxir-proxy` health, metrics, and `POST /ui/inspect` multi-turn `tool_calls` + volatile auto-heal check
  - Local Python extension and compiled native Rust `ctxir-proxy` / `ctxir` CLI binary availability
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DoctorCheck:
    """Single diagnostic check result emitted by `run_doctor()`."""

    name: str
    status: str  # "pass" | "warn" | "fail"
    detail: str
    latency_ms: int | None = None
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DoctorReport:
    """Aggregated preflight diagnostic report."""

    healthy: bool
    upstream: str
    proxy: str | None
    checks: list[DoctorCheck] = field(default_factory=list)
    discovered_models: list[str] = field(default_factory=list)
    harness_env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "upstream": self.upstream,
            "proxy": self.proxy,
            "checks": [c.to_dict() for c in self.checks],
            "discovered_models": list(self.discovered_models),
            "harness_env": dict(self.harness_env),
        }


def _http_get_json(url: str, *, headers: dict[str, str] | None = None, timeout_s: float = 5.0) -> tuple[int, dict[str, Any], int]:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers=dict(headers or {}), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            ms = int((time.perf_counter() - t0) * 1000)
            parsed = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
            return resp.status, parsed, ms
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        ms = int((time.perf_counter() - t0) * 1000)
        parsed = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
        return err.code, parsed, ms


def _http_post_json(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, Any], int]:
    t0 = time.perf_counter()
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            ms = int((time.perf_counter() - t0) * 1000)
            parsed = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
            return resp.status, parsed, ms
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        ms = int((time.perf_counter() - t0) * 1000)
        parsed = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
        return err.code, parsed, ms


def _check_localhost_ipv6(url: str) -> DoctorCheck:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host != "localhost":
        return DoctorCheck(
            name="network_host",
            status="pass",
            detail=f"Explicit host `{host or url}` avoids Windows/WSL2 IPv6 localhost mismatch.",
        )
    try:
        infos = socket.getaddrinfo("localhost", parsed.port or 80, type=socket.SOCK_STREAM)
        families = [info[0] for info in infos]
        if socket.AF_INET6 in families and families[0] == socket.AF_INET6:
            return DoctorCheck(
                name="network_host",
                status="warn",
                detail="`localhost` resolves to IPv6 `::1` first, which can fail against IPv4-only local Ollama/vLLM servers.",
                remediation=f"Use `http://127.0.0.1:{parsed.port or 11434}` instead of `localhost`.",
            )
    except OSError:
        pass
    return DoctorCheck(
        name="network_host",
        status="warn",
        detail="`localhost` used; prefer explicit `127.0.0.1` for deterministic loopback behavior on Windows/WSL2.",
        remediation=f"Use `http://127.0.0.1:{parsed.port or 11434}`.",
    )


def _check_local_binaries() -> DoctorCheck:
    from ctxir import __version__

    exe_proxy = "ctxir-proxy.exe" if os.name == "nt" else "ctxir-proxy"
    found_proxy = shutil.which("ctxir-proxy")
    if not found_proxy:
        for cand in (
            Path("target/release") / exe_proxy,
            Path("target/debug") / exe_proxy,
        ):
            if cand.is_file():
                found_proxy = str(cand)
                break
    if found_proxy:
        return DoctorCheck(
            name="runtime_binaries",
            status="pass",
            detail=f"Python `ctxir` v{__version__} loaded + native Rust binary available at `{found_proxy}`.",
        )
    return DoctorCheck(
        name="runtime_binaries",
        status="pass",
        detail=f"Python `ctxir` v{__version__} loaded (native Rust `ctxir-proxy` not on PATH; `ctxir proxy` Python sidecar ready).",
    )


def _check_lossless_harness_heal() -> DoctorCheck:
    from ctxir.adapters import ContextMiddleware
    from ctxir.proxy import ProxyConfig, heal_proxy_payload

    mw = ContextMiddleware("openai", "doctor-model", extract_volatile_ephemerals=True, strict_lint=False)
    cfg = ProxyConfig()
    sample = {
        "model": "doctor-model",
        "messages": [
            {"role": "system", "content": "Harness system rules.\nRequest ID: doctor-1"},
            {"role": "user", "content": "Run tool"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "sh", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
        "tools": [
            {"type": "function", "function": {"name": "z_t", "description": "Z", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "a_t", "description": "A", "parameters": {"type": "object"}}},
        ],
    }
    healed, _hdrs, audit = heal_proxy_payload("/v1/chat/completions", sample, mw, cfg)
    ok_tc = (
        isinstance(healed.get("messages"), list)
        and len(healed["messages"]) >= 4
        and isinstance(healed["messages"][2].get("tool_calls"), list)
        and healed["messages"][2]["tool_calls"][0]["id"] == "c1"
    )
    ok_tools = [t["function"]["name"] for t in healed.get("tools", [])] == ["a_t", "z_t"]
    ok_heal = audit is not None and len(audit.extracted_volatile_lines) >= 1
    if ok_tc and ok_tools and ok_heal:
        return DoctorCheck(
            name="harness_lossless_heal",
            status="pass",
            detail="Multi-turn `tool_calls` preservation, tool sorting, and volatile line healing verified.",
        )
    return DoctorCheck(
        name="harness_lossless_heal",
        status="fail",
        detail="Self-check failed for lossless multi-turn tool_calls / volatile healing.",
    )


def run_doctor(
    *,
    upstream: str = "http://127.0.0.1:11434",
    proxy: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout_s: float = 5.0,
) -> DoctorReport:
    """Run preflight diagnostics for an upstream LLM server (Ollama/vLLM/OpenAI) and optional `ctxir-proxy`."""
    checks: list[DoctorCheck] = []
    discovered_models: list[str] = []

    checks.append(_check_local_binaries())
    checks.append(_check_localhost_ipv6(upstream))
    checks.append(_check_lossless_harness_heal())

    base_up = upstream.rstrip("/")
    up_ok = False
    up_detail = ""
    up_ms: int | None = None

    # Probe Ollama `/api/tags` first, then OpenAI/vLLM `/v1/models`
    for probe_path in ("/api/tags", "/v1/models", "/models"):
        probe_url = f"{base_up}{probe_path}"
        try:
            st, data, ms = _http_get_json(probe_url, timeout_s=timeout_s)
            up_ms = ms
            if 200 <= st < 300:
                up_ok = True
                if isinstance(data.get("models"), list):
                    discovered_models = [
                        str(m.get("name") or m.get("model") or "")
                        for m in data["models"]
                        if isinstance(m, dict) and (m.get("name") or m.get("model"))
                    ]
                elif isinstance(data.get("data"), list):
                    discovered_models = [
                        str(m.get("id") or "")
                        for m in data["data"]
                        if isinstance(m, dict) and m.get("id")
                    ]
                up_detail = (
                    f"Upstream reachable via `{probe_path}` ({len(discovered_models)} models discovered, {ms}ms)."
                )
                break
            if st in (401, 403):
                up_ok = True
                up_detail = f"Upstream reachable via `{probe_path}` (HTTP {st} auth required, {ms}ms)."
                break
        except Exception as exc:  # noqa: BLE001
            up_detail = f"Failed to reach `{base_up}` ({exc})."

    if up_ok:
        checks.append(DoctorCheck(name="upstream_reachability", status="pass", detail=up_detail, latency_ms=up_ms))
    else:
        checks.append(
            DoctorCheck(
                name="upstream_reachability",
                status="fail",
                detail=up_detail or f"Upstream `{base_up}` unreachable.",
                remediation=f"Confirm Ollama/vLLM is listening on `{base_up}` (e.g. `ollama serve` or check firewall/WSL2 port forwarding).",
            )
        )

    if model and discovered_models:
        if model in discovered_models:
            checks.append(
                DoctorCheck(name="target_model", status="pass", detail=f"Model `{model}` is available on upstream.")
            )
        else:
            checks.append(
                DoctorCheck(
                    name="target_model",
                    status="warn",
                    detail=f"Model `{model}` not listed in discovered models ({len(discovered_models)} total).",
                    remediation=f"Run `ollama pull {model}` or verify exact model tag.",
                )
            )

    proxy_base = proxy.rstrip("/") if proxy else None
    if proxy_base:
        auth_hdrs = {"X-Ctxir-Api-Key": api_key} if api_key else {}
        try:
            st_h, h_data, ms_h = _http_get_json(f"{proxy_base}/health", headers=auth_hdrs, timeout_s=timeout_s)
            if st_h == 200 and h_data.get("status") == "ok":
                checks.append(
                    DoctorCheck(
                        name="proxy_health",
                        status="pass",
                        detail=(
                            f"Proxy online (`{h_data.get('engine', 'ctxir-proxy')}` v{h_data.get('version', '?')}, "
                            f"pricing={h_data.get('pricing_profile', 'vllm')}, {ms_h}ms)."
                        ),
                        latency_ms=ms_h,
                    )
                )
            else:
                checks.append(
                    DoctorCheck(
                        name="proxy_health",
                        status="fail",
                        detail=f"Proxy `/health` returned HTTP {st_h}.",
                        remediation="Restart `ctxir proxy` / `ctxir-proxy` and check port binding.",
                    )
                )
        except Exception as exc:  # noqa: BLE001
            checks.append(
                DoctorCheck(
                    name="proxy_health",
                    status="fail",
                    detail=f"Proxy `{proxy_base}` unreachable ({exc}).",
                    remediation=f"Start proxy: `ctxir proxy --port 8787 --upstream {base_up}`",
                )
            )

        # Verify live POST /ui/inspect auto-heal round-trip on the running proxy
        try:
            st_i, i_data, ms_i = _http_post_json(
                f"{proxy_base}/ui/inspect",
                {
                    "path": "/v1/chat/completions",
                    "body": {
                        "model": model or "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": "Doctor probe.\nRequest ID: doc-99"},
                            {"role": "user", "content": "Ping"},
                        ],
                    },
                },
                headers=auth_hdrs,
                timeout_s=timeout_s,
            )
            if st_i == 200 and i_data.get("auto_healed") is True:
                checks.append(
                    DoctorCheck(
                        name="proxy_inspect_heal",
                        status="pass",
                        detail=f"Live proxy `/ui/inspect` auto-heal verified ({ms_i}ms).",
                        latency_ms=ms_i,
                    )
                )
            elif st_i == 401:
                checks.append(
                    DoctorCheck(
                        name="proxy_inspect_heal",
                        status="warn",
                        detail="Proxy requires `X-Ctxir-Api-Key` for `/ui/inspect`.",
                        remediation="Pass `--api-key <key>` to `ctxir doctor`.",
                    )
                )
            else:
                checks.append(
                    DoctorCheck(
                        name="proxy_inspect_heal",
                        status="fail",
                        detail=f"Live proxy `/ui/inspect` returned HTTP {st_i}.",
                    )
                )
        except Exception as exc:  # noqa: BLE001
            checks.append(
                DoctorCheck(
                    name="proxy_inspect_heal",
                    status="fail",
                    detail=f"Live proxy `/ui/inspect` failed ({exc}).",
                )
            )

        try:
            st_m, m_data, ms_m = _http_get_json(f"{proxy_base}/metrics", headers=auth_hdrs, timeout_s=timeout_s)
            if st_m == 200:
                diff_cnt = int(m_data.get("diff_healed_lines_total") or 0)
                comp_cnt = int(m_data.get("compacted_tool_outputs_total") or 0)
                spill_cnt = int(m_data.get("spillover_requests_total") or 0)
                ttft_ms = float(m_data.get("avg_ttft_ms") or 0.0)
                real_hr = m_data.get("real_upstream_cache_hit_ratio")
                hr_str = f"{float(real_hr) * 100:.1f}% real" if real_hr is not None else "n/a (real)"
                checks.append(
                    DoctorCheck(
                        name="proxy_active_intelligence",
                        status="pass",
                        detail=(
                            f"Active telemetry ready: diff_healed={diff_cnt}, compacted_tools={comp_cnt}, "
                            f"spillovers={spill_cnt}, avg_ttft={ttft_ms:.1f}ms, hit={hr_str}."
                        ),
                        latency_ms=ms_m,
                    )
                )
        except Exception:  # noqa: BLE001
            pass

    target_for_harness = proxy_base or "http://127.0.0.1:8787"
    harness_env = {
        "OPENAI_BASE_URL": f"{target_for_harness}/v1",
        "OLLAMA_HOST": target_for_harness,
        "ANTHROPIC_BASE_URL": target_for_harness,
    }
    healthy = all(c.status != "fail" for c in checks)
    return DoctorReport(
        healthy=healthy,
        upstream=base_up,
        proxy=proxy_base,
        checks=checks,
        discovered_models=discovered_models,
        harness_env=harness_env,
    )
