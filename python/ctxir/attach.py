"""Zero-dependency `ctxir attach` harness & SDK configurator.

Generates ready-to-run `ctxir-proxy` commands, environment variables, and MCP snippets
for Claude Code, Cursor, Aider, OpenAI SDK, Anthropic SDK, Ollama, and `ctxir-flow`,
auto-detecting local & cloud models on Ollama (`http://127.0.0.1:11434`).
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any

SUPPORTED_TARGETS = (
    "claude-code",
    "cursor",
    "aider",
    "openai",
    "anthropic",
    "ollama",
    "ctxir-flow",
)

SUPPORTED_FORMATS = ("text", "bash", "powershell", "dotenv", "json")


@dataclass(frozen=True)
class AttachPlan:
    """Generated harness configuration plan from `build_attach_plan`."""

    target: str
    proxy_url: str
    upstream_url: str
    pricing_profile: str
    proxy_command: str
    env_vars: dict[str, str]
    detected_ollama_models: tuple[str, ...] = ()
    recommended_local_model: str | None = None
    recommended_cloud_model: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_ollama_models(ollama_url: str = "http://127.0.0.1:11434", timeout_s: float = 1.5) -> list[str]:
    """Best-effort probe of installed Ollama models (returns [] if Ollama is unreachable)."""
    try:
        req = urllib.request.Request(f"{ollama_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8") or "{}")
        models = data.get("models") or []
        return [str(m["name"]) for m in models if isinstance(m, dict) and m.get("name")]
    except Exception:
        return []


def build_attach_plan(
    target: str,
    *,
    proxy_url: str = "http://127.0.0.1:8787",
    upstream_url: str | None = None,
    pulse_url: str | None = None,
    compact_tool_chars: int = 600,
    ollama_url: str = "http://127.0.0.1:11434",
    probe_ollama: bool = True,
) -> AttachPlan:
    """Build a deterministic proxy + harness environment configuration for `target`."""
    norm = target.strip().lower()
    if norm not in SUPPORTED_TARGETS:
        raise ValueError(f"Unsupported attach target {target!r}; choose from {', '.join(SUPPORTED_TARGETS)}")

    proxy_base = proxy_url.rstrip("/")
    detected = tuple(probe_ollama_models(ollama_url)) if probe_ollama else ()
    cloud_models = [m for m in detected if "cloud" in m.lower()]
    local_models = [m for m in detected if "cloud" not in m.lower()]
    rec_local = local_models[0] if local_models else None
    rec_cloud = cloud_models[0] if cloud_models else None

    if norm in ("claude-code", "anthropic"):
        upstream = (upstream_url or "https://api.anthropic.com").rstrip("/")
        pricing = "anthropic"
        env_vars = {
            "ANTHROPIC_BASE_URL": proxy_base,
            "CTXIR_PROXY_URL": proxy_base,
        }
        notes = (
            "Keep ANTHROPIC_API_KEY set as usual; ctxir-proxy forwards auth transparently.",
            "PrefixDiffHealer + Anthropic tool_result epoch compaction preserve prompt cache breakpoints automatically.",
        )
    elif norm == "cursor":
        upstream = (upstream_url or "https://api.openai.com").rstrip("/")
        pricing = "openai"
        env_vars = {
            "OPENAI_BASE_URL": f"{proxy_base}/v1",
            "CTXIR_PROXY_URL": proxy_base,
        }
        notes = (
            "In Cursor Settings -> Models -> Override OpenAI Base URL, set: " + f"{proxy_base}/v1",
            "Wrap stdio MCP servers with `ctxir mcp proxy --auto-pin --lock ctxir-mcp.lock.json -- <cmd>` to prevent tool-order cache busting.",
        )
    elif norm == "aider":
        upstream = (upstream_url or ollama_url).rstrip("/")
        pricing = "vllm" if "11434" in upstream else "openai"
        env_vars = {
            "OPENAI_API_BASE": f"{proxy_base}/v1",
            "OPENAI_BASE_URL": f"{proxy_base}/v1",
            "OPENAI_API_KEY": "ollama" if "11434" in upstream else "${OPENAI_API_KEY}",
        }
        notes = (
            "Use IPv4 127.0.0.1 (never localhost) on Windows/WSL2 to avoid IPv6 connection refused traps.",
            "PrefixDiffHealer automatically moves Aider's mutating repo-map/step headers to the trailing ephemeral turn.",
        )
    elif norm == "ollama":
        upstream = (upstream_url or ollama_url).rstrip("/")
        pricing = "vllm"
        env_vars = {
            "OPENAI_BASE_URL": f"{proxy_base}/v1",
            "OPENAI_API_KEY": "ollama",
            "CTXIR_UPSTREAM": upstream,
        }
        notes = (
            "Enable --compact-tool-chars 600 --compact-above-tokens 6000 to avoid Ollama's num_ctx sliding-window KV eviction cliff.",
            "Add --prefix-affinity-queue when running multiple concurrent agents against a single local Ollama slot.",
        )
    elif norm == "ctxir-flow":
        upstream = (upstream_url or ollama_url).rstrip("/")
        pricing = "vllm" if "11434" in upstream else "openai"
        env_vars = {
            "CTXIR_PROXY_URL": proxy_base,
            "CTXIR_PULSE_URL": (pulse_url or "http://127.0.0.1:8790/ingest/otlp"),
        }
        notes = (
            f"Connect ctxir-flow with `Model.proxy('{rec_cloud or rec_local or 'deepseek-v4.1-flash:1214-cloud'}', base_url='{proxy_base}')`.",
            "Pass `pulse_url=os.environ['CTXIR_PULSE_URL']` to stream live OTLP FinOps telemetry to ctxir-pulse.",
        )
    else:  # openai
        upstream = (upstream_url or "https://api.openai.com").rstrip("/")
        pricing = "openai"
        env_vars = {
            "OPENAI_BASE_URL": f"{proxy_base}/v1",
            "CTXIR_PROXY_URL": proxy_base,
        }
        notes = (
            "Works identically with OpenAI Python/Node SDK, LangChain, CrewAI, and OpenAI Agents SDK.",
            "Pass --inject-stream-usage to capture real upstream cached_tokens on SSE streams.",
        )

    cmd_parts = [
        "ctxir proxy",
        f"--upstream {upstream}",
        f"--pricing-profile {pricing}",
        "--inject-stream-usage",
    ]
    if compact_tool_chars > 0:
        cmd_parts.append(f"--compact-tool-chars {compact_tool_chars}")
    if norm in ("ollama", "aider", "ctxir-flow") and rec_local and rec_cloud:
        cmd_parts.append(f"--fallback-upstream {ollama_url.rstrip('/')}")
        cmd_parts.append("--spillover-above-tokens 3000")
        cmd_parts.append(f"--fallback-model {rec_cloud}")
    if pulse_url:
        cmd_parts.append(f"--otlp-endpoint {pulse_url}")
    if norm == "cursor":
        cmd_parts.append('--cors-origin "*"')

    return AttachPlan(
        target=norm,
        proxy_url=proxy_base,
        upstream_url=upstream,
        pricing_profile=pricing,
        proxy_command=" ".join(cmd_parts),
        env_vars=env_vars,
        detected_ollama_models=detected,
        recommended_local_model=rec_local,
        recommended_cloud_model=rec_cloud,
        notes=notes,
    )


def render_attach_output(plan: AttachPlan, fmt: str = "text") -> str:
    """Format an `AttachPlan` for humans, Bash, PowerShell, `.env`, or JSON."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format {fmt!r}; choose from {', '.join(SUPPORTED_FORMATS)}")

    if norm_fmt == "json":
        return json.dumps(plan.to_dict(), indent=2)
    if norm_fmt == "bash":
        lines = [f"# Start proxy: {plan.proxy_command}"]
        for k, v in plan.env_vars.items():
            lines.append(f'export {k}="{v}"')
        return "\n".join(lines)
    if norm_fmt == "powershell":
        lines = [f"# Start proxy: {plan.proxy_command}"]
        for k, v in plan.env_vars.items():
            lines.append(f'$env:{k} = "{v}"')
        return "\n".join(lines)
    if norm_fmt == "dotenv":
        return "\n".join(f"{k}={v}" for k, v in plan.env_vars.items())

    lines = [
        f"ctxir attach ({plan.target}) — Ready-to-Run Setup",
        f"  1. Start ctxir-proxy:",
        f"     {plan.proxy_command}",
        f"  2. Export harness environment:",
    ]
    for k, v in plan.env_vars.items():
        lines.append(f"     {k}={v}")
    if plan.detected_ollama_models:
        lines.append(
            f"  Detected local Ollama models ({len(plan.detected_ollama_models)}): "
            + ", ".join(plan.detected_ollama_models[:5])
        )
    if plan.notes:
        lines.append("  Tips:")
        for note in plan.notes:
            lines.append(f"    - {note}")
    return "\n".join(lines)
