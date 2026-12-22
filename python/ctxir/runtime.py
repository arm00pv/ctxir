"""Phase 7: Live Provider Runtime Adapters & End-to-End AdaptiveSession Runner.

Bridges Phase 1-6 Rust primitives (`ContextFrame`, `lint`, `compact`, `compile`,
`EscalationRouter`, `ExecutionTracker`, `PrefixCacheSimulator`) to real HTTP
inference endpoints (OpenAI, Anthropic, Gemini, vLLM/llm-d, and local Ollama)
with zero mandatory third-party HTTP dependencies.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from ctxir._core import (
    BudgetPolicy,
    CompactionResult,
    CompactionStrategy,
    CompiledRequest,
    ContextFrame,
    EscalationRouter,
    ExecutionTracker,
    PrefixCacheSimulator,
    PricingModel,
    RoutingDecision,
    StepOutcome,
    TaskSignals,
)
from ctxir.sigv4 import sign_aws_sigv4
from ctxir.telemetry import TraceRecorder


@dataclass(frozen=True)
class ProviderEndpoint:
    """Connection settings for executing a compiled `ctxir` request against any provider/gateway."""

    provider: str
    base_url: str
    api_key: str | None = None
    api_key_env: str | None = None
    timeout_secs: float = 120.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    chat_path: str | None = None
    auth_header: str | None = None
    aws_region: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None

    def resolve_api_key(self) -> str | None:
        if self.api_key is not None:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        return None

    @staticmethod
    def ollama(
        base_url: str = "http://127.0.0.1:11434",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        """Native local Ollama OpenAI-compatible endpoint (defaults to IPv4 127.0.0.1)."""
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=None,
            api_key_env=None,
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def vllm(
        base_url: str = "http://127.0.0.1:8000",
        api_key: str | None = None,
        api_key_env: str | None = "VLLM_API_KEY",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env=api_key_env,
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def openai(
        api_key: str | None = None,
        base_url: str = "https://api.openai.com",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        return ProviderEndpoint(
            provider="openai",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="OPENAI_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def openai_responses(
        api_key: str | None = None,
        base_url: str = "https://api.openai.com",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        """OpenAI Responses API (`/v1/responses`)."""
        return ProviderEndpoint(
            provider="openai_responses",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="OPENAI_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def anthropic(
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        return ProviderEndpoint(
            provider="anthropic",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="ANTHROPIC_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def gemini(
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        return ProviderEndpoint(
            provider="gemini",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="GEMINI_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def deepseek(
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        """DeepSeek API (OpenAI-compatible `/v1/chat/completions` with automatic disk/KV context caching)."""
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="DEEPSEEK_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def openrouter(
        api_key: str | None = None,
        *,
        app_url: str | None = None,
        app_name: str | None = None,
        base_url: str = "https://openrouter.ai/api",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        """OpenRouter universal gateway (`/api/v1/chat/completions`) supporting Claude, OpenAI, DeepSeek, Gemini, Llama, etc."""
        extra: dict[str, str] = {}
        if app_url:
            extra["http-referer"] = app_url
        if app_name:
            extra["x-title"] = app_name
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="OPENROUTER_API_KEY",
            timeout_secs=timeout_secs,
            extra_headers=extra,
        )

    @staticmethod
    def groq(
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="GROQ_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def together(
        api_key: str | None = None,
        base_url: str = "https://api.together.xyz",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="TOGETHER_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def xai(
        api_key: str | None = None,
        base_url: str = "https://api.x.ai",
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env="XAI_API_KEY",
            timeout_secs=timeout_secs,
        )

    @staticmethod
    def azure_openai(
        resource_endpoint: str,
        deployment: str,
        *,
        api_version: str = "2024-10-21",
        api_key: str | None = None,
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        """Azure OpenAI Service deployment endpoint (`api-key` header + deployment path)."""
        quoted_dep = urllib.parse.quote(deployment, safe="")
        quoted_ver = urllib.parse.quote(api_version, safe="")
        return ProviderEndpoint(
            provider="openai",
            base_url=resource_endpoint.rstrip("/"),
            api_key=api_key,
            api_key_env="AZURE_OPENAI_API_KEY",
            timeout_secs=timeout_secs,
            chat_path=f"/openai/deployments/{quoted_dep}/chat/completions?api-version={quoted_ver}",
            auth_header="api-key",
        )

    @staticmethod
    def openai_compatible(
        base_url: str,
        *,
        api_key: str | None = None,
        api_key_env: str | None = None,
        chat_path: str = "/v1/chat/completions",
        timeout_secs: float = 120.0,
        extra_headers: dict[str, str] | None = None,
    ) -> ProviderEndpoint:
        """Universal preset for any OpenAI-compatible gateway (LiteLLM, Fireworks, LM Studio, llama.cpp, Envoy AI Gateway)."""
        return ProviderEndpoint(
            provider="vllm",
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            api_key_env=api_key_env,
            timeout_secs=timeout_secs,
            extra_headers=dict(extra_headers or {}),
            chat_path=chat_path,
        )

    @staticmethod
    def bedrock(
        region: str = "us-east-1",
        *,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        session_token: str | None = None,
        base_url: str | None = None,
        timeout_secs: float = 120.0,
    ) -> ProviderEndpoint:
        """AWS Bedrock Converse API (`/model/{modelId}/converse`) with pure-stdlib SigV4 signing."""
        url = (base_url or f"https://bedrock-runtime.{region}.amazonaws.com").rstrip("/")
        return ProviderEndpoint(
            provider="bedrock_converse",
            base_url=url,
            timeout_secs=timeout_secs,
            aws_region=region,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            aws_session_token=session_token,
        )


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool/function call emitted by OpenAI, Anthropic, Gemini, or Ollama/vLLM."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized response returned from any supported LLM provider."""

    provider: str
    model: str
    text: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    latency_ms: int
    status_code: int
    raw: dict[str, Any]
    request_url: str
    request_headers: dict[str, str]
    ttft_ms: int | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning_text: str | None = None


class HttpTransport(Protocol):
    """Minimal pluggable HTTP transport protocol for live calls or deterministic mocks."""

    def post_json(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout_secs: float,
    ) -> tuple[int, dict[str, Any]]: ...


class AsyncHttpTransport(Protocol):
    """Minimal pluggable async HTTP transport protocol."""

    async def post_json(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout_secs: float,
    ) -> tuple[int, dict[str, Any]]: ...


class AsyncStdlibHttpTransport:
    """Zero-dependency async HTTP transport delegating to `StdlibHttpTransport` via `asyncio.to_thread`."""

    def __init__(self, inner: HttpTransport | None = None) -> None:
        self._inner = inner if inner is not None else StdlibHttpTransport()

    async def post_json(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout_secs: float,
    ) -> tuple[int, dict[str, Any]]:
        return await asyncio.to_thread(
            self._inner.post_json, url, headers, body, timeout_secs
        )


class StdlibHttpTransport:
    """Zero-dependency HTTP transport backed by Python's `urllib.request`."""

    def post_json(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout_secs: float,
    ) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_secs) as resp:
                status = int(getattr(resp, "status", 200))
                raw = json.loads(resp.read().decode("utf-8"))
                return status, raw
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


class MockHttpTransport:
    """Deterministic in-memory transport for offline testing and CI verification."""

    def __init__(
        self,
        responder: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]],
        status_code: int = 200,
    ) -> None:
        self._responder = responder
        self._status_code = status_code
        self.calls: list[dict[str, Any]] = []

    def post_json(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout_secs: float,
    ) -> tuple[int, dict[str, Any]]:
        payload = json.loads(body.decode("utf-8"))
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": payload,
                "timeout_secs": timeout_secs,
            }
        )
        return self._status_code, self._responder(url, headers, payload)


def build_wire_request(
    compiled: CompiledRequest, endpoint: ProviderEndpoint
) -> tuple[str, dict[str, str], bytes]:
    """Build exact HTTP URL, headers, and canonical UTF-8 JSON body for `compiled`."""
    headers = dict(compiled.headers)
    headers.update(endpoint.extra_headers)
    api_key = endpoint.resolve_api_key()
    base = endpoint.base_url.rstrip("/")

    if compiled.provider in ("openai", "vllm"):
        path = endpoint.chat_path or "/v1/chat/completions"
        url = f"{base}{path}"
        if api_key:
            if endpoint.auth_header:
                headers[endpoint.auth_header] = api_key
            else:
                headers["authorization"] = f"Bearer {api_key}"
    elif compiled.provider == "openai_responses":
        path = endpoint.chat_path or "/v1/responses"
        url = f"{base}{path}"
        if api_key:
            if endpoint.auth_header:
                headers[endpoint.auth_header] = api_key
            else:
                headers["authorization"] = f"Bearer {api_key}"
    elif compiled.provider == "anthropic":
        path = endpoint.chat_path or "/v1/messages"
        url = f"{base}{path}"
        if api_key:
            headers[endpoint.auth_header or "x-api-key"] = api_key
    elif compiled.provider == "gemini":
        quoted_model = urllib.parse.quote(compiled.model, safe="")
        url = f"{base}/v1beta/models/{quoted_model}:generateContent"
        if api_key:
            url = f"{url}?key={urllib.parse.quote(api_key, safe='')}"
    elif compiled.provider == "bedrock_converse":
        quoted_model = urllib.parse.quote(compiled.model, safe="")
        url = f"{base}/model/{quoted_model}/converse"
    else:
        raise ValueError(f"unsupported provider: {compiled.provider}")

    body = compiled.payload_json().encode("utf-8")
    if compiled.provider == "bedrock_converse":
        ak = endpoint.aws_access_key_id or os.environ.get("AWS_ACCESS_KEY_ID")
        sk = endpoint.aws_secret_access_key or os.environ.get("AWS_SECRET_ACCESS_KEY")
        st = endpoint.aws_session_token or os.environ.get("AWS_SESSION_TOKEN")
        if ak and sk:
            headers = sign_aws_sigv4(
                "POST",
                url,
                headers,
                body,
                access_key_id=ak,
                secret_access_key=sk,
                region=endpoint.aws_region or "us-east-1",
                service="bedrock",
                session_token=st,
            )
    return url, headers, body


def _parse_json_args(raw_args: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args, sort_keys=True)
    raw_str = str(raw_args or "{}")
    try:
        parsed = json.loads(raw_str)
        if isinstance(parsed, dict):
            return parsed, raw_str
        return {"value": parsed}, raw_str
    except json.JSONDecodeError:
        return {}, raw_str


def parse_provider_response(
    compiled: CompiledRequest,
    raw: dict[str, Any],
    *,
    latency_ms: int,
    status_code: int,
    request_url: str,
    request_headers: dict[str, str],
) -> ProviderResponse:
    """Normalize wire responses across OpenAI/vLLM/Ollama, Anthropic, and Gemini."""
    provider = compiled.provider
    tool_calls: list[ToolCall] = []
    reasoning_text: str | None = None

    if provider in ("openai", "vllm"):
        choices = raw.get("choices") or []
        text = ""
        if choices:
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
            r_val = msg.get("reasoning") or msg.get("reasoning_content")
            if r_val:
                reasoning_text = str(r_val)
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                args_dict, args_raw = _parse_json_args(fn.get("arguments"))
                tool_calls.append(
                    ToolCall(
                        id=str(tc.get("id") or f"call_{idx}"),
                        name=str(fn.get("name") or ""),
                        arguments=args_dict,
                        raw_arguments=args_raw,
                    )
                )
        usage = raw.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", compiled.estimated_tokens))
        details = usage.get("prompt_tokens_details") or {}
        cached_tok = int(details.get("cached_tokens", 0))
        out_tok = int(usage.get("completion_tokens", max(1, len(text) // 4)))
    elif provider == "openai_responses":
        text = str(raw.get("output_text") or "")
        text_parts: list[str] = []
        for idx, item in enumerate(raw.get("output") or []):
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "message":
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text"):
                        text_parts.append(str(c.get("text", "")))
            elif itype == "function_call":
                args_dict, args_raw = _parse_json_args(item.get("arguments"))
                tool_calls.append(
                    ToolCall(
                        id=str(item.get("call_id") or item.get("id") or f"resp_call_{idx}"),
                        name=str(item.get("name") or ""),
                        arguments=args_dict,
                        raw_arguments=args_raw,
                    )
                )
        if not text and text_parts:
            text = "".join(text_parts)
        usage = raw.get("usage") or {}
        in_tok = int(usage.get("input_tokens", compiled.estimated_tokens))
        details = usage.get("input_tokens_details") or {}
        cached_tok = int(details.get("cached_tokens", 0))
        out_tok = int(usage.get("output_tokens", max(1, len(text) // 4)))
    elif provider == "anthropic":
        blocks = raw.get("content") or []
        parts: list[str] = []
        r_parts: list[str] = []
        for idx, b in enumerate(blocks):
            if not isinstance(b, dict):
                continue
            btype = b.get("type")
            if btype == "text":
                parts.append(str(b.get("text", "")))
            elif btype == "thinking":
                r_parts.append(str(b.get("thinking", "")))
            elif btype == "tool_use":
                args_dict, args_raw = _parse_json_args(b.get("input"))
                tool_calls.append(
                    ToolCall(
                        id=str(b.get("id") or f"toolu_{idx}"),
                        name=str(b.get("name") or ""),
                        arguments=args_dict,
                        raw_arguments=args_raw,
                    )
                )
        text = "".join(parts)
        if r_parts:
            reasoning_text = "".join(r_parts)
        usage = raw.get("usage") or {}
        cache_read = int(usage.get("cache_read_input_tokens", 0))
        cache_create = int(usage.get("cache_creation_input_tokens", 0))
        base_in = int(usage.get("input_tokens", 0))
        in_tok = base_in + cache_read + cache_create
        if in_tok == 0:
            in_tok = compiled.estimated_tokens
        cached_tok = cache_read
        out_tok = int(usage.get("output_tokens", max(1, len(text) // 4)))
    elif provider == "gemini":
        candidates = raw.get("candidates") or []
        text_parts: list[str] = []
        if candidates:
            parts_list = ((candidates[0].get("content") or {}).get("parts")) or []
            for idx, p in enumerate(parts_list):
                if not isinstance(p, dict):
                    continue
                if "text" in p:
                    text_parts.append(str(p.get("text", "")))
                if "functionCall" in p and isinstance(p["functionCall"], dict):
                    fc = p["functionCall"]
                    args_dict, args_raw = _parse_json_args(fc.get("args"))
                    tool_calls.append(
                        ToolCall(
                            id=f"gem_call_{idx}",
                            name=str(fc.get("name") or ""),
                            arguments=args_dict,
                            raw_arguments=args_raw,
                        )
                    )
        text = "".join(text_parts)
        usage = raw.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount", compiled.estimated_tokens))
        cached_tok = int(usage.get("cachedContentTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", max(1, len(text) // 4)))
    elif provider == "bedrock_converse":
        msg = ((raw.get("output") or {}).get("message")) or {}
        text_parts_b: list[str] = []
        r_parts_b: list[str] = []
        for idx, block in enumerate(msg.get("content") or []):
            if not isinstance(block, dict):
                continue
            if "text" in block:
                text_parts_b.append(str(block["text"]))
            if "reasoningContent" in block and isinstance(block["reasoningContent"], dict):
                r_text = (block["reasoningContent"].get("reasoningText") or {}).get("text")
                if r_text:
                    r_parts_b.append(str(r_text))
            if "toolUse" in block and isinstance(block["toolUse"], dict):
                tu = block["toolUse"]
                args_dict, args_raw = _parse_json_args(tu.get("input"))
                tool_calls.append(
                    ToolCall(
                        id=str(tu.get("toolUseId") or f"br_call_{idx}"),
                        name=str(tu.get("name") or ""),
                        arguments=args_dict,
                        raw_arguments=args_raw,
                    )
                )
        text = "".join(text_parts_b)
        if r_parts_b:
            reasoning_text = "".join(r_parts_b)
        usage = raw.get("usage") or {}
        cache_read = int(usage.get("cacheReadInputTokens", 0))
        cache_write = int(usage.get("cacheWriteInputTokens", 0))
        base_in = int(usage.get("inputTokens", 0))
        in_tok = (base_in + cache_read + cache_write) or compiled.estimated_tokens
        cached_tok = cache_read
        out_tok = int(usage.get("outputTokens", max(1, len(text) // 4)))
    else:
        raise ValueError(f"unsupported provider: {provider}")

    return ProviderResponse(
        provider=provider,
        model=compiled.model,
        text=text,
        input_tokens=in_tok,
        cached_tokens=cached_tok,
        output_tokens=out_tok,
        latency_ms=latency_ms,
        status_code=status_code,
        raw=raw,
        request_url=request_url,
        request_headers=request_headers,
        tool_calls=tuple(tool_calls),
        reasoning_text=reasoning_text,
    )


def execute_compiled(
    compiled: CompiledRequest,
    endpoint: ProviderEndpoint,
    transport: HttpTransport | None = None,
) -> ProviderResponse:
    """Execute a Phase-4 [`CompiledRequest`] against `endpoint` and return a normalized response."""
    tx = transport if transport is not None else StdlibHttpTransport()
    url, headers, body = build_wire_request(compiled, endpoint)
    t0 = time.perf_counter()
    status, raw = tx.post_json(url, headers, body, endpoint.timeout_secs)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return parse_provider_response(
        compiled,
        raw,
        latency_ms=latency_ms,
        status_code=status,
        request_url=url,
        request_headers=headers,
    )


async def async_execute_compiled(
    compiled: CompiledRequest,
    endpoint: ProviderEndpoint,
    transport: AsyncHttpTransport | None = None,
) -> ProviderResponse:
    """Async counterpart to [`execute_compiled`]."""
    tx = transport if transport is not None else AsyncStdlibHttpTransport()
    url, headers, body = build_wire_request(compiled, endpoint)
    t0 = time.perf_counter()
    status, raw = await tx.post_json(url, headers, body, endpoint.timeout_secs)
    latency_ms = int((time.perf_counter() - t0) * 1000)
    return parse_provider_response(
        compiled,
        raw,
        latency_ms=latency_ms,
        status_code=status,
        request_url=url,
        request_headers=headers,
    )


def execute_compiled_stream(
    compiled: CompiledRequest,
    endpoint: ProviderEndpoint,
    *,
    on_delta: Callable[[str], None] | None = None,
    transport: HttpTransport | None = None,
) -> ProviderResponse:
    """Execute a compiled OpenAI/vLLM/Ollama, Anthropic, or Gemini request with SSE streaming
    to measure exact Time-To-First-Token (`ttft_ms`), assemble streamed tool calls and
    thinking/reasoning tokens, and return a normalized [`ProviderResponse`].

    If a custom non-stdlib `transport` (e.g. `MockHttpTransport`) is passed, falls back to
    single-shot `execute_compiled` and sets `ttft_ms = latency_ms` for deterministic tests.
    """
    if transport is not None and not isinstance(transport, StdlibHttpTransport):
        resp = execute_compiled(compiled, endpoint, transport=transport)
        if on_delta is not None and resp.text:
            on_delta(resp.text)
        return ProviderResponse(
            provider=resp.provider,
            model=resp.model,
            text=resp.text,
            input_tokens=resp.input_tokens,
            cached_tokens=resp.cached_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            status_code=resp.status_code,
            raw=resp.raw,
            request_url=resp.request_url,
            request_headers=resp.request_headers,
            ttft_ms=resp.latency_ms,
            tool_calls=resp.tool_calls,
            reasoning_text=resp.reasoning_text,
        )

    url, headers, raw_body = build_wire_request(compiled, endpoint)
    payload_dict = json.loads(raw_body.decode("utf-8"))
    if compiled.provider == "gemini":
        sep = "&" if "?" in url else "?"
        url = url.replace(":generateContent", ":streamGenerateContent") + f"{sep}alt=sse"
    else:
        payload_dict["stream"] = True
        if compiled.provider in ("openai", "vllm"):
            payload_dict["stream_options"] = {"include_usage": True}

    stream_body = json.dumps(payload_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(url, data=stream_body, headers=headers, method="POST")
    t0 = time.perf_counter()
    ttft_ms: int | None = None
    chunks: list[str] = []
    reasoning_chunks: list[str] = []
    usage: dict[str, Any] = {}
    status = 200
    assembled_tool_calls: dict[int, dict[str, str]] = {}
    finished_tool_calls: list[ToolCall] = []

    try:
        with urllib.request.urlopen(req, timeout=endpoint.timeout_secs) as resp:
            status = int(getattr(resp, "status", 200))
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if compiled.provider in ("openai", "vllm"):
                    if isinstance(ev.get("usage"), dict):
                        usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        r_piece = delta.get("reasoning") or delta.get("reasoning_content")
                        if r_piece:
                            if ttft_ms is None:
                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                            reasoning_chunks.append(str(r_piece))
                        piece = delta.get("content")
                        if piece:
                            if ttft_ms is None:
                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                            chunks.append(str(piece))
                            if on_delta is not None:
                                on_delta(str(piece))
                        for tc_delta in delta.get("tool_calls") or []:
                            idx = int(tc_delta.get("index", 0))
                            slot = assembled_tool_calls.setdefault(
                                idx, {"id": f"call_{idx}", "name": "", "arguments": ""}
                            )
                            if tc_delta.get("id"):
                                slot["id"] = str(tc_delta["id"])
                            fn = tc_delta.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
                            if ttft_ms is None:
                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                elif compiled.provider == "anthropic":
                    ev_type = ev.get("type")
                    if ev_type == "message_start":
                        msg_usage = (ev.get("message") or {}).get("usage")
                        if isinstance(msg_usage, dict):
                            usage.update(msg_usage)
                    elif ev_type == "message_delta":
                        if isinstance(ev.get("usage"), dict):
                            usage.update(ev["usage"])
                    elif ev_type == "content_block_start":
                        cb = ev.get("content_block") or {}
                        if cb.get("type") == "tool_use":
                            idx = int(ev.get("index", len(assembled_tool_calls)))
                            assembled_tool_calls[idx] = {
                                "id": str(cb.get("id") or f"toolu_{idx}"),
                                "name": str(cb.get("name") or ""),
                                "arguments": "",
                            }
                    elif ev_type == "content_block_delta":
                        delta = ev.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta" and delta.get("text"):
                            if ttft_ms is None:
                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                            piece = str(delta["text"])
                            chunks.append(piece)
                            if on_delta is not None:
                                on_delta(piece)
                        elif dtype == "thinking_delta" and delta.get("thinking"):
                            if ttft_ms is None:
                                ttft_ms = int((time.perf_counter() - t0) * 1000)
                            reasoning_chunks.append(str(delta["thinking"]))
                        elif dtype == "input_json_delta" and delta.get("partial_json"):
                            idx = int(ev.get("index", 0))
                            slot = assembled_tool_calls.setdefault(
                                idx, {"id": f"toolu_{idx}", "name": "", "arguments": ""}
                            )
                            slot["arguments"] += str(delta["partial_json"])
                elif compiled.provider == "gemini":
                    if isinstance(ev.get("usageMetadata"), dict):
                        usage.update(ev["usageMetadata"])
                    candidates = ev.get("candidates") or []
                    if candidates:
                        parts_list = ((candidates[0].get("content") or {}).get("parts")) or []
                        for p in parts_list:
                            if not isinstance(p, dict):
                                continue
                            if p.get("text"):
                                if ttft_ms is None:
                                    ttft_ms = int((time.perf_counter() - t0) * 1000)
                                piece = str(p["text"])
                                chunks.append(piece)
                                if on_delta is not None:
                                    on_delta(piece)
                            if isinstance(p.get("functionCall"), dict):
                                fc = p["functionCall"]
                                args_dict, args_raw = _parse_json_args(fc.get("args"))
                                finished_tool_calls.append(
                                    ToolCall(
                                        id=f"gem_call_{len(finished_tool_calls)}",
                                        name=str(fc.get("name") or ""),
                                        arguments=args_dict,
                                        raw_arguments=args_raw,
                                    )
                                )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc

    for idx in sorted(assembled_tool_calls):
        slot = assembled_tool_calls[idx]
        args_dict, args_raw = _parse_json_args(slot["arguments"])
        finished_tool_calls.append(
            ToolCall(
                id=slot["id"],
                name=slot["name"],
                arguments=args_dict,
                raw_arguments=args_raw,
            )
        )

    latency_ms = int((time.perf_counter() - t0) * 1000)
    if ttft_ms is None:
        ttft_ms = latency_ms
    full_text = "".join(chunks)
    reasoning_text = "".join(reasoning_chunks) if reasoning_chunks else None

    if compiled.provider in ("openai", "vllm"):
        in_tok = int(usage.get("prompt_tokens", compiled.estimated_tokens))
        details = usage.get("prompt_tokens_details") or {}
        cached_tok = int(details.get("cached_tokens", 0))
        out_tok = int(usage.get("completion_tokens", max(1, len(full_text) // 4)))
    elif compiled.provider == "anthropic":
        cache_read = int(usage.get("cache_read_input_tokens", 0))
        cache_create = int(usage.get("cache_creation_input_tokens", 0))
        base_in = int(usage.get("input_tokens", 0))
        in_tok = (base_in + cache_read + cache_create) or compiled.estimated_tokens
        cached_tok = cache_read
        out_tok = int(usage.get("output_tokens", max(1, len(full_text) // 4)))
    else:
        in_tok = int(usage.get("promptTokenCount", compiled.estimated_tokens))
        cached_tok = int(usage.get("cachedContentTokenCount", 0))
        out_tok = int(usage.get("candidatesTokenCount", max(1, len(full_text) // 4)))

    return ProviderResponse(
        provider=compiled.provider,
        model=compiled.model,
        text=full_text,
        input_tokens=in_tok,
        cached_tokens=cached_tok,
        output_tokens=out_tok,
        latency_ms=latency_ms,
        status_code=status,
        raw={"streamed_chunks": len(chunks), "usage": usage},
        request_url=url,
        request_headers=headers,
        ttft_ms=ttft_ms,
        tool_calls=tuple(finished_tool_calls),
        reasoning_text=reasoning_text,
    )


@dataclass
class SessionStepResult:
    """Full audit record of one end-to-end `AdaptiveSession.step()` invocation."""

    step_index: int
    decision: RoutingDecision
    compiled: CompiledRequest | None
    response: ProviderResponse | None
    compaction: CompactionResult | None
    verified: bool
    escalated_retry: bool
    trace: list[str]


class AdaptiveSession:
    """End-to-end prefix-cache-safe agent runner uniting all `ctxir` phases.

    Pipeline executed on every `.step(...)`:
      1. Append user turn & optional ephemeral tail metadata (`ContextFrame`)
      2. Optional static lint gate (`frame.lint()`)
      3. Optional prefix-cache-aware auto-compaction (`frame.compact()`)
      4. Adaptive model-tier selection (`EscalationRouter.decide()`)
      5. Wire compilation (`decision.compile_for_frame()`)
      6. Live/mock HTTP execution (`execute_compiled()`)
      7. Optional output verification with automatic escalation retry
      8. Record `StepOutcome` in `ExecutionTracker` & update warm KV-cache tracker
    """

    def __init__(
        self,
        frame: ContextFrame,
        router: EscalationRouter,
        tracker: ExecutionTracker,
        endpoints: dict[str, ProviderEndpoint],
        *,
        transport: HttpTransport | None = None,
        budget_policy: BudgetPolicy | None = None,
        compaction_strategy: CompactionStrategy | None = None,
        pricing_for_budget: PricingModel | None = None,
        strict_lint: bool = False,
        kv_capacity_tokens: int = 500_000,
        stream: bool = False,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self.frame = frame
        self.router = router
        self.tracker = tracker
        self.endpoints = dict(endpoints)
        self.transport: HttpTransport = transport if transport is not None else StdlibHttpTransport()
        self.budget_policy = budget_policy
        self.compaction_strategy = (
            compaction_strategy or CompactionStrategy.checkpoint_batch(batch_size=4, keep_recent=2)
        )
        self.pricing_for_budget = pricing_for_budget or PricingModel.vllm_cluster()
        self.strict_lint = strict_lint
        self.stream = stream
        self.trace_recorder = trace_recorder
        self._tier_simulators: dict[str, PrefixCacheSimulator] = {}
        self._last_frame_by_tier: dict[str, ContextFrame] = {}
        self._kv_capacity_tokens = kv_capacity_tokens
        self._last_warm_tier: str | None = None
        self.step_log: list[SessionStepResult] = []

    def _predict_warm_hit_ratio(self, tier: str | None, frame: ContextFrame) -> float:
        if tier is None:
            return 0.0
        prev = self._last_frame_by_tier.get(tier)
        if prev is None:
            return 0.0
        return prev.compare_prefix(frame).prefix_hit_ratio

    def _simulate_warm_cache(self, tier: str, frame: ContextFrame) -> float:
        sim = self._tier_simulators.get(tier)
        if sim is None:
            sim = PrefixCacheSimulator(capacity_tokens=self._kv_capacity_tokens)
            self._tier_simulators[tier] = sim
        res = sim.eval_request(frame)
        self._last_frame_by_tier[tier] = frame
        return res.cache_hit_ratio

    def step(
        self,
        turn_id: str,
        user_message: str,
        *,
        complexity_score: float = 0.25,
        requires_tools: bool = False,
        ephemeral_id: str | None = None,
        ephemeral_text: str | None = None,
        max_tokens: int = 256,
        verifier: Callable[[str], bool] | None = None,
        auto_retry_on_verify_fail: bool = True,
        assistant_turn_id: str | None = None,
    ) -> SessionStepResult:
        trace: list[str] = []
        step_index = len(self.step_log)

        # 1. Append user turn & optional volatile ephemeral block at the tail
        working = self.frame.with_turn(turn_id, "user", user_message)
        if ephemeral_id is not None and ephemeral_text is not None:
            working = working.upsert_ephemeral(ephemeral_id, ephemeral_text)
        trace.append(
            f"1. frame updated: blocks={len(working)}, est_tokens={working.estimated_tokens()}, "
            f"stable_hash={working.stable_prefix_hash()[:12] if working.stable_prefix_hash() else 'none'}"
        )

        # 2. Optional static lint gate
        lint_rep = working.lint()
        if lint_rep.has_errors:
            trace.append(f"2. lint detected {len(lint_rep)} finding(s) with errors")
            if self.strict_lint:
                raise ValueError(
                    f"strict_lint blocked dispatch: {[f.code for f in lint_rep.findings]}"
                )
        else:
            trace.append(f"2. lint clean (errors=0, findings={len(lint_rep)})")

        # 3. Optional budget-aware auto-compaction
        compaction: CompactionResult | None = None
        if self.budget_policy is not None:
            chk = working.check_budget(self.budget_policy, self.pricing_for_budget)
            if not chk.within_budget:
                compaction = working.compact(
                    self.budget_policy, self.compaction_strategy, self.pricing_for_budget
                )
                working = compaction.frame
                trace.append(
                    f"3. auto-compacted {compaction.before_tokens}->{compaction.after_tokens} tok "
                    f"(preserved {compaction.preserved_prefix_blocks} prefix blocks)"
                )
            else:
                trace.append(f"3. budget ok ({chk.estimated_tokens} tok)")

        # 4-7. Route, compile, execute, and optionally escalate-retry on verification failure
        escalated_retry = False
        attempt = 0
        last_decision: RoutingDecision | None = None
        last_compiled: CompiledRequest | None = None
        last_response: ProviderResponse | None = None
        verified = True

        while True:
            predicted_hit = self._predict_warm_hit_ratio(self._last_warm_tier, working)
            signals = TaskSignals(
                complexity_score=complexity_score,
                requires_tools=requires_tools,
                verification_failed=(attempt > 0),
                cached_tier=self._last_warm_tier,
                cached_prefix_ratio=predicted_hit,
            )
            decision = self.router.decide(working, signals, self.tracker)
            last_decision = decision
            trace.append(
                f"4.{attempt + 1}. routed: {decision.action} -> "
                f"{decision.selected_model} ({decision.selected_tier}) [{decision.reason}]"
            )

            if not decision.can_execute:
                self.frame = working
                result = SessionStepResult(
                    step_index=step_index,
                    decision=decision,
                    compiled=None,
                    response=None,
                    compaction=compaction,
                    verified=False,
                    escalated_retry=escalated_retry,
                    trace=trace,
                )
                self.step_log.append(result)
                return result

            compiled = decision.compile_for_frame(working, max_tokens=max_tokens)
            assert compiled is not None
            last_compiled = compiled

            provider = decision.selected_provider
            assert provider is not None
            if provider not in self.endpoints:
                raise KeyError(f"no ProviderEndpoint configured for provider `{provider}`")
            endpoint = self.endpoints[provider]

            if self.stream and provider in ("openai", "vllm"):
                resp = execute_compiled_stream(compiled, endpoint, transport=self.transport)
            else:
                resp = execute_compiled(compiled, endpoint, transport=self.transport)
            last_response = resp

            selected_tier = decision.selected_tier or "fast"
            sim_hit = self._simulate_warm_cache(selected_tier, working)
            reported_cached = resp.cached_tokens if resp.cached_tokens > 0 else int(
                resp.input_tokens * sim_hit
            )

            verified = True if verifier is None else bool(verifier(resp.text))
            ttft_part = f"ttft={resp.ttft_ms}ms, " if resp.ttft_ms is not None else ""
            trace.append(
                f"5.{attempt + 1}. executed {resp.model}: {ttft_part}{resp.latency_ms}ms, "
                f"in={resp.input_tokens} (cached~{reported_cached}), out={resp.output_tokens}, "
                f"verified={verified}"
            )

            outcome = StepOutcome(
                resp.model,
                selected_tier,
                input_tokens=resp.input_tokens,
                cached_tokens=reported_cached,
                output_tokens=resp.output_tokens,
                cost_usd=decision.estimated_cost_usd,
                latency_ms=resp.latency_ms,
                succeeded=verified,
                error_kind=None if verified else "verification_failed",
            )
            state_after = self.tracker.record_step(outcome)
            self._last_warm_tier = selected_tier
            if self.trace_recorder is not None:
                self.trace_recorder.record(
                    "session_step",
                    model=resp.model,
                    provider=provider,
                    tier=selected_tier,
                    action=decision.action,
                    stable_prefix_hash=working.stable_prefix_hash(),
                    input_tokens=resp.input_tokens,
                    cached_tokens=reported_cached,
                    output_tokens=resp.output_tokens,
                    ttft_ms=resp.ttft_ms,
                    latency_ms=resp.latency_ms,
                    cost_usd=decision.estimated_cost_usd,
                    budget_pressure=state_after.budget_pressure,
                    verified=verified,
                    attributes={"turn_id": turn_id, "attempt": attempt + 1},
                )

            if verified or not auto_retry_on_verify_fail or attempt >= 1:
                break
            if not self.tracker.state().can_continue:
                break
            escalated_retry = True
            attempt += 1

        if last_response is not None:
            asst_id = assistant_turn_id or f"{turn_id}-reply"
            working = working.with_turn(asst_id, "assistant", last_response.text)

        self.frame = working
        assert last_decision is not None
        result = SessionStepResult(
            step_index=step_index,
            decision=last_decision,
            compiled=last_compiled,
            response=last_response,
            compaction=compaction,
            verified=verified,
            escalated_retry=escalated_retry,
            trace=trace,
        )
        self.step_log.append(result)
        return result


class AsyncAdaptiveSession:
    """Async wrapper around [`AdaptiveSession`] for `asyncio` agent pipelines."""

    def __init__(self, inner: AdaptiveSession) -> None:
        self._inner = inner

    @property
    def frame(self) -> ContextFrame:
        return self._inner.frame

    @property
    def tracker(self) -> ExecutionTracker:
        return self._inner.tracker

    @property
    def step_log(self) -> list[SessionStepResult]:
        return self._inner.step_log

    async def step(self, turn_id: str, user_message: str, **kwargs: Any) -> SessionStepResult:
        return await asyncio.to_thread(self._inner.step, turn_id, user_message, **kwargs)


__all__: Sequence[str] = [
    "AdaptiveSession",
    "AsyncAdaptiveSession",
    "AsyncHttpTransport",
    "AsyncStdlibHttpTransport",
    "HttpTransport",
    "MockHttpTransport",
    "ProviderEndpoint",
    "ProviderResponse",
    "SessionStepResult",
    "StdlibHttpTransport",
    "ToolCall",
    "async_execute_compiled",
    "build_wire_request",
    "execute_compiled",
    "execute_compiled_stream",
    "parse_provider_response",
]
