"""Zero-dependency model adapters (`Model`, `HybridModel`, `MockModel`) for `ctxir-flow`.

Speaks directly to Ollama (`/api/chat` & `/v1/chat/completions`), OpenAI/DeepSeek/vLLM/OpenRouter,
Anthropic Messages, or a running `ctxir-proxy` using only Python stdlib + `ctxir`.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import ctxir


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelResponse:
    text: str
    model: str
    provider: str
    tool_calls: tuple[ToolCallRequest, ...] = ()
    prompt_tokens: int = 0
    cached_tokens: int | None = None
    completion_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    spillover_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class BaseModel:
    """Protocol base for all `ctxir-flow` model backends."""

    model_name: str = "default"
    provider_name: str = "openai"

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> ModelResponse:
        raise NotImplementedError

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Iterator[tuple[str, ModelResponse | None]]:
        """Yield `(delta_text, None)` chunks followed by a final `("", ModelResponse)`."""
        resp = self.complete(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_headers=extra_headers,
        )
        if resp.text:
            yield resp.text, None
        yield "", resp


def _parse_openai_response(data: dict[str, Any], default_model: str, provider: str, ms: float) -> ModelResponse:
    choices = data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else {}
    text = str(msg.get("content") or "")
    tcs: list[ToolCallRequest] = []
    for raw_tc in msg.get("tool_calls") or []:
        if isinstance(raw_tc, dict):
            fn = raw_tc.get("function") or {}
            args = fn.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, sort_keys=True)
            tcs.append(
                ToolCallRequest(
                    id=str(raw_tc.get("id") or f"call_{len(tcs) + 1}"),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                )
            )
    usage = data.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct_out = int(usage.get("completion_tokens") or 0)
    cached: int | None = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        cached = int(details["cached_tokens"])
    elif isinstance(usage.get("prompt_cache_hit_tokens"), int):
        cached = int(usage["prompt_cache_hit_tokens"])
    return ModelResponse(
        text=text,
        model=str(data.get("model") or default_model),
        provider=provider,
        tool_calls=tuple(tcs),
        prompt_tokens=pt,
        cached_tokens=cached,
        completion_tokens=ct_out,
        latency_ms=round(ms, 2),
        raw=data,
    )


def _normalize_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize OpenAI-format tool-call messages for Ollama's native `/api/chat` schema.

    Ollama `/api/chat` requires `assistant.tool_calls[].function.arguments` to be a JSON
    object (`dict`), not a JSON-encoded string, and `content` to be a string (not `null`).
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        nm: dict[str, Any] = {
            "role": str(m.get("role") or "user"),
            "content": str(m.get("content") or ""),
        }
        if m.get("tool_calls"):
            fixed_tcs: list[dict[str, Any]] = []
            for tc in m["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                fixed_tcs.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": parsed_args,
                        },
                    }
                )
            if fixed_tcs:
                nm["tool_calls"] = fixed_tcs
        if m.get("tool_name"):
            nm["tool_name"] = str(m["tool_name"])
        out.append(nm)
    return out


def _parse_ollama_chat_response(data: dict[str, Any], default_model: str, ms: float) -> ModelResponse:
    msg = data.get("message") or {}
    text = str(msg.get("content") or "")
    tcs: list[ToolCallRequest] = []
    for idx, raw_tc in enumerate(msg.get("tool_calls") or [], start=1):
        if isinstance(raw_tc, dict):
            fn = raw_tc.get("function") or {}
            args = fn.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, sort_keys=True)
            tcs.append(
                ToolCallRequest(
                    id=str(raw_tc.get("id") or f"ollama_call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                )
            )
    pt = int(data.get("prompt_eval_count") or 0)
    ct_out = int(data.get("eval_count") or 0)
    return ModelResponse(
        text=text,
        model=str(data.get("model") or default_model),
        provider="ollama",
        tool_calls=tuple(tcs),
        prompt_tokens=pt,
        cached_tokens=None,
        completion_tokens=ct_out,
        latency_ms=round(ms, 2),
        raw=data,
    )


def _parse_anthropic_response(data: dict[str, Any], default_model: str, ms: float) -> ModelResponse:
    parts: list[str] = []
    tcs: list[ToolCallRequest] = []
    for blk in data.get("content") or []:
        if not isinstance(blk, dict):
            continue
        if blk.get("type") == "text":
            parts.append(str(blk.get("text") or ""))
        elif blk.get("type") == "tool_use":
            tcs.append(
                ToolCallRequest(
                    id=str(blk.get("id") or f"tu_{len(tcs) + 1}"),
                    name=str(blk.get("name") or ""),
                    arguments=json.dumps(blk.get("input") or {}, sort_keys=True),
                )
            )
    usage = data.get("usage") or {}
    base_in = int(usage.get("input_tokens") or 0)
    cr = int(usage.get("cache_read_input_tokens") or 0)
    cw = int(usage.get("cache_creation_input_tokens") or 0)
    total_in = base_in + cr + cw
    cached = cr if ("cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage) else None
    return ModelResponse(
        text="\n".join(parts).strip(),
        model=str(data.get("model") or default_model),
        provider="anthropic",
        tool_calls=tuple(tcs),
        prompt_tokens=total_in,
        cached_tokens=cached,
        completion_tokens=int(usage.get("output_tokens") or 0),
        latency_ms=round(ms, 2),
        raw=data,
    )


class Model(BaseModel):
    """Concrete HTTP LLM client supporting Ollama, OpenAI-compatible, Anthropic, and `ctxir-proxy`."""

    def __init__(
        self,
        model: str,
        *,
        provider: str = "openai",
        base_url: str = "http://127.0.0.1:11434",
        api_key: str | None = None,
        timeout_s: float = 120.0,
        num_ctx: int | None = None,
    ) -> None:
        self.model_name = model
        self.provider_name = provider.lower()
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.num_ctx = num_ctx

    @classmethod
    def ollama(
        cls,
        model: str = "lfm3:latest",
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
        num_ctx: int | None = None,
    ) -> Model:
        return cls(model, provider="ollama", base_url=base_url, timeout_s=timeout_s, num_ctx=num_ctx)

    @classmethod
    def openai(
        cls,
        model: str = "gpt-4o-mini",
        *,
        base_url: str = "https://api.openai.com",
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ) -> Model:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        return cls(model, provider="openai", base_url=base_url, api_key=key, timeout_s=timeout_s)

    @classmethod
    def anthropic(
        cls,
        model: str = "claude-sonnet-4-5",
        *,
        base_url: str = "https://api.anthropic.com",
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ) -> Model:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        return cls(model, provider="anthropic", base_url=base_url, api_key=key, timeout_s=timeout_s)

    @classmethod
    def proxy(
        cls,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:8787",
        api_key: str | None = None,
        provider: str = "openai",
        timeout_s: float = 120.0,
    ) -> Model:
        return cls(model, provider=provider, base_url=base_url, api_key=api_key, timeout_s=timeout_s)

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> ModelResponse:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)

        if self.provider_name == "ollama":
            url = f"{self.base_url}/api/chat"
            opts: dict[str, Any] = {"temperature": temperature}
            if max_tokens is not None:
                opts["num_predict"] = int(max_tokens)
            if self.num_ctx is not None:
                opts["num_ctx"] = int(self.num_ctx)
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": _normalize_ollama_messages(messages),
                "stream": False,
                "options": opts,
            }
            if tools:
                payload["tools"] = tools
        elif self.provider_name == "anthropic":
            url = f"{self.base_url}/v1/messages"
            if self.api_key:
                headers["x-api-key"] = self.api_key
            headers.setdefault("anthropic-version", "2023-06-01")
            sys_parts: list[str] = []
            chat_msgs: list[dict[str, Any]] = []
            for m in messages:
                if m.get("role") == "system":
                    sys_parts.append(str(m.get("content") or ""))
                else:
                    chat_msgs.append(m)
            payload = {
                "model": self.model_name,
                "max_tokens": int(max_tokens or 1024),
                "temperature": temperature,
                "messages": chat_msgs,
            }
            if sys_parts:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": "\n\n".join(sys_parts),
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            if tools:
                payload["tools"] = [
                    {
                        "name": t["function"]["name"],
                        "description": t["function"].get("description", ""),
                        "input_schema": t["function"].get("parameters", {"type": "object"}),
                    }
                    for t in tools
                    if isinstance(t, dict) and isinstance(t.get("function"), dict)
                ]
        else:
            url = (
                f"{self.base_url}/chat/completions"
                if self.base_url.endswith("/v1")
                else f"{self.base_url}/v1/chat/completions"
            )
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "stream": False,
            }
            if max_tokens is not None:
                payload["max_tokens"] = int(max_tokens)
            if tools:
                payload["tools"] = tools

        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw_text = resp.read().decode("utf-8")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
        parsed = json.loads(raw_text)
        if self.provider_name == "ollama":
            out = _parse_ollama_chat_response(parsed, self.model_name, elapsed_ms)
        elif self.provider_name == "anthropic":
            out = _parse_anthropic_response(parsed, self.model_name, elapsed_ms)
        else:
            out = _parse_openai_response(parsed, self.model_name, self.provider_name, elapsed_ms)
        spill = resp_hdrs.get("x-ctxir-spillover")
        if spill:
            return ModelResponse(
                text=out.text,
                model=out.model,
                provider=out.provider,
                tool_calls=out.tool_calls,
                prompt_tokens=out.prompt_tokens,
                cached_tokens=out.cached_tokens,
                completion_tokens=out.completion_tokens,
                latency_ms=out.latency_ms,
                spillover_reason=spill,
                raw=out.raw,
            )
        return out

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Iterator[tuple[str, ModelResponse | None]]:
        """Stream live token deltas & measure real Time-To-First-Token (`ttft_ms`)."""
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)

        if self.provider_name == "ollama":
            url = f"{self.base_url}/api/chat"
            opts: dict[str, Any] = {"temperature": temperature}
            if max_tokens is not None:
                opts["num_predict"] = int(max_tokens)
            if self.num_ctx is not None:
                opts["num_ctx"] = int(self.num_ctx)
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": _normalize_ollama_messages(messages),
                "stream": True,
                "options": opts,
            }
            if tools:
                payload["tools"] = tools
        elif self.provider_name == "anthropic":
            url = f"{self.base_url}/v1/messages"
            if self.api_key:
                headers["x-api-key"] = self.api_key
            headers.setdefault("anthropic-version", "2023-06-01")
            sys_parts: list[str] = []
            chat_msgs: list[dict[str, Any]] = []
            for m in messages:
                if m.get("role") == "system":
                    sys_parts.append(str(m.get("content") or ""))
                else:
                    chat_msgs.append(m)
            payload = {
                "model": self.model_name,
                "max_tokens": int(max_tokens or 1024),
                "temperature": temperature,
                "messages": chat_msgs,
                "stream": True,
            }
            if sys_parts:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": "\n\n".join(sys_parts),
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            if tools:
                payload["tools"] = [
                    {
                        "name": t["function"]["name"],
                        "description": t["function"].get("description", ""),
                        "input_schema": t["function"].get("parameters", {"type": "object"}),
                    }
                    for t in tools
                    if isinstance(t, dict) and isinstance(t.get("function"), dict)
                ]
        else:
            url = (
                f"{self.base_url}/chat/completions"
                if self.base_url.endswith("/v1")
                else f"{self.base_url}/v1/chat/completions"
            )
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if max_tokens is not None:
                payload["max_tokens"] = int(max_tokens)
            if tools:
                payload["tools"] = tools

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        tcs: list[ToolCallRequest] = []
        tc_acc: dict[int, dict[str, str]] = {}
        pt = 0
        ct_out = 0
        cached: int | None = None
        final_model = self.model_name
        last_raw: dict[str, Any] = {}

        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if self.provider_name == "ollama":
                    try:
                        evt = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    last_raw = evt
                    if evt.get("model"):
                        final_model = str(evt["model"])
                    msg = evt.get("message") or {}
                    delta = str(msg.get("content") or "")
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        chunks.append(delta)
                        yield delta, None
                    elif msg.get("thinking") and ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    for idx, raw_tc in enumerate(msg.get("tool_calls") or [], start=1):
                        if isinstance(raw_tc, dict):
                            fn = raw_tc.get("function") or {}
                            args = fn.get("arguments", {})
                            if not isinstance(args, str):
                                args = json.dumps(args, sort_keys=True)
                            tcs.append(
                                ToolCallRequest(
                                    id=str(raw_tc.get("id") or f"ollama_call_{len(tcs) + idx}"),
                                    name=str(fn.get("name") or ""),
                                    arguments=args,
                                )
                            )
                    if evt.get("done"):
                        pt = int(evt.get("prompt_eval_count") or pt)
                        ct_out = int(evt.get("eval_count") or ct_out)
                elif self.provider_name == "anthropic":
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if not body or body == "[DONE]":
                        continue
                    try:
                        evt = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    last_raw = evt
                    etype = evt.get("type")
                    if etype == "message_start":
                        m_obj = evt.get("message") or {}
                        if m_obj.get("model"):
                            final_model = str(m_obj["model"])
                        usage = m_obj.get("usage") or {}
                        cr = int(usage.get("cache_read_input_tokens") or 0)
                        cw = int(usage.get("cache_creation_input_tokens") or 0)
                        pt = int(usage.get("input_tokens") or 0) + cr + cw
                        if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
                            cached = cr
                    elif etype == "content_block_delta":
                        delta_obj = evt.get("delta") or {}
                        if delta_obj.get("type") == "text_delta":
                            delta = str(delta_obj.get("text") or "")
                            if delta:
                                if ttft_ms is None:
                                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                                chunks.append(delta)
                                yield delta, None
                    elif etype == "message_delta":
                        usage = evt.get("usage") or {}
                        if "output_tokens" in usage:
                            ct_out = int(usage.get("output_tokens") or ct_out)
                else:
                    if not line.startswith("data:"):
                        continue
                    body = line[5:].strip()
                    if not body or body == "[DONE]":
                        continue
                    try:
                        evt = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    last_raw = evt
                    if evt.get("model"):
                        final_model = str(evt["model"])
                    choices = evt.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta_obj = choices[0].get("delta") or {}
                        delta = str(delta_obj.get("content") or "")
                        if delta:
                            if ttft_ms is None:
                                ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            chunks.append(delta)
                            yield delta, None
                        for raw_tc in delta_obj.get("tool_calls") or []:
                            if not isinstance(raw_tc, dict):
                                continue
                            idx = int(raw_tc.get("index", 0))
                            entry = tc_acc.setdefault(idx, {"id": f"call_{idx + 1}", "name": "", "arguments": ""})
                            if raw_tc.get("id"):
                                entry["id"] = str(raw_tc["id"])
                            fn = raw_tc.get("function") or {}
                            if fn.get("name"):
                                entry["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["arguments"] += str(fn["arguments"])
                    usage = evt.get("usage")
                    if isinstance(usage, dict):
                        pt = int(usage.get("prompt_tokens") or pt)
                        ct_out = int(usage.get("completion_tokens") or ct_out)
                        details = usage.get("prompt_tokens_details")
                        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                            cached = int(details["cached_tokens"])
                        elif isinstance(usage.get("prompt_cache_hit_tokens"), int):
                            cached = int(usage["prompt_cache_hit_tokens"])

        for idx in sorted(tc_acc.keys()):
            e = tc_acc[idx]
            if e["name"]:
                tcs.append(ToolCallRequest(id=e["id"], name=e["name"], arguments=e["arguments"] or "{}"))

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if ttft_ms is None:
            ttft_ms = elapsed_ms
        yield "", ModelResponse(
            text="".join(chunks),
            model=final_model,
            provider=self.provider_name,
            tool_calls=tuple(tcs),
            prompt_tokens=pt,
            cached_tokens=cached,
            completion_tokens=ct_out,
            latency_ms=elapsed_ms,
            ttft_ms=ttft_ms,
            spillover_reason=resp_hdrs.get("x-ctxir-spillover"),
            raw=last_raw,
        )


class HybridModel(BaseModel):
    """Automatic local-first -> cloud spillover model backed by `ctxir` compaction & token guard.

    Keeps short/cheap turns free on `local` (e.g. Ollama `lfm3:latest`) and automatically spills
    oversized contexts (`> spillover_above_tokens`) or local errors (`502`/`503`/unreachable)
    to `cloud` (e.g. `deepseek-v4.1-flash:1214-cloud` or `gpt-4o`).
    """

    def __init__(
        self,
        *,
        local: BaseModel,
        cloud: BaseModel,
        spillover_above_tokens: int = 3000,
        compact_tool_chars: int = 600,
    ) -> None:
        self.local = local
        self.cloud = cloud
        self.spillover_above_tokens = int(spillover_above_tokens)
        self.compact_tool_chars = int(compact_tool_chars)
        self.model_name = local.model_name
        self.provider_name = local.provider_name

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> ModelResponse:
        work_msgs = messages
        if self.compact_tool_chars > 0:
            work_msgs, _, _ = ctxir.compact_tool_outputs_checkpoint(
                messages, max_tool_chars=self.compact_tool_chars
            )
        est_toks = ctxir.estimate_messages_tokens(work_msgs)
        if self.spillover_above_tokens > 0 and est_toks > self.spillover_above_tokens:
            res = self.cloud.complete(
                work_msgs,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_headers=extra_headers,
            )
            return ModelResponse(
                text=res.text,
                model=res.model,
                provider=res.provider,
                tool_calls=res.tool_calls,
                prompt_tokens=res.prompt_tokens,
                cached_tokens=res.cached_tokens,
                completion_tokens=res.completion_tokens,
                latency_ms=res.latency_ms,
                spillover_reason="context_overflow",
                raw=res.raw,
            )

        try:
            return self.local.complete(
                work_msgs,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_headers=extra_headers,
            )
        except Exception:
            res = self.cloud.complete(
                work_msgs,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_headers=extra_headers,
            )
            return ModelResponse(
                text=res.text,
                model=res.model,
                provider=res.provider,
                tool_calls=res.tool_calls,
                prompt_tokens=res.prompt_tokens,
                cached_tokens=res.cached_tokens,
                completion_tokens=res.completion_tokens,
                latency_ms=res.latency_ms,
                ttft_ms=res.ttft_ms,
                spillover_reason="upstream_error",
                raw=res.raw,
            )

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Iterator[tuple[str, ModelResponse | None]]:
        work_msgs = messages
        if self.compact_tool_chars > 0:
            work_msgs, _, _ = ctxir.compact_tool_outputs_checkpoint(
                messages, max_tool_chars=self.compact_tool_chars
            )
        est_toks = ctxir.estimate_messages_tokens(work_msgs)
        if self.spillover_above_tokens > 0 and est_toks > self.spillover_above_tokens:
            for delta, final in self.cloud.stream_complete(
                work_msgs,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_headers=extra_headers,
            ):
                if final is not None:
                    yield "", ModelResponse(
                        text=final.text,
                        model=final.model,
                        provider=final.provider,
                        tool_calls=final.tool_calls,
                        prompt_tokens=final.prompt_tokens,
                        cached_tokens=final.cached_tokens,
                        completion_tokens=final.completion_tokens,
                        latency_ms=final.latency_ms,
                        ttft_ms=final.ttft_ms,
                        spillover_reason="context_overflow",
                        raw=final.raw,
                    )
                else:
                    yield delta, None
            return

        emitted_any = False
        try:
            for delta, final in self.local.stream_complete(
                work_msgs,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_headers=extra_headers,
            ):
                if delta:
                    emitted_any = True
                yield delta, final
        except Exception:
            if emitted_any:
                raise
            for delta, final in self.cloud.stream_complete(
                work_msgs,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_headers=extra_headers,
            ):
                if final is not None:
                    yield "", ModelResponse(
                        text=final.text,
                        model=final.model,
                        provider=final.provider,
                        tool_calls=final.tool_calls,
                        prompt_tokens=final.prompt_tokens,
                        cached_tokens=final.cached_tokens,
                        completion_tokens=final.completion_tokens,
                        latency_ms=final.latency_ms,
                        ttft_ms=final.ttft_ms,
                        spillover_reason="upstream_error",
                        raw=final.raw,
                    )
                else:
                    yield delta, None


class MockModel(BaseModel):
    """Deterministic zero-cost mock model for unit testing and CI replay."""

    def __init__(
        self,
        responses: list[str | ModelResponse] | None = None,
        *,
        handler: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], str | ModelResponse] | None = None,
        model: str = "mock-model",
        provider: str = "mock",
    ) -> None:
        self.model_name = model
        self.provider_name = provider
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> ModelResponse:
        self.calls.append({"messages": messages, "tools": tools, "extra_headers": extra_headers})
        est_pt = ctxir.estimate_messages_tokens(messages)
        if self._handler is not None:
            raw_res = self._handler(messages, tools)
        elif self._responses:
            raw_res = self._responses.pop(0)
        else:
            raw_res = "ok"

        if isinstance(raw_res, ModelResponse):
            return raw_res
        return ModelResponse(
            text=str(raw_res),
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=est_pt,
            cached_tokens=max(0, int(est_pt * 0.85)) if len(self.calls) > 1 else 0,
            completion_tokens=max(1, len(str(raw_res)) // 4),
            latency_ms=1.0,
            ttft_ms=0.4,
        )

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Iterator[tuple[str, ModelResponse | None]]:
        resp = self.complete(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_headers=extra_headers,
        )
        if resp.text:
            tokens = resp.text.split(" ")
            for i, tok in enumerate(tokens):
                yield (tok if i == 0 else " " + tok), None
        yield "", resp
