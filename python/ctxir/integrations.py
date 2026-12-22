"""Phase 13: Zero-Dependency Drop-In SDK & Framework Integrations.

Provides 2-line drop-in wrappers for existing applications built on:
  - OpenAI Python SDK (`OpenAI` / `AsyncOpenAI` — both Chat Completions & Responses API)
  - Anthropic Python SDK (`Anthropic` / `AsyncAnthropic` — `messages.create` with automatic
    4-breakpoint `cache_control` + `anthropic-beta` header injection)
  - LangChain / LangGraph (`CtxirLangChainRunnable` with LCEL `|` pipe support &
    `BaseMessage` duck-typing)
  - OpenAI Agents SDK / custom agent runners (`CtxirAgentsHook`)

All integrations are duck-typed with zero third-party imports so `ctxir` remains completely
dependency-free regardless of which SDKs are installed in the host environment.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Sequence

from ctxir._core import BudgetPolicy, CompactionStrategy, PricingModel, ToolDef
from ctxir.adapters import ContextMiddleware, MiddlewareAudit, _extract_content_text
from ctxir.telemetry import TraceRecorder

# Map LangChain message `.type` strings to canonical OpenAI/ctxir roles.
_LC_TYPE_TO_ROLE: dict[str, str] = {
    "system": "system",
    "human": "user",
    "user": "user",
    "ai": "assistant",
    "assistant": "assistant",
    "tool": "tool",
    "function": "tool",
}


def _coerce_message_dict(msg: Any) -> dict[str, Any]:
    """Convert a dict, tuple `(role, content)`, or LangChain `BaseMessage`-like object
    into a standard `{"role": ..., "content": ...}` dictionary."""
    if isinstance(msg, dict):
        return dict(msg)
    if isinstance(msg, (tuple, list)) and len(msg) == 2:
        raw_role = str(msg[0]).lower()
        return {
            "role": _LC_TYPE_TO_ROLE.get(raw_role, raw_role),
            "content": msg[1],
        }
    # Duck-typed LangChain / PydanticAI / SDK message object
    raw_type = getattr(msg, "type", None) or getattr(msg, "role", "user")
    role = _LC_TYPE_TO_ROLE.get(str(raw_type).lower(), "user")
    out: dict[str, Any] = {
        "role": role,
        "content": getattr(msg, "content", ""),
    }
    tool_call_id = getattr(msg, "tool_call_id", None) or getattr(msg, "tool_use_id", None)
    if tool_call_id is not None:
        out["tool_call_id"] = str(tool_call_id)
    name = getattr(msg, "name", None)
    if name is not None:
        out["name"] = str(name)
    return out


def langchain_messages_to_dicts(messages: Any) -> list[dict[str, Any]]:
    """Normalize a LangChain `PromptValue`, list of `BaseMessage`s, `(role, text)` tuples,
    or OpenAI-style message dicts into standard message dictionaries."""
    if hasattr(messages, "to_messages") and callable(messages.to_messages):
        messages = messages.to_messages()
    elif isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    return [_coerce_message_dict(m) for m in messages]


def _normalize_responses_input(
    instructions: str | None,
    input_data: Any,
) -> list[dict[str, Any]]:
    """Convert OpenAI Responses API `(instructions, input)` into message dicts for `ctxir`."""
    msgs: list[dict[str, Any]] = []
    if instructions:
        msgs.append({"role": "system", "content": str(instructions)})
    if isinstance(input_data, str):
        msgs.append({"role": "user", "content": input_data})
    elif isinstance(input_data, Sequence):
        for item in input_data:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                if item.get("type") == "function_call_output":
                    msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": item.get("call_id"),
                            "content": str(item.get("output", "")),
                        }
                    )
                else:
                    msgs.append(_coerce_message_dict(item))
            else:
                msgs.append(_coerce_message_dict(item))
    elif input_data is not None:
        msgs.append({"role": "user", "content": str(input_data)})
    return msgs


def _normalize_anthropic_messages(
    system: Any,
    messages: Sequence[Any],
) -> list[dict[str, Any]]:
    """Convert Anthropic `messages.create(system=..., messages=...)` arguments into standard dicts."""
    combined: list[dict[str, Any]] = []
    if system:
        sys_text = _extract_content_text(system)
        if sys_text:
            combined.append({"role": "system", "content": sys_text})
    for msg in messages:
        d = _coerce_message_dict(msg)
        # Flatten Anthropic tool_result blocks into tool turns when present
        content = d.get("content")
        if isinstance(content, list) and content and all(
            isinstance(item, dict) and item.get("type") == "tool_result" for item in content
        ):
            for item in content:
                combined.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("tool_use_id"),
                        "content": _extract_content_text(item.get("content", "")),
                    }
                )
        else:
            combined.append(d)
    return combined


def _record_audit_trace(
    middleware: ContextMiddleware,
    audit: MiddlewareAudit,
    *,
    event_name: str,
    provider: str,
) -> None:
    if middleware.trace_recorder is not None:
        middleware.trace_recorder.record(
            event_name,
            model=audit.compiled.model,
            provider=provider,
            action="auto_healed" if audit.extracted_volatile_lines else "passthrough",
            stable_prefix_hash=audit.frame.stable_prefix_hash(),
            verified=not audit.lint_report.has_errors,
            attributes={
                "extracted_volatile_count": len(audit.extracted_volatile_lines),
                "simulated_cache_hit_ratio": audit.simulated_cache_hit_ratio,
                "cache_breakpoints_placed": audit.compiled.cache_breakpoints_placed,
            },
        )


def _merge_extra_headers(
    kwargs: dict[str, Any],
    compiled_headers: dict[str, str],
) -> None:
    if not compiled_headers:
        return
    existing = dict(kwargs.get("extra_headers") or {})
    merged = dict(compiled_headers)
    merged.update(existing)
    kwargs["extra_headers"] = merged


class _OpenAIChatCompletionsProxy:
    def __init__(self, target: Any, parent: CtxirOpenAIClient) -> None:
        self._target = target
        self._parent = parent

    def create(
        self,
        *,
        messages: Sequence[Any],
        model: str | None = None,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> Any:
        norm_msgs = [_coerce_message_dict(m) for m in messages]
        audit = self._parent.middleware.prepare(
            norm_msgs,
            tools=tools,
            model=model,
            provider=self._parent.chat_provider,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._parent._record(audit, event_name="openai_chat_create", provider=self._parent.chat_provider)
        payload = audit.compiled.payload
        call_kwargs: dict[str, Any] = dict(kwargs)
        call_kwargs["model"] = payload["model"]
        call_kwargs["messages"] = payload["messages"]
        if "tools" in payload:
            call_kwargs["tools"] = payload["tools"]
        if "prompt_cache_key" in payload and self._parent.forward_prompt_cache_key:
            call_kwargs.setdefault("prompt_cache_key", payload["prompt_cache_key"])
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        elif "max_tokens" in payload:
            call_kwargs["max_tokens"] = payload["max_tokens"]
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        elif "temperature" in payload:
            call_kwargs["temperature"] = payload["temperature"]
        _merge_extra_headers(call_kwargs, audit.compiled.headers)
        return self._target.create(**call_kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


class _OpenAIChatProxy:
    def __init__(self, target: Any, parent: CtxirOpenAIClient) -> None:
        self._target = target
        self.completions = _OpenAIChatCompletionsProxy(target.completions, parent)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


class _OpenAIResponsesProxy:
    def __init__(self, target: Any, parent: CtxirOpenAIClient) -> None:
        self._target = target
        self._parent = parent

    def create(
        self,
        *,
        input: Any,
        model: str | None = None,
        instructions: str | None = None,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> Any:
        norm_msgs = _normalize_responses_input(instructions, input)
        audit = self._parent.middleware.prepare(
            norm_msgs,
            tools=tools,
            model=model,
            provider="openai_responses",
            max_tokens=max_output_tokens,
            temperature=temperature,
        )
        self._parent._record(audit, event_name="openai_responses_create", provider="openai_responses")
        payload = audit.compiled.payload
        call_kwargs: dict[str, Any] = dict(kwargs)
        call_kwargs["model"] = payload["model"]
        call_kwargs["input"] = payload["input"]
        if "instructions" in payload:
            call_kwargs["instructions"] = payload["instructions"]
        if "tools" in payload:
            call_kwargs["tools"] = payload["tools"]
        if "prompt_cache_key" in payload and self._parent.forward_prompt_cache_key:
            call_kwargs.setdefault("prompt_cache_key", payload["prompt_cache_key"])
        if max_output_tokens is not None:
            call_kwargs["max_output_tokens"] = max_output_tokens
        elif "max_output_tokens" in payload:
            call_kwargs["max_output_tokens"] = payload["max_output_tokens"]
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        elif "temperature" in payload:
            call_kwargs["temperature"] = payload["temperature"]
        _merge_extra_headers(call_kwargs, audit.compiled.headers)
        return self._target.create(**call_kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


class CtxirOpenAIClient:
    """Drop-in proxy wrapping `openai.OpenAI` or `openai.AsyncOpenAI` (or any OpenAI-compatible
    SDK client such as DeepSeek, OpenRouter, Groq, Together, xAI, Ollama, or vLLM).

    Transparently auto-heals volatile system prompt lines into `Stratum::Ephemeral`,
    canonically sorts tool schemas, enforces optional budget compaction, and records
    `MiddlewareAudit` telemetry on both `chat.completions.create(...)` and `responses.create(...)`.
    """

    def __init__(
        self,
        client: Any,
        *,
        middleware: ContextMiddleware | None = None,
        chat_provider: str = "openai",
        default_model: str = "gpt-4o",
        forward_prompt_cache_key: bool = True,
        extract_volatile_ephemerals: bool = True,
        strict_lint: bool = False,
        budget_policy: BudgetPolicy | None = None,
        compaction_strategy: CompactionStrategy | None = None,
        pricing: PricingModel | None = None,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self._client = client
        self.chat_provider = chat_provider
        self.forward_prompt_cache_key = forward_prompt_cache_key
        self.middleware = middleware or ContextMiddleware(
            chat_provider,
            default_model,
            extract_volatile_ephemerals=extract_volatile_ephemerals,
            strict_lint=strict_lint,
            budget_policy=budget_policy,
            compaction_strategy=compaction_strategy,
            pricing=pricing,
            trace_recorder=trace_recorder,
        )
        self.audits: list[MiddlewareAudit] = []
        if hasattr(client, "chat"):
            self.chat = _OpenAIChatProxy(client.chat, self)
        if hasattr(client, "responses"):
            self.responses = _OpenAIResponsesProxy(client.responses, self)

    @property
    def last_audit(self) -> MiddlewareAudit | None:
        return self.audits[-1] if self.audits else None

    def _record(self, audit: MiddlewareAudit, *, event_name: str, provider: str) -> None:
        self.audits.append(audit)
        _record_audit_trace(self.middleware, audit, event_name=event_name, provider=provider)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def wrap_openai_client(
    client: Any,
    *,
    middleware: ContextMiddleware | None = None,
    chat_provider: str = "openai",
    default_model: str = "gpt-4o",
    forward_prompt_cache_key: bool = True,
    extract_volatile_ephemerals: bool = True,
    strict_lint: bool = False,
    budget_policy: BudgetPolicy | None = None,
    compaction_strategy: CompactionStrategy | None = None,
    pricing: PricingModel | None = None,
    trace_recorder: TraceRecorder | None = None,
) -> CtxirOpenAIClient:
    """Wrap an `openai.OpenAI` / `openai.AsyncOpenAI` client with automatic `ctxir` caching."""
    return CtxirOpenAIClient(
        client,
        middleware=middleware,
        chat_provider=chat_provider,
        default_model=default_model,
        forward_prompt_cache_key=forward_prompt_cache_key,
        extract_volatile_ephemerals=extract_volatile_ephemerals,
        strict_lint=strict_lint,
        budget_policy=budget_policy,
        compaction_strategy=compaction_strategy,
        pricing=pricing,
        trace_recorder=trace_recorder,
    )


class _AnthropicMessagesProxy:
    def __init__(self, target: Any, parent: CtxirAnthropicClient) -> None:
        self._target = target
        self._parent = parent

    def create(
        self,
        *,
        messages: Sequence[Any],
        model: str | None = None,
        system: Any = None,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> Any:
        norm_msgs = _normalize_anthropic_messages(system, messages)
        audit = self._parent.middleware.prepare(
            norm_msgs,
            tools=tools,
            model=model,
            provider="anthropic",
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self._parent._record(audit)
        payload = audit.compiled.payload
        call_kwargs: dict[str, Any] = dict(kwargs)
        call_kwargs["model"] = payload["model"]
        call_kwargs["messages"] = payload["messages"]
        if "system" in payload:
            call_kwargs["system"] = payload["system"]
        if "tools" in payload:
            call_kwargs["tools"] = payload["tools"]
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        elif "max_tokens" in payload:
            call_kwargs["max_tokens"] = payload["max_tokens"]
        if temperature is not None:
            call_kwargs["temperature"] = temperature
        elif "temperature" in payload:
            call_kwargs["temperature"] = payload["temperature"]
        _merge_extra_headers(call_kwargs, audit.compiled.headers)
        return self._target.create(**call_kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


class CtxirAnthropicClient:
    """Drop-in proxy wrapping `anthropic.Anthropic` or `anthropic.AsyncAnthropic`.

    Automatically extracts volatile system lines into `Ephemeral`, enforces Anthropic's
    4-breakpoint `cache_control` cap, coalesces consecutive roles, and injects
    `anthropic-beta: extended-cache-ttl-2025-04-11` when 1-hour cache TTL is configured.
    """

    def __init__(
        self,
        client: Any,
        *,
        middleware: ContextMiddleware | None = None,
        default_model: str = "claude-sonnet-4-5",
        anthropic_cache_ttl: str | None = None,
        extract_volatile_ephemerals: bool = True,
        strict_lint: bool = False,
        budget_policy: BudgetPolicy | None = None,
        compaction_strategy: CompactionStrategy | None = None,
        pricing: PricingModel | None = None,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self._client = client
        self.middleware = middleware or ContextMiddleware(
            "anthropic",
            default_model,
            anthropic_cache_ttl=anthropic_cache_ttl,
            extract_volatile_ephemerals=extract_volatile_ephemerals,
            strict_lint=strict_lint,
            budget_policy=budget_policy,
            compaction_strategy=compaction_strategy,
            pricing=pricing or PricingModel.anthropic_like(),
            trace_recorder=trace_recorder,
        )
        self.audits: list[MiddlewareAudit] = []
        if hasattr(client, "messages"):
            self.messages = _AnthropicMessagesProxy(client.messages, self)

    @property
    def last_audit(self) -> MiddlewareAudit | None:
        return self.audits[-1] if self.audits else None

    def _record(self, audit: MiddlewareAudit) -> None:
        self.audits.append(audit)
        _record_audit_trace(self.middleware, audit, event_name="anthropic_messages_create", provider="anthropic")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def wrap_anthropic_client(
    client: Any,
    *,
    middleware: ContextMiddleware | None = None,
    default_model: str = "claude-sonnet-4-5",
    anthropic_cache_ttl: str | None = None,
    extract_volatile_ephemerals: bool = True,
    strict_lint: bool = False,
    budget_policy: BudgetPolicy | None = None,
    compaction_strategy: CompactionStrategy | None = None,
    pricing: PricingModel | None = None,
    trace_recorder: TraceRecorder | None = None,
) -> CtxirAnthropicClient:
    """Wrap an `anthropic.Anthropic` / `anthropic.AsyncAnthropic` client with automatic `ctxir` caching."""
    return CtxirAnthropicClient(
        client,
        middleware=middleware,
        default_model=default_model,
        anthropic_cache_ttl=anthropic_cache_ttl,
        extract_volatile_ephemerals=extract_volatile_ephemerals,
        strict_lint=strict_lint,
        budget_policy=budget_policy,
        compaction_strategy=compaction_strategy,
        pricing=pricing,
        trace_recorder=trace_recorder,
    )


class CtxirLangChainRunnable:
    """Zero-dependency LangChain / LangGraph Runnable adapter with LCEL `|` piping.

    Usage:
        # Standalone message normalizer / healer:
        healer = CtxirLangChainRunnable(provider="openai", model="gpt-4o")
        safe_messages = healer.invoke(lc_messages)

        # Piped directly into any LangChain ChatModel / Runnable:
        chain = CtxirLangChainRunnable(model="gpt-4o") | chat_model
        response = chain.invoke(lc_messages)
    """

    def __init__(
        self,
        llm: Any | None = None,
        *,
        middleware: ContextMiddleware | None = None,
        provider: str = "openai",
        model: str = "gpt-4o",
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        extract_volatile_ephemerals: bool = True,
        strict_lint: bool = False,
        budget_policy: BudgetPolicy | None = None,
        compaction_strategy: CompactionStrategy | None = None,
        pricing: PricingModel | None = None,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self.llm = llm
        self.tools = list(tools) if tools is not None else None
        self.middleware = middleware or ContextMiddleware(
            provider,
            model,
            extract_volatile_ephemerals=extract_volatile_ephemerals,
            strict_lint=strict_lint,
            budget_policy=budget_policy,
            compaction_strategy=compaction_strategy,
            pricing=pricing,
            trace_recorder=trace_recorder,
        )
        self.audits: list[MiddlewareAudit] = []

    @property
    def last_audit(self) -> MiddlewareAudit | None:
        return self.audits[-1] if self.audits else None

    def _prepare_messages(
        self,
        input_messages: Any,
        *,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
    ) -> tuple[list[dict[str, Any]], MiddlewareAudit]:
        norm_msgs = langchain_messages_to_dicts(input_messages)
        eff_tools = tools if tools is not None else self.tools
        audit = self.middleware.prepare(norm_msgs, tools=eff_tools)
        self.audits.append(audit)
        _record_audit_trace(
            self.middleware,
            audit,
            event_name="langchain_invoke",
            provider=self.middleware.provider,
        )
        payload = audit.compiled.payload
        healed_messages = payload.get("messages")
        if not isinstance(healed_messages, list):
            # Fallback for non-chat payloads (e.g. openai_responses): reconstruct role/content list
            healed_messages = []
            if "instructions" in payload:
                healed_messages.append({"role": "system", "content": payload["instructions"]})
            for item in payload.get("input", []):
                if isinstance(item, dict):
                    healed_messages.append(item)
        return healed_messages, audit

    def invoke(
        self,
        input_messages: Any,
        config: dict[str, Any] | None = None,
        *,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        **kwargs: Any,
    ) -> Any:
        healed, _ = self._prepare_messages(input_messages, tools=tools)
        if self.llm is None:
            return healed
        if hasattr(self.llm, "invoke") and callable(self.llm.invoke):
            if config is not None:
                return self.llm.invoke(healed, config=config, **kwargs)
            return self.llm.invoke(healed, **kwargs)
        if callable(self.llm):
            return self.llm(healed, **kwargs)
        raise TypeError("Wrapped `llm` must expose `.invoke(...)` or be callable")

    async def ainvoke(
        self,
        input_messages: Any,
        config: dict[str, Any] | None = None,
        *,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        **kwargs: Any,
    ) -> Any:
        healed, _ = self._prepare_messages(input_messages, tools=tools)
        if self.llm is None:
            return healed
        if hasattr(self.llm, "ainvoke") and callable(self.llm.ainvoke):
            if config is not None:
                return await self.llm.ainvoke(healed, config=config, **kwargs)
            return await self.llm.ainvoke(healed, **kwargs)
        if callable(self.llm):
            res = self.llm(healed, **kwargs)
            if inspect.isawaitable(res):
                return await res
            return res
        raise TypeError("Wrapped `llm` must expose `.ainvoke(...)` or be callable")

    def batch(
        self,
        inputs: Sequence[Any],
        config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        return [self.invoke(item, config=config, **kwargs) for item in inputs]

    def __or__(self, other: Any) -> Any:
        """Support LCEL pipe syntax: `CtxirLangChainRunnable(...) | chat_model | parser`."""
        if self.llm is None:
            bound = CtxirLangChainRunnable(
                other,
                middleware=self.middleware,
                tools=self.tools,
            )
            bound.audits = self.audits
            return bound

        upstream = self

        class _PipedRunnable:
            def __init__(self_inner) -> None:
                self_inner.audits = upstream.audits
                self_inner.middleware = upstream.middleware

            @property
            def last_audit(self_inner) -> MiddlewareAudit | None:
                return upstream.last_audit

            def invoke(self_inner, inp: Any, config: dict[str, Any] | None = None, **kw: Any) -> Any:
                mid = upstream.invoke(inp, config=config, **kw)
                if hasattr(other, "invoke") and callable(other.invoke):
                    return other.invoke(mid, config=config) if config is not None else other.invoke(mid)
                return other(mid)

            async def ainvoke(
                self_inner, inp: Any, config: dict[str, Any] | None = None, **kw: Any
            ) -> Any:
                mid = await upstream.ainvoke(inp, config=config, **kw)
                if hasattr(other, "ainvoke") and callable(other.ainvoke):
                    return await (
                        other.ainvoke(mid, config=config) if config is not None else other.ainvoke(mid)
                    )
                res = other(mid)
                return await res if inspect.isawaitable(res) else res

            def __or__(self_inner, nxt: Any) -> Any:
                prev = self_inner

                class _Chained:
                    def __init__(self_c) -> None:
                        self_c.audits = upstream.audits
                        self_c.middleware = upstream.middleware

                    @property
                    def last_audit(self_c) -> MiddlewareAudit | None:
                        return upstream.last_audit

                    def invoke(self_c, inp: Any, config: dict[str, Any] | None = None, **kw: Any) -> Any:
                        mid = prev.invoke(inp, config=config, **kw)
                        if hasattr(nxt, "invoke") and callable(nxt.invoke):
                            return nxt.invoke(mid, config=config) if config is not None else nxt.invoke(mid)
                        return nxt(mid)

                    async def ainvoke(
                        self_c, inp: Any, config: dict[str, Any] | None = None, **kw: Any
                    ) -> Any:
                        mid = await prev.ainvoke(inp, config=config, **kw)
                        if hasattr(nxt, "ainvoke") and callable(nxt.ainvoke):
                            return await (
                                nxt.ainvoke(mid, config=config) if config is not None else nxt.ainvoke(mid)
                            )
                        res = nxt(mid)
                        return await res if inspect.isawaitable(res) else res

                return _Chained()

            def __call__(self_inner, inp: Any, **kw: Any) -> Any:
                return self_inner.invoke(inp, **kw)

        return _PipedRunnable()

    def __call__(self, input_messages: Any, **kwargs: Any) -> Any:
        return self.invoke(input_messages, **kwargs)


class CtxirAgentsHook:
    """Drop-in hook for OpenAI Agents SDK or custom agent loops using Responses-style
    `(instructions, input_items, tools)` calls.

    Example:
        hook = CtxirAgentsHook(model="gpt-4o")
        kwargs, audit = hook.before_model_call(instructions, items, tools=tools)
        response = client.responses.create(**kwargs)
    """

    def __init__(
        self,
        *,
        middleware: ContextMiddleware | None = None,
        model: str = "gpt-4o",
        provider: str = "openai_responses",
        extract_volatile_ephemerals: bool = True,
        strict_lint: bool = False,
        budget_policy: BudgetPolicy | None = None,
        compaction_strategy: CompactionStrategy | None = None,
        pricing: PricingModel | None = None,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self.provider = provider
        self.middleware = middleware or ContextMiddleware(
            provider,
            model,
            extract_volatile_ephemerals=extract_volatile_ephemerals,
            strict_lint=strict_lint,
            budget_policy=budget_policy,
            compaction_strategy=compaction_strategy,
            pricing=pricing,
            trace_recorder=trace_recorder,
        )
        self.audits: list[MiddlewareAudit] = []

    @property
    def last_audit(self) -> MiddlewareAudit | None:
        return self.audits[-1] if self.audits else None

    def before_model_call(
        self,
        instructions: str | None,
        items: Any,
        *,
        tools: Sequence[dict[str, Any] | ToolDef] | None = None,
        model: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        extra_ephemeral: str | None = None,
    ) -> tuple[dict[str, Any], MiddlewareAudit]:
        """Auto-heal `(instructions, items, tools)` into a cache-safe Responses/Chat kwargs dict."""
        norm_msgs = _normalize_responses_input(instructions, items)
        audit = self.middleware.prepare(
            norm_msgs,
            tools=tools,
            extra_ephemeral=extra_ephemeral,
            model=model,
            provider=self.provider,
            max_tokens=max_output_tokens,
            temperature=temperature,
        )
        self.audits.append(audit)
        _record_audit_trace(self.middleware, audit, event_name="agents_before_model_call", provider=self.provider)
        return dict(audit.compiled.payload), audit

    def wrap_runner(
        self,
        runner_fn: Callable[..., Any],
    ) -> Callable[..., tuple[Any, MiddlewareAudit]]:
        """Wrap a runner callable `fn(**compiled_payload)` so every agent turn is auto-healed."""

        def _wrapped(
            instructions: str | None,
            items: Any,
            *,
            tools: Sequence[dict[str, Any] | ToolDef] | None = None,
            model: str | None = None,
            **extra: Any,
        ) -> tuple[Any, MiddlewareAudit]:
            kwargs, audit = self.before_model_call(
                instructions, items, tools=tools, model=model
            )
            kwargs.update(extra)
            return runner_fn(**kwargs), audit

        return _wrapped


__all__ = [
    "CtxirAgentsHook",
    "CtxirAnthropicClient",
    "CtxirLangChainRunnable",
    "CtxirOpenAIClient",
    "langchain_messages_to_dicts",
    "wrap_anthropic_client",
    "wrap_openai_client",
]
