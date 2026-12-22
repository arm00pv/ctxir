"""Phase 13 tests: Drop-in OpenAI, Anthropic, LangChain/LangGraph, and Agents SDK adapters."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import ctxir
from ctxir import (
    CtxirAgentsHook,
    CtxirLangChainRunnable,
    TraceRecorder,
    langchain_messages_to_dicts,
    wrap_anthropic_client,
    wrap_openai_client,
)


# ---------------------------------------------------------------------------
# Lightweight duck-typed fakes (zero third-party SDK dependencies required)
# ---------------------------------------------------------------------------


class _FakeOpenAIChatCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"id": "chatcmpl-1", "kwargs_seen": kwargs}


class _FakeAsyncOpenAIChatCompletions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"id": "chatcmpl-async-1", "kwargs_seen": kwargs}


class _FakeOpenAIChat:
    def __init__(self, async_mode: bool = False) -> None:
        self.completions = (
            _FakeAsyncOpenAIChatCompletions() if async_mode else _FakeOpenAIChatCompletions()
        )


class _FakeOpenAIResponses:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"id": "resp-1", "kwargs_seen": kwargs}


class _FakeOpenAIClient:
    def __init__(self, async_mode: bool = False) -> None:
        self.chat = _FakeOpenAIChat(async_mode=async_mode)
        self.responses = _FakeOpenAIResponses()
        self.custom_attr = "passthrough-ok"


class _FakeAnthropicMessages:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"id": "msg-1", "kwargs_seen": kwargs}


class _FakeAnthropicClient:
    def __init__(self) -> None:
        self.messages = _FakeAnthropicMessages()
        self.api_key = "sk-ant-fake"


@dataclass
class _FakeLCMessage:
    type: str
    content: str
    tool_call_id: str | None = None
    name: str | None = None


class _FakeLCChatModel:
    def __init__(self) -> None:
        self.seen_inputs: list[Any] = []

    def invoke(self, messages: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
        self.seen_inputs.append((messages, config))
        return {"reply": f"handled {len(messages)} messages"}

    async def ainvoke(self, messages: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
        self.seen_inputs.append((messages, config))
        return {"reply": f"async handled {len(messages)} messages"}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_wrap_openai_chat_auto_heals_and_stabilizes_prefix() -> None:
    raw = _FakeOpenAIClient()
    recorder = TraceRecorder()
    client = wrap_openai_client(raw, trace_recorder=recorder)

    assert client.custom_attr == "passthrough-ok"

    tools_a = [
        {"type": "function", "function": {"name": "zebra_tool", "description": "Z", "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "alpha_tool", "description": "A", "parameters": {"type": "object", "properties": {}}}},
    ]
    tools_b = list(reversed(tools_a))

    resp1 = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": "You are a precise SRE assistant.\nrequest_id: req-1001\n2026-12-22T12:00:00Z",
            },
            {"role": "user", "content": "Check node health."},
        ],
        tools=tools_a,
        temperature=0.0,
    )
    # Same turns with different volatile IDs => identical stable_prefix_hash!
    resp1_retry = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": "You are a precise SRE assistant.\nrequest_id: req-1002\n2026-12-22T12:01:00Z",
            },
            {"role": "user", "content": "Check node health."},
        ],
        tools=tools_b,
        temperature=0.0,
    )
    resp2 = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": "You are a precise SRE assistant.\nrequest_id: req-2002\n2026-12-22T12:05:00Z",
            },
            {"role": "user", "content": "Check node health."},
            {"role": "assistant", "content": "All nodes green."},
            {"role": "user", "content": "Summarize metrics."},
        ],
        tools=tools_b,
        temperature=0.0,
    )

    assert resp1["id"] == "chatcmpl-1"
    assert resp1_retry["id"] == "chatcmpl-1"
    assert resp2["id"] == "chatcmpl-1"
    assert len(client.audits) == 3

    # Volatile lines were auto-extracted out of system into ephemeral tail!
    assert len(client.audits[0].extracted_volatile_lines) == 2
    assert len(client.audits[1].extracted_volatile_lines) == 2
    assert client.audits[0].frame.stable_prefix_hash() == client.audits[1].frame.stable_prefix_hash()
    assert client.audits[0].frame.compare_prefix(client.audits[2].frame).matched_blocks >= 3
    assert client.audits[2].simulated_cache_hit_ratio > 0.5

    # Tools were canonically sorted alphabetically across both calls
    tool_names_1 = [t["function"]["name"] for t in raw.chat.completions.calls[0]["tools"]]
    tool_names_2 = [t["function"]["name"] for t in raw.chat.completions.calls[2]["tools"]]
    assert tool_names_1 == ["alpha_tool", "zebra_tool"]
    assert tool_names_2 == ["alpha_tool", "zebra_tool"]

    # System prompt no longer contains the volatile request_id
    sys_msg = raw.chat.completions.calls[0]["messages"][0]["content"]
    assert "req-1001" not in sys_msg
    assert "req-1001" in raw.chat.completions.calls[0]["messages"][-1]["content"]
    assert len(recorder.events) == 3


def test_wrap_openai_async_and_responses_api() -> None:
    async_raw = _FakeOpenAIClient(async_mode=True)
    async_client = wrap_openai_client(async_raw)

    async def _run() -> dict[str, Any]:
        return await async_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Static prompt.\ntrace_id=tr-999"},
                {"role": "user", "content": "Hello async"},
            ],
        )

    res = asyncio.run(_run())
    assert res["id"] == "chatcmpl-async-1"
    assert async_client.last_audit is not None
    assert len(async_client.last_audit.extracted_volatile_lines) == 1

    # Responses API wrapping
    sync_raw = _FakeOpenAIClient()
    sync_client = wrap_openai_client(sync_raw)
    r1 = sync_client.responses.create(
        model="gpt-5-mini",
        instructions="You are a concise analyst.\n2026-12-22T13:00:00Z",
        input="Analyze Q4 latency",
        max_output_tokens=256,
    )
    assert r1["id"] == "resp-1"
    sent = sync_raw.responses.calls[0]
    assert sent["model"] == "gpt-5-mini"
    assert "2026-12-22T13:00:00Z" not in sent["instructions"]
    assert sent["max_output_tokens"] == 256
    assert "prompt_cache_key" in sent


def test_wrap_anthropic_client_breakpoints_and_1h_ttl_header() -> None:
    raw = _FakeAnthropicClient()
    client = wrap_anthropic_client(raw, anthropic_cache_ttl="1h")

    client.messages.create(
        model="claude-sonnet-4-5",
        system="You are an expert code auditor.\nrequest_id: req-777",
        messages=[
            {"role": "user", "content": "Audit module A"},
        ],
        tools=[
            {
                "name": "read_file",
                "description": "Read a workspace file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            }
        ],
        max_tokens=1024,
    )

    assert client.last_audit is not None
    assert client.last_audit.extracted_volatile_lines == ["request_id: req-777"]
    sent = raw.messages.calls[0]
    assert sent["model"] == "claude-sonnet-4-5"
    assert sent["max_tokens"] == 1024
    # 1h extended TTL beta header auto-merged into extra_headers
    assert sent["extra_headers"]["anthropic-beta"] == "extended-cache-ttl-2025-04-11"
    # System blocks have cache_control and no volatile request_id
    assert isinstance(sent["system"], list)
    assert any("cache_control" in blk for blk in sent["system"])
    assert all("req-777" not in blk["text"] for blk in sent["system"])


def test_langchain_runnable_pipe_and_async() -> None:
    lc_messages = [
        _FakeLCMessage(type="system", content="You are a careful planner.\nrequest_id: req-42"),
        _FakeLCMessage(type="human", content="Plan step 1"),
        _FakeLCMessage(type="ai", content="Step 1 ready"),
        _FakeLCMessage(type="tool", content='{"ok": true}', tool_call_id="call_1", name="probe"),
    ]
    normalized = langchain_messages_to_dicts(lc_messages)
    assert [m["role"] for m in normalized] == ["system", "user", "assistant", "tool"]

    llm = _FakeLCChatModel()
    chain = CtxirLangChainRunnable(model="gpt-4o") | llm | (lambda out: out["reply"].upper())

    result = chain.invoke(lc_messages, config={"tags": ["test"]})
    assert result.startswith("HANDLED ")
    # Verify single prepare per invoke (no double preparation on multi-stage pipe!)
    assert len(chain.audits) == 1
    assert chain.last_audit is not None
    assert chain.last_audit.extracted_volatile_lines == ["request_id: req-42"]
    assert len(llm.seen_inputs) == 1
    passed_msgs, passed_cfg = llm.seen_inputs[0]
    assert passed_cfg == {"tags": ["test"]}
    assert "req-42" not in passed_msgs[0]["content"]

    async_chain = CtxirLangChainRunnable(model="gpt-4o") | llm
    async_res = asyncio.run(async_chain.ainvoke(lc_messages))
    assert async_res["reply"].startswith("async handled ")


def test_agents_hook_and_version_bump() -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 2)

    hook = CtxirAgentsHook(model="gpt-4o")
    kw1, a1 = hook.before_model_call(
        "Follow strict runbook.\nsession_id=sess-101",
        [{"role": "user", "content": "Diagnose alert"}],
    )
    kw2, a2 = hook.before_model_call(
        "Follow strict runbook.\nsession_id=sess-202",
        [
            {"role": "user", "content": "Diagnose alert"},
            {"role": "assistant", "content": "Checking pods"},
            {"type": "function_call_output", "call_id": "call-9", "output": "pod ok"},
        ],
    )
    assert "sess-101" not in kw1["instructions"]
    assert "sess-202" not in kw2["instructions"]
    # Turn 1 prefix (pinned system + user turn) is preserved intact at the front of Turn 2!
    match = a1.frame.compare_prefix(a2.frame)
    assert match.matched_blocks == 2
    assert a2.simulated_cache_hit_ratio > 0.3
