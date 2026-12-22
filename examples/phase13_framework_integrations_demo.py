"""Phase 13 Demo: 2-Line Drop-In SDK & Framework Integrations (OpenAI, Anthropic, LangChain, Agents).

Runs 100% offline with zero third-party SDK dependencies required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ctxir import (
    CtxirAgentsHook,
    CtxirLangChainRunnable,
    wrap_anthropic_client,
    wrap_openai_client,
)


class _StubOpenAIClient:
    class _Chat:
        class _Completions:
            def create(self, **kwargs: Any) -> dict[str, Any]:
                return {"ok": True, "messages": kwargs["messages"], "tools": kwargs.get("tools", [])}

        completions = _Completions()

    chat = _Chat()


class _StubAnthropicClient:
    class _Messages:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "ok": True,
                "system_blocks": len(kwargs.get("system", [])),
                "extra_headers": kwargs.get("extra_headers", {}),
            }

    messages = _Messages()


@dataclass
class _StubLCMessage:
    type: str
    content: str


def main() -> None:
    print("=== Phase 13: Drop-In Framework Integrations Demo ===")

    # 1. OpenAI SDK 1-line wrapper
    oa = wrap_openai_client(_StubOpenAIClient())
    for turn, req_id in ((1, "req-101"), (2, "req-102")):
        msgs = [
            {
                "role": "system",
                "content": f"You are a deterministic fleet assistant.\nrequest_id: {req_id}",
            },
            {"role": "user", "content": "Turn 1: status check"},
        ]
        if turn == 2:
            msgs.extend(
                [
                    {"role": "assistant", "content": "All nodes healthy."},
                    {"role": "user", "content": "Turn 2: latency summary"},
                ]
            )
        oa.chat.completions.create(model="gpt-4o", messages=msgs)
    match = oa.audits[0].frame.compare_prefix(oa.audits[1].frame)
    print(
        f"[OpenAI]    shared prefix blocks={match.matched_blocks} "
        f"| turn-2 sim cache hit={oa.audits[1].simulated_cache_hit_ratio * 100:.1f}%"
    )

    # 2. Anthropic SDK 1-line wrapper (auto 4-breakpoint cache_control + 1h TTL header)
    ant = wrap_anthropic_client(_StubAnthropicClient(), anthropic_cache_ttl="1h")
    ant_resp = ant.messages.create(
        model="claude-sonnet-4-5",
        system="Static engineering policy.\n2026-12-22T13:15:00Z",
        messages=[{"role": "user", "content": "Review PR #42"}],
        max_tokens=1024,
    )
    print(
        f"[Anthropic] breakpoints={ant.last_audit.compiled.cache_breakpoints_placed if ant.last_audit else 0} "
        f"| beta={ant_resp['extra_headers'].get('anthropic-beta')}"
    )

    # 3. LangChain / LangGraph LCEL pipe runnable
    chain = CtxirLangChainRunnable(model="gpt-4o") | (lambda msgs: f"healed {len(msgs)} messages")
    lc_out = chain.invoke(
        [
            _StubLCMessage("system", "Policy prompt.\ntrace_id=tr-888"),
            _StubLCMessage("human", "Summarize logs"),
        ]
    )
    print(f"[LangChain] {lc_out} | extracted={chain.last_audit.extracted_volatile_lines if chain.last_audit else []}")

    # 4. OpenAI Agents SDK / Responses API hook
    hook = CtxirAgentsHook(model="gpt-5-mini")
    kwargs, audit = hook.before_model_call(
        "Runbook instructions.\nsession_id=sess-55",
        [{"role": "user", "content": "Inspect cluster"}],
    )
    print(
        f"[AgentsSDK] prompt_cache_key={kwargs.get('prompt_cache_key', '')[:16]}... "
        f"| extracted={audit.extracted_volatile_lines}"
    )


if __name__ == "__main__":
    main()
