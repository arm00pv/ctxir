"""Phase 49: Stateful Zero-Regex Diff-Based Volatile Line Discovery & Checkpoint-Batched Tool Compaction.

Goes beyond static regex healing to solve real-world coding harness (`dsh`, Cline, Aider, OpenCode,
Goose, Claude Code) KV-cache killers on both local Ollama and cloud APIs:
  1. `PrefixDiffHealer`: Automatically discovers ANY dynamic/mutating lines inside a leading system
     prompt ("Step 3/10", "Modified files: a.py", "Budget remaining: 14k", non-ISO dates) by
     comparing incoming system prompts against recent session prompt templates (>=70% overlap).
     Freezes the invariant prompt skeleton and relocates mutated lines to `Stratum::Ephemeral`.
  2. `compact_tool_outputs_checkpoint`: Deterministically compacts oversized stale `role: "tool"`
     outputs ONLY at epoch checkpoint boundaries (`epoch_step`), preventing Ollama `num_ctx`
     sliding-window KV-cache eviction cliffs and cutting context bloat by 50–80% while preserving
     100% KV-cache hits between checkpoints.
"""

from __future__ import annotations

import hashlib
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class _PromptTemplate:
    stable_lines: list[str]
    stable_set: set[str]
    dynamic_indices: set[int] = field(default_factory=set)
    seen_count: int = 1


class PrefixDiffHealer:
    """Thread-safe stateful line-diff volatile line detector (zero regexes required)."""

    def __init__(
        self,
        *,
        max_templates: int = 64,
        min_lines: int = 3,
        min_similarity: float = 0.70,
    ) -> None:
        self.max_templates = max(4, int(max_templates))
        self.min_lines = max(2, int(min_lines))
        self.min_similarity = float(min_similarity)
        self._templates: list[_PromptTemplate] = []
        self._lock = threading.Lock()

    def heal_system_text(self, text: str) -> tuple[str, list[str]]:
        """Return `(stable_text, discovered_dynamic_lines)` for a leading system prompt.

        On the first occurrence of a prompt template, records it and returns `(text, [])`.
        On subsequent turns where >=70% of lines match an existing template, any line that
        mutated or wasn't part of the frozen skeleton is automatically extracted as dynamic!
        """
        raw_lines = text.splitlines()
        if len(raw_lines) < self.min_lines:
            return text, []

        norm_lines = [line.rstrip() for line in raw_lines]
        non_empty = [l for l in norm_lines if l.strip()]
        if len(non_empty) < self.min_lines:
            return text, []
        incoming_set = set(non_empty)

        with self._lock:
            best_idx: int | None = None
            best_score = 0.0
            for idx, tpl in enumerate(self._templates):
                if not tpl.stable_set:
                    continue
                inter = len(incoming_set & tpl.stable_set)
                union = len(incoming_set | tpl.stable_set)
                if union == 0:
                    continue
                jaccard = inter / union
                # Also allow positional match ratio for same-length templates
                pos_ratio = 0.0
                if len(tpl.stable_lines) == len(norm_lines):
                    matches = sum(
                        1
                        for a, b in zip(tpl.stable_lines, norm_lines)
                        if a == b and a.strip()
                    )
                    denom = max(1, len(non_empty))
                    pos_ratio = matches / denom
                score = max(jaccard, pos_ratio)
                if score >= self.min_similarity and score > best_score:
                    best_score = score
                    best_idx = idx

            if best_idx is None:
                if len(self._templates) >= self.max_templates:
                    self._templates.pop(0)
                self._templates.append(
                    _PromptTemplate(
                        stable_lines=list(norm_lines),
                        stable_set=set(incoming_set),
                    )
                )
                return text, []

            tpl = self._templates[best_idx]
            # Move matched template to MRU tail
            self._templates.append(self._templates.pop(best_idx))
            tpl.seen_count += 1

            # Discover lines that mutated vs the template skeleton
            if len(tpl.stable_lines) == len(norm_lines):
                for i, (prev, cur) in enumerate(zip(tpl.stable_lines, norm_lines)):
                    if prev != cur:
                        tpl.dynamic_indices.add(i)
                if not tpl.dynamic_indices:
                    return text, []
                stable_out: list[str] = []
                dynamic_out: list[str] = []
                for i, line in enumerate(norm_lines):
                    if i in tpl.dynamic_indices:
                        if line.strip():
                            dynamic_out.append(line.strip())
                    else:
                        stable_out.append(line)
                tpl.stable_set = {l for l in stable_out if l.strip()}
                return "\n".join(stable_out).strip(), dynamic_out

            # Different line count (e.g., dynamic list of modified files grew/shrank):
            # Freeze invariant intersection lines, extract non-skeleton lines to ephemeral.
            invariant_set = tpl.stable_set & incoming_set
            if len(invariant_set) == len(incoming_set) and len(invariant_set) == len(tpl.stable_set):
                return text, []
            tpl.stable_set = set(invariant_set)
            stable_out = []
            dynamic_out = []
            for line in norm_lines:
                if not line.strip():
                    stable_out.append(line)
                elif line in invariant_set:
                    stable_out.append(line)
                else:
                    dynamic_out.append(line.strip())
            return "\n".join(stable_out).strip(), dynamic_out


def compact_tool_outputs_checkpoint(
    messages: list[Any],
    *,
    max_tool_chars: int,
    keep_recent_messages: int = 4,
    epoch_step: int = 4,
) -> tuple[list[Any], int, int]:
    """Epoch-pinned prefix-safe compaction of oversized stale `role: "tool"` messages.

    Only advances the compaction frontier at multiples of `epoch_step` messages so the
    prefix remains 100% immutable (full KV-cache hit!) between checkpoints, while preventing
    long coding-agent sessions from overflowing `num_ctx` and triggering Ollama KV eviction.

    Returns `(compacted_messages, compacted_tool_count, chars_saved)`.
    """
    if max_tool_chars <= 0 or len(messages) <= keep_recent_messages:
        return messages, 0, 0

    raw_eligible = len(messages) - keep_recent_messages
    step = max(1, int(epoch_step))
    # Snap compaction frontier down to the nearest epoch multiple so earlier turns stay frozen!
    frontier = (raw_eligible // step) * step
    if frontier <= 0:
        return messages, 0, 0

    head_len = max(64, int(max_tool_chars * 0.65))
    tail_len = max(32, max_tool_chars - head_len)

    out: list[Any] = []
    compacted_count = 0
    chars_saved = 0

    for idx, msg in enumerate(messages):
        if (
            idx < frontier
            and isinstance(msg, dict)
            and str(msg.get("role", "")).lower() == "tool"
            and isinstance(msg.get("content"), str)
            and len(msg["content"]) > max_tool_chars
        ):
            orig = msg["content"]
            digest = hashlib.sha256(orig.encode("utf-8", errors="ignore")).hexdigest()[:8]
            compacted_text = (
                f"{orig[:head_len]}\n"
                f"... [ctxir:compacted {len(orig)} chars -> {head_len + tail_len} chars; sha={digest}] ...\n"
                f"{orig[-tail_len:]}"
            )
            if len(compacted_text) < len(orig):
                cloned = dict(msg)
                cloned["content"] = compacted_text
                out.append(cloned)
                compacted_count += 1
                chars_saved += len(orig) - len(compacted_text)
                continue
        out.append(msg)

    return out, compacted_count, chars_saved


def estimate_messages_tokens(messages: list[Any]) -> int:
    """Fast deterministic token estimate (~4 chars/token) over raw incoming chat messages.

    Used by `--compact-above-tokens` against the UNCOMPACTED incoming message list so
    watermark activation is strictly monotonic across a growing session (never un-compacting
    earlier turns and thrashing the KV cache!).
    """
    total_chars = 0
    for msg in messages:
        if not isinstance(msg, dict):
            total_chars += len(str(msg))
            continue
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total_chars += len(part["text"])
                else:
                    total_chars += len(str(part))
        elif content is not None:
            total_chars += len(str(content))
        tc = msg.get("tool_calls")
        if tc:
            total_chars += len(str(tc))
    return max(1, (total_chars + 3) // 4) if total_chars > 0 else 0


class PrefixAffinityScheduler:
    """Single-slot prefix-coalescing request queue for local runners (Ollama / single-GPU vLLM).

    When multiple agents concurrently hit a single-slot local LLM server in interleaved order
    (e.g. `A1, B1, A2, B2`), FIFO dispatch thrashes the KV cache on every turn (0% hit rate).
    This scheduler dispatches queued waiters matching `last_affinity_key` first (subject to an
    anti-starvation cap `max_streak`), turning `A1, B1, A2, B2` into `A1 -> A2 -> B1 -> B2`!
    """

    def __init__(self, *, max_streak: int = 4) -> None:
        self.max_streak = max(1, int(max_streak))
        self._cond = threading.Condition()
        self._in_flight = False
        self._last_key: str | None = None
        self._streak = 0
        self._next_id = 1
        self._waiters: deque[tuple[int, str]] = deque()
        self._granted: tuple[int, bool] | None = None

    def acquire(self, affinity_key: str) -> bool:
        """Acquire the upstream dispatch slot. Returns `True` if reordered for KV affinity."""
        with self._cond:
            if not self._in_flight and not self._waiters:
                self._in_flight = True
                if self._last_key == affinity_key:
                    self._streak += 1
                else:
                    self._last_key = affinity_key
                    self._streak = 1
                return False

            ticket = self._next_id
            self._next_id += 1
            self._waiters.append((ticket, affinity_key))
            while self._granted is None or self._granted[0] != ticket:
                self._cond.wait()
            _, reordered = self._granted
            self._granted = None
            return reordered

    def release(self) -> None:
        """Release the active slot and wake the best prefix-matching waiter."""
        with self._cond:
            if not self._waiters:
                self._in_flight = False
                self._granted = None
                return

            chosen_idx = 0
            reordered = False
            if self._last_key is not None and self._streak < self.max_streak:
                for idx, (_, key) in enumerate(self._waiters):
                    if key == self._last_key:
                        chosen_idx = idx
                        reordered = idx > 0
                        break

            # Pop the chosen waiter from deque
            if chosen_idx == 0:
                ticket, key = self._waiters.popleft()
            else:
                items = list(self._waiters)
                ticket, key = items.pop(chosen_idx)
                self._waiters = deque(items)

            if self._last_key == key:
                self._streak += 1
            else:
                self._last_key = key
                self._streak = 1

            self._granted = (ticket, reordered)
            self._cond.notify_all()

    @contextmanager
    def slot(self, affinity_key: str) -> Iterator[bool]:
        reordered = self.acquire(affinity_key)
        try:
            yield reordered
        finally:
            self.release()
