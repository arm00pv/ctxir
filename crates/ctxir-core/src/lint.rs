use serde::{Deserialize, Serialize};

use crate::block::{BlockPayload, ContextBlock, Stratum};
use crate::context::{ContextFrame, MemoryOrdering};
use crate::hash::DivergenceReason;

/// Severity level for a cache-stability lint finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintSeverity {
    Info,
    Warning,
    Error,
}

impl LintSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            LintSeverity::Info => "info",
            LintSeverity::Warning => "warning",
            LintSeverity::Error => "error",
        }
    }
}

/// Machine-readable lint rule codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LintCode {
    /// Volatile timestamp detected inside a stable stratum (`PinnedPrefix`, `ToolSet`, or `MemorySlice`).
    VolatileTimestampInStableStratum,
    /// Volatile UUID detected inside a stable stratum (`PinnedPrefix` or `ToolSet`).
    VolatileUuidInStableStratum,
    /// Per-request identifier (`request_id`, `trace_id`, `session_id`, `nonce`) inside a stable stratum.
    VolatileRequestMarkerInStableStratum,
    /// Multiple `MemorySlice` blocks with `PreserveOrder` can bust caches under concurrent RAG fetches.
    UnorderedMemoryWithMultipleSlices,
    /// `MemorySlice` blocks precede `Turn` blocks without a `cache_breakpoint` on the last memory block.
    MissingMemoryCacheBreakpoint,
    /// An `Ephemeral` block dominates the frame size, suggesting static content was misclassified.
    LargeEphemeralBlock,
    /// Across a sequence of frames, a stable stratum (`PinnedPrefix` or `ToolSet`) mutated and busted cache.
    StablePrefixMutated,
    /// Across a sequence of frames, a mid-prefix insertion or reorder invalidated downstream turns.
    MidPrefixInvalidation,
}

impl LintCode {
    pub fn as_str(self) -> &'static str {
        match self {
            LintCode::VolatileTimestampInStableStratum => "volatile_timestamp_in_stable_stratum",
            LintCode::VolatileUuidInStableStratum => "volatile_uuid_in_stable_stratum",
            LintCode::VolatileRequestMarkerInStableStratum => {
                "volatile_request_marker_in_stable_stratum"
            }
            LintCode::UnorderedMemoryWithMultipleSlices => "unordered_memory_with_multiple_slices",
            LintCode::MissingMemoryCacheBreakpoint => "missing_memory_cache_breakpoint",
            LintCode::LargeEphemeralBlock => "large_ephemeral_block",
            LintCode::StablePrefixMutated => "stable_prefix_mutated",
            LintCode::MidPrefixInvalidation => "mid_prefix_invalidation",
        }
    }
}

/// A single actionable cache-stability diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LintFinding {
    pub code: LintCode,
    pub severity: LintSeverity,
    pub block_id: Option<String>,
    pub stratum: Option<Stratum>,
    /// Optional 0-based frame index for sequence-level diagnostics.
    pub step_index: Option<usize>,
    pub message: String,
    pub suggestion: String,
}

/// Result of statically linting a single [`ContextFrame`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LintReport {
    pub findings: Vec<LintFinding>,
}

impl LintReport {
    pub fn has_errors(&self) -> bool {
        self.findings
            .iter()
            .any(|f| f.severity == LintSeverity::Error)
    }

    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }

    pub fn count_by_severity(&self, severity: LintSeverity) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == severity)
            .count()
    }
}

/// Result of dynamically linting a sequence of frames (e.g., multi-turn chat or multi-agent fleet).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceLintReport {
    pub findings: Vec<LintFinding>,
    pub transitions_checked: usize,
    pub average_prefix_hit_ratio: f64,
    pub wasted_prefill_tokens: usize,
}

impl SequenceLintReport {
    pub fn has_errors(&self) -> bool {
        self.findings
            .iter()
            .any(|f| f.severity == LintSeverity::Error)
    }
}

/// Inspect a single [`ContextFrame`] for hidden cache-busting patterns.
pub fn lint_frame(frame: &ContextFrame) -> LintReport {
    let mut findings = Vec::new();
    let ordered = frame.ordered_blocks();
    let total_bytes = frame.total_bytes();

    let mut memory_blocks: Vec<&ContextBlock> = Vec::new();
    let mut has_turns = false;

    for block in &ordered {
        match block.stratum {
            Stratum::PinnedPrefix | Stratum::ToolSet => {
                let text = extract_searchable_text(block);
                if let Some(sample) = find_iso_timestamp(&text) {
                    findings.push(LintFinding {
                        code: LintCode::VolatileTimestampInStableStratum,
                        severity: LintSeverity::Error,
                        block_id: Some(block.id.clone()),
                        stratum: Some(block.stratum),
                        step_index: None,
                        message: format!(
                            "Timestamp `{sample}` found inside {} block `{}`; changing it busts 100% of downstream KV cache.",
                            block.stratum.as_str(),
                            block.id
                        ),
                        suggestion: "Move volatile timestamps into Stratum::Ephemeral via `upsert_ephemeral(...)`.".to_owned(),
                    });
                }
                if let Some(sample) = find_uuid(&text) {
                    findings.push(LintFinding {
                        code: LintCode::VolatileUuidInStableStratum,
                        severity: LintSeverity::Warning,
                        block_id: Some(block.id.clone()),
                        stratum: Some(block.stratum),
                        step_index: None,
                        message: format!(
                            "UUID `{sample}` found inside {} block `{}`; per-request or per-session IDs invalidate prefix caches.",
                            block.stratum.as_str(),
                            block.id
                        ),
                        suggestion: "Move per-request/session UUIDs into Stratum::Ephemeral or Stratum::Turn.".to_owned(),
                    });
                }
                if let Some(marker) = find_volatile_marker(&text) {
                    findings.push(LintFinding {
                        code: LintCode::VolatileRequestMarkerInStableStratum,
                        severity: LintSeverity::Warning,
                        block_id: Some(block.id.clone()),
                        stratum: Some(block.stratum),
                        step_index: None,
                        message: format!(
                            "Volatile marker `{marker}` found inside {} block `{}`.",
                            block.stratum.as_str(),
                            block.id
                        ),
                        suggestion: "Keep per-request identifiers (request_id, trace_id, session_id, nonce) in Stratum::Ephemeral.".to_owned(),
                    });
                }
            }
            Stratum::MemorySlice => {
                memory_blocks.push(block);
                let text = extract_searchable_text(block);
                if let Some(sample) = find_iso_timestamp(&text) {
                    findings.push(LintFinding {
                        code: LintCode::VolatileTimestampInStableStratum,
                        severity: LintSeverity::Warning,
                        block_id: Some(block.id.clone()),
                        stratum: Some(block.stratum),
                        step_index: None,
                        message: format!(
                            "Timestamp `{sample}` found inside memory_slice `{}`; refreshing it will invalidate downstream turn caches.",
                            block.id
                        ),
                        suggestion: "Store retrieval/expiration timestamps in Provenance.ttl_secs or Stratum::Ephemeral instead of inline text.".to_owned(),
                    });
                }
            }
            Stratum::Turn => {
                has_turns = true;
            }
            Stratum::Ephemeral => {
                let bytes = block.byte_len();
                if total_bytes > 0 && bytes > 1000 && (bytes as f64 / total_bytes as f64) > 0.40 {
                    findings.push(LintFinding {
                        code: LintCode::LargeEphemeralBlock,
                        severity: LintSeverity::Warning,
                        block_id: Some(block.id.clone()),
                        stratum: Some(Stratum::Ephemeral),
                        step_index: None,
                        message: format!(
                            "Ephemeral block `{}` is {} bytes ({:.0}% of frame); large uncached payloads waste prefill compute.",
                            block.id,
                            bytes,
                            (bytes as f64 / total_bytes as f64) * 100.0
                        ),
                        suggestion: "Move reusable instructions or documents out of Ephemeral into PinnedPrefix or MemorySlice.".to_owned(),
                    });
                }
            }
        }
    }

    if memory_blocks.len() >= 2 && frame.memory_ordering() == MemoryOrdering::PreserveOrder {
        findings.push(LintFinding {
            code: LintCode::UnorderedMemoryWithMultipleSlices,
            severity: LintSeverity::Info,
            block_id: None,
            stratum: Some(Stratum::MemorySlice),
            step_index: None,
            message: format!(
                "Frame has {} memory slices with `preserve_order`; non-deterministic concurrent RAG fetches can shuffle blocks and bust KV cache.",
                memory_blocks.len()
            ),
            suggestion: "Use `MemoryOrdering::SortById` if retrieval rank order is not strictly required.".to_owned(),
        });
    }

    if has_turns {
        if let Some(last_mem) = memory_blocks.last() {
            if !last_mem.cache_breakpoint {
                findings.push(LintFinding {
                    code: LintCode::MissingMemoryCacheBreakpoint,
                    severity: LintSeverity::Info,
                    block_id: Some(last_mem.id.clone()),
                    stratum: Some(Stratum::MemorySlice),
                    step_index: None,
                    message: format!(
                        "Last memory_slice `{}` precedes turns without an explicit cache_breakpoint.",
                        last_mem.id
                    ),
                    suggestion: "Mark the final stable MemorySlice with `cache_breakpoint = true` to maximize prefix reuse across turns and sub-agent forks.".to_owned(),
                });
            }
        }
    }

    LintReport { findings }
}

/// Analyze a sequence of consecutive frames (e.g., multi-turn conversation or sequential
/// agent steps) to detect runtime prefix-cache regressions.
pub fn lint_sequence(frames: &[&ContextFrame]) -> SequenceLintReport {
    if frames.len() < 2 {
        return SequenceLintReport {
            findings: Vec::new(),
            transitions_checked: 0,
            average_prefix_hit_ratio: 1.0,
            wasted_prefill_tokens: 0,
        };
    }

    let mut findings = Vec::new();
    let mut hit_ratio_sum = 0.0_f64;
    let mut wasted_prefill_tokens = 0usize;
    let transitions = frames.len() - 1;

    for idx in 1..frames.len() {
        let prev = frames[idx - 1];
        let curr = frames[idx];
        let diff = prev.compare_prefix(curr);
        hit_ratio_sum += diff.prefix_hit_ratio;

        if let Some(div) = &diff.first_divergence {
            match div.reason {
                DivergenceReason::RightAppended => {
                    // Ideal append-only cache growth: no finding!
                }
                _ => {
                    // If the first divergence happens at prev's tail Ephemeral block, 100% of
                    // prev's non-ephemeral prefix matched — appending a new Turn/Memory block
                    // ahead of the volatile Ephemeral tail is healthy append-only growth.
                    if div.left_stratum == Some(Stratum::Ephemeral) {
                        continue;
                    }

                    let affected_stratum = div.right_stratum.or(div.left_stratum);
                    let affected_id = div
                        .right_block_id
                        .clone()
                        .or_else(|| div.left_block_id.clone());

                    match affected_stratum {
                        Some(Stratum::PinnedPrefix) | Some(Stratum::ToolSet) => {
                            let wasted = diff.total_right_tokens.saturating_sub(diff.matched_tokens);
                            wasted_prefill_tokens += wasted;
                            findings.push(LintFinding {
                                code: LintCode::StablePrefixMutated,
                                severity: LintSeverity::Error,
                                block_id: affected_id,
                                stratum: affected_stratum,
                                step_index: Some(idx),
                                message: format!(
                                    "Step {}: stable stratum `{}` diverged at block index {} (hit ratio dropped to {:.1}%, forcing ~{} tokens to re-prefill).",
                                    idx,
                                    affected_stratum.unwrap().as_str(),
                                    div.index,
                                    diff.prefix_hit_ratio * 100.0,
                                    wasted
                                ),
                                suggestion: "Keep PinnedPrefix and ToolSet immutable across turns; move dynamic values to Stratum::Ephemeral.".to_owned(),
                            });
                        }
                        Some(Stratum::MemorySlice) | Some(Stratum::Turn) => {
                            // If a turn or memory block diverged *before* the end of the previous frame,
                            // earlier history was rewritten or inserted mid-prefix.
                            if div.index < diff.total_left_blocks {
                                let wasted =
                                    diff.total_right_tokens.saturating_sub(diff.matched_tokens);
                                wasted_prefill_tokens += wasted;
                                findings.push(LintFinding {
                                    code: LintCode::MidPrefixInvalidation,
                                    severity: LintSeverity::Warning,
                                    block_id: affected_id,
                                    stratum: affected_stratum,
                                    step_index: Some(idx),
                                    message: format!(
                                        "Step {}: mid-prefix change in `{}` at block index {} invalidated cached suffix (~{} tokens to re-prefill).",
                                        idx,
                                        affected_stratum.unwrap().as_str(),
                                        div.index,
                                        wasted
                                    ),
                                    suggestion: "Append new memory/turns rather than mutating or inserting before existing cached blocks.".to_owned(),
                                });
                            }
                        }
                        Some(Stratum::Ephemeral) | None => {
                            // Ephemeral changing at the tail is expected and healthy.
                        }
                    }
                }
            }
        }
    }

    SequenceLintReport {
        findings,
        transitions_checked: transitions,
        average_prefix_hit_ratio: hit_ratio_sum / transitions as f64,
        wasted_prefill_tokens,
    }
}

fn extract_searchable_text(block: &ContextBlock) -> String {
    match &block.payload {
        BlockPayload::Text { text } => text.clone(),
        BlockPayload::Memory { content, .. } => content.clone(),
        BlockPayload::Message { content, .. } => content.clone(),
        BlockPayload::Tools { .. } => block.canonical_json(),
        BlockPayload::Media { caption, .. } => caption.clone().unwrap_or_default(),
    }
}

/// Detect ISO-8601 date-time timestamps like `2026-12-22T15:00:00Z` or `2026-12-22 15:00:00`.
fn find_iso_timestamp(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.len() < 19 {
        return None;
    }
    for i in 0..=bytes.len() - 19 {
        let s = &bytes[i..i + 19];
        let is_match = is_digits(&s[0..4])
            && s[4] == b'-'
            && is_digits(&s[5..7])
            && s[7] == b'-'
            && is_digits(&s[8..10])
            && (s[10] == b'T' || s[10] == b't' || s[10] == b' ')
            && is_digits(&s[11..13])
            && s[13] == b':'
            && is_digits(&s[14..16])
            && s[16] == b':'
            && is_digits(&s[17..19]);
        if is_match {
            // Extend to include optional fractional seconds / timezone suffix.
            let mut end = i + 19;
            while end < bytes.len() {
                let c = bytes[end];
                if c.is_ascii_digit() || matches!(c, b'.' | b'Z' | b'z' | b'+' | b'-' | b':') {
                    end += 1;
                } else {
                    break;
                }
            }
            return Some(&text[i..end]);
        }
    }
    None
}

/// Detect canonical 36-char UUIDs (`8-4-4-4-12` hex digits).
fn find_uuid(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.len() < 36 {
        return None;
    }
    for i in 0..=bytes.len() - 36 {
        let s = &bytes[i..i + 36];
        let left_boundary = i == 0 || !bytes[i - 1].is_ascii_hexdigit();
        let right_boundary = i + 36 == bytes.len() || !bytes[i + 36].is_ascii_hexdigit();
        if left_boundary
            && right_boundary
            && s[8] == b'-'
            && s[13] == b'-'
            && s[18] == b'-'
            && s[23] == b'-'
            && is_hex(&s[0..8])
            && is_hex(&s[9..13])
            && is_hex(&s[14..18])
            && is_hex(&s[19..23])
            && is_hex(&s[24..36])
        {
            return Some(&text[i..i + 36]);
        }
    }
    None
}

/// Return `true` if a single text line contains an ISO-8601 timestamp, UUID, or common
/// per-request volatile marker (`request_id=`, `trace_id:`, `session_id=`, etc.).
pub fn line_is_volatile(line: &str) -> bool {
    find_iso_timestamp(line).is_some()
        || find_uuid(line).is_some()
        || find_volatile_marker(line).is_some()
}

/// Detect common per-request volatile key markers (`request_id=`, `Request ID:`, `trace-id:`, etc.).
fn find_volatile_marker(text: &str) -> Option<&'static str> {
    const MARKERS: &[&str] = &[
        "request_id=",
        "request_id:",
        "request-id=",
        "request-id:",
        "request id=",
        "request id:",
        "req_id=",
        "req_id:",
        "req-id=",
        "req-id:",
        "trace_id=",
        "trace_id:",
        "trace-id=",
        "trace-id:",
        "trace id=",
        "trace id:",
        "span_id=",
        "span_id:",
        "span-id=",
        "span-id:",
        "session_id=",
        "session_id:",
        "session-id=",
        "session-id:",
        "session id=",
        "session id:",
        "correlation_id=",
        "correlation_id:",
        "correlation-id=",
        "correlation-id:",
        "correlation id=",
        "correlation id:",
        "current_time=",
        "current_time:",
        "current-time=",
        "current-time:",
        "current time=",
        "current time:",
        "nonce=",
        "nonce:",
    ];
    let lower = text.to_ascii_lowercase();
    MARKERS.iter().copied().find(|&marker| lower.contains(marker))
}

fn is_digits(slice: &[u8]) -> bool {
    slice.iter().all(|b| b.is_ascii_digit())
}

fn is_hex(slice: &[u8]) -> bool {
    slice.iter().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Role;

    #[test]
    fn flags_timestamp_and_uuid_in_pinned_prefix() {
        let frame = ContextFrame::new()
            .with_pinned_prefix(
                "sys",
                "Now: 2026-12-22T15:00:00Z trace 550e8400-e29b-41d4-a716-446655440000 request_id=abc",
            )
            .unwrap();

        let report = lint_frame(&frame);
        assert!(report.has_errors());
        assert!(report
            .findings
            .iter()
            .any(|f| f.code == LintCode::VolatileTimestampInStableStratum));
        assert!(report
            .findings
            .iter()
            .any(|f| f.code == LintCode::VolatileUuidInStableStratum));
        assert!(report
            .findings
            .iter()
            .any(|f| f.code == LintCode::VolatileRequestMarkerInStableStratum));
    }

    #[test]
    fn clean_frame_with_ephemeral_timestamp_passes_without_errors() {
        let frame = ContextFrame::new()
            .with_pinned_prefix("sys", "You are a reliable infrastructure assistant.")
            .unwrap()
            .with_turn("t1", Role::User, "Check pods", None, None)
            .unwrap()
            .with_ephemeral(
                "meta",
                "now=2026-12-22T15:00:00Z request_id=550e8400-e29b-41d4-a716-446655440000",
            )
            .unwrap();

        let report = lint_frame(&frame);
        assert!(report.is_clean());
    }

    #[test]
    fn sequence_lint_catches_pinned_prefix_mutation_and_allows_append() {
        let f0 = ContextFrame::new()
            .with_pinned_prefix("sys", "Time: 15:00")
            .unwrap()
            .with_turn("u1", Role::User, "Hi", None, None)
            .unwrap();

        let f1_bad = ContextFrame::new()
            .with_pinned_prefix("sys", "Time: 15:01")
            .unwrap()
            .with_turn("u1", Role::User, "Hi", None, None)
            .unwrap()
            .with_turn("a1", Role::Assistant, "Hello", None, None)
            .unwrap();

        let bad_report = lint_sequence(&[&f0, &f1_bad]);
        assert!(bad_report.has_errors());
        assert_eq!(bad_report.findings[0].code, LintCode::StablePrefixMutated);
        assert!(bad_report.wasted_prefill_tokens > 0);

        let f1_good = f0
            .with_turn("a1", Role::Assistant, "Hello", None, None)
            .unwrap();
        let good_report = lint_sequence(&[&f0, &f1_good]);
        assert!(!good_report.has_errors());
        assert!(good_report.findings.is_empty());
        assert_eq!(good_report.wasted_prefill_tokens, 0);

        // Appending turns while updating tail Ephemeral clock must also be clean.
        let e0 = ContextFrame::new()
            .with_pinned_prefix("sys", "Stable instructions")
            .unwrap()
            .with_turn("u1", Role::User, "Turn 1", None, None)
            .unwrap()
            .upsert_ephemeral("clock", "2026-12-22T15:00:00Z")
            .unwrap();
        let e1 = e0
            .with_turn("u2", Role::User, "Turn 2", None, None)
            .unwrap()
            .upsert_ephemeral("clock", "2026-12-22T15:00:05Z")
            .unwrap();
        let e_report = lint_sequence(&[&e0, &e1]);
        assert!(!e_report.has_errors());
        assert!(e_report.findings.is_empty());
        assert_eq!(e_report.wasted_prefill_tokens, 0);
    }
}
