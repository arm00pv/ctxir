use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::block::{BlockPayload, ContextBlock, Role, Stratum};
use crate::context::ContextFrame;
use crate::error::CtxError;
use crate::sim::{PricingModel, RequestSimResult};

/// Specific budget limit violated by a [`ContextFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BudgetViolation {
    TotalTokensExceeded {
        actual: usize,
        limit: usize,
    },
    CostExceeded {
        actual_usd: f64,
        limit_usd: f64,
    },
    StratumTokensExceeded {
        stratum: Stratum,
        actual: usize,
        limit: usize,
    },
}

/// Token and dollar budget constraints for a single [`ContextFrame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetPolicy {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    #[serde(default)]
    pub max_stratum_tokens: BTreeMap<Stratum, usize>,
    /// Minimum number of most recent `Turn` blocks preserved during compaction.
    pub min_recent_turns: usize,
    /// When `true` (default), `PinnedPrefix` and `ToolSet` are never dropped or mutated
    /// during compaction so shared KV-cache prefixes stay warm.
    pub protect_pinned_prefix: bool,
}

impl Default for BudgetPolicy {
    fn default() -> Self {
        Self {
            max_tokens: None,
            max_cost_usd: None,
            max_stratum_tokens: BTreeMap::new(),
            min_recent_turns: 2,
            protect_pinned_prefix: true,
        }
    }
}

impl BudgetPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn with_max_cost_usd(mut self, max_cost_usd: f64) -> Self {
        self.max_cost_usd = Some(max_cost_usd);
        self
    }

    pub fn with_stratum_limit(mut self, stratum: Stratum, limit: usize) -> Self {
        self.max_stratum_tokens.insert(stratum, limit);
        self
    }

    pub fn with_min_recent_turns(mut self, min_recent_turns: usize) -> Self {
        self.min_recent_turns = min_recent_turns;
        self
    }

    pub fn with_protect_pinned_prefix(mut self, protect: bool) -> Self {
        self.protect_pinned_prefix = protect;
        self
    }
}

/// Result of evaluating a [`ContextFrame`] against a [`BudgetPolicy`] and [`PricingModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetCheck {
    pub estimated_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub uncached_tokens: usize,
    pub estimated_cost_usd: f64,
    pub within_budget: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_utilization: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_utilization: Option<f64>,
    pub stratum_tokens: BTreeMap<Stratum, usize>,
    pub violations: Vec<BudgetViolation>,
}

/// Evaluate whether `frame` satisfies `policy` under `pricing`.
///
/// If `cached_baseline` is provided and the shared prefix meets `pricing.min_cache_tokens`,
/// prefix tokens shared with `cached_baseline` are billed at `pricing.cached_input_per_million_usd`.
pub fn check_budget(
    frame: &ContextFrame,
    policy: &BudgetPolicy,
    pricing: &PricingModel,
    cached_baseline: Option<&ContextFrame>,
) -> BudgetCheck {
    let ordered = frame.ordered_blocks();
    let mut stratum_tokens: BTreeMap<Stratum, usize> = BTreeMap::new();
    let mut estimated_tokens = 0usize;

    for block in &ordered {
        let tok = block.estimated_tokens();
        estimated_tokens += tok;
        *stratum_tokens.entry(block.stratum).or_insert(0) += tok;
    }

    let raw_cached = cached_baseline
        .map(|base| base.compare_prefix(frame).matched_tokens.min(estimated_tokens))
        .unwrap_or(0);
    let cached_prefix_tokens = if raw_cached >= pricing.min_cache_tokens {
        raw_cached
    } else {
        0
    };
    let uncached_tokens = estimated_tokens.saturating_sub(cached_prefix_tokens);

    let estimated_cost_usd = if cached_prefix_tokens > 0 {
        pricing.actual_cost_usd(cached_prefix_tokens, uncached_tokens)
    } else {
        pricing.uncached_cost_usd(estimated_tokens)
    };

    let mut violations = Vec::new();
    if let Some(limit) = policy.max_tokens {
        if estimated_tokens > limit {
            violations.push(BudgetViolation::TotalTokensExceeded {
                actual: estimated_tokens,
                limit,
            });
        }
    }
    if let Some(limit_usd) = policy.max_cost_usd {
        if estimated_cost_usd > limit_usd {
            violations.push(BudgetViolation::CostExceeded {
                actual_usd: estimated_cost_usd,
                limit_usd,
            });
        }
    }
    for (&stratum, &limit) in &policy.max_stratum_tokens {
        let actual = stratum_tokens.get(&stratum).copied().unwrap_or(0);
        if actual > limit {
            violations.push(BudgetViolation::StratumTokensExceeded {
                stratum,
                actual,
                limit,
            });
        }
    }

    let token_utilization = policy.max_tokens.map(|limit| {
        if limit == 0 {
            if estimated_tokens == 0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            estimated_tokens as f64 / limit as f64
        }
    });
    let cost_utilization = policy.max_cost_usd.map(|limit| {
        if limit <= 0.0 {
            if estimated_cost_usd == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            estimated_cost_usd / limit
        }
    });

    BudgetCheck {
        estimated_tokens,
        cached_prefix_tokens,
        uncached_tokens,
        estimated_cost_usd,
        within_budget: violations.is_empty(),
        token_utilization,
        cost_utilization,
        stratum_tokens,
        violations,
    }
}

/// Prefix-cache-aware compaction policy applied when a frame exceeds its [`BudgetPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum CompactionStrategy {
    /// Drop oldest `Turn` blocks down to `keep_recent`.
    DropOldestTurns { keep_recent: usize },
    /// Prefix-cache-friendly batch eviction: drop turns in fixed multiples of `batch_size`
    /// instead of shifting the window every single turn.
    CheckpointBatch {
        batch_size: usize,
        keep_recent: usize,
    },
    /// Replace dropped oldest turns with a single deterministic compact digest block
    /// (emitted as `Role::Assistant` in `Turn` so stable prefix strata stay 100% cache-warm).
    SummarizeOldestTurns {
        keep_recent: usize,
        summary_block_id: String,
        max_summary_chars: usize,
    },
    /// Deterministically truncate oversized `Role::Tool` outputs older than `keep_recent`,
    /// falling back to dropping oldest turns if still over budget.
    TruncateToolOutputs {
        max_tool_output_chars: usize,
        keep_recent: usize,
    },
    /// Prune expired/oldest `MemorySlice` blocks first, then drop oldest `Turn` blocks if needed.
    PruneMemoryThenTurns {
        keep_recent_turns: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elapsed_secs: Option<u64>,
    },
}

/// Output of [`compact_frame`], including prefix-cache preservation metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionResult {
    pub frame: ContextFrame,
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub tokens_saved: usize,
    pub dropped_block_ids: Vec<String>,
    pub truncated_block_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary_block_id: Option<String>,
    pub preserved_prefix_blocks: usize,
    pub preserved_prefix_ratio: f64,
    pub within_budget: bool,
}

/// Compact `frame` to satisfy `policy` using `strategy` while preserving stable prefix strata.
pub fn compact_frame(
    frame: &ContextFrame,
    policy: &BudgetPolicy,
    strategy: &CompactionStrategy,
    pricing: &PricingModel,
) -> CompactionResult {
    let before_check = check_budget(frame, policy, pricing, None);
    let before_tokens = before_check.estimated_tokens;

    if before_check.within_budget {
        let total_blocks = frame.len();
        return CompactionResult {
            frame: frame.clone(),
            before_tokens,
            after_tokens: before_tokens,
            tokens_saved: 0,
            dropped_block_ids: Vec::new(),
            truncated_block_ids: Vec::new(),
            summary_block_id: None,
            preserved_prefix_blocks: total_blocks,
            preserved_prefix_ratio: 1.0,
            within_budget: true,
        };
    }

    let mut blocks: Vec<ContextBlock> = frame.ordered_blocks().into_iter().cloned().collect();
    let mut dropped_block_ids = Vec::new();
    let mut truncated_block_ids = Vec::new();
    let mut summary_block_id = None;

    match strategy {
        CompactionStrategy::DropOldestTurns { keep_recent } => {
            let keep = (*keep_recent).max(policy.min_recent_turns);
            drop_oldest_turns_until_budget(
                &mut blocks,
                frame.memory_ordering(),
                policy,
                pricing,
                keep,
                1,
                &mut dropped_block_ids,
            );
        }
        CompactionStrategy::CheckpointBatch {
            batch_size,
            keep_recent,
        } => {
            let batch = (*batch_size).max(1);
            let keep = (*keep_recent).max(policy.min_recent_turns);
            drop_oldest_turns_until_budget(
                &mut blocks,
                frame.memory_ordering(),
                policy,
                pricing,
                keep,
                batch,
                &mut dropped_block_ids,
            );
        }
        CompactionStrategy::SummarizeOldestTurns {
            keep_recent,
            summary_block_id: sum_id,
            max_summary_chars,
        } => {
            let keep = (*keep_recent).max(policy.min_recent_turns);
            let removed_turns = collect_oldest_turns_until_budget(
                &mut blocks,
                frame.memory_ordering(),
                policy,
                pricing,
                keep,
                &mut dropped_block_ids,
            );
            if !removed_turns.is_empty() {
                let digest = build_deterministic_turn_digest(&removed_turns, *max_summary_chars);
                let final_id = unique_block_id(sum_id, &blocks);
                if let Ok(sum_block) = ContextBlock::turn(
                    final_id.clone(),
                    Role::Assistant,
                    digest,
                    None,
                    Some("ctxir_compactor".to_owned()),
                ) {
                    let insert_pos = blocks
                        .iter()
                        .position(|b| b.stratum == Stratum::Turn || b.stratum == Stratum::Ephemeral)
                        .unwrap_or(blocks.len());
                    blocks.insert(insert_pos, sum_block);
                    summary_block_id = Some(final_id);
                }
            }
        }
        CompactionStrategy::TruncateToolOutputs {
            max_tool_output_chars,
            keep_recent,
        } => {
            let keep = (*keep_recent).max(policy.min_recent_turns);
            let turn_indices: Vec<usize> = blocks
                .iter()
                .enumerate()
                .filter_map(|(i, b)| (b.stratum == Stratum::Turn).then_some(i))
                .collect();
            let protected_start = turn_indices.len().saturating_sub(keep);
            for &idx in &turn_indices[..protected_start] {
                if let BlockPayload::Message {
                    role: Role::Tool,
                    content,
                    ..
                } = &mut blocks[idx].payload
                {
                    if content.chars().count() > *max_tool_output_chars {
                        *content = truncate_deterministically(content, *max_tool_output_chars);
                        truncated_block_ids.push(blocks[idx].id.clone());
                    }
                }
            }

            let mid_frame = ContextFrame::from_blocks(blocks.clone(), frame.memory_ordering());
            if !check_budget(&mid_frame, policy, pricing, None).within_budget {
                drop_oldest_turns_until_budget(
                    &mut blocks,
                    frame.memory_ordering(),
                    policy,
                    pricing,
                    keep,
                    1,
                    &mut dropped_block_ids,
                );
            }
        }
        CompactionStrategy::PruneMemoryThenTurns {
            keep_recent_turns,
            elapsed_secs,
        } => {
            if let Some(elapsed) = *elapsed_secs {
                let mut i = 0;
                while i < blocks.len() {
                    let is_expired = matches!(
                        &blocks[i].payload,
                        BlockPayload::Memory {
                            provenance: Some(prov),
                            ..
                        } if prov.ttl_secs.is_some_and(|ttl| elapsed > ttl)
                    );
                    if blocks[i].stratum == Stratum::MemorySlice && is_expired {
                        let removed = blocks.remove(i);
                        dropped_block_ids.push(removed.id);
                    } else {
                        i += 1;
                    }
                }
            }

            loop {
                let candidate = ContextFrame::from_blocks(blocks.clone(), frame.memory_ordering());
                let check = check_budget(&candidate, policy, pricing, None);
                if check.within_budget {
                    break;
                }
                if let Some(pos) = blocks
                    .iter()
                    .position(|b| b.stratum == Stratum::MemorySlice)
                {
                    let removed = blocks.remove(pos);
                    dropped_block_ids.push(removed.id);
                } else {
                    break;
                }
            }

            let keep = (*keep_recent_turns).max(policy.min_recent_turns);
            drop_oldest_turns_until_budget(
                &mut blocks,
                frame.memory_ordering(),
                policy,
                pricing,
                keep,
                1,
                &mut dropped_block_ids,
            );
        }
    }

    let compacted = ContextFrame::from_blocks(blocks, frame.memory_ordering());
    let after_check = check_budget(&compacted, policy, pricing, None);
    let after_tokens = after_check.estimated_tokens;
    let cmp = frame.compare_prefix(&compacted);

    CompactionResult {
        frame: compacted,
        before_tokens,
        after_tokens,
        tokens_saved: before_tokens.saturating_sub(after_tokens),
        dropped_block_ids,
        truncated_block_ids,
        summary_block_id,
        preserved_prefix_blocks: cmp.matched_blocks,
        preserved_prefix_ratio: cmp.prefix_hit_ratio,
        within_budget: after_check.within_budget,
    }
}

/// Cumulative token and dollar spend tracker across a multi-turn or multi-agent session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BudgetLedger {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_session_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_session_cost_usd: Option<f64>,
    pub total_tokens: usize,
    pub total_cached_tokens: usize,
    pub total_uncached_tokens: usize,
    pub total_cost_usd: f64,
    pub request_count: usize,
}

impl BudgetLedger {
    pub fn new(max_session_tokens: Option<usize>, max_session_cost_usd: Option<f64>) -> Self {
        Self {
            max_session_tokens,
            max_session_cost_usd,
            total_tokens: 0,
            total_cached_tokens: 0,
            total_uncached_tokens: 0,
            total_cost_usd: 0.0,
            request_count: 0,
        }
    }

    pub fn is_exceeded(&self) -> bool {
        let tok_over = self
            .max_session_tokens
            .is_some_and(|limit| self.total_tokens > limit);
        let cost_over = self
            .max_session_cost_usd
            .is_some_and(|limit| self.total_cost_usd > limit);
        tok_over || cost_over
    }

    pub fn would_exceed(&self, additional_tokens: usize, additional_cost_usd: f64) -> bool {
        let tok_over = self
            .max_session_tokens
            .is_some_and(|limit| self.total_tokens + additional_tokens > limit);
        let cost_over = self
            .max_session_cost_usd
            .is_some_and(|limit| self.total_cost_usd + additional_cost_usd > limit);
        tok_over || cost_over
    }

    pub fn remaining_tokens(&self) -> Option<usize> {
        self.max_session_tokens
            .map(|limit| limit.saturating_sub(self.total_tokens))
    }

    pub fn remaining_cost_usd(&self) -> Option<f64> {
        self.max_session_cost_usd
            .map(|limit| (limit - self.total_cost_usd).max(0.0))
    }

    /// Record a request's token usage and cost, returning `Err(CtxError::BudgetExceeded)` if
    /// the session budget is breached.
    pub fn record_tokens(
        &mut self,
        total_tokens: usize,
        cached_tokens: usize,
        pricing: &PricingModel,
    ) -> Result<(), CtxError> {
        let cached = cached_tokens.min(total_tokens);
        let uncached = total_tokens.saturating_sub(cached);
        let cost = if cached >= pricing.min_cache_tokens && cached > 0 {
            pricing.actual_cost_usd(cached, uncached)
        } else {
            pricing.uncached_cost_usd(total_tokens)
        };
        self.apply_charge(total_tokens, cached, uncached, cost)
    }

    /// Record a [`RequestSimResult`] directly from [`crate::PrefixCacheSimulator`].
    pub fn record_sim_result(&mut self, result: &RequestSimResult) -> Result<(), CtxError> {
        self.apply_charge(
            result.total_tokens,
            result.cached_tokens,
            result.prefill_tokens,
            result.actual_cost_usd,
        )
    }

    fn apply_charge(
        &mut self,
        total_tokens: usize,
        cached_tokens: usize,
        uncached_tokens: usize,
        cost_usd: f64,
    ) -> Result<(), CtxError> {
        self.total_tokens += total_tokens;
        self.total_cached_tokens += cached_tokens;
        self.total_uncached_tokens += uncached_tokens;
        self.total_cost_usd += cost_usd;
        self.request_count += 1;

        if let Some(limit) = self.max_session_tokens {
            if self.total_tokens > limit {
                return Err(CtxError::BudgetExceeded(format!(
                    "session token budget exceeded: {} > {} tokens",
                    self.total_tokens, limit
                )));
            }
        }
        if let Some(limit) = self.max_session_cost_usd {
            if self.total_cost_usd > limit {
                return Err(CtxError::BudgetExceeded(format!(
                    "session cost budget exceeded: ${:.6} > ${:.6}",
                    self.total_cost_usd, limit
                )));
            }
        }
        Ok(())
    }
}

fn drop_oldest_turns_until_budget(
    blocks: &mut Vec<ContextBlock>,
    ordering: crate::MemoryOrdering,
    policy: &BudgetPolicy,
    pricing: &PricingModel,
    keep_recent: usize,
    batch_size: usize,
    dropped_ids: &mut Vec<String>,
) {
    loop {
        let candidate = ContextFrame::from_blocks(blocks.clone(), ordering);
        if check_budget(&candidate, policy, pricing, None).within_budget {
            break;
        }
        let turn_positions: Vec<usize> = blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (b.stratum == Stratum::Turn).then_some(i))
            .collect();
        if turn_positions.len() <= keep_recent {
            break;
        }
        let droppable = turn_positions.len() - keep_recent;
        let to_drop = batch_size.min(droppable).max(1);
        let slice_to_drop = &turn_positions[..to_drop];
        for &idx in slice_to_drop {
            dropped_ids.push(blocks[idx].id.clone());
        }
        for &idx in slice_to_drop.iter().rev() {
            blocks.remove(idx);
        }
    }
}

fn collect_oldest_turns_until_budget(
    blocks: &mut Vec<ContextBlock>,
    ordering: crate::MemoryOrdering,
    policy: &BudgetPolicy,
    pricing: &PricingModel,
    keep_recent: usize,
    dropped_ids: &mut Vec<String>,
) -> Vec<ContextBlock> {
    let mut removed = Vec::new();
    loop {
        let candidate = ContextFrame::from_blocks(blocks.clone(), ordering);
        if check_budget(&candidate, policy, pricing, None).within_budget {
            break;
        }
        let turn_positions: Vec<usize> = blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (b.stratum == Stratum::Turn).then_some(i))
            .collect();
        if turn_positions.len() <= keep_recent {
            break;
        }
        let oldest = blocks.remove(turn_positions[0]);
        dropped_ids.push(oldest.id.clone());
        removed.push(oldest);
    }
    removed
}

pub(crate) fn build_deterministic_turn_digest(turns: &[ContextBlock], max_chars: usize) -> String {
    let mut out = format!("[Compacted digest of {} prior turns]\n", turns.len());
    let budget = max_chars.max(80);
    let per_turn_chars = ((budget.saturating_sub(out.len())) / turns.len().max(1)).clamp(24, 160);

    for turn in turns {
        if out.chars().count() >= budget {
            break;
        }
        if let BlockPayload::Message { role, content, .. } = &turn.payload {
            let single_line = content.split_whitespace().collect::<Vec<_>>().join(" ");
            let snippet = truncate_deterministically(&single_line, per_turn_chars);
            let line = format!("- {} ({}): {}\n", turn.id, role.as_str(), snippet);
            if out.chars().count() + line.chars().count() <= budget {
                out.push_str(&line);
            } else {
                let remaining = budget.saturating_sub(out.chars().count());
                if remaining > 12 {
                    out.push_str(&truncate_deterministically(&line, remaining));
                }
                break;
            }
        }
    }
    out.trim_end().to_owned()
}

fn truncate_deterministically(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    let omitted = total.saturating_sub(max_chars);
    let suffix = format!(" [... truncated {omitted} chars]");
    let suffix_len = suffix.chars().count();
    let keep = max_chars.saturating_sub(suffix_len);
    let head: String = text.chars().take(keep).collect();
    if keep == 0 {
        text.chars().take(max_chars).collect()
    } else {
        format!("{head}{suffix}")
    }
}

fn unique_block_id(base: &str, existing: &[ContextBlock]) -> String {
    let used: HashSet<&str> = existing.iter().map(|b| b.id.as_str()).collect();
    if !used.contains(base) {
        return base.to_owned();
    }
    let mut n = 1usize;
    loop {
        let candidate = format!("{base}-{n}");
        if !used.contains(candidate.as_str()) {
            return candidate;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Provenance;
    use crate::lint::lint_frame;

    #[test]
    fn budget_check_uses_cached_baseline_discount_and_detects_violations() {
        let base = ContextFrame::new()
            .with_pinned_prefix("sys", "S".repeat(5000))
            .unwrap();
        let next = base
            .with_turn("u1", Role::User, "Hello world", None, None)
            .unwrap();

        let pricing = PricingModel::anthropic_like();
        let policy = BudgetPolicy::new().with_max_tokens(500);

        let cold = check_budget(&next, &policy, &pricing, None);
        assert!(!cold.within_budget);
        assert_eq!(cold.cached_prefix_tokens, 0);
        assert!(matches!(
            cold.violations[0],
            BudgetViolation::TotalTokensExceeded { .. }
        ));

        let warm = check_budget(&next, &policy, &pricing, Some(&base));
        assert!(warm.cached_prefix_tokens > 1024);
        assert!(warm.estimated_cost_usd < cold.estimated_cost_usd);
    }

    #[test]
    fn checkpoint_batch_and_summarize_preserve_pinned_prefix_and_pass_linter() {
        let mut frame = ContextFrame::new()
            .with_pinned_prefix("sys", "Fleet specification. ".repeat(60))
            .unwrap();
        for i in 0..10 {
            frame = frame
                .with_turn(
                    format!("t{i}"),
                    Role::User,
                    format!("Turn {i} payload: {}", "X".repeat(300)),
                    None,
                    None,
                )
                .unwrap();
        }

        let policy = BudgetPolicy::new()
            .with_max_tokens(750)
            .with_min_recent_turns(2);
        let pricing = PricingModel::openai_like();

        let batch_res = compact_frame(
            &frame,
            &policy,
            &CompactionStrategy::CheckpointBatch {
                batch_size: 4,
                keep_recent: 2,
            },
            &pricing,
        );
        assert!(batch_res.within_budget);
        assert_eq!(batch_res.dropped_block_ids.len() % 4, 0);
        assert_eq!(batch_res.preserved_prefix_blocks, 1);
        assert!(batch_res.tokens_saved > 0);

        let sum_res = compact_frame(
            &frame,
            &policy,
            &CompactionStrategy::SummarizeOldestTurns {
                keep_recent: 2,
                summary_block_id: "turn-digest".to_owned(),
                max_summary_chars: 300,
            },
            &pricing,
        );
        assert_eq!(sum_res.summary_block_id.as_deref(), Some("turn-digest"));
        assert_eq!(sum_res.preserved_prefix_blocks, 1);
        let lint = lint_frame(&sum_res.frame);
        assert!(lint.is_clean(), "unexpected lint findings: {:?}", lint.findings);
    }

    #[test]
    fn truncate_tool_outputs_and_prune_memory_ttl_work() {
        let frame = ContextFrame::new()
            .with_pinned_prefix("sys", "Base rules")
            .unwrap()
            .with_memory_slice(
                "stale-mem",
                "Old cache entry. ".repeat(80),
                Some(Provenance::new("kb://old").with_ttl_secs(60)),
            )
            .unwrap()
            .with_memory_slice(
                "fresh-mem",
                "Fresh runbook.",
                Some(Provenance::new("kb://fresh").with_ttl_secs(3600)),
            )
            .unwrap()
            .with_turn(
                "tool-1",
                Role::Tool,
                "LOG LINE\n".repeat(300),
                Some("call_1".to_owned()),
                Some("kubectl_logs".to_owned()),
            )
            .unwrap()
            .with_turn("u1", Role::User, "Summarize error", None, None)
            .unwrap();

        let pricing = PricingModel::vllm_cluster();
        let policy = BudgetPolicy::new()
            .with_max_tokens(300)
            .with_min_recent_turns(1);

        let trunc = compact_frame(
            &frame,
            &policy,
            &CompactionStrategy::TruncateToolOutputs {
                max_tool_output_chars: 120,
                keep_recent: 1,
            },
            &pricing,
        );
        assert_eq!(trunc.truncated_block_ids, vec!["tool-1".to_owned()]);
        assert!(trunc.tokens_saved > 500);

        let pruned = compact_frame(
            &frame,
            &policy,
            &CompactionStrategy::PruneMemoryThenTurns {
                keep_recent_turns: 1,
                elapsed_secs: Some(120),
            },
            &pricing,
        );
        assert!(pruned.dropped_block_ids.contains(&"stale-mem".to_owned()));
    }

    #[test]
    fn budget_ledger_enforces_cumulative_session_cap() {
        let mut ledger = BudgetLedger::new(Some(10_000), Some(0.02));
        let pricing = PricingModel::openai_like();

        assert!(ledger.record_tokens(4_000, 0, &pricing).is_ok());
        assert!(!ledger.is_exceeded());
        assert_eq!(ledger.remaining_tokens(), Some(6_000));

        let err = ledger.record_tokens(8_000, 4_000, &pricing).unwrap_err();
        assert!(matches!(err, CtxError::BudgetExceeded(_)));
        assert!(ledger.is_exceeded());
    }
}
