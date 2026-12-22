pub mod block;
pub mod budget;
pub mod canonical;
pub mod compile;
pub mod context;
pub mod error;
pub mod exec;
pub mod hash;
pub mod lint;
pub mod mcp;
pub mod sim;
pub mod slice;
pub mod tokenizer;

pub use block::{BlockPayload, ContextBlock, MediaKind, Provenance, Role, Stratum, ToolDef};
pub use budget::{
    check_budget, compact_frame, BudgetCheck, BudgetLedger, BudgetPolicy, BudgetViolation,
    CompactionResult, CompactionStrategy,
};
pub use canonical::{estimate_tokens, normalize_text, to_canonical_json_string};
pub use compile::{compile_frame, CompileOptions, CompiledRequest, Provider};
pub use context::{ContextFrame, MemoryOrdering};
pub use error::CtxError;
pub use exec::{
    BudgetBreach, DecisionAction, EscalationPolicy, EscalationRouter, ExecutionBudget,
    ExecutionState, ExecutionTracker, ModelCandidate, ModelTier, RoutingDecision, StepOutcome,
    TaskSignals,
};
pub use hash::{
    compare_prefix_chains, compute_prefix_chain, rank_replicas_hrw, Divergence, DivergenceReason,
    PrefixEntry, PrefixMatch,
};
pub use lint::{
    line_is_volatile, lint_frame, lint_sequence, LintCode, LintFinding, LintReport, LintSeverity,
    SequenceLintReport,
};
pub use mcp::{export_mcp_tools, parse_mcp_tools, parse_mcp_tools_json, McpImportOptions};
pub use sim::{
    compare_workloads, PrefixCacheSimulator, PricingModel, RequestSimResult, SimulationSummary,
    WorkloadComparison,
};
pub use slice::{slice_for_subagent, SlicePolicy, SliceReport};
pub use tokenizer::{
    block_tokenizable_text, count_frame_tokens, count_frame_tokens_with, BpeTokenizer,
    TokenCountReport, TokenCounter, TokenizerProfile,
};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ephemeral_inserted_first_is_still_emitted_last() {
        let frame = ContextFrame::new()
            .with_ephemeral("clock", "now=2026-12-22T15:00:00Z")
            .unwrap()
            .with_turn("u1", Role::User, "Explain KV cache", None, None)
            .unwrap()
            .with_memory_slice("rag-1", "KV cache stores attention keys/values.", None)
            .unwrap()
            .with_pinned_prefix("sys", "You are a systems architect.")
            .unwrap();

        let strata: Vec<Stratum> = frame.ordered_blocks().iter().map(|b| b.stratum).collect();
        assert_eq!(
            strata,
            vec![
                Stratum::PinnedPrefix,
                Stratum::MemorySlice,
                Stratum::Turn,
                Stratum::Ephemeral,
            ]
        );
    }

    #[test]
    fn shuffled_tools_and_schema_keys_produce_identical_prefix_hash() {
        let tools_a = vec![
            ToolDef::new(
                "read_file",
                "Read a file from disk",
                json!({
                    "type": "object",
                    "required": ["path"],
                    "properties": {
                        "path": { "type": "string", "description": "Absolute path" },
                        "offset": { "type": "integer" }
                    }
                }),
            )
            .unwrap(),
            ToolDef::new(
                "grep_search",
                "Search files by regex\r\n",
                json!({
                    "properties": { "query": { "type": "string" } },
                    "type": "object"
                }),
            )
            .unwrap(),
        ];

        let tools_b = vec![
            ToolDef::new(
                "grep_search",
                "Search files by regex\n",
                json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } }
                }),
            )
            .unwrap(),
            ToolDef::new(
                "read_file",
                "Read a file from disk",
                json!({
                    "properties": {
                        "offset": { "type": "integer" },
                        "path": { "description": "Absolute path", "type": "string" }
                    },
                    "required": ["path"],
                    "type": "object"
                }),
            )
            .unwrap(),
        ];

        let frame_a = ContextFrame::new()
            .with_pinned_prefix("sys", "System prompt")
            .unwrap()
            .with_tool_set("mcp-tools", tools_a)
            .unwrap();

        let frame_b = ContextFrame::new()
            .with_pinned_prefix("sys", "System prompt")
            .unwrap()
            .with_tool_set("mcp-tools", tools_b)
            .unwrap();

        assert_eq!(frame_a.root_prefix_hash(), frame_b.root_prefix_hash());
        let diff = frame_a.compare_prefix(&frame_b);
        assert_eq!(diff.matched_blocks, 2);
        assert!((diff.prefix_hit_ratio - 1.0).abs() < f64::EPSILON);
        assert!(diff.first_divergence.is_none());
    }

    #[test]
    fn updating_ephemeral_clock_preserves_stable_prefix_and_high_cache_hit() {
        let base = ContextFrame::new()
            .with_pinned_prefix("sys", "A".repeat(2000))
            .unwrap()
            .with_turn("t1", Role::User, "Hello", None, None)
            .unwrap()
            .with_ephemeral("clock", "2026-12-22T15:00:00Z")
            .unwrap();

        let next = base
            .upsert_ephemeral("clock", "2026-12-22T15:00:05Z")
            .unwrap();

        assert_eq!(base.stable_prefix_hash(), next.stable_prefix_hash());
        let diff = base.compare_prefix(&next);
        assert_eq!(diff.matched_blocks, 2);
        assert!(diff.prefix_hit_ratio > 0.90);
        let div = diff.first_divergence.expect("ephemeral should diverge");
        assert_eq!(div.index, 2);
        assert_eq!(div.right_stratum, Some(Stratum::Ephemeral));
        assert_eq!(div.reason, DivergenceReason::BlockContentChanged);
    }

    #[test]
    fn mutating_pinned_prefix_causes_zero_cache_hit_and_pinpoints_index_zero() {
        let a = ContextFrame::new()
            .with_pinned_prefix("sys", "Current time: 12:00. You are helpful.")
            .unwrap()
            .with_turn("t1", Role::User, "Analyze logs", None, None)
            .unwrap();

        let b = ContextFrame::new()
            .with_pinned_prefix("sys", "Current time: 12:01. You are helpful.")
            .unwrap()
            .with_turn("t1", Role::User, "Analyze logs", None, None)
            .unwrap();

        let diff = a.compare_prefix(&b);
        assert_eq!(diff.matched_blocks, 0);
        assert_eq!(diff.prefix_hit_ratio, 0.0);
        let div = diff.first_divergence.unwrap();
        assert_eq!(div.index, 0);
        assert_eq!(div.left_stratum, Some(Stratum::PinnedPrefix));
        assert_eq!(div.reason, DivergenceReason::BlockContentChanged);
    }

    #[test]
    fn subagent_fork_through_shares_pinned_tools_and_memory() {
        let parent = ContextFrame::new()
            .with_pinned_prefix("sys", "Shared fleet system instructions")
            .unwrap()
            .with_tool_set(
                "tools",
                vec![ToolDef::new("sql_query", "Run read-only SQL", json!({"type": "object"})).unwrap()],
            )
            .unwrap()
            .with_memory_slice(
                "mem-schema",
                "Orders table schema v3",
                Some(Provenance::new("catalog://orders").with_version("v3").with_scope("tenant-42")),
            )
            .unwrap()
            .with_turn("parent-u1", Role::User, "Investigate checkout latency", None, None)
            .unwrap();

        let child = parent
            .fork_through(Stratum::MemorySlice)
            .with_turn("child-u1", Role::User, "Check slow SQL queries", None, None)
            .unwrap();

        let diff = parent.compare_prefix(&child);
        assert_eq!(diff.matched_blocks, 3);
        let div = diff.first_divergence.unwrap();
        assert_eq!(div.index, 3);
        assert_eq!(div.left_stratum, Some(Stratum::Turn));
        assert_eq!(div.right_stratum, Some(Stratum::Turn));
        assert_eq!(div.reason, DivergenceReason::BlockOrderOrIdChanged);
    }

    #[test]
    fn sort_by_id_memory_ordering_normalizes_concurrent_rag_fetches() {
        let a = ContextFrame::new()
            .with_memory_ordering(MemoryOrdering::SortById)
            .with_memory_slice("doc-b", "Beta content", None)
            .unwrap()
            .with_memory_slice("doc-a", "Alpha content", None)
            .unwrap();

        let b = ContextFrame::new()
            .with_memory_ordering(MemoryOrdering::SortById)
            .with_memory_slice("doc-a", "Alpha content", None)
            .unwrap()
            .with_memory_slice("doc-b", "Beta content", None)
            .unwrap();

        assert_eq!(a.root_prefix_hash(), b.root_prefix_hash());
    }

    #[test]
    fn rejects_duplicate_block_and_tool_ids() {
        let err = ContextFrame::new()
            .with_pinned_prefix("sys", "one")
            .unwrap()
            .with_pinned_prefix("sys", "two")
            .unwrap_err();
        assert_eq!(err, CtxError::DuplicateBlockId("sys".into()));

        let t1 = ToolDef::new("run", "first", json!({})).unwrap();
        let t2 = ToolDef::new("run", "second", json!({})).unwrap();
        let err = ContextBlock::tool_set("tools", vec![t1, t2]).unwrap_err();
        assert_eq!(err, CtxError::DuplicateToolName("run".into()));
    }

    #[test]
    fn json_snapshot_roundtrip_preserves_prefix_hash_and_validates() {
        let frame = ContextFrame::new()
            .with_memory_ordering(MemoryOrdering::SortById)
            .with_pinned_prefix("sys", "Snapshot test prompt")
            .unwrap()
            .with_turn("u1", Role::User, "Hello snapshot", None, None)
            .unwrap();

        let serialized = frame.to_json().unwrap();
        let restored = ContextFrame::from_json(&serialized).unwrap();
        assert_eq!(frame, restored);
        assert_eq!(frame.root_prefix_hash(), restored.root_prefix_hash());
    }
}
