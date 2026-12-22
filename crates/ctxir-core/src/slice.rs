use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::block::{BlockPayload, ContextBlock, Role, Stratum};
use crate::budget::build_deterministic_turn_digest;
use crate::context::ContextFrame;

/// Policy controlling how a parent [`ContextFrame`] is sliced for a lightweight sub-agent
/// while maximizing shared KV-cache prefix reuse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlicePolicy {
    /// Inherit all blocks up to and including this stratum (default: `Stratum::MemorySlice`).
    pub inherit_through: Stratum,
    /// Optional allowlist of tool names. Setting this filters `ToolSet` blocks (note: mutating
    /// `ToolSet` changes its prefix hash relative to the parent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// Optional allowlist of `Provenance.scope` values for `MemorySlice` blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_memory_scopes: Option<Vec<String>>,
    /// When `allowed_memory_scopes` is set, whether to keep `MemorySlice` blocks without a scope.
    pub include_unscoped_memory: bool,
    /// Number of most recent parent `Turn` blocks to carry into the sub-agent (default: `0`).
    pub recent_turns: usize,
    /// If `true` and parent turns were omitted, append a compact deterministic handoff digest
    /// turn *after* the shared prefix so parent `PinnedPrefix + ToolSet + MemorySlice` KV cache
    /// remains intact.
    pub include_handoff_summary: bool,
    /// Maximum character budget for the generated handoff digest.
    pub max_handoff_chars: usize,
    /// Optional sub-agent task instruction appended as a `Role::User` turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_prompt: Option<String>,
    /// Block ID for the appended task turn (default: `"subagent-task"`).
    pub task_block_id: String,
    /// Whether to carry parent `Ephemeral` blocks into the sub-agent (default: `false`).
    pub preserve_ephemeral: bool,
    /// Optional hard token ceiling for the sliced sub-agent frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
}

impl Default for SlicePolicy {
    fn default() -> Self {
        Self {
            inherit_through: Stratum::MemorySlice,
            allowed_tools: None,
            allowed_memory_scopes: None,
            include_unscoped_memory: true,
            recent_turns: 0,
            include_handoff_summary: false,
            max_handoff_chars: 800,
            task_prompt: None,
            task_block_id: "subagent-task".to_owned(),
            preserve_ephemeral: false,
            max_tokens: None,
        }
    }
}

impl SlicePolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_inherit_through(mut self, stratum: Stratum) -> Self {
        self.inherit_through = stratum;
        self
    }

    pub fn with_allowed_tools(mut self, tools: Vec<String>) -> Self {
        self.allowed_tools = Some(tools);
        self
    }

    pub fn with_allowed_memory_scopes(mut self, scopes: Vec<String>) -> Self {
        self.allowed_memory_scopes = Some(scopes);
        self
    }

    pub fn with_include_unscoped_memory(mut self, include: bool) -> Self {
        self.include_unscoped_memory = include;
        self
    }

    pub fn with_recent_turns(mut self, n: usize) -> Self {
        self.recent_turns = n;
        self
    }

    pub fn with_handoff_summary(mut self, enabled: bool) -> Self {
        self.include_handoff_summary = enabled;
        self
    }

    pub fn with_max_handoff_chars(mut self, max_chars: usize) -> Self {
        self.max_handoff_chars = max_chars;
        self
    }

    pub fn with_task_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.task_prompt = Some(prompt.into());
        self
    }

    pub fn with_task_block_id(mut self, id: impl Into<String>) -> Self {
        self.task_block_id = id.into();
        self
    }

    pub fn with_preserve_ephemeral(mut self, preserve: bool) -> Self {
        self.preserve_ephemeral = preserve;
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

/// Output of [`slice_for_subagent`], reporting token savings and exact KV-cache prefix reuse
/// relative to the parent frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SliceReport {
    pub frame: ContextFrame,
    pub parent_tokens: usize,
    pub slice_tokens: usize,
    pub tokens_saved: usize,
    pub token_reduction_pct: f64,
    pub shared_prefix_blocks: usize,
    pub shared_prefix_tokens: usize,
    pub parent_prefix_hit_ratio: f64,
    pub included_block_ids: Vec<String>,
    pub omitted_block_ids: Vec<String>,
    pub prefix_cache_preserved: bool,
}

/// Slice a parent [`ContextFrame`] into a lean sub-agent frame according to `policy`.
pub fn slice_for_subagent(parent: &ContextFrame, policy: &SlicePolicy) -> SliceReport {
    let ordered = parent.ordered_blocks();
    let parent_tokens = parent.estimated_tokens();

    let allowed_tools: Option<HashSet<&str>> = policy
        .allowed_tools
        .as_ref()
        .map(|list| list.iter().map(String::as_str).collect());
    let allowed_scopes: Option<HashSet<&str>> = policy
        .allowed_memory_scopes
        .as_ref()
        .map(|list| list.iter().map(String::as_str).collect());

    let mut inherited_blocks: Vec<ContextBlock> = Vec::new();
    let mut parent_turns: Vec<ContextBlock> = Vec::new();
    let mut ephemeral_blocks: Vec<ContextBlock> = Vec::new();
    let mut omitted_block_ids: Vec<String> = Vec::new();

    for block in ordered {
        match block.stratum {
            Stratum::Turn => {
                parent_turns.push(block.clone());
            }
            Stratum::Ephemeral => {
                if policy.preserve_ephemeral {
                    ephemeral_blocks.push(block.clone());
                } else {
                    omitted_block_ids.push(block.id.clone());
                }
            }
            Stratum::PinnedPrefix => {
                if Stratum::PinnedPrefix <= policy.inherit_through {
                    inherited_blocks.push(block.clone());
                } else {
                    omitted_block_ids.push(block.id.clone());
                }
            }
            Stratum::ToolSet => {
                if Stratum::ToolSet > policy.inherit_through {
                    omitted_block_ids.push(block.id.clone());
                    continue;
                }
                if let Some(ref allow) = allowed_tools {
                    if let BlockPayload::Tools { tools } = &block.payload {
                        let filtered: Vec<_> = tools
                            .iter()
                            .filter(|t| allow.contains(t.name.as_str()))
                            .cloned()
                            .collect();
                        if filtered.is_empty() {
                            omitted_block_ids.push(block.id.clone());
                        } else if let Ok(rebuilt) =
                            ContextBlock::tool_set(block.id.clone(), filtered)
                        {
                            inherited_blocks
                                .push(rebuilt.with_cache_breakpoint(block.cache_breakpoint));
                        }
                    }
                } else {
                    inherited_blocks.push(block.clone());
                }
            }
            Stratum::MemorySlice => {
                if Stratum::MemorySlice > policy.inherit_through {
                    omitted_block_ids.push(block.id.clone());
                    continue;
                }
                if let Some(ref allow) = allowed_scopes {
                    let keep = match &block.payload {
                        BlockPayload::Memory {
                            provenance: Some(prov),
                            ..
                        } => match prov.scope.as_deref() {
                            Some(scope) => allow.contains(scope),
                            None => policy.include_unscoped_memory,
                        },
                        BlockPayload::Memory {
                            provenance: None, ..
                        } => policy.include_unscoped_memory,
                        _ => false,
                    };
                    if keep {
                        inherited_blocks.push(block.clone());
                    } else {
                        omitted_block_ids.push(block.id.clone());
                    }
                } else {
                    inherited_blocks.push(block.clone());
                }
            }
        }
    }

    let keep_turn_count = if policy.inherit_through >= Stratum::Turn && policy.recent_turns == 0 {
        parent_turns.len()
    } else {
        policy.recent_turns.min(parent_turns.len())
    };
    let split_at = parent_turns.len().saturating_sub(keep_turn_count);
    let omitted_turns = &parent_turns[..split_at];
    let mut kept_turns: Vec<ContextBlock> = parent_turns[split_at..].to_vec();
    for t in omitted_turns {
        omitted_block_ids.push(t.id.clone());
    }

    let mut handoff_block: Option<ContextBlock> = None;
    if policy.include_handoff_summary && !omitted_turns.is_empty() {
        let digest = build_deterministic_turn_digest(omitted_turns, policy.max_handoff_chars);
        let used_ids: HashSet<&str> = inherited_blocks
            .iter()
            .chain(kept_turns.iter())
            .chain(ephemeral_blocks.iter())
            .map(|b| b.id.as_str())
            .collect();
        let handoff_id = if !used_ids.contains("subagent-handoff") {
            "subagent-handoff".to_owned()
        } else {
            format!("subagent-handoff-{}", omitted_turns.len())
        };
        if let Ok(block) = ContextBlock::turn(
            handoff_id,
            Role::Assistant,
            digest,
            None,
            Some("ctxir_handoff".to_owned()),
        ) {
            handoff_block = Some(block);
        }
    }

    let task_block: Option<ContextBlock> = policy.task_prompt.as_ref().and_then(|prompt| {
        let used_ids: HashSet<&str> = inherited_blocks
            .iter()
            .chain(kept_turns.iter())
            .chain(handoff_block.iter())
            .chain(ephemeral_blocks.iter())
            .map(|b| b.id.as_str())
            .collect();
        let mut task_id = policy.task_block_id.clone();
        if task_id.trim().is_empty() {
            task_id = "subagent-task".to_owned();
        }
        if used_ids.contains(task_id.as_str()) {
            task_id = format!("{task_id}-sub");
        }
        ContextBlock::turn(task_id, Role::User, prompt.clone(), None, None).ok()
    });

    if let Some(limit) = policy.max_tokens {
        let calc_tokens = |kt: &[ContextBlock], hb: &Option<ContextBlock>| -> usize {
            let mut tmp = inherited_blocks.clone();
            if let Some(h) = hb {
                tmp.push(h.clone());
            }
            tmp.extend(kt.iter().cloned());
            if let Some(ref t) = task_block {
                tmp.push(t.clone());
            }
            tmp.extend(ephemeral_blocks.iter().cloned());
            ContextFrame::from_blocks(tmp, parent.memory_ordering()).estimated_tokens()
        };

        while !kept_turns.is_empty() && calc_tokens(&kept_turns, &handoff_block) > limit {
            let dropped = kept_turns.remove(0);
            omitted_block_ids.push(dropped.id);
        }
        if handoff_block.is_some() && calc_tokens(&kept_turns, &handoff_block) > limit {
            handoff_block = None;
        }
    }

    let mut final_blocks = inherited_blocks;
    if let Some(h) = handoff_block {
        final_blocks.push(h);
    }
    final_blocks.extend(kept_turns);
    if let Some(t) = task_block {
        final_blocks.push(t);
    }
    final_blocks.extend(ephemeral_blocks);

    let slice_frame = ContextFrame::from_blocks(final_blocks, parent.memory_ordering());
    let slice_tokens = slice_frame.estimated_tokens();
    let tokens_saved = parent_tokens.saturating_sub(slice_tokens);
    let token_reduction_pct = if parent_tokens > 0 {
        (tokens_saved as f64 / parent_tokens as f64) * 100.0
    } else {
        0.0
    };

    let cmp = parent.compare_prefix(&slice_frame);
    let included_block_ids: Vec<String> = slice_frame
        .ordered_blocks()
        .into_iter()
        .map(|b| b.id.clone())
        .collect();
    let prefix_cache_preserved = parent.is_empty() || cmp.matched_blocks > 0;

    SliceReport {
        frame: slice_frame,
        parent_tokens,
        slice_tokens,
        tokens_saved,
        token_reduction_pct,
        shared_prefix_blocks: cmp.matched_blocks,
        shared_prefix_tokens: cmp.matched_tokens,
        parent_prefix_hit_ratio: cmp.prefix_hit_ratio,
        included_block_ids,
        omitted_block_ids,
        prefix_cache_preserved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{Provenance, ToolDef};
    use crate::context::MemoryOrdering;
    use serde_json::json;

    #[test]
    fn subagent_slice_cuts_long_transcript_while_preserving_shared_kv_prefix() {
        let mut parent = ContextFrame::new()
            .with_memory_ordering(MemoryOrdering::SortById)
            .with_pinned_prefix("sys", "Enterprise fleet system prompt. ".repeat(150))
            .unwrap()
            .with_tool_set(
                "tools",
                vec![
                    ToolDef::new("kubectl_get", "List pods", json!({"type": "object"})).unwrap(),
                    ToolDef::new("sql_query", "Run SQL", json!({"type": "object"})).unwrap(),
                ],
            )
            .unwrap()
            .with_memory_slice(
                "mem-infra",
                "Infra runbook. ".repeat(60),
                Some(Provenance::new("kb://infra").with_scope("infra")),
            )
            .unwrap();

        for i in 0..25 {
            parent = parent
                .with_turn(
                    format!("turn-{i}"),
                    Role::User,
                    format!("Long transcript message #{i}: {}", "T".repeat(600)),
                    None,
                    None,
                )
                .unwrap();
        }

        let policy = SlicePolicy::new()
            .with_inherit_through(Stratum::MemorySlice)
            .with_recent_turns(2)
            .with_handoff_summary(true)
            .with_task_prompt("Inspect vLLM prefix cache hit rates on pool-a.");

        let report = slice_for_subagent(&parent, &policy);
        assert!(report.prefix_cache_preserved);
        assert_eq!(report.shared_prefix_blocks, 3);
        assert!(report.parent_prefix_hit_ratio > 0.60);
        assert!(report.token_reduction_pct > 55.0);
        assert!(report.included_block_ids.contains(&"subagent-handoff".to_owned()));
        assert!(report.included_block_ids.contains(&"subagent-task".to_owned()));
    }

    #[test]
    fn subagent_slice_enforces_memory_scopes_and_tool_allowlist() {
        let parent = ContextFrame::new()
            .with_pinned_prefix("sys", "Shared base")
            .unwrap()
            .with_tool_set(
                "tools",
                vec![
                    ToolDef::new("read_only", "Read", json!({})).unwrap(),
                    ToolDef::new("delete_all", "Danger", json!({})).unwrap(),
                ],
            )
            .unwrap()
            .with_memory_slice(
                "m-public",
                "Public docs",
                Some(Provenance::new("kb://pub").with_scope("public")),
            )
            .unwrap()
            .with_memory_slice(
                "m-secret",
                "Restricted billing data",
                Some(Provenance::new("kb://sec").with_scope("billing")),
            )
            .unwrap();

        let policy = SlicePolicy::new()
            .with_allowed_tools(vec!["read_only".to_owned()])
            .with_allowed_memory_scopes(vec!["public".to_owned()])
            .with_include_unscoped_memory(false);

        let report = slice_for_subagent(&parent, &policy);
        assert!(report.included_block_ids.contains(&"m-public".to_owned()));
        assert!(!report.included_block_ids.contains(&"m-secret".to_owned()));
        assert!(report.omitted_block_ids.contains(&"m-secret".to_owned()));
        assert_eq!(report.shared_prefix_blocks, 1);
    }
}
