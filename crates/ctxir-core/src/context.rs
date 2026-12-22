use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::block::{ContextBlock, MediaKind, Provenance, Role, Stratum, ToolDef};
use crate::budget::{
    check_budget, compact_frame, BudgetCheck, BudgetPolicy, CompactionResult, CompactionStrategy,
};
use crate::canonical::{estimate_tokens, to_canonical_json_string};
use crate::compile::{compile_frame, CompileOptions, CompiledRequest, Provider};
use crate::error::CtxError;
use crate::hash::{compare_prefix_chains, compute_prefix_chain, PrefixEntry, PrefixMatch};
use crate::mcp::{parse_mcp_tools, McpImportOptions};
use crate::sim::PricingModel;
use crate::slice::{slice_for_subagent, SlicePolicy, SliceReport};
use crate::tokenizer::{count_frame_tokens, TokenCountReport, TokenCounter, TokenizerProfile};

/// Controls ordering of [`Stratum::MemorySlice`] blocks within a [`ContextFrame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryOrdering {
    /// Preserve insertion order (e.g., relevance-ranked RAG results).
    #[default]
    PreserveOrder,
    /// Sort memory slices deterministically by `block.id` so unordered/concurrent
    /// RAG or shared-memory fetches never bust prefix caches.
    SortById,
}

/// An immutable-friendly, prefix-cache-safe context frame composed of typed [`ContextBlock`]s.
///
/// Regardless of the order in which blocks are added, [`ContextFrame::ordered_blocks`] always
/// emits strata in strict cache-stability order:
/// `PinnedPrefix` -> `ToolSet` -> `MemorySlice` -> `Turn` -> `Ephemeral`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ContextFrame {
    blocks: Vec<ContextBlock>,
    memory_ordering: MemoryOrdering,
}

impl ContextFrame {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn from_blocks(blocks: Vec<ContextBlock>, memory_ordering: MemoryOrdering) -> Self {
        Self {
            blocks,
            memory_ordering,
        }
    }

    pub fn with_memory_ordering(mut self, ordering: MemoryOrdering) -> Self {
        self.memory_ordering = ordering;
        self
    }

    pub fn memory_ordering(&self) -> MemoryOrdering {
        self.memory_ordering
    }

    /// Fork this frame (e.g., for spawning a sub-agent). The forked frame starts with
    /// an identical canonical prefix so shared GPU KV-cache state is preserved.
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Fork this frame while keeping only strata up to and including `max_stratum`
    /// (for example, sharing `PinnedPrefix + ToolSet + MemorySlice` with a sub-agent
    /// without carrying over the parent's `Turn` or `Ephemeral` blocks).
    pub fn fork_through(&self, max_stratum: Stratum) -> Self {
        let blocks = self
            .blocks
            .iter()
            .filter(|b| b.stratum <= max_stratum)
            .cloned()
            .collect();
        Self {
            blocks,
            memory_ordering: self.memory_ordering,
        }
    }

    /// Append a pre-built [`ContextBlock`], rejecting duplicate block IDs.
    pub fn push_block(&mut self, block: ContextBlock) -> Result<&mut Self, CtxError> {
        if self.blocks.iter().any(|existing| existing.id == block.id) {
            return Err(CtxError::DuplicateBlockId(block.id));
        }
        self.blocks.push(block);
        Ok(self)
    }

    /// Return a new [`ContextFrame`] with `block` appended (functional / persistent style).
    pub fn with_block(&self, block: ContextBlock) -> Result<Self, CtxError> {
        let mut next = self.clone();
        next.push_block(block)?;
        Ok(next)
    }

    pub fn with_pinned_prefix(
        &self,
        id: impl Into<String>,
        text: impl Into<String>,
    ) -> Result<Self, CtxError> {
        self.with_block(ContextBlock::pinned_prefix(id, text)?)
    }

    pub fn with_tool_set(
        &self,
        id: impl Into<String>,
        tools: Vec<ToolDef>,
    ) -> Result<Self, CtxError> {
        self.with_block(ContextBlock::tool_set(id, tools)?)
    }

    /// Ingest an MCP `tools/list` JSON payload directly into a canonical [`Stratum::ToolSet`] block.
    pub fn with_mcp_tools(
        &self,
        id: impl Into<String>,
        mcp_payload: &Value,
        options: &McpImportOptions,
    ) -> Result<Self, CtxError> {
        let tools = parse_mcp_tools(mcp_payload, options)?;
        self.with_tool_set(id, tools)
    }

    pub fn with_memory_slice(
        &self,
        id: impl Into<String>,
        content: impl Into<String>,
        provenance: Option<Provenance>,
    ) -> Result<Self, CtxError> {
        self.with_block(ContextBlock::memory_slice(id, content, provenance)?)
    }

    pub fn with_turn(
        &self,
        id: impl Into<String>,
        role: Role,
        content: impl Into<String>,
        tool_call_id: Option<String>,
        name: Option<String>,
    ) -> Result<Self, CtxError> {
        self.with_block(ContextBlock::turn(id, role, content, tool_call_id, name)?)
    }

    pub fn with_ephemeral(
        &self,
        id: impl Into<String>,
        text: impl Into<String>,
    ) -> Result<Self, CtxError> {
        self.with_block(ContextBlock::ephemeral(id, text)?)
    }

    /// Append a content-hashed multimodal block (image/audio) in `stratum` (typically
    /// `Stratum::MemorySlice` for shared visual specs or `Stratum::Turn` for user attachments).
    #[allow(clippy::too_many_arguments)]
    pub fn with_media(
        &self,
        id: impl Into<String>,
        stratum: Stratum,
        media_kind: MediaKind,
        mime_type: impl Into<String>,
        uri: impl Into<String>,
        caption: Option<String>,
        estimated_tokens: Option<usize>,
    ) -> Result<Self, CtxError> {
        self.with_block(ContextBlock::media(
            id,
            stratum,
            media_kind,
            mime_type,
            uri,
            caption,
            estimated_tokens,
        )?)
    }

    /// Replace or insert an [`Stratum::Ephemeral`] block by `id`.
    ///
    /// Because `Ephemeral` blocks are always emitted at the tail of the frame, updating
    /// them never invalidates any earlier stratum's prefix hash.
    pub fn upsert_ephemeral(
        &self,
        id: impl Into<String>,
        text: impl Into<String>,
    ) -> Result<Self, CtxError> {
        let block = ContextBlock::ephemeral(id, text)?;
        let mut next = self.clone();
        if let Some(pos) = next
            .blocks
            .iter()
            .position(|b| b.id == block.id && b.stratum == Stratum::Ephemeral)
        {
            next.blocks[pos] = block;
            Ok(next)
        } else {
            next.push_block(block)?;
            Ok(next)
        }
    }

    /// Number of blocks in this frame.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Return all blocks in strict canonical emission order.
    pub fn ordered_blocks(&self) -> Vec<&ContextBlock> {
        let mut pinned = Vec::new();
        let mut tools = Vec::new();
        let mut memory = Vec::new();
        let mut turns = Vec::new();
        let mut ephemeral = Vec::new();

        for block in &self.blocks {
            match block.stratum {
                Stratum::PinnedPrefix => pinned.push(block),
                Stratum::ToolSet => tools.push(block),
                Stratum::MemorySlice => memory.push(block),
                Stratum::Turn => turns.push(block),
                Stratum::Ephemeral => ephemeral.push(block),
            }
        }

        if self.memory_ordering == MemoryOrdering::SortById {
            memory.sort_by(|a, b| a.id.cmp(&b.id));
        }

        let mut ordered = Vec::with_capacity(self.blocks.len());
        ordered.extend(pinned);
        ordered.extend(tools);
        ordered.extend(memory);
        ordered.extend(turns);
        ordered.extend(ephemeral);
        ordered
    }

    /// Compute the cumulative BLAKE3 prefix-hash chain in canonical emission order.
    pub fn prefix_chain(&self) -> Vec<PrefixEntry> {
        let ordered = self.ordered_blocks();
        compute_prefix_chain(&ordered)
    }

    /// Cumulative prefix hash of the entire frame (including `Ephemeral` blocks).
    pub fn root_prefix_hash(&self) -> Option<String> {
        self.prefix_chain().last().map(|e| e.prefix_hash.clone())
    }

    /// Cumulative prefix hash up through the last non-`Ephemeral` block.
    ///
    /// Suitable as a stable KV-cache routing key (e.g., for `vLLM`, `llm-d`, or Envoy AI Gateway).
    pub fn stable_prefix_hash(&self) -> Option<String> {
        self.prefix_chain()
            .into_iter()
            .rev()
            .find(|entry| entry.stratum != Stratum::Ephemeral)
            .map(|entry| entry.prefix_hash)
    }

    /// Cumulative prefix hash at the last explicit `cache_breakpoint`.
    pub fn last_breakpoint_hash(&self) -> Option<String> {
        self.prefix_chain()
            .into_iter()
            .rev()
            .find(|entry| entry.cache_breakpoint)
            .map(|entry| entry.prefix_hash)
    }

    /// Total canonical byte length across all blocks.
    pub fn total_bytes(&self) -> usize {
        self.ordered_blocks().iter().map(|b| b.byte_len()).sum()
    }

    /// Estimated total token count across all blocks.
    pub fn estimated_tokens(&self) -> usize {
        estimate_tokens(self.total_bytes())
    }

    /// Compare this frame (as the previously cached baseline) against `next` to measure
    /// exact prefix reuse and locate any cache-busting divergence.
    pub fn compare_prefix(&self, next: &ContextFrame) -> PrefixMatch {
        let left_chain = self.prefix_chain();
        let right_chain = next.prefix_chain();
        compare_prefix_chains(&left_chain, &right_chain)
    }

    /// Canonical JSON representation of the entire frame in emission order.
    pub fn to_canonical_json(&self) -> String {
        let blocks_json: Vec<Value> = self
            .ordered_blocks()
            .into_iter()
            .map(|b| {
                serde_json::from_str(&b.canonical_json())
                    .expect("canonical block JSON is always valid JSON")
            })
            .collect();
        let doc = json!({
            "version": 1,
            "memory_ordering": self.memory_ordering,
            "blocks": blocks_json,
        });
        to_canonical_json_string(&doc)
    }

    /// Run the static cache-stability linter on this frame.
    pub fn lint(&self) -> crate::lint::LintReport {
        crate::lint::lint_frame(self)
    }

    /// Evaluate this frame against a token/dollar [`BudgetPolicy`].
    pub fn check_budget(
        &self,
        policy: &BudgetPolicy,
        pricing: &PricingModel,
        cached_baseline: Option<&ContextFrame>,
    ) -> BudgetCheck {
        check_budget(self, policy, pricing, cached_baseline)
    }

    /// Compact this frame to fit within `policy` using a prefix-cache-aware [`CompactionStrategy`].
    pub fn compact(
        &self,
        policy: &BudgetPolicy,
        strategy: &CompactionStrategy,
        pricing: &PricingModel,
    ) -> CompactionResult {
        compact_frame(self, policy, strategy, pricing)
    }

    /// Slice this frame for a lightweight sub-agent while preserving shared KV-cache prefixes.
    pub fn slice_for_subagent(&self, policy: &SlicePolicy) -> SliceReport {
        slice_for_subagent(self, policy)
    }

    /// Compile this frame into a deterministic, prefix-cache-safe provider wire request.
    pub fn compile(&self, provider: Provider, options: &CompileOptions) -> CompiledRequest {
        compile_frame(self, provider, options)
    }

    /// Count tokens using any custom [`TokenCounter`] implementation (e.g. exact BPE/SentencePiece).
    pub fn count_tokens_with(&self, counter: &dyn TokenCounter) -> usize {
        counter.count_frame(self)
    }

    /// Count tokens using a built-in calibrated [`TokenizerProfile`] with per-block breakdown.
    pub fn count_tokens(&self, profile: &TokenizerProfile) -> TokenCountReport {
        count_frame_tokens(self, profile)
    }

    /// Serialize this frame to a lossless JSON snapshot string suitable for persistence or CLI tools.
    pub fn to_json(&self) -> Result<String, CtxError> {
        serde_json::to_string(self).map_err(|e| CtxError::InvalidJson(e.to_string()))
    }

    /// Serialize this frame to a pretty-printed JSON snapshot string.
    pub fn to_json_pretty(&self) -> Result<String, CtxError> {
        serde_json::to_string_pretty(self).map_err(|e| CtxError::InvalidJson(e.to_string()))
    }

    /// Deserialize and validate a [`ContextFrame`] from a JSON snapshot string.
    pub fn from_json(json_str: &str) -> Result<Self, CtxError> {
        let frame: Self =
            serde_json::from_str(json_str).map_err(|e| CtxError::InvalidJson(e.to_string()))?;
        frame.validate()?;
        Ok(frame)
    }

    /// Validate internal invariants (for deserialized frames).
    pub fn validate(&self) -> Result<(), CtxError> {
        let mut seen = HashSet::with_capacity(self.blocks.len());
        for block in &self.blocks {
            if block.id.trim().is_empty() {
                return Err(CtxError::EmptyBlockId);
            }
            if !seen.insert(block.id.as_str()) {
                return Err(CtxError::DuplicateBlockId(block.id.clone()));
            }
        }
        Ok(())
    }
}
