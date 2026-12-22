use serde::{Deserialize, Serialize};

use crate::block::{ContextBlock, Stratum};
use crate::canonical::estimate_tokens;

/// One entry in the cumulative BLAKE3 prefix-hash chain of a [`crate::ContextFrame`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixEntry {
    pub index: usize,
    pub block_id: String,
    pub stratum: Stratum,
    pub content_hash: String,
    /// Cumulative hash over `blocks[0..=index]`. Two frames share identical KV-cache prefix
    /// state through `index` if and only if their `prefix_hash` at `index` matches.
    pub prefix_hash: String,
    pub byte_len: usize,
    pub cumulative_bytes: usize,
    pub estimated_tokens: usize,
    pub cumulative_tokens: usize,
    pub cache_breakpoint: bool,
}

/// Explains why two context frames stopped sharing a KV-cache prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DivergenceReason {
    /// Same stratum and block ID, but canonical block content changed.
    BlockContentChanged,
    /// Same stratum, but block ID or ordering changed.
    BlockOrderOrIdChanged,
    /// Different stratum appeared at this position.
    StratumChanged,
    /// Right frame ended earlier while matching all of its blocks against left.
    RightEndedEarly,
    /// Right frame appended new blocks after matching all of left (ideal cache-hit extension).
    RightAppended,
}

/// Exact location and cause of the first prefix divergence between two frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Divergence {
    pub index: usize,
    pub reason: DivergenceReason,
    pub left_block_id: Option<String>,
    pub right_block_id: Option<String>,
    pub left_stratum: Option<Stratum>,
    pub right_stratum: Option<Stratum>,
}

/// Result of comparing a baseline (`left`) context frame against a new (`right`) frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrefixMatch {
    pub matched_blocks: usize,
    pub total_left_blocks: usize,
    pub total_right_blocks: usize,
    pub matched_bytes: usize,
    pub total_right_bytes: usize,
    pub matched_tokens: usize,
    pub total_right_tokens: usize,
    /// Fraction of the `right` frame's estimated tokens reusable from the `left` prefix cache.
    pub prefix_hit_ratio: f64,
    pub last_matched_prefix_hash: Option<String>,
    pub first_divergence: Option<Divergence>,
}

/// Compute the cumulative BLAKE3 prefix chain for an ordered slice of blocks.
pub fn compute_prefix_chain(ordered_blocks: &[&ContextBlock]) -> Vec<PrefixEntry> {
    let mut entries = Vec::with_capacity(ordered_blocks.len());
    let mut running_hash = blake3::hash(b"ctxir:prefix:v1");
    let mut cumulative_bytes: usize = 0;

    for (index, block) in ordered_blocks.iter().enumerate() {
        let canonical = block.canonical_json();
        let bytes = canonical.as_bytes();
        let content_hash = blake3::hash(bytes).to_hex().to_string();

        let mut hasher = blake3::Hasher::new();
        hasher.update(running_hash.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
        running_hash = hasher.finalize();

        let byte_len = bytes.len();
        cumulative_bytes += byte_len;

        entries.push(PrefixEntry {
            index,
            block_id: block.id.clone(),
            stratum: block.stratum,
            content_hash,
            prefix_hash: running_hash.to_hex().to_string(),
            byte_len,
            cumulative_bytes,
            estimated_tokens: estimate_tokens(byte_len),
            cumulative_tokens: estimate_tokens(cumulative_bytes),
            cache_breakpoint: block.cache_breakpoint,
        });
    }

    entries
}

/// Compare two prefix chains to measure exact KV-cache prefix reuse from `left` into `right`.
pub fn compare_prefix_chains(left: &[PrefixEntry], right: &[PrefixEntry]) -> PrefixMatch {
    let min_len = left.len().min(right.len());
    let mut matched_blocks = 0usize;

    while matched_blocks < min_len
        && left[matched_blocks].prefix_hash == right[matched_blocks].prefix_hash
    {
        matched_blocks += 1;
    }

    let (matched_bytes, matched_tokens, last_matched_prefix_hash) = if matched_blocks > 0 {
        let last = &right[matched_blocks - 1];
        (
            last.cumulative_bytes,
            last.cumulative_tokens,
            Some(last.prefix_hash.clone()),
        )
    } else {
        (0, 0, None)
    };

    let (total_right_bytes, total_right_tokens) = right
        .last()
        .map(|last| (last.cumulative_bytes, last.cumulative_tokens))
        .unwrap_or((0, 0));

    let prefix_hit_ratio = if total_right_bytes == 0 {
        if left.is_empty() {
            1.0
        } else {
            0.0
        }
    } else {
        matched_bytes as f64 / total_right_bytes as f64
    };

    let first_divergence = if matched_blocks < left.len() && matched_blocks < right.len() {
        let l = &left[matched_blocks];
        let r = &right[matched_blocks];
        let reason = if l.stratum != r.stratum {
            DivergenceReason::StratumChanged
        } else if l.block_id != r.block_id {
            DivergenceReason::BlockOrderOrIdChanged
        } else {
            DivergenceReason::BlockContentChanged
        };
        Some(Divergence {
            index: matched_blocks,
            reason,
            left_block_id: Some(l.block_id.clone()),
            right_block_id: Some(r.block_id.clone()),
            left_stratum: Some(l.stratum),
            right_stratum: Some(r.stratum),
        })
    } else if matched_blocks == left.len() && matched_blocks < right.len() {
        let r = &right[matched_blocks];
        Some(Divergence {
            index: matched_blocks,
            reason: DivergenceReason::RightAppended,
            left_block_id: None,
            right_block_id: Some(r.block_id.clone()),
            left_stratum: None,
            right_stratum: Some(r.stratum),
        })
    } else if matched_blocks == right.len() && matched_blocks < left.len() {
        let l = &left[matched_blocks];
        Some(Divergence {
            index: matched_blocks,
            reason: DivergenceReason::RightEndedEarly,
            left_block_id: Some(l.block_id.clone()),
            right_block_id: None,
            left_stratum: Some(l.stratum),
            right_stratum: None,
        })
    } else {
        None
    };

    PrefixMatch {
        matched_blocks,
        total_left_blocks: left.len(),
        total_right_blocks: right.len(),
        matched_bytes,
        total_right_bytes,
        matched_tokens,
        total_right_tokens,
        prefix_hit_ratio,
        last_matched_prefix_hash,
        first_divergence,
    }
}

/// Rank candidate inference replicas for a given `affinity_key` using deterministic
/// BLAKE3 Rendezvous Hashing (Highest Random Weight — HRW).
///
/// Properties:
/// - Requests sharing a prefix (`PinnedPrefix` + `ToolSet` + `MemorySlice`) always map
///   to the same primary GPU replica for maximum KV-cache locality.
/// - Adding or removing 1 replica out of `N` remaps only ~`1/N` of keys (minimal churn).
/// - Returning the full ranked list enables instant ordered failover if the primary replica
///   is unreachable.
pub fn rank_replicas_hrw(affinity_key: &str, replicas: &[String]) -> Vec<String> {
    let mut scored: Vec<([u8; 32], &String)> = replicas
        .iter()
        .map(|replica| {
            let mut hasher = blake3::Hasher::new();
            hasher.update(b"ctxir:hrw:v1:");
            hasher.update(affinity_key.as_bytes());
            hasher.update(b"|");
            hasher.update(replica.as_bytes());
            (*hasher.finalize().as_bytes(), replica)
        })
        .collect();
    // Descending weight, tie-broken lexicographically by replica URL for total determinism.
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    scored.into_iter().map(|(_, r)| r.clone()).collect()
}
