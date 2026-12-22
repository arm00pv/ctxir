use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::context::ContextFrame;

/// Cost model for simulating prefix-caching savings across cloud APIs or self-hosted GPU clusters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PricingModel {
    /// Cost per 1,000,000 uncached input (prefill) tokens in USD.
    pub input_per_million_usd: f64,
    /// Cost per 1,000,000 cached prefix input tokens in USD.
    pub cached_input_per_million_usd: f64,
    /// Cost per 1,000,000 newly written cache tokens in USD (e.g., 1.25x on Anthropic, 1.0x on vLLM/OpenAI).
    pub cache_write_per_million_usd: f64,
    /// Minimum prefix token threshold required before a prefix is eligible for cache reuse.
    pub min_cache_tokens: usize,
}

impl PricingModel {
    pub fn new(
        input_per_million_usd: f64,
        cached_input_per_million_usd: f64,
        cache_write_per_million_usd: f64,
        min_cache_tokens: usize,
    ) -> Self {
        Self {
            input_per_million_usd,
            cached_input_per_million_usd,
            cache_write_per_million_usd,
            min_cache_tokens,
        }
    }

    /// Models a self-hosted GPU cluster (`vLLM` APC / `llm-d` / `SGLang` RadixAttention),
    /// where cached prefixes bypass ~95% of prefill compute with 16-token block granularity.
    pub fn vllm_cluster() -> Self {
        Self {
            input_per_million_usd: 1.00,
            cached_input_per_million_usd: 0.05,
            cache_write_per_million_usd: 1.00,
            min_cache_tokens: 16,
        }
    }

    /// Models frontier API prompt caching with 90% read discount and 1.25x cache write cost.
    pub fn anthropic_like() -> Self {
        Self {
            input_per_million_usd: 3.00,
            cached_input_per_million_usd: 0.30,
            cache_write_per_million_usd: 3.75,
            min_cache_tokens: 1024,
        }
    }

    /// Models automatic implicit prefix caching with 90% read discount and 1.0x write cost.
    pub fn openai_like() -> Self {
        Self {
            input_per_million_usd: 2.50,
            cached_input_per_million_usd: 0.25,
            cache_write_per_million_usd: 2.50,
            min_cache_tokens: 1024,
        }
    }

    /// Cost in USD for `total_tokens` assuming zero prefix caching.
    pub fn uncached_cost_usd(&self, total_tokens: usize) -> f64 {
        (total_tokens as f64 / 1_000_000.0) * self.input_per_million_usd
    }

    /// Cost in USD given `cached_tokens` read from KV cache and `prefill_tokens` freshly prefilled.
    pub fn actual_cost_usd(&self, cached_tokens: usize, prefill_tokens: usize) -> f64 {
        (cached_tokens as f64 / 1_000_000.0) * self.cached_input_per_million_usd
            + (prefill_tokens as f64 / 1_000_000.0) * self.cache_write_per_million_usd
    }
}

impl Default for PricingModel {
    fn default() -> Self {
        Self::vllm_cluster()
    }
}

/// Simulation metrics for a single LLM inference request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestSimResult {
    pub request_index: usize,
    pub total_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_tokens: usize,
    pub cache_hit_ratio: f64,
    pub matched_blocks: usize,
    pub total_blocks: usize,
    pub evictions: usize,
    pub uncached_cost_usd: f64,
    pub actual_cost_usd: f64,
    pub saved_usd: f64,
}

/// Aggregated metrics across a batch of simulated requests (e.g., multi-agent fleet run).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimulationSummary {
    pub total_requests: usize,
    pub total_tokens: usize,
    pub total_cached_tokens: usize,
    pub total_prefill_tokens: usize,
    pub overall_hit_ratio: f64,
    pub total_evictions: usize,
    pub resident_tokens: usize,
    pub total_uncached_cost_usd: f64,
    pub total_actual_cost_usd: f64,
    pub total_saved_usd: f64,
    pub cost_reduction_pct: f64,
    pub per_request: Vec<RequestSimResult>,
}

/// Side-by-side comparison between a baseline (naive) workload and a `ctxir`-optimized workload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadComparison {
    pub baseline: SimulationSummary,
    pub optimized: SimulationSummary,
    pub prefill_tokens_saved: isize,
    pub hit_ratio_delta: f64,
    pub usd_saved: f64,
    pub cost_reduction_pct: f64,
}

#[derive(Debug, Clone)]
struct CacheEntry {
    /// Marginal tokens owned by this specific block in the prefix tree (not cumulative).
    block_tokens: usize,
    /// Monotonic logical timestamp for deterministic LRU eviction.
    last_used_tick: u64,
}

/// Shared cluster KV-cache simulator with block-level prefix deduplication and LRU eviction.
///
/// Each block in a frame's cumulative prefix chain occupies `block.estimated_tokens` in the
/// simulated GPU/RAM KV-cache pool keyed by its `prefix_hash`. Two agents sharing the same
/// `PinnedPrefix + ToolSet + MemorySlice` pay for those KV-cache blocks only once in pool memory
/// and reuse them on every subsequent turn or sub-agent fork until evicted by LRU pressure.
#[derive(Debug, Clone)]
pub struct PrefixCacheSimulator {
    capacity_tokens: usize,
    pricing: PricingModel,
    resident: HashMap<String, CacheEntry>,
    resident_tokens: usize,
    tick: u64,
    request_count: usize,
}

impl PrefixCacheSimulator {
    pub fn new(capacity_tokens: usize, pricing: PricingModel) -> Self {
        Self {
            capacity_tokens,
            pricing,
            resident: HashMap::new(),
            resident_tokens: 0,
            tick: 0,
            request_count: 0,
        }
    }

    pub fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    pub fn resident_tokens(&self) -> usize {
        self.resident_tokens
    }

    pub fn pricing(&self) -> PricingModel {
        self.pricing
    }

    /// Evaluate a single [`ContextFrame`] against the shared KV-cache pool, updating LRU state.
    pub fn eval_request(&mut self, frame: &ContextFrame) -> RequestSimResult {
        let request_index = self.request_count;
        self.request_count += 1;

        let chain = frame.prefix_chain();
        let total_blocks = chain.len();
        let total_tokens = chain.last().map(|e| e.cumulative_tokens).unwrap_or(0);

        // Find the deepest contiguous prefix whose blocks are ALL currently resident in KV cache.
        let mut contiguous_matched_blocks = 0usize;
        let mut contiguous_matched_tokens = 0usize;

        for entry in &chain {
            if self.resident.contains_key(&entry.prefix_hash) {
                contiguous_matched_blocks += 1;
                contiguous_matched_tokens = entry.cumulative_tokens;
            } else {
                break;
            }
        }

        // Enforce provider minimum prefix caching threshold.
        let (matched_blocks, cached_tokens) =
            if contiguous_matched_tokens >= self.pricing.min_cache_tokens {
                (contiguous_matched_blocks, contiguous_matched_tokens)
            } else {
                (0, 0)
            };

        let prefill_tokens = total_tokens.saturating_sub(cached_tokens);
        let cache_hit_ratio = if total_tokens == 0 {
            1.0
        } else {
            cached_tokens as f64 / total_tokens as f64
        };

        // Touch matched entries and insert newly prefilled prefix entries into the LRU pool.
        let mut evictions = 0usize;
        let mut prev_cumulative = 0usize;

        for entry in &chain {
            self.tick += 1;
            let marginal_tokens = entry.cumulative_tokens.saturating_sub(prev_cumulative);
            prev_cumulative = entry.cumulative_tokens;

            if let Some(existing) = self.resident.get_mut(&entry.prefix_hash) {
                existing.last_used_tick = self.tick;
            } else if marginal_tokens <= self.capacity_tokens {
                // Evict least-recently-used entries until this block fits.
                while self.resident_tokens + marginal_tokens > self.capacity_tokens {
                    if !self.evict_lru() {
                        break;
                    }
                    evictions += 1;
                }
                if self.resident_tokens + marginal_tokens <= self.capacity_tokens {
                    self.resident.insert(
                        entry.prefix_hash.clone(),
                        CacheEntry {
                            block_tokens: marginal_tokens,
                            last_used_tick: self.tick,
                        },
                    );
                    self.resident_tokens += marginal_tokens;
                }
            }
        }

        let uncached_cost_usd = (total_tokens as f64 / 1_000_000.0) * self.pricing.input_per_million_usd;
        let actual_cost_usd = (cached_tokens as f64 / 1_000_000.0)
            * self.pricing.cached_input_per_million_usd
            + (prefill_tokens as f64 / 1_000_000.0) * self.pricing.cache_write_per_million_usd;
        let saved_usd = uncached_cost_usd - actual_cost_usd;

        RequestSimResult {
            request_index,
            total_tokens,
            cached_tokens,
            prefill_tokens,
            cache_hit_ratio,
            matched_blocks,
            total_blocks,
            evictions,
            uncached_cost_usd,
            actual_cost_usd,
            saved_usd,
        }
    }

    /// Evaluate a full workload of requests and return aggregate token and cost metrics.
    pub fn eval_batch(&mut self, frames: &[&ContextFrame]) -> SimulationSummary {
        let mut per_request = Vec::with_capacity(frames.len());
        let mut total_tokens = 0usize;
        let mut total_cached_tokens = 0usize;
        let mut total_prefill_tokens = 0usize;
        let mut total_evictions = 0usize;
        let mut total_uncached_cost_usd = 0.0_f64;
        let mut total_actual_cost_usd = 0.0_f64;

        for frame in frames {
            let res = self.eval_request(frame);
            total_tokens += res.total_tokens;
            total_cached_tokens += res.cached_tokens;
            total_prefill_tokens += res.prefill_tokens;
            total_evictions += res.evictions;
            total_uncached_cost_usd += res.uncached_cost_usd;
            total_actual_cost_usd += res.actual_cost_usd;
            per_request.push(res);
        }

        let overall_hit_ratio = if total_tokens == 0 {
            1.0
        } else {
            total_cached_tokens as f64 / total_tokens as f64
        };
        let total_saved_usd = total_uncached_cost_usd - total_actual_cost_usd;
        let cost_reduction_pct = if total_uncached_cost_usd > 0.0 {
            (total_saved_usd / total_uncached_cost_usd) * 100.0
        } else {
            0.0
        };

        SimulationSummary {
            total_requests: frames.len(),
            total_tokens,
            total_cached_tokens,
            total_prefill_tokens,
            overall_hit_ratio,
            total_evictions,
            resident_tokens: self.resident_tokens,
            total_uncached_cost_usd,
            total_actual_cost_usd,
            total_saved_usd,
            cost_reduction_pct,
            per_request,
        }
    }

    fn evict_lru(&mut self) -> bool {
        let victim = self
            .resident
            .iter()
            .min_by_key(|(_, entry)| entry.last_used_tick)
            .map(|(k, _)| k.clone());

        if let Some(key) = victim {
            if let Some(removed) = self.resident.remove(&key) {
                self.resident_tokens = self.resident_tokens.saturating_sub(removed.block_tokens);
                return true;
            }
        }
        false
    }
}

/// Compare a baseline (naive) workload against an optimized (`ctxir`) workload under identical
/// cluster KV-cache capacity and pricing.
pub fn compare_workloads(
    baseline: &[&ContextFrame],
    optimized: &[&ContextFrame],
    capacity_tokens: usize,
    pricing: PricingModel,
) -> WorkloadComparison {
    let mut base_sim = PrefixCacheSimulator::new(capacity_tokens, pricing);
    let mut opt_sim = PrefixCacheSimulator::new(capacity_tokens, pricing);

    let baseline_summary = base_sim.eval_batch(baseline);
    let optimized_summary = opt_sim.eval_batch(optimized);

    let prefill_tokens_saved =
        baseline_summary.total_prefill_tokens as isize - optimized_summary.total_prefill_tokens as isize;
    let hit_ratio_delta = optimized_summary.overall_hit_ratio - baseline_summary.overall_hit_ratio;
    let usd_saved = baseline_summary.total_actual_cost_usd - optimized_summary.total_actual_cost_usd;
    let cost_reduction_pct = if baseline_summary.total_actual_cost_usd > 0.0 {
        (usd_saved / baseline_summary.total_actual_cost_usd) * 100.0
    } else {
        0.0
    };

    WorkloadComparison {
        baseline: baseline_summary,
        optimized: optimized_summary,
        prefill_tokens_saved,
        hit_ratio_delta,
        usd_saved,
        cost_reduction_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{Role, Stratum, ToolDef};
    use serde_json::json;

    #[test]
    fn multi_agent_fleet_benchmark_shows_massive_savings_over_naive_timestamps() {
        let big_system = "Fleet SRE instructions and kubernetes policies. ".repeat(150);
        let tools = vec![
            ToolDef::new(
                "kubectl_logs",
                "Fetch pod logs",
                json!({"type": "object", "properties": {"pod": {"type": "string"}}}),
            )
            .unwrap(),
            ToolDef::new(
                "prom_query",
                "Run PromQL query",
                json!({"type": "object", "properties": {"expr": {"type": "string"}}}),
            )
            .unwrap(),
        ];

        let mut naive_frames = Vec::new();
        let mut ctxir_frames = Vec::new();

        let shared_root = ContextFrame::new()
            .with_pinned_prefix("sys", big_system.clone())
            .unwrap()
            .with_tool_set("mcp", tools.clone())
            .unwrap()
            .with_memory_slice("runbook", "Runbook content. ".repeat(80), None)
            .unwrap();

        // Simulate 10 concurrent agents doing 4 turns each (40 requests total).
        for agent in 0..10 {
            let mut agent_ctxir = shared_root.fork_through(Stratum::MemorySlice);
            for turn in 0..4 {
                let ts = format!("2026-12-22T15:{agent:02}:{turn:02}Z");

                // Naive: timestamp embedded inside system prompt busts 100% of KV cache every turn.
                let mut naive = ContextFrame::new()
                    .with_pinned_prefix("sys", format!("now={ts}\n{big_system}"))
                    .unwrap()
                    .with_tool_set("mcp", tools.clone())
                    .unwrap()
                    .with_memory_slice("runbook", "Runbook content. ".repeat(80), None)
                    .unwrap();
                for t in 0..=turn {
                    naive = naive
                        .with_turn(
                            format!("a{agent}-u{t}"),
                            Role::User,
                            format!("Agent {agent} step {t}"),
                            None,
                            None,
                        )
                        .unwrap();
                }
                naive_frames.push(naive);

                // ctxir: stable prefix shared across all 10 agents, volatile clock in Ephemeral.
                agent_ctxir = agent_ctxir
                    .with_turn(
                        format!("a{agent}-u{turn}"),
                        Role::User,
                        format!("Agent {agent} step {turn}"),
                        None,
                        None,
                    )
                    .unwrap()
                    .upsert_ephemeral("clock", ts)
                    .unwrap();
                ctxir_frames.push(agent_ctxir.clone());
            }
        }

        let naive_refs: Vec<&ContextFrame> = naive_frames.iter().collect();
        let ctxir_refs: Vec<&ContextFrame> = ctxir_frames.iter().collect();

        let cmp = compare_workloads(
            &naive_refs,
            &ctxir_refs,
            500_000,
            PricingModel::vllm_cluster(),
        );

        assert_eq!(cmp.baseline.overall_hit_ratio, 0.0);
        assert!(cmp.optimized.overall_hit_ratio > 0.90);
        assert!(cmp.cost_reduction_pct > 85.0);
        assert!(cmp.prefill_tokens_saved > 50_000);
    }

    #[test]
    fn lru_eviction_triggers_when_kv_cache_capacity_is_constrained() {
        let mut sim = PrefixCacheSimulator::new(100, PricingModel::vllm_cluster());

        let f1 = ContextFrame::new()
            .with_pinned_prefix("p1", "A".repeat(240)) // ~70 tokens
            .unwrap();
        let f2 = ContextFrame::new()
            .with_pinned_prefix("p2", "B".repeat(240)) // ~70 tokens -> forces eviction of p1
            .unwrap();

        let r1 = sim.eval_request(&f1);
        assert_eq!(r1.cached_tokens, 0);
        assert_eq!(r1.evictions, 0);

        let r2 = sim.eval_request(&f2);
        assert_eq!(r2.cached_tokens, 0);
        assert!(r2.evictions >= 1);

        // Re-running f1 now misses because it was evicted under capacity pressure.
        let r3 = sim.eval_request(&f1);
        assert_eq!(r3.cached_tokens, 0);
        assert!(r3.evictions >= 1);
    }
}
