use serde::{Deserialize, Serialize};

use crate::compile::{compile_frame, CompileOptions, CompiledRequest, Provider};
use crate::context::ContextFrame;
use crate::error::CtxError;
use crate::sim::PricingModel;

/// Capability/cost tier for adaptive model escalation.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Small/fast/local models (e.g., 3B-4B local Ollama, Haiku, Flash-Lite).
    Fast = 0,
    /// Mid-tier workhorse models (e.g., 7B-32B local, Sonnet, GPT-4o).
    Balanced = 1,
    /// High-reasoning frontier models (e.g., Opus, Pro, deep reasoning models).
    Frontier = 2,
}

impl ModelTier {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelTier::Fast => "fast",
            ModelTier::Balanced => "balanced",
            ModelTier::Frontier => "frontier",
        }
    }

    pub fn escalate(self) -> Self {
        match self {
            ModelTier::Fast => ModelTier::Balanced,
            ModelTier::Balanced | ModelTier::Frontier => ModelTier::Frontier,
        }
    }

    pub fn deescalate(self) -> Self {
        match self {
            ModelTier::Frontier => ModelTier::Balanced,
            ModelTier::Balanced | ModelTier::Fast => ModelTier::Fast,
        }
    }
}

/// Typed multi-dimensional execution budget for an agent run or workflow.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ExecutionBudget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_wall_time_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_consecutive_errors: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_subagent_forks: Option<usize>,
}

impl ExecutionBudget {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_steps(mut self, n: usize) -> Self {
        self.max_steps = Some(n);
        self
    }

    pub fn with_max_tool_calls(mut self, n: usize) -> Self {
        self.max_tool_calls = Some(n);
        self
    }

    pub fn with_max_tokens(mut self, n: usize) -> Self {
        self.max_tokens = Some(n);
        self
    }

    pub fn with_max_cost_usd(mut self, usd: f64) -> Self {
        self.max_cost_usd = Some(usd);
        self
    }

    pub fn with_max_wall_time_ms(mut self, ms: u64) -> Self {
        self.max_wall_time_ms = Some(ms);
        self
    }

    pub fn with_max_consecutive_errors(mut self, n: usize) -> Self {
        self.max_consecutive_errors = Some(n);
        self
    }

    pub fn with_max_subagent_forks(mut self, n: usize) -> Self {
        self.max_subagent_forks = Some(n);
        self
    }
}

/// Specific typed execution-budget dimension breached during an agent run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BudgetBreach {
    StepsExceeded { actual: usize, limit: usize },
    ToolCallsExceeded { actual: usize, limit: usize },
    TokensExceeded { actual: usize, limit: usize },
    CostExceeded { actual_usd: f64, limit_usd: f64 },
    WallTimeExceeded { actual_ms: u64, limit_ms: u64 },
    ConsecutiveErrorsExceeded { actual: usize, limit: usize },
    SubagentForksExceeded { actual: usize, limit: usize },
}

/// Telemetry recorded after completing one inference/agent step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepOutcome {
    pub model: String,
    pub tier: ModelTier,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub cost_usd: f64,
    pub latency_ms: u64,
    pub tool_calls: usize,
    pub subagent_forks: usize,
    pub succeeded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_kind: Option<String>,
}

impl StepOutcome {
    pub fn new(
        model: impl Into<String>,
        tier: ModelTier,
        input_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        cost_usd: f64,
        latency_ms: u64,
    ) -> Self {
        Self {
            model: model.into(),
            tier,
            input_tokens,
            cached_tokens,
            output_tokens,
            cost_usd,
            latency_ms,
            tool_calls: 0,
            subagent_forks: 0,
            succeeded: true,
            confidence: None,
            error_kind: None,
        }
    }

    pub fn with_tool_calls(mut self, count: usize) -> Self {
        self.tool_calls = count;
        self
    }

    pub fn with_subagent_forks(mut self, count: usize) -> Self {
        self.subagent_forks = count;
        self
    }

    pub fn with_succeeded(mut self, succeeded: bool) -> Self {
        self.succeeded = succeeded;
        self
    }

    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = Some(confidence);
        self
    }

    pub fn with_error_kind(mut self, kind: impl Into<String>) -> Self {
        self.error_kind = Some(kind.into());
        self.succeeded = false;
        self
    }
}

/// Snapshot of current execution-budget utilization, remaining headroom, and active breaches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionState {
    pub steps: usize,
    pub tool_calls: usize,
    pub total_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub total_cost_usd: f64,
    pub elapsed_ms: u64,
    pub consecutive_errors: usize,
    pub total_errors: usize,
    pub subagent_forks: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_wall_time_ms: Option<u64>,
    /// Maximum utilization ratio across all configured budget dimensions (`0.0..=1.0+`).
    pub budget_pressure: f64,
    pub can_continue: bool,
    pub breaches: Vec<BudgetBreach>,
}

/// Stateful enforcer for [`ExecutionBudget`] across multi-step agent runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionTracker {
    budget: ExecutionBudget,
    steps: usize,
    tool_calls: usize,
    total_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    total_cost_usd: f64,
    elapsed_ms: u64,
    consecutive_errors: usize,
    total_errors: usize,
    subagent_forks: usize,
    history: Vec<StepOutcome>,
}

impl ExecutionTracker {
    pub fn new(budget: ExecutionBudget) -> Self {
        Self {
            budget,
            steps: 0,
            tool_calls: 0,
            total_tokens: 0,
            cached_tokens: 0,
            output_tokens: 0,
            total_cost_usd: 0.0,
            elapsed_ms: 0,
            consecutive_errors: 0,
            total_errors: 0,
            subagent_forks: 0,
            history: Vec::new(),
        }
    }

    pub fn budget(&self) -> &ExecutionBudget {
        &self.budget
    }

    pub fn history(&self) -> &[StepOutcome] {
        &self.history
    }

    /// Record a completed step and return the updated [`ExecutionState`], or
    /// `Err(CtxError::BudgetExceeded)` if any configured budget dimension is breached.
    pub fn record_step(&mut self, outcome: StepOutcome) -> Result<ExecutionState, CtxError> {
        self.steps += 1;
        self.tool_calls += outcome.tool_calls;
        let step_tokens = outcome.input_tokens + outcome.output_tokens;
        self.total_tokens += step_tokens;
        self.cached_tokens += outcome.cached_tokens.min(outcome.input_tokens);
        self.output_tokens += outcome.output_tokens;
        self.total_cost_usd += outcome.cost_usd;
        self.elapsed_ms = self.elapsed_ms.saturating_add(outcome.latency_ms);
        self.subagent_forks += outcome.subagent_forks;

        if outcome.succeeded {
            self.consecutive_errors = 0;
        } else {
            self.consecutive_errors += 1;
            self.total_errors += 1;
        }

        self.history.push(outcome);
        let state = self.state();
        if !state.breaches.is_empty() {
            return Err(CtxError::BudgetExceeded(format!(
                "execution budget breached ({} violation(s)): {:?}",
                state.breaches.len(),
                state.breaches[0]
            )));
        }
        Ok(state)
    }

    /// Compute the current [`ExecutionState`] snapshot.
    pub fn state(&self) -> ExecutionState {
        let mut breaches = Vec::new();
        let mut pressure = 0.0_f64;

        if let Some(limit) = self.budget.max_steps {
            pressure = pressure.max(util_ratio(self.steps as f64, limit as f64));
            if self.steps > limit {
                breaches.push(BudgetBreach::StepsExceeded {
                    actual: self.steps,
                    limit,
                });
            }
        }
        if let Some(limit) = self.budget.max_tool_calls {
            pressure = pressure.max(util_ratio(self.tool_calls as f64, limit as f64));
            if self.tool_calls > limit {
                breaches.push(BudgetBreach::ToolCallsExceeded {
                    actual: self.tool_calls,
                    limit,
                });
            }
        }
        if let Some(limit) = self.budget.max_tokens {
            pressure = pressure.max(util_ratio(self.total_tokens as f64, limit as f64));
            if self.total_tokens > limit {
                breaches.push(BudgetBreach::TokensExceeded {
                    actual: self.total_tokens,
                    limit,
                });
            }
        }
        if let Some(limit_usd) = self.budget.max_cost_usd {
            pressure = pressure.max(util_ratio(self.total_cost_usd, limit_usd));
            if self.total_cost_usd > limit_usd {
                breaches.push(BudgetBreach::CostExceeded {
                    actual_usd: self.total_cost_usd,
                    limit_usd,
                });
            }
        }
        if let Some(limit_ms) = self.budget.max_wall_time_ms {
            pressure = pressure.max(util_ratio(self.elapsed_ms as f64, limit_ms as f64));
            if self.elapsed_ms > limit_ms {
                breaches.push(BudgetBreach::WallTimeExceeded {
                    actual_ms: self.elapsed_ms,
                    limit_ms,
                });
            }
        }
        if let Some(limit) = self.budget.max_consecutive_errors {
            pressure = pressure.max(util_ratio(self.consecutive_errors as f64, limit as f64));
            if self.consecutive_errors > limit {
                breaches.push(BudgetBreach::ConsecutiveErrorsExceeded {
                    actual: self.consecutive_errors,
                    limit,
                });
            }
        }
        if let Some(limit) = self.budget.max_subagent_forks {
            pressure = pressure.max(util_ratio(self.subagent_forks as f64, limit as f64));
            if self.subagent_forks > limit {
                breaches.push(BudgetBreach::SubagentForksExceeded {
                    actual: self.subagent_forks,
                    limit,
                });
            }
        }

        let steps_at_cap = self
            .budget
            .max_steps
            .is_some_and(|limit| self.steps >= limit);
        let can_continue = breaches.is_empty() && !steps_at_cap;

        ExecutionState {
            steps: self.steps,
            tool_calls: self.tool_calls,
            total_tokens: self.total_tokens,
            cached_tokens: self.cached_tokens,
            output_tokens: self.output_tokens,
            total_cost_usd: self.total_cost_usd,
            elapsed_ms: self.elapsed_ms,
            consecutive_errors: self.consecutive_errors,
            total_errors: self.total_errors,
            subagent_forks: self.subagent_forks,
            remaining_steps: self
                .budget
                .max_steps
                .map(|limit| limit.saturating_sub(self.steps)),
            remaining_tokens: self
                .budget
                .max_tokens
                .map(|limit| limit.saturating_sub(self.total_tokens)),
            remaining_cost_usd: self
                .budget
                .max_cost_usd
                .map(|limit| (limit - self.total_cost_usd).max(0.0)),
            remaining_wall_time_ms: self
                .budget
                .max_wall_time_ms
                .map(|limit| limit.saturating_sub(self.elapsed_ms)),
            budget_pressure: pressure,
            can_continue,
            breaches,
        }
    }

    /// Check whether a candidate next step fits within remaining typed budget limits.
    pub fn can_afford(
        &self,
        estimated_tokens: usize,
        estimated_cost_usd: f64,
        estimated_latency_ms: u64,
    ) -> bool {
        let state = self.state();
        if !state.can_continue {
            return false;
        }
        if let Some(limit) = self.budget.max_tokens {
            if self.total_tokens + estimated_tokens > limit {
                return false;
            }
        }
        if let Some(limit_usd) = self.budget.max_cost_usd {
            if self.total_cost_usd + estimated_cost_usd > limit_usd {
                return false;
            }
        }
        if let Some(limit_ms) = self.budget.max_wall_time_ms {
            if self.elapsed_ms.saturating_add(estimated_latency_ms) > limit_ms {
                return false;
            }
        }
        true
    }
}

/// A candidate inference model registered in an [`EscalationRouter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCandidate {
    pub model: String,
    pub provider: Provider,
    pub tier: ModelTier,
    pub pricing: PricingModel,
    pub max_context_tokens: usize,
    pub expected_latency_ms: u64,
    pub supports_tools: bool,
}

impl ModelCandidate {
    pub fn new(
        model: impl Into<String>,
        provider: Provider,
        tier: ModelTier,
        pricing: PricingModel,
        max_context_tokens: usize,
        expected_latency_ms: u64,
        supports_tools: bool,
    ) -> Self {
        Self {
            model: model.into(),
            provider,
            tier,
            pricing,
            max_context_tokens,
            expected_latency_ms,
            supports_tools,
        }
    }
}

/// Observable signals used by [`EscalationRouter`] to pick or escalate a model tier.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TaskSignals {
    /// Estimated task complexity in `0.0..=1.0`.
    pub complexity_score: f64,
    pub requires_tools: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior_confidence: Option<f64>,
    pub verification_failed: bool,
    /// Optional hint indicating which [`ModelTier`] already has a warm KV-cache prefix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tier: Option<ModelTier>,
    /// Optional estimated fraction of the frame's prefix already cached on `cached_tier` (`0.0..=1.0`).
    pub cached_prefix_ratio: f64,
}

impl TaskSignals {
    pub fn new(complexity_score: f64) -> Self {
        Self {
            complexity_score: complexity_score.clamp(0.0, 1.0),
            requires_tools: false,
            prior_confidence: None,
            verification_failed: false,
            cached_tier: None,
            cached_prefix_ratio: 0.0,
        }
    }

    pub fn with_requires_tools(mut self, requires_tools: bool) -> Self {
        self.requires_tools = requires_tools;
        self
    }

    pub fn with_prior_confidence(mut self, confidence: f64) -> Self {
        self.prior_confidence = Some(confidence.clamp(0.0, 1.0));
        self
    }

    pub fn with_verification_failed(mut self, failed: bool) -> Self {
        self.verification_failed = failed;
        self
    }

    pub fn with_cached_tier(mut self, tier: ModelTier, hit_ratio: f64) -> Self {
        self.cached_tier = Some(tier);
        self.cached_prefix_ratio = hit_ratio.clamp(0.0, 1.0);
        self
    }
}

/// Policy thresholds governing adaptive escalation, warm-cache hysteresis, and budget downgrade.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EscalationPolicy {
    pub balanced_complexity_threshold: f64,
    pub frontier_complexity_threshold: f64,
    pub min_confidence_threshold: f64,
    pub escalate_after_failures: usize,
    pub budget_pressure_downgrade_threshold: f64,
    pub prefer_warm_cache_margin: f64,
}

impl Default for EscalationPolicy {
    fn default() -> Self {
        Self {
            balanced_complexity_threshold: 0.45,
            frontier_complexity_threshold: 0.80,
            min_confidence_threshold: 0.70,
            escalate_after_failures: 1,
            budget_pressure_downgrade_threshold: 0.85,
            prefer_warm_cache_margin: 0.10,
        }
    }
}

/// Action chosen by [`EscalationRouter::decide`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionAction {
    UseInitialTier,
    Escalate,
    HoldWarmCache,
    DeescalateForBudget,
    HaltBudgetExceeded,
}

impl DecisionAction {
    pub fn as_str(self) -> &'static str {
        match self {
            DecisionAction::UseInitialTier => "use_initial_tier",
            DecisionAction::Escalate => "escalate",
            DecisionAction::HoldWarmCache => "hold_warm_cache",
            DecisionAction::DeescalateForBudget => "deescalate_for_budget",
            DecisionAction::HaltBudgetExceeded => "halt_budget_exceeded",
        }
    }
}

/// Explainable output of [`EscalationRouter::decide`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub action: DecisionAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_provider: Option<Provider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_tier: Option<ModelTier>,
    pub estimated_cost_usd: f64,
    pub reason: String,
}

impl RoutingDecision {
    pub fn can_execute(&self) -> bool {
        self.selected_model.is_some() && self.action != DecisionAction::HaltBudgetExceeded
    }

    /// Directly compile `frame` for the chosen provider & model (bridging Phase 5 -> Phase 4).
    pub fn compile_for_frame(
        &self,
        frame: &ContextFrame,
        max_tokens: Option<usize>,
    ) -> Option<CompiledRequest> {
        if !self.can_execute() {
            return None;
        }
        let model = self.selected_model.as_ref()?;
        let provider = self.selected_provider?;
        let mut opts = CompileOptions::new(model.clone());
        if let Some(mt) = max_tokens {
            opts = opts.with_max_tokens(mt);
        }
        Some(compile_frame(frame, provider, &opts))
    }
}

/// Adaptive decision-model escalation router backed by typed [`ExecutionBudget`] constraints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EscalationRouter {
    candidates: Vec<ModelCandidate>,
    policy: EscalationPolicy,
}

impl EscalationRouter {
    pub fn new(mut candidates: Vec<ModelCandidate>, policy: EscalationPolicy) -> Self {
        candidates.sort_by(|a, b| {
            a.tier
                .cmp(&b.tier)
                .then_with(|| {
                    a.pricing
                        .input_per_million_usd
                        .total_cmp(&b.pricing.input_per_million_usd)
                })
                .then_with(|| a.model.cmp(&b.model))
        });
        Self { candidates, policy }
    }

    pub fn candidates(&self) -> &[ModelCandidate] {
        &self.candidates
    }

    pub fn policy(&self) -> &EscalationPolicy {
        &self.policy
    }

    /// Select the optimal model tier and candidate for `frame` given `signals` and remaining
    /// typed budget in `tracker`.
    pub fn decide(
        &self,
        frame: &ContextFrame,
        signals: &TaskSignals,
        tracker: &ExecutionTracker,
    ) -> RoutingDecision {
        let state = tracker.state();
        if !state.can_continue {
            return RoutingDecision {
                action: DecisionAction::HaltBudgetExceeded,
                selected_model: None,
                selected_provider: None,
                selected_tier: None,
                estimated_cost_usd: 0.0,
                reason: format!(
                    "execution budget exhausted (steps={}, cost=${:.5}, breaches={})",
                    state.steps,
                    state.total_cost_usd,
                    state.breaches.len()
                ),
            };
        }

        let context_tokens = frame.estimated_tokens();
        let last_tier = tracker.history().last().map(|h| h.tier);

        // 1. Baseline tier from task complexity score.
        let mut desired_tier = if signals.complexity_score >= self.policy.frontier_complexity_threshold
        {
            ModelTier::Frontier
        } else if signals.complexity_score >= self.policy.balanced_complexity_threshold {
            ModelTier::Balanced
        } else {
            ModelTier::Fast
        };

        // 2. Escalation triggers: verification failure, consecutive errors, or low prior confidence.
        let low_confidence = signals
            .prior_confidence
            .is_some_and(|c| c < self.policy.min_confidence_threshold);
        let failure_trigger = signals.verification_failed
            || (self.policy.escalate_after_failures > 0
                && state.consecutive_errors >= self.policy.escalate_after_failures);

        let mut escalated_reason: Option<String> = None;
        if failure_trigger || low_confidence {
            let base = signals.cached_tier.or(last_tier).unwrap_or(desired_tier);
            let bumped = base.escalate();
            if bumped > desired_tier || bumped > base {
                desired_tier = desired_tier.max(bumped);
                let mut triggers = Vec::new();
                if signals.verification_failed {
                    triggers.push("verification_failed".to_owned());
                }
                if state.consecutive_errors >= self.policy.escalate_after_failures
                    && self.policy.escalate_after_failures > 0
                {
                    triggers.push(format!("consecutive_errors={}", state.consecutive_errors));
                }
                if let Some(conf) = signals.prior_confidence {
                    if conf < self.policy.min_confidence_threshold {
                        triggers.push(format!(
                            "prior_confidence={:.2}<{:.2}",
                            conf, self.policy.min_confidence_threshold
                        ));
                    }
                }
                escalated_reason = Some(format!(
                    "escalated to `{}` due to {}",
                    desired_tier.as_str(),
                    triggers.join(", ")
                ));
            }
        }

        // 3. Warm-cache hysteresis: avoid gratuitous tier jump when complexity is barely over
        //    the boundary and the previous tier holds a warm KV-cache prefix with no failures.
        let mut held_warm_cache = false;
        if escalated_reason.is_none() {
            if let Some(warm_tier) = signals.cached_tier {
                if warm_tier < desired_tier && signals.cached_prefix_ratio >= 0.50 {
                    let boundary = match desired_tier {
                        ModelTier::Balanced => self.policy.balanced_complexity_threshold,
                        ModelTier::Frontier => self.policy.frontier_complexity_threshold,
                        ModelTier::Fast => 0.0,
                    };
                    if signals.complexity_score - boundary <= self.policy.prefer_warm_cache_margin {
                        desired_tier = warm_tier;
                        held_warm_cache = true;
                    }
                }
            }
        }

        // 4. Filter candidates by hard capability/context constraints.
        let eligible: Vec<&ModelCandidate> = self
            .candidates
            .iter()
            .filter(|c| {
                c.max_context_tokens >= context_tokens
                    && (!signals.requires_tools || c.supports_tools)
            })
            .collect();

        if eligible.is_empty() {
            return RoutingDecision {
                action: DecisionAction::HaltBudgetExceeded,
                selected_model: None,
                selected_provider: None,
                selected_tier: None,
                estimated_cost_usd: 0.0,
                reason: format!(
                    "no registered model candidate satisfies context_tokens={} and requires_tools={}",
                    context_tokens, signals.requires_tools
                ),
            };
        }

        // 5. Apply budget-pressure downgrade cap before final selection.
        let mut downgraded_for_budget = false;
        let mut target_tier = desired_tier;
        if state.budget_pressure >= self.policy.budget_pressure_downgrade_threshold
            && target_tier > ModelTier::Fast
        {
            target_tier = target_tier.deescalate();
            downgraded_for_budget = true;
        }

        // Helper to estimate step cost accounting for warm prefix cache on the same tier.
        let estimate_cost = |c: &ModelCandidate| -> f64 {
            let warm_hit = if signals.cached_tier == Some(c.tier) && signals.cached_prefix_ratio > 0.0
            {
                let cached = (context_tokens as f64 * signals.cached_prefix_ratio).round() as usize;
                if cached >= c.pricing.min_cache_tokens {
                    cached.min(context_tokens)
                } else {
                    0
                }
            } else {
                0
            };
            let prefill = context_tokens.saturating_sub(warm_hit);
            if warm_hit > 0 {
                c.pricing.actual_cost_usd(warm_hit, prefill)
            } else {
                c.pricing.uncached_cost_usd(context_tokens)
            }
        };

        // Try target_tier first; if no candidate exists at target_tier or none is affordable,
        // search downward first (budget safety), then upward only if no lower tier fits context.
        let mut search_order = Vec::new();
        for t in [ModelTier::Frontier, ModelTier::Balanced, ModelTier::Fast] {
            if t <= target_tier {
                search_order.push(t);
            }
        }
        for t in [ModelTier::Fast, ModelTier::Balanced, ModelTier::Frontier] {
            if t > target_tier {
                search_order.push(t);
            }
        }

        let mut budget_blocked_higher_tier = false;
        for tier in search_order {
            for cand in eligible.iter().copied().filter(|c| c.tier == tier) {
                let est_cost = estimate_cost(cand);
                if tracker.can_afford(context_tokens, est_cost, cand.expected_latency_ms) {
                    let (action, reason) = if downgraded_for_budget || budget_blocked_higher_tier {
                        (
                            DecisionAction::DeescalateForBudget,
                            format!(
                                "selected `{}` ({}) instead of `{}` to stay within budget pressure ({:.0}%)",
                                cand.model,
                                cand.tier.as_str(),
                                desired_tier.as_str(),
                                state.budget_pressure * 100.0
                            ),
                        )
                    } else if held_warm_cache {
                        (
                            DecisionAction::HoldWarmCache,
                            format!(
                                "held `{}` ({}) to preserve {:.0}% warm KV-cache prefix",
                                cand.model,
                                cand.tier.as_str(),
                                signals.cached_prefix_ratio * 100.0
                            ),
                        )
                    } else if let Some(ref esc_msg) = escalated_reason {
                        (
                            DecisionAction::Escalate,
                            format!("{esc_msg}; selected `{}`", cand.model),
                        )
                    } else if cand.tier > ModelTier::Fast
                        && last_tier.is_some_and(|prev| cand.tier > prev)
                    {
                        (
                            DecisionAction::Escalate,
                            format!(
                                "escalated to `{}` ({}) for complexity={:.2}",
                                cand.model,
                                cand.tier.as_str(),
                                signals.complexity_score
                            ),
                        )
                    } else {
                        (
                            DecisionAction::UseInitialTier,
                            format!(
                                "routed to `{}` ({}) for complexity={:.2}",
                                cand.model,
                                cand.tier.as_str(),
                                signals.complexity_score
                            ),
                        )
                    };

                    return RoutingDecision {
                        action,
                        selected_model: Some(cand.model.clone()),
                        selected_provider: Some(cand.provider),
                        selected_tier: Some(cand.tier),
                        estimated_cost_usd: est_cost,
                        reason,
                    };
                } else if cand.tier >= desired_tier {
                    budget_blocked_higher_tier = true;
                }
            }
        }

        RoutingDecision {
            action: DecisionAction::HaltBudgetExceeded,
            selected_model: None,
            selected_provider: None,
            selected_tier: None,
            estimated_cost_usd: 0.0,
            reason: format!(
                "no eligible model candidate fits remaining budget (tokens_left={:?}, cost_left={:?}, time_left_ms={:?})",
                state.remaining_tokens, state.remaining_cost_usd, state.remaining_wall_time_ms
            ),
        }
    }
}

fn util_ratio(actual: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        if actual <= 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        actual / limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Role;

    fn sample_router() -> EscalationRouter {
        let local_fast = PricingModel::new(0.05, 0.005, 0.05, 16);
        let local_mid = PricingModel::new(0.15, 0.015, 0.15, 16);
        let frontier = PricingModel::anthropic_like();

        EscalationRouter::new(
            vec![
                ModelCandidate::new(
                    "qwen2.5-coder:3b",
                    Provider::Vllm,
                    ModelTier::Fast,
                    local_fast,
                    32_768,
                    300,
                    true,
                ),
                ModelCandidate::new(
                    "qwen2.5-coder:7b",
                    Provider::Vllm,
                    ModelTier::Balanced,
                    local_mid,
                    32_768,
                    800,
                    true,
                ),
                ModelCandidate::new(
                    "claude-sonnet-4-20250514",
                    Provider::Anthropic,
                    ModelTier::Frontier,
                    frontier,
                    200_000,
                    2_500,
                    true,
                ),
            ],
            EscalationPolicy::default(),
        )
    }

    #[test]
    fn adaptive_router_escalates_on_failure_and_holds_warm_cache_near_boundary() {
        let router = sample_router();
        let budget = ExecutionBudget::new()
            .with_max_steps(10)
            .with_max_cost_usd(0.50)
            .with_max_consecutive_errors(3);
        let mut tracker = ExecutionTracker::new(budget);

        let frame = ContextFrame::new()
            .with_pinned_prefix("sys", "Infrastructure SRE assistant.")
            .unwrap()
            .with_turn("u1", Role::User, "Diagnose pod crashloop", None, None)
            .unwrap();

        // 1. Low complexity -> Fast local tier
        let d1 = router.decide(&frame, &TaskSignals::new(0.20), &tracker);
        assert_eq!(d1.action, DecisionAction::UseInitialTier);
        assert_eq!(d1.selected_tier, Some(ModelTier::Fast));
        assert_eq!(d1.selected_model.as_deref(), Some("qwen2.5-coder:3b"));

        // 2. Slightly over balanced boundary (0.50 vs 0.45) WITH warm KV cache on Fast -> HoldWarmCache
        let d_warm = router.decide(
            &frame,
            &TaskSignals::new(0.50).with_cached_tier(ModelTier::Fast, 0.92),
            &tracker,
        );
        assert_eq!(d_warm.action, DecisionAction::HoldWarmCache);
        assert_eq!(d_warm.selected_tier, Some(ModelTier::Fast));

        // 3. Record a failed step -> triggers Escalate to Balanced
        tracker
            .record_step(
                StepOutcome::new("qwen2.5-coder:3b", ModelTier::Fast, 500, 0, 120, 0.0001, 280)
                    .with_error_kind("json_schema_mismatch"),
            )
            .unwrap();

        let d2 = router.decide(
            &frame,
            &TaskSignals::new(0.25).with_verification_failed(true),
            &tracker,
        );
        assert_eq!(d2.action, DecisionAction::Escalate);
        assert_eq!(d2.selected_tier, Some(ModelTier::Balanced));
        assert_eq!(d2.selected_model.as_deref(), Some("qwen2.5-coder:7b"));

        // 4. Directly compile the routed decision into a Phase 4 request
        let compiled = d2.compile_for_frame(&frame, Some(256)).unwrap();
        assert_eq!(compiled.model, "qwen2.5-coder:7b");
        assert_eq!(compiled.provider, Provider::Vllm);
    }

    #[test]
    fn budget_pressure_deescalates_and_hard_cap_halts_execution() {
        let router = sample_router();
        let budget = ExecutionBudget::new()
            .with_max_steps(5)
            .with_max_cost_usd(0.010);
        let mut tracker = ExecutionTracker::new(budget);

        let frame = ContextFrame::new()
            .with_pinned_prefix("sys", "S".repeat(4000))
            .unwrap()
            .with_turn("u1", Role::User, "Complex architectural audit", None, None)
            .unwrap();

        // Spend $0.009 of $0.010 (90% budget pressure > 85% threshold)
        tracker
            .record_step(StepOutcome::new(
                "claude-sonnet-4-20250514",
                ModelTier::Frontier,
                2000,
                0,
                500,
                0.009,
                2000,
            ))
            .unwrap();

        // High complexity would normally pick Frontier, but budget pressure forces DeescalateForBudget!
        let d = router.decide(&frame, &TaskSignals::new(0.95), &tracker);
        assert_eq!(d.action, DecisionAction::DeescalateForBudget);
        assert_eq!(d.selected_tier, Some(ModelTier::Balanced));

        // Breaching cost cap triggers BudgetExceeded error and HaltBudgetExceeded on next decide()
        let err = tracker
            .record_step(StepOutcome::new(
                "claude-sonnet-4-20250514",
                ModelTier::Frontier,
                1000,
                0,
                200,
                0.005,
                1000,
            ))
            .unwrap_err();
        assert!(matches!(err, CtxError::BudgetExceeded(_)));

        let halted = router.decide(&frame, &TaskSignals::new(0.10), &tracker);
        assert_eq!(halted.action, DecisionAction::HaltBudgetExceeded);
        assert!(!halted.can_execute());
    }
}
