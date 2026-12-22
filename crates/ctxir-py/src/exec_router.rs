use ctxir_core::{
    BudgetBreach as CoreBudgetBreach, EscalationPolicy as CoreEscalationPolicy,
    EscalationRouter as CoreEscalationRouter, ExecutionBudget as CoreExecutionBudget,
    ExecutionState as CoreExecutionState, ExecutionTracker as CoreExecutionTracker,
    ModelCandidate as CoreModelCandidate, ModelTier, PricingModel as CorePricingModel,
    Provider, RoutingDecision as CoreRoutingDecision, StepOutcome as CoreStepOutcome,
    TaskSignals as CoreTaskSignals,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::compile_mcp::{parse_provider, PyCompiledRequest};
use crate::{map_err, PyContextFrame, PyPricingModel};

fn parse_tier(s: &str) -> PyResult<ModelTier> {
    match s {
        "fast" => Ok(ModelTier::Fast),
        "balanced" => Ok(ModelTier::Balanced),
        "frontier" => Ok(ModelTier::Frontier),
        other => Err(PyValueError::new_err(format!(
            "invalid tier `{other}`; expected one of fast, balanced, frontier"
        ))),
    }
}

#[pyclass(name = "ExecutionBudget", frozen)]
#[derive(Clone)]
pub struct PyExecutionBudget {
    inner: CoreExecutionBudget,
}

#[pymethods]
impl PyExecutionBudget {
    #[new]
    #[pyo3(signature = (
        max_steps=None,
        max_tool_calls=None,
        max_tokens=None,
        max_cost_usd=None,
        max_wall_time_ms=None,
        max_consecutive_errors=None,
        max_subagent_forks=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_steps: Option<usize>,
        max_tool_calls: Option<usize>,
        max_tokens: Option<usize>,
        max_cost_usd: Option<f64>,
        max_wall_time_ms: Option<u64>,
        max_consecutive_errors: Option<usize>,
        max_subagent_forks: Option<usize>,
    ) -> PyResult<Self> {
        if max_cost_usd.is_some_and(|v| v < 0.0 || !v.is_finite()) {
            return Err(PyValueError::new_err(
                "max_cost_usd must be a non-negative finite number",
            ));
        }
        Ok(Self {
            inner: CoreExecutionBudget {
                max_steps,
                max_tool_calls,
                max_tokens,
                max_cost_usd,
                max_wall_time_ms,
                max_consecutive_errors,
                max_subagent_forks,
            },
        })
    }

    #[getter]
    fn max_steps(&self) -> Option<usize> {
        self.inner.max_steps
    }

    #[getter]
    fn max_tool_calls(&self) -> Option<usize> {
        self.inner.max_tool_calls
    }

    #[getter]
    fn max_tokens(&self) -> Option<usize> {
        self.inner.max_tokens
    }

    #[getter]
    fn max_cost_usd(&self) -> Option<f64> {
        self.inner.max_cost_usd
    }

    #[getter]
    fn max_wall_time_ms(&self) -> Option<u64> {
        self.inner.max_wall_time_ms
    }

    #[getter]
    fn max_consecutive_errors(&self) -> Option<usize> {
        self.inner.max_consecutive_errors
    }

    #[getter]
    fn max_subagent_forks(&self) -> Option<usize> {
        self.inner.max_subagent_forks
    }

    fn __repr__(&self) -> String {
        format!(
            "ExecutionBudget(max_steps={:?}, max_tokens={:?}, max_cost_usd={:?}, max_wall_time_ms={:?})",
            self.inner.max_steps,
            self.inner.max_tokens,
            self.inner.max_cost_usd,
            self.inner.max_wall_time_ms
        )
    }
}

#[pyclass(name = "BudgetBreach", frozen)]
#[derive(Clone)]
pub struct PyBudgetBreach {
    inner: CoreBudgetBreach,
}

#[pymethods]
impl PyBudgetBreach {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            CoreBudgetBreach::StepsExceeded { .. } => "steps_exceeded",
            CoreBudgetBreach::ToolCallsExceeded { .. } => "tool_calls_exceeded",
            CoreBudgetBreach::TokensExceeded { .. } => "tokens_exceeded",
            CoreBudgetBreach::CostExceeded { .. } => "cost_exceeded",
            CoreBudgetBreach::WallTimeExceeded { .. } => "wall_time_exceeded",
            CoreBudgetBreach::ConsecutiveErrorsExceeded { .. } => "consecutive_errors_exceeded",
            CoreBudgetBreach::SubagentForksExceeded { .. } => "subagent_forks_exceeded",
        }
    }

    #[getter]
    fn actual(&self) -> Option<u64> {
        match self.inner {
            CoreBudgetBreach::StepsExceeded { actual, .. }
            | CoreBudgetBreach::ToolCallsExceeded { actual, .. }
            | CoreBudgetBreach::TokensExceeded { actual, .. }
            | CoreBudgetBreach::ConsecutiveErrorsExceeded { actual, .. }
            | CoreBudgetBreach::SubagentForksExceeded { actual, .. } => Some(actual as u64),
            CoreBudgetBreach::WallTimeExceeded { actual_ms, .. } => Some(actual_ms),
            CoreBudgetBreach::CostExceeded { .. } => None,
        }
    }

    #[getter]
    fn limit(&self) -> Option<u64> {
        match self.inner {
            CoreBudgetBreach::StepsExceeded { limit, .. }
            | CoreBudgetBreach::ToolCallsExceeded { limit, .. }
            | CoreBudgetBreach::TokensExceeded { limit, .. }
            | CoreBudgetBreach::ConsecutiveErrorsExceeded { limit, .. }
            | CoreBudgetBreach::SubagentForksExceeded { limit, .. } => Some(limit as u64),
            CoreBudgetBreach::WallTimeExceeded { limit_ms, .. } => Some(limit_ms),
            CoreBudgetBreach::CostExceeded { .. } => None,
        }
    }

    #[getter]
    fn actual_usd(&self) -> Option<f64> {
        match self.inner {
            CoreBudgetBreach::CostExceeded { actual_usd, .. } => Some(actual_usd),
            _ => None,
        }
    }

    #[getter]
    fn limit_usd(&self) -> Option<f64> {
        match self.inner {
            CoreBudgetBreach::CostExceeded { limit_usd, .. } => Some(limit_usd),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("BudgetBreach(kind={:?})", self.kind())
    }
}

#[pyclass(name = "StepOutcome", frozen)]
#[derive(Clone)]
pub struct PyStepOutcome {
    inner: CoreStepOutcome,
}

#[pymethods]
impl PyStepOutcome {
    #[new]
    #[pyo3(signature = (
        model,
        tier,
        input_tokens,
        cached_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        latency_ms=0,
        tool_calls=0,
        subagent_forks=0,
        succeeded=true,
        confidence=None,
        error_kind=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: String,
        tier: &str,
        input_tokens: usize,
        cached_tokens: usize,
        output_tokens: usize,
        cost_usd: f64,
        latency_ms: u64,
        tool_calls: usize,
        subagent_forks: usize,
        succeeded: bool,
        confidence: Option<f64>,
        error_kind: Option<String>,
    ) -> PyResult<Self> {
        if cost_usd < 0.0 || !cost_usd.is_finite() {
            return Err(PyValueError::new_err(
                "cost_usd must be a non-negative finite number",
            ));
        }
        if confidence.is_some_and(|c| !(0.0..=1.0).contains(&c)) {
            return Err(PyValueError::new_err(
                "confidence must be between 0.0 and 1.0",
            ));
        }
        let tier = parse_tier(tier)?;
        let effective_succeeded = if error_kind.is_some() { false } else { succeeded };
        Ok(Self {
            inner: CoreStepOutcome {
                model,
                tier,
                input_tokens,
                cached_tokens,
                output_tokens,
                cost_usd,
                latency_ms,
                tool_calls,
                subagent_forks,
                succeeded: effective_succeeded,
                confidence,
                error_kind,
            },
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }

    #[getter]
    fn tier(&self) -> &'static str {
        self.inner.tier.as_str()
    }

    #[getter]
    fn input_tokens(&self) -> usize {
        self.inner.input_tokens
    }

    #[getter]
    fn cached_tokens(&self) -> usize {
        self.inner.cached_tokens
    }

    #[getter]
    fn output_tokens(&self) -> usize {
        self.inner.output_tokens
    }

    #[getter]
    fn cost_usd(&self) -> f64 {
        self.inner.cost_usd
    }

    #[getter]
    fn latency_ms(&self) -> u64 {
        self.inner.latency_ms
    }

    #[getter]
    fn tool_calls(&self) -> usize {
        self.inner.tool_calls
    }

    #[getter]
    fn subagent_forks(&self) -> usize {
        self.inner.subagent_forks
    }

    #[getter]
    fn succeeded(&self) -> bool {
        self.inner.succeeded
    }

    #[getter]
    fn confidence(&self) -> Option<f64> {
        self.inner.confidence
    }

    #[getter]
    fn error_kind(&self) -> Option<&str> {
        self.inner.error_kind.as_deref()
    }
}

#[pyclass(name = "ExecutionState", frozen)]
#[derive(Clone)]
pub struct PyExecutionState {
    inner: CoreExecutionState,
}

#[pymethods]
impl PyExecutionState {
    #[getter]
    fn steps(&self) -> usize {
        self.inner.steps
    }

    #[getter]
    fn tool_calls(&self) -> usize {
        self.inner.tool_calls
    }

    #[getter]
    fn total_tokens(&self) -> usize {
        self.inner.total_tokens
    }

    #[getter]
    fn cached_tokens(&self) -> usize {
        self.inner.cached_tokens
    }

    #[getter]
    fn output_tokens(&self) -> usize {
        self.inner.output_tokens
    }

    #[getter]
    fn total_cost_usd(&self) -> f64 {
        self.inner.total_cost_usd
    }

    #[getter]
    fn elapsed_ms(&self) -> u64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn consecutive_errors(&self) -> usize {
        self.inner.consecutive_errors
    }

    #[getter]
    fn total_errors(&self) -> usize {
        self.inner.total_errors
    }

    #[getter]
    fn subagent_forks(&self) -> usize {
        self.inner.subagent_forks
    }

    #[getter]
    fn remaining_steps(&self) -> Option<usize> {
        self.inner.remaining_steps
    }

    #[getter]
    fn remaining_tokens(&self) -> Option<usize> {
        self.inner.remaining_tokens
    }

    #[getter]
    fn remaining_cost_usd(&self) -> Option<f64> {
        self.inner.remaining_cost_usd
    }

    #[getter]
    fn remaining_wall_time_ms(&self) -> Option<u64> {
        self.inner.remaining_wall_time_ms
    }

    #[getter]
    fn budget_pressure(&self) -> f64 {
        self.inner.budget_pressure
    }

    #[getter]
    fn can_continue(&self) -> bool {
        self.inner.can_continue
    }

    #[getter]
    fn breaches(&self) -> Vec<PyBudgetBreach> {
        self.inner
            .breaches
            .iter()
            .cloned()
            .map(|inner| PyBudgetBreach { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExecutionState(steps={}, tokens={}, cost=${:.5}, pressure={:.0}%, can_continue={})",
            self.inner.steps,
            self.inner.total_tokens,
            self.inner.total_cost_usd,
            self.inner.budget_pressure * 100.0,
            self.inner.can_continue
        )
    }
}

#[pyclass(name = "ExecutionTracker")]
pub struct PyExecutionTracker {
    inner: CoreExecutionTracker,
}

#[pymethods]
impl PyExecutionTracker {
    #[new]
    #[pyo3(signature = (budget=None))]
    fn new(budget: Option<&PyExecutionBudget>) -> Self {
        let b = budget.map(|b| b.inner.clone()).unwrap_or_default();
        Self {
            inner: CoreExecutionTracker::new(b),
        }
    }

    fn record_step(&mut self, outcome: &PyStepOutcome) -> PyResult<PyExecutionState> {
        let state = self
            .inner
            .record_step(outcome.inner.clone())
            .map_err(map_err)?;
        Ok(PyExecutionState { inner: state })
    }

    fn state(&self) -> PyExecutionState {
        PyExecutionState {
            inner: self.inner.state(),
        }
    }

    fn history(&self) -> Vec<PyStepOutcome> {
        self.inner
            .history()
            .iter()
            .cloned()
            .map(|inner| PyStepOutcome { inner })
            .collect()
    }

    #[pyo3(signature = (estimated_tokens, estimated_cost_usd=0.0, estimated_latency_ms=0))]
    fn can_afford(
        &self,
        estimated_tokens: usize,
        estimated_cost_usd: f64,
        estimated_latency_ms: u64,
    ) -> bool {
        self.inner
            .can_afford(estimated_tokens, estimated_cost_usd, estimated_latency_ms)
    }
}

#[pyclass(name = "ModelCandidate", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyModelCandidate {
    inner: CoreModelCandidate,
}

#[pymethods]
impl PyModelCandidate {
    #[new]
    #[pyo3(signature = (
        model,
        provider,
        tier,
        pricing=None,
        max_context_tokens=32_768,
        expected_latency_ms=500,
        supports_tools=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: String,
        provider: &str,
        tier: &str,
        pricing: Option<PyPricingModel>,
        max_context_tokens: usize,
        expected_latency_ms: u64,
        supports_tools: bool,
    ) -> PyResult<Self> {
        if model.trim().is_empty() {
            return Err(PyValueError::new_err("model must not be empty"));
        }
        let prov = parse_provider(provider)?;
        let tier = parse_tier(tier)?;
        let model_pricing = pricing
            .map(|p| p.inner)
            .unwrap_or_else(CorePricingModel::vllm_cluster);
        Ok(Self {
            inner: CoreModelCandidate::new(
                model,
                prov,
                tier,
                model_pricing,
                max_context_tokens,
                expected_latency_ms,
                supports_tools,
            ),
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }

    #[getter]
    fn provider(&self) -> &'static str {
        self.inner.provider.as_str()
    }

    #[getter]
    fn tier(&self) -> &'static str {
        self.inner.tier.as_str()
    }

    #[getter]
    fn max_context_tokens(&self) -> usize {
        self.inner.max_context_tokens
    }

    #[getter]
    fn expected_latency_ms(&self) -> u64 {
        self.inner.expected_latency_ms
    }

    #[getter]
    fn supports_tools(&self) -> bool {
        self.inner.supports_tools
    }

    fn __repr__(&self) -> String {
        format!(
            "ModelCandidate(model={:?}, provider={:?}, tier={:?})",
            self.inner.model,
            self.inner.provider.as_str(),
            self.inner.tier.as_str()
        )
    }
}

#[pyclass(name = "TaskSignals", frozen)]
#[derive(Clone)]
pub struct PyTaskSignals {
    inner: CoreTaskSignals,
}

#[pymethods]
impl PyTaskSignals {
    #[new]
    #[pyo3(signature = (
        complexity_score=0.0,
        requires_tools=false,
        prior_confidence=None,
        verification_failed=false,
        cached_tier=None,
        cached_prefix_ratio=0.0
    ))]
    fn new(
        complexity_score: f64,
        requires_tools: bool,
        prior_confidence: Option<f64>,
        verification_failed: bool,
        cached_tier: Option<&str>,
        cached_prefix_ratio: f64,
    ) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&complexity_score) {
            return Err(PyValueError::new_err(
                "complexity_score must be between 0.0 and 1.0",
            ));
        }
        if prior_confidence.is_some_and(|c| !(0.0..=1.0).contains(&c)) {
            return Err(PyValueError::new_err(
                "prior_confidence must be between 0.0 and 1.0",
            ));
        }
        if !(0.0..=1.0).contains(&cached_prefix_ratio) {
            return Err(PyValueError::new_err(
                "cached_prefix_ratio must be between 0.0 and 1.0",
            ));
        }
        let parsed_cached_tier = match cached_tier {
            Some(t) => Some(parse_tier(t)?),
            None => None,
        };
        Ok(Self {
            inner: CoreTaskSignals {
                complexity_score,
                requires_tools,
                prior_confidence,
                verification_failed,
                cached_tier: parsed_cached_tier,
                cached_prefix_ratio,
            },
        })
    }

    #[getter]
    fn complexity_score(&self) -> f64 {
        self.inner.complexity_score
    }

    #[getter]
    fn requires_tools(&self) -> bool {
        self.inner.requires_tools
    }

    #[getter]
    fn prior_confidence(&self) -> Option<f64> {
        self.inner.prior_confidence
    }

    #[getter]
    fn verification_failed(&self) -> bool {
        self.inner.verification_failed
    }

    #[getter]
    fn cached_tier(&self) -> Option<&'static str> {
        self.inner.cached_tier.map(ModelTier::as_str)
    }

    #[getter]
    fn cached_prefix_ratio(&self) -> f64 {
        self.inner.cached_prefix_ratio
    }
}

#[pyclass(name = "EscalationPolicy", frozen)]
#[derive(Clone)]
pub struct PyEscalationPolicy {
    inner: CoreEscalationPolicy,
}

#[pymethods]
impl PyEscalationPolicy {
    #[new]
    #[pyo3(signature = (
        balanced_complexity_threshold=0.45,
        frontier_complexity_threshold=0.80,
        min_confidence_threshold=0.70,
        escalate_after_failures=1,
        budget_pressure_downgrade_threshold=0.85,
        prefer_warm_cache_margin=0.10
    ))]
    fn new(
        balanced_complexity_threshold: f64,
        frontier_complexity_threshold: f64,
        min_confidence_threshold: f64,
        escalate_after_failures: usize,
        budget_pressure_downgrade_threshold: f64,
        prefer_warm_cache_margin: f64,
    ) -> PyResult<Self> {
        if !(0.0..=1.0).contains(&balanced_complexity_threshold)
            || !(0.0..=1.0).contains(&frontier_complexity_threshold)
            || balanced_complexity_threshold > frontier_complexity_threshold
        {
            return Err(PyValueError::new_err(
                "complexity thresholds must be in [0.0, 1.0] with balanced <= frontier",
            ));
        }
        Ok(Self {
            inner: CoreEscalationPolicy {
                balanced_complexity_threshold,
                frontier_complexity_threshold,
                min_confidence_threshold,
                escalate_after_failures,
                budget_pressure_downgrade_threshold,
                prefer_warm_cache_margin,
            },
        })
    }

    #[getter]
    fn balanced_complexity_threshold(&self) -> f64 {
        self.inner.balanced_complexity_threshold
    }

    #[getter]
    fn frontier_complexity_threshold(&self) -> f64 {
        self.inner.frontier_complexity_threshold
    }

    #[getter]
    fn min_confidence_threshold(&self) -> f64 {
        self.inner.min_confidence_threshold
    }

    #[getter]
    fn escalate_after_failures(&self) -> usize {
        self.inner.escalate_after_failures
    }

    #[getter]
    fn budget_pressure_downgrade_threshold(&self) -> f64 {
        self.inner.budget_pressure_downgrade_threshold
    }

    #[getter]
    fn prefer_warm_cache_margin(&self) -> f64 {
        self.inner.prefer_warm_cache_margin
    }
}

#[pyclass(name = "RoutingDecision", frozen)]
#[derive(Clone)]
pub struct PyRoutingDecision {
    inner: CoreRoutingDecision,
}

#[pymethods]
impl PyRoutingDecision {
    #[getter]
    fn action(&self) -> &'static str {
        self.inner.action.as_str()
    }

    #[getter]
    fn selected_model(&self) -> Option<&str> {
        self.inner.selected_model.as_deref()
    }

    #[getter]
    fn selected_provider(&self) -> Option<&'static str> {
        self.inner.selected_provider.map(Provider::as_str)
    }

    #[getter]
    fn selected_tier(&self) -> Option<&'static str> {
        self.inner.selected_tier.map(ModelTier::as_str)
    }

    #[getter]
    fn estimated_cost_usd(&self) -> f64 {
        self.inner.estimated_cost_usd
    }

    #[getter]
    fn reason(&self) -> &str {
        &self.inner.reason
    }

    #[getter]
    fn can_execute(&self) -> bool {
        self.inner.can_execute()
    }

    #[pyo3(signature = (frame, max_tokens=None))]
    fn compile_for_frame(
        &self,
        frame: &PyContextFrame,
        max_tokens: Option<usize>,
    ) -> Option<PyCompiledRequest> {
        self.inner
            .compile_for_frame(&frame.inner, max_tokens)
            .map(|inner| PyCompiledRequest { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "RoutingDecision(action={:?}, model={:?}, tier={:?}, est_cost=${:.6})",
            self.inner.action.as_str(),
            self.inner.selected_model,
            self.inner.selected_tier.map(ModelTier::as_str),
            self.inner.estimated_cost_usd
        )
    }
}

#[pyclass(name = "EscalationRouter", frozen)]
#[derive(Clone)]
pub struct PyEscalationRouter {
    inner: CoreEscalationRouter,
}

#[pymethods]
impl PyEscalationRouter {
    #[new]
    #[pyo3(signature = (candidates, policy=None))]
    fn new(
        candidates: Vec<PyModelCandidate>,
        policy: Option<&PyEscalationPolicy>,
    ) -> PyResult<Self> {
        if candidates.is_empty() {
            return Err(PyValueError::new_err(
                "EscalationRouter requires at least one ModelCandidate",
            ));
        }
        let core_cands = candidates.into_iter().map(|c| c.inner).collect();
        let pol = policy.map(|p| p.inner.clone()).unwrap_or_default();
        Ok(Self {
            inner: CoreEscalationRouter::new(core_cands, pol),
        })
    }

    fn decide(
        &self,
        frame: &PyContextFrame,
        signals: &PyTaskSignals,
        tracker: &PyExecutionTracker,
    ) -> PyRoutingDecision {
        PyRoutingDecision {
            inner: self
                .inner
                .decide(&frame.inner, &signals.inner, &tracker.inner),
        }
    }

    #[getter]
    fn candidates(&self) -> Vec<PyModelCandidate> {
        self.inner
            .candidates()
            .iter()
            .cloned()
            .map(|inner| PyModelCandidate { inner })
            .collect()
    }
}

pub fn register_phase5(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyExecutionBudget>()?;
    m.add_class::<PyBudgetBreach>()?;
    m.add_class::<PyStepOutcome>()?;
    m.add_class::<PyExecutionState>()?;
    m.add_class::<PyExecutionTracker>()?;
    m.add_class::<PyModelCandidate>()?;
    m.add_class::<PyTaskSignals>()?;
    m.add_class::<PyEscalationPolicy>()?;
    m.add_class::<PyRoutingDecision>()?;
    m.add_class::<PyEscalationRouter>()?;
    Ok(())
}
