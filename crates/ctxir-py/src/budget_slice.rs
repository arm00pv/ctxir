use std::collections::{BTreeMap, HashMap};

use ctxir_core::{
    check_budget as core_check_budget, compact_frame as core_compact_frame,
    slice_for_subagent as core_slice_for_subagent, BudgetCheck as CoreBudgetCheck,
    BudgetLedger as CoreBudgetLedger, BudgetPolicy as CoreBudgetPolicy,
    BudgetViolation as CoreBudgetViolation, CompactionResult as CoreCompactionResult,
    CompactionStrategy as CoreCompactionStrategy, PricingModel as CorePricingModel,
    SlicePolicy as CoreSlicePolicy, SliceReport as CoreSliceReport,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{map_err, parse_stratum, PyContextFrame, PyPricingModel, PyRequestSimResult};

#[pyclass(name = "BudgetPolicy", frozen)]
#[derive(Clone)]
pub struct PyBudgetPolicy {
    pub(crate) inner: CoreBudgetPolicy,
}

#[pymethods]
impl PyBudgetPolicy {
    #[new]
    #[pyo3(signature = (
        max_tokens=None,
        max_cost_usd=None,
        max_stratum_tokens=None,
        min_recent_turns=2,
        protect_pinned_prefix=true
    ))]
    fn new(
        max_tokens: Option<usize>,
        max_cost_usd: Option<f64>,
        max_stratum_tokens: Option<HashMap<String, usize>>,
        min_recent_turns: usize,
        protect_pinned_prefix: bool,
    ) -> PyResult<Self> {
        if max_cost_usd.is_some_and(|v| v < 0.0 || !v.is_finite()) {
            return Err(PyValueError::new_err(
                "max_cost_usd must be a non-negative finite number",
            ));
        }
        let mut stratum_limits = BTreeMap::new();
        if let Some(map) = max_stratum_tokens {
            for (k, v) in map {
                stratum_limits.insert(parse_stratum(&k)?, v);
            }
        }
        Ok(Self {
            inner: CoreBudgetPolicy {
                max_tokens,
                max_cost_usd,
                max_stratum_tokens: stratum_limits,
                min_recent_turns,
                protect_pinned_prefix,
            },
        })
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
    fn max_stratum_tokens(&self) -> HashMap<&'static str, usize> {
        self.inner
            .max_stratum_tokens
            .iter()
            .map(|(k, &v)| (k.as_str(), v))
            .collect()
    }

    #[getter]
    fn min_recent_turns(&self) -> usize {
        self.inner.min_recent_turns
    }

    #[getter]
    fn protect_pinned_prefix(&self) -> bool {
        self.inner.protect_pinned_prefix
    }

    fn __repr__(&self) -> String {
        format!(
            "BudgetPolicy(max_tokens={:?}, max_cost_usd={:?}, min_recent_turns={})",
            self.inner.max_tokens, self.inner.max_cost_usd, self.inner.min_recent_turns
        )
    }
}

#[pyclass(name = "BudgetViolation", frozen)]
#[derive(Clone)]
pub struct PyBudgetViolation {
    inner: CoreBudgetViolation,
}

#[pymethods]
impl PyBudgetViolation {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            CoreBudgetViolation::TotalTokensExceeded { .. } => "total_tokens_exceeded",
            CoreBudgetViolation::CostExceeded { .. } => "cost_exceeded",
            CoreBudgetViolation::StratumTokensExceeded { .. } => "stratum_tokens_exceeded",
        }
    }

    #[getter]
    fn stratum(&self) -> Option<&'static str> {
        match self.inner {
            CoreBudgetViolation::StratumTokensExceeded { stratum, .. } => Some(stratum.as_str()),
            _ => None,
        }
    }

    #[getter]
    fn actual(&self) -> Option<usize> {
        match self.inner {
            CoreBudgetViolation::TotalTokensExceeded { actual, .. }
            | CoreBudgetViolation::StratumTokensExceeded { actual, .. } => Some(actual),
            CoreBudgetViolation::CostExceeded { .. } => None,
        }
    }

    #[getter]
    fn limit(&self) -> Option<usize> {
        match self.inner {
            CoreBudgetViolation::TotalTokensExceeded { limit, .. }
            | CoreBudgetViolation::StratumTokensExceeded { limit, .. } => Some(limit),
            CoreBudgetViolation::CostExceeded { .. } => None,
        }
    }

    #[getter]
    fn actual_usd(&self) -> Option<f64> {
        match self.inner {
            CoreBudgetViolation::CostExceeded { actual_usd, .. } => Some(actual_usd),
            _ => None,
        }
    }

    #[getter]
    fn limit_usd(&self) -> Option<f64> {
        match self.inner {
            CoreBudgetViolation::CostExceeded { limit_usd, .. } => Some(limit_usd),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            CoreBudgetViolation::TotalTokensExceeded { actual, limit } => {
                format!("BudgetViolation(total_tokens_exceeded: {actual} > {limit})")
            }
            CoreBudgetViolation::CostExceeded {
                actual_usd,
                limit_usd,
            } => format!("BudgetViolation(cost_exceeded: ${actual_usd:.6} > ${limit_usd:.6})"),
            CoreBudgetViolation::StratumTokensExceeded {
                stratum,
                actual,
                limit,
            } => format!(
                "BudgetViolation(stratum_tokens_exceeded: {} {} > {})",
                stratum.as_str(),
                actual,
                limit
            ),
        }
    }
}

#[pyclass(name = "BudgetCheck", frozen)]
#[derive(Clone)]
pub struct PyBudgetCheck {
    pub(crate) inner: CoreBudgetCheck,
}

#[pymethods]
impl PyBudgetCheck {
    #[getter]
    fn estimated_tokens(&self) -> usize {
        self.inner.estimated_tokens
    }

    #[getter]
    fn cached_prefix_tokens(&self) -> usize {
        self.inner.cached_prefix_tokens
    }

    #[getter]
    fn uncached_tokens(&self) -> usize {
        self.inner.uncached_tokens
    }

    #[getter]
    fn estimated_cost_usd(&self) -> f64 {
        self.inner.estimated_cost_usd
    }

    #[getter]
    fn within_budget(&self) -> bool {
        self.inner.within_budget
    }

    #[getter]
    fn token_utilization(&self) -> Option<f64> {
        self.inner.token_utilization
    }

    #[getter]
    fn cost_utilization(&self) -> Option<f64> {
        self.inner.cost_utilization
    }

    #[getter]
    fn stratum_tokens(&self) -> HashMap<&'static str, usize> {
        self.inner
            .stratum_tokens
            .iter()
            .map(|(k, &v)| (k.as_str(), v))
            .collect()
    }

    #[getter]
    fn violations(&self) -> Vec<PyBudgetViolation> {
        self.inner
            .violations
            .iter()
            .cloned()
            .map(|inner| PyBudgetViolation { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "BudgetCheck(within_budget={}, tokens={}, cost=${:.6}, violations={})",
            self.inner.within_budget,
            self.inner.estimated_tokens,
            self.inner.estimated_cost_usd,
            self.inner.violations.len()
        )
    }
}

#[pyclass(name = "CompactionStrategy", frozen)]
#[derive(Clone)]
pub struct PyCompactionStrategy {
    pub(crate) inner: CoreCompactionStrategy,
}

#[pymethods]
impl PyCompactionStrategy {
    #[staticmethod]
    #[pyo3(signature = (keep_recent=2))]
    fn drop_oldest_turns(keep_recent: usize) -> Self {
        Self {
            inner: CoreCompactionStrategy::DropOldestTurns { keep_recent },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (batch_size=4, keep_recent=2))]
    fn checkpoint_batch(batch_size: usize, keep_recent: usize) -> PyResult<Self> {
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size must be >= 1"));
        }
        Ok(Self {
            inner: CoreCompactionStrategy::CheckpointBatch {
                batch_size,
                keep_recent,
            },
        })
    }

    #[staticmethod]
    #[pyo3(signature = (keep_recent=2, summary_block_id="turn-digest", max_summary_chars=800))]
    fn summarize_oldest_turns(
        keep_recent: usize,
        summary_block_id: &str,
        max_summary_chars: usize,
    ) -> PyResult<Self> {
        if summary_block_id.trim().is_empty() {
            return Err(PyValueError::new_err("summary_block_id must not be empty"));
        }
        Ok(Self {
            inner: CoreCompactionStrategy::SummarizeOldestTurns {
                keep_recent,
                summary_block_id: summary_block_id.to_owned(),
                max_summary_chars,
            },
        })
    }

    #[staticmethod]
    #[pyo3(signature = (max_tool_output_chars=512, keep_recent=2))]
    fn truncate_tool_outputs(max_tool_output_chars: usize, keep_recent: usize) -> Self {
        Self {
            inner: CoreCompactionStrategy::TruncateToolOutputs {
                max_tool_output_chars,
                keep_recent,
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (keep_recent_turns=2, elapsed_secs=None))]
    fn prune_memory_then_turns(keep_recent_turns: usize, elapsed_secs: Option<u64>) -> Self {
        Self {
            inner: CoreCompactionStrategy::PruneMemoryThenTurns {
                keep_recent_turns,
                elapsed_secs,
            },
        }
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            CoreCompactionStrategy::DropOldestTurns { .. } => "drop_oldest_turns",
            CoreCompactionStrategy::CheckpointBatch { .. } => "checkpoint_batch",
            CoreCompactionStrategy::SummarizeOldestTurns { .. } => "summarize_oldest_turns",
            CoreCompactionStrategy::TruncateToolOutputs { .. } => "truncate_tool_outputs",
            CoreCompactionStrategy::PruneMemoryThenTurns { .. } => "prune_memory_then_turns",
        }
    }

    fn __repr__(&self) -> String {
        format!("CompactionStrategy(kind={:?})", self.kind())
    }
}

#[pyclass(name = "CompactionResult", frozen)]
#[derive(Clone)]
pub struct PyCompactionResult {
    pub(crate) inner: CoreCompactionResult,
}

#[pymethods]
impl PyCompactionResult {
    #[getter]
    fn frame(&self) -> PyContextFrame {
        PyContextFrame {
            inner: self.inner.frame.clone(),
        }
    }

    #[getter]
    fn before_tokens(&self) -> usize {
        self.inner.before_tokens
    }

    #[getter]
    fn after_tokens(&self) -> usize {
        self.inner.after_tokens
    }

    #[getter]
    fn tokens_saved(&self) -> usize {
        self.inner.tokens_saved
    }

    #[getter]
    fn dropped_block_ids(&self) -> Vec<String> {
        self.inner.dropped_block_ids.clone()
    }

    #[getter]
    fn truncated_block_ids(&self) -> Vec<String> {
        self.inner.truncated_block_ids.clone()
    }

    #[getter]
    fn summary_block_id(&self) -> Option<&str> {
        self.inner.summary_block_id.as_deref()
    }

    #[getter]
    fn preserved_prefix_blocks(&self) -> usize {
        self.inner.preserved_prefix_blocks
    }

    #[getter]
    fn preserved_prefix_ratio(&self) -> f64 {
        self.inner.preserved_prefix_ratio
    }

    #[getter]
    fn within_budget(&self) -> bool {
        self.inner.within_budget
    }

    fn __repr__(&self) -> String {
        format!(
            "CompactionResult(tokens={}->{}, saved={}, preserved_prefix_blocks={}, within_budget={})",
            self.inner.before_tokens,
            self.inner.after_tokens,
            self.inner.tokens_saved,
            self.inner.preserved_prefix_blocks,
            self.inner.within_budget
        )
    }
}

#[pyclass(name = "BudgetLedger")]
pub struct PyBudgetLedger {
    inner: CoreBudgetLedger,
}

#[pymethods]
impl PyBudgetLedger {
    #[new]
    #[pyo3(signature = (max_session_tokens=None, max_session_cost_usd=None))]
    fn new(max_session_tokens: Option<usize>, max_session_cost_usd: Option<f64>) -> PyResult<Self> {
        if max_session_cost_usd.is_some_and(|v| v < 0.0 || !v.is_finite()) {
            return Err(PyValueError::new_err(
                "max_session_cost_usd must be a non-negative finite number",
            ));
        }
        Ok(Self {
            inner: CoreBudgetLedger::new(max_session_tokens, max_session_cost_usd),
        })
    }

    #[getter]
    fn max_session_tokens(&self) -> Option<usize> {
        self.inner.max_session_tokens
    }

    #[getter]
    fn max_session_cost_usd(&self) -> Option<f64> {
        self.inner.max_session_cost_usd
    }

    #[getter]
    fn total_tokens(&self) -> usize {
        self.inner.total_tokens
    }

    #[getter]
    fn total_cached_tokens(&self) -> usize {
        self.inner.total_cached_tokens
    }

    #[getter]
    fn total_uncached_tokens(&self) -> usize {
        self.inner.total_uncached_tokens
    }

    #[getter]
    fn total_cost_usd(&self) -> f64 {
        self.inner.total_cost_usd
    }

    #[getter]
    fn request_count(&self) -> usize {
        self.inner.request_count
    }

    #[getter]
    fn is_exceeded(&self) -> bool {
        self.inner.is_exceeded()
    }

    #[getter]
    fn remaining_tokens(&self) -> Option<usize> {
        self.inner.remaining_tokens()
    }

    #[getter]
    fn remaining_cost_usd(&self) -> Option<f64> {
        self.inner.remaining_cost_usd()
    }

    #[pyo3(signature = (additional_tokens, additional_cost_usd=0.0))]
    fn would_exceed(&self, additional_tokens: usize, additional_cost_usd: f64) -> bool {
        self.inner
            .would_exceed(additional_tokens, additional_cost_usd)
    }

    #[pyo3(signature = (total_tokens, cached_tokens=0, pricing=None))]
    fn record_tokens(
        &mut self,
        total_tokens: usize,
        cached_tokens: usize,
        pricing: Option<PyPricingModel>,
    ) -> PyResult<()> {
        let model = pricing
            .map(|p| p.inner)
            .unwrap_or_else(CorePricingModel::vllm_cluster);
        self.inner
            .record_tokens(total_tokens, cached_tokens, &model)
            .map_err(map_err)
    }

    fn record_sim_result(&mut self, result: &PyRequestSimResult) -> PyResult<()> {
        self.inner
            .record_sim_result(&result.inner)
            .map_err(map_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "BudgetLedger(requests={}, tokens={}, cost=${:.6}, exceeded={})",
            self.inner.request_count,
            self.inner.total_tokens,
            self.inner.total_cost_usd,
            self.inner.is_exceeded()
        )
    }
}

#[pyclass(name = "SlicePolicy", frozen)]
#[derive(Clone)]
pub struct PySlicePolicy {
    pub(crate) inner: CoreSlicePolicy,
}

#[pymethods]
impl PySlicePolicy {
    #[new]
    #[pyo3(signature = (
        inherit_through="memory_slice",
        allowed_tools=None,
        allowed_memory_scopes=None,
        include_unscoped_memory=true,
        recent_turns=0,
        include_handoff_summary=false,
        max_handoff_chars=800,
        task_prompt=None,
        task_block_id="subagent-task",
        preserve_ephemeral=false,
        max_tokens=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        inherit_through: &str,
        allowed_tools: Option<Vec<String>>,
        allowed_memory_scopes: Option<Vec<String>>,
        include_unscoped_memory: bool,
        recent_turns: usize,
        include_handoff_summary: bool,
        max_handoff_chars: usize,
        task_prompt: Option<String>,
        task_block_id: &str,
        preserve_ephemeral: bool,
        max_tokens: Option<usize>,
    ) -> PyResult<Self> {
        let stratum = parse_stratum(inherit_through)?;
        Ok(Self {
            inner: CoreSlicePolicy {
                inherit_through: stratum,
                allowed_tools,
                allowed_memory_scopes,
                include_unscoped_memory,
                recent_turns,
                include_handoff_summary,
                max_handoff_chars,
                task_prompt,
                task_block_id: task_block_id.to_owned(),
                preserve_ephemeral,
                max_tokens,
            },
        })
    }

    #[getter]
    fn inherit_through(&self) -> &'static str {
        self.inner.inherit_through.as_str()
    }

    #[getter]
    fn allowed_tools(&self) -> Option<Vec<String>> {
        self.inner.allowed_tools.clone()
    }

    #[getter]
    fn allowed_memory_scopes(&self) -> Option<Vec<String>> {
        self.inner.allowed_memory_scopes.clone()
    }

    #[getter]
    fn include_unscoped_memory(&self) -> bool {
        self.inner.include_unscoped_memory
    }

    #[getter]
    fn recent_turns(&self) -> usize {
        self.inner.recent_turns
    }

    #[getter]
    fn include_handoff_summary(&self) -> bool {
        self.inner.include_handoff_summary
    }

    #[getter]
    fn max_handoff_chars(&self) -> usize {
        self.inner.max_handoff_chars
    }

    #[getter]
    fn task_prompt(&self) -> Option<&str> {
        self.inner.task_prompt.as_deref()
    }

    #[getter]
    fn task_block_id(&self) -> &str {
        &self.inner.task_block_id
    }

    #[getter]
    fn preserve_ephemeral(&self) -> bool {
        self.inner.preserve_ephemeral
    }

    #[getter]
    fn max_tokens(&self) -> Option<usize> {
        self.inner.max_tokens
    }

    fn __repr__(&self) -> String {
        format!(
            "SlicePolicy(inherit_through={:?}, recent_turns={}, handoff={})",
            self.inner.inherit_through.as_str(),
            self.inner.recent_turns,
            self.inner.include_handoff_summary
        )
    }
}

#[pyclass(name = "SliceReport", frozen)]
#[derive(Clone)]
pub struct PySliceReport {
    pub(crate) inner: CoreSliceReport,
}

#[pymethods]
impl PySliceReport {
    #[getter]
    fn frame(&self) -> PyContextFrame {
        PyContextFrame {
            inner: self.inner.frame.clone(),
        }
    }

    #[getter]
    fn parent_tokens(&self) -> usize {
        self.inner.parent_tokens
    }

    #[getter]
    fn slice_tokens(&self) -> usize {
        self.inner.slice_tokens
    }

    #[getter]
    fn tokens_saved(&self) -> usize {
        self.inner.tokens_saved
    }

    #[getter]
    fn token_reduction_pct(&self) -> f64 {
        self.inner.token_reduction_pct
    }

    #[getter]
    fn shared_prefix_blocks(&self) -> usize {
        self.inner.shared_prefix_blocks
    }

    #[getter]
    fn shared_prefix_tokens(&self) -> usize {
        self.inner.shared_prefix_tokens
    }

    #[getter]
    fn parent_prefix_hit_ratio(&self) -> f64 {
        self.inner.parent_prefix_hit_ratio
    }

    #[getter]
    fn included_block_ids(&self) -> Vec<String> {
        self.inner.included_block_ids.clone()
    }

    #[getter]
    fn omitted_block_ids(&self) -> Vec<String> {
        self.inner.omitted_block_ids.clone()
    }

    #[getter]
    fn prefix_cache_preserved(&self) -> bool {
        self.inner.prefix_cache_preserved
    }

    fn __repr__(&self) -> String {
        format!(
            "SliceReport(tokens={}->{}, reduction={:.1}%, shared_prefix_blocks={}, hit_ratio={:.1}%)",
            self.inner.parent_tokens,
            self.inner.slice_tokens,
            self.inner.token_reduction_pct,
            self.inner.shared_prefix_blocks,
            self.inner.parent_prefix_hit_ratio * 100.0
        )
    }
}

#[pyfunction]
#[pyo3(signature = (frame, policy, pricing=None, cached_baseline=None))]
pub fn check_budget(
    frame: &PyContextFrame,
    policy: &PyBudgetPolicy,
    pricing: Option<PyPricingModel>,
    cached_baseline: Option<&PyContextFrame>,
) -> PyBudgetCheck {
    let model = pricing
        .map(|p| p.inner)
        .unwrap_or_else(CorePricingModel::vllm_cluster);
    PyBudgetCheck {
        inner: core_check_budget(
            &frame.inner,
            &policy.inner,
            &model,
            cached_baseline.map(|b| &b.inner),
        ),
    }
}

#[pyfunction]
#[pyo3(signature = (frame, policy, strategy, pricing=None))]
pub fn compact_frame(
    frame: &PyContextFrame,
    policy: &PyBudgetPolicy,
    strategy: &PyCompactionStrategy,
    pricing: Option<PyPricingModel>,
) -> PyCompactionResult {
    let model = pricing
        .map(|p| p.inner)
        .unwrap_or_else(CorePricingModel::vllm_cluster);
    PyCompactionResult {
        inner: core_compact_frame(&frame.inner, &policy.inner, &strategy.inner, &model),
    }
}

#[pyfunction]
#[pyo3(signature = (parent, policy=None))]
pub fn slice_for_subagent(
    parent: &PyContextFrame,
    policy: Option<&PySlicePolicy>,
) -> PySliceReport {
    let pol = policy.map(|p| p.inner.clone()).unwrap_or_default();
    PySliceReport {
        inner: core_slice_for_subagent(&parent.inner, &pol),
    }
}

pub fn register_phase3(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBudgetPolicy>()?;
    m.add_class::<PyBudgetViolation>()?;
    m.add_class::<PyBudgetCheck>()?;
    m.add_class::<PyCompactionStrategy>()?;
    m.add_class::<PyCompactionResult>()?;
    m.add_class::<PyBudgetLedger>()?;
    m.add_class::<PySlicePolicy>()?;
    m.add_class::<PySliceReport>()?;
    m.add_function(wrap_pyfunction!(check_budget, m)?)?;
    m.add_function(wrap_pyfunction!(compact_frame, m)?)?;
    m.add_function(wrap_pyfunction!(slice_for_subagent, m)?)?;
    Ok(())
}
