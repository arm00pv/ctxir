mod budget_slice;
mod compile_mcp;
mod exec_router;
mod tokenizer_io;

use budget_slice::{
    PyBudgetCheck, PyBudgetPolicy, PyCompactionResult, PyCompactionStrategy, PySlicePolicy,
    PySliceReport,
};
use compile_mcp::{
    extract_compile_options, parse_provider, py_payload_to_json, PyCompiledRequest,
    PyMcpImportOptions,
};
use tokenizer_io::{count_tokens_py, PyTokenCountReport};
use ctxir_core::{
    compare_workloads as core_compare_workloads, lint_sequence as core_lint_sequence,
    rank_replicas_hrw as core_rank_replicas_hrw,
    ContextFrame as CoreContextFrame, CtxError, Divergence as CoreDivergence,
    LintFinding as CoreLintFinding, LintReport as CoreLintReport, LintSeverity, MediaKind,
    MemoryOrdering,
    PrefixCacheSimulator as CorePrefixCacheSimulator, PrefixEntry as CorePrefixEntry,
    PrefixMatch as CorePrefixMatch, PricingModel as CorePricingModel, Provenance as CoreProvenance,
    RequestSimResult as CoreRequestSimResult, Role, SequenceLintReport as CoreSequenceLintReport,
    SimulationSummary as CoreSimulationSummary, Stratum, ToolDef as CoreToolDef,
    WorkloadComparison as CoreWorkloadComparison,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::{Map, Number, Value};

pub(crate) fn map_err(err: CtxError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

pub(crate) fn parse_stratum(s: &str) -> PyResult<Stratum> {
    match s {
        "pinned_prefix" => Ok(Stratum::PinnedPrefix),
        "tool_set" => Ok(Stratum::ToolSet),
        "memory_slice" => Ok(Stratum::MemorySlice),
        "turn" => Ok(Stratum::Turn),
        "ephemeral" => Ok(Stratum::Ephemeral),
        other => Err(PyValueError::new_err(format!(
            "invalid stratum `{other}`; expected one of pinned_prefix, tool_set, memory_slice, turn, ephemeral"
        ))),
    }
}

fn parse_role(s: &str) -> PyResult<Role> {
    match s {
        "system" => Ok(Role::System),
        "user" => Ok(Role::User),
        "assistant" => Ok(Role::Assistant),
        "tool" => Ok(Role::Tool),
        other => Err(PyValueError::new_err(format!(
            "invalid role `{other}`; expected one of system, user, assistant, tool"
        ))),
    }
}

fn parse_memory_ordering(s: &str) -> PyResult<MemoryOrdering> {
    match s {
        "preserve_order" => Ok(MemoryOrdering::PreserveOrder),
        "sort_by_id" => Ok(MemoryOrdering::SortById),
        other => Err(PyValueError::new_err(format!(
            "invalid memory_ordering `{other}`; expected preserve_order or sort_by_id"
        ))),
    }
}

pub(crate) fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if let Ok(i) = obj.cast::<PyInt>() {
        if let Ok(v) = i.extract::<i64>() {
            return Ok(Value::Number(Number::from(v)));
        }
        if let Ok(v) = i.extract::<u64>() {
            return Ok(Value::Number(Number::from(v)));
        }
        return Err(PyValueError::new_err("integer out of JSON 64-bit range"));
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        let v = f.value();
        let num = Number::from_f64(v)
            .ok_or_else(|| PyValueError::new_err("non-finite float is not valid JSON"))?;
        return Ok(Value::Number(num));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_owned()));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let mut items = Vec::with_capacity(list.len());
        for item in list.iter() {
            items.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(items));
    }
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        let mut items = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            items.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(items));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = Map::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key: String = k.extract().map_err(|_| {
                PyValueError::new_err("JSON object keys must be strings")
            })?;
            map.insert(key, py_to_json(&v)?);
        }
        return Ok(Value::Object(map));
    }
    Err(PyValueError::new_err(format!(
        "unsupported JSON value type: {}",
        obj.get_type().name()?
    )))
}

#[pyclass(name = "ToolDef", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyToolDef {
    pub(crate) inner: CoreToolDef,
}

#[pymethods]
impl PyToolDef {
    #[new]
    #[pyo3(signature = (name, description, input_schema=None))]
    fn new(
        name: String,
        description: String,
        input_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let schema_val = match input_schema {
            Some(obj) => {
                if let Ok(s) = obj.cast::<PyString>() {
                    serde_json::from_str::<Value>(s.to_str()?)
                        .map_err(|e| PyValueError::new_err(format!("invalid JSON string: {e}")))?
                } else {
                    py_to_json(obj)?
                }
            }
            None => Value::Object(Map::new()),
        };
        let inner = CoreToolDef::new(name, description, schema_val).map_err(map_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn description(&self) -> &str {
        &self.inner.description
    }

    fn __repr__(&self) -> String {
        format!("ToolDef(name={:?})", self.inner.name)
    }
}

#[pyclass(name = "Provenance", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyProvenance {
    inner: CoreProvenance,
}

#[pymethods]
impl PyProvenance {
    #[new]
    #[pyo3(signature = (source_id, version=None, ttl_secs=None, scope=None))]
    fn new(
        source_id: String,
        version: Option<String>,
        ttl_secs: Option<u64>,
        scope: Option<String>,
    ) -> Self {
        let mut p = CoreProvenance::new(source_id);
        if let Some(v) = version {
            p = p.with_version(v);
        }
        if let Some(t) = ttl_secs {
            p = p.with_ttl_secs(t);
        }
        if let Some(s) = scope {
            p = p.with_scope(s);
        }
        Self { inner: p }
    }

    #[getter]
    fn source_id(&self) -> &str {
        &self.inner.source_id
    }

    #[getter]
    fn version(&self) -> Option<&str> {
        self.inner.version.as_deref()
    }

    #[getter]
    fn ttl_secs(&self) -> Option<u64> {
        self.inner.ttl_secs
    }

    #[getter]
    fn scope(&self) -> Option<&str> {
        self.inner.scope.as_deref()
    }
}

#[pyclass(name = "PrefixEntry", frozen)]
#[derive(Clone)]
pub struct PyPrefixEntry {
    inner: CorePrefixEntry,
}

#[pymethods]
impl PyPrefixEntry {
    #[getter]
    fn index(&self) -> usize {
        self.inner.index
    }

    #[getter]
    fn block_id(&self) -> &str {
        &self.inner.block_id
    }

    #[getter]
    fn stratum(&self) -> &'static str {
        self.inner.stratum.as_str()
    }

    #[getter]
    fn content_hash(&self) -> &str {
        &self.inner.content_hash
    }

    #[getter]
    fn prefix_hash(&self) -> &str {
        &self.inner.prefix_hash
    }

    #[getter]
    fn byte_len(&self) -> usize {
        self.inner.byte_len
    }

    #[getter]
    fn cumulative_bytes(&self) -> usize {
        self.inner.cumulative_bytes
    }

    #[getter]
    fn estimated_tokens(&self) -> usize {
        self.inner.estimated_tokens
    }

    #[getter]
    fn cumulative_tokens(&self) -> usize {
        self.inner.cumulative_tokens
    }

    #[getter]
    fn cache_breakpoint(&self) -> bool {
        self.inner.cache_breakpoint
    }

    fn __repr__(&self) -> String {
        format!(
            "PrefixEntry(index={}, block_id={:?}, stratum={:?}, prefix_hash={:?})",
            self.inner.index,
            self.inner.block_id,
            self.inner.stratum.as_str(),
            &self.inner.prefix_hash[..12.min(self.inner.prefix_hash.len())]
        )
    }
}

#[pyclass(name = "Divergence", frozen)]
#[derive(Clone)]
pub struct PyDivergence {
    inner: CoreDivergence,
}

#[pymethods]
impl PyDivergence {
    #[getter]
    fn index(&self) -> usize {
        self.inner.index
    }

    #[getter]
    fn reason(&self) -> &'static str {
        match self.inner.reason {
            ctxir_core::DivergenceReason::BlockContentChanged => "block_content_changed",
            ctxir_core::DivergenceReason::BlockOrderOrIdChanged => "block_order_or_id_changed",
            ctxir_core::DivergenceReason::StratumChanged => "stratum_changed",
            ctxir_core::DivergenceReason::RightEndedEarly => "right_ended_early",
            ctxir_core::DivergenceReason::RightAppended => "right_appended",
        }
    }

    #[getter]
    fn left_block_id(&self) -> Option<&str> {
        self.inner.left_block_id.as_deref()
    }

    #[getter]
    fn right_block_id(&self) -> Option<&str> {
        self.inner.right_block_id.as_deref()
    }

    #[getter]
    fn left_stratum(&self) -> Option<&'static str> {
        self.inner.left_stratum.map(Stratum::as_str)
    }

    #[getter]
    fn right_stratum(&self) -> Option<&'static str> {
        self.inner.right_stratum.map(Stratum::as_str)
    }

    fn __repr__(&self) -> String {
        format!(
            "Divergence(index={}, reason={:?}, left={:?}, right={:?})",
            self.inner.index,
            self.reason(),
            self.inner.left_block_id,
            self.inner.right_block_id
        )
    }
}

#[pyclass(name = "PrefixMatch", frozen)]
#[derive(Clone)]
pub struct PyPrefixMatch {
    inner: CorePrefixMatch,
}

#[pymethods]
impl PyPrefixMatch {
    #[getter]
    fn matched_blocks(&self) -> usize {
        self.inner.matched_blocks
    }

    #[getter]
    fn total_left_blocks(&self) -> usize {
        self.inner.total_left_blocks
    }

    #[getter]
    fn total_right_blocks(&self) -> usize {
        self.inner.total_right_blocks
    }

    #[getter]
    fn matched_bytes(&self) -> usize {
        self.inner.matched_bytes
    }

    #[getter]
    fn total_right_bytes(&self) -> usize {
        self.inner.total_right_bytes
    }

    #[getter]
    fn matched_tokens(&self) -> usize {
        self.inner.matched_tokens
    }

    #[getter]
    fn total_right_tokens(&self) -> usize {
        self.inner.total_right_tokens
    }

    #[getter]
    fn prefix_hit_ratio(&self) -> f64 {
        self.inner.prefix_hit_ratio
    }

    #[getter]
    fn last_matched_prefix_hash(&self) -> Option<&str> {
        self.inner.last_matched_prefix_hash.as_deref()
    }

    #[getter]
    fn first_divergence(&self) -> Option<PyDivergence> {
        self.inner
            .first_divergence
            .clone()
            .map(|inner| PyDivergence { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "PrefixMatch(matched_blocks={}/{}, hit_ratio={:.3})",
            self.inner.matched_blocks, self.inner.total_right_blocks, self.inner.prefix_hit_ratio
        )
    }
}

#[pyclass(name = "ContextFrame", frozen)]
#[derive(Clone)]
pub struct PyContextFrame {
    pub(crate) inner: CoreContextFrame,
}

#[pymethods]
impl PyContextFrame {
    #[new]
    #[pyo3(signature = (memory_ordering="preserve_order"))]
    fn new(memory_ordering: &str) -> PyResult<Self> {
        let ordering = parse_memory_ordering(memory_ordering)?;
        Ok(Self {
            inner: CoreContextFrame::new().with_memory_ordering(ordering),
        })
    }

    fn with_pinned_prefix(&self, id: String, text: String) -> PyResult<Self> {
        let next = self.inner.with_pinned_prefix(id, text).map_err(map_err)?;
        Ok(Self { inner: next })
    }

    fn with_tool_set(&self, id: String, tools: Vec<PyToolDef>) -> PyResult<Self> {
        let core_tools = tools.into_iter().map(|t| t.inner).collect();
        let next = self.inner.with_tool_set(id, core_tools).map_err(map_err)?;
        Ok(Self { inner: next })
    }

    #[pyo3(signature = (id, mcp_payload, options=None))]
    fn with_mcp_tools(
        &self,
        id: String,
        mcp_payload: &Bound<'_, PyAny>,
        options: Option<&PyMcpImportOptions>,
    ) -> PyResult<Self> {
        let val = py_payload_to_json(mcp_payload)?;
        let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
        let next = self
            .inner
            .with_mcp_tools(id, &val, &opts)
            .map_err(map_err)?;
        Ok(Self { inner: next })
    }

    #[pyo3(signature = (id, content, provenance=None))]
    fn with_memory_slice(
        &self,
        id: String,
        content: String,
        provenance: Option<PyProvenance>,
    ) -> PyResult<Self> {
        let next = self
            .inner
            .with_memory_slice(id, content, provenance.map(|p| p.inner))
            .map_err(map_err)?;
        Ok(Self { inner: next })
    }

    #[pyo3(signature = (id, role, content, tool_call_id=None, name=None))]
    fn with_turn(
        &self,
        id: String,
        role: &str,
        content: String,
        tool_call_id: Option<String>,
        name: Option<String>,
    ) -> PyResult<Self> {
        let role = parse_role(role)?;
        let next = self
            .inner
            .with_turn(id, role, content, tool_call_id, name)
            .map_err(map_err)?;
        Ok(Self { inner: next })
    }

    fn with_ephemeral(&self, id: String, text: String) -> PyResult<Self> {
        let next = self.inner.with_ephemeral(id, text).map_err(map_err)?;
        Ok(Self { inner: next })
    }

    fn upsert_ephemeral(&self, id: String, text: String) -> PyResult<Self> {
        let next = self.inner.upsert_ephemeral(id, text).map_err(map_err)?;
        Ok(Self { inner: next })
    }

    #[pyo3(signature = (id, media_kind, mime_type, uri, stratum="memory_slice", caption=None, estimated_tokens=None))]
    #[allow(clippy::too_many_arguments)]
    fn with_media(
        &self,
        id: String,
        media_kind: &str,
        mime_type: String,
        uri: String,
        stratum: &str,
        caption: Option<String>,
        estimated_tokens: Option<usize>,
    ) -> PyResult<Self> {
        let kind = match media_kind {
            "image" => MediaKind::Image,
            "audio" => MediaKind::Audio,
            other => {
                return Err(PyValueError::new_err(format!(
                    "invalid media_kind `{other}`; expected image or audio"
                )))
            }
        };
        let stratum = parse_stratum(stratum)?;
        let next = self
            .inner
            .with_media(id, stratum, kind, mime_type, uri, caption, estimated_tokens)
            .map_err(map_err)?;
        Ok(Self { inner: next })
    }

    fn fork(&self) -> Self {
        Self {
            inner: self.inner.fork(),
        }
    }

    fn fork_through(&self, max_stratum: &str) -> PyResult<Self> {
        let stratum = parse_stratum(max_stratum)?;
        Ok(Self {
            inner: self.inner.fork_through(stratum),
        })
    }

    fn ordered_block_ids(&self) -> Vec<String> {
        self.inner
            .ordered_blocks()
            .into_iter()
            .map(|b| b.id.clone())
            .collect()
    }

    fn ordered_strata(&self) -> Vec<&'static str> {
        self.inner
            .ordered_blocks()
            .into_iter()
            .map(|b| b.stratum.as_str())
            .collect()
    }

    fn prefix_chain(&self) -> Vec<PyPrefixEntry> {
        self.inner
            .prefix_chain()
            .into_iter()
            .map(|inner| PyPrefixEntry { inner })
            .collect()
    }

    fn root_prefix_hash(&self) -> Option<String> {
        self.inner.root_prefix_hash()
    }

    fn stable_prefix_hash(&self) -> Option<String> {
        self.inner.stable_prefix_hash()
    }

    fn last_breakpoint_hash(&self) -> Option<String> {
        self.inner.last_breakpoint_hash()
    }

    fn total_bytes(&self) -> usize {
        self.inner.total_bytes()
    }

    fn estimated_tokens(&self) -> usize {
        self.inner.estimated_tokens()
    }

    fn compare_prefix(&self, other: &PyContextFrame) -> PyPrefixMatch {
        PyPrefixMatch {
            inner: self.inner.compare_prefix(&other.inner),
        }
    }

    fn to_canonical_json(&self) -> String {
        self.inner.to_canonical_json()
    }

    fn lint(&self) -> PyLintReport {
        PyLintReport {
            inner: self.inner.lint(),
        }
    }

    #[pyo3(signature = (policy, pricing=None, cached_baseline=None))]
    fn check_budget(
        &self,
        policy: &PyBudgetPolicy,
        pricing: Option<PyPricingModel>,
        cached_baseline: Option<&PyContextFrame>,
    ) -> PyBudgetCheck {
        let model = pricing
            .map(|p| p.inner)
            .unwrap_or_else(CorePricingModel::vllm_cluster);
        PyBudgetCheck {
            inner: self.inner.check_budget(
                &policy.inner,
                &model,
                cached_baseline.map(|b| &b.inner),
            ),
        }
    }

    #[pyo3(signature = (policy, strategy, pricing=None))]
    fn compact(
        &self,
        policy: &PyBudgetPolicy,
        strategy: &PyCompactionStrategy,
        pricing: Option<PyPricingModel>,
    ) -> PyCompactionResult {
        let model = pricing
            .map(|p| p.inner)
            .unwrap_or_else(CorePricingModel::vllm_cluster);
        PyCompactionResult {
            inner: self.inner.compact(&policy.inner, &strategy.inner, &model),
        }
    }

    #[pyo3(signature = (policy=None))]
    fn slice_for_subagent(&self, policy: Option<&PySlicePolicy>) -> PySliceReport {
        let pol = policy.map(|p| p.inner.clone()).unwrap_or_default();
        PySliceReport {
            inner: self.inner.slice_for_subagent(&pol),
        }
    }

    fn compile(
        &self,
        provider: &str,
        options: &Bound<'_, PyAny>,
    ) -> PyResult<PyCompiledRequest> {
        let prov = parse_provider(provider)?;
        let opts = extract_compile_options(options)?;
        Ok(PyCompiledRequest {
            inner: self.inner.compile(prov, &opts),
        })
    }

    #[pyo3(signature = (profile=None, counter=None, per_block_overhead=4))]
    fn count_tokens(
        &self,
        profile: Option<&Bound<'_, PyAny>>,
        counter: Option<&Bound<'_, PyAny>>,
        per_block_overhead: usize,
    ) -> PyResult<PyTokenCountReport> {
        count_tokens_py(self, profile, counter, per_block_overhead)
    }

    #[pyo3(signature = (pretty=false))]
    fn to_json(&self, pretty: bool) -> PyResult<String> {
        if pretty {
            self.inner.to_json_pretty().map_err(map_err)
        } else {
            self.inner.to_json().map_err(map_err)
        }
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let inner = CoreContextFrame::from_json(json_str).map_err(map_err)?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __eq__(&self, other: &PyContextFrame) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!(
            "ContextFrame(blocks={}, bytes={}, est_tokens={})",
            self.inner.len(),
            self.inner.total_bytes(),
            self.inner.estimated_tokens()
        )
    }
}

fn parse_severity(s: &str) -> PyResult<LintSeverity> {
    match s {
        "info" => Ok(LintSeverity::Info),
        "warning" => Ok(LintSeverity::Warning),
        "error" => Ok(LintSeverity::Error),
        other => Err(PyValueError::new_err(format!(
            "invalid severity `{other}`; expected one of info, warning, error"
        ))),
    }
}

#[pyclass(name = "LintFinding", frozen)]
#[derive(Clone)]
pub struct PyLintFinding {
    inner: CoreLintFinding,
}

#[pymethods]
impl PyLintFinding {
    #[getter]
    fn code(&self) -> &'static str {
        self.inner.code.as_str()
    }

    #[getter]
    fn severity(&self) -> &'static str {
        self.inner.severity.as_str()
    }

    #[getter]
    fn block_id(&self) -> Option<&str> {
        self.inner.block_id.as_deref()
    }

    #[getter]
    fn stratum(&self) -> Option<&'static str> {
        self.inner.stratum.map(Stratum::as_str)
    }

    #[getter]
    fn step_index(&self) -> Option<usize> {
        self.inner.step_index
    }

    #[getter]
    fn message(&self) -> &str {
        &self.inner.message
    }

    #[getter]
    fn suggestion(&self) -> &str {
        &self.inner.suggestion
    }

    fn __repr__(&self) -> String {
        format!(
            "LintFinding(severity={:?}, code={:?}, block_id={:?})",
            self.inner.severity.as_str(),
            self.inner.code.as_str(),
            self.inner.block_id
        )
    }
}

#[pyclass(name = "LintReport", frozen)]
#[derive(Clone)]
pub struct PyLintReport {
    inner: CoreLintReport,
}

#[pymethods]
impl PyLintReport {
    #[getter]
    fn findings(&self) -> Vec<PyLintFinding> {
        self.inner
            .findings
            .iter()
            .cloned()
            .map(|inner| PyLintFinding { inner })
            .collect()
    }

    #[getter]
    fn has_errors(&self) -> bool {
        self.inner.has_errors()
    }

    #[getter]
    fn is_clean(&self) -> bool {
        self.inner.is_clean()
    }

    fn count_by_severity(&self, severity: &str) -> PyResult<usize> {
        Ok(self.inner.count_by_severity(parse_severity(severity)?))
    }

    fn __len__(&self) -> usize {
        self.inner.findings.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "LintReport(findings={}, has_errors={})",
            self.inner.findings.len(),
            self.inner.has_errors()
        )
    }
}

#[pyclass(name = "SequenceLintReport", frozen)]
#[derive(Clone)]
pub struct PySequenceLintReport {
    inner: CoreSequenceLintReport,
}

#[pymethods]
impl PySequenceLintReport {
    #[getter]
    fn findings(&self) -> Vec<PyLintFinding> {
        self.inner
            .findings
            .iter()
            .cloned()
            .map(|inner| PyLintFinding { inner })
            .collect()
    }

    #[getter]
    fn transitions_checked(&self) -> usize {
        self.inner.transitions_checked
    }

    #[getter]
    fn average_prefix_hit_ratio(&self) -> f64 {
        self.inner.average_prefix_hit_ratio
    }

    #[getter]
    fn wasted_prefill_tokens(&self) -> usize {
        self.inner.wasted_prefill_tokens
    }

    #[getter]
    fn has_errors(&self) -> bool {
        self.inner.has_errors()
    }

    fn __repr__(&self) -> String {
        format!(
            "SequenceLintReport(transitions={}, avg_hit_ratio={:.3}, wasted_tokens={})",
            self.inner.transitions_checked,
            self.inner.average_prefix_hit_ratio,
            self.inner.wasted_prefill_tokens
        )
    }
}

#[pyclass(name = "PricingModel", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyPricingModel {
    pub(crate) inner: CorePricingModel,
}

#[pymethods]
impl PyPricingModel {
    #[new]
    #[pyo3(signature = (input_per_million_usd, cached_input_per_million_usd, cache_write_per_million_usd=None, min_cache_tokens=16))]
    fn new(
        input_per_million_usd: f64,
        cached_input_per_million_usd: f64,
        cache_write_per_million_usd: Option<f64>,
        min_cache_tokens: usize,
    ) -> Self {
        Self {
            inner: CorePricingModel::new(
                input_per_million_usd,
                cached_input_per_million_usd,
                cache_write_per_million_usd.unwrap_or(input_per_million_usd),
                min_cache_tokens,
            ),
        }
    }

    #[staticmethod]
    fn vllm_cluster() -> Self {
        Self {
            inner: CorePricingModel::vllm_cluster(),
        }
    }

    #[staticmethod]
    fn anthropic_like() -> Self {
        Self {
            inner: CorePricingModel::anthropic_like(),
        }
    }

    #[staticmethod]
    fn openai_like() -> Self {
        Self {
            inner: CorePricingModel::openai_like(),
        }
    }

    #[getter]
    fn input_per_million_usd(&self) -> f64 {
        self.inner.input_per_million_usd
    }

    #[getter]
    fn cached_input_per_million_usd(&self) -> f64 {
        self.inner.cached_input_per_million_usd
    }

    #[getter]
    fn cache_write_per_million_usd(&self) -> f64 {
        self.inner.cache_write_per_million_usd
    }

    #[getter]
    fn min_cache_tokens(&self) -> usize {
        self.inner.min_cache_tokens
    }
}

#[pyclass(name = "RequestSimResult", frozen)]
#[derive(Clone)]
pub struct PyRequestSimResult {
    pub(crate) inner: CoreRequestSimResult,
}

#[pymethods]
impl PyRequestSimResult {
    #[getter]
    fn request_index(&self) -> usize {
        self.inner.request_index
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
    fn prefill_tokens(&self) -> usize {
        self.inner.prefill_tokens
    }

    #[getter]
    fn cache_hit_ratio(&self) -> f64 {
        self.inner.cache_hit_ratio
    }

    #[getter]
    fn matched_blocks(&self) -> usize {
        self.inner.matched_blocks
    }

    #[getter]
    fn total_blocks(&self) -> usize {
        self.inner.total_blocks
    }

    #[getter]
    fn evictions(&self) -> usize {
        self.inner.evictions
    }

    #[getter]
    fn uncached_cost_usd(&self) -> f64 {
        self.inner.uncached_cost_usd
    }

    #[getter]
    fn actual_cost_usd(&self) -> f64 {
        self.inner.actual_cost_usd
    }

    #[getter]
    fn saved_usd(&self) -> f64 {
        self.inner.saved_usd
    }
}

#[pyclass(name = "SimulationSummary", frozen)]
#[derive(Clone)]
pub struct PySimulationSummary {
    inner: CoreSimulationSummary,
}

#[pymethods]
impl PySimulationSummary {
    #[getter]
    fn total_requests(&self) -> usize {
        self.inner.total_requests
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
    fn total_prefill_tokens(&self) -> usize {
        self.inner.total_prefill_tokens
    }

    #[getter]
    fn overall_hit_ratio(&self) -> f64 {
        self.inner.overall_hit_ratio
    }

    #[getter]
    fn total_evictions(&self) -> usize {
        self.inner.total_evictions
    }

    #[getter]
    fn resident_tokens(&self) -> usize {
        self.inner.resident_tokens
    }

    #[getter]
    fn total_uncached_cost_usd(&self) -> f64 {
        self.inner.total_uncached_cost_usd
    }

    #[getter]
    fn total_actual_cost_usd(&self) -> f64 {
        self.inner.total_actual_cost_usd
    }

    #[getter]
    fn total_saved_usd(&self) -> f64 {
        self.inner.total_saved_usd
    }

    #[getter]
    fn cost_reduction_pct(&self) -> f64 {
        self.inner.cost_reduction_pct
    }

    #[getter]
    fn per_request(&self) -> Vec<PyRequestSimResult> {
        self.inner
            .per_request
            .iter()
            .cloned()
            .map(|inner| PyRequestSimResult { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "SimulationSummary(requests={}, hit_ratio={:.1}%, cost_reduction={:.1}%)",
            self.inner.total_requests,
            self.inner.overall_hit_ratio * 100.0,
            self.inner.cost_reduction_pct
        )
    }
}

#[pyclass(name = "WorkloadComparison", frozen)]
#[derive(Clone)]
pub struct PyWorkloadComparison {
    inner: CoreWorkloadComparison,
}

#[pymethods]
impl PyWorkloadComparison {
    #[getter]
    fn baseline(&self) -> PySimulationSummary {
        PySimulationSummary {
            inner: self.inner.baseline.clone(),
        }
    }

    #[getter]
    fn optimized(&self) -> PySimulationSummary {
        PySimulationSummary {
            inner: self.inner.optimized.clone(),
        }
    }

    #[getter]
    fn prefill_tokens_saved(&self) -> isize {
        self.inner.prefill_tokens_saved
    }

    #[getter]
    fn hit_ratio_delta(&self) -> f64 {
        self.inner.hit_ratio_delta
    }

    #[getter]
    fn usd_saved(&self) -> f64 {
        self.inner.usd_saved
    }

    #[getter]
    fn cost_reduction_pct(&self) -> f64 {
        self.inner.cost_reduction_pct
    }

    fn __repr__(&self) -> String {
        format!(
            "WorkloadComparison(hit_ratio_delta={:+.1}%, prefill_saved={}, cost_reduction={:.1}%)",
            self.inner.hit_ratio_delta * 100.0,
            self.inner.prefill_tokens_saved,
            self.inner.cost_reduction_pct
        )
    }
}

#[pyclass(name = "PrefixCacheSimulator")]
pub struct PyPrefixCacheSimulator {
    inner: CorePrefixCacheSimulator,
}

#[pymethods]
impl PyPrefixCacheSimulator {
    #[new]
    #[pyo3(signature = (capacity_tokens=500_000, pricing=None))]
    fn new(capacity_tokens: usize, pricing: Option<PyPricingModel>) -> Self {
        let model = pricing
            .map(|p| p.inner)
            .unwrap_or_else(CorePricingModel::vllm_cluster);
        Self {
            inner: CorePrefixCacheSimulator::new(capacity_tokens, model),
        }
    }

    #[getter]
    fn capacity_tokens(&self) -> usize {
        self.inner.capacity_tokens()
    }

    #[getter]
    fn resident_tokens(&self) -> usize {
        self.inner.resident_tokens()
    }

    #[getter]
    fn pricing(&self) -> PyPricingModel {
        PyPricingModel {
            inner: self.inner.pricing(),
        }
    }

    fn eval_request(&mut self, frame: &PyContextFrame) -> PyRequestSimResult {
        PyRequestSimResult {
            inner: self.inner.eval_request(&frame.inner),
        }
    }

    fn eval_batch(&mut self, frames: Vec<PyRef<'_, PyContextFrame>>) -> PySimulationSummary {
        let refs: Vec<&CoreContextFrame> = frames.iter().map(|f| &f.inner).collect();
        PySimulationSummary {
            inner: self.inner.eval_batch(&refs),
        }
    }
}

#[pyfunction]
fn lint_sequence(frames: Vec<PyRef<'_, PyContextFrame>>) -> PySequenceLintReport {
    let refs: Vec<&CoreContextFrame> = frames.iter().map(|f| &f.inner).collect();
    PySequenceLintReport {
        inner: core_lint_sequence(&refs),
    }
}

#[pyfunction]
#[pyo3(signature = (baseline, optimized, capacity_tokens=500_000, pricing=None))]
fn compare_workloads(
    baseline: Vec<PyRef<'_, PyContextFrame>>,
    optimized: Vec<PyRef<'_, PyContextFrame>>,
    capacity_tokens: usize,
    pricing: Option<PyPricingModel>,
) -> PyWorkloadComparison {
    let base_refs: Vec<&CoreContextFrame> = baseline.iter().map(|f| &f.inner).collect();
    let opt_refs: Vec<&CoreContextFrame> = optimized.iter().map(|f| &f.inner).collect();
    let model = pricing
        .map(|p| p.inner)
        .unwrap_or_else(CorePricingModel::vllm_cluster);
    PyWorkloadComparison {
        inner: core_compare_workloads(&base_refs, &opt_refs, capacity_tokens, model),
    }
}

#[pyfunction]
fn rank_replicas_hrw(affinity_key: &str, replicas: Vec<String>) -> Vec<String> {
    core_rank_replicas_hrw(affinity_key, &replicas)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyToolDef>()?;
    m.add_class::<PyProvenance>()?;
    m.add_class::<PyPrefixEntry>()?;
    m.add_class::<PyDivergence>()?;
    m.add_class::<PyPrefixMatch>()?;
    m.add_class::<PyContextFrame>()?;
    m.add_class::<PyLintFinding>()?;
    m.add_class::<PyLintReport>()?;
    m.add_class::<PySequenceLintReport>()?;
    m.add_class::<PyPricingModel>()?;
    m.add_class::<PyRequestSimResult>()?;
    m.add_class::<PySimulationSummary>()?;
    m.add_class::<PyWorkloadComparison>()?;
    m.add_class::<PyPrefixCacheSimulator>()?;
    m.add_function(wrap_pyfunction!(lint_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(compare_workloads, m)?)?;
    m.add_function(wrap_pyfunction!(rank_replicas_hrw, m)?)?;
    budget_slice::register_phase3(m)?;
    compile_mcp::register_phase4(m)?;
    exec_router::register_phase5(m)?;
    tokenizer_io::register_phase6(m)?;
    Ok(())
}
