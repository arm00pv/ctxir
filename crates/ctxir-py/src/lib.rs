use ctxir_core::{
    ContextFrame as CoreContextFrame, CtxError, Divergence as CoreDivergence, MemoryOrdering,
    PrefixEntry as CorePrefixEntry, PrefixMatch as CorePrefixMatch, Provenance as CoreProvenance,
    Role, Stratum, ToolDef as CoreToolDef,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::{Map, Number, Value};

fn map_err(err: CtxError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn parse_stratum(s: &str) -> PyResult<Stratum> {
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

fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.downcast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if let Ok(i) = obj.downcast::<PyInt>() {
        if let Ok(v) = i.extract::<i64>() {
            return Ok(Value::Number(Number::from(v)));
        }
        if let Ok(v) = i.extract::<u64>() {
            return Ok(Value::Number(Number::from(v)));
        }
        return Err(PyValueError::new_err("integer out of JSON 64-bit range"));
    }
    if let Ok(f) = obj.downcast::<PyFloat>() {
        let v = f.value();
        let num = Number::from_f64(v)
            .ok_or_else(|| PyValueError::new_err("non-finite float is not valid JSON"))?;
        return Ok(Value::Number(num));
    }
    if let Ok(s) = obj.downcast::<PyString>() {
        return Ok(Value::String(s.to_str()?.to_owned()));
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let mut items = Vec::with_capacity(list.len());
        for item in list.iter() {
            items.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(items));
    }
    if let Ok(tuple) = obj.downcast::<PyTuple>() {
        let mut items = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            items.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(items));
    }
    if let Ok(dict) = obj.downcast::<PyDict>() {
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

#[pyclass(name = "ToolDef", frozen)]
#[derive(Clone)]
pub struct PyToolDef {
    inner: CoreToolDef,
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
                if let Ok(s) = obj.downcast::<PyString>() {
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

#[pyclass(name = "Provenance", frozen)]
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
    inner: CoreContextFrame,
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyToolDef>()?;
    m.add_class::<PyProvenance>()?;
    m.add_class::<PyPrefixEntry>()?;
    m.add_class::<PyDivergence>()?;
    m.add_class::<PyPrefixMatch>()?;
    m.add_class::<PyContextFrame>()?;
    Ok(())
}
