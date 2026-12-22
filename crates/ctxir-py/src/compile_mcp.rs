use std::collections::HashMap;

use ctxir_core::{
    compile_frame as core_compile_frame, export_mcp_tools as core_export_mcp_tools,
    parse_mcp_tools as core_parse_mcp_tools, CompileOptions as CoreCompileOptions,
    CompiledRequest as CoreCompiledRequest, McpImportOptions as CoreMcpImportOptions, Provider,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use serde_json::Value;

use crate::{map_err, py_to_json, PyContextFrame, PyToolDef};

pub(crate) fn parse_provider(s: &str) -> PyResult<Provider> {
    match s {
        "openai" => Ok(Provider::OpenAi),
        "openai_responses" => Ok(Provider::OpenAiResponses),
        "anthropic" => Ok(Provider::Anthropic),
        "gemini" => Ok(Provider::Gemini),
        "bedrock_converse" => Ok(Provider::BedrockConverse),
        "vllm" => Ok(Provider::Vllm),
        other => Err(PyValueError::new_err(format!(
            "invalid provider `{other}`; expected one of openai, openai_responses, anthropic, gemini, bedrock_converse, vllm"
        ))),
    }
}

pub(crate) fn json_to_py(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Err(PyValueError::new_err("unsupported JSON number"))
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

pub(crate) fn py_payload_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if let Ok(s) = obj.cast::<PyString>() {
        serde_json::from_str::<Value>(s.to_str()?)
            .map_err(|e| PyValueError::new_err(format!("invalid JSON string: {e}")))
    } else {
        py_to_json(obj)
    }
}

pub(crate) fn extract_compile_options(obj: &Bound<'_, PyAny>) -> PyResult<CoreCompileOptions> {
    if let Ok(opts) = obj.extract::<PyCompileOptions>() {
        return Ok(opts.inner);
    }
    if let Ok(model) = obj.cast::<PyString>() {
        let m = model.to_str()?;
        if m.trim().is_empty() {
            return Err(PyValueError::new_err("model must not be empty"));
        }
        return Ok(CoreCompileOptions::new(m));
    }
    Err(PyValueError::new_err(
        "options must be a CompileOptions instance or a model name string",
    ))
}

#[pyclass(name = "McpImportOptions", frozen)]
#[derive(Clone)]
pub struct PyMcpImportOptions {
    pub(crate) inner: CoreMcpImportOptions,
}

#[pymethods]
impl PyMcpImportOptions {
    #[new]
    #[pyo3(signature = (server_prefix=None, deduplicate=false))]
    fn new(server_prefix: Option<String>, deduplicate: bool) -> Self {
        Self {
            inner: CoreMcpImportOptions {
                server_prefix,
                deduplicate,
            },
        }
    }

    #[getter]
    fn server_prefix(&self) -> Option<&str> {
        self.inner.server_prefix.as_deref()
    }

    #[getter]
    fn deduplicate(&self) -> bool {
        self.inner.deduplicate
    }

    fn __repr__(&self) -> String {
        format!(
            "McpImportOptions(server_prefix={:?}, deduplicate={})",
            self.inner.server_prefix, self.inner.deduplicate
        )
    }
}

#[pyclass(name = "CompileOptions", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyCompileOptions {
    pub(crate) inner: CoreCompileOptions,
}

#[pymethods]
impl PyCompileOptions {
    #[new]
    #[pyo3(signature = (
        model,
        max_tokens=None,
        temperature=None,
        prompt_cache_key=None,
        auto_cache_key=true,
        max_anthropic_breakpoints=4,
        anthropic_cache_ttl=None,
        include_memory_provenance_header=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: String,
        max_tokens: Option<usize>,
        temperature: Option<f64>,
        prompt_cache_key: Option<String>,
        auto_cache_key: bool,
        max_anthropic_breakpoints: usize,
        anthropic_cache_ttl: Option<String>,
        include_memory_provenance_header: bool,
    ) -> PyResult<Self> {
        if model.trim().is_empty() {
            return Err(PyValueError::new_err("model must not be empty"));
        }
        if temperature.is_some_and(|t| !t.is_finite() || t < 0.0) {
            return Err(PyValueError::new_err(
                "temperature must be a non-negative finite number",
            ));
        }
        Ok(Self {
            inner: CoreCompileOptions {
                model,
                max_tokens,
                temperature,
                prompt_cache_key,
                auto_cache_key,
                max_anthropic_breakpoints,
                anthropic_cache_ttl,
                include_memory_provenance_header,
            },
        })
    }

    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }

    #[getter]
    fn max_tokens(&self) -> Option<usize> {
        self.inner.max_tokens
    }

    #[getter]
    fn temperature(&self) -> Option<f64> {
        self.inner.temperature
    }

    #[getter]
    fn prompt_cache_key(&self) -> Option<&str> {
        self.inner.prompt_cache_key.as_deref()
    }

    #[getter]
    fn auto_cache_key(&self) -> bool {
        self.inner.auto_cache_key
    }

    #[getter]
    fn max_anthropic_breakpoints(&self) -> usize {
        self.inner.max_anthropic_breakpoints
    }

    #[getter]
    fn anthropic_cache_ttl(&self) -> Option<&str> {
        self.inner.anthropic_cache_ttl.as_deref()
    }

    #[getter]
    fn include_memory_provenance_header(&self) -> bool {
        self.inner.include_memory_provenance_header
    }

    fn __repr__(&self) -> String {
        format!(
            "CompileOptions(model={:?}, max_tokens={:?}, auto_cache_key={})",
            self.inner.model, self.inner.max_tokens, self.inner.auto_cache_key
        )
    }
}

#[pyclass(name = "CompiledRequest", frozen)]
#[derive(Clone)]
pub struct PyCompiledRequest {
    pub(crate) inner: CoreCompiledRequest,
}

#[pymethods]
impl PyCompiledRequest {
    #[getter]
    fn provider(&self) -> &'static str {
        self.inner.provider.as_str()
    }

    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }

    #[getter]
    fn payload(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        json_to_py(py, &self.inner.payload)
    }

    fn payload_json(&self) -> String {
        self.inner.payload_json()
    }

    #[getter]
    fn headers(&self) -> HashMap<String, String> {
        self.inner
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    #[getter]
    fn stable_prefix_hash(&self) -> Option<&str> {
        self.inner.stable_prefix_hash.as_deref()
    }

    #[getter]
    fn root_prefix_hash(&self) -> Option<&str> {
        self.inner.root_prefix_hash.as_deref()
    }

    #[getter]
    fn cache_breakpoints_placed(&self) -> usize {
        self.inner.cache_breakpoints_placed
    }

    #[getter]
    fn estimated_tokens(&self) -> usize {
        self.inner.estimated_tokens
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "CompiledRequest(provider={:?}, model={:?}, est_tokens={}, breakpoints={})",
            self.inner.provider.as_str(),
            self.inner.model,
            self.inner.estimated_tokens,
            self.inner.cache_breakpoints_placed
        )
    }
}

#[pyfunction]
#[pyo3(signature = (payload, options=None))]
pub fn parse_mcp_tools(
    payload: &Bound<'_, PyAny>,
    options: Option<&PyMcpImportOptions>,
) -> PyResult<Vec<PyToolDef>> {
    let val = py_payload_to_json(payload)?;
    let opts = options.map(|o| o.inner.clone()).unwrap_or_default();
    let tools = core_parse_mcp_tools(&val, &opts).map_err(map_err)?;
    Ok(tools.into_iter().map(|inner| PyToolDef { inner }).collect())
}

#[pyfunction]
pub fn export_mcp_tools(py: Python<'_>, tools: Vec<PyToolDef>) -> PyResult<Py<PyAny>> {
    let core_tools: Vec<_> = tools.into_iter().map(|t| t.inner).collect();
    let val = core_export_mcp_tools(&core_tools);
    json_to_py(py, &val)
}

#[pyfunction]
pub fn compile_frame(
    frame: &PyContextFrame,
    provider: &str,
    options: &Bound<'_, PyAny>,
) -> PyResult<PyCompiledRequest> {
    let prov = parse_provider(provider)?;
    let opts = extract_compile_options(options)?;
    Ok(PyCompiledRequest {
        inner: core_compile_frame(&frame.inner, prov, &opts),
    })
}

pub fn register_phase4(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMcpImportOptions>()?;
    m.add_class::<PyCompileOptions>()?;
    m.add_class::<PyCompiledRequest>()?;
    m.add_function(wrap_pyfunction!(parse_mcp_tools, m)?)?;
    m.add_function(wrap_pyfunction!(export_mcp_tools, m)?)?;
    m.add_function(wrap_pyfunction!(compile_frame, m)?)?;
    Ok(())
}
