use ctxir_core::{
    block_tokenizable_text, BpeTokenizer as CoreBpeTokenizer,
    TokenCountReport as CoreTokenCountReport, TokenCounter,
    TokenizerProfile as CoreTokenizerProfile,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};

use crate::{map_err, PyContextFrame};

pub(crate) fn parse_tokenizer_profile(obj: &Bound<'_, PyAny>) -> PyResult<CoreTokenizerProfile> {
    if let Ok(p) = obj.extract::<PyTokenizerProfile>() {
        return Ok(p.inner);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return match s.to_str()? {
            "bytes_div4" => Ok(CoreTokenizerProfile::BytesDiv4),
            "openai_cl100k" => Ok(CoreTokenizerProfile::OpenAiCl100k),
            "anthropic_claude" => Ok(CoreTokenizerProfile::AnthropicClaude),
            "gemini_sentencepiece" => Ok(CoreTokenizerProfile::GeminiSentencePiece),
            "llama3_bpe" => Ok(CoreTokenizerProfile::Llama3Bpe),
            other => Err(PyValueError::new_err(format!(
                "invalid tokenizer profile `{other}`; expected bytes_div4, openai_cl100k, anthropic_claude, gemini_sentencepiece, or llama3_bpe"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "profile must be a TokenizerProfile or profile name string",
    ))
}

#[pyclass(name = "TokenizerProfile", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyTokenizerProfile {
    pub(crate) inner: CoreTokenizerProfile,
}

#[pymethods]
impl PyTokenizerProfile {
    #[staticmethod]
    fn bytes_div4() -> Self {
        Self {
            inner: CoreTokenizerProfile::BytesDiv4,
        }
    }

    #[staticmethod]
    fn openai_cl100k() -> Self {
        Self {
            inner: CoreTokenizerProfile::OpenAiCl100k,
        }
    }

    #[staticmethod]
    fn anthropic_claude() -> Self {
        Self {
            inner: CoreTokenizerProfile::AnthropicClaude,
        }
    }

    #[staticmethod]
    fn gemini_sentencepiece() -> Self {
        Self {
            inner: CoreTokenizerProfile::GeminiSentencePiece,
        }
    }

    #[staticmethod]
    fn llama3_bpe() -> Self {
        Self {
            inner: CoreTokenizerProfile::Llama3Bpe,
        }
    }

    #[staticmethod]
    #[pyo3(signature = (chars_per_token=4.0, per_block_overhead=4))]
    fn custom(chars_per_token: f64, per_block_overhead: usize) -> PyResult<Self> {
        if !chars_per_token.is_finite() || chars_per_token <= 0.0 {
            return Err(PyValueError::new_err(
                "chars_per_token must be a positive finite number",
            ));
        }
        Ok(Self {
            inner: CoreTokenizerProfile::Custom {
                chars_per_token,
                per_block_overhead,
            },
        })
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.inner.as_str()
    }

    fn count_text(&self, text: &str) -> usize {
        self.inner.count_text(text)
    }

    fn __repr__(&self) -> String {
        format!("TokenizerProfile(name={:?})", self.inner.as_str())
    }
}

#[pyclass(name = "TokenCountReport", frozen)]
#[derive(Clone)]
pub struct PyTokenCountReport {
    pub(crate) inner: CoreTokenCountReport,
}

#[pymethods]
impl PyTokenCountReport {
    #[getter]
    fn profile(&self) -> &str {
        &self.inner.profile
    }

    #[getter]
    fn total_tokens(&self) -> usize {
        self.inner.total_tokens
    }

    #[getter]
    fn block_tokens(&self) -> Vec<(String, usize)> {
        self.inner.block_tokens.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "TokenCountReport(profile={:?}, total_tokens={}, blocks={})",
            self.inner.profile,
            self.inner.total_tokens,
            self.inner.block_tokens.len()
        )
    }
}

#[pyclass(name = "BpeTokenizer", frozen)]
#[derive(Clone)]
pub struct PyBpeTokenizer {
    pub(crate) inner: CoreBpeTokenizer,
}

#[pymethods]
impl PyBpeTokenizer {
    #[staticmethod]
    #[pyo3(signature = (name, contents, per_block_overhead=4))]
    fn from_tiktoken_str(
        name: String,
        contents: &str,
        per_block_overhead: usize,
    ) -> PyResult<Self> {
        let inner = CoreBpeTokenizer::from_tiktoken_str(name, contents)
            .map_err(map_err)?
            .with_per_block_overhead(per_block_overhead);
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (name, path, per_block_overhead=4))]
    fn from_tiktoken_file(
        name: String,
        path: &str,
        per_block_overhead: usize,
    ) -> PyResult<Self> {
        let inner = CoreBpeTokenizer::from_tiktoken_file(name, path)
            .map_err(map_err)?
            .with_per_block_overhead(per_block_overhead);
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (name, ranks, per_block_overhead=4))]
    fn from_ranks(
        name: String,
        ranks: &Bound<'_, PyAny>,
        per_block_overhead: usize,
    ) -> PyResult<Self> {
        let mut parsed: Vec<(Vec<u8>, u32)> = Vec::new();
        if let Ok(dict) = ranks.cast::<PyDict>() {
            parsed.reserve(dict.len());
            for (k, v) in dict.iter() {
                let bytes: Vec<u8> = k.extract().map_err(|_| {
                    PyValueError::new_err("BPE rank keys must be bytes")
                })?;
                let rank: u32 = v.extract().map_err(|_| {
                    PyValueError::new_err("BPE rank values must be non-negative 32-bit integers")
                })?;
                parsed.push((bytes, rank));
            }
        } else {
            parsed = ranks.extract::<Vec<(Vec<u8>, u32)>>().map_err(|_| {
                PyValueError::new_err(
                    "ranks must be a dict[bytes, int] or sequence of (bytes, int) pairs",
                )
            })?;
        }
        let inner = CoreBpeTokenizer::from_ranks(name, parsed)
            .map_err(map_err)?
            .with_per_block_overhead(per_block_overhead);
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn per_block_overhead(&self) -> usize {
        self.inner.per_block_overhead()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    fn decode<'py>(&self, py: Python<'py>, tokens: Vec<u32>) -> Bound<'py, PyBytes> {
        let raw = self.inner.decode(&tokens);
        PyBytes::new(py, &raw)
    }

    fn decode_utf8(&self, tokens: Vec<u32>) -> String {
        self.inner.decode_utf8_lossy(&tokens)
    }

    fn count_text(&self, text: &str) -> usize {
        self.inner.count_text(text)
    }

    fn count_frame(&self, frame: &PyContextFrame) -> PyTokenCountReport {
        PyTokenCountReport {
            inner: self.inner.count_frame_report(&frame.inner),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "BpeTokenizer(name={:?}, vocab_size={})",
            self.inner.name(),
            self.inner.vocab_size()
        )
    }
}

pub(crate) fn count_tokens_py(
    frame: &PyContextFrame,
    profile: Option<&Bound<'_, PyAny>>,
    counter: Option<&Bound<'_, PyAny>>,
    per_block_overhead: usize,
) -> PyResult<PyTokenCountReport> {
    if let Some(obj) = counter {
        if let Ok(bpe) = obj.extract::<PyRef<'_, PyBpeTokenizer>>() {
            return Ok(PyTokenCountReport {
                inner: bpe.inner.count_frame_report(&frame.inner),
            });
        }
    }
    if let Some(obj) = profile {
        if let Ok(bpe) = obj.extract::<PyRef<'_, PyBpeTokenizer>>() {
            return Ok(PyTokenCountReport {
                inner: bpe.inner.count_frame_report(&frame.inner),
            });
        }
    }
    if let Some(callable) = counter {
        if !callable.is_callable() {
            return Err(PyValueError::new_err("counter must be callable"));
        }
        let mut block_tokens = Vec::new();
        let mut total_tokens = 0usize;
        for block in frame.inner.ordered_blocks() {
            let text = block_tokenizable_text(block);
            let n = if text.is_empty() {
                0
            } else {
                let res = callable.call1((text,))?;
                let raw_count = if let Ok(v) = res.extract::<usize>() {
                    v
                } else if let Ok(len) = res.len() {
                    len
                } else {
                    return Err(PyValueError::new_err(
                        "counter callable must return an int token count or a sequence of token IDs",
                    ));
                };
                raw_count + per_block_overhead
            };
            total_tokens += n;
            block_tokens.push((block.id.clone(), n));
        }
        return Ok(PyTokenCountReport {
            inner: CoreTokenCountReport {
                profile: "callable".to_owned(),
                total_tokens,
                block_tokens,
            },
        });
    }

    let prof = match profile {
        Some(obj) => parse_tokenizer_profile(obj)?,
        None => CoreTokenizerProfile::OpenAiCl100k,
    };
    Ok(PyTokenCountReport {
        inner: frame.inner.count_tokens(&prof),
    })
}

pub fn register_phase6(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTokenizerProfile>()?;
    m.add_class::<PyTokenCountReport>()?;
    m.add_class::<PyBpeTokenizer>()?;
    Ok(())
}
