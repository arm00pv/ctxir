use thiserror::Error;

/// Errors returned while constructing or validating a [`crate::ContextFrame`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CtxError {
    #[error("block id must not be empty")]
    EmptyBlockId,

    #[error("tool name must not be empty")]
    EmptyToolName,

    #[error("duplicate block id `{0}` in context frame")]
    DuplicateBlockId(String),

    #[error("duplicate tool name `{0}` within tool set")]
    DuplicateToolName(String),

    #[error("invalid JSON schema or payload: {0}")]
    InvalidJson(String),
}
