use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::canonical::{estimate_tokens, normalize_text, to_canonical_json_string};
use crate::error::CtxError;

/// Cache-stability stratum for a [`ContextBlock`].
///
/// Strata are strictly ordered from most-immutable (`PinnedPrefix`) to most-volatile
/// (`Ephemeral`). Emitting blocks in ascending stratum order guarantees that volatile
/// per-request metadata can never sit ahead of cacheable prefixes and bust GPU KV caches.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stratum {
    /// Fleet-wide or tenant-wide immutable instructions, policies, and static specs.
    PinnedPrefix = 0,
    /// Tool and MCP definitions (deterministically sorted by tool name + schema keys).
    ToolSet = 1,
    /// Shared RAG chunks or provenance-tracked memory slices.
    MemorySlice = 2,
    /// Append-only conversation history and tool call results.
    Turn = 3,
    /// Volatile per-request data (timestamps, request IDs, live cursor). Always emitted last.
    Ephemeral = 4,
}

impl Stratum {
    pub fn as_str(self) -> &'static str {
        match self {
            Stratum::PinnedPrefix => "pinned_prefix",
            Stratum::ToolSet => "tool_set",
            Stratum::MemorySlice => "memory_slice",
            Stratum::Turn => "turn",
            Stratum::Ephemeral => "ephemeral",
        }
    }
}

/// Conversation role for a [`Stratum::Turn`] block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// Canonical tool / MCP schema definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

impl ToolDef {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Result<Self, CtxError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(CtxError::EmptyToolName);
        }
        Ok(Self {
            name,
            description: normalize_text(&description.into()),
            input_schema,
        })
    }

    pub(crate) fn canonical_value(&self) -> Value {
        json!({
            "name": self.name,
            "description": normalize_text(&self.description),
            "input_schema": self.input_schema,
        })
    }
}

/// Optional provenance metadata attached to a [`Stratum::MemorySlice`] block.
///
/// Provides forward-compatible hooks for provenance verification, TTL expiration,
/// and tenant/ACL-scoped shared memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    pub source_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

impl Provenance {
    pub fn new(source_id: impl Into<String>) -> Self {
        Self {
            source_id: source_id.into(),
            version: None,
            ttl_secs: None,
            scope: None,
        }
    }

    pub fn with_version(mut self, version: impl Into<String>) -> Self {
        self.version = Some(version.into());
        self
    }

    pub fn with_ttl_secs(mut self, ttl_secs: u64) -> Self {
        self.ttl_secs = Some(ttl_secs);
        self
    }

    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = Some(scope.into());
        self
    }
}

/// Media modality for a multimodal [`BlockPayload::Media`] context block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Image,
    Audio,
}

impl MediaKind {
    pub fn as_str(self) -> &'static str {
        match self {
            MediaKind::Image => "image",
            MediaKind::Audio => "audio",
        }
    }
}

/// Typed payload stored inside a [`ContextBlock`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BlockPayload {
    Text {
        text: String,
    },
    Tools {
        tools: Vec<ToolDef>,
    },
    Memory {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provenance: Option<Provenance>,
    },
    Message {
        role: Role,
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Content-addressed multimodal reference (image/audio) for omni/vision models.
    Media {
        media_kind: MediaKind,
        mime_type: String,
        /// URL or `data:<mime>;base64,...` URI passed to provider compilers.
        uri: String,
        /// Deterministic BLAKE3 digest of `uri` (or raw bytes) used for prefix hashing.
        content_digest: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        caption: Option<String>,
        /// Approximate provider token footprint (e.g. ~258-765 tokens for an image).
        estimated_tokens: usize,
    },
}

/// An immutable, typed unit of context assigned to a specific [`Stratum`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextBlock {
    pub id: String,
    pub stratum: Stratum,
    pub payload: BlockPayload,
    pub cache_breakpoint: bool,
}

impl ContextBlock {
    pub fn pinned_prefix(id: impl Into<String>, text: impl Into<String>) -> Result<Self, CtxError> {
        let id = validate_id(id)?;
        Ok(Self {
            id,
            stratum: Stratum::PinnedPrefix,
            payload: BlockPayload::Text {
                text: normalize_text(&text.into()),
            },
            cache_breakpoint: true,
        })
    }

    pub fn tool_set(id: impl Into<String>, mut tools: Vec<ToolDef>) -> Result<Self, CtxError> {
        let id = validate_id(id)?;
        let mut seen = HashSet::with_capacity(tools.len());
        for tool in &tools {
            if tool.name.trim().is_empty() {
                return Err(CtxError::EmptyToolName);
            }
            if !seen.insert(tool.name.clone()) {
                return Err(CtxError::DuplicateToolName(tool.name.clone()));
            }
        }
        // Sort tools deterministically by name so shuffled MCP/tool lists never bust KV caches.
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Self {
            id,
            stratum: Stratum::ToolSet,
            payload: BlockPayload::Tools { tools },
            cache_breakpoint: true,
        })
    }

    pub fn memory_slice(
        id: impl Into<String>,
        content: impl Into<String>,
        provenance: Option<Provenance>,
    ) -> Result<Self, CtxError> {
        let id = validate_id(id)?;
        Ok(Self {
            id,
            stratum: Stratum::MemorySlice,
            payload: BlockPayload::Memory {
                content: normalize_text(&content.into()),
                provenance,
            },
            cache_breakpoint: false,
        })
    }

    pub fn turn(
        id: impl Into<String>,
        role: Role,
        content: impl Into<String>,
        tool_call_id: Option<String>,
        name: Option<String>,
    ) -> Result<Self, CtxError> {
        let id = validate_id(id)?;
        Ok(Self {
            id,
            stratum: Stratum::Turn,
            payload: BlockPayload::Message {
                role,
                content: normalize_text(&content.into()),
                tool_call_id,
                name,
            },
            cache_breakpoint: false,
        })
    }

    pub fn ephemeral(id: impl Into<String>, text: impl Into<String>) -> Result<Self, CtxError> {
        let id = validate_id(id)?;
        Ok(Self {
            id,
            stratum: Stratum::Ephemeral,
            payload: BlockPayload::Text {
                text: normalize_text(&text.into()),
            },
            cache_breakpoint: false,
        })
    }

    /// Construct a content-hashed multimodal block placed in `Stratum::MemorySlice` (reusable
    /// across turns) or `Stratum::Turn`.
    pub fn media(
        id: impl Into<String>,
        stratum: Stratum,
        media_kind: MediaKind,
        mime_type: impl Into<String>,
        uri: impl Into<String>,
        caption: Option<String>,
        estimated_tokens: Option<usize>,
    ) -> Result<Self, CtxError> {
        let id = validate_id(id)?;
        let mime_type = mime_type.into();
        let uri = uri.into();
        if mime_type.trim().is_empty() || uri.trim().is_empty() {
            return Err(CtxError::InvalidPolicy(
                "media mime_type and uri must not be empty".to_owned(),
            ));
        }
        let content_digest = blake3::hash(uri.as_bytes()).to_hex().to_string();
        let est = estimated_tokens.unwrap_or(match media_kind {
            MediaKind::Image => 512,
            MediaKind::Audio => 256,
        });
        Ok(Self {
            id,
            stratum,
            payload: BlockPayload::Media {
                media_kind,
                mime_type,
                uri,
                content_digest,
                caption: caption.map(|c| normalize_text(&c)),
                estimated_tokens: est,
            },
            cache_breakpoint: stratum == Stratum::MemorySlice,
        })
    }

    pub fn with_cache_breakpoint(mut self, enabled: bool) -> Self {
        self.cache_breakpoint = enabled;
        self
    }

    /// Canonical JSON representation of this block, independent of insertion order of
    /// nested JSON schema keys or tool definitions.
    pub fn canonical_json(&self) -> String {
        let payload_val = match &self.payload {
            BlockPayload::Text { text } => json!({
                "kind": "text",
                "text": normalize_text(text),
            }),
            BlockPayload::Tools { tools } => {
                let mut sorted: Vec<&ToolDef> = tools.iter().collect();
                sorted.sort_by(|a, b| a.name.cmp(&b.name));
                let list: Vec<Value> = sorted.into_iter().map(ToolDef::canonical_value).collect();
                json!({
                    "kind": "tools",
                    "tools": list,
                })
            }
            BlockPayload::Memory {
                content,
                provenance,
            } => {
                // Provenance metadata is included canonically only for fields that affect
                // semantic identity (source_id, version, scope), excluding mutable TTLs.
                let prov = provenance.as_ref().map(|p| {
                    json!({
                        "source_id": p.source_id,
                        "version": p.version,
                        "scope": p.scope,
                    })
                });
                json!({
                    "kind": "memory",
                    "content": normalize_text(content),
                    "provenance": prov,
                })
            }
            BlockPayload::Message {
                role,
                content,
                tool_call_id,
                name,
            } => json!({
                "kind": "message",
                "role": role.as_str(),
                "content": normalize_text(content),
                "tool_call_id": tool_call_id,
                "name": name,
            }),
            BlockPayload::Media {
                media_kind,
                mime_type,
                content_digest,
                caption,
                ..
            } => json!({
                "kind": "media",
                "media_kind": media_kind.as_str(),
                "mime_type": mime_type,
                "content_digest": content_digest,
                "caption": caption.as_deref().map(normalize_text),
            }),
        };

        let envelope = json!({
            "id": self.id,
            "stratum": self.stratum.as_str(),
            "payload": payload_val,
        });
        to_canonical_json_string(&envelope)
    }

    /// Deterministic BLAKE3 content hash (hex) of this block's canonical representation.
    pub fn content_hash(&self) -> String {
        let canonical = self.canonical_json();
        blake3::hash(canonical.as_bytes()).to_hex().to_string()
    }

    /// Byte length of the block's canonical representation.
    pub fn byte_len(&self) -> usize {
        self.canonical_json().len()
    }

    /// Estimated token length of this block.
    pub fn estimated_tokens(&self) -> usize {
        match &self.payload {
            BlockPayload::Media {
                estimated_tokens, ..
            } => *estimated_tokens,
            _ => estimate_tokens(self.byte_len()),
        }
    }
}

fn validate_id(id: impl Into<String>) -> Result<String, CtxError> {
    let id = id.into();
    if id.trim().is_empty() {
        return Err(CtxError::EmptyBlockId);
    }
    Ok(id)
}
