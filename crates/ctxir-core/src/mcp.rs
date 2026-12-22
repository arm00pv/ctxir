use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::block::ToolDef;
use crate::canonical::normalize_text;
use crate::error::CtxError;

/// Options controlling how MCP (`Model Context Protocol`) `tools/list` payloads are normalized
/// into deterministic [`ToolDef`]s.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct McpImportOptions {
    /// Optional server namespace prefix (e.g. `"k8s__"` -> `"k8s__kubectl_get"`) to prevent
    /// name collisions when combining multiple MCP servers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_prefix: Option<String>,
    /// When `true`, duplicate tool names are deduplicated (first-seen wins) instead of returning
    /// [`CtxError::DuplicateToolName`]. Defaults to `false`.
    pub deduplicate: bool,
}

impl McpImportOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_server_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.server_prefix = Some(prefix.into());
        self
    }

    pub fn with_deduplicate(mut self, deduplicate: bool) -> Self {
        self.deduplicate = deduplicate;
        self
    }
}

/// Parse an MCP `tools/list` JSON value into deterministically sorted, canonical [`ToolDef`]s.
///
/// Accepts three standard MCP JSON shapes:
/// 1. Full JSON-RPC 2.0 response: `{"jsonrpc": "2.0", "id": 1, "result": {"tools": [...]}}`
/// 2. Result envelope: `{"tools": [...]}`
/// 3. Bare array of MCP tool objects: `[{"name": ..., "description": ..., "inputSchema": ...}]`
pub fn parse_mcp_tools(
    payload: &Value,
    options: &McpImportOptions,
) -> Result<Vec<ToolDef>, CtxError> {
    let raw_tools = extract_tool_array(payload)?;
    let mut tools = Vec::with_capacity(raw_tools.len());
    let mut seen = HashSet::with_capacity(raw_tools.len());

    for (idx, item) in raw_tools.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            CtxError::InvalidJson(format!("MCP tool entry at index {idx} must be a JSON object"))
        })?;

        let raw_name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                CtxError::InvalidJson(format!(
                    "MCP tool entry at index {idx} is missing string field `name`"
                ))
            })?;
        if raw_name.trim().is_empty() {
            return Err(CtxError::EmptyToolName);
        }

        let name = match &options.server_prefix {
            Some(prefix) => format!("{prefix}{raw_name}"),
            None => raw_name.to_owned(),
        };

        if !seen.insert(name.clone()) {
            if options.deduplicate {
                continue;
            }
            return Err(CtxError::DuplicateToolName(name));
        }

        let description = obj
            .get("description")
            .and_then(Value::as_str)
            .map(normalize_text)
            .unwrap_or_default();

        // MCP spec uses camelCase `inputSchema`; also accept snake_case `input_schema`.
        let schema_raw = obj
            .get("inputSchema")
            .or_else(|| obj.get("input_schema"))
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));

        if !schema_raw.is_object() {
            return Err(CtxError::InvalidJson(format!(
                "MCP tool `{name}` inputSchema must be a JSON object"
            )));
        }

        let canonical_schema = canonicalize_json_value(&schema_raw);
        tools.push(ToolDef::new(name, description, canonical_schema)?);
    }

    // Always sort deterministically by tool name regardless of MCP server discovery order.
    tools.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(tools)
}

/// Parse an MCP `tools/list` JSON string into deterministically sorted [`ToolDef`]s.
pub fn parse_mcp_tools_json(
    json_str: &str,
    options: &McpImportOptions,
) -> Result<Vec<ToolDef>, CtxError> {
    let val: Value =
        serde_json::from_str(json_str).map_err(|e| CtxError::InvalidJson(e.to_string()))?;
    parse_mcp_tools(&val, options)
}

/// Export a slice of [`ToolDef`]s into a canonical MCP `{"tools": [...]}` JSON object.
pub fn export_mcp_tools(tools: &[ToolDef]) -> Value {
    let mut sorted: Vec<&ToolDef> = tools.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));

    let list: Vec<Value> = sorted
        .into_iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": normalize_text(&t.description),
                "inputSchema": canonicalize_json_value(&t.input_schema),
            })
        })
        .collect();

    json!({ "tools": list })
}

/// Recursively normalize strings (`\r\n` -> `\n`) and rebuild JSON objects in sorted key order.
pub(crate) fn canonicalize_json_value(value: &Value) -> Value {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
        Value::String(s) => Value::String(normalize_text(s)),
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json_value).collect()),
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(k, _)| *k);
            let mut out = Map::with_capacity(entries.len());
            for (k, v) in entries {
                out.insert(k.clone(), canonicalize_json_value(v));
            }
            Value::Object(out)
        }
    }
}

fn extract_tool_array(payload: &Value) -> Result<&Vec<Value>, CtxError> {
    if let Some(arr) = payload.as_array() {
        return Ok(arr);
    }
    if let Some(obj) = payload.as_object() {
        if let Some(tools) = obj.get("tools").and_then(Value::as_array) {
            return Ok(tools);
        }
        if let Some(tools) = obj
            .get("result")
            .and_then(Value::as_object)
            .and_then(|r| r.get("tools"))
            .and_then(Value::as_array)
        {
            return Ok(tools);
        }
    }
    Err(CtxError::InvalidJson(
        "expected MCP tools array, {\"tools\": [...]}, or JSON-RPC {\"result\": {\"tools\": [...]}}"
            .to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ContextFrame;

    #[test]
    fn mcp_jsonrpc_and_shuffled_tool_list_produce_identical_prefix_hashes() {
        let rpc_a = json!({
            "jsonrpc": "2.0",
            "id": 42,
            "result": {
                "tools": [
                    {
                        "name": "write_file",
                        "description": "Write file\r\n",
                        "inputSchema": {
                            "required": ["path", "content"],
                            "properties": {
                                "content": { "type": "string" },
                                "path": { "type": "string" }
                            },
                            "type": "object"
                        },
                        "annotations": { "readOnlyHint": false }
                    },
                    {
                        "name": "read_file",
                        "description": "Read file",
                        "inputSchema": {
                            "type": "object",
                            "properties": { "path": { "type": "string" } }
                        }
                    }
                ]
            }
        });

        let list_b = json!({
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read file",
                    "inputSchema": {
                        "properties": { "path": { "type": "string" } },
                        "type": "object"
                    }
                },
                {
                    "name": "write_file",
                    "description": "Write file\n",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["path", "content"]
                    }
                }
            ]
        });

        let opts = McpImportOptions::new().with_server_prefix("fs__");
        let tools_a = parse_mcp_tools(&rpc_a, &opts).unwrap();
        let tools_b = parse_mcp_tools(&list_b, &opts).unwrap();
        assert_eq!(tools_a[0].name, "fs__read_file");
        assert_eq!(tools_a[1].name, "fs__write_file");

        let frame_a = ContextFrame::new()
            .with_pinned_prefix("sys", "Base instructions")
            .unwrap()
            .with_tool_set("mcp", tools_a)
            .unwrap();
        let frame_b = ContextFrame::new()
            .with_pinned_prefix("sys", "Base instructions")
            .unwrap()
            .with_tool_set("mcp", tools_b)
            .unwrap();

        assert_eq!(frame_a.root_prefix_hash(), frame_b.root_prefix_hash());
    }

    #[test]
    fn mcp_import_rejects_duplicates_unless_deduplicate_enabled() {
        let dup = json!([
            {"name": "ping", "description": "first", "inputSchema": {"type": "object"}},
            {"name": "ping", "description": "second", "inputSchema": {"type": "object"}}
        ]);
        let err = parse_mcp_tools(&dup, &McpImportOptions::default()).unwrap_err();
        assert_eq!(err, CtxError::DuplicateToolName("ping".into()));

        let deduped =
            parse_mcp_tools(&dup, &McpImportOptions::new().with_deduplicate(true)).unwrap();
        assert_eq!(deduped.len(), 1);
        assert_eq!(deduped[0].description, "first");
    }
}
