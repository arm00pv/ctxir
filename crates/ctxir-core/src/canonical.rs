use serde_json::Value;

/// Normalize line endings to Unix `\n` so cross-platform prompts never bust KV caches.
pub fn normalize_text(input: &str) -> String {
    if !input.contains('\r') {
        return input.to_owned();
    }
    input.replace("\r\n", "\n").replace('\r', "\n")
}

/// Produce a deterministic canonical JSON string with recursively sorted object keys.
///
/// This explicitly sorts object keys regardless of whether `serde_json/preserve_order`
/// is enabled anywhere in the dependency graph.
pub fn to_canonical_json_string(value: &Value) -> String {
    let mut out = String::new();
    write_canonical_json(value, &mut out);
    out
}

fn write_canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            // serde_json::to_string on &str is deterministic and properly escaped.
            let normalized = normalize_text(s);
            out.push_str(&serde_json::to_string(&normalized).expect("string JSON escaping cannot fail"));
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(a, _)| *a);
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).expect("key JSON escaping cannot fail"));
                out.push(':');
                write_canonical_json(v, out);
            }
            out.push('}');
        }
    }
}

/// Fast deterministic token count heuristic (~4 UTF-8 bytes per token).
///
/// Phase 3 will allow plugging in exact model tokenizers (tiktoken, SentencePiece, etc.),
/// while keeping this zero-overhead estimator as the default for prefix-ratio calculations.
pub fn estimate_tokens(byte_len: usize) -> usize {
    if byte_len == 0 {
        0
    } else {
        byte_len.div_ceil(4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_json_sorts_nested_keys() {
        let a = json!({
            "z": 1,
            "a": { "d": true, "b": "hello\r\nworld" },
            "m": [ { "y": 2, "x": 1 } ]
        });
        let b = json!({
            "m": [ { "x": 1, "y": 2 } ],
            "a": { "b": "hello\nworld", "d": true },
            "z": 1
        });
        assert_eq!(to_canonical_json_string(&a), to_canonical_json_string(&b));
        assert_eq!(
            to_canonical_json_string(&a),
            r#"{"a":{"b":"hello\nworld","d":true},"m":[{"x":1,"y":2}],"z":1}"#
        );
    }

    #[test]
    fn normalize_text_handles_crlf_and_cr() {
        assert_eq!(normalize_text("a\r\nb\rc\n"), "a\nb\nc\n");
    }
}
