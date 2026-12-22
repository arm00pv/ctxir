use serde::{Deserialize, Serialize};

use crate::block::{BlockPayload, ContextBlock};
use crate::context::ContextFrame;

/// Built-in deterministic tokenizer calibration profiles for more accurate token estimation
/// across prose, JSON tool schemas, code, and non-ASCII UTF-8 text without external BPE tables.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TokenizerProfile {
    /// Phase 1 baseline heuristic (`ceil(canonical_bytes / 4)`).
    #[default]
    BytesDiv4,
    /// Calibrated for OpenAI `cl100k_base` / `o200k_base` BPE tokenizers.
    OpenAiCl100k,
    /// Calibrated for Anthropic Claude BPE tokenizers.
    AnthropicClaude,
    /// Calibrated for Google Gemini SentencePiece tokenizers.
    GeminiSentencePiece,
    /// Calibrated for Llama 3 / Qwen 2.5+ BPE tokenizers.
    Llama3Bpe,
    /// Custom linear calibration (`ceil(text_weight / chars_per_token) + per_block_overhead`).
    Custom {
        chars_per_token: f64,
        per_block_overhead: usize,
    },
}

impl TokenizerProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            TokenizerProfile::BytesDiv4 => "bytes_div4",
            TokenizerProfile::OpenAiCl100k => "openai_cl100k",
            TokenizerProfile::AnthropicClaude => "anthropic_claude",
            TokenizerProfile::GeminiSentencePiece => "gemini_sentencepiece",
            TokenizerProfile::Llama3Bpe => "llama3_bpe",
            TokenizerProfile::Custom { .. } => "custom",
        }
    }
}

/// Pluggable token-counting interface for integrating exact model tokenizers
/// (e.g. `tiktoken`, HuggingFace `tokenizers`, `sentencepiece`) with [`ContextFrame`].
pub trait TokenCounter {
    /// Count tokens for an arbitrary UTF-8 string.
    fn count_text(&self, text: &str) -> usize;

    /// Per-block framing overhead (e.g., chat role delimiters). Defaults to `4`.
    fn per_block_overhead(&self) -> usize {
        4
    }

    /// Count tokens for a single [`ContextBlock`].
    fn count_block(&self, block: &ContextBlock) -> usize {
        let body = block_tokenizable_text(block);
        if body.is_empty() {
            0
        } else {
            self.count_text(&body) + self.per_block_overhead()
        }
    }

    /// Count total tokens across all ordered blocks in a [`ContextFrame`].
    fn count_frame(&self, frame: &ContextFrame) -> usize {
        frame
            .ordered_blocks()
            .into_iter()
            .map(|b| self.count_block(b))
            .sum()
    }
}

impl TokenCounter for TokenizerProfile {
    fn count_text(&self, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        match *self {
            TokenizerProfile::BytesDiv4 => text.len().div_ceil(4),
            TokenizerProfile::OpenAiCl100k => calibrated_bpe_estimate(text, 4.1, 0.85, 1.35),
            TokenizerProfile::AnthropicClaude => calibrated_bpe_estimate(text, 3.8, 0.90, 1.40),
            TokenizerProfile::GeminiSentencePiece => calibrated_bpe_estimate(text, 4.0, 0.95, 1.20),
            TokenizerProfile::Llama3Bpe => calibrated_bpe_estimate(text, 4.0, 0.88, 1.30),
            TokenizerProfile::Custom {
                chars_per_token, ..
            } => {
                let denom = chars_per_token.max(0.1);
                ((text.chars().count() as f64) / denom).ceil() as usize
            }
        }
    }

    fn per_block_overhead(&self) -> usize {
        match *self {
            TokenizerProfile::BytesDiv4 => 0,
            TokenizerProfile::OpenAiCl100k => 4,
            TokenizerProfile::AnthropicClaude => 5,
            TokenizerProfile::GeminiSentencePiece => 3,
            TokenizerProfile::Llama3Bpe => 4,
            TokenizerProfile::Custom {
                per_block_overhead, ..
            } => per_block_overhead,
        }
    }

    fn count_block(&self, block: &ContextBlock) -> usize {
        if matches!(self, TokenizerProfile::BytesDiv4) {
            return block.estimated_tokens();
        }
        let body = block_tokenizable_text(block);
        if body.is_empty() {
            0
        } else {
            self.count_text(&body) + self.per_block_overhead()
        }
    }
}

/// Extract the semantic text/JSON payload of a [`ContextBlock`] for token counting.
pub fn block_tokenizable_text(block: &ContextBlock) -> String {
    match &block.payload {
        BlockPayload::Text { text } => text.clone(),
        BlockPayload::Memory { content, .. } => content.clone(),
        BlockPayload::Message { content, name, .. } => match name {
            Some(n) => format!("{n}: {content}"),
            None => content.clone(),
        },
        BlockPayload::Tools { .. } => block.canonical_json(),
        BlockPayload::Media { caption, .. } => caption.clone().unwrap_or_default(),
    }
}

/// Breakdown of per-block and total token counts produced by a [`TokenCounter`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenCountReport {
    pub profile: String,
    pub total_tokens: usize,
    pub block_tokens: Vec<(String, usize)>,
}

/// Count tokens for every ordered block in `frame` using `profile`.
pub fn count_frame_tokens(frame: &ContextFrame, profile: &TokenizerProfile) -> TokenCountReport {
    let mut block_tokens = Vec::new();
    let mut total_tokens = 0usize;
    for block in frame.ordered_blocks() {
        let n = profile.count_block(block);
        total_tokens += n;
        block_tokens.push((block.id.clone(), n));
    }
    TokenCountReport {
        profile: profile.as_str().to_owned(),
        total_tokens,
        block_tokens,
    }
}

/// Character-class weighted BPE estimator:
/// - ASCII alphanumeric runs compress at ~`ascii_chars_per_tok`
/// - Punctuation / JSON brackets / operators tokenize denser (~`punct_weight` tokens each)
/// - Non-ASCII multibyte UTF-8 characters tokenize at ~`non_ascii_weight` tokens each
fn calibrated_bpe_estimate(
    text: &str,
    ascii_chars_per_tok: f64,
    punct_weight: f64,
    non_ascii_weight: f64,
) -> usize {
    let mut ascii_word_chars = 0usize;
    let mut punct_chars = 0usize;
    let mut whitespace_runs = 0usize;
    let mut non_ascii_chars = 0usize;
    let mut prev_ws = false;

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            ascii_word_chars += 1;
            prev_ws = false;
        } else if ch.is_ascii_whitespace() {
            if !prev_ws {
                whitespace_runs += 1;
                prev_ws = true;
            }
        } else if ch.is_ascii_punctuation() {
            punct_chars += 1;
            prev_ws = false;
        } else {
            non_ascii_chars += 1;
            prev_ws = false;
        }
    }

    let est = (ascii_word_chars as f64 / ascii_chars_per_tok)
        + (punct_chars as f64 * punct_weight * 0.55)
        + (whitespace_runs as f64 * 0.15)
        + (non_ascii_chars as f64 * non_ascii_weight);
    est.ceil().max(1.0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{Role, ToolDef};
    use serde_json::json;

    #[test]
    fn calibrated_profiles_distinguish_prose_json_and_non_ascii() {
        let prose = "The quick brown fox jumps over the lazy dog in the datacenter.";
        let json_heavy = r#"{"a":{"b":[{"c":1,"d":2,"e":3}],"f":true}}"#;
        let cjk = "前缀缓存命中率大幅提升系统吞吐量";

        let cl100k = TokenizerProfile::OpenAiCl100k;
        let claude = TokenizerProfile::AnthropicClaude;

        assert!(cl100k.count_text(prose) >= 10 && cl100k.count_text(prose) <= 20);
        assert!(cl100k.count_text(json_heavy) > cl100k.count_text(prose) / 2);
        assert!(cl100k.count_text(cjk) >= 16);
        assert!(claude.count_text(prose) >= cl100k.count_text(prose));
    }

    #[test]
    fn custom_token_counter_trait_integrates_with_context_frame() {
        struct WordCounter;
        impl TokenCounter for WordCounter {
            fn count_text(&self, text: &str) -> usize {
                text.split_whitespace().count()
            }
            fn per_block_overhead(&self) -> usize {
                0
            }
        }

        let frame = ContextFrame::new()
            .with_pinned_prefix("sys", "one two three")
            .unwrap()
            .with_tool_set(
                "tools",
                vec![ToolDef::new("ping", "ping host", json!({"type": "object"})).unwrap()],
            )
            .unwrap()
            .with_turn("u1", Role::User, "four five", None, None)
            .unwrap();

        let words = frame.count_tokens_with(&WordCounter);
        assert!(words >= 5);

        let rep = count_frame_tokens(&frame, &TokenizerProfile::OpenAiCl100k);
        assert_eq!(rep.profile, "openai_cl100k");
        assert_eq!(rep.block_tokens.len(), 3);
        assert_eq!(
            rep.total_tokens,
            rep.block_tokens.iter().map(|(_, n)| *n).sum::<usize>()
        );
    }
}
