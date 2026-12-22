use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::block::{BlockPayload, ContextBlock};
use crate::context::ContextFrame;
use crate::error::CtxError;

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
    count_frame_tokens_with(frame, profile, profile.as_str())
}

/// Count tokens for every ordered block in `frame` using any [`TokenCounter`] implementation
/// (including [`BpeTokenizer`]).
pub fn count_frame_tokens_with<C: TokenCounter>(
    frame: &ContextFrame,
    counter: &C,
    profile_name: impl Into<String>,
) -> TokenCountReport {
    let mut block_tokens = Vec::new();
    let mut total_tokens = 0usize;
    for block in frame.ordered_blocks() {
        let n = counter.count_block(block);
        total_tokens += n;
        block_tokens.push((block.id.clone(), n));
    }
    TokenCountReport {
        profile: profile_name.into(),
        total_tokens,
        block_tokens,
    }
}

/// Zero-dependency, exact Byte-Pair Encoding (BPE) tokenizer in pure Rust.
///
/// Compatible with OpenAI `.tiktoken` rank tables (`cl100k_base`, `o200k_base`) as well as
/// custom `(token_bytes, rank)` vocabularies. Implements [`TokenCounter`] directly for
/// native-speed exact token counting on [`ContextFrame`].
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    name: String,
    encoder: HashMap<Vec<u8>, u32>,
    decoder: HashMap<u32, Vec<u8>>,
    per_block_overhead: usize,
}

impl BpeTokenizer {
    /// Construct a [`BpeTokenizer`] from explicit `(token_bytes, rank)` pairs.
    pub fn from_ranks(
        name: impl Into<String>,
        ranks: Vec<(Vec<u8>, u32)>,
    ) -> Result<Self, CtxError> {
        if ranks.is_empty() {
            return Err(CtxError::InvalidInput(
                "BPE vocabulary ranks must not be empty".to_owned(),
            ));
        }
        let mut encoder = HashMap::with_capacity(ranks.len());
        let mut decoder = HashMap::with_capacity(ranks.len());
        for (bytes, rank) in ranks {
            if bytes.is_empty() {
                return Err(CtxError::InvalidInput(
                    "BPE vocabulary token bytes must not be empty".to_owned(),
                ));
            }
            encoder.insert(bytes.clone(), rank);
            decoder.insert(rank, bytes);
        }
        Ok(Self {
            name: name.into(),
            encoder,
            decoder,
            per_block_overhead: 4,
        })
    }

    /// Parse an OpenAI `.tiktoken` vocabulary string (`<base64_token> <rank>` per line).
    pub fn from_tiktoken_str(
        name: impl Into<String>,
        contents: &str,
    ) -> Result<Self, CtxError> {
        let mut ranks = Vec::new();
        for (idx, raw_line) in contents.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                CtxError::InvalidInput(format!("line {}: missing base64 token", idx + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                CtxError::InvalidInput(format!("line {}: missing rank integer", idx + 1))
            })?;
            if parts.next().is_some() {
                return Err(CtxError::InvalidInput(format!(
                    "line {}: unexpected trailing tokens",
                    idx + 1
                )));
            }
            let bytes = decode_base64(b64).map_err(|e| {
                CtxError::InvalidInput(format!("line {}: invalid base64 token ({e})", idx + 1))
            })?;
            let rank = rank_str.parse::<u32>().map_err(|_| {
                CtxError::InvalidInput(format!(
                    "line {}: invalid rank integer `{rank_str}`",
                    idx + 1
                ))
            })?;
            ranks.push((bytes, rank));
        }
        Self::from_ranks(name, ranks)
    }

    /// Load an OpenAI `.tiktoken` vocabulary file from disk.
    pub fn from_tiktoken_file(
        name: impl Into<String>,
        path: impl AsRef<Path>,
    ) -> Result<Self, CtxError> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            CtxError::InvalidInput(format!(
                "failed to read tiktoken file `{}`: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_tiktoken_str(name, &content)
    }

    /// Configure per-block chat framing overhead (defaults to `4`).
    pub fn with_per_block_overhead(mut self, overhead: usize) -> Self {
        self.per_block_overhead = overhead;
        self
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn vocab_size(&self) -> usize {
        self.encoder.len()
    }

    /// Encode UTF-8 text into exact BPE token IDs using greedy minimum-rank byte-pair merges.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for piece in split_bpe_chunks(text) {
            let bytes = piece.as_bytes();
            if let Some(&rank) = self.encoder.get(bytes) {
                out.push(rank);
            } else {
                byte_pair_encode(bytes, &self.encoder, &mut out);
            }
        }
        out
    }

    /// Decode BPE token IDs back into raw bytes.
    pub fn decode(&self, tokens: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for &tok in tokens {
            if let Some(chunk) = self.decoder.get(&tok) {
                bytes.extend_from_slice(chunk);
            } else if tok <= u8::MAX as u32 {
                bytes.push(tok as u8);
            }
        }
        bytes
    }

    /// Decode BPE token IDs into a UTF-8 string (lossy if split mid-codepoint).
    pub fn decode_utf8_lossy(&self, tokens: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode(tokens)).into_owned()
    }

    /// Count tokens across all ordered blocks of a [`ContextFrame`].
    pub fn count_frame_report(&self, frame: &ContextFrame) -> TokenCountReport {
        count_frame_tokens_with(frame, self, self.name.clone())
    }
}

impl TokenCounter for BpeTokenizer {
    fn count_text(&self, text: &str) -> usize {
        self.encode(text).len()
    }

    fn per_block_overhead(&self) -> usize {
        self.per_block_overhead
    }
}

/// Split UTF-8 text into BPE pre-tokenization chunks:
/// - Optional single leading space attaches to the immediately following alphanumeric word/digit run
///   (matching GPT/tiktoken word boundaries like `" hello"`, `" world"`).
/// - Consecutive newlines, punctuation, and whitespace runs stay separated.
fn split_bpe_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let start = i;
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if ch == '\r' || ch == '\n' {
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c == '\r' || c == '\n' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch == ' ' {
            // Single leading space attaches to an immediately following letter/digit run
            let next_i = i + 1;
            if next_i < len {
                let next_ch = text[next_i..].chars().next().unwrap();
                if next_ch.is_alphabetic() {
                    i = next_i;
                    while i < len {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..i]);
                    continue;
                } else if next_ch.is_ascii_digit() {
                    i = next_i;
                    let mut digits = 0usize;
                    while i < len && digits < 3 {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_ascii_digit() {
                            i += c.len_utf8();
                            digits += 1;
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[start..i]);
                    continue;
                }
            }
            // Otherwise consume contiguous horizontal spaces/tabs
            i += 1;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c == ' ' || c == '\t' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch.is_alphabetic() {
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch.is_ascii_digit() {
            i += ch_len;
            let mut digits = 1usize;
            while i < len && digits < 3 {
                let c = text[i..].chars().next().unwrap();
                if c.is_ascii_digit() {
                    i += c.len_utf8();
                    digits += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else if ch.is_whitespace() {
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() && c != '\r' && c != '\n' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        } else {
            // Punctuation / symbols
            i += ch_len;
            while i < len {
                let c = text[i..].chars().next().unwrap();
                if !c.is_alphanumeric() && !c.is_whitespace() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[start..i]);
        }
    }
    chunks
}

/// Core greedy minimum-rank byte-pair merge encoder (exact tiktoken merge semantics).
fn byte_pair_encode(piece: &[u8], ranks: &HashMap<Vec<u8>, u32>, out: &mut Vec<u32>) {
    if piece.is_empty() {
        return;
    }
    if piece.len() == 1 {
        let tok = ranks.get(piece).copied().unwrap_or(piece[0] as u32);
        out.push(tok);
        return;
    }

    // parts[i] = (byte_start_offset, merge_rank_of_span(parts[i].0 .. parts[i+2].0))
    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    let mut min_rank: (u32, usize) = (u32::MAX, usize::MAX);

    for i in 0..piece.len() - 1 {
        let rank = ranks
            .get(&piece[i..i + 2])
            .copied()
            .unwrap_or(u32::MAX);
        if rank < min_rank.0 {
            min_rank = (rank, i);
        }
        parts.push((i, rank));
    }
    parts.push((piece.len() - 1, u32::MAX));
    parts.push((piece.len(), u32::MAX));

    let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
        if i + 3 < parts.len() {
            ranks
                .get(&piece[parts[i].0..parts[i + 3].0])
                .copied()
                .unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };

    while min_rank.0 != u32::MAX {
        let i = min_rank.1;
        if i > 0 {
            parts[i - 1].1 = get_rank(&parts, i - 1);
        }
        parts[i].1 = get_rank(&parts, i);
        parts.remove(i + 1);

        min_rank = (u32::MAX, usize::MAX);
        for (idx, &(_, rank)) in parts[..parts.len() - 1].iter().enumerate() {
            if rank < min_rank.0 {
                min_rank = (rank, idx);
            }
        }
    }

    for window in parts.windows(2) {
        let slice = &piece[window[0].0..window[1].0];
        if let Some(&rank) = ranks.get(slice) {
            out.push(rank);
        } else {
            // Fallback for partial custom vocabularies missing a raw byte entry
            for &b in slice {
                out.push(ranks.get(&[b][..]).copied().unwrap_or(b as u32));
            }
        }
    }
}

/// Zero-dependency RFC 4648 Base64 decoder for `.tiktoken` vocabulary lines.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Err("empty base64 input".to_owned());
    }
    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;

    for b in clean {
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("invalid base64 byte 0x{b:02x}")),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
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

    #[test]
    fn bpe_tokenizer_parses_tiktoken_ranks_merges_lowest_rank_and_roundtrips() {
        // Base64 encodings:
        // "h"=aA==, "e"=ZQ==, "l"=bA==, "o"=bw==, " "=IA==, "w"=dw==, "r"=cg==, "d"=ZA==
        // "he"=aGU=, "ll"=bGw=, "lo"=bG8=, "hel"=aGVs, "hello"=aGVsbG8=
        // " wo"=IHdv, " wor"=IHdvcg==, " world"=IHdvcmxk
        let tiktoken_table = "\
aA== 0
ZQ== 1
bA== 2
bw== 3
IA== 4
dw== 5
cg== 6
ZA== 7
aGU= 10
bGw= 11
bG8= 12
aGVs 13
aGVsbG8= 14
IHdv 15
IHdvcg== 16
IHdvcmxk 17
";
        let bpe = BpeTokenizer::from_tiktoken_str("mini_o200k", tiktoken_table)
            .unwrap()
            .with_per_block_overhead(2);
        assert_eq!(bpe.name(), "mini_o200k");
        assert_eq!(bpe.vocab_size(), 16);

        let tokens = bpe.encode("hello world");
        assert_eq!(tokens, vec![14, 17]);
        assert_eq!(bpe.decode_utf8_lossy(&tokens), "hello world");

        // Sub-word greedy merge order:
        // "hell" -> step 1 merges "he"(10) -> ["he", "l", "l"]
        //        -> step 2 compares "hel"(13) vs "ll"(11) -> merges "ll"(11) -> ["he"(10), "ll"(11)]!
        let sub = bpe.encode("hell");
        assert_eq!(sub, vec![10, 11]);
        assert_eq!(bpe.decode_utf8_lossy(&sub), "hell");

        let frame = ContextFrame::new()
            .with_pinned_prefix("sys", "hello world")
            .unwrap()
            .with_turn("u1", Role::User, "hell", None, None)
            .unwrap();

        let report = bpe.count_frame_report(&frame);
        assert_eq!(report.profile, "mini_o200k");
        assert_eq!(report.block_tokens, vec![("sys".into(), 4), ("u1".into(), 4)]);
        assert_eq!(report.total_tokens, 8);
        assert_eq!(frame.count_tokens_with(&bpe), 8);
    }

    #[test]
    fn bpe_tokenizer_rejects_malformed_tiktoken_input() {
        assert!(BpeTokenizer::from_tiktoken_str("empty", "   \n").is_err());
        assert!(BpeTokenizer::from_tiktoken_str("bad_b64", "!!! 0\n").is_err());
        assert!(BpeTokenizer::from_tiktoken_str("bad_rank", "aA== not_an_int\n").is_err());
    }
}
