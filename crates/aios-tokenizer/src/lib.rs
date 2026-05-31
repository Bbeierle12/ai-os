#![forbid(unsafe_code)]
//! Host-testable byte-level BPE tokenizer.
//!
//! Implements the core byte-pair-encoding loop: an input is split into
//! single-byte symbols, then the highest-priority applicable merge is applied
//! repeatedly until none remain, and the surviving symbols map to ids. Vocab
//! and merges can be supplied directly or loaded from GGUF metadata string
//! arrays (`tokenizer.ggml.tokens` / `tokenizer.ggml.merges`) via
//! [`Tokenizer::from_str_parts`].
//!
//! ## Deferred (real-tokenizer parity — A7, gated on the Qwen3 oracle)
//!
//! - The GPT-2 byte→unicode remapping (tokens here are taken as literal UTF-8
//!   bytes; correct for ASCII corpora).
//! - The GPT-2/Qwen regex pre-tokenization that bounds where merges may occur.
//! - In-text detection/splitting of special tokens. Special tokens are ordinary
//!   vocab entries here, looked up by exact string via [`Tokenizer::id_of_token`].

use std::collections::HashMap;

pub const CRATE_INTENT: &str = "host-testable tokenizer logic";

/// A byte-level BPE tokenizer: a vocabulary plus an ordered merge table.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    token_to_id: HashMap<Vec<u8>, u32>,
    id_to_token: Vec<Vec<u8>>,
    /// Maps an adjacent `(left, right)` symbol pair to its merge rank; lower
    /// rank = higher priority (applied first).
    merges: HashMap<(Vec<u8>, Vec<u8>), u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerError {
    /// The vocabulary was empty.
    EmptyVocab,
    /// Two vocab entries shared the same token bytes.
    DuplicateToken { token: Vec<u8> },
    /// A merge entry was not of the form `"left right"`.
    InvalidMerge { merge: String },
    /// A symbol produced during encoding has no vocabulary id (e.g. an input
    /// byte that is not a single-byte token).
    UnknownToken { token: Vec<u8> },
    /// A token id passed to `decode` is outside the vocabulary.
    UnknownId { id: u32 },
    /// Decoded bytes were not valid UTF-8.
    InvalidUtf8,
}

impl Tokenizer {
    /// Build from an ordered vocabulary (`id == index`) and merge pairs in
    /// priority order (`rank == index`).
    pub fn new(
        tokens: Vec<Vec<u8>>,
        merge_pairs: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> Result<Self, TokenizerError> {
        if tokens.is_empty() {
            return Err(TokenizerError::EmptyVocab);
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            if token_to_id.insert(token.clone(), id as u32).is_some() {
                return Err(TokenizerError::DuplicateToken {
                    token: token.clone(),
                });
            }
        }

        let mut merges = HashMap::with_capacity(merge_pairs.len());
        for (rank, pair) in merge_pairs.into_iter().enumerate() {
            merges.insert(pair, rank as u32);
        }

        Ok(Self {
            token_to_id,
            id_to_token: tokens,
            merges,
        })
    }

    /// Build from string slices: vocab tokens as literal UTF-8, and merges as
    /// space-separated `"left right"` strings (the GGUF merge format).
    pub fn from_str_parts(tokens: &[&str], merges: &[&str]) -> Result<Self, TokenizerError> {
        let token_bytes = tokens.iter().map(|t| t.as_bytes().to_vec()).collect();

        let mut pairs = Vec::with_capacity(merges.len());
        for merge in merges {
            let (left, right) =
                merge
                    .split_once(' ')
                    .ok_or_else(|| TokenizerError::InvalidMerge {
                        merge: (*merge).to_owned(),
                    })?;
            pairs.push((left.as_bytes().to_vec(), right.as_bytes().to_vec()));
        }

        Self::new(token_bytes, pairs)
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Look up the id of an exact token string (also the way to resolve a
    /// special token such as `"<unk>"`).
    pub fn id_of_token(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token.as_bytes()).copied()
    }

    /// Encode text into token ids via greedy lowest-rank BPE merging.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut symbols: Vec<Vec<u8>> = text.bytes().map(|byte| vec![byte]).collect();

        loop {
            let mut best: Option<(usize, u32)> = None;
            for (index, pair) in symbols.windows(2).enumerate() {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&rank) = self.merges.get(&key)
                    && best.is_none_or(|(_, best_rank)| rank < best_rank)
                {
                    best = Some((index, rank));
                }
            }

            let Some((index, _)) = best else {
                break;
            };

            let right = symbols.remove(index + 1);
            symbols[index].extend_from_slice(&right);
        }

        let mut ids = Vec::with_capacity(symbols.len());
        for symbol in &symbols {
            let id = self.token_to_id.get(symbol).copied().ok_or_else(|| {
                TokenizerError::UnknownToken {
                    token: symbol.clone(),
                }
            })?;
            ids.push(id);
        }
        Ok(ids)
    }

    /// Decode token ids back into raw bytes by concatenating their token bytes.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut out = Vec::new();
        for &id in ids {
            let token = self
                .id_to_token
                .get(id as usize)
                .ok_or(TokenizerError::UnknownId { id })?;
            out.extend_from_slice(token);
        }
        Ok(out)
    }

    /// Decode token ids into a UTF-8 string, failing closed on invalid UTF-8.
    pub fn decode_str(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        String::from_utf8(self.decode(ids)?).map_err(|_| TokenizerError::InvalidUtf8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Golden vocab: single chars plus three merged tokens.
    // ids: 0:<unk> 1:a 2:b 3:c 4:ab 5:bc 6:abc
    fn golden() -> Tokenizer {
        Tokenizer::from_str_parts(
            &["<unk>", "a", "b", "c", "ab", "bc", "abc"],
            &["a b", "b c", "ab c"],
        )
        .expect("golden vocab should build")
    }

    #[test]
    fn encodes_known_corpus_to_golden_ids() {
        let tok = golden();
        // "abc": [a,b,c] -> (a,b rank0) [ab,c] -> (ab,c rank2) [abc] = id 6.
        assert_eq!(tok.encode("abc"), Ok(vec![6]));
        // "ab": (a,b) -> [ab] = id 4.
        assert_eq!(tok.encode("ab"), Ok(vec![4]));
        // "bc": (b,c rank1) -> [bc] = id 5.
        assert_eq!(tok.encode("bc"), Ok(vec![5]));
        // "ba": no merge applies -> [b, a] = [2, 1].
        assert_eq!(tok.encode("ba"), Ok(vec![2, 1]));
        // empty input -> no tokens.
        assert_eq!(tok.encode(""), Ok(vec![]));
    }

    #[test]
    fn decode_round_trips_encoded_text() {
        let tok = golden();
        for text in ["abc", "ab", "bc", "ba", "a"] {
            let ids = tok.encode(text).expect("encodes");
            assert_eq!(tok.decode_str(&ids).expect("decodes"), text);
        }
    }

    #[test]
    fn decode_concatenates_token_bytes() {
        let tok = golden();
        assert_eq!(tok.decode_str(&[4, 3]).expect("decode"), "abc"); // "ab" + "c"
        assert_eq!(tok.decode(&[1, 2, 3]).expect("decode"), b"abc");
    }

    #[test]
    fn id_of_token_resolves_special_and_plain_tokens() {
        let tok = golden();
        assert_eq!(tok.id_of_token("<unk>"), Some(0));
        assert_eq!(tok.id_of_token("abc"), Some(6));
        assert_eq!(tok.id_of_token("zzz"), None);
        assert_eq!(tok.vocab_size(), 7);
    }

    #[test]
    fn encode_rejects_unknown_byte() {
        let tok = golden();
        let err = tok.encode("z").expect_err("unknown byte");
        assert_eq!(err, TokenizerError::UnknownToken { token: vec![b'z'] });
    }

    #[test]
    fn decode_rejects_out_of_range_id() {
        let tok = golden();
        assert_eq!(tok.decode(&[99]), Err(TokenizerError::UnknownId { id: 99 }));
    }

    #[test]
    fn new_rejects_empty_vocab_and_duplicates() {
        assert_eq!(
            Tokenizer::new(vec![], vec![]).expect_err("empty vocab"),
            TokenizerError::EmptyVocab
        );
        let err = Tokenizer::new(vec![b"a".to_vec(), b"a".to_vec()], vec![])
            .expect_err("duplicate token");
        assert_eq!(
            err,
            TokenizerError::DuplicateToken {
                token: b"a".to_vec()
            }
        );
    }

    #[test]
    fn from_str_parts_rejects_malformed_merge() {
        let err = Tokenizer::from_str_parts(&["a", "b"], &["ab"]).expect_err("no space");
        assert_eq!(
            err,
            TokenizerError::InvalidMerge {
                merge: "ab".to_owned()
            }
        );
    }

    // Integration: load the tokenizer from GGUF metadata arrays (A1 + A4),
    // proving the vocab/merges path end to end through the parser.
    #[test]
    fn loads_vocab_and_merges_from_gguf_metadata() {
        use aios_gguf::{fixture::GgufFixtureWriter, validate_container};

        let bytes = GgufFixtureWriter::new()
            .metadata_string_array(
                "tokenizer.ggml.tokens",
                &["<unk>", "a", "b", "c", "ab", "bc", "abc"],
            )
            .metadata_string_array("tokenizer.ggml.merges", &["a b", "b c", "ab c"])
            .finish();
        let summary = validate_container(&bytes).expect("metadata-only container parses");

        let tokens = summary
            .metadata
            .get_string_array("tokenizer.ggml.tokens")
            .expect("tokens array");
        let merges = summary
            .metadata
            .get_string_array("tokenizer.ggml.merges")
            .expect("merges array");
        let tok = Tokenizer::from_str_parts(&tokens, &merges).expect("tokenizer builds from gguf");

        assert_eq!(tok.encode("abc"), Ok(vec![6]));
        assert_eq!(tok.decode_str(&[6]).expect("decode"), "abc");
    }
}
