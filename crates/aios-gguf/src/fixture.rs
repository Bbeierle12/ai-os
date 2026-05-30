//! Generated GGUF fixtures for host tests.
//!
//! This module is compiled only under `#[cfg(test)]` or the `fixture` feature,
//! so the byte-builder and toy model never ship in a normal library build.
//! Downstream crates (e.g. `aios-model`) enable the `fixture` feature as a
//! dev-dependency to drive forward-path tests from the same toy model the
//! parser tests use.
//!
//! ## Toy model convention (locked)
//!
//! A deliberately tiny 2-layer Qwen3-style decoder. Linear weights for
//! `y = W·x` (length `out` from length `in`) are stored with GGUF
//! `dimensions = [in, out]` and flat data in row-major `[out][in]` order, so a
//! row-major `matvec(data, x, rows = out, cols = in)` consumes them directly.
//! Norm weights are 1-D `[dim]`. This convention is self-consistent for the
//! host brain; reconciling it against real Qwen3 GGUF tensor ordering is A7.

use crate::{
    GGUF_MAGIC, SUPPORTED_GGUF_VERSION, TENSOR_TYPE_F32, VALUE_TYPE_ARRAY, VALUE_TYPE_FLOAT32,
    VALUE_TYPE_STRING, VALUE_TYPE_UINT32,
};

/// Toy model hyperparameters. Chosen tiny but non-degenerate: GQA (2 query
/// heads share 1 KV head), `head_dim * n_heads == d_model`.
pub const TOY_VOCAB: usize = 4;
pub const TOY_D_MODEL: usize = 4;
pub const TOY_LAYERS: usize = 2;
pub const TOY_HEADS: usize = 2;
pub const TOY_KV_HEADS: usize = 1;
pub const TOY_HEAD_DIM: usize = 2;
pub const TOY_FFN: usize = 8;
pub const TOY_ROPE_THETA: f32 = 10_000.0;
pub const TOY_RMS_EPS: f32 = 1.0e-5;

/// Metadata keys the toy model writes, mirroring llama.cpp's `qwen3.*` scheme.
pub const KEY_ARCHITECTURE: &str = "general.architecture";
pub const KEY_BLOCK_COUNT: &str = "qwen3.block_count";
pub const KEY_EMBEDDING_LENGTH: &str = "qwen3.embedding_length";
pub const KEY_HEAD_COUNT: &str = "qwen3.attention.head_count";
pub const KEY_HEAD_COUNT_KV: &str = "qwen3.attention.head_count_kv";
pub const KEY_HEAD_DIM: &str = "qwen3.attention.key_length";
pub const KEY_FEED_FORWARD_LENGTH: &str = "qwen3.feed_forward_length";
pub const KEY_ROPE_FREQ_BASE: &str = "qwen3.rope.freq_base";
pub const KEY_RMS_EPS: &str = "qwen3.attention.layer_norm_rms_epsilon";

/// Incrementally builds a valid GGUF v3 byte image: metadata, tensor-info, then
/// contiguous tensor data. Builder methods take and return `self` for chaining.
#[derive(Default)]
pub struct GgufFixtureWriter {
    metadata: Vec<u8>,
    metadata_count: u64,
    tensor_info: Vec<u8>,
    tensor_count: u64,
    tensor_data: Vec<u8>,
}

impl GgufFixtureWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn metadata_string(mut self, key: &str, value: &str) -> Self {
        push_string(&mut self.metadata, key);
        push_u32(&mut self.metadata, VALUE_TYPE_STRING);
        push_string(&mut self.metadata, value);
        self.metadata_count += 1;
        self
    }

    pub fn metadata_u32(mut self, key: &str, value: u32) -> Self {
        push_string(&mut self.metadata, key);
        push_u32(&mut self.metadata, VALUE_TYPE_UINT32);
        push_u32(&mut self.metadata, value);
        self.metadata_count += 1;
        self
    }

    pub fn metadata_f32(mut self, key: &str, value: f32) -> Self {
        push_string(&mut self.metadata, key);
        push_u32(&mut self.metadata, VALUE_TYPE_FLOAT32);
        self.metadata.extend_from_slice(&value.to_le_bytes());
        self.metadata_count += 1;
        self
    }

    pub fn metadata_string_array(mut self, key: &str, values: &[&str]) -> Self {
        push_string(&mut self.metadata, key);
        push_u32(&mut self.metadata, VALUE_TYPE_ARRAY);
        push_u32(&mut self.metadata, VALUE_TYPE_STRING);
        push_u64(&mut self.metadata, values.len() as u64);
        for value in values {
            push_string(&mut self.metadata, value);
        }
        self.metadata_count += 1;
        self
    }

    /// Append an F32 tensor. `dimensions` is the GGUF shape; `data` is the flat
    /// row-major payload and must have `product(dimensions)` elements.
    pub fn f32_tensor(mut self, name: &str, dimensions: &[u64], data: &[f32]) -> Self {
        let expected: u64 = dimensions.iter().product();
        assert_eq!(
            expected as usize,
            data.len(),
            "tensor {name}: dimensions {dimensions:?} imply {expected} elements, got {}",
            data.len()
        );

        push_string(&mut self.tensor_info, name);
        push_u32(&mut self.tensor_info, dimensions.len() as u32);
        for dimension in dimensions {
            push_u64(&mut self.tensor_info, *dimension);
        }
        push_u32(&mut self.tensor_info, TENSOR_TYPE_F32);
        push_u64(&mut self.tensor_info, self.tensor_data.len() as u64);

        for value in data {
            self.tensor_data.extend_from_slice(&value.to_le_bytes());
        }
        self.tensor_count += 1;
        self
    }

    /// Serialize to a complete GGUF v3 byte image.
    pub fn finish(self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        push_u32(&mut bytes, SUPPORTED_GGUF_VERSION);
        push_u64(&mut bytes, self.tensor_count);
        push_u64(&mut bytes, self.metadata_count);
        bytes.extend_from_slice(&self.metadata);
        bytes.extend_from_slice(&self.tensor_info);
        bytes.extend_from_slice(&self.tensor_data);
        bytes
    }
}

/// Build the locked 2-layer toy model as a GGUF v3 byte image: full role set for
/// both layers, the three model-global tensors, and `qwen3.*` hyperparameters.
pub fn two_layer_toy_gguf() -> Vec<u8> {
    let q_dim = TOY_HEADS * TOY_HEAD_DIM;
    let kv_dim = TOY_KV_HEADS * TOY_HEAD_DIM;
    let d = TOY_D_MODEL;
    let f = TOY_FFN;
    let v = TOY_VOCAB;

    let mut writer = GgufFixtureWriter::new()
        .metadata_string(KEY_ARCHITECTURE, "qwen3")
        .metadata_u32(KEY_BLOCK_COUNT, TOY_LAYERS as u32)
        .metadata_u32(KEY_EMBEDDING_LENGTH, d as u32)
        .metadata_u32(KEY_HEAD_COUNT, TOY_HEADS as u32)
        .metadata_u32(KEY_HEAD_COUNT_KV, TOY_KV_HEADS as u32)
        .metadata_u32(KEY_HEAD_DIM, TOY_HEAD_DIM as u32)
        .metadata_u32(KEY_FEED_FORWARD_LENGTH, f as u32)
        .metadata_f32(KEY_ROPE_FREQ_BASE, TOY_ROPE_THETA)
        .metadata_f32(KEY_RMS_EPS, TOY_RMS_EPS);

    // token_embd: [d_model, vocab], data laid out as [vocab][d_model].
    writer = writer.f32_tensor(
        "token_embd.weight",
        &[d as u64, v as u64],
        &weights(v * d, 1),
    );

    for layer in 0..TOY_LAYERS {
        let p = |name: &str| format!("blk.{layer}.{name}.weight");
        let seed = (layer + 1) * 3;
        writer = writer
            .f32_tensor(&p("attn_norm"), &[d as u64], &ones(d))
            .f32_tensor(
                &p("attn_q"),
                &[d as u64, q_dim as u64],
                &weights(q_dim * d, seed),
            )
            .f32_tensor(
                &p("attn_k"),
                &[d as u64, kv_dim as u64],
                &weights(kv_dim * d, seed + 1),
            )
            .f32_tensor(
                &p("attn_v"),
                &[d as u64, kv_dim as u64],
                &weights(kv_dim * d, seed + 2),
            )
            .f32_tensor(
                &p("attn_output"),
                &[q_dim as u64, d as u64],
                &weights(d * q_dim, seed + 3),
            )
            .f32_tensor(&p("ffn_norm"), &[d as u64], &ones(d))
            .f32_tensor(
                &p("ffn_gate"),
                &[d as u64, f as u64],
                &weights(f * d, seed + 4),
            )
            .f32_tensor(
                &p("ffn_up"),
                &[d as u64, f as u64],
                &weights(f * d, seed + 5),
            )
            .f32_tensor(
                &p("ffn_down"),
                &[f as u64, d as u64],
                &weights(d * f, seed + 6),
            );
    }

    writer
        .f32_tensor("output_norm.weight", &[d as u64], &ones(d))
        .f32_tensor("output.weight", &[d as u64, v as u64], &weights(v * d, 99))
        .finish()
}

/// Deterministic small weights in roughly `[-0.25, 0.25]`, varied by `offset`.
fn weights(count: usize, offset: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i + offset) % 11) as f32 - 5.0) * 0.05)
        .collect()
}

fn ones(count: usize) -> Vec<f32> {
    vec![1.0; count]
}

fn push_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_string(bytes: &mut Vec<u8>, value: &str) {
    push_u64(bytes, value.len() as u64);
    bytes.extend_from_slice(value.as_bytes());
}
