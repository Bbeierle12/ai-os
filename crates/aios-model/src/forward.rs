//! Scalar reference forward path for a tiny Qwen3-style decoder.
//!
//! This is the host "brain": it loads a model's config and weights from a
//! validated [`GgufSummary`] and runs a deterministic scalar prefill over a
//! token sequence, returning the logits at the final position. It is the
//! correctness reference for any future SIMD/kernel path (ADR-0005).
//!
//! Scope: F32 weights only; no paged KV arena (per-call local K/V), no SIMD,
//! no `unsafe`. The RoPE/QK-norm convention follows `aios-tensor` (NeoX
//! half-split) and the toy weight layout in `aios_gguf::fixture`; both await
//! oracle reconciliation against real Qwen3 (A7) before parity is trusted.

use aios_gguf::{GgufSummary, GgufTensorDescriptor, GgufTensorType};
use aios_tensor::{MathError, matvec, qk_norm, rms_norm, rope, softmax, swiglu};

/// Resolved model hyperparameters for the scalar forward path.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
}

impl ModelConfig {
    /// Read the config from GGUF metadata, deriving `vocab` from the
    /// `token_embd.weight` shape. Uses the `general.architecture` value as the
    /// metadata key prefix (e.g. `qwen3.block_count`).
    pub fn from_gguf(summary: &GgufSummary) -> Result<Self, ModelError> {
        let meta = &summary.metadata;
        let arch = meta.get_string("general.architecture")?.to_owned();
        let key = |suffix: &str| format!("{arch}.{suffix}");

        let n_layers = meta.get_u32(&key("block_count"))? as usize;
        let d_model = meta.get_u32(&key("embedding_length"))? as usize;
        let n_heads = meta.get_u32(&key("attention.head_count"))? as usize;
        let n_kv_heads = meta.get_u32(&key("attention.head_count_kv"))? as usize;
        let head_dim = meta.get_u32(&key("attention.key_length"))? as usize;
        let ffn = meta.get_u32(&key("feed_forward_length"))? as usize;
        let rope_theta = meta.get_f32(&key("rope.freq_base"))?;
        let rms_eps = meta.get_f32(&key("attention.layer_norm_rms_epsilon"))?;

        // vocab = token_embd second dimension ([d_model, vocab]).
        let token_embd = find_tensor(summary, "token_embd.weight")?;
        let vocab = token_embd
            .dimensions
            .get(1)
            .copied()
            .ok_or(ModelError::InvalidConfig {
                reason: "token_embd.weight is not 2-D",
            })? as usize;

        if n_kv_heads == 0 || head_dim == 0 || d_model == 0 || vocab == 0 {
            return Err(ModelError::InvalidConfig {
                reason: "zero-sized dimension",
            });
        }
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(ModelError::InvalidConfig {
                reason: "n_heads not a multiple of n_kv_heads",
            });
        }

        Ok(Self {
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn,
            vocab,
            rope_theta,
            rms_eps,
        })
    }

    fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// Per-layer weight matrices, flattened row-major (`[out][in]`).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_output: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Vec<f32>,
    pub ffn_up: Vec<f32>,
    pub ffn_down: Vec<f32>,
}

/// All model weights, loaded into owned `f32` buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelWeights {
    pub token_embd: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub output_norm: Vec<f32>,
    pub output: Vec<f32>,
}

impl ModelWeights {
    /// Load every required tensor's F32 data from the validated byte image.
    pub fn from_gguf(
        summary: &GgufSummary,
        bytes: &[u8],
        config: &ModelConfig,
    ) -> Result<Self, ModelError> {
        let load = |name: &str| -> Result<Vec<f32>, ModelError> {
            read_f32_tensor(bytes, find_tensor(summary, name)?)
        };

        let token_embd = load("token_embd.weight")?;
        let mut layers = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            let p = |name: &str| format!("blk.{layer}.{name}.weight");
            layers.push(LayerWeights {
                attn_norm: load(&p("attn_norm"))?,
                attn_q: load(&p("attn_q"))?,
                attn_k: load(&p("attn_k"))?,
                attn_v: load(&p("attn_v"))?,
                attn_output: load(&p("attn_output"))?,
                ffn_norm: load(&p("ffn_norm"))?,
                ffn_gate: load(&p("ffn_gate"))?,
                ffn_up: load(&p("ffn_up"))?,
                ffn_down: load(&p("ffn_down"))?,
            });
        }
        let output_norm = load("output_norm.weight")?;
        let output = load("output.weight")?;

        Ok(Self {
            token_embd,
            layers,
            output_norm,
            output,
        })
    }
}

/// Errors from configuring, loading, or running the forward path.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelError {
    Gguf(aios_gguf::GgufError),
    Math(MathError),
    MissingTensor { name: String },
    TensorDataOutOfRange { name: String },
    UnsupportedTensorType { name: String },
    EmptyTokenSequence,
    TokenOutOfRange { token: usize, vocab: usize },
    InvalidConfig { reason: &'static str },
}

impl From<MathError> for ModelError {
    fn from(error: MathError) -> Self {
        Self::Math(error)
    }
}

impl From<aios_gguf::GgufError> for ModelError {
    fn from(error: aios_gguf::GgufError) -> Self {
        Self::Gguf(error)
    }
}

/// Run the scalar prefill over `tokens` and return the logits at the last
/// position. `tokens` must be non-empty and every id `< config.vocab`.
pub fn forward(
    config: &ModelConfig,
    weights: &ModelWeights,
    tokens: &[usize],
) -> Result<Vec<f32>, ModelError> {
    if tokens.is_empty() {
        return Err(ModelError::EmptyTokenSequence);
    }

    let d = config.d_model;
    let eps = config.rms_eps;
    let head_dim = config.head_dim;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let group = config.n_heads / config.n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let ones_head = vec![1.0_f32; head_dim];
    let seq = tokens.len();

    // Token embedding lookup: one D-vector per position.
    let mut hidden: Vec<Vec<f32>> = Vec::with_capacity(seq);
    for &token in tokens {
        if token >= config.vocab {
            return Err(ModelError::TokenOutOfRange {
                token,
                vocab: config.vocab,
            });
        }
        hidden.push(weights.token_embd[token * d..(token + 1) * d].to_vec());
    }

    for layer in &weights.layers {
        // 1. Per-position Q/K/V projection, QK-norm, then RoPE per head.
        let mut queries: Vec<Vec<f32>> = Vec::with_capacity(seq);
        let mut keys: Vec<Vec<f32>> = Vec::with_capacity(seq);
        let mut values: Vec<Vec<f32>> = Vec::with_capacity(seq);
        for (position, state) in hidden.iter().enumerate() {
            let normed = rms_norm(state, &layer.attn_norm, eps)?;
            let mut q = qk_norm(
                &matvec(&layer.attn_q, &normed, q_dim, d)?,
                &ones_head,
                eps,
                head_dim,
            )?;
            let mut k = qk_norm(
                &matvec(&layer.attn_k, &normed, kv_dim, d)?,
                &ones_head,
                eps,
                head_dim,
            )?;
            let v = matvec(&layer.attn_v, &normed, kv_dim, d)?;
            for head in q.chunks_exact_mut(head_dim) {
                rope(head, position, config.rope_theta)?;
            }
            for head in k.chunks_exact_mut(head_dim) {
                rope(head, position, config.rope_theta)?;
            }
            queries.push(q);
            keys.push(k);
            values.push(v);
        }

        // 2. Causal GQA attention into a per-position concatenated buffer.
        let mut attention = vec![vec![0.0_f32; q_dim]; seq];
        for query_pos in 0..seq {
            for head in 0..config.n_heads {
                let kv_head = head / group;
                let q_head = &queries[query_pos][head * head_dim..(head + 1) * head_dim];

                let mut scores = Vec::with_capacity(query_pos + 1);
                for key_state in keys.iter().take(query_pos + 1) {
                    let k_head = &key_state[kv_head * head_dim..(kv_head + 1) * head_dim];
                    let dot: f32 = q_head.iter().zip(k_head).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
                let probs = softmax(&scores)?;

                let out_slot = &mut attention[query_pos][head * head_dim..(head + 1) * head_dim];
                for (key_pos, &weight) in probs.iter().enumerate() {
                    let v_head = &values[key_pos][kv_head * head_dim..(kv_head + 1) * head_dim];
                    for (acc, &value) in out_slot.iter_mut().zip(v_head) {
                        *acc += weight * value;
                    }
                }
            }
        }

        // 3. Attention output projection + residual.
        for (state, attended) in hidden.iter_mut().zip(&attention) {
            let projected = matvec(&layer.attn_output, attended, d, q_dim)?;
            for (value, &delta) in state.iter_mut().zip(&projected) {
                *value += delta;
            }
        }

        // 4. SwiGLU MLP + residual.
        for state in hidden.iter_mut() {
            let normed = rms_norm(state, &layer.ffn_norm, eps)?;
            let gate = matvec(&layer.ffn_gate, &normed, config.ffn, d)?;
            let up = matvec(&layer.ffn_up, &normed, config.ffn, d)?;
            let activated = swiglu(&gate, &up)?;
            let down = matvec(&layer.ffn_down, &activated, d, config.ffn)?;
            for (value, &delta) in state.iter_mut().zip(&down) {
                *value += delta;
            }
        }
    }

    let last = hidden.last().ok_or(ModelError::EmptyTokenSequence)?;
    let normed = rms_norm(last, &weights.output_norm, eps)?;
    let logits = matvec(&weights.output, &normed, config.vocab, d)?;
    Ok(logits)
}

/// Index of the maximum value, ties broken toward the lowest index. `None` for
/// an empty slice.
pub fn argmax(values: &[f32]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .fold(None, |best, (index, &value)| match best {
            Some((_, best_value)) if value <= best_value => best,
            _ => Some((index, value)),
        })
        .map(|(index, _)| index)
}

fn find_tensor<'a>(
    summary: &'a GgufSummary,
    name: &str,
) -> Result<&'a GgufTensorDescriptor, ModelError> {
    summary
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| ModelError::MissingTensor {
            name: name.to_owned(),
        })
}

fn read_f32_tensor(
    bytes: &[u8],
    descriptor: &GgufTensorDescriptor,
) -> Result<Vec<f32>, ModelError> {
    let slice = bytes.get(descriptor.byte_range.clone()).ok_or_else(|| {
        ModelError::TensorDataOutOfRange {
            name: descriptor.name.clone(),
        }
    })?;

    match descriptor.tensor_type {
        GgufTensorType::F32 => Ok(slice
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()),
        // The host brain operates on F32; F16 dequant lands with real-model work.
        GgufTensorType::F16 => Err(ModelError::UnsupportedTensorType {
            name: descriptor.name.clone(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aios_gguf::{fixture, validate_container};

    fn load_toy() -> (ModelConfig, ModelWeights) {
        let bytes = fixture::two_layer_toy_gguf();
        let summary = validate_container(&bytes).expect("toy fixture parses");
        let config = ModelConfig::from_gguf(&summary).expect("config loads");
        let weights = ModelWeights::from_gguf(&summary, &bytes, &config).expect("weights load");
        (config, weights)
    }

    #[test]
    fn config_loads_from_toy_metadata() {
        let (config, _) = load_toy();
        assert_eq!(
            config,
            ModelConfig {
                n_layers: 2,
                d_model: 4,
                n_heads: 2,
                n_kv_heads: 1,
                head_dim: 2,
                ffn: 8,
                vocab: 4,
                rope_theta: 10_000.0,
                rms_eps: 1.0e-5,
            }
        );
    }

    #[test]
    fn forward_produces_finite_logits_of_vocab_length() {
        let (config, weights) = load_toy();
        let logits = forward(&config, &weights, &[1, 3]).expect("forward runs");
        assert_eq!(logits.len(), config.vocab);
        assert!(logits.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn forward_is_deterministic() {
        let (config, weights) = load_toy();
        let first = forward(&config, &weights, &[1, 3]).expect("first run");
        let second = forward(&config, &weights, &[1, 3]).expect("second run");
        assert_eq!(first, second);
    }

    #[test]
    fn forward_rejects_token_out_of_range() {
        let (config, weights) = load_toy();
        let err = forward(&config, &weights, &[99]).expect_err("token out of range");
        assert_eq!(
            err,
            ModelError::TokenOutOfRange {
                token: 99,
                vocab: 4
            }
        );
    }

    #[test]
    fn forward_rejects_empty_sequence() {
        let (config, weights) = load_toy();
        assert_eq!(
            forward(&config, &weights, &[]),
            Err(ModelError::EmptyTokenSequence)
        );
    }

    #[test]
    fn argmax_breaks_ties_toward_lowest_index() {
        assert_eq!(argmax(&[0.1, 0.5, 0.5, 0.2]), Some(1));
        assert_eq!(argmax(&[-1.0, -2.0, -0.5]), Some(2));
        assert_eq!(argmax(&[]), None);
    }

    #[test]
    fn forward_matches_independent_reference() {
        // A6 milestone: the library forward path must agree with a separately
        // written naive reference (different code, same math definitions). This
        // pins the ASSEMBLY (dim args, residuals, GQA grouping, RoPE position).
        // It does NOT prove the math convention matches real Qwen3 — that is A7.
        let (config, weights) = load_toy();
        let tokens = [1_usize, 3, 0];

        let got = forward(&config, &weights, &tokens).expect("library forward");
        let want = reference::forward(&config, &weights, &tokens);

        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1.0e-4, "logit mismatch: {g} vs {w}");
        }
        assert_eq!(argmax(&got), argmax(&want));
        assert!(argmax(&got).is_some_and(|index| index < config.vocab));
    }

    /// A deliberately naive, independent reference forward path. Plain nested
    /// index loops and inline math (no `aios-tensor` or `forward()` reuse) so a
    /// transcription/assembly bug in the library path will not be mirrored here.
    mod reference {
        #![allow(clippy::needless_range_loop)]
        use crate::{ModelConfig, ModelWeights};

        fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
            let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (mean_sq + eps).sqrt();
            x.iter().zip(w).map(|(v, wt)| v * inv * wt).collect()
        }

        fn matvec(m: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
            let mut out = vec![0.0_f32; rows];
            for r in 0..rows {
                let mut acc = 0.0;
                for c in 0..cols {
                    acc += m[r * cols + c] * x[c];
                }
                out[r] = acc;
            }
            out
        }

        fn rope(v: &mut [f32], pos: usize, theta: f32) {
            let d = v.len();
            let half = d / 2;
            for i in 0..half {
                let freq = theta.powf(-((2 * i) as f32) / (d as f32));
                let (sin, cos) = (pos as f32 * freq).sin_cos();
                let lo = v[i];
                let hi = v[i + half];
                v[i] = lo * cos - hi * sin;
                v[i + half] = hi * cos + lo * sin;
            }
        }

        fn softmax(x: &[f32]) -> Vec<f32> {
            let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = x.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            exps.iter().map(|v| v / sum).collect()
        }

        fn norm_each_head(vec: &mut [f32], head_dim: usize, eps: f32) {
            let ones = vec![1.0_f32; head_dim];
            let heads = vec.len() / head_dim;
            for h in 0..heads {
                let seg = &mut vec[h * head_dim..(h + 1) * head_dim];
                let normed = rms_norm(seg, &ones, eps);
                seg.copy_from_slice(&normed);
            }
        }

        pub fn forward(config: &ModelConfig, weights: &ModelWeights, tokens: &[usize]) -> Vec<f32> {
            let d = config.d_model;
            let hd = config.head_dim;
            let qd = config.n_heads * hd;
            let kvd = config.n_kv_heads * hd;
            let group = config.n_heads / config.n_kv_heads;
            let eps = config.rms_eps;
            let theta = config.rope_theta;
            let scale = 1.0 / (hd as f32).sqrt();
            let seq = tokens.len();

            let mut hidden: Vec<Vec<f32>> = tokens
                .iter()
                .map(|&t| weights.token_embd[t * d..(t + 1) * d].to_vec())
                .collect();

            for lw in &weights.layers {
                let mut q = vec![vec![0.0_f32; qd]; seq];
                let mut k = vec![vec![0.0_f32; kvd]; seq];
                let mut v = vec![vec![0.0_f32; kvd]; seq];
                for s in 0..seq {
                    let n = rms_norm(&hidden[s], &lw.attn_norm, eps);
                    q[s] = matvec(&lw.attn_q, &n, qd, d);
                    k[s] = matvec(&lw.attn_k, &n, kvd, d);
                    v[s] = matvec(&lw.attn_v, &n, kvd, d);
                    norm_each_head(&mut q[s], hd, eps);
                    norm_each_head(&mut k[s], hd, eps);
                    for h in 0..config.n_heads {
                        rope(&mut q[s][h * hd..(h + 1) * hd], s, theta);
                    }
                    for h in 0..config.n_kv_heads {
                        rope(&mut k[s][h * hd..(h + 1) * hd], s, theta);
                    }
                }

                let mut attn = vec![vec![0.0_f32; qd]; seq];
                for s in 0..seq {
                    for h in 0..config.n_heads {
                        let kvh = h / group;
                        let mut scores = vec![0.0_f32; s + 1];
                        for t in 0..=s {
                            let mut dot = 0.0;
                            for i in 0..hd {
                                dot += q[s][h * hd + i] * k[t][kvh * hd + i];
                            }
                            scores[t] = dot * scale;
                        }
                        let probs = softmax(&scores);
                        for i in 0..hd {
                            let mut acc = 0.0;
                            for t in 0..=s {
                                acc += probs[t] * v[t][kvh * hd + i];
                            }
                            attn[s][h * hd + i] = acc;
                        }
                    }
                }

                for s in 0..seq {
                    let proj = matvec(&lw.attn_output, &attn[s], d, qd);
                    for i in 0..d {
                        hidden[s][i] += proj[i];
                    }
                }

                for s in 0..seq {
                    let n = rms_norm(&hidden[s], &lw.ffn_norm, eps);
                    let gate = matvec(&lw.ffn_gate, &n, config.ffn, d);
                    let up = matvec(&lw.ffn_up, &n, config.ffn, d);
                    let mut act = vec![0.0_f32; config.ffn];
                    for i in 0..config.ffn {
                        let g = gate[i];
                        act[i] = (g / (1.0 + (-g).exp())) * up[i];
                    }
                    let down = matvec(&lw.ffn_down, &act, d, config.ffn);
                    for i in 0..d {
                        hidden[s][i] += down[i];
                    }
                }
            }

            let n = rms_norm(&hidden[seq - 1], &weights.output_norm, eps);
            matvec(&weights.output, &n, config.vocab, d)
        }
    }
}
