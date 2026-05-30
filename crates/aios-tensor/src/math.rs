//! Scalar reference implementations of the math primitives the forward pass
//! needs. These are deliberately simple, deterministic `f32` routines — the
//! reference against which any future SIMD path is validated (ADR-0005:
//! scalar/reference before AVX2). No `unsafe`, no allocation beyond the result
//! buffers, no model/data-buffer wiring.

/// Errors returned by the scalar math primitives. All inputs are validated up
/// front so a malformed shape fails closed with a precise diagnostic rather
/// than panicking or producing silent garbage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MathError {
    /// An input slice that must be non-empty was empty.
    EmptyInput,
    /// Two slices that must share a length did not.
    LengthMismatch { expected: usize, actual: usize },
    /// A flat matrix slice did not contain exactly `rows * cols` elements.
    MatrixShapeMismatch {
        rows: usize,
        cols: usize,
        matrix_len: usize,
    },
    /// `rows * cols` overflowed `usize` before the shape could be checked.
    DimensionOverflow { rows: usize, cols: usize },
    /// A routine requiring an even dimension (e.g. RoPE pairs) got an odd one.
    OddDimension { len: usize },
    /// A slice that must split evenly into fixed-size chunks (e.g. per-head
    /// normalization) had a length that is not a multiple of the chunk size.
    NotDivisible { len: usize, chunk: usize },
}

/// Root-mean-square layer normalization.
///
/// Computes `y_i = x_i / sqrt(mean(x^2) + eps) * weight_i`, the RMSNorm used by
/// Qwen3-style decoders. `eps` guards against division by zero for all-zero
/// inputs. Requires `input` and `weight` to be non-empty and equal length.
pub fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, MathError> {
    if input.is_empty() {
        return Err(MathError::EmptyInput);
    }
    if input.len() != weight.len() {
        return Err(MathError::LengthMismatch {
            expected: input.len(),
            actual: weight.len(),
        });
    }

    let count = input.len() as f32;
    let sum_squares: f32 = input.iter().map(|value| value * value).sum();
    let inv_rms = 1.0 / (sum_squares / count + eps).sqrt();

    let normalized = input
        .iter()
        .zip(weight)
        .map(|(value, scale)| value * inv_rms * scale)
        .collect();
    Ok(normalized)
}

/// Row-major matrix-vector product `out[r] = sum_c matrix[r*cols + c] * vector[c]`.
///
/// `matrix` is a flat row-major buffer of `rows * cols` elements; `vector` has
/// `cols` elements; the result has `rows` elements. The `rows * cols` product is
/// computed with checked arithmetic so an overflowing shape fails closed.
pub fn matvec(
    matrix: &[f32],
    vector: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, MathError> {
    let expected_len = rows
        .checked_mul(cols)
        .ok_or(MathError::DimensionOverflow { rows, cols })?;
    if matrix.len() != expected_len {
        return Err(MathError::MatrixShapeMismatch {
            rows,
            cols,
            matrix_len: matrix.len(),
        });
    }
    if vector.len() != cols {
        return Err(MathError::LengthMismatch {
            expected: cols,
            actual: vector.len(),
        });
    }

    // A zero-width matrix contributes nothing to each of its `rows` outputs.
    // Handling it explicitly also avoids a `chunks_exact(0)` panic below.
    if cols == 0 {
        return Ok(vec![0.0; rows]);
    }

    let result = matrix
        .chunks_exact(cols)
        .map(|row| {
            row.iter()
                .zip(vector)
                .map(|(weight, value)| weight * value)
                .sum()
        })
        .collect();
    Ok(result)
}

/// Apply rotary position embedding (RoPE) in place.
///
/// CONVENTION: GPT-NeoX / "half-split" rotation — element `i` is paired with
/// element `i + d/2` (matching llama.cpp's default GGUF RoPE and HF
/// `rotate_half`), NOT the interleaved adjacent-pair convention. The per-pair
/// angle is `position * theta_base^(-2i/d)` for `i in 0..d/2`. `theta_base` is
/// typically `10000.0`.
///
/// NOTE: this convention and `theta_base` must be reconciled against the
/// Qwen3 / llama.cpp oracle before the forward path is trusted for parity; it
/// is documented and unit-tested here but not yet oracle-verified.
///
/// Requires an even, non-empty `vector` length.
pub fn rope(vector: &mut [f32], position: usize, theta_base: f32) -> Result<(), MathError> {
    let dim = vector.len();
    if dim == 0 {
        return Err(MathError::EmptyInput);
    }
    if !dim.is_multiple_of(2) {
        return Err(MathError::OddDimension { len: dim });
    }

    let half = dim / 2;
    let position = position as f32;
    let dim_f = dim as f32;
    for i in 0..half {
        let exponent = (2 * i) as f32 / dim_f;
        let inv_freq = theta_base.powf(-exponent);
        let angle = position * inv_freq;
        let (sin, cos) = angle.sin_cos();

        let low = vector[i];
        let high = vector[i + half];
        vector[i] = low * cos - high * sin;
        vector[i + half] = high * cos + low * sin;
    }
    Ok(())
}

/// Numerically stable softmax: subtracts the max before exponentiating so large
/// logits cannot overflow. The result sums to 1. Rejects an empty input.
pub fn softmax(input: &[f32]) -> Result<Vec<f32>, MathError> {
    if input.is_empty() {
        return Err(MathError::EmptyInput);
    }

    let max = input.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = input.iter().map(|value| (value - max).exp()).collect();
    // At least one term is exp(0) = 1, so the sum is strictly positive.
    let sum: f32 = exps.iter().sum();
    for value in &mut exps {
        *value /= sum;
    }
    Ok(exps)
}

/// SiLU / swish activation, element-wise: `silu(x) = x * sigmoid(x)`.
pub fn silu(input: &[f32]) -> Vec<f32> {
    input.iter().map(|&value| silu_scalar(value)).collect()
}

fn silu_scalar(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// SwiGLU feed-forward activation: `silu(gate) * up`, element-wise. `gate` and
/// `up` must share a length.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, MathError> {
    if gate.len() != up.len() {
        return Err(MathError::LengthMismatch {
            expected: gate.len(),
            actual: up.len(),
        });
    }

    Ok(gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| silu_scalar(g) * u)
        .collect())
}

/// Per-head RMSNorm used by Qwen3 for QK normalization (applied to query/key
/// vectors before RoPE). `input` is `n_heads * head_dim` contiguous values;
/// each `head_dim`-length head is normalized independently by the shared
/// `weight` of length `head_dim`.
pub fn qk_norm(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    head_dim: usize,
) -> Result<Vec<f32>, MathError> {
    if head_dim == 0 {
        return Err(MathError::EmptyInput);
    }
    if weight.len() != head_dim {
        return Err(MathError::LengthMismatch {
            expected: head_dim,
            actual: weight.len(),
        });
    }
    if !input.len().is_multiple_of(head_dim) {
        return Err(MathError::NotDivisible {
            len: input.len(),
            chunk: head_dim,
        });
    }

    let mut out = Vec::with_capacity(input.len());
    for head in input.chunks_exact(head_dim) {
        out.extend(rms_norm(head, weight, eps)?);
    }
    Ok(out)
}

/// Convert an IEEE 754 half-precision (binary16) bit pattern to `f32`.
/// Handles zero, subnormals, normals, infinities, and NaN.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = if (bits >> 15) & 1 == 1 { -1.0 } else { 1.0 };
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x3ff;

    match exponent {
        0 => {
            // Zero (mantissa 0) or subnormal: value = mantissa * 2^-24.
            sign * (mantissa as f32) * 2.0_f32.powi(-24)
        }
        0x1f => {
            if mantissa == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => {
            // Normal: (1 + mantissa/1024) * 2^(exponent-15).
            let fraction = 1.0 + (mantissa as f32) / 1024.0;
            sign * fraction * 2.0_f32.powi(exponent as i32 - 15)
        }
    }
}

/// Dequantize a slice of half-precision bit patterns into owned `f32` values.
pub fn dequant_f16(values: &[u16]) -> Vec<f32> {
    values.iter().copied().map(f16_to_f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn rms_norm_scales_by_inverse_rms_and_weight() {
        // mean(x^2) = (9 + 16) / 2 = 12.5; 1/sqrt(12.5) = 0.2828427.
        let out = rms_norm(&[3.0, 4.0], &[2.0, 0.5], 0.0).expect("valid rms_norm");

        assert_close(out[0], 3.0 * 0.2828427 * 2.0);
        assert_close(out[1], 4.0 * 0.2828427 * 0.5);
    }

    #[test]
    fn rms_norm_rejects_empty_input() {
        assert_eq!(rms_norm(&[], &[], 1e-6), Err(MathError::EmptyInput));
    }

    #[test]
    fn rms_norm_rejects_length_mismatch() {
        let err = rms_norm(&[1.0, 2.0], &[1.0], 1e-6).expect_err("length mismatch");
        assert_eq!(
            err,
            MathError::LengthMismatch {
                expected: 2,
                actual: 1
            }
        );
    }

    #[test]
    fn matvec_computes_row_major_product() {
        // [[1,2,3],[4,5,6]] * [1,1,1] = [6, 15].
        let out =
            matvec(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1.0, 1.0, 1.0], 2, 3).expect("valid matvec");

        assert_close(out[0], 6.0);
        assert_close(out[1], 15.0);
    }

    #[test]
    fn matvec_identity_returns_vector() {
        let out = matvec(&[1.0, 0.0, 0.0, 1.0], &[5.0, 7.0], 2, 2).expect("identity matvec");

        assert_close(out[0], 5.0);
        assert_close(out[1], 7.0);
    }

    #[test]
    fn matvec_rejects_matrix_shape_mismatch() {
        let err = matvec(&[1.0, 2.0, 3.0], &[1.0, 1.0], 2, 2).expect_err("shape mismatch");
        assert_eq!(
            err,
            MathError::MatrixShapeMismatch {
                rows: 2,
                cols: 2,
                matrix_len: 3
            }
        );
    }

    #[test]
    fn matvec_rejects_vector_length_mismatch() {
        let err = matvec(&[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0, 1.0], 2, 2)
            .expect_err("vector length mismatch");
        assert_eq!(
            err,
            MathError::LengthMismatch {
                expected: 2,
                actual: 3
            }
        );
    }

    #[test]
    fn matvec_rejects_dimension_overflow() {
        let err = matvec(&[], &[], usize::MAX, usize::MAX).expect_err("overflow");
        assert_eq!(
            err,
            MathError::DimensionOverflow {
                rows: usize::MAX,
                cols: usize::MAX
            }
        );
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut vector = [1.0, 2.0, 3.0, 4.0];
        rope(&mut vector, 0, 10000.0).expect("valid rope");

        assert_close(vector[0], 1.0);
        assert_close(vector[1], 2.0);
        assert_close(vector[2], 3.0);
        assert_close(vector[3], 4.0);
    }

    #[test]
    fn rope_rotates_first_pair_by_unit_angle() {
        // d = 2, half = 1, i = 0: inv_freq = theta^0 = 1, angle = position * 1 = 1.
        // half-split pairs index 0 with index 1.
        let mut vector = [1.0, 0.0];
        rope(&mut vector, 1, 10000.0).expect("valid rope");

        assert_close(vector[0], 1.0_f32.cos()); // 1*cos(1) - 0*sin(1)
        assert_close(vector[1], 1.0_f32.sin()); // 0*cos(1) + 1*sin(1)
    }

    #[test]
    fn rope_rejects_odd_dimension() {
        let mut vector = [1.0, 2.0, 3.0];
        let err = rope(&mut vector, 1, 10000.0).expect_err("odd dimension");
        assert_eq!(err, MathError::OddDimension { len: 3 });
    }

    #[test]
    fn rope_rejects_empty_vector() {
        let mut vector: [f32; 0] = [];
        assert_eq!(rope(&mut vector, 1, 10000.0), Err(MathError::EmptyInput));
    }

    #[test]
    fn softmax_is_uniform_for_equal_inputs() {
        let out = softmax(&[0.0, 0.0, 0.0]).expect("valid softmax");
        for value in &out {
            assert_close(*value, 1.0 / 3.0);
        }
        assert_close(out.iter().sum::<f32>(), 1.0);
    }

    #[test]
    fn softmax_matches_known_distribution() {
        // max=3; exps=[e^-2, e^-1, 1]=[0.135335,0.367879,1]; sum=1.503214.
        let out = softmax(&[1.0, 2.0, 3.0]).expect("valid softmax");
        assert_close(out[0], 0.090031);
        assert_close(out[1], 0.244728);
        assert_close(out[2], 0.665241);
    }

    #[test]
    fn softmax_rejects_empty() {
        assert_eq!(softmax(&[]), Err(MathError::EmptyInput));
    }

    #[test]
    fn silu_matches_known_values() {
        let out = silu(&[0.0, 1.0, -1.0]);
        assert_close(out[0], 0.0);
        assert_close(out[1], 0.731059); // 1 / (1 + e^-1)
        assert_close(out[2], -0.268941); // -1 / (1 + e^1)
    }

    #[test]
    fn swiglu_multiplies_silu_gate_by_up() {
        // gate=[1,-1], up=[2,3]: silu(1)*2=1.462117, silu(-1)*3=-0.806823.
        let out = swiglu(&[1.0, -1.0], &[2.0, 3.0]).expect("valid swiglu");
        assert_close(out[0], 1.462117);
        assert_close(out[1], -0.806823);
    }

    #[test]
    fn swiglu_rejects_length_mismatch() {
        let err = swiglu(&[1.0, 2.0], &[1.0]).expect_err("length mismatch");
        assert_eq!(
            err,
            MathError::LengthMismatch {
                expected: 2,
                actual: 1
            }
        );
    }

    #[test]
    fn qk_norm_normalizes_each_head_independently() {
        // Two heads of dim 2; [6,8] is 2x [3,4] so RMSNorm gives identical output.
        let out = qk_norm(&[3.0, 4.0, 6.0, 8.0], &[1.0, 1.0], 0.0, 2).expect("valid qk_norm");
        assert_close(out[0], 0.848528);
        assert_close(out[1], 1.131371);
        assert_close(out[2], 0.848528);
        assert_close(out[3], 1.131371);
    }

    #[test]
    fn qk_norm_rejects_non_multiple_length() {
        let err = qk_norm(&[1.0, 2.0, 3.0], &[1.0, 1.0], 0.0, 2).expect_err("not divisible");
        assert_eq!(err, MathError::NotDivisible { len: 3, chunk: 2 });
    }

    #[test]
    fn qk_norm_rejects_weight_length_mismatch() {
        let err = qk_norm(&[1.0, 2.0], &[1.0], 0.0, 2).expect_err("weight mismatch");
        assert_eq!(
            err,
            MathError::LengthMismatch {
                expected: 2,
                actual: 1
            }
        );
    }

    #[test]
    fn f16_to_f32_handles_normals_and_zero() {
        assert_close(f16_to_f32(0x0000), 0.0);
        assert_close(f16_to_f32(0x3C00), 1.0);
        assert_close(f16_to_f32(0x4000), 2.0);
        assert_close(f16_to_f32(0xC000), -2.0);
        assert_close(f16_to_f32(0x3800), 0.5);
    }

    #[test]
    fn f16_to_f32_handles_inf_and_nan() {
        let positive_inf = f16_to_f32(0x7C00);
        assert!(positive_inf.is_infinite() && positive_inf > 0.0);
        let negative_inf = f16_to_f32(0xFC00);
        assert!(negative_inf.is_infinite() && negative_inf < 0.0);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn dequant_f16_converts_slice() {
        let out = dequant_f16(&[0x3C00, 0x4000, 0xC000]);
        assert_close(out[0], 1.0);
        assert_close(out[1], 2.0);
        assert_close(out[2], -2.0);
    }
}
