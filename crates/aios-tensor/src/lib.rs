#![forbid(unsafe_code)]

mod math;

pub use math::{
    MathError, dequant_f16, f16_to_f32, matvec, qk_norm, rms_norm, rope, silu, softmax, swiglu,
};

use core::ops::Range;

pub const CRATE_INTENT: &str = "tensor metadata and scalar math helpers";
pub const MAX_TENSOR_DIMS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    F32,
    F16,
}

impl TensorDType {
    pub const fn bytes_per_element(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    TokenEmbedding,
    OutputNorm,
    OutputProjection,
    AttentionNorm,
    AttentionQuery,
    AttentionKey,
    AttentionValue,
    AttentionOutput,
    FeedForwardNorm,
    FeedForwardGate,
    FeedForwardUp,
    FeedForwardDown,
    Unknown,
}

pub fn classify_tensor_role(name: &str) -> TensorRole {
    match name {
        "token_embd.weight" | "model.embed_tokens.weight" => TensorRole::TokenEmbedding,
        "output_norm.weight" | "model.norm.weight" => TensorRole::OutputNorm,
        "output.weight" | "lm_head.weight" => TensorRole::OutputProjection,
        _ => classify_block_tensor_role(name),
    }
}

fn classify_block_tensor_role(name: &str) -> TensorRole {
    let Some(suffix) = block_tensor_suffix(name) else {
        return TensorRole::Unknown;
    };

    match suffix {
        "attn_norm.weight" | "input_layernorm.weight" => TensorRole::AttentionNorm,
        "attn_q.weight" | "self_attn.q_proj.weight" => TensorRole::AttentionQuery,
        "attn_k.weight" | "self_attn.k_proj.weight" => TensorRole::AttentionKey,
        "attn_v.weight" | "self_attn.v_proj.weight" => TensorRole::AttentionValue,
        "attn_output.weight" | "self_attn.o_proj.weight" => TensorRole::AttentionOutput,
        "ffn_norm.weight" | "post_attention_layernorm.weight" => TensorRole::FeedForwardNorm,
        "ffn_gate.weight" | "mlp.gate_proj.weight" => TensorRole::FeedForwardGate,
        "ffn_up.weight" | "mlp.up_proj.weight" => TensorRole::FeedForwardUp,
        "ffn_down.weight" | "mlp.down_proj.weight" => TensorRole::FeedForwardDown,
        _ => TensorRole::Unknown,
    }
}

/// Classify the transformer-block layer index a tensor name belongs to.
///
/// Recovers the numeric index from `blk.<n>.…` (GGUF-style) or
/// `model.layers.<n>.…` (HF-style) names. Returns `None` for top-level or
/// unrecognized names, and best-effort `None` when the index segment is not a
/// base-10 integer.
pub fn classify_tensor_layer_index(name: &str) -> Option<usize> {
    let (index_str, _) = block_tensor_parts(name)?;
    index_str.parse::<usize>().ok()
}

fn block_tensor_suffix(name: &str) -> Option<&str> {
    block_tensor_parts(name).map(|(_, suffix)| suffix)
}

/// Split a block tensor name into its `(index, suffix)` segments, e.g.
/// `blk.3.attn_q.weight` -> `("3", "attn_q.weight")`. The index segment is
/// returned unparsed so role classification stays independent of index syntax.
fn block_tensor_parts(name: &str) -> Option<(&str, &str)> {
    let rest = name
        .strip_prefix("blk.")
        .or_else(|| name.strip_prefix("model.layers."))?;
    let (index_str, suffix) = rest.split_once('.')?;

    if suffix.is_empty() {
        None
    } else {
        Some((index_str, suffix))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorShape {
    dimensions: Vec<u64>,
    element_count: u64,
}

impl TensorShape {
    pub fn new(dimensions: Vec<u64>) -> Result<Self, TensorError> {
        if dimensions.len() > MAX_TENSOR_DIMS {
            return Err(TensorError::TooManyDimensions {
                dimensions: dimensions.len(),
            });
        }

        let mut element_count = 1_u64;
        for (dimension_index, dimension) in dimensions.iter().copied().enumerate() {
            if dimension == 0 {
                return Err(TensorError::ZeroDimension { dimension_index });
            }
            element_count =
                element_count
                    .checked_mul(dimension)
                    .ok_or(TensorError::ElementCountOverflow {
                        dimensions: dimensions.clone(),
                    })?;
        }

        Ok(Self {
            dimensions,
            element_count,
        })
    }

    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    pub const fn element_count(&self) -> u64 {
        self.element_count
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    name: String,
    dtype: TensorDType,
    shape: TensorShape,
    byte_range: Range<usize>,
    role: TensorRole,
    layer_index: Option<usize>,
}

impl TensorDescriptor {
    pub fn new(
        name: String,
        dtype: TensorDType,
        dimensions: Vec<u64>,
        byte_range: Range<usize>,
    ) -> Result<Self, TensorError> {
        let shape = TensorShape::new(dimensions)?;
        validate_byte_range(dtype, &shape, &byte_range)?;

        Ok(Self {
            role: classify_tensor_role(&name),
            layer_index: classify_tensor_layer_index(&name),
            name,
            dtype,
            shape,
            byte_range,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub const fn dtype(&self) -> TensorDType {
        self.dtype
    }

    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    pub fn byte_range(&self) -> Range<usize> {
        self.byte_range.clone()
    }

    pub const fn role(&self) -> TensorRole {
        self.role
    }

    /// The transformer-block layer index this tensor belongs to, or `None` for
    /// model-global (token embedding, output norm/projection) and unrecognized
    /// tensor names.
    pub const fn layer_index(&self) -> Option<usize> {
        self.layer_index
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TensorCatalog {
    tensors: Vec<TensorDescriptor>,
}

impl TensorCatalog {
    pub fn new(tensors: Vec<TensorDescriptor>) -> Result<Self, TensorError> {
        for (first_index, first) in tensors.iter().enumerate() {
            for second in &tensors[first_index + 1..] {
                if first.name == second.name {
                    return Err(TensorError::DuplicateTensorName {
                        name: first.name.clone(),
                    });
                }
            }
        }

        Ok(Self { tensors })
    }

    pub fn get(&self, name: &str) -> Option<&TensorDescriptor> {
        self.tensors.iter().find(|tensor| tensor.name == name)
    }

    pub fn by_role(&self, role: TensorRole) -> impl Iterator<Item = &TensorDescriptor> {
        self.tensors
            .iter()
            .filter(move |tensor| tensor.role == role)
    }

    pub fn iter(&self) -> impl Iterator<Item = &TensorDescriptor> {
        self.tensors.iter()
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    TooManyDimensions {
        dimensions: usize,
    },
    ZeroDimension {
        dimension_index: usize,
    },
    ElementCountOverflow {
        dimensions: Vec<u64>,
    },
    ByteSizeOverflow {
        element_count: u64,
        bytes_per_element: u64,
    },
    InvalidByteRange {
        start: usize,
        end: usize,
    },
    ByteRangeSizeMismatch {
        expected: usize,
        actual: usize,
    },
    DuplicateTensorName {
        name: String,
    },
}

fn validate_byte_range(
    dtype: TensorDType,
    shape: &TensorShape,
    byte_range: &Range<usize>,
) -> Result<(), TensorError> {
    if byte_range.end < byte_range.start {
        return Err(TensorError::InvalidByteRange {
            start: byte_range.start,
            end: byte_range.end,
        });
    }

    let expected_bytes = shape
        .element_count()
        .checked_mul(dtype.bytes_per_element())
        .ok_or(TensorError::ByteSizeOverflow {
            element_count: shape.element_count(),
            bytes_per_element: dtype.bytes_per_element(),
        })?;
    let expected_bytes =
        usize::try_from(expected_bytes).map_err(|_| TensorError::ByteSizeOverflow {
            element_count: shape.element_count(),
            bytes_per_element: dtype.bytes_per_element(),
        })?;
    let actual_bytes =
        byte_range
            .end
            .checked_sub(byte_range.start)
            .ok_or(TensorError::InvalidByteRange {
                start: byte_range.start,
                end: byte_range.end,
            })?;

    if actual_bytes != expected_bytes {
        return Err(TensorError::ByteRangeSizeMismatch {
            expected: expected_bytes,
            actual: actual_bytes,
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_records_metadata_without_data_buffer() {
        let descriptor = TensorDescriptor::new(
            "blk.0.weight".to_owned(),
            TensorDType::F32,
            vec![2, 2],
            64..80,
        )
        .expect("valid descriptor should build");

        assert_eq!(descriptor.name(), "blk.0.weight");
        assert_eq!(descriptor.dtype(), TensorDType::F32);
        assert_eq!(descriptor.shape().dimensions(), &[2, 2]);
        assert_eq!(descriptor.shape().element_count(), 4);
        assert_eq!(descriptor.byte_range(), 64..80);
        assert_eq!(descriptor.role(), TensorRole::Unknown);
        // `blk.0.weight` is block-prefixed but carries an unrecognized suffix:
        // the layer index is still recovered even though the role is Unknown.
        assert_eq!(descriptor.layer_index(), Some(0));
    }

    #[test]
    fn classifier_recovers_layer_index_independent_of_role() {
        assert_eq!(classify_tensor_layer_index("blk.7.attn_q.weight"), Some(7));
        assert_eq!(
            classify_tensor_layer_index("model.layers.12.mlp.down_proj.weight"),
            Some(12)
        );
        // Model-global tensors belong to no layer.
        assert_eq!(classify_tensor_layer_index("token_embd.weight"), None);
        assert_eq!(classify_tensor_layer_index("output.weight"), None);
        // Non-numeric and non-block names yield no index.
        assert_eq!(classify_tensor_layer_index("blk.x.attn_q.weight"), None);
        assert_eq!(classify_tensor_layer_index("not_a_layer.weight"), None);
    }

    #[test]
    fn descriptor_carries_layer_index_for_block_tensors() {
        let descriptor = TensorDescriptor::new(
            "blk.3.attn_q.weight".to_owned(),
            TensorDType::F16,
            vec![2],
            0..4,
        )
        .expect("block descriptor should build");

        assert_eq!(descriptor.role(), TensorRole::AttentionQuery);
        assert_eq!(descriptor.layer_index(), Some(3));
    }

    #[test]
    fn role_classifier_recognizes_top_level_qwen_style_names() {
        assert_eq!(
            classify_tensor_role("token_embd.weight"),
            TensorRole::TokenEmbedding
        );
        assert_eq!(
            classify_tensor_role("model.embed_tokens.weight"),
            TensorRole::TokenEmbedding
        );
        assert_eq!(
            classify_tensor_role("output_norm.weight"),
            TensorRole::OutputNorm
        );
        assert_eq!(
            classify_tensor_role("model.norm.weight"),
            TensorRole::OutputNorm
        );
        assert_eq!(
            classify_tensor_role("output.weight"),
            TensorRole::OutputProjection
        );
        assert_eq!(
            classify_tensor_role("lm_head.weight"),
            TensorRole::OutputProjection
        );
    }

    #[test]
    fn role_classifier_recognizes_block_qwen_style_names() {
        let cases = [
            ("blk.0.attn_norm.weight", TensorRole::AttentionNorm),
            ("blk.0.attn_q.weight", TensorRole::AttentionQuery),
            ("blk.0.attn_k.weight", TensorRole::AttentionKey),
            ("blk.0.attn_v.weight", TensorRole::AttentionValue),
            ("blk.0.attn_output.weight", TensorRole::AttentionOutput),
            ("blk.0.ffn_norm.weight", TensorRole::FeedForwardNorm),
            ("blk.0.ffn_gate.weight", TensorRole::FeedForwardGate),
            ("blk.0.ffn_up.weight", TensorRole::FeedForwardUp),
            ("blk.0.ffn_down.weight", TensorRole::FeedForwardDown),
        ];

        for (name, role) in cases {
            assert_eq!(classify_tensor_role(name), role);
        }
    }

    #[test]
    fn role_classifier_recognizes_hf_qwen_style_names() {
        let cases = [
            (
                "model.layers.0.input_layernorm.weight",
                TensorRole::AttentionNorm,
            ),
            (
                "model.layers.0.self_attn.q_proj.weight",
                TensorRole::AttentionQuery,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                TensorRole::AttentionKey,
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                TensorRole::AttentionValue,
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                TensorRole::AttentionOutput,
            ),
            (
                "model.layers.0.post_attention_layernorm.weight",
                TensorRole::FeedForwardNorm,
            ),
            (
                "model.layers.0.mlp.gate_proj.weight",
                TensorRole::FeedForwardGate,
            ),
            (
                "model.layers.0.mlp.up_proj.weight",
                TensorRole::FeedForwardUp,
            ),
            (
                "model.layers.0.mlp.down_proj.weight",
                TensorRole::FeedForwardDown,
            ),
        ];

        for (name, role) in cases {
            assert_eq!(classify_tensor_role(name), role);
        }
    }

    #[test]
    fn role_classifier_leaves_unrecognized_names_unknown() {
        assert_eq!(classify_tensor_role("blk.0.weight"), TensorRole::Unknown);
        assert_eq!(
            classify_tensor_role("model.layers.0.unknown.weight"),
            TensorRole::Unknown
        );
        assert_eq!(
            classify_tensor_role("not_a_layer.attn_q.weight"),
            TensorRole::Unknown
        );
    }

    #[test]
    fn shape_rejects_too_many_dimensions() {
        let err = TensorShape::new(vec![1, 2, 3, 4, 5]).expect_err("five dims must fail");

        assert_eq!(err, TensorError::TooManyDimensions { dimensions: 5 });
    }

    #[test]
    fn shape_rejects_zero_dimension() {
        let err = TensorShape::new(vec![2, 0]).expect_err("zero dimension must fail");

        assert_eq!(err, TensorError::ZeroDimension { dimension_index: 1 });
    }

    #[test]
    fn descriptor_rejects_byte_range_size_mismatch() {
        let err = TensorDescriptor::new("weight".to_owned(), TensorDType::F32, vec![2, 2], 0..12)
            .expect_err("short range must fail");

        assert_eq!(
            err,
            TensorError::ByteRangeSizeMismatch {
                expected: 16,
                actual: 12
            }
        );
    }

    #[test]
    fn catalog_rejects_duplicate_names() {
        let first = TensorDescriptor::new("weight".to_owned(), TensorDType::F16, vec![2], 0..4)
            .expect("first descriptor should build");
        let second = TensorDescriptor::new("weight".to_owned(), TensorDType::F16, vec![2], 4..8)
            .expect("second descriptor should build");

        let err = TensorCatalog::new(vec![first, second]).expect_err("duplicate names must fail");

        assert_eq!(
            err,
            TensorError::DuplicateTensorName {
                name: "weight".to_owned()
            }
        );
    }

    #[test]
    fn catalog_finds_descriptor_by_name() {
        let descriptor =
            TensorDescriptor::new("weight".to_owned(), TensorDType::F16, vec![2], 0..4)
                .expect("descriptor should build");
        let catalog = TensorCatalog::new(vec![descriptor]).expect("catalog should build");

        assert!(catalog.get("missing").is_none());
        assert_eq!(
            catalog.get("weight").map(TensorDescriptor::byte_range),
            Some(0..4)
        );
        assert_eq!(catalog.len(), 1);
        assert!(!catalog.is_empty());
        assert_eq!(catalog.iter().count(), 1);
    }

    #[test]
    fn catalog_filters_descriptors_by_role() {
        let query = TensorDescriptor::new(
            "blk.0.attn_q.weight".to_owned(),
            TensorDType::F16,
            vec![2],
            0..4,
        )
        .expect("query descriptor should build");
        let key = TensorDescriptor::new(
            "blk.0.attn_k.weight".to_owned(),
            TensorDType::F16,
            vec![2],
            4..8,
        )
        .expect("key descriptor should build");
        let unknown = TensorDescriptor::new(
            "blk.0.raw.weight".to_owned(),
            TensorDType::F16,
            vec![2],
            8..12,
        )
        .expect("unknown descriptor should build");
        let catalog = TensorCatalog::new(vec![query, key, unknown]).expect("catalog should build");

        let query_names = catalog
            .by_role(TensorRole::AttentionQuery)
            .map(TensorDescriptor::name)
            .collect::<Vec<_>>();
        let unknown_names = catalog
            .by_role(TensorRole::Unknown)
            .map(TensorDescriptor::name)
            .collect::<Vec<_>>();

        assert_eq!(query_names, vec!["blk.0.attn_q.weight"]);
        assert_eq!(unknown_names, vec!["blk.0.raw.weight"]);
    }
}
