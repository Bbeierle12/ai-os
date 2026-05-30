#![forbid(unsafe_code)]

use aios_tensor::{TensorCatalog, TensorRole};

mod forward;

pub use forward::{LayerWeights, ModelConfig, ModelError, ModelWeights, argmax, forward};

pub const CRATE_INTENT: &str = "model forward-pass orchestration";

/// Per-layer transformer-block roles. A well-formed toy manifest must expose
/// exactly one tensor of each role for every declared layer index.
pub const PER_LAYER_ROLES: [TensorRole; 9] = [
    TensorRole::AttentionNorm,
    TensorRole::AttentionQuery,
    TensorRole::AttentionKey,
    TensorRole::AttentionValue,
    TensorRole::AttentionOutput,
    TensorRole::FeedForwardNorm,
    TensorRole::FeedForwardGate,
    TensorRole::FeedForwardUp,
    TensorRole::FeedForwardDown,
];

/// Model-global roles that exist once regardless of layer count.
pub const GLOBAL_ROLES: [TensorRole; 3] = [
    TensorRole::TokenEmbedding,
    TensorRole::OutputNorm,
    TensorRole::OutputProjection,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToyModelSpec {
    pub layer_count: usize,
}

impl ToyModelSpec {
    pub const fn new(layer_count: usize) -> Self {
        Self { layer_count }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelManifest {
    pub layer_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelManifestError {
    /// The declared layer count was zero; a toy model needs at least one layer.
    EmptyLayerCount,
    /// A model-global role (token embedding, output norm, output projection)
    /// was not present the required number of times.
    MissingRequiredRole {
        role: TensorRole,
        required: usize,
        found: usize,
    },
    /// A specific declared layer is missing a required per-layer role.
    MissingLayerRole { layer: usize, role: TensorRole },
    /// A specific declared layer carries more than one tensor for the same
    /// per-layer role (e.g. both GGUF-style and HF-style names map onto it).
    DuplicateLayerRole {
        layer: usize,
        role: TensorRole,
        count: usize,
    },
    /// A per-layer tensor references a layer index outside the declared range
    /// `0..layer_count`, so the catalog disagrees with the declared layer count.
    UnexpectedLayerIndex {
        layer_index: usize,
        declared_layer_count: usize,
    },
}

pub fn validate_toy_model_manifest(
    catalog: &TensorCatalog,
    spec: ToyModelSpec,
) -> Result<ModelManifest, ModelManifestError> {
    if spec.layer_count == 0 {
        return Err(ModelManifestError::EmptyLayerCount);
    }

    for role in GLOBAL_ROLES {
        require_global_role(catalog, role, 1)?;
    }

    let coverage = collect_layer_coverage(catalog, spec.layer_count)?;
    check_layer_coverage(&coverage)?;

    Ok(ModelManifest {
        layer_count: spec.layer_count,
    })
}

fn require_global_role(
    catalog: &TensorCatalog,
    role: TensorRole,
    required: usize,
) -> Result<(), ModelManifestError> {
    let found = catalog.by_role(role).count();
    if found < required {
        return Err(ModelManifestError::MissingRequiredRole {
            role,
            required,
            found,
        });
    }

    Ok(())
}

/// Tally, per declared layer, how many tensors carry each per-layer role.
///
/// The outer index is the layer index `0..layer_count`; the inner index is the
/// position of the role within [`PER_LAYER_ROLES`]. Any per-layer tensor whose
/// parsed layer index falls outside the declared range fails closed with
/// [`ModelManifestError::UnexpectedLayerIndex`].
fn collect_layer_coverage(
    catalog: &TensorCatalog,
    layer_count: usize,
) -> Result<Vec<[usize; PER_LAYER_ROLES.len()]>, ModelManifestError> {
    let mut coverage = vec![[0_usize; PER_LAYER_ROLES.len()]; layer_count];

    for descriptor in catalog.iter() {
        let Some(slot) = per_layer_role_slot(descriptor.role()) else {
            continue;
        };
        // A per-layer role is only assigned by the classifier to block-prefixed
        // names, so the descriptor carries a layer index here.
        let Some(layer_index) = descriptor.layer_index() else {
            continue;
        };

        if layer_index >= layer_count {
            return Err(ModelManifestError::UnexpectedLayerIndex {
                layer_index,
                declared_layer_count: layer_count,
            });
        }

        coverage[layer_index][slot] += 1;
    }

    Ok(coverage)
}

/// Walk every declared layer in ascending order and require exactly one tensor
/// per per-layer role. Reports the first missing or duplicated role.
fn check_layer_coverage(
    coverage: &[[usize; PER_LAYER_ROLES.len()]],
) -> Result<(), ModelManifestError> {
    for (layer, layer_counts) in coverage.iter().enumerate() {
        for (slot, role) in PER_LAYER_ROLES.into_iter().enumerate() {
            let count = layer_counts[slot];
            if count == 0 {
                return Err(ModelManifestError::MissingLayerRole { layer, role });
            }
            if count > 1 {
                return Err(ModelManifestError::DuplicateLayerRole { layer, role, count });
            }
        }
    }

    Ok(())
}

fn per_layer_role_slot(role: TensorRole) -> Option<usize> {
    PER_LAYER_ROLES
        .iter()
        .position(|candidate| *candidate == role)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aios_tensor::{TensorCatalog, TensorDType, TensorDescriptor};

    #[test]
    fn validates_complete_one_layer_toy_manifest() {
        let catalog = one_layer_catalog();

        let manifest = validate_toy_model_manifest(&catalog, ToyModelSpec::new(1))
            .expect("complete one-layer catalog should validate");

        assert_eq!(manifest, ModelManifest { layer_count: 1 });
    }

    #[test]
    fn validates_complete_two_layer_toy_manifest() {
        let mut names = vec!["token_embd.weight", "output_norm.weight", "output.weight"];
        let layer_zero = layer_tensor_names(0);
        let layer_one = layer_tensor_names(1);
        names.extend(layer_zero.iter().map(String::as_str));
        names.extend(layer_one.iter().map(String::as_str));
        let catalog = catalog_from_names(&names);

        let manifest = validate_toy_model_manifest(&catalog, ToyModelSpec::new(2))
            .expect("complete two-layer catalog should validate");

        assert_eq!(manifest, ModelManifest { layer_count: 2 });
    }

    #[test]
    fn rejects_zero_layer_spec() {
        let catalog = one_layer_catalog();

        let err = validate_toy_model_manifest(&catalog, ToyModelSpec::new(0))
            .expect_err("zero layer spec must fail");

        assert_eq!(err, ModelManifestError::EmptyLayerCount);
    }

    #[test]
    fn rejects_catalog_missing_top_level_role() {
        let catalog = catalog_from_names(&[
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ]);

        let err = validate_toy_model_manifest(&catalog, ToyModelSpec::new(1))
            .expect_err("missing token embedding must fail");

        assert_eq!(
            err,
            ModelManifestError::MissingRequiredRole {
                role: TensorRole::TokenEmbedding,
                required: 1,
                found: 0
            }
        );
    }

    #[test]
    fn reports_missing_role_in_specific_layer() {
        // Layer 0 is complete; layer 1 is missing only its feed-forward down
        // tensor. The diagnostic must name layer 1, not a global count.
        let mut names = vec!["token_embd.weight", "output_norm.weight", "output.weight"];
        let layer_zero = layer_tensor_names(0);
        names.extend(layer_zero.iter().map(String::as_str));
        let mut layer_one = layer_tensor_names(1);
        layer_one.retain(|name| !name.ends_with("ffn_down.weight"));
        names.extend(layer_one.iter().map(String::as_str));
        let catalog = catalog_from_names(&names);

        let err = validate_toy_model_manifest(&catalog, ToyModelSpec::new(2))
            .expect_err("layer 1 missing ffn_down must fail");

        assert_eq!(
            err,
            ModelManifestError::MissingLayerRole {
                layer: 1,
                role: TensorRole::FeedForwardDown,
            }
        );
    }

    #[test]
    fn rejects_duplicate_role_within_one_layer() {
        // GGUF-style and HF-style query names both classify to AttentionQuery
        // for layer 0, so the layer carries two tensors for one role.
        let catalog = catalog_from_names(&[
            "token_embd.weight",
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
        ]);

        let err = validate_toy_model_manifest(&catalog, ToyModelSpec::new(1))
            .expect_err("duplicate query role in layer 0 must fail");

        assert_eq!(
            err,
            ModelManifestError::DuplicateLayerRole {
                layer: 0,
                role: TensorRole::AttentionQuery,
                count: 2,
            }
        );
    }

    #[test]
    fn rejects_layer_index_beyond_declared_count() {
        // A complete single layer's worth of roles, but tagged as layer 1 while
        // the spec declares one layer (valid indices: {0}).
        let mut names = vec!["token_embd.weight", "output_norm.weight", "output.weight"];
        let layer_one = layer_tensor_names(1);
        names.extend(layer_one.iter().map(String::as_str));
        let catalog = catalog_from_names(&names);

        let err = validate_toy_model_manifest(&catalog, ToyModelSpec::new(1))
            .expect_err("layer index 1 under a 1-layer spec must fail");

        assert_eq!(
            err,
            ModelManifestError::UnexpectedLayerIndex {
                layer_index: 1,
                declared_layer_count: 1,
            }
        );
    }

    #[test]
    fn rejects_two_layer_spec_when_only_one_layer_present() {
        // One layer's worth of roles cannot satisfy a two-layer spec: layer 1
        // is entirely absent, surfaced as the first missing per-layer role.
        let catalog = one_layer_catalog();

        let err = validate_toy_model_manifest(&catalog, ToyModelSpec::new(2))
            .expect_err("one-layer catalog must not satisfy two-layer spec");

        assert_eq!(
            err,
            ModelManifestError::MissingLayerRole {
                layer: 1,
                role: TensorRole::AttentionNorm,
            }
        );
    }

    fn one_layer_catalog() -> TensorCatalog {
        let mut names = vec!["token_embd.weight", "output_norm.weight", "output.weight"];
        let layer_zero = layer_tensor_names(0);
        names.extend(layer_zero.iter().map(String::as_str));
        catalog_from_names(&names)
    }

    /// The nine GGUF-style per-layer tensor names for a given layer index.
    fn layer_tensor_names(layer: usize) -> Vec<String> {
        [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ]
        .iter()
        .map(|suffix| format!("blk.{layer}.{suffix}"))
        .collect()
    }

    fn catalog_from_names(names: &[&str]) -> TensorCatalog {
        let mut tensors = Vec::new();
        for (index, name) in names.iter().copied().enumerate() {
            let start = index * 4;
            tensors.push(
                TensorDescriptor::new(name.to_owned(), TensorDType::F32, vec![1], start..start + 4)
                    .expect("test descriptor should build"),
            );
        }
        TensorCatalog::new(tensors).expect("test catalog should build")
    }
}
