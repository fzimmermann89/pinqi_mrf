"""Pydantic configuration schemas for PINQI-MRF."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConfigModel(BaseModel):
    """Base for immutable configuration with documented, validated fields."""

    model_config = ConfigDict(
        extra='forbid',
        frozen=True,
        use_attribute_docstrings=True,
        validate_default=True,
    )


class AcquisitionConfig(ConfigModel):
    """Acquisition, subspace, and signal-model settings."""

    reference_dictionary: Path | None = None
    """Optional DELICS reference dictionary ``.mat`` path."""

    n_subspace_coefficients: int = Field(default=10, ge=1)
    """Number of temporal SVD subspace coefficients."""

    image_size: int = Field(default=256, ge=1)
    """In-plane square reconstruction matrix size."""

    n_readout_samples: int = Field(default=256, ge=1)
    """Number of readout samples per radial spoke."""

    n_coils: int = Field(default=12, ge=1)
    """Number of receive coils before optional compression."""

    n_compressed_coils: int | None = Field(default=8, ge=1)
    """Optional coil count after PCA compression."""

    n_timepoints: int | None = Field(default=None, ge=1)
    """Optional leading number of time points / spokes to retain."""

    relaxation_bounds: tuple[tuple[float, float], ...] = ((0.1, 4.0), (0.01, 2.5))
    """Physical ``(min, max)`` relaxation-time bounds in seconds."""

    parameter_ranges: tuple[tuple[float, float, int], ...] = ((-0.995, 0.995, 240), (-0.995, 0.995, 200))
    """Normalized log-time lookup grid ``(min, max, n_steps)`` per relaxation parameter."""

    use_density_compensation: bool = False
    """Apply radial density compensation in the normal equations."""

    weight_scaling: bool = True
    """Normalize linear-system operators by their estimated spectral norm."""

    @model_validator(mode='after')
    def _validate_coils(self) -> 'AcquisitionConfig':
        """Require compressed coil count not to exceed total coil count."""
        if self.effective_coils > self.n_coils:
            raise ValueError('n_compressed_coils must not exceed n_coils.')
        return self

    @property
    def effective_coils(self) -> int:
        """Return the effective number of coils after optional compression."""
        return self.n_compressed_coils or self.n_coils


class CSMConfig(ConfigModel):
    """Coil sensitivity estimation settings."""

    use_ground_truth: bool = False
    """Use ground-truth CSMs on synthetic batches instead of estimating them."""

    estimation_iterations: int = Field(default=10, ge=1)
    """Number of Inati power iterations."""

    estimation_smoothing_width: int = Field(default=11, ge=1)
    """Inati spatial smoothing kernel width."""

    extrapolate: bool = True
    """Extrapolate Inati CSM estimates outside the high-signal region."""


class EMAConfig(ConfigModel):
    """Exponential moving average weight-tracking settings."""

    eval: bool = True
    """Use EMA weights during validation and inference."""

    decay: float = Field(default=0.997, ge=0.0, le=1.0)
    """Exponential moving average decay factor."""

    update_interval: int = Field(default=1, ge=1)
    """Number of optimizer steps between EMA updates."""


class OptimizerConfig(ConfigModel):
    """Optimizer and learning-rate schedule settings."""

    lr: float = Field(default=3.0e-4, ge=0.0)
    """Base AdamW learning rate."""

    scalar_lr_multiplier: float = Field(default=5.0, ge=0.0)
    """Learning-rate multiplier for scalar regularization weights."""

    lr_schedule: Literal['onecycle', 'warmup_constant'] = 'onecycle'
    """Learning-rate schedule type."""

    adam_beta1: float | None = Field(default=None, ge=0.0, lt=1.0)
    """Optional fixed AdamW beta1; disables momentum cycling in OneCycleLR when set."""

    weight_decay: float = Field(default=1e-3, ge=0.0)
    """AdamW weight decay for network parameters."""


class LossConfig(ConfigModel):
    """Supervised parameter-map loss settings."""

    weights: tuple[float, ...] = (0.2, 0.1, 0.1, 0.8)
    """Per-iteration loss weights."""

    relaxation_loss: Literal['log_l2', 'log_l1', 'physical_l1', 'hybrid'] = 'log_l2'
    """Base loss applied to relaxation-time maps."""

    t2_weight: float = Field(default=1.0, gt=0.0)
    """Relative weight on T2 loss terms."""

    l1_weight: float = Field(default=0.1, ge=0.0)
    """Optional auxiliary L1 loss weight on final normalized relaxation maps."""

    ssim_weight: float = Field(default=0.0, ge=0.0)
    """Optional auxiliary SSIM loss weight on final relaxation maps."""

    image_loss_weight: float = Field(default=0.0, ge=0.0)
    """Optional weight on normalized subspace image L1 loss against full-frame projections."""


class PINQIModelConfig(ConfigModel):
    """Architecture and unrolled-solver settings for PINQI."""

    parameter_prior: Literal['image', 'map'] = 'map'
    """Input to the parameter U-Net: previous parameter maps ('map') or subspace images ('image')."""

    spatial_regularization: bool = True
    """Predict bounded voxel-wise multipliers for image-prior and parameter-prior weights."""

    spatial_regularization_bound: float = Field(default=5.0, gt=1.0)
    """Maximum multiplier B for spatial weights in [1/B, B]."""

    per_mode_regularization: bool = False
    """Learn per-subspace-mode scalar multipliers on image and signal-coupling CG weights."""

    cross_mode_attention: bool = False
    """Apply cross-mode self-attention at the two coarsest image U-Net skip connections."""

    n_iterations: int = Field(default=4, ge=1)
    """Number of unrolled PINQI iterations."""

    n_features_parameter_net: tuple[int, ...] = (64, 128, 192, 256)
    """Feature widths of the parameter U-Net."""

    n_features_image_net: tuple[int, ...] = (48, 64, 96, 128)
    """Feature widths of the image U-Net."""

    nonlinear_solver_batch_size: int = Field(default=8192, ge=1)
    """Voxels per chunk during differentiable dictionary matching."""

    normalize_inputs: bool = True
    """Scale coefficient images by their 95th-percentile norm before unrolling."""

    phase_normalize_inputs: bool = True
    """Rotate dominant low-resolution coefficient phase to real-positive."""

    phase_normalization_shape: tuple[int, int] = (32, 32)
    """Low-resolution matrix size for smooth phase estimation."""

    initial_cg_iterations: int = Field(default=20, ge=1)
    """CG iterations for the initial subspace reconstruction."""

    initial_cg_regularization: float = Field(default=1e-2, ge=0.0)
    """Tikhonov regularization for the initial CG solve."""

    image_cg_iterations: int = Field(default=20, ge=1)
    """Maximum CG iterations per unrolled image update."""

    image_cg_tolerance: float = Field(default=1e-5, ge=0.0)
    """Relative residual tolerance for the image CG solver."""

    csm_refinement_iterations: tuple[int, ...] = ()
    """Zero-based iteration indices at which to refine CSMs."""

    csm_refinement_shape: tuple[int, int] = (64, 64)
    """Low-resolution matrix size for CSM refinement."""

    csm_refinement_weight: float = Field(default=1e-2, ge=0.0)
    """Tikhonov weight for CSM refinement."""

    csm_refinement_cg_iterations: int = Field(default=10, ge=1)
    """CG iterations for CSM refinement."""

    use_image_net: bool = True
    """Enable the image-space U-Net prior."""

    use_parameter_net: bool = True
    """Enable the parameter-space U-Net prior."""

    use_dictionary_match: bool = True
    """Refine parameter estimates with differentiable dictionary matching."""

    use_signal_feedback: bool = True
    """Feed synthesized parameter signals back into subsequent image updates."""

    share_parameter_net: bool = True
    """Share parameter-network weights across iterations."""
