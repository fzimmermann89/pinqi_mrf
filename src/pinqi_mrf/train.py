"""Shared training infrastructure for PINQI-MRF Lightning modules."""

import copy
import gc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, ClassVar, TypeVar, cast

import cmap
import einops
import lightning.pytorch as pl
import matplotlib.pyplot as plt
import mr2
import torch
import wandb
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from mr2.operators.NonUniformFastFourierOp import SubspaceNonUniformFastFourierOpGramOp

from pinqi_mrf.acquisition import AcquisitionData, create_radial_trajectory
from pinqi_mrf.baseline import BaselineReconstruction
from pinqi_mrf.config import (
    AcquisitionConfig,
    ConfigModel,
    CSMConfig,
    EMAConfig,
    LossConfig,
    OptimizerConfig,
    PINQIModelConfig,
)
from pinqi_mrf.data import BatchType, DelicsRadialReferenceBatch, ValidationLoaderType
from pinqi_mrf.losses import ssim_loss
from pinqi_mrf.metrics import MapMetrics, evaluate_map, parameter_mask
from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.pinqi import PINQI, ParameterTuple
from pinqi_mrf.plotting import (
    T1_DISPLAY_RANGE,
    T2_DISPLAY_RANGE,
    head_mask,
    make_m0_figure,
    make_relaxation_time_figure,
)
from pinqi_mrf.signal_models import ReleasedDelics, SubspaceLookup
from pinqi_mrf.white_kspace_subspace_rhs_sampler import WhiteKspaceSubspaceRhsNoiseSampler

M0_LOSS_WEIGHT = 0.5


@dataclass
class RelaxationTimeValidationResult:
    """Validation metrics and maps for one relaxation-time map."""

    target: torch.Tensor
    baseline: torch.Tensor
    prediction: torch.Tensor
    metrics: MapMetrics
    baseline_metrics: MapMetrics

    def export_scores(self, *, baseline: bool = False) -> dict[str, float]:
        """Return per-slice summary scores for PINQI or the CG baseline."""
        return (self.baseline_metrics if baseline else self.metrics).export_scores()


@dataclass
class ParameterValidationResult:
    """Shared parameter-validation outputs used for logging and figures."""

    t1: RelaxationTimeValidationResult
    t2: RelaxationTimeValidationResult
    metric_mask: torch.Tensor


@dataclass
class ValidationFigureData:
    """Cached validation outputs for epoch-end figure logging."""

    target_m0: torch.Tensor
    baseline_m0: torch.Tensor
    prediction_m0: torch.Tensor
    target_t1: torch.Tensor
    baseline_t1: torch.Tensor
    prediction_t1: torch.Tensor
    target_t2: torch.Tensor
    baseline_t2: torch.Tensor
    prediction_t2: torch.Tensor
    mask: torch.Tensor


ConfigT = TypeVar('ConfigT', bound=ConfigModel)


def _resolve_config(config_type: type[ConfigT], value: ConfigT | Mapping[str, Any] | None) -> ConfigT:
    if value is None:
        return config_type()
    if isinstance(value, config_type):
        return value
    return config_type.model_validate(value)


DEFAULT_ACQUISITION = AcquisitionConfig()
DEFAULT_PINQI = PINQIModelConfig()
DEFAULT_CSM = CSMConfig()
DEFAULT_EMA = EMAConfig()
DEFAULT_OPTIMIZER = OptimizerConfig()
DEFAULT_LOSS = LossConfig()


class BaseModule(pl.LightningModule):
    """Shared reconstruction plumbing for PINQI-MRF training regimes."""

    hparams: Any
    reconstruction_type: ClassVar[type[PINQI]] = PINQI
    _parameter_mask = staticmethod(parameter_mask)

    def __init__(
        self,
        *,
        acquisition: AcquisitionConfig = DEFAULT_ACQUISITION,
        pinqi: PINQIModelConfig = DEFAULT_PINQI,
        csm: CSMConfig = DEFAULT_CSM,
        ema: EMAConfig = DEFAULT_EMA,
        optimizer: OptimizerConfig = DEFAULT_OPTIMIZER,
        loss: LossConfig = DEFAULT_LOSS,
        signalmodel: mr2.operators.SignalModel | None = None,
    ) -> None:
        """Initialize the shared reconstruction state."""
        super().__init__()
        self.acquisition_config = _resolve_config(AcquisitionConfig, acquisition)
        self.pinqi_config = _resolve_config(PINQIModelConfig, pinqi)
        self.csm_config = _resolve_config(CSMConfig, csm)
        self.ema_config = _resolve_config(EMAConfig, ema)
        self.optimizer_config = _resolve_config(OptimizerConfig, optimizer)
        self.loss_config = _resolve_config(LossConfig, loss)
        self.save_hyperparameters(
            {
                'acquisition': self.acquisition_config.model_dump(mode='json'),
                'pinqi': self.pinqi_config.model_dump(mode='json'),
                'csm': self.csm_config.model_dump(mode='json'),
                'ema': self.ema_config.model_dump(mode='json'),
                'optimizer': self.optimizer_config.model_dump(mode='json'),
                'loss': self.loss_config.model_dump(mode='json'),
            }
        )
        if self.acquisition_config.reference_dictionary is not None:
            signalmodel = ReleasedDelics(self.acquisition_config.reference_dictionary)
        self.parameter_transform = LogRelaxationTransform(bounds=self.acquisition_config.relaxation_bounds)
        self.signalmodel = SubspaceLookup(
            signalmodel=signalmodel or mr2.operators.models.NeuroMRF(),
            n_subspace_coefficients=self.acquisition_config.n_subspace_coefficients,
            parameter_transform=self.parameter_transform,
            parameter_ranges=self.acquisition_config.parameter_ranges,
            n_timepoints=self.acquisition_config.n_timepoints,
        )
        if self.n_compressed_coils > self.acquisition_config.n_coils:
            raise ValueError('n_compressed_coils must not exceed n_coils.')
        self.matrix_size = mr2.data.SpatialDimension(
            1, self.acquisition_config.image_size, self.acquisition_config.image_size
        )
        self.acquisition = create_radial_trajectory(
            n_spokes=self.signalmodel.n_timepoints,
            n_readout_samples=self.acquisition_config.n_readout_samples,
        )
        self.pinqi = self.reconstruction_type(
            signalmodel=self.signalmodel,
            n_subspace_coefficients=self.acquisition_config.n_subspace_coefficients,
            n_iterations=self.pinqi_config.n_iterations,
            n_features_parameter_net=self.pinqi_config.n_features_parameter_net,
            n_features_image_net=self.pinqi_config.n_features_image_net,
            csm_refinement_iterations=self.pinqi_config.csm_refinement_iterations,
            csm_refinement_shape=self.pinqi_config.csm_refinement_shape,
            csm_refinement_weight=self.pinqi_config.csm_refinement_weight,
            csm_refinement_cg_iterations=self.pinqi_config.csm_refinement_cg_iterations,
            phase_normalize_inputs=self.pinqi_config.phase_normalize_inputs,
            phase_normalization_shape=self.pinqi_config.phase_normalization_shape,
            initial_cg_iterations=self.pinqi_config.initial_cg_iterations,
            initial_cg_regularization=self.pinqi_config.initial_cg_regularization,
            image_cg_iterations=self.pinqi_config.image_cg_iterations,
            image_cg_tolerance=self.pinqi_config.image_cg_tolerance,
            parameter_ranges=self.acquisition_config.parameter_ranges,
            nonlinear_solver_batch_size=self.pinqi_config.nonlinear_solver_batch_size,
            weight_scaling=self.acquisition_config.weight_scaling,
            normalize_inputs=self.pinqi_config.normalize_inputs,
            use_image_net=self.pinqi_config.use_image_net,
            use_parameter_net=self.pinqi_config.use_parameter_net,
            use_dictionary_match=self.pinqi_config.use_dictionary_match,
            use_signal_feedback=self.pinqi_config.use_signal_feedback,
            share_parameter_net=self.pinqi_config.share_parameter_net,
        )
        self.pinqi_ema = copy.deepcopy(self.pinqi)
        self.pinqi_ema.requires_grad_(False)
        self.pinqi_ema.eval()
        self.baseline = BaselineReconstruction(
            signalmodel=self.signalmodel,
            parameter_ranges=self.acquisition_config.parameter_ranges,
            nonlinear_solver_batch_size=self.pinqi_config.nonlinear_solver_batch_size,
        )
        self.validation_step_outputs: dict[str, list[ValidationFigureData]] = {}
        self.subspace_gram: SubspaceNonUniformFastFourierOpGramOp | None = None
        self.subspace_gram_scale: torch.Tensor | None = None
        self.noise_sampler: WhiteKspaceSubspaceRhsNoiseSampler | None = None

    def on_save_checkpoint(self, checkpoint: dict[str, object]) -> None:
        """Omit runtime acquisition caches from saved checkpoints."""
        state_dict = checkpoint.get('state_dict')
        if isinstance(state_dict, dict):
            for key in tuple(state_dict):
                if key.startswith(('subspace_gram.', 'noise_sampler.', 'current_subspace_gram_in.')):
                    del state_dict[key]

    def on_load_checkpoint(self, checkpoint: dict[str, object]) -> None:
        """Discard runtime acquisition caches and backfill EMA weights if missing."""
        state_dict = checkpoint.get('state_dict')
        if isinstance(state_dict, dict):
            for key in tuple(state_dict):
                if key.startswith(('subspace_gram.', 'noise_sampler.', 'current_subspace_gram_in.')):
                    del state_dict[key]
            if not any(key.startswith('pinqi_ema.') for key in state_dict):
                state_dict.update(
                    {
                        key.replace('pinqi.', 'pinqi_ema.', 1): value
                        for key, value in state_dict.items()
                        if key.startswith('pinqi.')
                    }
                )

    @property
    def n_compressed_coils(self) -> int:
        """Return the effective number of coils after optional compression."""
        return self.acquisition_config.effective_coils

    def on_fit_start(self) -> None:
        """Create fixed acquisition operators on the training device."""
        self.setup_acquisition()

    def on_validation_start(self) -> None:
        """Create fixed acquisition operators for standalone validation."""
        gc.collect()
        torch.cuda.empty_cache()
        self.setup_acquisition()

    def on_validation_epoch_start(self) -> None:
        """Reset validation figure buffers at the start of each validation epoch."""
        self.validation_step_outputs.clear()

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        """Run an optimizer update and update EMA weights at the configured interval."""
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        if (self.global_step + 1) % self.ema_config.update_interval:
            return
        with torch.no_grad():
            student_state = self.pinqi.state_dict()
            ema_state = self.pinqi_ema.state_dict()
            for key, ema_value in ema_state.items():
                student_value = student_state[key].detach().to(ema_value.device)
                if torch.is_floating_point(ema_value) or torch.is_complex(ema_value):
                    ema_value.mul_(self.ema_config.decay).add_(student_value, alpha=1.0 - self.ema_config.decay)
                else:
                    ema_value.copy_(student_value)
        self.pinqi_ema.eval()

    def setup_acquisition(self) -> None:
        """Create fixed acquisition operators on the active device."""
        if self.subspace_gram is not None:
            return
        nufft_op = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1),
            recon_matrix=self.matrix_size,
            encoding_matrix=self.matrix_size,
            traj=self.acquisition.trajectory.to(self.device),
        )
        if self.acquisition_config.use_density_compensation:
            weight = self.acquisition.dcf.data.to(self.device)
            subspace_gram = nufft_op.toeplitz(weight=weight, subspace=self.signalmodel.pca, subspace_dim=1)
            noise_subspace_gram = nufft_op.toeplitz(
                weight=weight.square(),
                subspace=self.signalmodel.pca,
                subspace_dim=1,
            )
        else:
            subspace_gram = nufft_op.toeplitz(weight=None, subspace=self.signalmodel.pca, subspace_dim=1)
            noise_subspace_gram = subspace_gram

        self.subspace_gram = cast(SubspaceNonUniformFastFourierOpGramOp, subspace_gram)
        self.subspace_gram_scale = (
            self.estimate_subspace_gram_scale(self.subspace_gram) if self.acquisition_config.weight_scaling else None
        )
        self.noise_sampler = WhiteKspaceSubspaceRhsNoiseSampler(
            cast(SubspaceNonUniformFastFourierOpGramOp, noise_subspace_gram),
            n_coils=self.acquisition_config.n_coils,
        )

    def estimate_subspace_gram_scale(self, subspace_gram: SubspaceNonUniformFastFourierOpGramOp) -> torch.Tensor:
        """Estimate a scalar normalization for a subspace Toeplitz Gram operator."""
        initial_value = torch.randn(
            (
                1,
                self.acquisition_config.n_subspace_coefficients,
                self.matrix_size.z,
                self.matrix_size.y,
                self.matrix_size.x,
            ),
            device=self.device,
            dtype=torch.complex64,
        )
        scale = subspace_gram.operator_norm(initial_value, dim=(1, 2, 3, 4)).amax().real
        return scale.clamp_min(torch.finfo(scale.dtype).eps)

    def compress_coils(self, coil_rhs: torch.Tensor, csm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the same uncentered MR2 coil compression to the RHS and CSM."""
        n_coils = coil_rhs.shape[2]
        if self.n_compressed_coils >= n_coils:
            return coil_rhs, csm

        data = einops.rearrange(coil_rhs, 'batch coeff coil z y x -> batch (coeff z y x) coil')
        compression = mr2.operators.PCACompressionOp(
            data, n_components=self.n_compressed_coils, centering=False
        ).compression_matrix.squeeze(1)
        coil_rhs_compressed = einops.einsum(
            compression,
            coil_rhs,
            'batch compressed_coil coil, batch coeff coil z y x -> batch coeff compressed_coil z y x',
        )
        csm_compressed = einops.einsum(
            compression,
            csm,
            'batch compressed_coil coil, batch coil z y x -> batch compressed_coil z y x',
        )
        return coil_rhs_compressed, csm_compressed

    def estimate_initial_csm(self, coil_rhs: torch.Tensor) -> torch.Tensor:
        """Estimate initial CSMs from the dominant subspace coefficient combination."""
        with torch.no_grad():
            data = einops.rearrange(coil_rhs, 'batch coeff coil z y x -> batch coeff (coil z y x)')
            covariance = data @ data.mH
            _, eigenvectors = torch.linalg.eigh(covariance)
            calibration = einops.einsum(
                eigenvectors[..., -1].conj(),
                coil_rhs,
                'batch coeff, batch coeff coil z y x -> batch coil z y x',
            )
            csm = mr2.algorithms.csm.inati(
                calibration,
                smoothing_width=self.csm_config.estimation_smoothing_width,
                n_iterations=self.csm_config.estimation_iterations,
                extrapolate=self.csm_config.extrapolate,
            )
            csm = torch.where(torch.isfinite(csm), csm, 0.0)
        return csm

    def forward(
        self,
        coil_rhs: torch.Tensor,
        csm_initial: torch.Tensor | None = None,
        *,
        final_parameters_only: bool = False,
    ) -> tuple[list[torch.Tensor], list[ParameterTuple], torch.Tensor]:
        """Apply the PINQI model."""
        if self.subspace_gram is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        csm_initial = csm_initial if csm_initial is not None else self.estimate_initial_csm(coil_rhs)
        model = self.pinqi_ema if not self.training and self.ema_config.eval else self.pinqi
        return model(
            coil_rhs,
            csm_initial,
            self.subspace_gram,
            weight_scale=self.subspace_gram_scale,
            final_parameters_only=final_parameters_only,
        )

    def simulate_coil_rhs(self, batch: BatchType) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulate compressed coilwise subspace RHS data from synthetic maps."""
        if self.subspace_gram is None or self.noise_sampler is None:
            raise RuntimeError('Acquisition operators have not been initialized.')

        (coefficients,) = self.signalmodel(*self._parameters_from_batch(batch))
        coefficients = coefficients.movedim(0, 1)
        csm_op = mr2.operators.SensitivityOp(batch['csm'][:, None])
        (coil_coefficients,) = csm_op(coefficients)
        (coil_rhs,) = self.subspace_gram(coil_coefficients)
        if batch['noise_std'].abs().amax() > 0:
            coil_rhs = coil_rhs + self.noise_sampler(batch['noise_std'])
        return self.compress_coils(coil_rhs, batch['csm'])

    def supervised_parameter_loss(
        self,
        predictions: Sequence[ParameterTuple],
        batch: BatchType,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Supervise relaxation maps inside the reference-M0 mask and down-weight M0 outside it."""
        components = {
            'base': torch.tensor(0.0, device=self.device),
            'l1': torch.tensor(0.0, device=self.device),
            'ssim': torch.tensor(0.0, device=self.device),
        }
        target_parameters = self._parameters_from_batch(batch)
        mask = batch['mask'].bool()
        target_t1 = batch['t1']
        target_t2 = batch['t2']
        mask_scored = parameter_mask(mask, target_t1, target_t2, batch['m0'])
        spatial_dims = tuple(range(1, mask_scored.ndim))
        target_m0 = torch.where(mask & torch.isfinite(target_parameters[0].abs()), target_parameters[0].abs(), 0.0)
        scales = [
            torch.quantile(values[scored], 0.9) if scored.any() else values.new_tensor(1.0)
            for values, scored in zip(target_m0, mask_scored, strict=True)
        ]
        m0_scale = torch.stack(scales).clamp_min(1e-8).detach().reshape(-1, *([1] * (mask.ndim - 1)))
        count = mask_scored.flatten(1).sum(1).clamp_min(1)
        final_iteration = len(predictions) - 1
        loss_cfg = self.loss_config
        for iteration, (prediction, weight) in enumerate(zip(predictions, loss_cfg.weights, strict=True)):
            prediction_parameters = tuple(parameter.squeeze(1, 2) for parameter in prediction)
            m0_difference = (prediction_parameters[0].abs() - target_m0) / m0_scale
            inside_error = torch.where(mask_scored, m0_difference.square(), 0.0)
            m0_loss = (inside_error.flatten(1).sum(1) / count).mean()
            if loss_cfg.relaxation_loss == 'log_l1':
                relaxation_losses = [
                    torch.nn.functional.l1_loss(prediction[mask_scored], target[mask_scored])
                    for prediction, target in zip(prediction_parameters[1:], target_parameters[1:], strict=True)
                ]
            elif loss_cfg.relaxation_loss == 'physical_l1':
                physical_predictions = self.parameter_transform.normalized_to_physical(*prediction_parameters[1:])
                relaxation_losses = [
                    torch.nn.functional.l1_loss(prediction[mask_scored], target[mask_scored]) / scale
                    for prediction, target, scale in zip(
                        physical_predictions, (target_t1, target_t2), (3.0, 0.2), strict=True
                    )
                ]
            else:
                relaxation_losses = [
                    loss_fn(prediction[mask_scored], target[mask_scored])
                    for prediction, target, loss_fn in zip(
                        prediction_parameters[1:],
                        target_parameters[1:],
                        (
                            torch.nn.functional.l1_loss
                            if loss_cfg.relaxation_loss == 'hybrid'
                            else torch.nn.functional.mse_loss,
                            torch.nn.functional.mse_loss,
                        ),
                        strict=True,
                    )
                ]
            component_losses = [m0_loss, *relaxation_losses]
            parameter_loss = M0_LOSS_WEIGHT * component_losses[0]
            parameter_loss = parameter_loss + component_losses[1] + loss_cfg.t2_weight * component_losses[2]
            outside_error = torch.where(mask_scored, 0.0, m0_difference.square())
            outside_count = (~mask_scored).sum(spatial_dims).clamp_min(1)
            loss_outside = (outside_error.sum(spatial_dims) / outside_count).mean()
            components['base'] = components['base'] + weight * (parameter_loss + 0.1 * loss_outside)
            if iteration == final_iteration:
                for name, item_loss in zip(('m0', 't1', 't2'), component_losses, strict=True):
                    components[name] = item_loss
                components['outside'] = loss_outside
        if loss_cfg.l1_weight or loss_cfg.ssim_weight:
            target_quantitative_parameters = tuple(target[:, None, None] for target in target_parameters[1:])
            prediction_quantitative_parameters = predictions[-1][1:]
            if loss_cfg.l1_weight:
                auxiliary_weights = (
                    0.0 if loss_cfg.relaxation_loss == 'hybrid' else 1.0,
                    loss_cfg.t2_weight,
                )
                losses_l1 = (
                    weight
                    * torch.nn.functional.l1_loss(
                        prediction.squeeze(1, 2)[mask_scored],
                        target.squeeze(1, 2)[mask_scored],
                    )
                    for prediction, target, weight in zip(
                        prediction_quantitative_parameters,
                        target_quantitative_parameters,
                        auxiliary_weights,
                        strict=True,
                    )
                )
                components['l1'] = sum(losses_l1, start=torch.tensor(0.0, device=self.device))
            if loss_cfg.ssim_weight:
                if loss_cfg.relaxation_loss == 'physical_l1':
                    physical_predictions = self.parameter_transform.normalized_to_physical(
                        *prediction_quantitative_parameters
                    )
                    ssim_predictions = tuple(
                        value / scale for value, scale in zip(physical_predictions, (3.0, 0.2), strict=True)
                    )
                    ssim_targets: Sequence[torch.Tensor] = (
                        target_t1[:, None, None] / 3.0,
                        target_t2[:, None, None] / 0.2,
                    )
                    ssim_clamp = (0.0, 1.0)
                else:
                    ssim_predictions = prediction_quantitative_parameters
                    ssim_targets = target_quantitative_parameters
                    ssim_clamp = (-1.0, 1.0)
                components['ssim'] = sum(
                    weight * ssim_loss((prediction,), (target,), mask_scored, clamp=ssim_clamp)
                    for prediction, target, weight in zip(
                        ssim_predictions, ssim_targets, (1.0, loss_cfg.t2_weight), strict=True
                    )
                )
        loss = components['base'] + loss_cfg.l1_weight * components['l1'] + loss_cfg.ssim_weight * components['ssim']
        return loss, components

    @staticmethod
    def parameter_component_losses(
        predictions: ParameterTuple,
        targets: ParameterTuple,
        mask: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Compute masked per-parameter losses.

        The first parameter is complex M0. Its phase is gauge dependent, so compare magnitudes only.
        """
        losses: list[torch.Tensor] = []
        for parameter_index, (prediction, target) in enumerate(zip(predictions, targets, strict=True)):
            target_is_complex = torch.is_complex(target)
            if parameter_index == 0 and target_is_complex:
                losses.append(torch.nn.functional.mse_loss(prediction[mask].abs(), target[mask].abs()))
            elif target_is_complex:
                losses.append(
                    torch.nn.functional.mse_loss(torch.view_as_real(prediction[mask]), torch.view_as_real(target[mask]))
                )
            else:
                losses.append(torch.nn.functional.mse_loss(prediction[mask], target[mask]))
        return losses

    def _parameters_from_batch(self, batch: BatchType) -> ParameterTuple:
        """Extract the ordered parameter tuple from a synthetic batch."""
        t1, t2 = self.parameter_transform.physical_to_normalized(batch['t1'], batch['t2'])
        return (batch['m0'], t1, t2)

    def build_coil_rhs(
        self,
        kspace: torch.Tensor,
        acquisition: AcquisitionData,
        subspace_basis: torch.Tensor,
        nufft: mr2.operators.NonUniformFastFourierOp,
        coilwise: bool = False,
    ) -> torch.Tensor:
        """Build coilwise RHS, retaining the temporal prefix used by the model."""
        n_timepoints = subspace_basis.shape[0]
        if kspace.shape[1] < n_timepoints:
            raise ValueError('K-space has fewer time points than the signal model.')
        kspace = kspace[:, :n_timepoints]
        if self.acquisition_config.use_density_compensation:
            (kspace,) = acquisition.dcf.as_operator()(kspace)
        if coilwise:
            coil_rhs_chunks = []
            for coil_kspace in kspace.unbind(dim=2):
                (coil_time_images,) = nufft.H(coil_kspace[:, :, None])
                coil_rhs_chunks.append(
                    einops.einsum(
                        subspace_basis.conj(),
                        coil_time_images,
                        'time coeff, batch time coil z y x -> batch coeff coil z y x',
                    )
                )
            return torch.cat(coil_rhs_chunks, dim=2)
        (coil_time_images,) = nufft.H(kspace)
        return einops.einsum(
            subspace_basis.conj(),
            coil_time_images,
            'time coeff, batch time coil z y x -> batch coeff coil z y x',
        )

    def reconstruct_full_kspace(
        self,
        kspace: torch.Tensor,
    ) -> tuple[ParameterTuple, ParameterTuple]:
        """Reconstruct PINQI and baseline parameter maps from full k-space."""
        if self.subspace_gram is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        acquisition = self.acquisition.to(self.device)
        subspace_basis = self.signalmodel.pca.compression_matrix.mH
        if subspace_basis.ndim > 2:
            subspace_basis = subspace_basis.squeeze(tuple(range(subspace_basis.ndim - 2)))
        nufft = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1),
            recon_matrix=self.matrix_size,
            encoding_matrix=self.matrix_size,
            traj=acquisition.trajectory.to(self.device),
        )
        coil_rhs = self.build_coil_rhs(kspace, acquisition, subspace_basis, nufft, coilwise=True)
        coil_rhs, csm_initial = self.compress_coils(coil_rhs, self.estimate_initial_csm(coil_rhs))
        rhs, normal_op = PINQI.get_normal_equations(coil_rhs, csm_initial, self.subspace_gram)
        rhs, normal_op = PINQI.scale_linear_system(rhs, normal_op, self.subspace_gram_scale)
        _images, parameters, _csm_final = self(coil_rhs, csm_initial=csm_initial, final_parameters_only=True)
        baseline_parameters = self.baseline(rhs, normal_op)
        return parameters[-1], baseline_parameters

    def on_validation_epoch_end(self) -> None:
        """Log validation images to W&B."""
        if not self.trainer.is_global_zero or not isinstance(self.logger, WandbLogger):
            self.validation_step_outputs.clear()
            return
        if not self.validation_step_outputs:
            return
        logger = cast(Any, self.logger)
        for loader_id, batches in self.validation_step_outputs.items():
            outputs = ValidationFigureData(
                **{
                    field.name: torch.cat([getattr(batch, field.name) for batch in batches])
                    for field in fields(ValidationFigureData)
                }
            )
            fig = make_m0_figure(
                outputs.target_m0,
                outputs.baseline_m0,
                outputs.prediction_m0,
                outputs.mask,
                epoch=self.current_epoch,
            )
            logger.experiment.log({f'{loader_id}/images/m0_abs': wandb.Image(fig)})
            plt.close(fig)
            for name, label, value_range, colormap_name, target, baseline, prediction in (
                (
                    't1',
                    '$T_1$ [s]',
                    T1_DISPLAY_RANGE,
                    'lipari',
                    outputs.target_t1,
                    outputs.baseline_t1,
                    outputs.prediction_t1,
                ),
                (
                    't2',
                    '$T_2$ [s]',
                    T2_DISPLAY_RANGE,
                    'navia',
                    outputs.target_t2,
                    outputs.baseline_t2,
                    outputs.prediction_t2,
                ),
            ):
                fig = make_relaxation_time_figure(
                    target,
                    baseline,
                    prediction,
                    outputs.mask,
                    label=label,
                    value_range=value_range,
                    colormap=cmap.Colormap(colormap_name).to_mpl(),
                    epoch=self.current_epoch,
                )
                logger.experiment.log({f'{loader_id}/images/{name}': wandb.Image(fig)})
                plt.close(fig)
        self.validation_step_outputs.clear()
        gc.collect()
        torch.cuda.empty_cache()

    def on_train_epoch_end(self) -> None:
        """Clear CUDA cache at the end of the training epoch."""
        gc.collect()
        torch.cuda.empty_cache()

    def _evaluate_relaxation_time_validation(
        self,
        target: torch.Tensor,
        baseline: torch.Tensor,
        prediction: torch.Tensor,
        metric_mask: torch.Tensor,
        display_range: tuple[float, float],
        *,
        clip_to_target_range: bool = False,
    ) -> RelaxationTimeValidationResult:
        """Evaluate one relaxation-time map against a reference."""
        return RelaxationTimeValidationResult(
            target=target,
            baseline=baseline,
            prediction=prediction,
            metrics=evaluate_map(
                prediction, target, metric_mask, display_range, clip_to_target_range=clip_to_target_range
            ),
            baseline_metrics=evaluate_map(
                baseline, target, metric_mask, display_range, clip_to_target_range=clip_to_target_range
            ),
        )

    def evaluate_parameter_validation(
        self,
        prediction_parameters: ParameterTuple,
        baseline_parameters: ParameterTuple,
        mask: torch.Tensor,
        reference_t1: torch.Tensor,
        reference_t2: torch.Tensor,
        reference_m0: torch.Tensor,
        *,
        clip_to_target_range: bool = False,
    ) -> ParameterValidationResult:
        """Evaluate reconstruction quality against reference T1/T2 maps."""
        pred_t1, pred_t2 = self.parameter_transform.normalized_to_physical(
            prediction_parameters[1],
            prediction_parameters[2],
        )
        baseline_t1, baseline_t2 = self.parameter_transform.normalized_to_physical(
            baseline_parameters[1],
            baseline_parameters[2],
        )
        metric_mask = parameter_mask(
            mask, reference_t1.squeeze(1, 2), reference_t2.squeeze(1, 2), reference_m0.squeeze(1, 2)
        )
        return ParameterValidationResult(
            t1=self._evaluate_relaxation_time_validation(
                reference_t1,
                baseline_t1,
                pred_t1,
                metric_mask,
                T1_DISPLAY_RANGE,
                clip_to_target_range=clip_to_target_range,
            ),
            t2=self._evaluate_relaxation_time_validation(
                reference_t2,
                baseline_t2,
                pred_t2,
                metric_mask,
                T2_DISPLAY_RANGE,
                clip_to_target_range=clip_to_target_range,
            ),
            metric_mask=metric_mask,
        )

    def log_validation_metrics(
        self, prefix: str, result: ParameterValidationResult, *, include_baseline: bool = True
    ) -> None:
        """Log validation metrics for T1 and T2."""
        batch_size = len(result.metric_mask)
        for name, scores in (('t1', result.t1), ('t2', result.t2)):
            groups = [('', scores.metrics)]
            if include_baseline:
                groups.append(('_baseline', scores.baseline_metrics))
            for suffix, m in groups:
                self.log_dict(
                    {
                        f'{prefix}/mae_{name}{suffix}': m.mae,
                        f'{prefix}/nrmse_{name}{suffix}': m.nrmse,
                        f'{prefix}/rmse_{name}{suffix}': m.rmse,
                        f'{prefix}/hfen_{name}{suffix}': m.hfen,
                        f'{prefix}/ssim_{name}{suffix}': m.ssim,
                        f'{prefix}/ssim_{name}{suffix}_plotrange': m.ssim_plotrange,
                    },
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=batch_size,
                    add_dataloader_idx=False,
                )
            if prefix == 'val_0':
                self.log(
                    f'{prefix}/ssim_{name}',
                    scores.metrics.ssim,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=batch_size,
                    prog_bar=True,
                    add_dataloader_idx=False,
                )

    def _store_validation_images(
        self,
        loader_id: str,
        result: ParameterValidationResult,
        mask: torch.Tensor,
        target_m0: torch.Tensor,
        baseline_m0: torch.Tensor,
        prediction_m0: torch.Tensor,
    ) -> None:
        """Append the selected slices for epoch-end figure logging."""
        target_m0 = target_m0.detach().cpu()
        display_mask = torch.stack([head_mask(sample) for sample in target_m0]).reshape(-1, *mask.shape[1:])
        self.validation_step_outputs.setdefault(loader_id, []).append(
            ValidationFigureData(
                target_m0=target_m0,
                baseline_m0=baseline_m0.detach().cpu(),
                prediction_m0=prediction_m0.detach().cpu(),
                target_t1=result.t1.target.detach().cpu(),
                baseline_t1=result.t1.baseline.detach().cpu(),
                prediction_t1=result.t1.prediction.detach().cpu(),
                target_t2=result.t2.target.detach().cpu(),
                baseline_t2=result.t2.baseline.detach().cpu(),
                prediction_t2=result.t2.prediction.detach().cpu(),
                mask=display_mask,
            )
        )

    def _synthetic_validation_step(self, batch: BatchType, batch_idx: int, dataloader_idx: int) -> None:
        """Run one synthetic validation step."""
        prefix = f'val_{dataloader_idx}'
        coil_rhs, csm_ground_truth = self.simulate_coil_rhs(batch)
        csm_initial = csm_ground_truth if self.csm_config.use_ground_truth else self.estimate_initial_csm(coil_rhs)
        if self.subspace_gram is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        rhs, normal_op = PINQI.get_normal_equations(coil_rhs, csm_initial, self.subspace_gram)
        rhs, normal_op = PINQI.scale_linear_system(rhs, normal_op, self.subspace_gram_scale)
        _images, parameters, _csm_final = self(coil_rhs, csm_initial=csm_initial)
        loss, components = self.supervised_parameter_loss(parameters, batch)
        prediction_parameters = parameters[-1]
        baseline_parameters = self.baseline(rhs, normal_op)
        mask = batch['mask'].bool()
        batch_size = len(mask)
        result = self.evaluate_parameter_validation(
            prediction_parameters,
            baseline_parameters,
            mask,
            batch['t1'][:, None, None],
            batch['t2'][:, None, None],
            batch['m0'][:, None, None],
        )
        self.log_validation_metrics(prefix, result)
        self.log_dict(
            {
                f'{prefix}/loss': loss,
                **{f'{prefix}/loss_{key}': value.detach() for key, value in components.items()},
            },
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
            add_dataloader_idx=False,
        )
        if batch_idx == 0 and self.trainer.is_global_zero:
            self._store_validation_images(
                prefix,
                result,
                mask,
                batch['m0'][:, None, None],
                baseline_parameters[0],
                prediction_parameters[0],
            )

    def _kspace_validation_step(
        self,
        batch: DelicsRadialReferenceBatch,
        batch_idx: int,
        dataloader_idx: int,
    ) -> None:
        """Run one full-k-space validation step."""
        prediction_parameters, baseline_parameters = self.reconstruct_full_kspace(batch['kspace'])
        mask = batch['mask'].to(self.device).bool()
        prefix = f'val_{dataloader_idx}'
        result = self.evaluate_parameter_validation(
            prediction_parameters,
            baseline_parameters,
            mask,
            batch['reference_t1'].to(self.device)[:, None, None],
            batch['reference_t2'].to(self.device)[:, None, None],
            batch['reference_m0'].to(self.device)[:, None, None],
            clip_to_target_range=True,
        )
        self.log_validation_metrics(prefix, result)
        if batch_idx == 0 and self.trainer.is_global_zero:
            self._store_validation_images(
                prefix,
                result,
                mask,
                batch['reference_m0'].to(self.device)[:, None, None],
                baseline_parameters[0],
                prediction_parameters[0],
            )

    def validation_loader_type(self, dataloader_idx: int) -> ValidationLoaderType:
        """Return the validation loader type for the active datamodule."""
        datamodule = getattr(self.trainer, 'datamodule', None)
        if datamodule is None or not hasattr(datamodule, 'validation_loader_types'):
            raise RuntimeError('Validation requires a datamodule with validation_loader_types.')
        loader_types = tuple(datamodule.validation_loader_types)
        return loader_types[dataloader_idx]

    def validation_step(
        self,
        batch: BatchType | DelicsRadialReferenceBatch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Run one explicit validation step for the configured validation loaders."""
        match self.validation_loader_type(dataloader_idx):
            case ValidationLoaderType.SYNTHETIC:
                self._synthetic_validation_step(cast(BatchType, batch), batch_idx, dataloader_idx)
            case ValidationLoaderType.KSPACE:
                self._kspace_validation_step(cast(DelicsRadialReferenceBatch, batch), batch_idx, dataloader_idx)
            case _:
                raise ValueError(f'Unknown validation loader type at index {dataloader_idx}.')

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Configure optimizer and learning-rate scheduler."""
        opt_cfg = self.optimizer_config
        lr = opt_cfg.lr
        scalar_lr = lr * opt_cfg.scalar_lr_multiplier
        scalar_names = ('lambdas_raw', 'rezero')
        params, scalar_params = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if any(scalar_name in name for scalar_name in scalar_names):
                scalar_params.append(parameter)
            else:
                params.append(parameter)

        optimizer = torch.optim.AdamW(
            [
                {'params': params, 'weight_decay': opt_cfg.weight_decay, 'lr': lr},
                {'params': scalar_params, 'weight_decay': 0.0, 'lr': scalar_lr},
            ],
            betas=(0.9 if opt_cfg.adam_beta1 is None else opt_cfg.adam_beta1, 0.999),
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler
        if opt_cfg.lr_schedule == 'warmup_constant':
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1 / 20,
                total_iters=max(1, int(self.trainer.estimated_stepping_batches * 0.1)),
            )
        else:
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=[lr, scalar_lr],
                total_steps=int(self.trainer.estimated_stepping_batches),
                pct_start=0.1,
                div_factor=20,
                final_div_factor=300,
                cycle_momentum=opt_cfg.adam_beta1 is None,
            )
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}


class LogLambdasCallback(pl.Callback):
    """Log learned regularization weights."""

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        _outputs: torch.Tensor | Mapping[str, Any] | None,
        _batch: object,
        _batch_idx: int,
    ) -> None:
        """Log scalar PINQI weights every few steps."""
        if trainer.global_step % 10 != 0:
            return
        base_module = cast(BaseModule, pl_module)
        lambdas = base_module.pinqi.softplus(base_module.pinqi.lambdas_raw).detach().cpu()
        for iteration, iteration_lambdas in enumerate(lambdas):
            base_module.log_dict(
                {
                    f'parameter/lambda_{lambda_idx}_{iteration}': value
                    for lambda_idx, value in enumerate(iteration_lambdas)
                },
                on_step=True,
                on_epoch=False,
            )
