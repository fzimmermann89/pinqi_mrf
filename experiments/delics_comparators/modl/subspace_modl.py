"""Coefficient-supervised subspace MoDL for the 320-echo DELICS comparison.

Implements the model-based deep learning network of Aggarwal, Mani and Jacob,
IEEE Trans. Med. Imaging 38(2), 394-405, 2019, doi:10.1109/TMI.2018.2865356,
written from the paper for the DELICS radial subspace encoding. No code was
taken from the unlicensed author repository. See ``README.md`` for the
published behavior and every adaptation.
"""

import copy
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import einops
import lightning.pytorch as pl
import mr2
import torch
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig

from pinqi_mrf.acquisition import RADIAL_GOLDEN_ANGLE, create_radial_trajectory
from pinqi_mrf.baseline import BaselineReconstruction
from pinqi_mrf.data import DelicsRadialReferenceBatch
from pinqi_mrf.delics_frames import DelicsFramePreparation, augment_delics_frames
from pinqi_mrf.metrics import evaluate_map, parameter_mask
from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.pinqi import ParameterTuple
from pinqi_mrf.signal_models import ReleasedDelics, SubspaceLookup
from pinqi_mrf.train import make_one_cycle_lr, update_ema_weights


class SubspaceMoDL(torch.nn.Module):
    """Unrolled MoDL with one residual CNN and one regularization weight for all iterations.

    Starting from ``x_0 = A^H b``, each iteration applies the denoiser
    ``z_k = D_w(x_k) = x_k + N_w(x_k)`` and the data-consistency solve
    ``x_{k+1} = (A^H A + lambda I)^{-1} (A^H b + lambda z_k)`` (Fig. 1, Eq. 10b, 11).
    """

    def __init__(
        self,
        n_channels: int,
        n_iterations: int = 10,
        n_layers: int = 5,
        n_filters: int = 64,
        lambda_initial: float = 0.05,
        cg_iterations: int = 10,
        cg_tolerance: float = 1e-5,
        denoiser: Literal['cnn', 'unet'] = 'cnn',
        unet_features: Sequence[int] = (48, 64, 96, 128),
    ) -> None:
        """Initialize the shared denoiser and the shared regularization weight.

        Parameters
        ----------
        n_channels
            Real channels of the image: real and imaginary parts of all coefficients.
        n_iterations
            Number of denoiser and data-consistency alternations ``K``.
        n_layers
            Layers ``N`` of the noise estimator ``N_w`` (used when ``denoiser='cnn'``).
        n_filters
            Filters of each hidden layer (used when ``denoiser='cnn'``).
        lambda_initial
            Initial regularization weight for a normal operator of unit norm.
        cg_iterations
            Maximum CG iterations of each data-consistency solve and of its backward solve.
        cg_tolerance
            CG residual tolerance relative to the norm of the right-hand side.
        denoiser
            ``'cnn'`` for the published 5-layer MoDL residual CNN across all coefficients,
            or ``'unet'`` for the per-coefficient PINQI image-space U-Net.
        unet_features
            Channel widths per scale of ``mr2.nn.nets.UNet`` when ``denoiser='unet'``.
        """
        super().__init__()
        self.n_iterations = n_iterations
        self.cg_iterations = cg_iterations
        self.cg_tolerance = cg_tolerance
        self.denoiser = denoiser
        if denoiser == 'unet':
            self.noise_estimator: torch.nn.Module = mr2.nn.nets.UNet(
                n_dim=2,
                n_channels_in=2,
                n_channels_out=2,
                attention_depths=(),
                n_features=tuple(unet_features),
                cond_dim=0,
            )
        else:
            channels = [n_channels, *([n_filters] * (n_layers - 1)), n_channels]
            layers: list[torch.nn.Module] = []
            for index in range(n_layers):
                # Table I: 3x3 convolutions without bias, each followed by batch normalization.
                # Low momentum avoids running-stats jitter when the shared denoiser runs K=10 times per step at bs=1.
                layers.append(torch.nn.Conv2d(channels[index], channels[index + 1], 3, padding=1, bias=False))
                layers.append(torch.nn.BatchNorm2d(channels[index + 1], momentum=0.01))
                if index < n_layers - 1:
                    layers.append(torch.nn.ReLU())
            self.noise_estimator = torch.nn.Sequential(*layers)
        self.regularization_weight_raw = torch.nn.Parameter(torch.tensor(math.log(math.expm1(lambda_initial))))

    @property
    def regularization_weight(self) -> torch.Tensor:
        """Strictly positive regularization weight via softplus (keeps non-zero gradient near 0)."""
        return torch.nn.functional.softplus(self.regularization_weight_raw)

    def denoise(self, image: torch.Tensor) -> torch.Tensor:
        """Apply ``D_w`` to complex images of shape ``(batch, coeff, 1, 1, y, x)``."""
        if self.denoiser == 'unet':
            batch = image.shape[0]
            channels = einops.rearrange(
                torch.view_as_real(image), 'batch coeff 1 1 y x complex -> (batch coeff) complex y x'
            )
            with torch.autocast(device_type=image.device.type, dtype=torch.bfloat16):
                residual = self.noise_estimator(channels.contiguous())
            channels = channels + residual.float()
            channels = einops.rearrange(
                channels, '(batch coeff) complex y x -> batch coeff 1 1 y x complex', batch=batch
            )
            return torch.view_as_complex(channels.contiguous())
        channels = einops.rearrange(
            torch.view_as_real(image), 'batch coeff 1 1 y x complex -> batch (coeff complex) y x'
        )
        channels = channels + self.noise_estimator(channels)
        channels = einops.rearrange(channels, 'batch (coeff complex) y x -> batch coeff 1 1 y x complex', complex=2)
        return torch.view_as_complex(channels.contiguous())

    def forward(self, adjoint: torch.Tensor, normal_operator: mr2.operators.LinearOperator) -> torch.Tensor:
        """Reconstruct coefficient images.

        Parameters
        ----------
        adjoint
            ``A^H b``, shape ``(batch, coeff, 1, 1, y, x)``.
        normal_operator
            ``A^H A``.

        Returns
        -------
            Final iterate ``x_K`` with the shape of ``adjoint``.
        """
        # The backward pass solves with the same operator by CG (Eq. 17).
        solver = mr2.operators.ConjugateGradientOp(
            operator_factory=lambda weight, *_: normal_operator + weight,
            rhs_factory=lambda weight, denoised, adjoint: (adjoint + weight * denoised,),
            max_iterations=self.cg_iterations,
            tolerance=self.cg_tolerance,
        )
        weight = self.regularization_weight
        image = adjoint
        for _ in range(self.n_iterations):
            (image,) = solver(weight, self.denoise(image), adjoint)
        return image


class MoDLModule(pl.LightningModule):
    """Train subspace MoDL on projected DELICS coil frames and match its output to the dictionary.

    By default ``use_toeplitz=True`` uses MR2's subspace Toeplitz Gram inside CG and
    ``DelicsFramePreparation`` for training data synthesis; set ``use_toeplitz=False`` to
    use explicit radial NUFFTs instead. Training uses neither relaxation maps nor a fit.
    """

    hparams: Any

    def __init__(
        self,
        reference_dictionary: Path | None = None,
        relaxation_bounds: tuple[tuple[float, float], ...] = ((0.02, 5.0), (0.01, 4.0)),
        parameter_ranges: tuple[tuple[float, float, int], ...] = ((-1.0, 1.0, 360), (-1.0, 1.0, 220)),
        n_subspace_coefficients: int = 10,
        n_timepoints: int = 320,
        image_size: int = 256,  # noqa: ARG002
        n_readout_samples: int = 256,  # noqa: ARG002
        n_iterations: int = 10,
        n_layers: int = 5,
        n_filters: int = 64,
        lambda_initial: float = 0.05,
        cg_iterations: int = 10,
        cg_tolerance: float = 1e-5,
        lr: float = 1e-3,  # noqa: ARG002
        weight_decay: float = 1e-3,  # noqa: ARG002
        ema_decay: float = 0.997,  # noqa: ARG002
        augment: bool = True,  # noqa: ARG002
        initial_checkpoint: Path | None = None,  # noqa: ARG002
        csm_estimation_iterations: int = 10,  # noqa: ARG002
        csm_estimation_smoothing_width: int = 11,  # noqa: ARG002
        nonlinear_solver_batch_size: int = 2048,
        use_toeplitz: bool = True,  # noqa: ARG002
        denoiser: Literal['cnn', 'unet'] = 'cnn',
        unet_features: tuple[int, ...] = (48, 64, 96, 128),
    ) -> None:
        """Initialize the network, the temporal basis and the matching dictionary.

        Parameters
        ----------
        reference_dictionary
            Released DELICS dictionary; ``None`` uses the MR2 default model as in ``pinqi_mrf``.
        relaxation_bounds
            Physical T1 and T2 bounds in seconds of the normalized dictionary coordinates.
        parameter_ranges
            Normalized dictionary grid as ``(minimum, maximum, n_steps)`` for T1 and T2.
        n_subspace_coefficients
            Number of temporal subspace coefficients.
        n_timepoints
            Number of radial echoes.
        image_size
            In-plane matrix size.
        n_readout_samples
            Samples per radial spoke.
        n_iterations
            Number of unrolled iterations ``K``.
        n_layers
            Layers of the residual CNN.
        n_filters
            Filters of each hidden CNN layer.
        lambda_initial
            Initial shared regularization weight.
        cg_iterations
            Maximum CG iterations per data-consistency solve.
        cg_tolerance
            Relative CG tolerance.
        lr
            Peak AdamW learning rate for the OneCycleLR schedule.
        weight_decay
            AdamW weight decay.
        ema_decay
            Exponential moving average decay rate.
        augment
            Apply canonical DELICS geometric and bias-field augmentation to training frames.
        initial_checkpoint
            Checkpoint of the single-iteration model of the same fold, used at the start of a fit.
        csm_estimation_iterations
            Iterations of the shared sensitivity estimation.
        csm_estimation_smoothing_width
            Smoothing width of the shared sensitivity estimation.
        nonlinear_solver_batch_size
            Voxels per dictionary-matching batch.
        use_toeplitz
            Use MR2's subspace Toeplitz Gram and batched cuFINUFFT frame preparation instead of explicit NUFFTs.
        denoiser
            ``'cnn'`` for the published 5-layer MoDL CNN or ``'unet'`` for the per-coefficient PINQI image U-Net.
        unet_features
            Channel widths per scale when ``denoiser='unet'``.
        """
        super().__init__()
        self.save_hyperparameters()
        signal = ReleasedDelics(reference_dictionary) if reference_dictionary else mr2.operators.models.NeuroMRF()
        self.parameter_transform = LogRelaxationTransform(bounds=relaxation_bounds)
        self.signalmodel = SubspaceLookup(
            signalmodel=signal,
            n_subspace_coefficients=n_subspace_coefficients,
            parameter_transform=self.parameter_transform,
            parameter_ranges=parameter_ranges,
            n_timepoints=n_timepoints,
        )
        # The matcher of the CG row; the CG solve of this class is not used.
        self.dictionary_match = BaselineReconstruction(
            self.signalmodel, parameter_ranges, nonlinear_solver_batch_size
        ).dictionary_match
        self.modl = SubspaceMoDL(
            2 * n_subspace_coefficients,
            n_iterations,
            n_layers,
            n_filters,
            lambda_initial,
            cg_iterations,
            cg_tolerance,
            denoiser=denoiser,
            unet_features=unet_features,
        )
        self.modl_ema = copy.deepcopy(self.modl)
        self.modl_ema.requires_grad_(False)
        self.modl_ema.eval()
        # Device-bound operators, kept outside the module tree and hence outside checkpoints.
        self.operators: dict[str, mr2.operators.LinearOperator] = {}
        self.basis: torch.Tensor | None = None
        self.encoding_scale: torch.Tensor | None = None
        self.frame_preparation: DelicsFramePreparation | None = None
        self._val_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def setup_acquisition(self) -> None:
        """Create the radial encoding on the active device and normalize its Gram operator to unit norm.

        The encoding of coefficient images evaluates one NUFFT on all spokes for each
        coefficient and mixes the spokes with the temporal basis. By linearity this equals
        the NUFFT of every echo image on its own spoke.
        """
        if self.operators:
            return
        size, n_readout = self.hparams.image_size, self.hparams.n_readout_samples
        matrix = mr2.data.SpatialDimension(1, size, size)
        spokes = mr2.data.traj_calculators.KTrajectoryRadial2D(RADIAL_GOLDEN_ANGLE)(
            n_k0=n_readout, k0_center=n_readout // 2, k1_idx=torch.arange(self.hparams.n_timepoints)[:, None]
        )
        fourier = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1), recon_matrix=matrix, encoding_matrix=matrix, traj=spokes.to(self.device)
        )
        basis = self.signalmodel.pca.compression_matrix.mH
        self.basis = basis.reshape(basis.shape[-2:]).to(self.device)
        mixing = mr2.operators.EinsumOp(
            self.basis, 'time coeff, batch coeff coil one time readout -> batch time coil one readout'
        )
        frame_fourier = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1),
            recon_matrix=matrix,
            encoding_matrix=matrix,
            traj=create_radial_trajectory(self.hparams.n_timepoints, n_readout).trajectory.to(self.device),
        )
        self.operators = {'encoding': mixing @ fourier, 'frame_fourier': frame_fourier}
        generator = torch.Generator(device=self.device).manual_seed(42)
        start = torch.randn(
            1, self.basis.shape[1], 1, 1, size, size, dtype=torch.complex64, device=self.device, generator=generator
        )
        if self.hparams.use_toeplitz:
            gram = frame_fourier.toeplitz(weight=None, subspace=self.signalmodel.pca, subspace_dim=1)
            self.frame_preparation = DelicsFramePreparation(frame_fourier, self.basis)
        else:
            gram = self.operators['encoding'].H @ self.operators['encoding']
        self.operators['gram'] = gram
        self.encoding_scale = gram.operator_norm(start, dim=None).amax().real

    def on_fit_start(self) -> None:
        """Create the encoding and load optional initial weights."""
        path = self.hparams.initial_checkpoint
        if path is not None and self.trainer.ckpt_path is None:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            state = checkpoint['state_dict']
            prefix = 'modl_ema.' if any(name.startswith('modl_ema.') for name in state) else 'modl.'
            self.modl.load_state_dict(
                {name.removeprefix(prefix): value for name, value in state.items() if name.startswith(prefix)}
            )
            self.modl_ema.load_state_dict(self.modl.state_dict())
            self.modl_ema.eval()
        self.setup_acquisition()

    def on_validation_start(self) -> None:
        """Ensure acquisition operators exist before sanity check or validation."""
        self.setup_acquisition()

    @torch.no_grad()
    def estimate_csm(self, coil_adjoint: torch.Tensor) -> torch.Tensor:
        """Estimate sensitivity maps as the shared ``BaseModule.estimate_initial_csm`` does."""
        data = einops.rearrange(coil_adjoint, 'batch coeff coil z y x -> batch coeff (coil z y x)')
        _, eigenvectors = torch.linalg.eigh(data @ data.mH)
        calibration = einops.einsum(
            eigenvectors[..., -1].conj(), coil_adjoint, 'batch coeff, batch coeff coil z y x -> batch coil z y x'
        )
        csm = mr2.algorithms.csm.inati(
            calibration,
            smoothing_width=self.hparams.csm_estimation_smoothing_width,
            n_iterations=self.hparams.csm_estimation_iterations,
            extrapolate=True,
        )
        return torch.where(torch.isfinite(csm), csm, 0.0)

    def forward(self, kspace: torch.Tensor, csm: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct coefficient images from radial k-space.

        Parameters
        ----------
        kspace
            Radial data of shape ``(batch, time, coil, 1, 1, readout)``.
        csm
            Sensitivity maps of shape ``(batch, coil, 1, y, x)``; estimated from ``kspace`` if ``None``.

        Returns
        -------
            Coefficient images of shape ``(batch, coeff, 1, 1, y, x)`` and the sensitivity maps.
        """
        (coil_adjoint,) = self.operators['encoding'].H(kspace[:, : self.hparams.n_timepoints].squeeze(-2))
        if csm is None:
            csm = self.estimate_csm(coil_adjoint)
        return self._reconstruct_coefficients(coil_adjoint, csm), csm

    def _reconstruct_coefficients(self, coil_adjoint: torch.Tensor, csm: torch.Tensor) -> torch.Tensor:
        if self.encoding_scale is None:
            raise RuntimeError('Call setup_acquisition first.')
        sensitivity = mr2.operators.SensitivityOp(csm[:, None])
        (adjoint,) = sensitivity.H(coil_adjoint)
        scale = self.encoding_scale.reciprocal()
        normal_operator = scale * (sensitivity.H @ self.operators['gram'] @ sensitivity)
        model = self.modl if self.training else self.modl_ema
        return model(adjoint * scale, normal_operator)

    @torch.no_grad()
    def reconstruct(self, kspace: torch.Tensor) -> ParameterTuple:
        """Return complex M0 and normalized T1 and T2 by discrete matching of the MoDL coefficients."""
        images, _csm = self(kspace)
        return self.dictionary_match(images.swapaxes(0, 1))

    @torch.no_grad()
    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:  # noqa: ANN401
        """Simulate noisy radial k-space from training coil frames and build the coefficient target."""
        _ = dataloader_idx
        if not self.training:
            return batch
        sample = batch['delics']
        if self.frame_preparation is not None:
            coil_adjoint, targets = self.frame_preparation(sample, augment=self.hparams.augment, return_projection=True)
            return {'coil_adjoint': coil_adjoint, 'projection': targets['projection']}
        if self.hparams.augment:
            frames, targets = augment_delics_frames(sample)
            noise_std = targets['noise_std']
        else:
            frames = sample['frames'].to(torch.complex64)
            noise_std = sample['noise_std']
        frames = frames[:, :, :, None]
        (kspace,) = self.operators['frame_fourier'](frames)
        # Complex standard normal samples have unit total variance.
        kspace = kspace + mr2.utils.unsqueeze_right(noise_std, kspace.ndim - 1) * torch.randn_like(kspace)
        (coil_adjoint,) = self.operators['encoding'].H(kspace[:, : self.hparams.n_timepoints].squeeze(-2))
        projection = torch.einsum('tk,btczyx->bkczyx', self.basis.conj(), frames)  # type: ignore[union-attr]
        return {'coil_adjoint': coil_adjoint, 'projection': projection}

    def training_step(self, batch: dict[str, torch.Tensor], _batch_idx: int) -> torch.Tensor:
        """Minimize the squared error of the final coefficient images (Eq. 13)."""
        csm = self.estimate_csm(batch['coil_adjoint'])
        images = self._reconstruct_coefficients(batch['coil_adjoint'], csm)
        # Least-squares coil combination with the maps of the encoding, so that
        # target and reconstruction share one phase and intensity gauge.
        target = (csm[:, None].conj() * batch['projection']).sum(2, keepdim=True)
        target = target / csm.abs().square().sum(1, keepdim=True)[:, None].clamp_min(1e-8)
        loss = torch.nn.functional.mse_loss(torch.view_as_real(images), torch.view_as_real(target))
        self.log('train/loss', loss, on_epoch=True, prog_bar=True, batch_size=len(target))
        self.log('train/lambda', self.modl.regularization_weight.detach())
        return loss

    @torch.no_grad()
    def validation_step(self, batch: DelicsRadialReferenceBatch, batch_idx: int) -> None:
        """Log held-out T1/T2 metrics for monitoring; caches fixed adjoint and CSM on CPU."""
        if batch_idx not in self._val_cache:
            (coil_adjoint,) = self.operators['encoding'].H(batch['kspace'][:, : self.hparams.n_timepoints].squeeze(-2))
            csm = self.estimate_csm(coil_adjoint)
            self._val_cache[batch_idx] = (coil_adjoint.cpu(), csm.cpu())
        coil_adjoint, csm = (tensor.to(self.device) for tensor in self._val_cache[batch_idx])
        images = self._reconstruct_coefficients(coil_adjoint, csm)
        _m0, t1_norm, t2_norm = self.dictionary_match(images.swapaxes(0, 1))
        t1, t2 = self.parameter_transform.normalized_to_physical(t1_norm, t2_norm)
        mask = parameter_mask(batch['mask'].bool(), batch['reference_t1'], batch['reference_t2'], batch['reference_m0'])
        batch_size = len(mask)
        for name, prediction, display_range in zip(
            ('t1', 't2'), (t1.squeeze(1, 2), t2.squeeze(1, 2)), ((0, 2), (0, 0.2)), strict=True
        ):
            result = evaluate_map(prediction, batch[f'reference_{name}'], mask, display_range)
            self.log_dict(
                {f'val/mae_{name}': result.mae, f'val/ssim_{name}': result.ssim, f'val/hfen_{name}': result.hfen},
                batch_size=batch_size,
            )

    def teardown(self, stage: str) -> None:
        """Release cached validation inputs and native cuFINUFFT plans."""
        self._val_cache.clear()
        if self.frame_preparation is not None:
            self.frame_preparation.close()
        super().teardown(stage)

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        """Run an optimizer update and refresh EMA weights."""
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        update_ema_weights(self.modl, self.modl_ema, self.hparams.ema_decay)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Use AdamW with canonical 10% warmup and cosine OneCycleLR decay."""
        optimizer = torch.optim.AdamW(
            self.modl.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )
        return make_one_cycle_lr(optimizer, self.hparams.lr, int(self.trainer.estimated_stepping_batches))
