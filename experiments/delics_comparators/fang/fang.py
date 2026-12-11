"""Fang SCQ_S: spatially constrained T1 and T2 regression from aliased SVD coefficient images.

Reimplementation of the SVD variant (SCQ_S) of Fang et al., IEEE Trans Med Imaging 38(10):2364-2374, 2019,
doi:10.1109/TMI.2019.2899328. The adaptations to DELICS are listed in the README next to this file.
"""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import einops
import lightning.pytorch as pl
import mr2
import torch
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig

from pinqi_mrf.acquisition import create_radial_trajectory
from pinqi_mrf.data import DelicsRadialReferenceBatch
from pinqi_mrf.delics_frames import DelicsFramePreparation, augment_delics_frames
from pinqi_mrf.metrics import MapMetrics, evaluate_map, parameter_mask
from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.signal_models import ReleasedDelics, SubspaceLookup
from pinqi_mrf.train import make_one_cycle_lr, update_ema_weights


class SpatialQuantificationUNet(torch.nn.Module):
    """U-Net of the spatially constrained quantification module of Fang et al. (Fig. 3).

    Three 2x2 max-pooling steps, one 3x3 convolution with batch normalization and ReLU per
    resolution, 2x2 transposed convolutions, skip concatenation and a linear 3x3 output
    convolution. The receptive field is 54x54 pixels, as stated in the paper.
    """

    def __init__(self, n_channels_in: int, n_features: int = 64) -> None:
        """Initialize the network with the published weight distribution.

        Parameters
        ----------
        n_channels_in
            Number of real input feature channels.
        n_features
            Number of features at full resolution; doubled after each pooling step.
        """
        super().__init__()

        def block(n_in: int, n_out: int) -> torch.nn.Sequential:
            return torch.nn.Sequential(
                torch.nn.Conv2d(n_in, n_out, kernel_size=3, padding=1, bias=False),
                torch.nn.BatchNorm2d(n_out),
                torch.nn.ReLU(),
            )

        widths = [n_features * 2**level for level in range(4)]
        self.encoder = torch.nn.ModuleList(
            block(n_in, n_out) for n_in, n_out in zip([n_channels_in, *widths[:-1]], widths, strict=True)
        )
        self.upsample = torch.nn.ModuleList(
            torch.nn.ConvTranspose2d(2 * width, width, kernel_size=2, stride=2) for width in reversed(widths[:-1])
        )
        self.decoder = torch.nn.ModuleList(block(2 * width, width) for width in reversed(widths[:-1]))
        self.output = torch.nn.Conv2d(n_features, 1, kernel_size=3, padding=1)
        for module in self.modules():
            if isinstance(module, torch.nn.Conv2d | torch.nn.ConvTranspose2d):
                torch.nn.init.normal_(module.weight, 0.0, 0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, torch.nn.BatchNorm2d):
                torch.nn.init.normal_(module.weight, 1.0, 0.02)
                torch.nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Estimate one scaled tissue property map.

        Parameters
        ----------
        x
            Feature maps with shape `(batch, channels, y, x)`; `y` and `x` divisible by eight.

        Returns
        -------
            Scaled property map with shape `(batch, 1, y, x)`.
        """
        skips = []
        for level, block in enumerate(self.encoder):
            x = block(x if level == 0 else torch.nn.functional.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()
        for upsample, block in zip(self.upsample, self.decoder, strict=True):
            x = block(torch.cat([skips.pop(), upsample(x)], dim=1))
        return self.output(x)


class FangModule(pl.LightningModule):
    """Separate T1 and T2 U-Nets on aliased subspace coefficient images.

    The input is the density-compensated NUFFT adjoint of the radial data, projected on the
    fixed SVD basis of the dictionary and combined over coils. By default ``use_toeplitz=True``
    uses ``DelicsFramePreparation`` for training data synthesis; set ``use_toeplitz=False``
    for explicit forward/adjoint NUFFTs.
    """

    hparams: Any

    def __init__(
        self,
        reference_dictionary: Path | None = None,
        n_subspace_coefficients: int = 10,
        n_timepoints: int = 320,
        image_size: int = 256,
        n_readout_samples: int = 256,
        relaxation_bounds: tuple[tuple[float, float], ...] = ((0.02, 5.0), (0.01, 4.0)),
        parameter_ranges: tuple[tuple[float, float, int], ...] = ((-1.0, 1.0, 360), (-1.0, 1.0, 220)),
        lr: float = 2e-4,  # noqa: ARG002
        ema_decay: float = 0.997,  # noqa: ARG002
        augment: bool = True,  # noqa: ARG002
        n_features: int = 64,
        patch_size: int = 64,  # noqa: ARG002
        patches_per_slice: int = 4,  # noqa: ARG002
        output_scales: tuple[float, float] = (5.0, 0.5),  # noqa: ARG002
        use_toeplitz: bool = True,  # noqa: ARG002
    ) -> None:
        """Set up the fixed radial encoding, the SVD basis and the two regression networks.

        Parameters
        ----------
        reference_dictionary
            DELICS dictionary that defines the common temporal basis. `None` uses the
            MR2 default signal model and is meant for tests only.
        n_subspace_coefficients
            Number of complex SVD coefficients.
        n_timepoints
            Number of radial echoes, one spoke each.
        image_size
            Edge length of the reconstruction matrix.
        n_readout_samples
            Number of samples per spoke.
        relaxation_bounds
            T1 and T2 range in seconds of the common dictionary; training targets are limited to it.
        parameter_ranges
            Grid of the common dictionary in normalized log coordinates; it determines the basis.
        lr
            Peak Adam learning rate for the OneCycleLR schedule.
        ema_decay
            Exponential moving average decay rate.
        augment
            Apply canonical DELICS geometric and bias-field augmentation to training frames.
        n_features
            Number of full-resolution U-Net features.
        patch_size
            Edge length of the square training patches.
        patches_per_slice
            Number of random patches drawn from each training slice.
        output_scales
            T1 and T2 values in seconds that correspond to a network output of one.
        use_toeplitz
            Use DCF-weighted Toeplitz frame preparation and batched cuFINUFFT noise instead of explicit NUFFTs.
        """
        super().__init__()
        self.save_hyperparameters()
        signal = ReleasedDelics(reference_dictionary) if reference_dictionary else mr2.operators.models.NeuroMRF()
        signalmodel = SubspaceLookup(
            signalmodel=signal,
            n_subspace_coefficients=n_subspace_coefficients,
            parameter_transform=LogRelaxationTransform(bounds=relaxation_bounds),
            parameter_ranges=parameter_ranges,
            n_timepoints=n_timepoints,
        )
        basis = signalmodel.pca.compression_matrix.mH
        self.basis: torch.Tensor
        self.register_buffer('basis', basis.reshape(basis.shape[-2:]).clone())
        acquisition = create_radial_trajectory(n_spokes=n_timepoints, n_readout_samples=n_readout_samples)
        matrix = mr2.data.SpatialDimension(1, image_size, image_size)
        self.nufft = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1), recon_matrix=matrix, encoding_matrix=matrix, traj=acquisition.trajectory
        )
        self.dcf: torch.Tensor
        self.register_buffer('dcf', acquisition.dcf.data.clone())
        self.networks = torch.nn.ModuleList(
            SpatialQuantificationUNet(2 * n_subspace_coefficients, n_features) for _ in range(2)
        )
        self.networks_ema = copy.deepcopy(self.networks)
        self.networks_ema.requires_grad_(False)
        self.networks_ema.eval()
        self._frame_prep: DelicsFramePreparation | None = None
        self._val_cache: dict[int, torch.Tensor] = {}

    def _frame_preparation(self) -> DelicsFramePreparation:
        if self._frame_prep is None or self._frame_prep.basis.device != self.device:
            self._frame_prep = DelicsFramePreparation(self.nufft, self.basis, weight=self.dcf)
        return self._frame_prep

    @torch.no_grad()
    def _features_from_coils(self, coils: torch.Tensor) -> torch.Tensor:
        """Combine coil subspace images with phase-anchored Inati CSM and unit voxel energy."""
        flat = coils.flatten(2)
        dominant = torch.linalg.eigh(flat @ flat.mH)[1][..., -1]
        dominant = dominant * torch.sgn(dominant[..., :1]).conj()
        calibration = einops.einsum(dominant.conj(), coils, 'batch coeff, batch coeff coil z y x -> batch coil z y x')
        csm = mr2.algorithms.csm.inati(calibration, smoothing_width=11, n_iterations=10, extrapolate=True)
        csm = torch.where(torch.isfinite(csm), csm, 0.0)
        image = (csm[:, None].conj() * coils).sum(2)[:, :, 0]
        energy = torch.linalg.vector_norm(image, dim=1, keepdim=True)
        image = image / energy.clamp_min(torch.finfo(energy.dtype).tiny)
        return torch.view_as_real(image).movedim(-1, 2).flatten(1, 2)

    @torch.no_grad()
    def features(self, kspace: torch.Tensor) -> torch.Tensor:
        """Compute the fixed network input from radial k-space."""
        if kspace.shape[1] < len(self.basis):
            raise ValueError('K-space has fewer time points than the temporal basis.')
        (frames,) = self.nufft.H(self.dcf * kspace[:, : len(self.basis)])
        coils = einops.einsum(self.basis.conj(), frames, 'time coeff, batch time coil z y x -> batch coeff coil z y x')
        del frames
        return self._features_from_coils(coils)

    def forward(self, kspace: torch.Tensor) -> torch.Tensor:
        """Estimate relaxation times from radial k-space.

        Parameters
        ----------
        kspace
            Radial data with shape `(batch, time, coils, 1, 1, samples)`.

        Returns
        -------
            Unclipped T1 and T2 maps in seconds with shape `(batch, 2, y, x)`.
        """
        return self._predict_from_features(self.features(kspace))

    def _predict_from_features(self, features: torch.Tensor) -> torch.Tensor:
        networks = self.networks if self.training else self.networks_ema
        scaled = torch.cat([network(features) for network in networks], dim=1)
        return scaled * scaled.new_tensor(self.hparams.output_scales)[:, None, None]

    @torch.no_grad()
    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:  # noqa: ANN401
        """Encode training coil frames radially, add white noise and keep only features and targets."""
        _ = dataloader_idx
        if not self.training or not isinstance(batch, dict) or 'delics' not in batch:
            return batch
        sample = batch['delics']
        if self.hparams.use_toeplitz:
            coils, targets = self._frame_preparation()(sample, augment=self.hparams.augment)
            return {
                'features': self._features_from_coils(coils),
                **{key: targets[key] for key in ('t1', 't2', 'm0', 'mask')},
            }
        if self.hparams.augment:
            frames, targets = augment_delics_frames(sample)
        else:
            frames = sample.pop('frames').to(torch.complex64)
            targets = sample
        (kspace,) = self.nufft(frames[:, :, :, None])
        del frames
        # Complex standard normal samples have unit total variance.
        kspace.add_(mr2.utils.unsqueeze_right(targets['noise_std'], kspace.ndim - 1) * torch.randn_like(kspace))
        return {'features': self.features(kspace), **{key: targets[key] for key in ('t1', 't2', 'm0', 'mask')}}

    def training_step(self, batch: dict[str, torch.Tensor], _batch_idx: int) -> torch.Tensor:
        """Minimize the masked relative difference on random, randomly flipped patches."""
        mask = parameter_mask(batch['mask'].bool(), batch['t1'], batch['t2'], batch['m0'])
        scales = batch['t1'].new_tensor(self.hparams.output_scales)[:, None, None]
        # Limit targets to the dictionary range; this also keeps the denominator positive.
        targets = torch.stack(
            [
                batch[name].clamp(*bounds)
                for name, bounds in zip(('t1', 't2'), self.hparams.relaxation_bounds, strict=True)
            ],
            dim=1,
        )
        targets = torch.where(mask[:, None], targets / scales, 1.0)
        data = torch.cat([batch['features'], targets, mask[:, None].float()], dim=1)
        # Draw corners among patches with more than one percent supervised voxels.
        size, n_patches = self.hparams.patch_size, self.hparams.patches_per_slice
        coverage = torch.nn.functional.avg_pool2d(mask[:, None].float(), size, stride=1).flatten(1)
        valid = (coverage > 0.01).float()
        valid = torch.where(valid.sum(1, keepdim=True) > 0, valid, 1.0)
        corners = torch.multinomial(valid, n_patches, replacement=True)
        offsets = torch.arange(size, device=data.device)
        flip_y, flip_x = torch.rand(2, *corners.shape, 1, device=data.device) < 0.5
        rows = corners[..., None] // (mask.shape[-1] - size + 1) + torch.where(flip_y, size - 1 - offsets, offsets)
        columns = corners[..., None] % (mask.shape[-1] - size + 1) + torch.where(flip_x, size - 1 - offsets, offsets)
        slices = torch.arange(len(data), device=data.device)[:, None, None, None]
        patches = data[slices, :, rows[..., None], columns[:, :, None]].flatten(0, 1).movedim(-1, 1)
        features, targets, mask = patches[:, :-3], patches[:, -3:-1], patches[:, -1:]
        prediction = torch.cat([network(features) for network in self.networks], dim=1)
        relative_difference = ((prediction - targets) / targets).abs() * mask
        # The networks share no parameters, so the summed loss trains each on its own term.
        loss_t1, loss_t2 = relative_difference.sum((0, 2, 3)) / mask.sum().clamp_min(1)
        loss = loss_t1 + loss_t2
        self.log_dict(
            {'train/relative_t1': loss_t1, 'train/relative_t2': loss_t2, 'train/loss': loss},
            on_step=False,
            on_epoch=True,
            batch_size=len(patches),
        )
        return loss

    def relaxation_metrics(
        self, reference: torch.Tensor, prediction: torch.Tensor, mask: torch.Tensor, display_range: tuple[float, float]
    ) -> MapMetrics:
        """Evaluate one map with the unclipped metrics of the PINQI experiment."""
        return evaluate_map(prediction, reference, mask, display_range)

    def validation_step(self, batch: DelicsRadialReferenceBatch, batch_idx: int) -> None:
        """Log held-out metrics for monitoring; they select neither checkpoint nor hyperparameter."""
        mask = parameter_mask(batch['mask'].bool(), batch['reference_t1'], batch['reference_t2'], batch['reference_m0'])
        batch_size = len(mask)
        if batch_idx not in self._val_cache:
            self._val_cache[batch_idx] = self.features(batch['kspace']).cpu()
        prediction_maps = self._predict_from_features(self._val_cache[batch_idx].to(self.device))
        for name, prediction, display_range in zip(
            ('t1', 't2'), prediction_maps.unbind(1), ((0, 2), (0, 0.2)), strict=True
        ):
            result = self.relaxation_metrics(batch[f'reference_{name}'], prediction, mask, display_range)
            self.log_dict(
                {
                    f'val/mae_{name}': result.mae,
                    f'val/ssim_{name}': result.ssim,
                    f'val/hfen_{name}': result.hfen,
                },
                batch_size=batch_size,
            )

    def teardown(self, stage: str) -> None:
        """Release cached validation features and native cuFINUFFT plans."""
        self._val_cache.clear()
        if self._frame_prep is not None:
            self._frame_prep.close()
            self._frame_prep = None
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
        update_ema_weights(self.networks, self.networks_ema, self.hparams.ema_decay)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Use Adam with canonical 10% warmup and cosine OneCycleLR decay."""
        optimizer = torch.optim.Adam(self.networks.parameters(), lr=self.hparams.lr, betas=(0.5, 0.999))
        return make_one_cycle_lr(
            optimizer, self.hparams.lr, int(self.trainer.estimated_stepping_batches), cycle_momentum=False
        )
