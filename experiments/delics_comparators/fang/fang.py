"""Fang SCQ_S: spatially constrained T1 and T2 regression from aliased SVD coefficient images.

Reimplementation of the SVD variant (SCQ_S) of Fang et al., IEEE Trans Med Imaging 38(10):2364-2374, 2019,
doi:10.1109/TMI.2019.2899328. The adaptations to DELICS are listed in the README next to this file.
"""

from pathlib import Path
from typing import Any, cast

import einops
import lightning.pytorch as pl
import mr2
import torch
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig

from pinqi_mrf.acquisition import create_radial_trajectory
from pinqi_mrf.data import DelicsRadialReferenceBatch, check_cache_dictionaries
from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.signal_models import ReleasedDelics, SubspaceLookup
from pinqi_mrf.train import BaseModule, RelaxationTimeValidationResult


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
    fixed SVD basis of the dictionary and combined over coils. No iterative reconstruction,
    Toeplitz operator or learned temporal feature extractor is involved.
    """

    hparams: Any
    _hfen = staticmethod(BaseModule._hfen)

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
        n_features: int = 64,
        patch_size: int = 64,  # noqa: ARG002
        patches_per_slice: int = 4,  # noqa: ARG002
        output_scales: tuple[float, float] = (5.0, 0.5),  # noqa: ARG002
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
            Initial Adam learning rate.
        n_features
            Number of full-resolution U-Net features.
        patch_size
            Edge length of the square training patches.
        patches_per_slice
            Number of random patches drawn from each training slice.
        output_scales
            T1 and T2 values in seconds that correspond to a network output of one.
        """
        super().__init__()
        self.save_hyperparameters()
        signal = ReleasedDelics(reference_dictionary) if reference_dictionary else mr2.operators.models.NeuroMRF()
        self.reference_dictionary_sha256 = signal.dictionary_sha256 if isinstance(signal, ReleasedDelics) else None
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

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Record the dictionary that produced the checkpointed basis."""
        checkpoint['reference_dictionary_sha256'] = self.reference_dictionary_sha256

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Reject a dictionary change before restoring the saved basis."""
        if 'reference_dictionary_sha256' in checkpoint:
            if checkpoint['reference_dictionary_sha256'] != self.reference_dictionary_sha256:
                raise ValueError('The Fang checkpoint uses a different DELICS dictionary.')
        else:
            basis = checkpoint['state_dict']['basis'].to(self.basis)
            if basis.shape != self.basis.shape or not torch.allclose(basis, self.basis, atol=1e-5):
                raise ValueError('The Fang checkpoint uses a different temporal basis.')

    def on_fit_start(self) -> None:
        """Check the radial caches before training."""
        data = cast(Any, self.trainer).datamodule
        if data.frame_folder is None:
            raise ValueError('Fang training requires data.frame_folder.')
        check_cache_dictionaries(data.delics_train_dataset.files, self.reference_dictionary_sha256)

    def on_validation_start(self) -> None:
        """Check the radial caches before validation."""
        data = cast(Any, self.trainer).datamodule
        check_cache_dictionaries(data.delics_val_dataset.files, self.reference_dictionary_sha256)

    @torch.no_grad()
    def features(self, kspace: torch.Tensor) -> torch.Tensor:
        """Compute the fixed network input from radial k-space.

        Each slice is gridded with density compensation, projected on the SVD basis,
        combined over coils with Inati sensitivity maps estimated from the same images,
        and scaled to unit energy per voxel.

        Parameters
        ----------
        kspace
            Radial data with shape `(batch, time, coils, 1, 1, samples)`.

        Returns
        -------
            Real features `(Re c1, Im c1, Re c2, ...)` with shape `(batch, 2 * coefficients, y, x)`.
        """
        if kspace.shape[1] < len(self.basis):
            raise ValueError('K-space has fewer time points than the temporal basis.')
        features = []
        for slice_kspace in kspace[:, : len(self.basis)]:
            (frames,) = self.nufft.H(self.dcf * slice_kspace)
            coils = einops.einsum(self.basis.conj(), frames, 'time coeff, time coil z y x -> coeff coil z y x')
            del frames
            # Sensitivities from the dominant combination of coefficient images.
            flat = coils.flatten(1)
            dominant = torch.linalg.eigh(flat @ flat.mH)[1][:, -1]
            calibration = einops.einsum(dominant.conj(), coils, 'coeff, coeff coil z y x -> coil z y x')
            csm = mr2.algorithms.csm.inati(calibration, smoothing_width=11, n_iterations=10, extrapolate=True)
            csm = torch.where(torch.isfinite(csm), csm, 0.0)
            image = (csm.conj() * coils).sum(1)[:, 0]
            energy = torch.linalg.vector_norm(image, dim=0, keepdim=True)
            image = image / energy.clamp_min(torch.finfo(energy.dtype).tiny)
            features.append(torch.view_as_real(image).movedim(-1, 1).flatten(0, 1))
        return torch.stack(features)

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
        features = self.features(kspace)
        scaled = torch.cat([network(features) for network in self.networks], dim=1)
        return scaled * scaled.new_tensor(self.hparams.output_scales)[:, None, None]

    @torch.no_grad()
    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:  # noqa: ANN401
        """Encode training coil frames radially, add white noise and keep only features and targets."""
        _ = dataloader_idx
        if not self.training or not isinstance(batch, dict) or 'delics' not in batch:
            return batch
        sample = batch['delics']
        features = []
        for frames, noise_std in zip(sample.pop('frames'), sample['noise_std'], strict=True):
            (kspace,) = self.nufft(frames.to(torch.complex64)[None, :, :, None])
            # Complex standard normal samples have unit total variance.
            kspace.add_(noise_std * torch.randn_like(kspace))
            features.append(self.features(kspace))
        return {'features': torch.cat(features), **{key: sample[key] for key in ('t1', 't2', 'm0', 'mask')}}

    def training_step(self, batch: dict[str, torch.Tensor], _batch_idx: int) -> torch.Tensor:
        """Minimize the masked relative difference on random, randomly flipped patches."""
        mask = BaseModule._parameter_mask(batch['mask'].bool(), batch['t1'], batch['t2'], batch['m0'])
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
    ) -> RelaxationTimeValidationResult:
        """Evaluate one map with the unclipped metrics of the PINQI experiment.

        Parameters
        ----------
        reference
            Reference map in seconds with shape `(batch, y, x)`.
        prediction
            Estimated map in seconds with shape `(batch, y, x)`.
        mask
            Reporting mask with shape `(batch, y, x)`.
        display_range
            Window of the additional plot-range SSIM.

        Returns
        -------
            Metrics; the `baseline_*` fields repeat the prediction and carry no information.
        """
        maps = (reference[:, None, None], prediction[:, None, None], prediction[:, None, None])
        return BaseModule._evaluate_relaxation_time_validation(cast(BaseModule, self), *maps, mask, display_range)

    def validation_step(self, batch: DelicsRadialReferenceBatch, _batch_idx: int) -> None:
        """Log held-out metrics for monitoring; they select neither checkpoint nor hyperparameter."""
        mask = BaseModule._parameter_mask(
            batch['mask'].bool(), batch['reference_t1'], batch['reference_t2'], batch['reference_m0']
        )
        for name, prediction, display_range in zip(
            ('t1', 't2'), self(batch['kspace']).unbind(1), ((0, 2), (0, 0.2)), strict=True
        ):
            result = self.relaxation_metrics(batch[f'reference_{name}'], prediction, mask, display_range)
            for metric, value, count in (
                ('mae', result.mae, result.scored_count),
                ('ssim', result.ssim, result.ssim_count),
                ('hfen', result.hfen, result.hfen_count),
            ):
                if count:
                    self.log(f'val/{metric}_{name}', value, batch_size=count)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Use Adam with a constant rate for half of the epochs, then a linear decay towards zero."""
        optimizer = torch.optim.Adam(self.networks.parameters(), lr=self.hparams.lr, betas=(0.5, 0.999))
        n_epochs = cast(int, self.trainer.max_epochs)
        n_constant = n_epochs // 2
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: 1.0 - max(0, epoch - n_constant) / (n_epochs - n_constant)
        )
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}
