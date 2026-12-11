"""SuperMRF comparator for radial multicoil DELICS (Li et al., QIMS 2025, doi:10.21037/qims-23-1819).

Independent reimplementation from the paper text and Figure 1; no author code was available.
See ``README.md`` in this directory for provenance, adaptations and open ambiguities.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import einops
import h5py
import lightning.pytorch as pl
import mr2
import numpy as np
import torch
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig
from mr2.utils.filters import uniform_filter

from pinqi_mrf.data import DelicsRadialReferenceBatch
from pinqi_mrf.delics_frames import DelicsFramePreparation, augment_delics_frames
from pinqi_mrf.train import BaseModule, make_one_cycle_lr, update_ema_weights


class SuperMRFNet(torch.nn.Module):
    """Ten-layer residual encoder-decoder of SuperMRF (Figure 1 of the paper).

    Five ``CONV + ReLU`` blocks (``n256k3s1p1``), four ``DECONV + ReLU`` blocks
    (``n256k3s1p'1``) and one final ``DECONV`` (``n{targets}k3s1p'1``) without
    activation. All layers keep the spatial size, so the receptive field is 21 x 21,
    which equals the published training patch. The outputs of encoder blocks 4, 3, 2
    and 1 are added to the outputs of decoder layers 1, 2, 3 and 4 before their ReLU.
    """

    def __init__(self, n_channels_in: int, n_channels_out: int, n_features: int = 256) -> None:
        """Initialize the network.

        Parameters
        ----------
        n_channels_in
            Number of real input channels, two per complex coefficient image.
        n_channels_out
            Number of real output maps.
        n_features
            Number of filters per hidden layer.
        """
        super().__init__()
        self.encoder = torch.nn.ModuleList(
            torch.nn.Conv2d(n_channels_in if layer == 0 else n_features, n_features, kernel_size=3, padding=1)
            for layer in range(5)
        )
        self.decoder = torch.nn.ModuleList(
            torch.nn.ConvTranspose2d(n_features, n_features, kernel_size=3, padding=1) for _ in range(4)
        )
        self.output = torch.nn.ConvTranspose2d(n_features, n_channels_out, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map coefficient images to parameter maps.

        Parameters
        ----------
        x
            Real input with shape `(batch, n_channels_in, y, x)`.

        Returns
        -------
            Real output with shape `(batch, n_channels_out, y, x)`.
        """
        skips = []
        for convolution in self.encoder:
            x = torch.nn.functional.relu(convolution(x))
            skips.append(x)
        skips.pop()
        for deconvolution in self.decoder:
            x = torch.nn.functional.relu(deconvolution(x) + skips.pop())
        return self.output(x)


def smooth_phase(image: torch.Tensor, width: int = 11) -> torch.Tensor:
    """Return the unit phase of a spatially box-filtered complex image; one where the filtered image vanishes."""
    smooth = uniform_filter(image, width, dim=(-2, -1))
    magnitude = smooth.abs()
    return torch.where(magnitude > 0, smooth / magnitude.clamp_min(1e-30), 1.0)


@dataclass
class _SuperMRFEncoding:
    """Device-bound radial encoding state kept outside ``state_dict``."""

    nufft: mr2.operators.NonUniformFastFourierOp
    dcf: torch.Tensor
    dcf_weight: torch.Tensor
    basis: torch.Tensor
    gain: torch.Tensor
    subspace_gram_dcf: mr2.operators.LinearOperator | None


class SuperMRFModule(BaseModule):
    r"""Train and apply SuperMRF on radial multicoil DELICS data.

    The network maps three coefficient images of the density-compensated radial adjoint to
    :math:`T_1`, :math:`T_2` and complex :math:`M_0`. With the fingerprint interpolant
    :math:`B`, the first three temporal basis vectors :math:`U` and

    .. math::
        S = g^{-1} C^H A^H W A C

    (sensitivities :math:`C`, per-frame radial NUFFT :math:`A`, density compensation
    :math:`W`, smooth-image gain :math:`g` of :math:`A^H W A`), training minimizes

    .. math::
        L = L_1(q, q^*) + \lambda_2 L_2(U^H B(q), U^H B(q^*)) + \lambda_3 L_3(U^H S B(q), U^H S B(q^*)).

    Inference is one adjoint and one feedforward pass; no dictionary or iteration is used.
    By default ``use_toeplitz=True`` accelerates training data synthesis and the self-consistency
    term via DCF-weighted Toeplitz operators; set ``use_toeplitz=False`` for explicit NUFFTs.
    """

    scales: torch.Tensor

    def __init__(
        self,
        n_features: int = 256,
        n_input_coefficients: int = 3,
        signal_loss_weight: float = 1.0,
        consistency_loss_weight: float = 1.0,
        lr_decay_epoch_fraction: float = 0.8,
        lr_decay_factor: float = 0.2,
        use_toeplitz: bool = True,
        augment: bool = True,
        **kwargs: object,
    ) -> None:
        r"""Initialize SuperMRF on the shared signal model, trajectory and validation metrics.

        Parameters
        ----------
        n_features
            Number of filters per hidden layer.
        n_input_coefficients
            Number of leading temporal coefficients in the network input and in the signal losses.
        signal_loss_weight
            Weight :math:`\lambda_2` of the synthesized clean coefficient loss.
        consistency_loss_weight
            Weight :math:`\lambda_3` of the synthesized loss after radial sampling and adjoint reconstruction.
        lr_decay_epoch_fraction
            Fraction of the epochs after which the learning rate is reduced once.
        lr_decay_factor
            Factor of the learning-rate reduction.
        use_toeplitz
            Use DCF-weighted Toeplitz operators and batched cuFINUFFT frame preparation instead of explicit NUFFTs.
        augment
            Apply canonical DELICS geometric and bias-field augmentation to training frames.
        **kwargs
            Arguments of the shared base module. Signal model, trajectory, coil calibration,
            ``lr`` and ``weight_decay`` are used; PINQI network, loss and EMA arguments are not.
        """
        super().__init__(**kwargs)  # type: ignore[arg-type]
        if not 1 <= n_input_coefficients <= self.acquisition_config.n_subspace_coefficients:
            raise ValueError('n_input_coefficients must be between 1 and n_subspace_coefficients.')
        self.save_hyperparameters(
            {
                'n_features': n_features,
                'n_input_coefficients': n_input_coefficients,
                'signal_loss_weight': signal_loss_weight,
                'consistency_loss_weight': consistency_loss_weight,
                'lr_decay_epoch_fraction': lr_decay_epoch_fraction,
                'lr_decay_factor': lr_decay_factor,
                'use_toeplitz': use_toeplitz,
                'augment': augment,
            }
        )
        # Built by the shared base class, but neither trained, stored nor called here.
        del self.pinqi, self.pinqi_ema, self.baseline
        self.net = SuperMRFNet(2 * n_input_coefficients, 4, n_features)
        self.net_ema = copy.deepcopy(self.net)
        self.net_ema.requires_grad_(False)
        self.net_ema.eval()
        # Normalization of T1 (s), T2 (s) and |M0|, set from training references and stored in the checkpoint.
        self.register_buffer('scales', torch.full((3,), torch.nan))
        self._encoding: _SuperMRFEncoding | None = None
        self._frame_prep: DelicsFramePreparation | None = None
        self._fingerprints: torch.Tensor | None = None

    def on_fit_start(self) -> None:
        """Set the map normalization from the reference maps of the training subjects only."""
        data = cast(Any, self.trainer).datamodule
        if getattr(data, 'brainweb_loss_weight', 0):
            raise ValueError('SuperMRF is trained on DELICS only; set brainweb_loss_weight to 0.')
        dataset = data.delics_train_dataset
        if torch.isfinite(self.scales).all():
            return
        values: list[list[torch.Tensor]] = [[], [], []]
        for file_index, (path, _case) in enumerate(dataset.files):
            slices = sorted(slice_index for file, slice_index in dataset.samples if file == file_index)
            with h5py.File(path, 'r') as handle:
                t1 = torch.as_tensor(handle['reference_t1'][slices], dtype=torch.float32)
                t2 = torch.as_tensor(handle['reference_t2'][slices], dtype=torch.float32)
                m0 = torch.as_tensor(handle['reference_m0'][slices], dtype=torch.complex64)
                mask = self._parameter_mask(torch.as_tensor(handle['mask'][slices], dtype=torch.bool), t1, t2, m0)
            for store, parameter in zip(values, (t1, t2, m0.abs()), strict=True):
                store.append(parameter[mask])
        if not sum(len(value) for value in values[0]):
            raise ValueError('The training references contain no tissue voxel.')
        scales = [np.quantile(torch.cat(value).numpy(), 0.99) for value in values]
        self.scales.copy_(torch.tensor(scales, dtype=torch.float32))

    def on_validation_start(self) -> None:
        """Skip Toeplitz operator setup during validation."""

    def encoding(self) -> _SuperMRFEncoding:
        """Return explicit NUFFT, DCF, basis, adjoint gain and optional Toeplitz Gram on the active device."""
        if self._encoding is not None and self._encoding.dcf.device == self.device:
            return self._encoding
        acquisition = self.acquisition.to(self.device)
        nufft = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1),
            recon_matrix=self.matrix_size,
            encoding_matrix=self.matrix_size,
            traj=acquisition.trajectory,
        )
        radius = (
            (
                torch.arange(self.acquisition_config.n_readout_samples, device=self.device)
                - self.acquisition_config.n_readout_samples // 2
            )
            .abs()
            .float()
        )
        dcf = torch.where(radius > 0, radius, 0.25)
        basis = self.signalmodel.pca.compression_matrix.mH
        basis = basis.squeeze(tuple(range(basis.ndim - 2)))
        y, x = torch.meshgrid(
            *(torch.arange(size, device=self.device) - size // 2 for size in self.matrix_size.zyx[1:]),
            indexing='ij',
        )
        smooth = torch.exp(-(x.square() + y.square()) / (2 * (len(radius) / 8) ** 2)).to(torch.complex64)
        with torch.no_grad():
            (response,) = nufft.H(nufft(smooth.expand(len(basis), 1, 1, -1, -1))[0] * dcf)
            gain = (smooth * response.mean(0)).real.sum() / smooth.real.square().sum()
        dcf_weight = dcf.expand_as(acquisition.dcf.data)
        subspace_gram_dcf = (
            nufft.toeplitz(weight=dcf_weight, subspace=self.signalmodel.pca, subspace_dim=1)
            if self.hparams.use_toeplitz
            else None
        )
        self._encoding = _SuperMRFEncoding(nufft, dcf, dcf_weight, basis, gain, subspace_gram_dcf)
        self._frame_prep = None
        return self._encoding

    def adjoint(self, kspace: torch.Tensor) -> torch.Tensor:
        """Apply the density-compensated adjoint NUFFT and project onto the temporal basis."""
        enc = self.encoding()
        (frames,) = enc.nufft.H(kspace[:, : len(enc.basis)] * enc.dcf)
        return (
            einops.einsum(enc.basis.conj(), frames, 'time coeff, batch time coil z y x -> batch coeff coil z y x')
            / enc.gain
        )

    def combine(self, coil_images: torch.Tensor, csm: torch.Tensor) -> torch.Tensor:
        """Combine coils and keep the network coefficients, normalized by the training M0 scale."""
        coil_images = coil_images[:, : self.hparams.n_input_coefficients]
        return (csm[:, None].conj() * coil_images).sum(2)[:, :, 0] / self.scales[2]

    def sample(self, signal: torch.Tensor, csm: torch.Tensor) -> torch.Tensor:
        """Apply radial sampling and the adjoint reconstruction of the network input to clean coefficients."""
        enc = self.encoding()
        if enc.subspace_gram_dcf is not None:
            coil_signal = csm[:, None] * signal[:, :, None, None]
            (aliased_coils,) = enc.subspace_gram_dcf(coil_signal)
            return (csm[:, None].conj() * aliased_coils[:, : self.hparams.n_input_coefficients]).sum(2)[
                :, :, 0
            ] / enc.gain
        coil_signal = csm[:, None] * signal[:, :, None, None] * self.scales[2]
        frames = einops.einsum(enc.basis, coil_signal, 'time coeff, batch coeff coil z y x -> batch time coil z y x')
        (kspace,) = enc.nufft(frames)
        return self.combine(self.adjoint(kspace), csm)

    def estimate_maps(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the network to adjoint coefficient images.

        Parameters
        ----------
        image
            Adjoint coefficient images with shape `(batch, n_input_coefficients, y, x)`.

        Returns
        -------
            Complex :math:`M_0` in units of the M0 scale, :math:`T_1` and :math:`T_2` in
            seconds, each with shape `(batch, y, x)`.
        """
        if not torch.isfinite(self.scales).all():
            raise RuntimeError('The map normalization is unset; fit the model or load a trained checkpoint.')
        channels = einops.rearrange(torch.view_as_real(image), 'batch coeff y x complex -> batch (coeff complex) y x')
        network = self.net if self.training else self.net_ema
        t1, t2, m0_real, m0_imag = network(channels).unbind(1)
        return torch.complex(m0_real, m0_imag), t1 * self.scales[0], t2 * self.scales[1]

    def synthesize(self, m0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        """Interpolate DELICS fingerprints in the common temporal subspace.

        This is the bilinear interpolant of the shared ``SubspaceLookup`` in normalized
        log-time coordinates, evaluated with four table entries per voxel so that
        gradients of full slices fit in memory. The table is read from the signal model
        at first use, after any checkpoint has been restored.

        Parameters
        ----------
        m0
            Complex :math:`M_0` with shape `(batch, y, x)`.
        t1
            :math:`T_1` in seconds with shape `(batch, y, x)`; clamped to the relaxation bounds.
        t2
            :math:`T_2` in seconds with shape `(batch, y, x)`; clamped to the relaxation bounds.

        Returns
        -------
            Clean coefficient images with shape `(batch, coefficient, y, x)`.
        """
        if self._fingerprints is None or self._fingerprints.device != m0.device:
            axes = [torch.linspace(*axis, device=m0.device) for axis in self.acquisition_config.parameter_ranges]
            unit = torch.ones((), dtype=torch.complex64, device=m0.device)
            with torch.no_grad():
                table = torch.cat(
                    [self.signalmodel(unit, rows[:, None], axes[1][None])[0] for rows in axes[0].split(16)], dim=1
                ).reshape(-1, len(axes[0]), len(axes[1]))
            self._fingerprints = torch.cat([table.real, table.imag])[None]
        coordinates = [
            2 * (coordinate - minimum) / (maximum - minimum) - 1
            for coordinate, (minimum, maximum, _) in zip(
                self.parameter_transform.physical_to_normalized(t1, t2),
                self.acquisition_config.parameter_ranges,
                strict=True,
            )
        ]
        grid = torch.stack(coordinates[::-1], dim=-1).flatten(0, 1)[None]
        values = torch.nn.functional.grid_sample(self._fingerprints, grid, padding_mode='border', align_corners=True)
        fingerprint = torch.complex(*values[0].unflatten(0, (2, -1)).unbind(0)).unflatten(1, m0.shape[:2])
        return (m0 * fingerprint).movedim(0, 1)

    def _predict_from_image(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m0, t1, t2 = self.estimate_maps(image)
        (t1_bounds, t2_bounds) = self.acquisition_config.relaxation_bounds
        return m0 * self.scales[2], t1.clamp(*t1_bounds), t2.clamp(*t2_bounds)

    def forward(self, kspace: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # type: ignore[override]
        """Estimate parameter maps from radial k-space with one adjoint and one feedforward pass."""
        coil_images = self.adjoint(kspace)
        return self._predict_from_image(self.combine(coil_images, self.estimate_initial_csm(coil_images)))

    @torch.no_grad()
    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:  # noqa: ANN401
        """Prepare training coil coefficient images (Toeplitz + batched cuFINUFFT) or explicit k-space."""
        _ = dataloader_idx
        if self.training and isinstance(batch, dict) and 'frames' in batch.get('delics', {}):
            sample = batch['delics']
            enc = self.encoding()
            if self.hparams.use_toeplitz:
                if self._frame_prep is None:
                    self._frame_prep = DelicsFramePreparation(enc.nufft, enc.basis, weight=enc.dcf_weight)
                rhs, targets = self._frame_prep(sample, augment=self.hparams.augment)
                for key in ('m0', 't1', 't2', 'mask'):
                    sample[key] = targets[key]
                sample['coil_images'] = rhs / enc.gain
            else:
                if self.hparams.augment:
                    frames, targets = augment_delics_frames(sample)
                    for key in ('m0', 't1', 't2', 'mask'):
                        sample[key] = targets[key]
                    noise_std = targets['noise_std']
                else:
                    frames = sample.pop('frames').to(torch.complex64)
                    noise_std = sample['noise_std']
                (kspace,) = enc.nufft(frames[:, :, :, None])
                sample['kspace'] = kspace + noise_std.reshape(-1, 1, 1, 1, 1, 1) * torch.randn_like(kspace)
        return batch

    def training_step(self, batch: dict[str, Any], _batch_idx: int) -> torch.Tensor:
        """Evaluate the three SuperMRF losses on full training slices."""
        reference = batch['delics']
        coil_images = reference['coil_images'] if 'coil_images' in reference else self.adjoint(reference['kspace'])
        csm = self.estimate_initial_csm(coil_images)
        image = self.combine(coil_images, csm)
        m0, t1, t2 = self.estimate_maps(image)
        signal = self.synthesize(m0, t1, t2)
        aliased = self.sample(signal, csm)

        with torch.no_grad():
            tissue = reference['mask'].bool() & torch.isfinite(reference['t1']) & torch.isfinite(reference['t2'])
            tissue = tissue & torch.isfinite(reference['m0'].abs())
            mask = self._parameter_mask(tissue, reference['t1'], reference['t2'], reference['m0'])
            target_t1 = torch.where(tissue, reference['t1'], 1.0)
            target_t2 = torch.where(tissue, reference['t2'], 1.0)
            target_m0 = torch.where(tissue, reference['m0'], 0.0) / self.scales[2]
            target_signal = self.synthesize(target_m0, target_t1, target_t2)
            # The reference M0 phase follows other sensitivities; rotate it smoothly into the input gauge.
            n_signal = self.hparams.n_input_coefficients
            gauge = smooth_phase((image * target_signal[:, :n_signal].conj()).sum(1))
            target_m0 = target_m0 * gauge
            target_signal = target_signal * gauge[:, None]
            target_aliased = self.sample(target_signal, csm)

        # Relaxation errors average over supervised voxels (none: zero); all other errors over all voxels.
        count = mask.sum().clamp_min(1)
        loss_maps = (
            torch.where(mask, (t1 - target_t1) / self.scales[0], 0.0).square().sum()
            + torch.where(mask, (t2 - target_t2) / self.scales[1], 0.0).square().sum()
        ) / count + (m0 - target_m0).abs().square().mean()
        loss_signal = (signal[:, :n_signal] - target_signal[:, :n_signal]).abs().square().sum(1).mean()
        loss_consistency = (aliased - target_aliased).abs().square().sum(1).mean()
        loss = (
            loss_maps
            + self.hparams.signal_loss_weight * loss_signal
            + self.hparams.consistency_loss_weight * loss_consistency
        )
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite SuperMRF training loss.')
        self.log_dict(
            {
                'train/loss_maps': loss_maps,
                'train/loss_signal': loss_signal,
                'train/loss_consistency': loss_consistency,
            },
            on_epoch=True,
            batch_size=len(mask),
        )
        self.log('train/loss', loss, on_epoch=True, prog_bar=True, batch_size=len(mask))
        return loss

    def _kspace_validation_step(self, batch: DelicsRadialReferenceBatch, batch_idx: int, dataloader_idx: int) -> None:
        """Log unclipped validation metrics of the comparator alone, for monitoring."""

        def _compute() -> tuple[torch.Tensor, ...]:
            coil_images = self.adjoint(batch['kspace'])
            return (self.combine(coil_images, self.estimate_initial_csm(coil_images)),)

        (image,) = self._cached_val((dataloader_idx, batch_idx), _compute)
        m0, t1, t2 = (parameter[:, None, None] for parameter in self._predict_from_image(image))
        parameters = (m0, *self.parameter_transform.physical_to_normalized(t1, t2))
        mask = batch['mask'].bool()
        reference_m0 = batch['reference_m0'][:, None, None]
        result = self.evaluate_parameter_validation(
            parameters,
            parameters,
            mask,
            batch['reference_t1'][:, None, None],
            batch['reference_t2'][:, None, None],
            reference_m0,
        )
        prefix = f'val_{dataloader_idx}'
        self.log_validation_metrics(prefix, result, include_baseline=False)

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        """Run an optimizer update and refresh EMA weights."""
        pl.LightningModule.optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure)
        if (self.global_step + 1) % self.ema_config.update_interval == 0:
            update_ema_weights(self.net, self.net_ema, self.ema_config.decay)

    def teardown(self, stage: str) -> None:
        """Release cached validation inputs and native cuFINUFFT plans."""
        if self._frame_prep is not None:
            self._frame_prep.close()
            self._frame_prep = None
        super().teardown(stage)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Use AdamW with canonical 10% warmup and cosine OneCycleLR decay."""
        optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.optimizer_config.lr,
            betas=(0.9, 0.999),
            weight_decay=self.optimizer_config.weight_decay,
        )
        return make_one_cycle_lr(optimizer, self.optimizer_config.lr, int(self.trainer.estimated_stepping_batches))
