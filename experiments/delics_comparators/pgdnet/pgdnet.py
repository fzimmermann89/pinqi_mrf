"""Non-Cartesian PGD-Net comparator for 320-echo radial DELICS.

Independent reimplementation of the unrolled proximal gradient network of
Chen, Davies and Golbabaee, "Deep Unrolling for Magnetic Resonance Fingerprinting",
arXiv:2201.09375 (2022), which extends "Compressive MR Fingerprinting Reconstruction
with Neural Proximal Gradient Iterations", MICCAI 2020 (arXiv:2006.15271).
No code was taken from https://github.com/edongdongchen/PGD-Net, which carries no license.
See ``README.md`` in this directory for the adaptations to the DELICS experiment.
"""

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import einops
import lightning.pytorch as pl
import mr2
import torch
from lightning.pytorch.core.optimizer import LightningOptimizer

from pinqi_mrf.data import BatchType
from pinqi_mrf.delics_frames import DelicsFrameBatch, DelicsFramePreparation, _draw_transform, _warp
from pinqi_mrf.pinqi import PINQI, ParameterTuple
from pinqi_mrf.supervised import SupervisedModule


class BlochDecoder(torch.nn.Module):
    """Voxelwise surrogate of the subspace-compressed fingerprint, normalized to unit RMS norm."""

    scale: torch.Tensor
    basis: torch.Tensor
    log_bounds: torch.Tensor

    def __init__(
        self, basis: torch.Tensor, bounds: Sequence[Sequence[float]], n_hidden: Sequence[int] = (300,)
    ) -> None:
        """Initialize the decoder.

        Parameters
        ----------
        basis
            Temporal subspace basis with shape `(time, coefficient)` whose coefficients are predicted.
            It is stored to detect a decoder trained for another sequence or basis.
        bounds
            Lower and upper T1 and T2 in seconds of the simulated fingerprints.
        n_hidden
            Widths of the hidden layers. One layer of 300 units follows the authors' network.
        """
        super().__init__()
        self.net = mr2.nn.nets.MLP(2, 2 * basis.shape[-1], activation='relu', n_features=n_hidden)
        self.register_buffer('basis', basis.clone())
        self.register_buffer('log_bounds', torch.tensor(bounds, dtype=torch.float32).log())
        self.register_buffer('scale', torch.ones(()))

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        """Predict complex subspace coefficients of unit proton density, divided by `scale`.

        Parameters
        ----------
        t1
            T1 in seconds with shape `(batch, *other)`. Values are clamped to the simulated range.
        t2
            T2 in seconds with the same shape.

        Returns
        -------
            Coefficients with shape `(batch, coefficient, *other)`.
        """
        lower, upper = self.log_bounds.unbind(-1)
        log_time = torch.stack((t1, t2), dim=-1).clamp_min(1e-6).log().clamp(lower, upper)
        coefficients = self.net(2 * (log_time - lower) / (upper - lower) - 1).unflatten(-1, (-1, 2))
        return torch.view_as_complex(coefficients.contiguous()).movedim(-1, 1)


class PGDNet(torch.nn.Module):
    r"""Unrolled proximal gradient descent with an encoder-decoder proximal operator.

    Each of the stages applies Eq. 4 of the paper,

    .. math::
        g^{(t+1)} = x^{(t)} + \alpha^{(t)} H^H (y - H x^{(t)}), \qquad
        m^{(t+1)} = \mathcal{G}(g^{(t+1)}), \qquad
        x^{(t+1)} = \rho^{(t+1)} \mathcal{B}(T_1^{(t+1)}, T_2^{(t+1)}),

    starting at :math:`x^{(0)} = 0`. The encoder :math:`\mathcal{G}` is shared by all stages, the step sizes
    are learned for each stage and the fingerprint decoder :math:`\mathcal{B}` is frozen.
    """

    map_scales: torch.Tensor

    def __init__(
        self,
        decoder: BlochDecoder,
        n_stages: int = 5,
        n_features: Sequence[int] = (64, 128, 256, 512),
        map_scales: tuple[float, float] = (1.0, 0.1),
    ) -> None:
        """Initialize the network.

        Parameters
        ----------
        decoder
            Pretrained fingerprint decoder. Its parameters are frozen.
        n_stages
            Number of unrolled proximal gradient iterations.
        n_features
            Features of the shared U-Net encoder at each resolution level.
        map_scales
            T1 and T2 in seconds that correspond to an encoder output of one.
        """
        super().__init__()
        self.decoder = decoder.requires_grad_(False)
        self.encoder = mr2.nn.nets.UNet(
            n_dim=2,
            n_channels_in=2 * decoder.basis.shape[-1],
            n_channels_out=4,
            attention_depths=(),
            n_features=n_features,
        )
        self.step_sizes = torch.nn.Parameter(torch.ones(n_stages))
        self.register_buffer('map_scales', torch.tensor(map_scales))

    def proximal(self, image: torch.Tensor) -> tuple[torch.Tensor, ParameterTuple]:
        """Map coefficient images to parameter maps and their fingerprints.

        Parameters
        ----------
        image
            Gradient-updated coefficient images with shape `(batch, coefficient, 1, 1, y, x)`.

        Returns
        -------
            Coefficient images of the predicted maps, and complex proton density and T1 and T2
            in seconds with shape `(batch, 1, 1, y, x)`. T1 and T2 are not yet clamped.
        """
        channels = einops.rearrange(
            torch.view_as_real(image), 'batch coeff 1 1 y x complex -> batch (coeff complex) y x'
        )
        maps = einops.rearrange(self.encoder(channels.contiguous()), 'batch maps y x -> maps batch 1 1 y x')
        t1, t2 = maps[0] * self.map_scales[0], maps[1] * self.map_scales[1]
        rho = torch.complex(maps[2], maps[3])
        return rho[:, None] * self.decoder(t1, t2), (rho, t1, t2)

    def forward(
        self,
        rhs: torch.Tensor,
        normal_operator: mr2.operators.LinearOperator,
        *,
        kspace_norm_sq: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], list[ParameterTuple], list[torch.Tensor]]:
        """Reconstruct coefficient images and parameter maps using the normal equations.

        Uses ``H^H (y - H x) = rhs - (H^H H) x`` and returns raw squared k-space errors
        ``||y||^2 - 2 Re<rhs, x> + Re<x, (H^H H) x>`` when ``kspace_norm_sq`` is given.
        """
        image: torch.Tensor | float = 0.0
        gradient = rhs
        images: list[torch.Tensor] = []
        parameters: list[ParameterTuple] = []
        sq_errors: list[torch.Tensor] = []
        for stage, raw_step_size in enumerate(self.step_sizes):
            step_size = raw_step_size.clamp(1e-4, 5.0)
            image, parameter = self.proximal(image + step_size * gradient)
            images.append(image)
            parameters.append(parameter)
            if kspace_norm_sq is not None or stage + 1 < len(self.step_sizes):
                (normal_image,) = normal_operator(image)
                if kspace_norm_sq is not None:
                    sq_errors.append(
                        kspace_norm_sq
                        - 2.0 * (rhs.conj() * image).real.sum()
                        + (image.conj() * normal_image).real.sum()
                    )
                gradient = rhs - normal_image
        return images, parameters, sq_errors

    def forward_explicit(
        self, kspace: torch.Tensor, acquisition: mr2.operators.LinearOperator, *, final_residual: bool = True
    ) -> tuple[list[torch.Tensor], list[ParameterTuple], list[torch.Tensor]]:
        """Explicit forward/adjoint NUFFT unrolling (used when ``use_toeplitz=False``)."""
        image: torch.Tensor | float = 0.0
        residual = kspace
        images: list[torch.Tensor] = []
        parameters: list[ParameterTuple] = []
        dc_losses: list[torch.Tensor] = []
        for stage, raw_step_size in enumerate(self.step_sizes):
            step_size = raw_step_size.clamp(1e-4, 5.0)
            (gradient,) = acquisition.H(residual)
            image, parameter = self.proximal(image + step_size * gradient)
            images.append(image)
            parameters.append(parameter)
            if final_residual or stage + 1 < len(self.step_sizes):
                residual = kspace - acquisition(image)[0]
                dc_losses.append(torch.view_as_real(residual).square().mean())
        return images, parameters, dc_losses


class PGDNetModule(SupervisedModule):
    """Train and evaluate PGD-Net on the data and with the metrics of the PINQI experiment.

    PGD-Net only uses explicit forward and adjoint NUFFTs. The inherited Toeplitz operator serves
    the CG reconstruction with dictionary matching that is reported next to it as a control.
    """

    def __init__(
        self,
        decoder_checkpoint: Path | None = None,
        encoder_checkpoint: Path | None = None,
        n_stages: int = 5,
        n_features_encoder: Sequence[int] = (64, 128, 256, 512),
        n_hidden_decoder: Sequence[int] = (300,),
        map_scales: tuple[float, float] = (1.0, 0.1),
        map_loss_weights: tuple[float, float, float] = (1.0, 0.3, 0.6),
        data_consistency_weight: float = 1e-3,
        use_toeplitz: bool = True,
        **kwargs: object,
    ) -> None:
        """Initialize the module.

        Parameters
        ----------
        decoder_checkpoint
            Decoder written by ``train_decoder.py``. Required to start training; a module checkpoint
            contains the decoder.
        encoder_checkpoint
            Module checkpoint of a single-stage run of the same fold that initializes the encoder.
        n_stages
            Number of unrolled iterations.
        n_features_encoder
            Features of the shared encoder at each resolution level.
        n_hidden_decoder
            Hidden widths of the fingerprint decoder.
        map_scales
            T1 and T2 in seconds that correspond to an encoder output and a loss value of one.
        map_loss_weights
            Weights of the final-stage T1, T2 and proton density errors.
        data_consistency_weight
            Weight of the k-space error summed over all stages.
        **kwargs
            Arguments of the shared reconstruction module. Only the signal model, geometry, coil
            sensitivity and ``lr`` settings are used.
        """
        if kwargs.get('brainweb_loss_weight'):
            raise ValueError('PGD-Net does not support additional BrainWeb training.')
        super().__init__(**kwargs)  # type: ignore[arg-type]
        # Initialization files are not needed to reload a module checkpoint.
        for name in ('decoder_checkpoint', 'encoder_checkpoint'):
            self.hparams.pop(name, None)
        self.save_hyperparameters(
            {
                'n_stages': n_stages,
                'n_features_encoder': n_features_encoder,
                'n_hidden_decoder': n_hidden_decoder,
                'map_scales': map_scales,
                'map_loss_weights': map_loss_weights,
                'data_consistency_weight': data_consistency_weight,
                'use_toeplitz': use_toeplitz,
            }
        )
        del self.pinqi, self.pinqi_ema
        basis = self.signalmodel.pca.compression_matrix.mH
        decoder = BlochDecoder(basis.reshape(-1, basis.shape[-1]), self.parameter_transform.bounds, n_hidden_decoder)
        self.decoder_is_trained = decoder_checkpoint is not None
        if decoder_checkpoint is not None:
            state = torch.load(decoder_checkpoint, map_location='cpu', weights_only=True)
            decoder.load_state_dict(state)
        self.pgdnet = PGDNet(decoder, n_stages, n_features_encoder, map_scales)
        if encoder_checkpoint is not None:
            checkpoint = torch.load(encoder_checkpoint, map_location='cpu', weights_only=False)
            state = checkpoint['state_dict']
            prefix = 'pgdnet.encoder.'
            self.pgdnet.encoder.load_state_dict(
                {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}
            )
        self.encoding: tuple[mr2.operators.NonUniformFastFourierOp, mr2.operators.LinearOperator, float] | None = None

    def on_fit_start(self) -> None:
        """Refuse an untrained decoder."""
        super().on_fit_start()
        if not self.decoder_is_trained and self.trainer.ckpt_path is None:
            raise ValueError('Training requires decoder_checkpoint; the decoder is frozen.')

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        """Update the weights without the exponential moving average of the PINQI module."""
        pl.LightningModule.optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure)

    def setup_acquisition(self) -> None:
        """Create the explicit radial encoding operator and estimate its norm once."""
        super().setup_acquisition()
        if self.encoding is not None:
            return
        nufft = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1),
            recon_matrix=self.matrix_size,
            encoding_matrix=self.matrix_size,
            traj=self.acquisition.trajectory.to(self.device),
        )
        basis = self.signalmodel.pca.compression_matrix.mH
        basis = basis.reshape(-1, basis.shape[-1])
        encoding = nufft @ mr2.operators.EinsumOp(basis, 'time coeff, batch coeff coil z y x -> batch time coil z y x')
        initial_value = torch.randn(
            (1, basis.shape[-1], 1, *self.matrix_size.zyx),
            dtype=torch.complex64,
            device=self.device,
            generator=torch.Generator(self.device).manual_seed(0),
        )
        norm = (
            self.subspace_gram.operator_norm(initial_value, dim=None)  # type: ignore[union-attr]
            if self.hparams.use_toeplitz
            else (encoding.H @ encoding).operator_norm(initial_value, dim=None)
        )
        self.encoding = (nufft, encoding, float(norm))

    @torch.no_grad()
    def on_after_batch_transfer(self, batch: object, dataloader_idx: int) -> object:
        """Prepare training subspace RHS (Toeplitz + batched cuFINUFFT) or explicit radial k-space."""
        _ = dataloader_idx
        if self.training and isinstance(batch, dict) and 'delics' in batch:
            sample = batch['delics']
            if 'frames' in sample:
                if self.hparams.use_toeplitz:
                    if self._frame_preparation is None:
                        if self.encoding is None:
                            raise RuntimeError('Acquisition operators have not been initialized.')
                        basis = self.signalmodel.pca.compression_matrix.mH
                        self._frame_preparation = DelicsFramePreparation(
                            self.encoding[0], basis.reshape(-1, basis.shape[-1])
                        )
                    batch['delics_coil_rhs'], batch['delics'] = self._frame_preparation(sample)
                else:
                    batch['delics_kspace'], batch['delics'] = self.simulate_kspace(sample)
            else:
                batch['delics_kspace'] = sample['kspace']
        return batch

    def simulate_kspace(self, sample: DelicsFrameBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Acquire augmented coil frames with the NUFFT and add white complex noise.

        Geometry, bias field and noise level are drawn as in
        `pinqi_mrf.delics_frames.DelicsFramePreparation`, which instead returns Toeplitz subspace data.

        Parameters
        ----------
        sample
            Batch of coil frames with shape `(batch, time, coil, y, x)`, reference maps and noise levels.

        Returns
        -------
            K-space with shape `(batch, time, coil, 1, 1, readout)` and the augmented reference maps.
        """
        if self.encoding is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        frames = sample.pop('frames').to(torch.complex64)
        targets = {key: sample[key].clone() for key in ('m0', 't1', 't2', 'mask')}
        for index in range(len(frames)):
            transform = _draw_transform((frames.shape[-2], frames.shape[-1]), frames.device)
            m0 = _warp(sample['m0'][index][None, None], transform)[0, 0]
            maps = torch.stack((sample['t1'][index], sample['t2'][index], sample['mask'][index]))
            t1, t2, mask = _warp(maps[None], transform, nearest=True)[0].unbind()
            mask = mask.bool()
            field = sample['bias_field'][index]
            if mask.any():
                field = field - field[mask].mean()
                field = (field / field[mask].abs().max().clamp_min(1e-6)).clamp(-1, 1)
            else:
                field = torch.zeros_like(field)
            multiplier = 1 + sample['bias_strength'][index] * field
            targets['m0'][index] = m0 * multiplier
            targets['t1'][index], targets['t2'][index], targets['mask'][index] = t1, t2, mask
            for start in range(0, frames.shape[1], 32):
                chunk = slice(start, start + 32)
                frames[index, chunk] = _warp(frames[index, chunk], transform) * multiplier
        (kspace,) = self.encoding[0](frames[:, :, :, None])
        # Complex standard normal samples have unit total variance.
        kspace = kspace + torch.randn_like(kspace) * mr2.utils.unsqueeze_right(sample['noise_std'], kspace.ndim - 1)
        return kspace, targets

    def forward(  # type: ignore[override]
        self, kspace: torch.Tensor, *, final_residual: bool = True
    ) -> tuple[list[torch.Tensor], list[ParameterTuple], list[torch.Tensor], torch.Tensor]:
        """Apply PGD-Net to radial k-space.

        The acquisition operator is divided by the square root of its squared norm without coils. The data
        are divided by the 99th percentile of the voxel magnitude of their back-projection.

        Parameters
        ----------
        kspace
            K-space data with shape `(batch, time, coil, 1, 1, readout)`.
        final_residual
            Compute the last stage residual if the data consistency loss uses it.

        Returns
        -------
            Coefficient images, maps and k-space residuals after each stage in these normalized units,
            and the factor that converts the proton density to the units of the reference M0.
        """
        if self.encoding is None or self.subspace_gram is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        _, encoding, norm = self.encoding
        kspace = kspace[:, : self.signalmodel.n_timepoints]
        if not self.hparams.use_toeplitz:
            enc_scaled = (1.0 / math.sqrt(norm)) * encoding
            (coil_rhs_s,) = enc_scaled.H(kspace)
            sensitivity = mr2.operators.SensitivityOp(self.estimate_initial_csm(coil_rhs_s)[:, None])
            magnitude = torch.linalg.vector_norm(sensitivity.H(coil_rhs_s)[0], dim=1).flatten(start_dim=1)
            scale = mr2.utils.unsqueeze_right(torch.quantile(magnitude, 0.99, dim=1).clamp_min(1e-12), 4)
            images, parameters, dc_losses = self.pgdnet.forward_explicit(
                kspace / scale[:, None],
                enc_scaled @ sensitivity,
                final_residual=final_residual and self.hparams.data_consistency_weight != 0,
            )
            return images, parameters, dc_losses, scale / (math.sqrt(norm) * self.pgdnet.decoder.scale)
        (coil_rhs,) = encoding.H(kspace)
        csm = self.estimate_initial_csm(coil_rhs)
        return self._forward_from_coil_rhs(
            coil_rhs,
            csm,
            norm=norm,
            kspace=kspace if (final_residual and self.hparams.data_consistency_weight != 0) else None,
        )

    def _forward_from_coil_rhs(
        self,
        coil_rhs: torch.Tensor,
        csm: torch.Tensor,
        *,
        norm: float,
        kspace: torch.Tensor | None = None,
        include_dc_without_kspace: bool = False,
    ) -> tuple[list[torch.Tensor], list[ParameterTuple], list[torch.Tensor], torch.Tensor]:
        if self.subspace_gram is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        inv_sqrt_norm = 1.0 / math.sqrt(norm)
        coil_rhs_scaled = inv_sqrt_norm * coil_rhs
        sensitivity = mr2.operators.SensitivityOp(csm[:, None])
        (rhs_unscaled,) = sensitivity.H(coil_rhs_scaled)
        magnitude = torch.linalg.vector_norm(rhs_unscaled, dim=1).flatten(start_dim=1)
        scale = mr2.utils.unsqueeze_right(torch.quantile(magnitude, 0.99, dim=1).clamp_min(1e-12), 4)
        rhs = rhs_unscaled / scale[:, None]
        normal_op = (1.0 / norm) * (sensitivity.H @ self.subspace_gram @ sensitivity)
        kspace_norm_sq = None
        kspace_numel = 0
        if kspace is not None:
            kspace_scaled = kspace / scale[:, None]
            kspace_norm_sq = (kspace_scaled.conj() * kspace_scaled).real.sum()
            kspace_numel = kspace_scaled.numel()
        elif include_dc_without_kspace:
            # ||y||^2 is constant w.r.t. x, so omitting it preserves the exact DC gradient.
            kspace_norm_sq = rhs.new_zeros((), dtype=torch.float32)
            kspace_numel = (
                len(coil_rhs)
                * self.signalmodel.n_timepoints
                * coil_rhs.shape[2]
                * self.acquisition_config.n_readout_samples
            )
        images, parameters, sq_errors = self.pgdnet(rhs, normal_op, kspace_norm_sq=kspace_norm_sq)
        dc_losses = [sq / (2 * kspace_numel) for sq in sq_errors] if kspace_numel else []
        return images, parameters, dc_losses, scale / (math.sqrt(norm) * self.pgdnet.decoder.scale)

    def reconstruct(self, kspace: torch.Tensor) -> ParameterTuple:
        """Return M0 and normalized log-time T1 and T2 of PGD-Net, clamped to the relaxation bounds."""
        _, parameters, _, m0_scale = self(kspace, final_residual=False)
        rho, t1, t2 = parameters[-1]
        return (rho * m0_scale, *self.parameter_transform.physical_to_normalized(t1, t2))

    def cg_control(self, kspace: torch.Tensor) -> ParameterTuple:
        """Reconstruct the same k-space with the CG and dictionary baseline of the PINQI experiment."""
        if self.subspace_gram is None or self.encoding is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        basis = self.signalmodel.pca.compression_matrix.mH
        basis = basis.reshape(-1, basis.shape[-1])
        acquisition = self.acquisition.to(self.device)
        coil_rhs = self.build_coil_rhs(kspace, acquisition, basis, self.encoding[0], coilwise=len(kspace) > 1)
        coil_rhs, csm = self.compress_coils(coil_rhs, self.estimate_initial_csm(coil_rhs))
        rhs, normal_op = PINQI.get_normal_equations(coil_rhs, csm, self.subspace_gram)
        return self.baseline(*PINQI.scale_linear_system(rhs, normal_op, self.subspace_gram_scale))

    def reconstruct_full_kspace(
        self, kspace: torch.Tensor, *, cache_key: tuple[int, int] | None = None
    ) -> tuple[ParameterTuple, ParameterTuple]:
        """Reconstruct PGD-Net and control parameter maps for the inherited validation."""
        if self.encoding is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        if not self.hparams.use_toeplitz:
            return self.reconstruct(kspace), self.cg_control(kspace)
        _, encoding, norm = self.encoding
        if cache_key is not None and cache_key in self._val_cache:
            coil_rhs, csm, *baseline = (tensor.to(self.device) for tensor in self._val_cache[cache_key])
            baseline_tuple = cast(ParameterTuple, tuple(baseline))
        else:
            kspace_t = kspace[:, : self.signalmodel.n_timepoints]
            (coil_rhs,) = encoding.H(kspace_t)
            csm = self.estimate_initial_csm(coil_rhs)
            baseline_tuple = self.cg_control(kspace)
            if cache_key is not None:
                self._val_cache[cache_key] = tuple(t.detach().cpu() for t in (coil_rhs, csm, *baseline_tuple))
        _, parameters, _, m0_scale = self._forward_from_coil_rhs(coil_rhs, csm, norm=norm, kspace=None)
        rho, t1, t2 = parameters[-1]
        prediction = (rho * m0_scale, *self.parameter_transform.physical_to_normalized(t1, t2))
        return prediction, baseline_tuple

    def training_step(self, batch: dict[str, Any], _batch_idx: int) -> torch.Tensor | None:  # type: ignore[override]
        """Compute Eq. 5 of the paper: map errors of the last stage and k-space errors of all stages."""
        reference = cast(BatchType, batch['delics'])
        if 'delics_coil_rhs' in batch:
            if self.encoding is None:
                raise RuntimeError('Acquisition operators have not been initialized.')
            coil_rhs = batch['delics_coil_rhs']
            csm = self.estimate_initial_csm(coil_rhs)
            _, parameters, dc_losses, m0_scale = self._forward_from_coil_rhs(
                coil_rhs,
                csm,
                norm=self.encoding[2],
                include_dc_without_kspace=self.hparams.data_consistency_weight != 0,
            )
        else:
            _, parameters, dc_losses, m0_scale = self(batch['delics_kspace'])
        data_consistency = (
            sum(dc_losses)
            if (self.hparams.data_consistency_weight and dc_losses)
            else m0_scale.new_zeros(())
        )
        mask = self._parameter_mask(reference['mask'].bool(), reference['t1'], reference['t2'], reference['m0'])
        if not mask.any():
            return None
        rho, t1, t2 = (parameter.squeeze(1, 2) for parameter in parameters[-1])
        scale_t1, scale_t2 = self.pgdnet.map_scales
        losses = {
            't1': torch.nn.functional.mse_loss(t1[mask] / scale_t1, reference['t1'][mask] / scale_t1),
            't2': torch.nn.functional.mse_loss(t2[mask] / scale_t2, reference['t2'][mask] / scale_t2),
            'rho': torch.nn.functional.mse_loss(
                rho.abs(), torch.nan_to_num(reference['m0'].abs(), posinf=0.0) / m0_scale.squeeze(1, 2)
            ),
        }
        loss = sum(weight * value for weight, value in zip(self.hparams.map_loss_weights, losses.values(), strict=True))
        loss = loss + self.hparams.data_consistency_weight * data_consistency
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite PGD-Net training loss.')
        self.log_dict(
            {
                'train/loss': loss,
                'train/data_consistency': data_consistency,
                **{f'train/loss_{name}': value for name, value in losses.items()},
                **{
                    f'parameter/step_size_{i}': value.clamp(1e-4, 5.0)
                    for i, value in enumerate(self.pgdnet.step_sizes)
                },
            },
            on_epoch=True,
            batch_size=len(mask),
        )
        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Use Adam with one constant learning rate as in the paper."""
        return torch.optim.Adam(
            [parameter for parameter in self.parameters() if parameter.requires_grad], lr=self.optimizer_config.lr
        )
