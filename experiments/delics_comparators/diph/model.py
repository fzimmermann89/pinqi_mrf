"""Unconditional MRF-DiPh (Mode D) for 320-echo radial DELICS.

Mayo et al., "Physics informed guided diffusion for accelerated multi-parametric MRI
reconstruction", MICCAI 2025, arXiv:2506.23311. This is the paper's unconditional
ablation, not its conditional base model. The network and Gaussian diffusion are imported
from the authors' ``guided_diffusion`` package (https://github.com/p-mayo/mrf-diph, commit
66e3e82, MIT, derived from OpenAI guided-diffusion). The canonical ``pinqi_mrf`` snapshot
supplies only the shared trajectory, temporal basis, dictionary, sensitivity estimate and
metrics; its Toeplitz operator and operator scaling are not used.
"""

import copy
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import einops
import h5py
import lightning.pytorch as pl
import mr2
import numpy as np
import torch
from guided_diffusion import gaussian_diffusion
from guided_diffusion.nn import update_ema
from guided_diffusion.respace import SpacedDiffusion, space_timesteps
from guided_diffusion.unet import MRFModel
from lightning.pytorch.core.optimizer import LightningOptimizer
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig

from pinqi_mrf.pinqi import ParameterTuple
from pinqi_mrf.train import BaseModule


def complex_to_channels(images: torch.Tensor) -> torch.Tensor:
    """Interleave real and imaginary parts: ``(batch, k, 1, 1, y, x)`` to ``(batch, 2k, y, x)``."""
    return einops.rearrange(torch.view_as_real(images), 'batch k 1 1 y x complex -> batch (k complex) y x')


def channels_to_complex(channels: torch.Tensor) -> torch.Tensor:
    """Invert `complex_to_channels`."""
    images = einops.rearrange(channels.float(), 'batch (k complex) y x -> batch k 1 1 y x complex', complex=2)
    return torch.view_as_complex(images.contiguous())


def temporal_basis(module: BaseModule) -> torch.Tensor:
    """Return the common temporal basis with dimensions time, coefficient."""
    basis = module.signalmodel.pca.compression_matrix.mH
    return basis.squeeze(tuple(range(basis.ndim - 2)))


class RadialSubspaceEncoding:
    """Explicit radial subspace encoding with a density-weighted adjoint.

    As in the released ``NUFFT_Pytorch``, every coefficient image is transformed to all
    samples of the acquisition and the temporal basis is applied in k-space; the adjoint
    multiplies the data by the density compensation first. No Gram kernel is formed.
    Coil images have dimensions batch, coefficient, coil, 1, y, x and k-space has
    dimensions batch, coil, 1, time, readout.
    """

    def __init__(self, module: BaseModule) -> None:
        """Collect all spokes of the DELICS trajectory in one non-uniform transform.

        Parameters
        ----------
        module
            Canonical module on the target device, defining trajectory, basis and matrix size.
        """
        acquisition = module.acquisition.to(module.device)
        trajectory = acquisition.trajectory
        n_timepoints = module.signalmodel.n_timepoints
        self.nufft = mr2.operators.NonUniformFastFourierOp(
            direction=(-2, -1),
            recon_matrix=module.matrix_size,
            encoding_matrix=module.matrix_size,
            traj=mr2.data.KTrajectory(
                trajectory.kz,
                trajectory.ky.reshape(1, 1, 1, n_timepoints, -1),
                trajectory.kx.reshape(1, 1, 1, n_timepoints, -1),
            ),
        )
        self.basis = temporal_basis(module)
        # Analytical radial ramp, normalized to unit mean over the readout.
        self.dcf = acquisition.dcf.data

    def forward(self, coil_images: torch.Tensor) -> torch.Tensor:
        """Sample coil coefficient images on the spoke of each echo."""
        (samples,) = self.nufft(coil_images)
        return torch.einsum('tk,bkcztr->bcztr', self.basis, samples)

    def adjoint(self, kspace: torch.Tensor, weighted: bool = True) -> torch.Tensor:
        """Apply the adjoint, by default after density compensation as in the released code."""
        if weighted:
            kspace = kspace * self.dcf
        (coil_images,) = self.nufft.H(torch.einsum('tk,bcztr->bkcztr', self.basis.conj(), kspace))
        return coil_images


class DiphModule(BaseModule):
    """Train the unconditional coefficient-image prior and reconstruct with MRF-DiPh.

    The canonical base class supplies the trajectory, temporal basis, initial sensitivity
    estimate, discrete dictionary and evaluation metrics. Its PINQI networks are discarded
    and its Toeplitz operators are never set up; the inherited ``forward`` is not usable.
    """

    scale: torch.Tensor

    def __init__(
        self,
        num_channels: int = 128,
        num_res_blocks: int = 2,
        channel_mult: Sequence[int] = (1, 1, 2, 2, 4, 4),
        attention_resolutions: Sequence[int] = (32, 16, 8),
        num_heads: int = 4,
        diffusion_steps: int = 1000,
        lr: float = 1e-4,
        lr_anneal_steps: int = 150_000,
        ema_decay: float = 0.9999,
        sampling_steps: int = 30,
        lmbda: float = 1e-4,
        tau: float = 0.01,
        xi: float = 1.0,
        cg_iterations: int = 5,
        cg_tolerance: float = 1e-5,
        half_precision: bool = True,
        **kwargs: object,
    ) -> None:
        """Initialize the denoiser with the published architecture and sampling parameters.

        Parameters
        ----------
        num_channels
            Base channel count of the guided-diffusion U-Net.
        num_res_blocks
            Residual blocks per resolution level.
        channel_mult
            Channel multipliers from the highest to the lowest resolution.
        attention_resolutions
            Feature-map sizes with self-attention (paper: 28, 14, 7 for 224 pixels).
        num_heads
            Attention heads.
        diffusion_steps
            Number of training diffusion steps with linear betas from 1e-4 to 0.02.
        lr
            Initial learning rate.
        lr_anneal_steps
            Step at which the linearly decayed learning rate would reach zero.
        ema_decay
            Decay of the weight average used for sampling, updated after every step.
        sampling_steps
            Number K of evenly respaced reverse steps.
        lmbda
            Prior weight; ``mu_k = lmbda / sigma_k**2`` for a unit-norm normal operator.
        tau
            Ratio ``gamma_k / mu_k`` of the Bloch-consistency penalty.
        xi
            Fraction of fresh noise re-injected after each step; 0 is deterministic.
        cg_iterations
            Maximum CG iterations of the k-space consistency step.
        cg_tolerance
            CG residual tolerance relative to the norm of the right-hand side.
        half_precision
            Evaluate the denoiser under float16 autocast on CUDA during sampling.
        **kwargs
            Acquisition, dictionary and matching arguments of the canonical base module.
        """
        if lmbda <= 0 or tau <= 0 or not 0 <= xi <= 1:
            raise ValueError('lmbda and tau must be positive and xi must lie in [0, 1].')
        super().__init__(lr=lr, ema_decay=ema_decay, **kwargs)  # type: ignore[arg-type]
        self.save_hyperparameters(
            {
                'num_channels': num_channels,
                'num_res_blocks': num_res_blocks,
                'channel_mult': tuple(channel_mult),
                'attention_resolutions': tuple(attention_resolutions),
                'num_heads': num_heads,
                'diffusion_steps': diffusion_steps,
                'lr_anneal_steps': lr_anneal_steps,
                'sampling_steps': sampling_steps,
                'lmbda': lmbda,
                'tau': tau,
                'xi': xi,
                'cg_iterations': cg_iterations,
                'cg_tolerance': cg_tolerance,
                'half_precision': half_precision,
            }
        )
        del self.pinqi, self.pinqi_ema
        image_size = self.hparams.image_size
        n_channels = 2 * self.hparams.n_subspace_coefficients
        self.denoiser = MRFModel(
            image_size=image_size,
            in_channels=n_channels,
            model_channels=num_channels,
            out_channels=2 * n_channels,  # noise estimate and learned variance interpolation
            num_res_blocks=num_res_blocks,
            attention_resolutions=tuple(image_size // resolution for resolution in attention_resolutions),
            channel_mult=tuple(channel_mult),
            num_heads=num_heads,
            use_scale_shift_norm=True,
            resblock_updown=True,
        )
        self.denoiser_ema = copy.deepcopy(self.denoiser).requires_grad_(False)
        # Training-set intensity normalization, set at the start of fitting and checkpointed.
        self.register_buffer('scale', torch.ones(()))
        self.encoding: RadialSubspaceEncoding | None = None

    def diffusion(self, n_steps: int) -> SpacedDiffusion:
        """Return the linear-beta, noise-predicting, learned-variance diffusion respaced to ``n_steps``."""
        return SpacedDiffusion(
            use_timesteps=space_timesteps(self.hparams.diffusion_steps, str(n_steps)),
            betas=gaussian_diffusion.get_named_beta_schedule('linear', self.hparams.diffusion_steps),
            model_mean_type=gaussian_diffusion.ModelMeanType.EPSILON,
            model_var_type=gaussian_diffusion.ModelVarType.LEARNED_RANGE,
            loss_type=gaussian_diffusion.LossType.MSE,
            rescale_timesteps=False,
        )

    def on_load_checkpoint(self, checkpoint: dict[str, object]) -> None:
        """Keep the saved subject split when restoring a training run."""
        super().on_load_checkpoint(checkpoint)
        if self._trainer is not None and self.trainer.state.fn == TrainerFn.FITTING:
            data = self.trainer.datamodule  # type: ignore[attr-defined]
            saved = checkpoint.get('datamodule_hyper_parameters')
            if not isinstance(saved, Mapping) or any(
                set(saved.get(key, ())) != set(data.hparams[key]) for key in ('train_case_ids', 'val_case_ids')
            ):
                raise ValueError('The checkpoint uses a different DiPh subject split.')

    def on_fit_start(self) -> None:
        """Verify the basis of the cached targets and take the normalization of the training subjects."""
        data = self.trainer.datamodule  # type: ignore[attr-defined]
        basis = temporal_basis(self)
        if data.basis.shape != basis.shape or not torch.allclose(data.basis.to(basis), basis, atol=1e-5):
            raise ValueError('The prepared targets use another temporal basis than this model.')
        if not np.isfinite(data.scale) or data.scale <= 0:
            raise ValueError(f'The training coefficient scale must be finite and positive, got {data.scale}.')
        if self.trainer.ckpt_path is None:
            self.scale.fill_(data.scale)
        elif not torch.isclose(self.scale, self.scale.new_tensor(data.scale)):
            raise ValueError('The checkpoint uses a different DiPh coefficient scale.')
        self._training_diffusion = self.diffusion(self.hparams.diffusion_steps)

    def training_step(self, batch: torch.Tensor, _batch_idx: int) -> torch.Tensor:
        """Minimize the noise-prediction error plus the variational bound of the learned variance."""
        images = batch / self.scale
        steps = torch.randint(self.hparams.diffusion_steps, (len(images),), device=self.device)
        terms = self._training_diffusion.training_losses(self.denoiser, images, steps)
        self.log_dict({f'train/{name}': value.mean() for name, value in terms.items()}, batch_size=len(images))
        return terms['loss'].mean()

    def optimizer_step(
        self,
        epoch: int,
        batch_idx: int,
        optimizer: torch.optim.Optimizer | LightningOptimizer,
        optimizer_closure: Callable[[], Any] | None = None,
    ) -> None:
        """Update the weights and their exponential moving average."""
        pl.LightningModule.optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure)
        update_ema(self.denoiser_ema.parameters(), self.denoiser.parameters(), rate=self.hparams.ema_decay)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Use AdamW without weight decay and the linear decay of the released training script."""
        optimizer = torch.optim.AdamW(self.denoiser.parameters(), lr=self.hparams.lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: max(0.0, 1 - step / self.hparams.lr_anneal_steps)
        )
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}

    def setup_encoding(self) -> None:
        """Create the explicit encoding operator on the current device, outside timed inference."""
        self.encoding = RadialSubspaceEncoding(self)

    @torch.no_grad()
    def reconstruct(self, kspace: torch.Tensor, generator: torch.Generator | None = None) -> ParameterTuple:
        """Run Algorithm 1 of MRF-DiPh with the unconditional prior.

        Parameters
        ----------
        kspace
            Noisy radial data with dimensions batch, time, coil, 1, 1, readout.
        generator
            Random generator on the model device for the initial and re-injected noise.

        Returns
        -------
            ``(m0, t1, t2)`` with dimensions batch, 1, 1, y, x. Relaxation times use the
            normalized-log coordinates of the dictionary.
        """
        if self.encoding is None:
            raise RuntimeError('Call setup_encoding first.')
        encoding = self.encoding
        kspace = kspace[:, : len(encoding.basis)].squeeze(-2).movedim(1, -2)
        # Shared calibration: the canonical estimator on the unweighted adjoint, as for all comparators.
        csm = self.estimate_initial_csm(encoding.adjoint(kspace, weighted=False))
        sensitivity = mr2.operators.SensitivityOp(csm[:, None])

        def weighted_normal(images: torch.Tensor) -> torch.Tensor:
            return sensitivity.H(encoding.adjoint(encoding.forward(sensitivity(images)[0])))[0]

        # All iterates live in the normalized intensity units of the denoiser.
        (rhs,) = sensitivity.H(encoding.adjoint(kspace / self.scale))
        diffusion = self.diffusion(self.hparams.sampling_steps)
        alpha_bar = torch.as_tensor(diffusion.alphas_cumprod, dtype=torch.float32, device=self.device)
        sqrt_alpha_bar, sqrt_noise = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
        mu = self.hparams.lmbda * alpha_bar / (1 - alpha_bar)  # lambda / sigma_k^2
        gamma = self.hparams.tau * mu
        xi = self.hparams.xi

        x_t = torch.randn(complex_to_channels(rhs).shape, device=self.device, generator=generator)
        x_hat = z = v = torch.zeros_like(rhs)
        for k in reversed(range(len(alpha_bar))):
            # Line 4: denoised estimate from the predicted noise.
            step = torch.full((len(x_t),), k, device=self.device)
            with torch.autocast('cuda', torch.float16, enabled=self.hparams.half_precision and x_t.is_cuda):
                denoised = diffusion.p_mean_variance(self.denoiser_ema, x_t, step, clip_denoised=False)
            x_tilde = channels_to_complex(denoised['pred_xstart'])
            # Line 5: k-space consistency, warm-started from the previous step.
            rho = mu[k] + gamma[k]
            target = rhs + mu[k] * x_tilde + gamma[k] * z - v
            (x_hat,) = mr2.algorithms.optimizers.cg(
                lambda images, rho=rho: (weighted_normal(images) + rho * images,),
                target,
                initial_value=x_hat,
                max_iterations=self.hparams.cg_iterations,
                tolerance=float(self.hparams.cg_tolerance * target.norm()),
            )
            # Line 6: Bloch projection by exhaustive matching to the discrete dictionary.
            parameters = self.baseline.dictionary_match((x_hat + v / gamma[k]).swapaxes(0, 1))
            z = self.signalmodel(*parameters)[0].swapaxes(0, 1)
            # Line 7: dual update.
            v = v + gamma[k] * (x_hat - z)
            # Lines 8-10: restart from the Bloch-consistent image; the last step adds no noise.
            x_t, x_previous = complex_to_channels(z), x_t
            if k > 0:
                noise_hat = (x_previous - sqrt_alpha_bar[k] * x_t) / sqrt_noise[k]
                noise = torch.randn(x_t.shape, device=self.device, generator=generator)
                x_t = sqrt_alpha_bar[k - 1] * x_t + sqrt_noise[k - 1] * (xi**0.5 * noise + (1 - xi) ** 0.5 * noise_hat)
        return (parameters[0] * self.scale, *parameters[1:])


class DiphDataModule(pl.LightningDataModule):
    """Serve the Bloch-synthesized reference coefficient images of the training subjects."""

    def __init__(
        self,
        folder: Path,
        train_case_ids: Sequence[str],
        val_case_ids: Sequence[str],
        batch_size: int = 32,
        num_workers: int = 0,
    ) -> None:
        """Record the fold; held-out subjects are never opened.

        Parameters
        ----------
        folder
            Cache written by ``diph.prepare``.
        train_case_ids
            Subjects supplying prior samples and the intensity normalization.
        val_case_ids
            Held-out subjects, recorded in the checkpoint and checked for overlap only.
        batch_size
            Coefficient images per optimizer step.
        num_workers
            Loader workers; the data are held in memory.
        """
        super().__init__()
        if not train_case_ids or set(train_case_ids) & set(val_case_ids):
            raise ValueError('Training cases must be nonempty and disjoint from the held-out cases.')
        self.save_hyperparameters({'train_case_ids': tuple(train_case_ids), 'val_case_ids': tuple(val_case_ids)})
        self.folder = folder
        self.train_case_ids = tuple(train_case_ids)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.images: torch.Tensor | None = None
        self.basis = torch.empty(0)
        self.scale = 1.0

    def setup(self, stage: str | None = None) -> None:
        """Load all training slices and derive the normalization from them alone."""
        _ = stage
        if self.images is not None:
            return
        images, bases = [], []
        for case in self.train_case_ids:
            with h5py.File(self.folder / f'{case}.h5', 'r') as cached:
                images.append(cached['coefficients'][()])
                bases.append(torch.from_numpy(cached['basis'][()]))
        if any(basis.shape != bases[0].shape or not torch.allclose(basis, bases[0], atol=1e-5) for basis in bases):
            raise ValueError('The prepared subjects were projected onto different temporal bases.')
        self.basis = bases[0]
        self.images = complex_to_channels(torch.from_numpy(np.concatenate(images))[:, :, None, None])
        # The authors divide by the 95th percentile of all absolute real and imaginary entries.
        self.scale = float(np.percentile(self.images.abs().numpy(), 95))

    def train_dataloader(self) -> torch.utils.data.DataLoader:
        """Shuffle slices and flip each independently along both image axes."""
        if self.images is None:
            raise RuntimeError('Call setup before requesting loaders.')
        return torch.utils.data.DataLoader(
            _FlippedImages(self.images),
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )


class _FlippedImages(torch.utils.data.Dataset[torch.Tensor]):
    """Random horizontal and vertical flips, as in the reference training."""

    def __init__(self, images: torch.Tensor) -> None:
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        flips = [dim for dim in (-1, -2) if torch.rand(()) < 0.5]
        return self.images[index].flip(flips)
