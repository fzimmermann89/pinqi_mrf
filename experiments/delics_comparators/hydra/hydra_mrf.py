"""HYDRA comparator for 2D radial DELICS: global low-rank restoration and a nonlocal residual 1D CNN.

Reimplementation of Song et al., "HYDRA: Hybrid deep magnetic resonance fingerprinting",
Med. Phys. 46(11), 2019 (arXiv:1902.02882), following the MIT-licensed author code at
https://github.com/P-Song/HYDRA (commit b91b3de). See ``README.md`` for all adaptations.
"""

import math

import lightning.pytorch as pl
import mr2
import torch
from lightning.pytorch.utilities.types import OptimizerLRSchedulerConfig


@torch.no_grad()
def low_rank_restoration(
    kspace: torch.Tensor,
    csm: torch.Tensor,
    nufft: mr2.operators.NonUniformFastFourierOp,
    regularization: float,
    lipschitz: float,
    stepsize: float = 0.9,
    max_iterations: int = 100,
) -> torch.Tensor:
    r"""Restore the full temporal signatures with a global nuclear-norm penalty (HYDRA stage 1).

    Solves :math:`\min_X \frac{1}{2}\|A X - y\|_2^2 + \lambda \|X\|_*` for the voxel-by-echo matrix
    :math:`X`, without a dictionary or temporal subspace, by accelerated proximal gradient descent from
    zero as in ``minNuc_NoDictProj.m`` of the author code. :math:`A` applies the coil sensitivities and
    one explicit non-uniform Fourier transform per echo; its exact adjoint is used in the gradient.

    Parameters
    ----------
    kspace
        Radial k-space with shape `(batch, time, coils, 1, 1, samples)`.
    csm
        Coil sensitivity maps with shape `(batch, coils, 1, y, x)`.
    nufft
        Non-uniform Fourier operator with one spoke per echo.
    regularization
        Dimensionless :math:`\lambda`, relative to the largest singular value of :math:`A^H y` of each slice.
    lipschitz
        Upper bound of :math:`\|A^H A\|`, for unit-norm sensitivities the largest eigenvalue of the
        per-echo Fourier normal operator.
    stepsize
        Gradient step size :math:`\mu` in units of the reciprocal of `lipschitz`.
    max_iterations
        Number of iterations.

    Returns
    -------
        Restored complex signatures with shape `(batch, y * x, time)`.
    """
    height, width = csm.shape[-2:]
    to_frames = mr2.operators.RearrangeOp('batch (y x) time -> batch time 1 1 y x', {'y': height, 'x': width})
    acquisition = nufft @ mr2.operators.SensitivityOp(csm[:, None]) @ to_frames
    (adjoint,) = acquisition.H(kspace)
    weight = regularization * torch.linalg.matrix_norm(adjoint, ord=2)[:, None, None]
    (signatures,) = mr2.algorithms.optimizers.pgd(
        f=0.5 * mr2.operators.functionals.L2NormSquared(target=kspace) @ acquisition,
        g=mr2.operators.functionals.NuclearNorm(weight=weight),
        initial_value=torch.zeros_like(adjoint),
        stepsize=stepsize / lipschitz,
        max_iterations=max_iterations,
    )
    return signatures


@torch.no_grad()
def subspace_low_rank_restoration(
    rhs: torch.Tensor,
    normal_op: mr2.operators.LinearOperator,
    basis: torch.Tensor,
    regularization: float,
    stepsize: float = 0.9,
    max_iterations: int = 100,
) -> torch.Tensor:
    r"""Restore temporal signatures with subspace-projected nuclear-norm FISTA (HYDRA non-Cartesian stage 1).

    Follows the non-Cartesian route of ``HYDRA_Step1_Spiral`` (``florAlgSpiral_SaveMem.m`` / ``minNucSpiral.m``):
    minimizes :math:`\frac{1}{2}\|A(C U^H) - y\|_2^2 + \lambda\|C\|_*` in the orthonormal temporal
    subspace :math:`U` (where :math:`\|C U^H\|_* = \|C\|_*`), then expands :math:`X = C U^H`.
    Assumes `normal_op` and `rhs` are scaled so that :math:`\|\text{normal\_op}\| \le 1`.

    Parameters
    ----------
    rhs
        Scaled subspace adjoint image :math:`A_U^H y / L` with shape `(batch, coeff, 1, 1, y, x)`.
    normal_op
        Scaled subspace normal operator :math:`A_U^H A_U / L`.
    basis
        Orthonormal temporal subspace basis :math:`U` with shape `(time, coeff)`.
    regularization
        Dimensionless :math:`\lambda`, relative to the largest singular value of `rhs` of each slice.
    stepsize
        Gradient step size :math:`\mu` in units of the reciprocal operator norm (at most 1).
    max_iterations
        Number of FISTA iterations.

    Returns
    -------
        Restored complex signatures with shape `(batch, y * x, time)`.
    """
    batch, n_coeff, _, _, height, width = rhs.shape
    rhs_matrix = rhs[:, :, 0, 0].flatten(-2).mT
    weight = regularization * torch.linalg.matrix_norm(rhs_matrix, ord=2)[:, None, None]
    prox = mr2.operators.functionals.NuclearNorm(weight=weight).prox if regularization > 0 else None

    x_old = torch.zeros_like(rhs)
    y = x_old
    t_old = 1.0
    x = x_old
    for _ in range(max_iterations):
        (normal_y,) = normal_op(y)
        step = y - stepsize * (normal_y - rhs)
        if prox is not None:
            (x_mat,) = prox(step[:, :, 0, 0].flatten(-2).mT, sigma=stepsize)
            x = x_mat.mT.reshape(batch, n_coeff, 1, 1, height, width)
        else:
            x = step
        t = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_old * t_old))
        y = x + ((t_old - 1.0) / t) * (x - x_old)
        x_old = x
        t_old = t
    return x[:, :, 0, 0].flatten(-2).mT @ basis.T


class NonlocalBlock(torch.nn.Module):
    """Embedded-Gaussian nonlocal block with a residual connection (Wang et al., CVPR 2018)."""

    def __init__(self, n_channels: int, compression: int = 1) -> None:
        """Initialize the block.

        Parameters
        ----------
        n_channels
            Number of input and output channels. The embeddings use half as many.
        compression
            Temporal max-pooling factor of the key and value embeddings.
        """
        super().__init__()
        self.theta = torch.nn.Conv1d(n_channels, n_channels // 2, 1, bias=False)
        self.phi = torch.nn.Conv1d(n_channels, n_channels // 2, 1, bias=False)
        self.g = torch.nn.Conv1d(n_channels, n_channels // 2, 1, bias=False)
        self.project = torch.nn.Conv1d(n_channels // 2, n_channels, 1, bias=False)
        self.pool = torch.nn.MaxPool1d(compression) if compression > 1 else torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention over all time points.

        Parameters
        ----------
        x
            Features with shape `(batch, channels, time)`.

        Returns
        -------
            Features with the shape of `x`.
        """
        # softmax(theta^T phi) g without materializing the attention matrix.
        attended = torch.nn.functional.scaled_dot_product_attention(
            self.theta(x).mT, self.pool(self.phi(x)).mT, self.pool(self.g(x)).mT, scale=1.0
        )
        return x + self.project(attended.mT)


class HydraNet(torch.nn.Module):
    """Nonlocal residual 1D CNN of HYDRA, ported layer by layer from the released Keras model.

    Two convolutions with 16 channels are followed by three residual blocks with 32, 64 and 128
    channels, each after a max-pooling by two. A nonlocal block follows the stem and every residual
    block. Global average pooling and one linear layer return the relaxation times. With 512,306
    parameters for two outputs, the count equals that of the released ``model.h5``.
    """

    def __init__(self, n_outputs: int = 2, kernel_size: int = 21) -> None:
        """Initialize the network with He-normal weights and zero biases.

        Parameters
        ----------
        n_outputs
            Number of regressed parameters.
        kernel_size
            Temporal size of the wide convolutions.
        """
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv1d(1, 16, kernel_size, padding='same'),
            torch.nn.ReLU(),
            torch.nn.Conv1d(16, 16, kernel_size, padding='same'),
            torch.nn.ReLU(),
        )
        channels = (32, 64, 128)
        self.expand = torch.nn.ModuleList(torch.nn.Conv1d(n // 2, n, 1) for n in channels)
        self.residual = torch.nn.ModuleList(torch.nn.Conv1d(n, n, kernel_size, padding='same') for n in channels)
        self.nonlocal_blocks = torch.nn.ModuleList(
            [NonlocalBlock(16), NonlocalBlock(32), NonlocalBlock(64), NonlocalBlock(128, compression=2)]
        )
        self.head = torch.nn.Linear(128, n_outputs)
        for module in self.modules():
            if isinstance(module, torch.nn.Conv1d | torch.nn.Linear):
                torch.nn.init.kaiming_normal_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def regularized_weights(self) -> list[torch.Tensor]:
        """Return the kernels that carry the L2 penalty in the original training script."""
        return [m.weight for m in (self.stem[0], self.stem[2], *self.expand, *self.residual)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map signatures to parameters.

        Parameters
        ----------
        x
            Real signatures with shape `(batch, time)`. The length must be divisible by 16.

        Returns
        -------
            Parameters with shape `(batch, n_outputs)`.
        """
        x = self.nonlocal_blocks[0](self.stem(x[:, None]))
        for expand, residual, nonlocal_block in zip(self.expand, self.residual, self.nonlocal_blocks[1:], strict=True):
            x = torch.relu(expand(torch.nn.functional.max_pool1d(x, 2)))
            x = nonlocal_block(x + torch.relu(residual(x)))
        return self.head(x.mean(-1))


class HydraMapper(pl.LightningModule):
    """Signature-to-parameter mapper of HYDRA (stage 2), trained on simulated fingerprints only.

    The module owns the conversion from complex signatures to the real, L2-normalized input of the
    network, so training and inference share it. The phase convention is checkpointed.
    """

    rotation: torch.Tensor
    phase_reference: torch.Tensor
    subspace_basis: torch.Tensor

    def __init__(
        self,
        n_timepoints: int = 320,
        lr: float = 1e-3,  # noqa: ARG002
        lr_decay_factor: float = 0.1,  # noqa: ARG002
        lr_decay_epochs: int = 10,  # noqa: ARG002
        kernel_weight_decay: float = 1e-4,  # noqa: ARG002
        head_max_norm: float = 3.0,  # noqa: ARG002
        noise_std: float = 0.0,  # noqa: ARG002
        n_subspace_coefficients: int = 0,
    ) -> None:
        """Initialize the mapper with the training recipe of the released script.

        Parameters
        ----------
        n_timepoints
            Number of chronological echoes in a signature.
        lr
            Initial Adam learning rate.
        lr_decay_factor
            Factor applied to the learning rate every `lr_decay_epochs`.
        lr_decay_epochs
            Number of epochs between learning-rate decays.
        kernel_weight_decay
            Weight of the squared L2 penalty on the convolution kernels outside the nonlocal blocks.
        head_max_norm
            Max-norm constraint on the weights of each output unit.
        noise_std
            Maximum relative signature noise standard deviation drawn uniformly in ``[0, noise_std]``
            during training. Zero disables noise augmentation.
        n_subspace_coefficients
            Number of subspace basis columns used to project training noise; zero uses full-echo noise.
        """
        super().__init__()
        self.save_hyperparameters()
        self.net = HydraNet()
        self.register_buffer('rotation', torch.ones((), dtype=torch.complex64))
        self.register_buffer('phase_reference', torch.zeros(n_timepoints))
        self.register_buffer(
            'subspace_basis', torch.zeros(n_timepoints, n_subspace_coefficients, dtype=torch.complex64)
        )

    @torch.no_grad()
    def set_phase_reference(self, dictionary: torch.Tensor) -> tuple[float, float]:
        """Derive the phase convention from simulated unit-M0 fingerprints.

        A global rotation maximizes the real part of all simulated signals. Their mean real signal is the
        reference whose inner product with a signature defines that signature's phase.

        Parameters
        ----------
        dictionary
            Complex simulated fingerprints with shape `(entries, time)`.

        Returns
        -------
            Fraction of the simulated signal energy left in the discarded imaginary part, and the smallest
            magnitude of the normalized correlation between a simulated signal and the reference. The
            phase, including its sign, is only well defined if the latter is clearly above zero.
        """
        squares = dictionary.square().sum()
        self.rotation.copy_(torch.polar(torch.ones_like(squares.real), -0.5 * squares.angle()))
        self.phase_reference.copy_((self.rotation * dictionary).real.mean(0))
        correlation = (dictionary @ self.phase_reference.to(dictionary.dtype)).abs()
        correlation = correlation / dictionary.norm(dim=-1) / self.phase_reference.norm()
        return float(0.5 * (1 - squares.abs() / dictionary.abs().square().sum())), float(correlation.min())

    def normalize(self, signatures: torch.Tensor) -> torch.Tensor:
        """Phase-align complex signatures and L2-normalize their real part.

        Parameters
        ----------
        signatures
            Complex signatures with shape `(batch, time)`.

        Returns
        -------
            Real signatures with unit L2 norm and shape `(batch, time)`.
        """
        signatures = self.rotation * signatures
        phase = signatures @ self.phase_reference.to(signatures.dtype)
        signal = (signatures * (phase.conj() / phase.abs().clamp_min(1e-20))[:, None]).real
        return signal / signal.norm(dim=-1, keepdim=True).clamp_min(1e-20)

    def forward(self, signatures: torch.Tensor) -> torch.Tensor:
        """Predict T1 and T2 in milliseconds from complex signatures.

        Parameters
        ----------
        signatures
            Complex signatures with shape `(batch, time)`.

        Returns
        -------
            T1 and T2 in milliseconds with shape `(batch, 2)`.
        """
        return self.net(self.normalize(signatures))

    @torch.no_grad()
    def predict(self, signatures: torch.Tensor, chunk_size: int = 8192) -> torch.Tensor:
        """Map signatures to relaxation times in bounded voxel chunks.

        Parameters
        ----------
        signatures
            Complex signatures with shape `(..., time)`.
        chunk_size
            Number of voxels per network evaluation.

        Returns
        -------
            T1 and T2 in seconds with shape `(..., 2)`.
        """
        prediction = torch.cat([self(chunk) for chunk in signatures.flatten(0, -2).split(chunk_size)])
        return (prediction / 1000).reshape(*signatures.shape[:-1], 2)

    def _loss(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the prediction and the Keras loss: MSE in squared milliseconds plus the kernel penalty."""
        signatures, target = batch
        prediction = self(signatures)
        penalty = sum(weight.square().sum() for weight in self.net.regularized_weights())
        loss = torch.nn.functional.mse_loss(prediction, target) + self.hparams['kernel_weight_decay'] * penalty
        return prediction, loss

    def _add_noise(self, signatures: torch.Tensor) -> torch.Tensor:
        """Add random relative complex Gaussian noise (subspace-projected when a basis is set)."""
        noise_std = float(self.hparams.get('noise_std', 0.0))
        if noise_std <= 0:
            return signatures
        std = torch.rand(len(signatures), 1, device=signatures.device) * noise_std
        if self.subspace_basis.shape[1] > 0:
            n_coeff = self.subspace_basis.shape[1]
            noise = (
                torch.randn(len(signatures), n_coeff, dtype=signatures.dtype, device=signatures.device)
                @ self.subspace_basis.T
            ) / math.sqrt(n_coeff)
        else:
            noise = torch.randn_like(signatures) / math.sqrt(signatures.shape[-1])
        return signatures + std * signatures.norm(dim=-1, keepdim=True) * noise

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int) -> torch.Tensor:
        """Minimize the regularized MSE, with optional signature noise augmentation."""
        signatures, target = batch
        _, loss = self._loss((self._add_noise(signatures), target))
        self.log('train/loss', loss, on_epoch=True, prog_bar=True)
        return loss

    def on_train_batch_end(self, *_: object) -> None:
        """Apply the max-norm constraint after each update."""
        with torch.no_grad():
            self.net.head.weight.copy_(self.net.head.weight.renorm(2, 0, self.hparams['head_max_norm']))

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int) -> None:
        """Log the validation loss used for checkpoint selection and the MAE in milliseconds."""
        prediction, loss = self._loss(batch)
        mae_t1, mae_t2 = (prediction - batch[1]).abs().mean(0)
        self.log_dict({'val/loss': loss, 'val/mae_t1': mae_t1, 'val/mae_t2': mae_t2}, prog_bar=True)

    def configure_optimizers(self) -> OptimizerLRSchedulerConfig:
        """Use Adam with a stepwise learning-rate decay."""
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.hparams['lr'])
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=self.hparams['lr_decay_epochs'], gamma=self.hparams['lr_decay_factor']
        )
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}}
