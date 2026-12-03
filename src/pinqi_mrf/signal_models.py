"""Signal models for PINQI-MRF development."""

import hashlib
from io import BytesIO
from pathlib import Path

import einops
import mr2
import torch
from scipy.io import loadmat

from pinqi_mrf.parameters import LogRelaxationTransform


class SubspaceLookup(mr2.operators.SignalModel[torch.Tensor, torch.Tensor, torch.Tensor]):
    """Subspace-compressed signal model evaluated by lookup table.

    The wrapped signal model is assumed to use its first argument as a pure
    multiplicative scaling parameter. The lookup table is built for unit scale,
    and the scale is applied after interpolation.
    """

    def __init__(
        self,
        signalmodel: mr2.operators.SignalModel,
        n_subspace_coefficients: int,
        parameter_transform: LogRelaxationTransform,
        parameter_ranges: tuple[tuple[float, float, int], ...],
        n_timepoints: int | None = None,
    ) -> None:
        """Initialize the subspace-compressed lookup model.

        Parameters
        ----------
        signalmodel
            Signal model mapping ``m0, *relaxation_times`` to time-series signals.
            The first argument must be a pure multiplicative scaling parameter.
        n_subspace_coefficients
            Number of temporal subspace coefficients.
        parameter_transform
            Transform mapping normalized log-time coordinates to physical relaxation times.
        parameter_ranges
            Normalized log-time LUT support ranges as ``(minimum, maximum, n_steps)`` for each parameter.
        n_timepoints
            Number of leading time points to retain from the signal model. If
            ``None``, all time points are used.
        """
        super().__init__()
        if len(parameter_ranges) != len(parameter_transform.bounds):
            raise ValueError('parameter_ranges and parameter_transform.bounds must have the same length.')
        for index, (minimum, maximum, n_steps) in enumerate(parameter_ranges):
            if minimum >= maximum:
                raise ValueError(
                    f'parameter_ranges[{index}] must satisfy minimum < maximum, got ({minimum}, {maximum}).'
                )
            if n_steps < 2:
                raise ValueError(f'parameter_ranges[{index}] must use at least two steps, got {n_steps}.')
            if minimum < -1.0 or maximum > 1.0:
                raise ValueError(
                    f'parameter_ranges[{index}] must stay inside normalized log-time support [-1, 1], '
                    f'got ({minimum}, {maximum}).'
                )
        self.parameter_transform = parameter_transform
        if isinstance(signalmodel, ReleasedDelics):
            endpoints = parameter_transform.normalized_to_physical(
                *(
                    axis.new_tensor((minimum, maximum))
                    for axis, (minimum, maximum, _) in zip(
                        (signalmodel.t1, signalmodel.t2), parameter_ranges, strict=True
                    )
                )
            )
            for name, grid, axis in zip(('T1', 'T2'), endpoints, (signalmodel.t1, signalmodel.t2), strict=True):
                bounds = axis[[0, -1]]
                # The float32 log/exp transform can round an otherwise matching endpoint.
                beyond = torch.stack((grid[0] < bounds[0], grid[1] > bounds[1]))
                if (
                    not grid.isfinite().all()
                    or (beyond & ~torch.isclose(grid, bounds, rtol=16 * torch.finfo(axis.dtype).eps, atol=0)).any()
                ):
                    raise ValueError(
                        f'The {name} lookup range {grid.tolist()} s exceeds the dictionary {bounds.tolist()} s.'
                    )

        def simulate_unit_scale(*parameters: torch.Tensor) -> tuple[torch.Tensor]:
            relaxation_times = self.parameter_transform.normalized_to_physical(*parameters)
            scale = torch.tensor(1.0 + 0j, dtype=torch.complex64, device=parameters[0].device)
            return signalmodel(scale, *relaxation_times)

        def create_subspace() -> mr2.operators.PCACompressionOp:
            axes = [
                torch.linspace(minimum, maximum, n_steps, dtype=torch.float32)
                for minimum, maximum, n_steps in parameter_ranges
            ]
            mesh = torch.meshgrid(*axes, indexing='ij')
            with torch.inference_mode():
                (signal,) = simulate_unit_scale(*mesh)
            if n_timepoints is not None:
                if not 1 <= n_timepoints <= signal.shape[0]:
                    raise ValueError(f'n_timepoints must be between 1 and {signal.shape[0]}, got {n_timepoints}.')
                signal = signal[:n_timepoints]
            dictionary = einops.rearrange(signal, 'time ... -> (...) time')
            maximum = min(dictionary.shape)
            if not 1 <= n_subspace_coefficients <= maximum:
                raise ValueError(
                    f'n_subspace_coefficients must be between 1 and {maximum}, got {n_subspace_coefficients}.'
                )
            return mr2.operators.PCACompressionOp(dictionary, n_subspace_coefficients, centering=False)

        self.pca = create_subspace()
        self.n_timepoints = self.pca._compression_matrix.shape[-1]

        def simulate_unit_scale_subspace(*parameters: torch.Tensor) -> tuple[torch.Tensor]:
            with torch.inference_mode():
                (signal,) = simulate_unit_scale(*parameters)
            if n_timepoints is not None:
                signal = signal[:n_timepoints]
            batch_shape = signal.shape[1:]
            signal = einops.rearrange(signal, 'time ... -> (...) time')
            (coefficients,) = self.pca(signal)
            coefficients = einops.rearrange(coefficients, 'batch coefficient -> coefficient batch')
            coefficients = coefficients.unflatten(-1, batch_shape)
            return (coefficients,)

        self.lookup = mr2.operators.LookupTableOp(
            simulate_unit_scale_subspace,
            parameter_ranges=parameter_ranges,
        )

    def __call__(self, m0: torch.Tensor, *parameters: torch.Tensor) -> tuple[torch.Tensor]:
        """Simulate subspace-compressed coefficients.

        Parameters
        ----------
        m0
            Complex equilibrium signal / proton density.
        parameters
            Normalized log-time coordinates.

        Returns
        -------
            Subspace coefficients with leading coefficient dimension.
        """
        return super().__call__(m0, *parameters)

    def forward(self, m0: torch.Tensor, *parameters: torch.Tensor) -> tuple[torch.Tensor]:
        """Apply the subspace lookup."""
        parameters = mr2.utils.unsqueeze_tensors_at(*parameters, dim=1, ndim=5)
        (coefficients,) = self.lookup(*parameters)
        m0 = mr2.utils.unsqueeze_at(m0, dim=min(1, m0.ndim), n=coefficients.ndim - 1 - m0.ndim)
        return (m0 * coefficients,)


class ReleasedDelics(mr2.operators.SignalModel[torch.Tensor, torch.Tensor, torch.Tensor]):
    """Interpolate the corrected 500-frame DELICS dictionary in physical seconds.

    The table contains the acquired train after two preceding RF trains, with
    the timing and flip angles from the released sequence. This model is only
    used to build the usual normalized-log subspace lookup at initialization.
    """

    def __init__(self, path: Path | str) -> None:
        """Load the reference dictionary without changing its sequence history."""
        super().__init__()
        contents = Path(path).read_bytes()
        self.dictionary_sha256 = hashlib.sha256(contents).hexdigest()
        data = loadmat(BytesIO(contents), variable_names=['T1', 'T2', 'I_two'])
        table = data['I_two']
        t1, t2 = (torch.from_numpy(data[name].ravel().copy()).float() / 1000 for name in ('T1', 'T2'))
        if table.shape != (len(t1), len(t2), 1, 500):
            raise ValueError('The DELICS dictionary must have shape (T1, T2, 1, 500).')
        for name, axis in (('T1', t1), ('T2', t2)):
            if axis.numel() < 2 or not torch.isfinite(axis).all() or not (axis.diff() > 0).all():
                raise ValueError(f'The DELICS dictionary {name} axis must be finite and strictly increasing.')
        self.register_buffer('t1', t1)
        self.register_buffer('t2', t2)
        signals = torch.from_numpy(table[:, :, 0].copy()).to(torch.complex64)
        if not torch.isfinite(signals).all():
            raise ValueError('The DELICS dictionary contains nonfinite fingerprints.')
        self.register_buffer('signals', signals)

    def forward(self, m0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor) -> tuple[torch.Tensor]:
        """Interpolate neighbouring physical entries and apply complex M0."""
        m0, t1, t2 = torch.broadcast_tensors(m0, t1, t2)
        t1, t2 = t1.clamp(self.t1[0], self.t1[-1]), t2.clamp(self.t2[0], self.t2[-1])
        i = torch.searchsorted(self.t1, t1.contiguous()).clamp(1, len(self.t1) - 1)
        j = torch.searchsorted(self.t2, t2.contiguous()).clamp(1, len(self.t2) - 1)
        a = ((t1 - self.t1[i - 1]) / (self.t1[i] - self.t1[i - 1]))[..., None]
        b = ((t2 - self.t2[j - 1]) / (self.t2[j] - self.t2[j - 1]))[..., None]
        signal = (
            (1 - a) * (1 - b) * self.signals[i - 1, j - 1]
            + a * (1 - b) * self.signals[i, j - 1]
            + (1 - a) * b * self.signals[i - 1, j]
            + a * b * self.signals[i, j]
        )
        return (m0 * signal.movedim(-1, 0),)
