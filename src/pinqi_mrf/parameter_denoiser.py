"""Train PINQI MRF with a residual denoiser on the previous parameter maps."""

from typing import cast

import mr2
import torch

from pinqi_mrf.baseline import BaselineReconstruction
from pinqi_mrf.cli import PinqiLightningCLI, main
from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.pinqi import PINQI, ParameterTuple
from pinqi_mrf.signal_models import SubspaceLookup
from pinqi_mrf.supervised import SupervisedDataModule, SupervisedModule


class ParameterDenoiserPINQI(PINQI):
    """Use a four-channel map prior instead of regressing priors from fingerprints."""

    parameter_input_channels = 4
    uses_previous_parameters = True
    map_transform = LogRelaxationTransform(((0.02, 5.0), (0.01, 4.0)))

    def __init__(self, **kwargs: object) -> None:
        """Build the discrete initializer on the same grid as the regularized fit."""
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.fit_transform = cast(SubspaceLookup, self.signalmodel).parameter_transform
        if any(
            not map_lower <= fit_lower < fit_upper <= map_upper
            for (fit_lower, fit_upper), (map_lower, map_upper) in zip(
                self.fit_transform.bounds, self.map_transform.bounds, strict=True
            )
        ):
            raise ValueError(f'The map prior requires relaxation_bounds within {self.map_transform.bounds} seconds.')
        for net in (self.parameter_net, *self.extra_parameter_nets):
            output = cast(torch.nn.Conv2d, cast(mr2.nn.nets.UNet, net).decoder.last_block[-1])
            torch.nn.init.zeros_(output.weight)
            torch.nn.init.zeros_(output.bias)
        self.initial_match = BaselineReconstruction(
            self.signalmodel,
            self.parameter_ranges,
            self.nonlinear_solver.batch_size,
        ).dictionary_match

    @torch.no_grad()
    def initial_parameters(self, image: torch.Tensor) -> ParameterTuple:
        """Match the phase- and intensity-normalized initial CG coefficients."""
        return self.project_parameters(self.initial_match(image.detach().swapaxes(0, 1)))

    def parameter_prior(self, image: torch.Tensor, previous: ParameterTuple | None, iteration: int) -> ParameterTuple:
        """Denoise the previous fitted maps in fixed input coordinates."""
        _ = image
        assert previous is not None
        m0, *coordinates = previous
        t1, t2 = self.map_transform.physical_to_normalized(*self.fit_transform.normalized_to_physical(*coordinates))
        maps = torch.cat((t1, t2, m0.real / 5.0, m0.imag / 5.0), dim=1).squeeze(2)
        cond = self.iteration_embedding(torch.tensor(iteration, device=maps.device))[None]
        with torch.autocast(device_type=maps.device.type, dtype=torch.bfloat16):
            correction = self.parameter_net_at(iteration)(maps.contiguous(), cond=cond)
        t1, t2, m0_real, m0_imag = (maps + correction.float()).unsqueeze(2).split(1, dim=1)
        coordinates = self.fit_transform.physical_to_normalized(
            *self.map_transform.normalized_to_physical(t1.clamp(-1.0, 1.0), t2.clamp(-1.0, 1.0))
        )
        return self.project_parameters((5.0 * torch.complex(m0_real, m0_imag), *coordinates))


class ParameterDenoiserModule(SupervisedModule):
    """Use the standard DELICS trainer with the map prior reconstruction."""

    reconstruction_type = ParameterDenoiserPINQI


class ParameterDenoiserCLI(PinqiLightningCLI):
    """Select the map prior model for supervised training."""

    command_classes = PinqiLightningCLI.command_classes | {
        'supervised': (ParameterDenoiserModule, SupervisedDataModule),
    }


if __name__ == '__main__':
    main(ParameterDenoiserCLI)
