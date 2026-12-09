"""BrainWeb supervised pretraining module for PINQI-MRF."""

import torch

from pinqi_mrf.data import BatchType
from pinqi_mrf.train import BaseModule


class PretrainModule(BaseModule):
    """Lightning module for BrainWeb supervised PINQI-MRF pretraining."""

    def training_step(self, batch: BatchType, _batch_idx: int) -> torch.Tensor:
        """Run one training step."""
        coil_rhs, csm_ground_truth = self.simulate_coil_rhs(batch)
        csm_initial = csm_ground_truth if self.csm_config.use_ground_truth else self.estimate_initial_csm(coil_rhs)
        _images, parameters, _csm_final = self(coil_rhs, csm_initial=csm_initial)
        loss, _components = self.supervised_parameter_loss(parameters, batch)
        self.log('train/loss', loss, on_epoch=True, prog_bar=True)
        return loss
