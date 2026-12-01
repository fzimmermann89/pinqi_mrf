"""Train subspace MoDL on the frame cache and folds of the supervised DELICS experiment."""

import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import torch
from lightning.pytorch.cli import LightningCLI
from subspace_modl import MoDLModule

from pinqi_mrf.supervised import SupervisedDataModule


def main() -> None:
    """Run the Lightning CLI; the configuration sets optimizer-independent trainer options."""
    torch.set_float32_matmul_precision('high')
    LightningCLI(MoDLModule, SupervisedDataModule, seed_everything_default=42, save_config_kwargs={'overwrite': True})


if __name__ == '__main__':
    main()
