"""Train the unconditional MRF-DiPh prior of one held-out-subject fold."""

import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import torch
from lightning.pytorch.cli import LightningCLI

from diph.model import DiphDataModule, DiphModule


def main() -> None:
    """Run the Lightning CLI, for example ``python -m diph.train fit -c LOO320-case000.yaml``."""
    torch.set_float32_matmul_precision('high')
    LightningCLI(DiphModule, DiphDataModule, seed_everything_default=42, save_config_kwargs={'overwrite': True})


if __name__ == '__main__':
    main()
