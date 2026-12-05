"""Train the Fang SCQ_S comparator: `python train.py fit -c LOO320-case000.yaml`."""

import os

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

import torch
from fang import FangModule
from lightning.pytorch.cli import LightningCLI

from pinqi_mrf.supervised import SupervisedDataModule

if __name__ == '__main__':
    torch.set_float32_matmul_precision('high')
    LightningCLI(FangModule, SupervisedDataModule, seed_everything_default=42, save_config_kwargs={'overwrite': True})
