"""Train the Fang SCQ_S comparator: `python train.py fit -c LOO320-case000.yaml`."""

from pinqi_mrf.cli import configure_runtime  # isort: skip

from fang import FangModule
from lightning.pytorch.cli import LightningCLI

from pinqi_mrf.supervised import SupervisedDataModule

if __name__ == '__main__':
    configure_runtime()
    LightningCLI(FangModule, SupervisedDataModule, seed_everything_default=42, save_config_kwargs={'overwrite': True})
