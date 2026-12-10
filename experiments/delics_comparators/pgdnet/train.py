"""Train PGD-Net on one DELICS fold: ``python train.py fit -c PGDNET320-case000.yaml``."""

# Imported first: sets the thread, HDF5 and matmul defaults of the PINQI runs before Lightning loads.
from pinqi_mrf.cli import CheckpointDirSaveConfigCallback, configure_runtime  # isort: skip

from pathlib import Path

from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.cli import LightningArgumentParser, LightningCLI
from lightning.pytorch.loggers import WandbLogger
from pgdnet import PGDNetModule

from pinqi_mrf.supervised import SupervisedDataModule


class PGDNetCLI(LightningCLI):
    """LightningCLI writing the final weights and the config to one run directory."""

    def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
        """Add the run-level arguments of the PINQI command line."""
        parser.add_argument('--project', default='pinqi-mrf', help='W&B project name.')
        parser.add_argument('--checkpoint_dir', type=Path, default=Path('checkpoints'), help='Base directory.')
        parser.add_argument('--run_name', type=str, default='pgdnet', help='Name of run and checkpoint directory.')

    def before_instantiate_classes(self) -> None:
        """Log to W&B and keep only the last checkpoint, independent of the held-out subject."""
        config = getattr(self.config, str(self.subcommand))
        run_dir = Path(config.checkpoint_dir) / config.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        config.trainer.default_root_dir = str(run_dir)
        config.trainer.logger = WandbLogger(project=config.project, name=config.run_name, save_dir='logs')
        config.trainer.callbacks = [
            LearningRateMonitor(logging_interval='epoch'),
            ModelCheckpoint(
                dirpath=str(run_dir),
                save_top_k=1,
                save_last=True,
                save_on_train_epoch_end=True,
                enable_version_counter=False,
            ),
        ]


if __name__ == '__main__':
    configure_runtime()
    PGDNetCLI(
        PGDNetModule,
        SupervisedDataModule,
        save_config_callback=CheckpointDirSaveConfigCallback,
        save_config_kwargs={'overwrite': True},
        seed_everything_default=42,
    )
