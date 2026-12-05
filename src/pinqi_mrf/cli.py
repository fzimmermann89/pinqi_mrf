"""Command-line entry point for PINQI-MRF experiments."""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from uuid import uuid4

os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['NCCL_P2P_DISABLE'] = '1'

import lightning.pytorch as pl
import matplotlib
import torch
import torch._functorch.config
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.cli import LightningArgumentParser, LightningCLI, SaveConfigCallback
from lightning.pytorch.loggers import WandbLogger

from pinqi_mrf.data import FineTuneDataModule, PretrainDataModule
from pinqi_mrf.finetune import FineTuneModule
from pinqi_mrf.pretrain import PretrainModule
from pinqi_mrf.supervised import SupervisedDataModule, SupervisedModule
from pinqi_mrf.train import LogLambdasCallback

matplotlib.use('Agg')
torch.set_num_threads(4)
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


class CheckpointDirSaveConfigCallback(SaveConfigCallback):
    """Also save the effective CLI config in the checkpoint directory."""

    def save_config(self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str) -> None:
        """Save the config next to checkpoints for reproducible resume commands."""
        _ = pl_module, stage
        config_path = Path(trainer.default_root_dir) / self.config_filename
        config_path.parent.mkdir(parents=True, exist_ok=True)
        self.parser.save(
            self.config,
            config_path,
            skip_none=False,
            overwrite=self.overwrite,
            multifile=self.multifile,
        )


class PinqiLightningCLI(LightningCLI):
    """LightningCLI with PINQI-MRF experiment defaults."""

    command_classes: ClassVar[dict[str, tuple[type[pl.LightningModule], type[pl.LightningDataModule]]]] = {
        'pretrain': (PretrainModule, PretrainDataModule),
        'supervised': (SupervisedModule, SupervisedDataModule),
        'finetune': (FineTuneModule, FineTuneDataModule),
    }
    fit_skip: ClassVar[set[str]] = {'model', 'train_dataloaders', 'val_dataloaders', 'datamodule'}

    @staticmethod
    def subcommands() -> dict[str, set[str]]:
        """Define PINQI-MRF training-regime subcommands."""
        return dict.fromkeys(PinqiLightningCLI.command_classes, PinqiLightningCLI.fit_skip)

    def _prepare_subcommand_parser(
        self,
        klass: type,
        subcommand: str,
        **kwargs: object,
    ) -> LightningArgumentParser:
        """Prepare regime-specific model and data arguments for custom subcommands."""
        model_class, datamodule_class = self.command_classes[subcommand]
        original_model_class, self._model_class = self._model_class, model_class
        original_datamodule_class, self._datamodule_class = self._datamodule_class, datamodule_class
        try:
            parser = super()._prepare_subcommand_parser(klass, subcommand, **kwargs)
        finally:
            self._model_class = original_model_class
            self._datamodule_class = original_datamodule_class
        if subcommand == 'supervised':
            parser.link_arguments('data.brainweb_loss_weight', 'model.brainweb_loss_weight', apply_on='instantiate')
        if subcommand == 'pretrain':
            parser.link_arguments('data.n_coils', 'model.n_coils', apply_on='instantiate')
            parser.link_arguments('data.size', 'model.image_size', apply_on='instantiate')
        return parser

    def add_arguments_to_parser(self, parser: LightningArgumentParser) -> None:
        """Add run-level arguments and default model/data config."""
        parser.add_argument('--project', default='pinqi-mrf', help='W&B project name.')
        parser.add_argument(
            '--checkpoint_dir',
            type=Path,
            default=Path('checkpoints'),
            help='Base checkpoint directory.',
        )
        parser.add_argument('--activation_memory_budget', type=float, default=None)
        parser.add_argument('--run_name', type=str, default=None, help='Optional W&B run name.')
        parser.add_argument(
            '--checkpoint_name',
            type=str,
            default=None,
            help='Checkpoint directory name. Defaults to a generated run id.',
        )

    def before_instantiate_classes(self) -> None:
        """Configure logging and checkpointing before Trainer instantiation."""
        if self.subcommand not in {'pretrain', 'finetune', 'supervised'}:
            return

        config = getattr(self.config, self.subcommand)
        budget = config.activation_memory_budget
        if budget is not None:
            if not 0 <= budget <= 1:
                raise ValueError('activation_memory_budget must be between zero and one.')
            if not hasattr(torch._functorch.config, 'activation_memory_budget'):
                raise ValueError(
                    'This PyTorch build does not support activation_memory_budget. Upgrade PyTorch or unset it.'
                )
            torch._functorch.config.activation_memory_budget = budget
        run_id = datetime.now(UTC).strftime('%Y%m%d-%H%M%S')
        if self.subcommand == 'supervised':
            run_id = f'{run_id}-{uuid4().hex[:8]}'
        run_id = os.environ.get('WANDB_RUN_ID', run_id)
        checkpoint_name = config.checkpoint_name or config.run_name or run_id
        run_dir = Path(config.checkpoint_dir) / checkpoint_name
        run_dir.mkdir(parents=True, exist_ok=True)

        config.trainer.default_root_dir = str(run_dir)
        logger_kwargs: dict[str, Any] = {
            'id': run_id,
            'resume': os.environ.get('WANDB_RESUME', 'allow'),
            'project': config.project,
            'log_model': False,
            'save_dir': 'logs',
        }
        if config.run_name is not None:
            logger_kwargs['name'] = config.run_name
        config.trainer.logger = WandbLogger(**logger_kwargs)
        checkpoint_callback: ModelCheckpoint
        if self.subcommand == 'pretrain':
            checkpoint_callback = ModelCheckpoint(
                monitor='val_0/loss',
                mode='min',
                save_top_k=2,
                dirpath=str(run_dir),
                filename='{epoch:02d}-{step:06d}',
                auto_insert_metric_name=False,
                save_last=True,
                save_on_train_epoch_end=False,
            )
        else:
            checkpoint_callback = ModelCheckpoint(
                save_top_k=0,
                dirpath=str(run_dir),
                filename='{epoch:02d}',
                save_last=True,
                save_on_train_epoch_end=True,
            )
        callbacks = getattr(config.trainer, 'callbacks', None)
        if callbacks is None:
            callbacks = []
        elif not isinstance(callbacks, list):
            callbacks = [callbacks]
        config.trainer.callbacks = [
            *callbacks,
            LearningRateMonitor(logging_interval='step'),
            checkpoint_callback,
            LogLambdasCallback(),
        ]


class PinqiTrainer(pl.Trainer):
    """Trainer with named PINQI-MRF training-regime commands."""

    def pretrain(
        self,
        model: pl.LightningModule,
        train_dataloaders: object | None = None,
        val_dataloaders: object | None = None,
        datamodule: pl.LightningDataModule | None = None,
        ckpt_path: str | Path | None = None,
    ) -> None:
        """Run BrainWeb pretraining."""
        self.fit(
            model,
            train_dataloaders=train_dataloaders,
            val_dataloaders=val_dataloaders,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
        )

    def supervised(
        self,
        model: pl.LightningModule,
        train_dataloaders: object | None = None,
        val_dataloaders: object | None = None,
        datamodule: pl.LightningDataModule | None = None,
        ckpt_path: str | Path | None = None,
    ) -> None:
        """Train supervised DELICS reconstruction from random weights."""
        self.fit(
            model,
            train_dataloaders=train_dataloaders,
            val_dataloaders=val_dataloaders,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
        )

    def finetune(
        self,
        model: pl.LightningModule,
        train_dataloaders: object | None = None,
        val_dataloaders: object | None = None,
        datamodule: pl.LightningDataModule | None = None,
        ckpt_path: str | Path | None = None,
    ) -> None:
        """Run DELICS radial k-space fine-tuning."""
        self.fit(
            model,
            train_dataloaders=train_dataloaders,
            val_dataloaders=val_dataloaders,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
        )


def main(cli_type: type[PinqiLightningCLI] = PinqiLightningCLI) -> None:
    """Run the CLI."""
    cli_type(
        PretrainModule,
        PretrainDataModule,
        trainer_class=PinqiTrainer,
        save_config_callback=CheckpointDirSaveConfigCallback,
        save_config_kwargs={'overwrite': True},
        seed_everything_default=42,
        trainer_defaults={
            'max_epochs': 40,
            'accelerator': 'auto',
            'devices': 'auto',
            'strategy': 'auto',
            'log_every_n_steps': 10,
            'gradient_clip_algorithm': 'norm',
            'gradient_clip_val': 5.0,
        },
    )


if __name__ == '__main__':
    main()
