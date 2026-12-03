"""Supervised DELICS training from scratch, with optional BrainWeb examples."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, TypedDict, cast

import h5py
import mr2
import numpy as np
import torch
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.combined_loader import CombinedLoader

from pinqi_mrf.data import (
    BatchType,
    BrainwebDataset,
    DataModule,
    DelicsRadialDataset,
    DelicsRadialReferenceBatch,
    ValidationLoaderType,
)
from pinqi_mrf.delics_frames import (
    DelicsFrameBatch,
    DelicsFrameDataset,
    DelicsFramePreparation,
    resize_coil_maps,
    walsh_coil_maps,
)
from pinqi_mrf.train import BaseModule


class SupervisedBatch(TypedDict, total=False):
    """Independent supervised batches combined in one optimizer update."""

    delics: DelicsRadialReferenceBatch | DelicsFrameBatch | BatchType
    delics_rhs: torch.Tensor
    synthetic: BatchType
    synthetic_rhs: torch.Tensor


class SupervisedModule(BaseModule):
    """Train PINQI against DELICS maps and optional BrainWeb maps."""

    def __init__(
        self,
        brainweb_loss_weight: float = 0.0,
        brainweb_delics_csms: bool = False,
        initial_checkpoint: Path | None = None,
        **kwargs: object,
    ) -> None:
        """Initialize supervised training from random weights.

        Parameters
        ----------
        brainweb_loss_weight
            Weight of the additional synthetic supervised loss.
        brainweb_delics_csms
            Generate BrainWeb coils from central training-DELICS calibration slices.
        initial_checkpoint
            Legacy checkpoint field. Must be None; resume with the trainer checkpoint instead.
        **kwargs
            Arguments forwarded to the shared reconstruction module.
        """
        if brainweb_loss_weight < 0:
            raise ValueError('brainweb_loss_weight must be non-negative.')
        if initial_checkpoint is not None:
            raise ValueError('Use ckpt_path to resume DELICS training with the same subject split.')
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.save_hyperparameters(
            {
                'brainweb_loss_weight': brainweb_loss_weight,
                'brainweb_delics_csms': brainweb_delics_csms,
            }
        )
        self._frame_preparation: DelicsFramePreparation | None = None
        self._brainweb_coils: tuple[torch.Tensor, torch.Tensor] | None = None

    def on_load_checkpoint(self, checkpoint: dict[str, object]) -> None:
        """Check provenance and optimizer settings when resuming supervised training."""
        if self._trainer is not None and self.trainer.state.fn == TrainerFn.FITTING:
            data = self.trainer.datamodule
            if data is None or type(data).__qualname__ not in checkpoint:
                raise ValueError('A DELICS training resume requires the saved data module subject split.')
            hparams = checkpoint.get('hyper_parameters')
            hparams = hparams if isinstance(hparams, Mapping) else {}
            for name, default in (
                ('lr_schedule', 'onecycle'),
                ('adam_beta1', None),
                ('lr', 3e-4),
                ('scalar_lr_multiplier', 5.0),
                ('weight_decay', 1e-3),
            ):
                if hparams.get(name, default) != self.hparams[name]:
                    raise ValueError(f'Cannot change {name} when resuming supervised training.')
        super().on_load_checkpoint(checkpoint)

    def _check_cache_dictionaries(self, files: Sequence[tuple[Path, str]]) -> None:
        """Require tagged caches to match the dictionary used to build the model."""
        for path, case in files:
            with h5py.File(path) as cached:
                expected = cached.attrs.get('dictionary_sha256')
            if expected is not None and self.reference_dictionary_sha256 != expected:
                raise ValueError(f'The model dictionary does not match the prepared cache for {case}.')

    def on_fit_start(self) -> None:
        """Initialize physics and one small CSM pool using training subjects only."""
        data = cast(SupervisedDataModule, self.trainer.datamodule)
        if data.delics_train_dataset is not None:
            self._check_cache_dictionaries(data.delics_train_dataset.files)
        super().on_fit_start()
        self._setup_brainweb_coils()

    def on_train_start(self) -> None:
        """Check the restored scheduler against the resolved training budget."""
        scheduler = self.lr_schedulers()
        if not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
            return
        steps = self.trainer.estimated_stepping_batches
        if scheduler.total_steps != steps:
            raise ValueError(
                f'The OneCycle checkpoint uses {scheduler.total_steps} updates, '
                f'but the current training configuration uses {steps}.'
            )

    def on_validation_start(self) -> None:
        """Verify held-out caches and initialize physics for validation."""
        data = cast(SupervisedDataModule, self.trainer.datamodule)
        if data.delics_val_dataset is not None:
            self._check_cache_dictionaries(data.delics_val_dataset.files)
        super().on_validation_start()
        self._setup_brainweb_coils()

    @torch.no_grad()
    def _setup_brainweb_coils(self) -> None:
        """Estimate Walsh maps once per training subject, one slice at a time."""
        if (
            not self.hparams.brainweb_loss_weight
            or not self.hparams.brainweb_delics_csms
            or self._brainweb_coils is not None
        ):
            return
        data = cast(SupervisedDataModule, getattr(self.trainer, 'datamodule', None))
        dataset = data.delics_train_dataset
        if not isinstance(dataset, DelicsFrameDataset):
            raise ValueError('DELICS-derived BrainWeb CSMs require the training frame cache.')
        n_timepoints = self.signalmodel.n_timepoints
        indices = np.linspace(0, n_timepoints - 1, min(16, n_timepoints)).round().astype(int)
        csms, supports = [], []
        for file_index, (_path, case) in enumerate(dataset.files):
            slices = [z for file, z in dataset.samples if file == file_index]
            if not slices:
                continue
            slice_index = slices[len(slices) // 2]
            with h5py.File(dataset.cache_path(case), 'r') as cached:
                packed = cached[f'z{slice_index:03d}/frames'][indices]
                frames = torch.view_as_complex(torch.from_numpy(packed.view(np.float16).reshape(*packed.shape, 2)))
            csm, support = walsh_coil_maps(frames.to(device=self.device, dtype=torch.complex64))
            if len(csm) != self.hparams.n_coils:
                raise ValueError('DELICS calibration coil count must equal the BrainWeb coil count.')
            csms.append(csm)
            supports.append(support)
            del frames, packed
        if not csms:
            raise ValueError('No valid DELICS training slices are available for BrainWeb calibration.')
        self._brainweb_coils = torch.stack(csms), torch.stack(supports)

    def _set_brainweb_csms(self, batch: BatchType, sample_offset: int | None = None) -> None:
        """Sample training coil fields or select fixed validation fields and fit their coverage."""
        if self._brainweb_coils is None:
            raise RuntimeError('Training-derived BrainWeb CSMs have not been initialized.')
        csms, support = self._brainweb_coils
        batch_size = len(batch['mask'])
        indices = (
            torch.randint(len(csms), (batch_size,), device=csms.device)
            if sample_offset is None
            else (torch.arange(batch_size, device=csms.device) + sample_offset) % len(csms)
        )
        batch['csm'] = resize_coil_maps(csms[indices], support[indices], batch['mask'])

    @torch.no_grad()
    def on_after_batch_transfer(self, batch: object, dataloader_idx: int) -> object:
        """Consume full frames on CUDA, retaining only subspace data and supervision maps."""
        _ = dataloader_idx
        if not self.training or not isinstance(batch, dict) or 'delics' not in batch:
            return batch
        sample = batch.pop('delics')
        acquisition = self.acquisition.to(self.device)
        basis = self.signalmodel.pca.compression_matrix.mH
        if basis.ndim > 2:
            basis = basis.squeeze(tuple(range(basis.ndim - 2)))
        nufft = (
            self._frame_preparation.nufft
            if self._frame_preparation is not None
            else mr2.operators.NonUniformFastFourierOp(
                direction=(-2, -1),
                recon_matrix=self.matrix_size,
                encoding_matrix=self.matrix_size,
                traj=acquisition.trajectory.to(self.device),
            )
        )
        if 'frames' in sample:
            if self.hparams.use_density_compensation:
                raise ValueError('Full-frame preparation currently requires use_density_compensation=False.')
            if self._frame_preparation is None:
                self._frame_preparation = DelicsFramePreparation(nufft, basis)
            rhs, targets = self._frame_preparation(sample)
        else:
            rhs = self.build_coil_rhs(sample['kspace'], acquisition, basis, nufft, coilwise=False)
            targets = {key: sample[key] for key in ('m0', 't1', 't2', 'mask', 'noise_std')}
        rhs, targets['csm'] = self.compress_coils(rhs, self.estimate_initial_csm(rhs))
        # Neither the returned batch nor the preparation object keeps source frames.
        batch['delics'] = targets
        batch['delics_rhs'] = rhs
        if self.hparams.brainweb_loss_weight:
            synthetic = batch['synthetic']
            if self.hparams.brainweb_delics_csms:
                self._set_brainweb_csms(synthetic)
            rhs_synthetic, csm_true = self.simulate_coil_rhs(synthetic)
            synthetic['csm'] = (
                csm_true if self.hparams.use_ground_truth_csm else self.estimate_initial_csm(rhs_synthetic)
            )
            batch['synthetic_rhs'] = rhs_synthetic
        return batch

    def teardown(self, stage: str) -> None:
        """Release native plans before interpreter and CUDA shutdown."""
        _ = stage
        if self._frame_preparation is not None:
            self._frame_preparation.close()
            self._frame_preparation = None
        self._brainweb_coils = None

    @torch.no_grad()
    def simulate_coil_rhs(self, batch: BatchType) -> tuple[torch.Tensor, torch.Tensor]:
        """Use exact training noise; retain the historical BrainWeb validation sampler."""
        if self._frame_preparation is None or not self.training:
            return super().simulate_coil_rhs(batch)
        if self.subspace_gram is None:
            raise RuntimeError('Acquisition operators have not been initialized.')
        (coefficients,) = self.signalmodel(*self._parameters_from_batch(batch))
        coefficients = coefficients.movedim(0, 1)
        (coil_coefficients,) = mr2.operators.SensitivityOp(batch['csm'][:, None])(coefficients)
        (rhs,) = self.subspace_gram(coil_coefficients)
        if batch['noise_std'].any():
            rhs.add_(self._frame_preparation.noise_rhs(batch['noise_std'], batch['csm'].shape[1], source='brainweb'))
        return self.compress_coils(rhs, batch['csm'])

    def training_step(self, batch: SupervisedBatch, _batch_idx: int) -> torch.Tensor:
        """Supervise DELICS reconstruction and optional independent BrainWeb reconstruction."""
        reference = cast(BatchType, batch.pop('delics'))
        rhs = batch.pop('delics_rhs')
        csm = reference['csm']
        _images, parameters, _csm = self(rhs, csm_initial=csm)
        delics_loss, _components = self.supervised_parameter_loss(parameters, reference)
        del _images, parameters, _csm, rhs, csm, _components
        loss = delics_loss
        self.log('train/delics_loss', delics_loss, on_epoch=True, batch_size=len(reference['mask']))
        if self.hparams.brainweb_loss_weight:
            synthetic = batch.pop('synthetic')
            rhs_synthetic = batch.pop('synthetic_rhs')
            csm_synthetic = synthetic['csm']
            _images, parameters, _csm = self(rhs_synthetic, csm_initial=csm_synthetic)
            synthetic_loss, _components = self.supervised_parameter_loss(parameters, synthetic)
            loss = loss + self.hparams.brainweb_loss_weight * synthetic_loss
            self.log('train/brainweb_loss', synthetic_loss, on_epoch=True, batch_size=len(synthetic['mask']))
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError('The supervised training loss is not finite. Check the inputs and loss weights.')
        self.log('train/loss', loss, on_epoch=True, prog_bar=True, batch_size=len(reference['mask']))
        return loss

    def _synthetic_validation_step(self, batch: BatchType, batch_idx: int, dataloader_idx: int) -> None:
        """Validate BrainWeb with a fixed choice of training-derived receive fields."""
        if self.hparams.brainweb_delics_csms:
            self._set_brainweb_csms(batch, sample_offset=batch_idx * len(batch['mask']))
        super()._synthetic_validation_step(batch, batch_idx, dataloader_idx)

    def _kspace_validation_step(self, batch: DelicsRadialReferenceBatch, batch_idx: int, dataloader_idx: int) -> None:
        """Report unrestricted errors as primary metrics and clipped errors separately."""
        predictions, baseline = self.reconstruct_full_kspace(batch['kspace'])
        mask = batch['mask'].to(self.device).bool()
        prefix = f'val_{dataloader_idx}'
        for clipped, metric_prefix in [(False, prefix), (True, f'{prefix}_clipped')]:
            result = self.evaluate_parameter_validation(
                predictions,
                baseline,
                mask,
                batch['reference_t1'].to(self.device)[:, None, None],
                batch['reference_t2'].to(self.device)[:, None, None],
                batch['reference_m0'].to(self.device)[:, None, None],
                clip_to_target_range=clipped,
            )
            self.log_scored_slice_metrics(metric_prefix, result)
            if (
                not clipped
                and batch_idx in self.validation_image_batches.get(prefix, {})
                and self.trainer.is_global_zero
            ):
                self._store_validation_images(
                    prefix,
                    result,
                    mask,
                    batch['reference_m0'].to(self.device)[:, None, None],
                    baseline[0],
                    predictions[0],
                    batch_idx=batch_idx,
                )


class SupervisedDataModule(DataModule):
    """Use explicit disjoint DELICS cases and optional disjoint BrainWeb folders."""

    def __init__(
        self,
        folder: Path,
        train_case_ids: Sequence[str],
        val_case_ids: Sequence[str],
        brainweb_loss_weight: float = 0.0,
        brainweb_train_folder: Path | None = None,
        brainweb_val_folder: Path | None = None,
        delics_batch_size: int = 1,
        brainweb_batch_size: int = 1,
        val_batch_size: int = 1,
        val_slice_trim: tuple[int, int] = (0, 0),
        val_noise_std: float = 0.004,
        num_workers: int = 2,
        size: int = 256,
        n_coils: int = 12,
        noise: tuple[float, float] = (0.0, 0.05),
        frame_folder: Path | None = None,
        frame_timepoints: int = 352,
        frame_coils: int = 8,
        frame_noise: tuple[float, float] = (0.002, 0.006),
    ) -> None:
        """Require explicit partitions and optionally enable augmented full-frame training.

        Parameters
        ----------
        folder
            Radial cache supplying the full-acquisition reference maps and fixed validation inputs.
        train_case_ids
            Explicit DELICS training cases, disjoint from validation.
        val_case_ids
            Explicit DELICS validation cases.
        brainweb_loss_weight
            Weight of the separately averaged BrainWeb supervised loss.
        brainweb_train_folder
            Folder containing the BrainWeb training subjects.
        brainweb_val_folder
            Folder containing disjoint BrainWeb validation subjects.
        delics_batch_size
            Number of DELICS slices per optimizer update.
        brainweb_batch_size
            Number of BrainWeb slices per optimizer update.
        val_batch_size
            Number of slices per validation batch.
        val_slice_trim
            Number of inferior and superior slices to omit from validation.
        val_noise_std
            Fixed added complex k-space noise RMS for DELICS validation.
        num_workers
            Number of spawned CPU workers per loader.
        size
            In-plane reconstruction size.
        n_coils
            Number of simulated BrainWeb coils before compression.
        noise
            BrainWeb noise-strength range.
        frame_folder
            Prepared coil-frame cache; ``None`` retains the existing radial training path.
            Validation always uses the fixed radial cache in ``folder``.
        frame_timepoints
            Retained temporal prefix; must equal the model's number of time points.
        frame_coils
            Number of coils in the prepared frame cache.
        frame_noise
            Uniform complex white k-space noise RMS range within [0, 1] in scaled signal units.
        """
        if not train_case_ids or not val_case_ids:
            raise ValueError('Both DELICS case partitions must be nonempty.')
        if set(train_case_ids) & set(val_case_ids):
            raise ValueError('DELICS training and validation cases overlap.')
        if len(set(train_case_ids)) != len(train_case_ids) or len(set(val_case_ids)) != len(val_case_ids):
            raise ValueError('DELICS case partitions contain duplicates.')
        if brainweb_loss_weight < 0:
            raise ValueError('brainweb_loss_weight must be non-negative.')
        if brainweb_loss_weight and (brainweb_train_folder is None or brainweb_val_folder is None):
            raise ValueError('Mixed training requires explicit BrainWeb training and validation folders.')
        super().__init__(
            folder=brainweb_train_folder or folder,
            delics_folder=folder,
            delics_val_case_ids=val_case_ids,
            size=size,
            n_coils=n_coils,
            noise=noise,
            batch_size=val_batch_size,
            num_workers=num_workers,
        )
        self.save_hyperparameters()
        for name, value in self.hparams.items():
            if isinstance(value, Path):
                self.hparams[name] = str(value)
        self.val_slice_trim = val_slice_trim
        self.val_noise_std = val_noise_std
        self.train_case_ids = tuple(train_case_ids)
        self.brainweb_loss_weight = brainweb_loss_weight
        self.brainweb_train_folder = brainweb_train_folder
        self.brainweb_val_folder = brainweb_val_folder
        self.delics_batch_size = delics_batch_size
        self.brainweb_batch_size = brainweb_batch_size
        self.frame_folder = frame_folder
        self.frame_timepoints = frame_timepoints
        self.frame_coils = frame_coils
        self.frame_noise = frame_noise
        self.delics_train_dataset: DelicsRadialDataset[Literal[True]] | DelicsFrameDataset | None = None
        self.brainweb_train_dataset: BrainwebDataset | None = None
        self.brainweb_validation: BrainwebDataset | None = None
        self.brainweb_split: dict[str, tuple[str, ...]] = {}

    def state_dict(self) -> dict[str, tuple[str, ...]]:
        """Record the training and validation subjects for checkpoint resume."""
        return {
            'train_case_ids': tuple(sorted(self.train_case_ids)),
            'val_case_ids': tuple(sorted(self.delics_val_case_ids)),
            **self.brainweb_split,
        }

    def load_state_dict(self, state_dict: dict[str, tuple[str, ...]]) -> None:
        """Reject a checkpoint from a different subject split."""
        if state_dict != self.state_dict():
            raise ValueError('The checkpoint uses a different DELICS or BrainWeb subject split.')

    def prepare_data(self) -> None:
        """Use existing data; never download or generate validation subjects."""

    @property
    def validation_loader_types(self) -> tuple[ValidationLoaderType, ...]:
        """Keep DELICS as val_0 in both experiments."""
        return (ValidationLoaderType.KSPACE,) + ((ValidationLoaderType.SYNTHETIC,) if self.brainweb_loss_weight else ())

    def setup(self, stage: str | None = None) -> None:
        """Verify resolved files are disjoint and construct only enabled datasets."""
        if self.delics_train_dataset is not None:
            return
        delics_val = self.build_delics_dataset(
            case_ids=self.delics_val_case_ids, slice_trim=self.val_slice_trim, include_references=True
        )
        delics_val.delics_noise_std = self.val_noise_std
        if {case for _path, case in delics_val.files} != set(self.delics_val_case_ids):
            raise ValueError('A requested DELICS validation case is missing from the cache.')
        if stage == 'validate' and not self.brainweb_loss_weight:
            self.delics_val_dataset = delics_val
            return
        delics_train = self.build_delics_dataset(
            case_ids=self.train_case_ids, slice_trim=(0, 0), include_references=True
        )
        if {case for _path, case in delics_train.files} != set(self.train_case_ids):
            raise ValueError('A requested DELICS training case is missing from the cache.')
        train_files = {p.resolve() for p, _case in delics_train.files}
        val_files = {p.resolve() for p, _case in delics_val.files}
        if train_files & val_files:
            raise ValueError('DELICS partitions resolve to shared files.')
        prepared_train: DelicsRadialDataset[Literal[True]] | DelicsFrameDataset = delics_train
        if self.frame_folder is not None:
            model = self.trainer.lightning_module if self.trainer is not None else None
            if isinstance(model, SupervisedModule) and self.frame_timepoints != model.signalmodel.n_timepoints:
                raise ValueError(
                    f'Frame cache prefix ({self.frame_timepoints}) must match the model signal prefix '
                    f'({model.signalmodel.n_timepoints}).'
                )
            prepared_train = DelicsFrameDataset(
                delics_train,
                self.frame_folder,
                image_size=self.size,
                n_timepoints=self.frame_timepoints,
                n_coils=self.frame_coils,
                noise=self.frame_noise,
            )
        if self.brainweb_loss_weight:
            if self.brainweb_train_folder is None or self.brainweb_val_folder is None:
                raise RuntimeError('Missing BrainWeb partitions.')
            train = self._brainweb_subjects(self.brainweb_train_folder)
            val = self._brainweb_subjects(self.brainweb_val_folder)
            if not train or not val or set(train) & set(val):
                raise ValueError('BrainWeb subjects must be nonempty and disjoint.')
            brainweb_train = self.build_brainweb_dataset(orientation=('axial', 'coronal', 'sagittal'), random=True)
            brainweb_val = BrainwebDataset(
                folder=self.brainweb_val_folder,
                size=self.size,
                n_coils=self.n_coils,
                noise=self.noise,
                t1_bounds=self.t1_bounds,
                t2_bounds=self.t2_bounds,
                orientation=('axial',),
                random=False,
            )
            self.brainweb_train_dataset = brainweb_train
            self.brainweb_validation = brainweb_val
            self.brainweb_split = {'brainweb_train_case_ids': train, 'brainweb_val_case_ids': val}
        self.delics_val_dataset = delics_val
        self.delics_train_dataset = prepared_train

    @staticmethod
    def _brainweb_subjects(folder: Path) -> tuple[str, ...]:
        """Read subject IDs from the cached phantoms."""
        subjects = []
        for path in folder.glob('s??.h5'):
            with h5py.File(path, 'r') as handle:
                subject = int(handle.attrs['subject'])
            subjects.append(f's{subject:02d}.h5')
        if len(set(subjects)) != len(subjects):
            raise ValueError(f'BrainWeb partition contains duplicate subjects: {folder}')
        return tuple(sorted(subjects))

    @staticmethod
    def build_dataloader(
        dataset: torch.utils.data.Dataset,
        *,
        batch_size: int,
        shuffle: bool,
        num_workers: int,
        pin_memory: bool,
        drop_last: bool,
        sampler: torch.utils.data.Sampler[int] | None = None,
    ) -> torch.utils.data.DataLoader:
        """Spawn workers without inheriting CUDA, logging or HDF5 locks."""
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            multiprocessing_context='spawn' if num_workers else None,
            persistent_workers=num_workers > 0,
            prefetch_factor=1 if num_workers else None,
            timeout=120 if num_workers else 0,
        )

    def train_dataloader(self) -> CombinedLoader:
        """Pair one DELICS batch with one BrainWeb batch only in mixed mode."""
        if self.delics_train_dataset is None:
            raise RuntimeError('Call setup before requesting loaders.')
        loaders = {
            'delics': self.build_dataloader(
                self.delics_train_dataset,
                batch_size=self.delics_batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=False,
            )
        }
        if self.brainweb_loss_weight:
            if self.brainweb_train_dataset is None:
                raise RuntimeError('Missing BrainWeb training dataset.')
            if self.trainer is not None and self.trainer.world_size > 1:
                raise ValueError('Mixed DELICS and BrainWeb training requires a single device.')
            sampler = torch.utils.data.RandomSampler(
                self.brainweb_train_dataset,
                replacement=True,
                num_samples=len(loaders['delics']) * self.brainweb_batch_size,
            )
            loaders['synthetic'] = self.build_dataloader(
                self.brainweb_train_dataset,
                batch_size=self.brainweb_batch_size,
                shuffle=False,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=False,
            )
        return CombinedLoader(loaders, mode='min_size')

    def val_dataloader(self) -> list[torch.utils.data.DataLoader]:
        """Evaluate all held-out DELICS slices and fixed held-out BrainWeb slices."""
        loaders = [self.delics_val_dataloader()]
        if self.brainweb_loss_weight:
            if self.brainweb_validation is None:
                raise RuntimeError('Missing BrainWeb validation dataset.')
            subset = torch.utils.data.Subset(
                self.brainweb_validation, list(range(0, len(self.brainweb_validation), 20))
            )
            loaders.append(
                self.build_dataloader(
                    subset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    num_workers=self.num_workers,
                    pin_memory=False,
                    drop_last=False,
                )
            )
        return loaders
