"""Evaluate one held-out 320-spoke fold at complex k-space RMS 0.008."""

import argparse
import csv
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from pinqi_mrf.data import DelicsRadialDataset
from pinqi_mrf.supervised import SupervisedModule


def fold_settings(case: str, config: Path) -> tuple[int, int]:
    """Verify the held-out subject and return the training seed and last epoch."""
    settings = yaml.safe_load(config.read_text())
    data = settings['data']
    if data['val_case_ids'] != [case] or case in data['train_case_ids']:
        raise ValueError(f'{config} does not describe the {case} holdout.')
    seed = settings.get('seed_everything')
    return int(seed if seed is not None else 42), int(settings['trainer']['max_epochs']) - 1


def evaluate(
    index: int,
    root: Path,
    checkpoint: Path,
    radial: Path,
    dictionary: Path,
    fold_config: Path | None = None,
    *,
    allow_incomplete: bool = False,
) -> None:
    """Export masked per-slice metrics without a T2 cap, plus example maps and scores."""
    case = f'case{index:03d}'
    seed, final_epoch = fold_settings(case, fold_config or checkpoint.with_name('config.yaml'))
    if checkpoint.name != 'last.ckpt':
        raise ValueError('Evaluate the last checkpoint rather than a checkpoint ranked on the held-out subject.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not any(key.startswith('pinqi_ema.') for key in state['state_dict']):
        raise ValueError(f'{case}: the checkpoint does not contain saved EMA weights.')
    split = state['datamodule_hyper_parameters']
    if list(split['val_case_ids']) != [case] or case in split['train_case_ids']:
        raise ValueError(f'The checkpoint did not hold out {case}.')
    epoch, global_step = state['epoch'], state['global_step']
    del state
    if epoch != final_epoch and not (allow_incomplete and 0 <= epoch < final_epoch):
        raise ValueError(f'{case}: expected final epoch {final_epoch}, got {epoch}.')
    output = root / case
    if output.exists():
        raise FileExistsError(f'{output} already exists. Choose a new results directory.')
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    model = (
        SupervisedModule.load_from_checkpoint(
            checkpoint,
            map_location='cpu',
            weights_only=False,
            strict=True,
            reference_dictionary=dictionary,
            initial_checkpoint=None,
        )
        .cuda()
        .eval()
    )
    torch.manual_seed(seed)
    model.setup_acquisition()
    meta = {
        'case': case,
        'checkpoint': str(checkpoint),
        'epoch': epoch,
        'expected_final_epoch': final_epoch,
        'incomplete': epoch != final_epoch,
        'global_step': global_step,
        'ema': model.hparams.ema_eval,
        'spokes': model.hparams.n_timepoints,
        'noise': 0.008,
        't2_cap_seconds': None,
    }
    if not meta['ema'] or meta['spokes'] != 320:
        raise ValueError('This evaluation requires EMA weights trained with 320 spokes.')
    dataset = DelicsRadialDataset(
        radial, case_ids=[case], slice_trim=(7, 3), delics_noise_std=0.008, include_references=True
    )
    model._check_cache_dictionaries(dataset.files)
    if [z for _, z in dataset.samples] != list(range(7, 37)):
        raise ValueError(f'{case}: expected the 30 retained evaluation slices.')
    rows = []
    example_slice = {0: 20, 3: 15, 4: 25}.get(index)
    for item in dataset:
        z = int(item['slice_index'])
        batch = {k: v[None].cuda() for k, v in item.items()}
        is_example = z == example_slice
        if is_example:
            maps = {'mask': model._head_mask(item['reference_m0']).squeeze().numpy()}
            example_scores = {}
        with torch.no_grad():
            pinqi, cg = model.reconstruct_full_kspace(batch['kspace'])
            ref_t1 = batch['reference_t1'][:, None, None]
            ref_t2 = batch['reference_t2'][:, None, None]
            ref_m0 = batch['reference_m0'][:, None, None]
            result = model.evaluate_parameter_validation(pinqi, cg, batch['mask'].bool(), ref_t1, ref_t2, ref_m0)
            for name, scores in (('t1', result.t1), ('t2', result.t2)):
                for method, prefix in (('cg', 'baseline_'), ('pinqi', '')):
                    row = {
                        'case': case,
                        'slice': z,
                        'parameter': name,
                        'method': method,
                        'ssim': float(getattr(scores, prefix + 'ssim')),
                        'hfen': float(getattr(scores, prefix + 'hfen')),
                        'mae_ms': 1000 * float(getattr(scores, prefix + 'mae')),
                    }
                    if not np.isfinite([row[k] for k in ('ssim', 'hfen', 'mae_ms')]).all():
                        raise ValueError(f'{case}, slice {z}: nonfinite {method} {name} score.')
                    rows.append(row)
                    if is_example:
                        example_scores[f'{name}_{method}'] = {
                            'mae': float(getattr(scores, prefix + 'mae')),
                            'ssim': row['ssim'],
                            'hfen': row['hfen'],
                        }
                if is_example:
                    for method, value in (
                        ('ref', scores.target),
                        ('cg', scores.baseline),
                        ('pinqi', scores.prediction),
                    ):
                        maps[f'{name}_{method}'] = value.squeeze().cpu().numpy()
        if (z - 6) % 10 == 0:
            logging.info('%s epoch %s: %d/30', case, epoch, z - 6)
    with TemporaryDirectory(dir=root) as temporary:
        pending = Path(temporary) / case
        pending.mkdir()
        with (pending / 'metrics.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if example_slice is not None:
            np.savez_compressed(pending / 'example.npz', **maps)
            (pending / 'example.json').write_text(json.dumps(example_scores, indent=2))
        (pending / 'metadata.json').write_text(json.dumps(meta, indent=2))
        pending.rename(output)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=int, choices=range(10))
    parser.add_argument('root', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--radial', type=Path, required=True)
    parser.add_argument('--dictionary', type=Path, required=True)
    parser.add_argument('--fold-config', type=Path, help='Saved training config, if not next to the checkpoint.')
    parser.add_argument('--allow-incomplete', action='store_true', help='Replay a historical interrupted fold.')
    args = parser.parse_args()
    evaluate(
        args.index,
        args.root,
        args.checkpoint,
        args.radial,
        args.dictionary,
        args.fold_config,
        allow_incomplete=args.allow_incomplete,
    )
