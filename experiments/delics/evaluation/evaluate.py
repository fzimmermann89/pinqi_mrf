"""Evaluate one held-out 320-spoke fold at complex k-space RMS 0.008."""

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pinqi_mrf.data import DelicsRadialDataset
from pinqi_mrf.plotting import head_mask
from pinqi_mrf.supervised import SupervisedModule


def evaluate(
    index: int,
    root: Path,
    checkpoint: Path,
    radial: Path,
    dictionary: Path,
    *,
    seed: int = 42,
) -> None:
    """Export masked per-slice metrics without a T2 cap, plus example maps and scores."""
    case = f'case{index:03d}'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    epoch, global_step = state['epoch'], state['global_step']
    del state
    output = root / case
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    model = (
        SupervisedModule.load_from_checkpoint(
            checkpoint,
            map_location='cpu',
            weights_only=False,
            strict=True,
            reference_dictionary=dictionary,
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
        'global_step': global_step,
        'ema': model.hparams.ema_eval,
        'spokes': model.hparams.n_timepoints,
        'noise': 0.008,
        't2_cap_seconds': None,
    }
    dataset = DelicsRadialDataset(
        radial, case_ids=[case], slice_trim=(7, 3), delics_noise_std=0.008, include_references=True
    )
    rows = []
    example_slice = {0: 20, 3: 15, 4: 25}.get(index)
    for item in dataset:
        z = int(item['slice_index'])
        batch = {k: v[None].cuda() for k, v in item.items()}
        is_example = z == example_slice
        if is_example:
            maps = {'mask': head_mask(item['reference_m0']).squeeze().numpy()}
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
    with (output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if example_slice is not None:
        np.savez_compressed(output / 'example.npz', **maps)
        (output / 'example.json').write_text(json.dumps(example_scores, indent=2))
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=int, choices=range(10))
    parser.add_argument('root', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--radial', type=Path, required=True)
    parser.add_argument('--dictionary', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    evaluate(
        args.index,
        args.root,
        args.checkpoint,
        args.radial,
        args.dictionary,
        seed=args.seed,
    )
