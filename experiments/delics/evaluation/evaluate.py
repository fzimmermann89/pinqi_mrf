"""Evaluate one held-out 320-spoke fold at complex k-space RMS 0.008."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from pinqi_mrf.data import DelicsRadialDataset
from pinqi_mrf.supervised import SupervisedModule


def check_fold(case: str, config: Path) -> None:
    """Verify that the checkpoint's training config held out this subject."""
    data = yaml.safe_load(config.read_text())['data']
    if data['val_case_ids'] != [case] or case in data['train_case_ids']:
        raise ValueError(f'{config} does not describe the {case} holdout.')


def evaluate(
    index: int, root: Path, checkpoint: Path, radial: Path, dictionary: Path, fold_config: Path | None = None
) -> None:
    """Export masked per-slice metrics without a T2 cap, plus example maps and scores."""
    case = f'case{index:03d}'
    check_fold(case, fold_config if fold_config is not None else checkpoint.with_name('config.yaml'))
    output = root / case
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    model = (
        SupervisedModule.load_from_checkpoint(
            checkpoint, map_location='cpu', weights_only=False, reference_dictionary=dictionary
        )
        .cuda()
        .eval()
    )
    model.setup_acquisition()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = dict(
        case=case,
        checkpoint=str(checkpoint),
        epoch=state['epoch'],
        global_step=state['global_step'],
        ema=model.hparams.ema_eval,
        spokes=model.hparams.n_timepoints,
        noise=0.008,
        t2_cap_seconds=None,
    )
    del state
    assert meta['ema'] and meta['spokes'] == 320 and 75 <= meta['epoch'] <= 79
    dataset = DelicsRadialDataset(
        radial, case_ids=[case], slice_trim=(7, 3), delics_noise_std=0.008, include_references=True
    )
    assert [z for _, z in dataset.samples] == list(range(7, 37))
    rows = []
    example_slice = {0: 20, 3: 15, 4: 25}.get(index)
    for item in dataset:
        z = int(item['slice_index'])
        batch = {k: v[None].cuda() for k, v in item.items()}
        with torch.no_grad():
            pinqi, cg = model.reconstruct_full_kspace(batch['kspace'])
            ref_t1 = batch['reference_t1'][:, None, None]
            ref_t2 = batch['reference_t2'][:, None, None]
            ref_m0 = batch['reference_m0'][:, None, None]
            mask = model._parameter_mask(
                batch['mask'].bool(), ref_t1.squeeze(1, 2), ref_t2.squeeze(1, 2), ref_m0.squeeze(1, 2)
            )
            cg_times = model.parameter_transform.normalized_to_physical(cg[1], cg[2])
            pinqi_times = model.parameter_transform.normalized_to_physical(pinqi[1], pinqi[2])
            for name, ref, base, pred, display in (
                ('t1', ref_t1, cg_times[0], pinqi_times[0], (0, 2)),
                ('t2', ref_t2, cg_times[1], pinqi_times[1], (0, 0.2)),
            ):
                scores = model._evaluate_relaxation_time_validation(ref, base, pred, mask, display)
                for method, prefix in (('cg', 'baseline_'), ('pinqi', '')):
                    row = dict(
                        case=case,
                        slice=z,
                        parameter=name,
                        method=method,
                        ssim=float(getattr(scores, prefix + 'ssim')),
                        hfen=float(getattr(scores, prefix + 'hfen')),
                        mae_ms=1000 * float(getattr(scores, prefix + 'mae')),
                    )
                    assert np.isfinite([row[k] for k in ('ssim', 'hfen', 'mae_ms')]).all()
                    rows.append(row)
            if z == example_slice:
                maps = {'mask': model._head_mask(item['reference_m0']).squeeze().numpy()}
                example_scores = {}
                for name, ref, base, pred, display in (
                    ('t1', ref_t1, cg_times[0], pinqi_times[0], (0, 2)),
                    ('t2', ref_t2, cg_times[1], pinqi_times[1], (0, 0.2)),
                ):
                    scores = model._evaluate_relaxation_time_validation(ref, base, pred, mask, display)
                    for method, value in (('ref', ref), ('cg', base), ('pinqi', pred)):
                        maps[f'{name}_{method}'] = value.squeeze().cpu().numpy()
                    for method, prefix in (('cg', 'baseline_'), ('pinqi', '')):
                        example_scores[f'{name}_{method}'] = {
                            metric: float(getattr(scores, prefix + metric)) for metric in ('mae', 'ssim', 'hfen')
                        }
                np.savez_compressed(output / 'example.npz', **maps)
                (output / 'example.json').write_text(json.dumps(example_scores, indent=2))
        if (z - 6) % 10 == 0:
            print(case, 'epoch', meta['epoch'], z - 6, '/30', flush=True)
    with (output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=int, choices=range(10))
    parser.add_argument('root', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--radial', type=Path, required=True)
    parser.add_argument('--dictionary', type=Path, required=True)
    parser.add_argument('--fold-config', type=Path, help='Saved training config, if not next to the checkpoint.')
    args = parser.parse_args()
    evaluate(args.index, args.root, args.checkpoint, args.radial, args.dictionary, args.fold_config)
