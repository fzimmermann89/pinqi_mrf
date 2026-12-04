"""Evaluate PGD-Net on one held-out 320-spoke fold at complex k-space noise RMS 0.008.

Inputs, masks and the unclipped MAE, SSIM and HFEN are those of the PINQI fold evaluation;
the CG reconstruction with dictionary matching is recomputed from the same noisy k-space as a
control and is not part of the reported PGD-Net time.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import h5py
import torch
from pgdnet import PGDNetModule

from pinqi_mrf.data import DelicsRadialDataset, check_cache_dictionaries


def evaluate(
    case: str,
    checkpoint: Path,
    output: Path,
    folder: Path,
    noise: float = 0.008,
    slice_trim: tuple[int, int] = (7, 3),
) -> None:
    """Write per-slice metrics, metadata and maps of one held-out subject.

    Parameters
    ----------
    case
        Held-out case, which must be the validation case of the checkpoint.
    checkpoint
        Final checkpoint written by ``train.py``.
    output
        Directory receiving ``metrics.csv``, ``metadata.json`` and ``maps.h5``.
    folder
        Radial cache with k-space derived from the coil frames and the reference maps.
    noise
        Complex k-space noise RMS, drawn with the fixed per-slice seed of the dataset.
    slice_trim
        Number of inferior and superior slices to omit.
    """
    output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('high')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    split = state['datamodule_hyper_parameters']
    if case in split['train_case_ids']:
        raise ValueError(f'{case} was used for training {checkpoint}.')
    if case not in split['val_case_ids']:
        raise ValueError(f'{case} is not a validation subject of {checkpoint}.')
    model = PGDNetModule.load_from_checkpoint(checkpoint, map_location='cpu', weights_only=False).cuda().eval()
    model.setup_acquisition()
    dataset = DelicsRadialDataset(
        folder, case_ids=[case], slice_trim=slice_trim, delics_noise_std=noise, include_references=True
    )
    check_cache_dictionaries(dataset.files, model.reference_dictionary_sha256)
    rows = []
    seconds = 0.0
    with h5py.File(output / 'maps.h5', 'w') as maps:
        for item in map(dataset.__getitem__, range(len(dataset))):
            batch = {key: torch.as_tensor(value)[None].cuda() for key, value in item.items()}
            with torch.no_grad():
                torch.cuda.synchronize()
                start = time.perf_counter()
                pgdnet = model.reconstruct(batch['kspace'])
                torch.cuda.synchronize()
                seconds += time.perf_counter() - start
                cg = model.cg_control(batch['kspace'])
                reference = [batch[f'reference_{name}'][:, None, None] for name in ('t1', 't2', 'm0')]
                mask = model._parameter_mask(batch['mask'].bool(), *(value.squeeze(1, 2) for value in reference))
                times = {
                    'cg': model.parameter_transform.normalized_to_physical(cg[1], cg[2]),
                    'pgdnet': model.parameter_transform.normalized_to_physical(pgdnet[1], pgdnet[2]),
                }
                for index, (name, display) in enumerate((('t1', (0.0, 2.0)), ('t2', (0.0, 0.2)))):
                    scores = model._evaluate_relaxation_time_validation(
                        reference[index], times['cg'][index], times['pgdnet'][index], mask, display
                    )
                    for method, prefix in (('cg', 'baseline_'), ('pgdnet', '')):
                        row = {
                            'case': case,
                            'slice': int(item['slice_index']),
                            'parameter': name,
                            'method': method,
                            'ssim': float(getattr(scores, prefix + 'ssim')),
                            'hfen': float(getattr(scores, prefix + 'hfen')),
                            'mae_ms': 1000 * float(getattr(scores, prefix + 'mae')),
                        }
                        if not all(math.isfinite(row[key]) for key in ('ssim', 'mae_ms')):  # type: ignore[arg-type]
                            raise ValueError(f'Nonfinite score: {row}')
                        rows.append(row)
            group = maps.create_group(f'z{int(item["slice_index"]):03d}')
            group['mask'] = mask[0].cpu().numpy()
            for method, m0, (t1, t2) in (('cg', cg[0], times['cg']), ('pgdnet', pgdnet[0], times['pgdnet'])):
                for name, value in (('m0', m0), ('t1', t1), ('t2', t2)):
                    group[f'{method}_{name}'] = value[0, 0, 0].cpu().numpy()
    with (output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        'case': case,
        'checkpoint': str(checkpoint),
        'epoch': state['epoch'],
        'global_step': state['global_step'],
        'spokes': model.hparams.n_timepoints,
        'noise': noise,
        'slices': len(dataset),
        'seconds_per_slice_pgdnet': seconds / len(dataset),
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--noise', type=float, default=0.008)
    parser.add_argument('--slice_trim', type=int, nargs=2, default=(7, 3))
    arguments = parser.parse_args()
    evaluate(
        arguments.case,
        arguments.checkpoint,
        arguments.output,
        arguments.folder,
        arguments.noise,
        tuple(arguments.slice_trim),
    )
