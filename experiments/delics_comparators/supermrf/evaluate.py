"""Reconstruct one held-out DELICS subject with SuperMRF and export maps and unclipped metrics."""

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Literal

import h5py
import torch
from supermrf import SuperMRFModule

from pinqi_mrf.data import DelicsRadialDataset, check_cache_dictionaries


def evaluate(
    case: str,
    folder: Path,
    checkpoint: Path,
    output: Path,
    noise_std: float = 0.008,
    slice_trim: tuple[int, int] = (7, 3),
) -> None:
    """Write per-slice SuperMRF maps and metrics; no CG, dictionary or Toeplitz operator is involved.

    Parameters
    ----------
    case
        Held-out DELICS case. Evaluation is refused if the checkpoint was trained on it.
    folder
        Radial cache with k-space derived from coil frames and the matched reference maps.
    checkpoint
        Final SuperMRF checkpoint of the fold.
    output
        Directory receiving ``metrics.csv``, ``maps.h5`` and ``metadata.json``.
    noise_std
        RMS of the fixed complex k-space noise draw.
    slice_trim
        Number of inferior and superior slices to omit.
    """
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    train_cases = state['datamodule_hyper_parameters']['train_case_ids']
    if case in train_cases:
        raise ValueError(f'{case} is a training subject of {checkpoint}.')
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SuperMRFModule.load_from_checkpoint(checkpoint, map_location='cpu', weights_only=False).to(device).eval()
    dataset: DelicsRadialDataset[Literal[True]] = DelicsRadialDataset(
        folder, case_ids=[case], slice_trim=slice_trim, delics_noise_std=noise_std, include_references=True
    )
    check_cache_dictionaries(dataset.files, model.reference_dictionary_sha256)
    rows = []
    seconds = []
    with h5py.File(output / 'maps.h5', 'w') as maps, torch.no_grad():
        model.encoding()  # one-time operator setup, outside the timed reconstruction
        for sample in range(len(dataset)):
            item = dataset[sample]
            index = int(item['slice_index'])
            batch = {key: value[None].to(device) for key, value in item.items()}
            if device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            m0, t1, t2 = model(batch['kspace'])
            if device.type == 'cuda':
                torch.cuda.synchronize()
            seconds.append(time.perf_counter() - start)
            mask = model._parameter_mask(
                batch['mask'].bool(), batch['reference_t1'], batch['reference_t2'], batch['reference_m0']
            )
            group = maps.create_group(f'z{index:03d}')
            group.create_dataset('m0', data=m0[0].cpu().numpy())
            group.create_dataset('mask', data=mask[0].cpu().numpy())
            for name, reference, prediction, display_range in (
                ('t1', batch['reference_t1'], t1, (0.0, 2.0)),
                ('t2', batch['reference_t2'], t2, (0.0, 0.2)),
            ):
                group.create_dataset(name, data=prediction[0].cpu().numpy())
                prediction = prediction[:, None, None]
                scores = model._evaluate_relaxation_time_validation(
                    reference[:, None, None], prediction, prediction, mask, display_range
                )
                values = {'ssim': float(scores.ssim), 'hfen': float(scores.hfen), 'mae_ms': 1000 * float(scores.mae)}
                if not all(math.isfinite(values[key]) for key in ('ssim', 'mae_ms')):
                    raise ValueError(f'Non-finite metric for {case}, slice {index}.')
                rows.append({'case': case, 'slice': index, 'parameter': name, 'method': 'supermrf', **values})
    with (output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        'method': 'supermrf',
        'case': case,
        'train_cases': list(train_cases),
        'checkpoint': str(checkpoint),
        'epoch': state['epoch'],
        'global_step': state['global_step'],
        'spokes': model.hparams.n_timepoints,
        'noise': noise_std,
        'inference_relaxation_bounds_seconds': model.hparams.relaxation_bounds,
        'clip_metrics_to_target_range': False,
        # The first slice includes NUFFT plan creation and is excluded.
        'seconds_per_slice': sum(seconds[1:]) / max(len(seconds) - 1, 1),
        'device': str(device),
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('folder', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--noise-std', type=float, default=0.008)
    parser.add_argument('--slice-trim', type=int, nargs=2, default=(7, 3))
    arguments = parser.parse_args()
    evaluate(
        arguments.case,
        arguments.folder,
        arguments.checkpoint,
        arguments.output,
        arguments.noise_std,
        tuple(arguments.slice_trim),
    )
