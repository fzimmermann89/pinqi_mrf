"""Evaluate one held-out 320-spoke fold of Fang SCQ_S with seeded complex k-space noise."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from fang import FangModule

from pinqi_mrf.data import DelicsRadialDataset, check_cache_dictionaries
from pinqi_mrf.train import BaseModule


def evaluate(index: int, root: Path, checkpoint: Path, folder: Path, noise: float, slice_trim: tuple[int, int]) -> None:
    """Export unclipped masked per-slice metrics and all estimated maps of one subject.

    Parameters
    ----------
    index
        Number of the held-out subject; it must not be among the training cases of the checkpoint.
    root
        Output directory; results are written to `root/caseNNN`.
    checkpoint
        Final training checkpoint of the fold.
    folder
        Radial cache with the held-out k-space, mask and reference maps.
    noise
        Complex k-space noise RMS, seeded per case and slice by the dataset.
    slice_trim
        Number of inferior and superior slices to omit.
    """
    case = f'case{index:03d}'
    output = root / case
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    model = FangModule.load_from_checkpoint(checkpoint, map_location='cpu', weights_only=False).cuda().eval()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    meta = {
        'case': case,
        'method': 'Fang SCQ_S',
        'checkpoint': str(checkpoint),
        'epoch': state['epoch'],
        'global_step': state['global_step'],
        'spokes': model.hparams.n_timepoints,
        'noise': noise,
        't2_cap_seconds': None,
        'train_case_ids': list(state['datamodule_hyper_parameters']['train_case_ids']),
    }
    del state
    if case in meta['train_case_ids']:
        raise ValueError(f'{case} was used to train {checkpoint}.')
    dataset = DelicsRadialDataset(
        folder, case_ids=[case], slice_trim=slice_trim, delics_noise_std=noise, include_references=True
    )
    check_cache_dictionaries(dataset.files, model.reference_dictionary_sha256)
    rows = []
    maps: dict[str, list[np.ndarray]] = {'t1': [], 't2': []}
    seconds = []
    for item in dataset:
        batch = {k: v[None].cuda() for k, v in item.items()}
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            prediction = model(batch['kspace'])
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
        mask = BaseModule._parameter_mask(
            batch['mask'].bool(), batch['reference_t1'], batch['reference_t2'], batch['reference_m0']
        )
        for name, values, display in zip(('t1', 't2'), prediction.unbind(1), ((0, 2), (0, 0.2)), strict=True):
            scores = model.relaxation_metrics(batch[f'reference_{name}'], values, mask, display)
            metrics = {'ssim': float(scores.ssim), 'hfen': float(scores.hfen), 'mae_ms': 1000 * float(scores.mae)}
            if not np.isfinite([metrics['ssim'], metrics['mae_ms']]).all():
                raise ValueError(f'Non-finite metric for {case}, slice {int(item["slice_index"])}: {metrics}')
            rows.append(
                {'case': case, 'slice': int(item['slice_index']), 'parameter': name, 'method': 'fang', **metrics}
            )
            maps[name].append(values.squeeze(0).cpu().numpy())
    with (output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    arrays = {'slices': np.array([z for _, z in dataset.samples])}
    arrays.update({name: np.stack(values) for name, values in maps.items()})
    np.savez_compressed(output / 'maps.npz', **arrays)  # type: ignore[arg-type]
    # The first slice includes NUFFT and cuDNN start-up, hence the median.
    meta['seconds_per_slice_median'] = float(np.median(seconds))
    (output / 'metadata.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=int)
    parser.add_argument('root', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--noise', type=float, default=0.008)
    parser.add_argument('--slice-trim', type=int, nargs=2, default=(7, 3))
    args = parser.parse_args()
    evaluate(args.index, args.root, args.checkpoint, args.folder, args.noise, tuple(args.slice_trim))
