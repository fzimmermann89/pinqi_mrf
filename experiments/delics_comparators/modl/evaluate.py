"""Evaluate subspace MoDL and the canonical CG reference on one held-out 320-spoke fold."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import h5py
import torch
from subspace_modl import MoDLModule

from pinqi_mrf.data import DelicsRadialDataset, check_cache_dictionaries
from pinqi_mrf.pinqi import PINQI
from pinqi_mrf.supervised import SupervisedModule


def evaluate(
    case: str, folder: Path, checkpoint: Path, output: Path, noise: float = 0.008, slice_trim: tuple[int, int] = (7, 3)
) -> None:
    """Write unclipped masked per-slice metrics and the reconstructed maps of one subject.

    Parameters
    ----------
    case
        Held-out case; training cases of the checkpoint are rejected.
    folder
        Radial cache with the fixed k-space derived from coil frames and the reference maps.
    checkpoint
        Final training checkpoint.
    output
        Directory receiving ``metrics.csv``, ``maps.h5`` and ``metadata.json``.
    noise
        Complex k-space noise RMS, drawn with the fixed per-slice seed of the dataset.
    slice_trim
        Number of inferior and superior slices to omit.
    """
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if case in state['datamodule_hyper_parameters']['train_case_ids']:
        raise ValueError(f'{case} is a training case of {checkpoint}.')
    model = MoDLModule.load_from_checkpoint(checkpoint, map_location='cpu', weights_only=False).cuda().eval()
    model.setup_acquisition()
    hparams = model.hparams
    metadata = {
        'case': case,
        'checkpoint': str(checkpoint),
        'epoch': state['epoch'],
        'global_step': state['global_step'],
        'spokes': hparams.n_timepoints,
        'iterations': hparams.n_iterations,
        'noise': noise,
        't2_cap_seconds': None,
    }
    del state
    # Canonical module for the CG reference and the shared metrics only. Its Toeplitz
    # operator and untrained network take no part in the MoDL reconstruction.
    control = SupervisedModule(
        reference_dictionary=hparams.reference_dictionary,
        relaxation_bounds=hparams.relaxation_bounds,
        parameter_ranges=hparams.parameter_ranges,
        n_subspace_coefficients=hparams.n_subspace_coefficients,
        n_timepoints=hparams.n_timepoints,
        image_size=hparams.image_size,
        n_readout_samples=hparams.n_readout_samples,
        n_coils=8,
        n_compressed_coils=8,
        nonlinear_solver_batch_size=hparams.nonlinear_solver_batch_size,
    )
    control = control.cuda().eval()
    control.setup_acquisition()
    dataset = DelicsRadialDataset(
        folder, case_ids=[case], slice_trim=slice_trim, delics_noise_std=noise, include_references=True
    )
    check_cache_dictionaries(dataset.files, model.reference_dictionary_sha256)
    output.mkdir(parents=True, exist_ok=True)
    rows, seconds = [], []
    with h5py.File(output / 'maps.h5', 'w') as maps, torch.no_grad():
        for item in dataset:
            index = int(item['slice_index'])
            batch = {key: value[None].cuda() for key, value in item.items()}
            torch.cuda.synchronize()
            start = time.perf_counter()
            modl = model.reconstruct(batch['kspace'])
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - start)
            coil_rhs = control.build_coil_rhs(
                batch['kspace'],
                control.acquisition,
                model.basis,  # type: ignore[arg-type]
                model.operators['frame_fourier'],  # type: ignore[arg-type]
            )
            csm = control.estimate_initial_csm(coil_rhs)
            rhs, normal = PINQI.get_normal_equations(coil_rhs, csm, control.subspace_gram)  # type: ignore[arg-type]
            cg = control.baseline(*PINQI.scale_linear_system(rhs, normal, control.subspace_gram_scale))
            references = [batch[f'reference_{name}'][:, None, None] for name in ('t1', 't2', 'm0')]
            mask = control._parameter_mask(batch['mask'].bool(), *(reference.squeeze(1, 2) for reference in references))
            times = {
                'cg': control.parameter_transform.normalized_to_physical(cg[1], cg[2]),
                'modl': control.parameter_transform.normalized_to_physical(modl[1], modl[2]),
            }
            for parameter, (name, display) in enumerate((('t1', (0, 2)), ('t2', (0, 0.2)))):
                scores = control._evaluate_relaxation_time_validation(
                    references[parameter], times['cg'][parameter], times['modl'][parameter], mask, display
                )
                for method, prefix in (('cg', 'baseline_'), ('modl', '')):
                    row = {
                        'case': case,
                        'slice': index,
                        'parameter': name,
                        'method': method,
                        'ssim': float(getattr(scores, prefix + 'ssim')),
                        'hfen': float(getattr(scores, prefix + 'hfen')),
                        'mae_ms': 1000 * float(getattr(scores, prefix + 'mae')),
                    }
                    if not all(math.isfinite(row[key]) for key in ('ssim', 'mae_ms')):
                        raise ValueError(f'Nonfinite score: {row}')
                    rows.append(row)
            group = maps.create_group(f'z{index:03d}')
            group['mask'] = mask[0].cpu().numpy()
            for method, m0 in (('cg', cg[0]), ('modl', modl[0])):
                group[f'{method}/m0'] = m0.squeeze().cpu().numpy()
                group[f'{method}/t1'] = times[method][0].squeeze().cpu().numpy()
                group[f'{method}/t2'] = times[method][1].squeeze().cpu().numpy()
    metadata['slices'] = sorted({row['slice'] for row in rows})
    # Reconstruction and matching per slice, without setup; the first slice includes warm-up.
    metadata['modl_seconds_per_slice'] = seconds
    with (output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('folder', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--noise', type=float, default=0.008)
    arguments = parser.parse_args()
    evaluate(arguments.case, arguments.folder, arguments.checkpoint, arguments.output, arguments.noise)
