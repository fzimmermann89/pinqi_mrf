"""Tune the HYDRA low-rank weight on training subjects or evaluate one held-out DELICS fold."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import cast

import h5py
import mr2
import torch
import yaml
from hydra_mrf import HydraMapper, low_rank_restoration

from pinqi_mrf.data import DelicsRadialDataset, check_cache_dictionaries
from pinqi_mrf.pinqi import PINQI
from pinqi_mrf.supervised import SupervisedModule
from pinqi_mrf.train import T1_DISPLAY_RANGE, T2_DISPLAY_RANGE


def main() -> None:
    """Run tuning on the training cases or evaluation on the held-out case of one fold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Fold configuration.')
    parser.add_argument('--mapper', type=Path, required=True, help='Checkpoint written by train.py.')
    parser.add_argument('--output', type=Path, required=True, help='Fold output directory.')
    parser.add_argument('--tune', action='store_true', help='Select the low-rank weight on training subjects.')
    parser.add_argument('--regularization', type=float, help='Low-rank weight; defaults to the tuned value.')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    data, settings = config['data'], config['hydra']
    if set(data['train_case_ids']) & set(data['val_case_ids']):
        raise ValueError('Training and held-out cases overlap.')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision('high')

    # The canonical module supplies the shared coil calibration, metric definitions and the CG control.
    # HYDRA itself uses neither its networks nor its Toeplitz operators.
    module = SupervisedModule(**config['model']).cuda().eval()
    acquisition = module.acquisition.to(module.device)
    nufft = mr2.operators.NonUniformFastFourierOp(
        direction=(-2, -1),
        recon_matrix=module.matrix_size,
        encoding_matrix=module.matrix_size,
        traj=acquisition.trajectory,
    )
    basis = module.signalmodel.pca.compression_matrix.mH
    basis = basis.reshape(basis.shape[-2:])
    n_timepoints, size = len(basis), config['model']['image_size']
    # Largest eigenvalue of the per-echo Fourier normal operator by power iteration with explicit
    # transforms. With unit-norm sensitivities it bounds the gradient Lipschitz constant of stage 1.
    with torch.no_grad():
        generator = torch.Generator(device=module.device).manual_seed(42)
        vector = torch.randn(
            1, n_timepoints, 1, 1, size, size, dtype=torch.complex64, device=module.device, generator=generator
        )
        for _ in range(30):
            (vector,) = nufft.H(*nufft(vector / vector.norm()))
        lipschitz = float(vector.norm())
    mapper = HydraMapper.load_from_checkpoint(args.mapper, map_location='cpu', weights_only=False).cuda().eval()
    mapper_dictionary = mapper.hparams.dictionary_sha256
    if mapper_dictionary is not None and mapper_dictionary != module.reference_dictionary_sha256:
        raise ValueError('The HYDRA mapper was trained on a different DELICS dictionary.')

    dataset = DelicsRadialDataset(
        Path(data['folder']),
        case_ids=data['train_case_ids'] if args.tune else data['val_case_ids'],
        slice_trim=tuple(data['val_slice_trim']),
        delics_noise_std=data['val_noise_std'],
        include_references=True,
    )
    check_cache_dictionaries(dataset.files, module.reference_dictionary_sha256)

    def load(index: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        sample = cast(dict[str, torch.Tensor], dataset[index])
        batch = {key: value[None].cuda() for key, value in sample.items()}
        references = (batch[key] for key in ('reference_t1', 'reference_t2', 'reference_m0'))
        return batch, module._parameter_mask(batch['mask'].bool(), *references)

    @torch.no_grad()
    def calibrate(kspace: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coil_rhs = module.build_coil_rhs(kspace, acquisition, basis, nufft)
        return coil_rhs, module.estimate_initial_csm(coil_rhs)

    def hydra(kspace: torch.Tensor, csm: torch.Tensor, regularization: float) -> torch.Tensor:
        signatures = low_rank_restoration(
            kspace[:, :n_timepoints], csm, nufft, regularization, lipschitz, **settings['restoration']
        )
        return mapper.predict(signatures, settings['voxel_chunk_size']).reshape(-1, 1, 1, size, size, 2)

    tuning_inputs = {
        'train_case_ids': data['train_case_ids'],
        'restoration': settings['restoration'],
        'val_noise_std': data['val_noise_std'],
        'val_slice_trim': data['val_slice_trim'],
        'mapper_sha256': hashlib.sha256(args.mapper.read_bytes()).hexdigest(),
    }
    if args.tune:
        sampled_cases = {dataset.files[file_index][1] for file_index, _ in dataset.samples}
        if missing := set(data['train_case_ids']) - sampled_cases:
            raise ValueError(f'No tuning slices for configured training subjects: {sorted(missing)}.')
        # Quantile slices of every training subject; the held-out subject is never read.
        fractions = torch.linspace(0, 1, settings['tuning']['slices_per_case'] + 2)[1:-1]
        indices = []
        for subject in range(len(dataset.files)):
            group = [index for index, (file_index, _) in enumerate(dataset.samples) if file_index == subject]
            indices += [group[round((len(group) - 1) * float(fraction))] for fraction in fractions]
        candidates = settings['tuning']['regularization']
        scores = torch.zeros(len(candidates), len(indices))
        for column, index in enumerate(indices):
            batch, mask = load(index)
            _, csm = calibrate(batch['kspace'])
            for candidate, regularization in enumerate(candidates):
                maps = hydra(batch['kspace'], csm, regularization)
                for parameter, name in enumerate(('reference_t1', 'reference_t2')):
                    error = (maps[:, 0, 0, ..., parameter] - batch[name])[mask].abs().mean()
                    scores[candidate, column] += float(error / batch[name][mask].mean())
            print(f'tuned slice {column + 1}/{len(indices)}', flush=True)  # noqa: T201
        mean_scores = scores.mean(1).tolist()
        if not all(map(math.isfinite, mean_scores)):
            raise ValueError(f'Non-finite tuning scores: {mean_scores}')
        tuned = {
            'regularization': candidates[min(range(len(candidates)), key=mean_scores.__getitem__)],
            'criterion': 'mean over slices of MAE(T1)/mean(T1) + MAE(T2)/mean(T2)',
            'scores': dict(zip(map(str, candidates), mean_scores, strict=True)),
            **tuning_inputs,
            'lipschitz': lipschitz,
            'mapper': str(args.mapper),
            'n_slices': len(indices),
        }
        (args.output / 'tuning.json').write_text(json.dumps(tuned, indent=2))
        print(json.dumps(tuned, indent=2), flush=True)  # noqa: T201
        return

    regularization = args.regularization
    if regularization is None:
        tuned = json.loads((args.output / 'tuning.json').read_text())
        if any(tuned.get(key) != value for key, value in tuning_inputs.items()):
            raise ValueError('tuning.json does not match these inputs. Tune again before evaluating.')
        if not math.isclose(tuned.get('lipschitz', math.nan), lipschitz, rel_tol=1e-5):
            raise ValueError('The normal-operator norm has changed. Tune again before evaluating.')
        lipschitz = tuned['lipschitz']
        regularization = tuned['regularization']
    module.setup_acquisition()
    rows, seconds = [], torch.zeros(2, dtype=torch.float64)
    with h5py.File(args.output / 'maps.h5', 'w') as maps_file:
        for index in range(len(dataset)):
            batch, mask = load(index)
            case = dataset.files[int(batch['case_id'])][1]
            z = int(batch['slice_index'])
            torch.cuda.synchronize()
            marks = [time.perf_counter()]
            coil_rhs, csm = calibrate(batch['kspace'])
            torch.cuda.synchronize()
            marks.append(time.perf_counter())
            maps = hydra(batch['kspace'], csm, regularization)
            torch.cuda.synchronize()
            marks.append(time.perf_counter())
            seconds += torch.tensor(marks, dtype=torch.float64).diff()

            # Control only, outside the timing: the existing CG + dictionary baseline on the same input.
            with torch.no_grad():
                rhs, normal_op = PINQI.get_normal_equations(coil_rhs, csm, module.subspace_gram)
                cg = module.baseline(*PINQI.scale_linear_system(rhs, normal_op, module.subspace_gram_scale))
                cg_times = module.parameter_transform.normalized_to_physical(cg[1], cg[2])
            for parameter, (name, display) in enumerate((('t1', T1_DISPLAY_RANGE), ('t2', T2_DISPLAY_RANGE))):
                result = module._evaluate_relaxation_time_validation(
                    batch[f'reference_{name}'][:, None, None], cg_times[parameter], maps[..., parameter], mask, display
                )
                for method, prefix in (('cg', 'baseline_'), ('hydra', '')):
                    ssim, hfen, mae = (float(getattr(result, prefix + key)) for key in ('ssim', 'hfen', 'mae'))
                    if not all(map(math.isfinite, (ssim, mae))):
                        raise ValueError(f'Non-finite {method} {name} metric for {case}, slice {z}.')
                    rows.append(
                        {
                            'case': case,
                            'slice': z,
                            'parameter': name,
                            'method': method,
                            'ssim': ssim,
                            'hfen': hfen,
                            'mae_ms': 1000 * mae,
                        }
                    )
                maps_file.create_dataset(
                    f'{case}/z{z:03d}/{name}', data=maps[0, 0, 0, ..., parameter].cpu().numpy(), compression='gzip'
                )
            print(case, z, flush=True)  # noqa: T201

    with (args.output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        'cases': data['val_case_ids'],
        'mapper': str(args.mapper),
        'regularization': regularization,
        'lipschitz': lipschitz,
        'restoration': settings['restoration'],
        'spokes': n_timepoints,
        'noise': data['val_noise_std'],
        't2_cap_seconds': None,
        'mean_seconds_per_slice': dict(
            zip(('coil_calibration', 'hydra_restoration_and_mapping'), (seconds / len(dataset)).tolist(), strict=True)
        ),
    }
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
