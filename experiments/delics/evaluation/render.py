"""Verify the ten 320-spoke fold exports and render both thesis figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_boxes import METHODS, METRICS, boxes, write_rows
from plot_slices import plot_comparison


def render(root: Path) -> None:
    """Summarize the held-out subjects and save both figures in the results directory."""
    rows, subjects, metadata = [], [], []
    for index in range(10):
        case = f'case{index:03d}'
        folder = root / case
        meta = json.loads((folder / 'metadata.json').read_text())
        assert meta['case'] == case and meta['ema'] and meta['spokes'] == 320
        assert 75 <= meta['epoch'] <= 79 and meta['noise'] == 0.008 and meta['t2_cap_seconds'] is None
        metadata.append(meta)
        with (folder / 'metrics.csv').open() as stream:
            fold = list(csv.DictReader(stream))
        expected = {(case, str(z), par, method) for z in range(7, 37) for par in ('t1', 't2') for method in METHODS}
        assert (
            len(fold) == len(expected)
            and {(r['case'], r['slice'], r['parameter'], r['method']) for r in fold} == expected
        )
        rows.extend(fold)
        for par in ('t1', 't2'):
            for method in METHODS:
                values = {
                    key: [float(r[key]) for r in fold if r['parameter'] == par and r['method'] == method]
                    for key, _ in METRICS
                }
                assert all(len(v) == 30 and np.isfinite(v).all() for v in values.values())
                subjects.append(
                    dict(
                        case=case, parameter=par, method=method, **{key: float(np.mean(v)) for key, v in values.items()}
                    )
                )

    write_rows(root / 'per_slice.csv', rows)
    write_rows(root / 'per_subject.csv', subjects)
    (root / 'checkpoints.json').write_text(json.dumps(metadata, indent=2) + '\n')
    summary = {}
    for par in ('t1', 't2'):
        summary[par] = {}
        for method in METHODS:
            scores = [r for r in subjects if r['parameter'] == par and r['method'] == method]
            summary[par][method] = {
                k: {'mean': float(np.mean(v)), 'std': float(np.std(v, ddof=1))}
                for k, _ in METRICS
                for v in [[r[k] for r in scores]]
            }
    (root / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')

    examples = []
    for index in (3, 0, 4):
        folder = root / f'case{index:03d}'
        with np.load(folder / 'example.npz') as data:
            maps = dict(data)
        scores = {}
        for name, values in json.loads((folder / 'example.json').read_text()).items():
            parameter, method = name.split('_')
            scores[parameter, method] = (
                f'MAE {1000 * values["mae"]:.0f} ms\nSSIM {values["ssim"]:.3f}\nHFEN {values["hfen"]:.3f}'
            )
        examples.append((maps, scores))

    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42}):
        boxes(subjects, root / 'delics_validation_metrics')
        plot_comparison(examples, root / 'slice_comparison')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    render(args.root)
