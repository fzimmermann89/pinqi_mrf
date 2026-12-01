"""Evaluate a trained method or the CG baseline on all 120 fixed BrainWeb test slices."""

import argparse
import csv
from pathlib import Path

import lightning.pytorch as pl
import torch

from pinqi_mrf.saturation_recovery.data import SUBJECTS, BrainWebData
from pinqi_mrf.saturation_recovery.models import cg_dictionary, metrics, normalize
from pinqi_mrf.saturation_recovery.train import Experiment


def main(argv: list[str] | None = None) -> None:
    """Save per-slice brain scores and print equally weighted test-set means."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--brainweb', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Output CSV path.')
    parser.add_argument('--checkpoint', type=Path, help='Omit for the CG + dictionary baseline.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    pl.seed_everything(0, workers=True)
    torch.set_float32_matmul_precision('high')
    device = torch.device(args.device)
    model = (
        Experiment.load_from_checkpoint(args.checkpoint, map_location=device).model.to(device).eval()
        if args.checkpoint
        else None
    )
    data = BrainWebData(args.brainweb, batch_size=1, workers=args.workers)
    data.setup('test')
    rows = []
    for subject, loader in zip(SUBJECTS['test'], data.test_dataloader(), strict=True):
        for batch in loader:
            batch = {name: value.to(device) for name, value in batch.items()}
            with torch.no_grad():
                sample = normalize(batch)
                m0, t1 = model.estimate(sample) if model is not None else cg_dictionary(sample)
                scores = metrics(m0, t1, sample)
            rows.append(
                {
                    'subject': subject,
                    'slice_index': int(batch['index'][0]),
                    **{name: float(value[0]) for name, value in scores.items()},
                }
            )
    if not rows:
        raise ValueError('No BrainWeb test slices were evaluated.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in (key for key in rows[0] if key not in ('subject', 'slice_index')):
        mean = torch.tensor([row[name] for row in rows]).nanmean()
        print(f'{name}: {mean:.6f}')  # noqa: T201


if __name__ == '__main__':
    main()
