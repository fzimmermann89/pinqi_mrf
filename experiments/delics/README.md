# DELICS leave-one-out reconstruction

The base config uses the first 320 spokes, eight virtual coils, ten subspace coefficients,
four PINQI iterations and a 360 × 220 log-spaced dictionary. The reference dictionary
contains the acquired train after two preparatory trains. Training uses DELICS only, with
eight slabs per update, on-the-fly frame augmentation and noise with complex RMS sampled
from 0.002 to 0.01. Validation uses deterministic noise at 0.008 RMS, trims seven inferior
and three superior slices per case and scores against the fitted 3D reference maps.

Each fold holds out one of case000–case009. The fold config saves the latest EMA
checkpoint without ranking checkpoints on the held-out case. The base config
uses OneCycle with cycled Adam momentum. `warmup-constant.yaml` changes the schedule,
peak learning rate and EMA decay, and fixes Adam's first beta at 0.9. The data and
subject split are the same.

The radial inputs simulate undersampling and noise from full 3D reconstructions.
Results measure agreement with the fitted references under that simulation.

Submit from a clean checkout that stays on the same revision until the jobs
finish. The fold submission script confirms the same revision at job start,
and the launcher records it in the Slurm log. Set the data and dictionary paths:

```sh
export DELICS_CACHE=/path/to/prepared-delics
export DELICS_DICTIONARY=/path/to/dictionary-two.mat
sbatch experiments/delics/slurm/train.slurm case000
bash experiments/delics/slurm/submit-loo.sh -c experiments/delics/warmup-constant.yaml
```

To use the original activation memory budget, add
`-c experiments/delics/activation-memory-budget.yaml` on a PyTorch build that
supports `activation_memory_budget`. The base config leaves it unset.

The cache holds `frames/caseNNN-t352-c8.h5` and `radial/delics_radial_caseNNN.h5`.
Generate both files with the paired cache script in
[PR #7](https://github.com/fzimmermann89/pinqi_mrf/pull/7), following
`experiments/delics/preparation/README.md`. The standalone
`prepare_delics_kspace` command does not produce training frames.
Install the `delics` extra to use cuFINUFFT 2.5.1 or later for frame preparation.
The original cache retains 352 frames; the 320-spoke recipe reads only the prefix.
The launcher stages the fold on node-local storage when available and pins the
staged files for the lifetime of the job. Keep the source cache unchanged during
staging and for the entire job on nodes without local storage. Set
`PINQI_PYTHON` if the training environment is not `.venv`. W&B defaults to offline;
on the cluster, opt in with `WANDB_MODE=online` and set `PINQI_PROXYCHAINS_DIR`
to the copied proxy directory if needed. The legacy proxy setup was used with W&B
0.20.1. Pass any ablation overlay after the base and split to change one model option.

Resume supervised training with the same reference dictionary and subject split,
including the BrainWeb subjects when mixed training is enabled.
Older DELICS checkpoints without a dictionary checksum remain usable for
inference and evaluation, with a warning, but cannot resume training.
