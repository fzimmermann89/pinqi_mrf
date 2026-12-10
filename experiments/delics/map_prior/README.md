# Map prior experiment

The parameter network takes $T_1$, $T_2$ and complex $M_0$ from the preceding fit, predicts
a residual in four real channels and starts as the identity. Initialization runs subspace
CG(20) followed by one unregularized dictionary match to seed both $(p^0, \beta_q^0)$,
so all unrolled iterations share the same update equations.

Run from the repository root with `DELICS_CACHE` and `DELICS_DICTIONARY` set as in the
[DELICS experiment](../README.md), overlaying [map-prior-320.yaml](../map-prior-320.yaml)
(omit that overlay to run the coefficient-image X3 baseline in `x3-320.yaml`):

```sh
sbatch experiments/delics/slurm/train.slurm case000 \
  -c experiments/delics/map-prior-320.yaml
```

The original pilot split is kept in [tuning-split.yaml](tuning-split.yaml). Toggle voxel-wise
weights with `--model.pinqi.spatial_regularization false`, per-subspace-mode CG weights with
`--model.pinqi.per_mode_regularization false`, or optional coarse-scale cross-mode attention
with `--model.pinqi.cross_mode_attention true`.
