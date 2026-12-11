# HYDRA comparator for 320-spoke radial DELICS

Two-stage HYDRA (Song, Eldar, Mazor, Rodrigues, *Med. Phys.* 46(11), 2019,
[doi:10.1002/mp.13727](https://doi.org/10.1002/mp.13727), [arXiv:1902.02882](https://arxiv.org/abs/1902.02882))
on the 2D 256×256 DELICS data: 320 radial echoes after two preparatory trains, eight compressed coils,
ten held-out-subject folds.

1. **Signature restoration.** Nuclear-norm regularized least squares in the orthonormal 10-D temporal
   subspace (`subspace_projection: true`, matching the authors' non-Cartesian `HYDRA_Step1_Spiral`
   driver `florAlgSpiral_SaveMem.m` / `minNucSpiral.m`), solved by 20 accelerated proximal gradient
   steps with the shared subspace Toeplitz Gram. Setting `subspace_projection: false` reproduces the
   Cartesian dictionary-free path (`minNuc_NoDictProj.m`), which collapses to rank 1 at 1 spoke/echo.
2. **Parameter restoration.** The nonlocal residual 1D CNN maps each voxel's real, L2-normalized
   320-echo signature to T1 and T2, clamped to the dictionary relaxation bounds as in the released
   test script (`MRF_FullNL_ResCNN_T1T2_L1000_Test.py`). It is trained on simulated fingerprints only,
   with optional subspace-projected noise augmentation (`noise_std: 0.3`).

This is one table row. The global low-rank step belongs to HYDRA; there is no separate LLR row.

## Files

| File | Content |
|---|---|
| `hydra_mrf.py` | `low_rank_restoration` (stage 1); `NonlocalBlock`, `HydraNet`, `HydraMapper` (stage 2) |
| `train.py` | Simulates the training dictionary and trains the mapper |
| `evaluate.py` | Tunes λ on training subjects (`--tune`) or evaluates the held-out subject |
| `LOO320-case000.yaml` | Single-fold example; other folds change only the two case lists |

Nothing outside this directory is changed. The scripts import the canonical experiment package
(`src/pinqi_mrf`), not the older `src/pinqi_mrf` of this checkout,
and need an MR2 that provides `mr2.operators.functionals.NuclearNorm` (upstream `dd4ee03` or later).

## Usage

```bash
cd /path/to/pinqi_mrf
export PYTHONPATH=$PWD/src
HYDRA=experiments/delics_comparators/hydra   # this directory
CONFIG=$HYDRA/LOO320-case000.yaml

# 1. Once for all folds: train the mapper on about 240,000 simulated fingerprints for 50 epochs.
.venv/bin/python $HYDRA/train.py --config $CONFIG --run_name HYDRA-mapper-320
# 2. Per fold: select lambda on the 13 training subjects, then evaluate the held-out subject.
.venv/bin/python $HYDRA/evaluate.py --config $CONFIG --mapper checkpoints/HYDRA-mapper-320/best.ckpt \
    --output results/hydra/case000 --tune
.venv/bin/python $HYDRA/evaluate.py --config $CONFIG --mapper checkpoints/HYDRA-mapper-320/best.ckpt \
    --output results/hydra/case000
```

`train.py` logs to W&B project `pinqi-mrf`; set `WANDB_MODE=offline` or `disabled` if needed.
`evaluate.py` requires one CUDA device.

**Inputs.** The radial cache `delics_radial_caseXXX.h5` (k-space derived from the coil frames, masks,
reference maps) and `dictionary-two.mat`, at the paths in the config. No frame cache and no subject
data are used for training, so the Toeplitz frame preparation of `SupervisedModule` is never called.
The held-out references enter only the metric mask and the metrics.

**Execution path of an evaluation.**

1. `DelicsRadialDataset` adds the fixed per-slice noise draw at complex RMS 0.008.
2. Coil calibration, shared with the other rows: `SupervisedModule.build_coil_rhs` (explicit adjoint
   NUFFT) and `estimate_initial_csm`.
3. `low_rank_restoration` on the k-space and these sensitivities.
4. `HydraMapper.predict` in chunks of `voxel_chunk_size` voxels.
5. `SupervisedModule._parameter_mask` and `_evaluate_relaxation_time_validation` without clipping.

The existing CG + dictionary baseline is computed afterwards on the same input as a control. It uses
the Toeplitz operator and is excluded from the HYDRA timing.

**Outputs** in `--output`:

- `tuning.json`: selected λ, the score of every candidate, and the training cases, restoration
  settings and mapper it belongs to. Evaluation refuses a file that does not match the fold.
- `metrics.csv`: `case, slice, parameter, method, ssim, hfen, mae_ms` as in the existing
  `uncapped/evaluate.py`, with rows for `hydra` and for the `cg` control. The `cg` rows should
  reproduce the existing CG numbers at noise 0.008. Non-finite metrics abort the run.
- `maps.h5`: `caseXXX/zNNN/{t1,t2}` in seconds without clipping. HYDRA estimates no M0.
- `metadata.json`: settings and mean seconds per slice, separately for coil calibration and for HYDRA
  restoration plus mapping. The one-time step-size estimate and model loading are not included.

## Published behavior and the route chosen

Sources: the arXiv PDF and <https://github.com/P-Song/HYDRA>, commit `b91b3de`, MIT license (root
`LICENSE`, © 2020 P-Song; `HYDRA_Step2/license`, © 2019 Pingfan Song). All code here was written anew
in PyTorch; no source file or weight was copied. The released `model.h5` belongs to the 1000-frame
FISP protocol and is not used.

**Stage 1.** The paper (Eq. 10, Algorithm 3) minimizes ½‖F_u X − Y‖² + λ‖X‖\* over the full image
stack by a gradient step with the adjoint, an SVD and soft-thresholding by λμ. It states that FLOR's
projection onto the dictionary was removed. The repository contains two routes:

| | `HYDRA_Step1_Gaussian` (Cartesian) | `HYDRA_Step1_Spiral` |
|---|---|---|
| Dictionary projection | none (`minNuc_NoDictProj.m`) | kept (`florAlgSpiral_SaveMem.m`, `X*pinv(D)*D`) |
| Transform back to image space | exact adjoint (`ifft2`) | SPURS approximate inverse |
| Iterations, momentum, rank cap | 100, FISTA sequence, none (`r = L`) | 20, FISTA sequence, none |
| μ, threshold | 1, 5 | 1, 5 |

By default (`subspace_projection: true`) this comparator follows the authors' non-Cartesian spiral
route (`florAlgSpiral_SaveMem.m` → `minNucSpiral.m`): 20 FISTA steps from zero with dictionary-subspace
projection onto the shared 10-D SVD basis and nuclear-norm soft-thresholding, using our exact radial
subspace Toeplitz Gram instead of SPURS. Setting `subspace_projection: false` selects the Cartesian
dictionary-free route (`minNuc_NoDictProj.m`, 100 explicit NUFFT steps via MR2's `pgd`), which collapses
to a rank-1 constant map at 1 spoke/echo (`0.39%` sampling per frame vs. 9–15% in the paper).

For Stage 2, the default config uses the paper's `batch_size: 256` with the released script's
`lr: 1e-3` (×0.1 every 10 epochs) and adds subspace-projected training noise (`noise_std: 0.3`,
adapted for noisy 1-spoke DELICS; set `0.0` for the noise-free script recipe). Predictions are clamped
to `relaxation_bounds` as in `MRF_FullNL_ResCNN_T1T2_L1000_Test.py`.

**Stage 2.** The network follows `MRF_FullNL_ResCNN_T1T2_L1000_Train.py` and `TrainedModel/model.json`
layer by layer: two 21-tap convolutions with 16 channels; three blocks of max-pooling by 2, 1×1
convolution, 21-tap convolution and identity shortcut with 32, 64 and 128 channels; an
embedded-Gaussian nonlocal block after the stem and after each block, the last with its key and value
pooled by 2; global average pooling; a linear layer; He-normal initialization; no batch
normalization. The port has 512,306 parameters, equal to the released `model.h5`. With 320 echoes the
feature lengths are 320, 160, 80 and 40, so no layer changed.

The training recipe is the released script throughout, because the paper omits the kernel penalty and
the checkpoint rule and differs in loss, batch size and learning rate:

| | Paper | Released script (used) |
|---|---|---|
| Loss | RMSE | MSE in ms² + 1e-4 · Σw² on the convolutions outside the nonlocal blocks |
| Optimizer | Adam, 1e-2 to 1e-6 by decades every 10 epochs | Adam, 1e-3, ×0.1 every 10 epochs |
| Batch size, epochs | 256, 50 | 50, 50 |
| Constraint | max-norm | max-norm 3 on the output layer |
| Validation | 20 % | last 20 % of the training grid followed by the half-step grid |
| Checkpoint | not stated | lowest validation loss (`weights.best.hdf5`, loaded by the test script) |
| Input, target | | real part, L2-normalized; T1 and T2 in ms, unnormalized; no noise |

## Adaptations required by DELICS

1. **Multicoil radial forward model.** The original is single-coil. Here A applies the coil
   sensitivities and one radial NUFFT per echo. The sensitivities are the shared initial estimate of
   the canonical pipeline, computed from the same k-space; this calibration is the only place where
   the common ten-coefficient basis is used.
2. **Step size.** μ = 1 presumes a unitary Fourier transform. The step is 0.9/L, where L is the
   largest eigenvalue of the per-echo radial normal operator, estimated once by 30 power iterations
   with explicit transforms. It bounds ‖AᴴA‖ because the sensitivities have unit norm.
3. **λ.** The published threshold of 5 is in the units of the original data. Here λ is relative to
   the largest singular value of Aᴴy of each slice, so λ = 1 returns zero. `evaluate.py --tune`
   selects it from a logarithmic grid on the central slice of each of the 13 training subjects of
   the fold, at the evaluation noise, by minimizing MAE(T1)/mean(T1) + MAE(T2)/mean(T2). The paper
   also chose λ experimentally.
4. **Phase alignment.** The original dictionary is real by construction and the real part is taken
   directly. DELICS signals carry the phase of M0 and of the released dictionary. A global rotation
   maximizes the real part of the simulated dictionary; each signature is then rotated so that its
   inner product with the mean real dictionary signal is real and positive. Training and inference
   share `HydraMapper.normalize`. `train.py` prints the energy fraction lost in the imaginary part
   and the smallest correlation of a dictionary entry with the reference. Training stops if
   this correlation is non-finite or below 10⁻⁶, where the phase reference is ill-defined.
5. **Training fingerprints.** Bilinear interpolation of the released two-train DELICS dictionary
   (`ReleasedDelics`, first 320 echoes) on a 10 ms grid for T1 in 20–5000 ms and T2 in 10–4000 ms
   within the table range, plus the same grid shifted by 5 ms, omitting T2 > T1. The original grids
   start at 1 ms and 5 ms and are simulated by EPG for a 1000-frame FISP train.
   A seeded random split across both grids covers the relaxation range during validation.
   Validation selects the mapper checkpoint (`best.ckpt`, overwritten if reusing a run name).
6. **Background.** The script zeroes signatures below an absolute energy threshold. All voxels are
   mapped here and the existing metric mask selects tissue.
7. **One mapper for all folds.** It sees no subject data. Only λ is fold-specific.

## Ambiguities and blockers

- **Runtime.** A single-spoke-per-echo trajectory makes the explicit operator expensive: one gradient
  took 3.4 s on a shared RTX 4080, almost independent of matrix size, against 0.05 s for the
  thresholding at 256×256. At that rate 100 steps take about 6 minutes per slice, an evaluation about
  3 hours per fold, and tuning (9 slices × 6 candidates) about 5 hours per fold. The tuning set was
  reduced to one slice per training subject for this reason. Timings on an H100 are not measured.
- **Recoverability.** Each echo has 256 samples per coil for 65,536 unknowns, and only the nuclear
  norm couples the echoes. The published method was evaluated at 9–15 % sampling per frame. Whether
  dictionary-free HYDRA gives usable signatures from one spoke per echo is an empirical question that
  only the DELICS run can answer; a poor result would be a property of the published method on this
  acquisition.
- **Phase reference on the real dictionary.** `min_reference_correlation` printed by `train.py` must
  be clearly above zero, otherwise the sign of some signatures is ill-defined. On the synthetic
  stand-in it was 0.002, so check it before the mapper is trusted.
- The released loops run 99 steps and return the extrapolated iterate; here 100 steps and the
  thresholded iterate.
- The paper states about 0.27 million parameters; the released model has 0.51 million and was followed.
- Network outputs are unconstrained and not clipped, so single voxels can be negative or exceed the
  dictionary range. CG and PINQI outputs cannot leave these bounds.
- Memory: the restoration holds the 320 × 8 coil images and the NUFFT workspace; a chunk of 8192
  voxels needs a few GiB in the first nonlocal block; lower `voxel_chunk_size` if needed.
- Only synthetic checks at reduced size were run locally (see the commit message). Nothing was run on
  DELICS data or with the real dictionary.
