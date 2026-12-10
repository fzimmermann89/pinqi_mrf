# Fang SCQ_S comparator

Spatially constrained T1 and T2 regression (Fang et al. 2019, SVD variant `SCQ_S`) for the
2D, 320-spoke DELICS experiment. The networks see aliased images, as in the paper: the
density-compensated NUFFT adjoint of the radial data, projected on the fixed SVD basis.

The earlier version, which fed the networks a ten-step Toeplitz CG reconstruction, is commit
`1edc5b6` (local tag `delics-comparator-cg-scq-s`). If it is run, label it **CG + SCQ_S**; it
is not the published method. This directory has no switch between the two.

## Sources

- Z. Fang, Y. Chen, M. Liu, L. Xiang, Q. Zhang, Q. Wang, W. Lin, D. Shen. Deep Learning for Fast
  and Spatially-Constrained Tissue Quantification from Highly-Accelerated Data in Magnetic
  Resonance Fingerprinting. IEEE Trans Med Imaging 38(10):2364–2374, 2019.
  doi:[10.1109/TMI.2019.2899328](https://doi.org/10.1109/TMI.2019.2899328),
  [PMC6692257](https://pmc.ncbi.nlm.nih.gov/articles/PMC6692257/) (author manuscript).
  The supplementary PDF was not read.
- Author code: <https://github.com/ZhenghanFang/MRF_DL>, commit `2df215f` (5 October 2019).
  The repository has **no license file**, so no code was copied. It was read to settle values
  the paper leaves open; the code here is written from the paper's description.

## Published behavior and what is used here

`SCQ_S` is the paper's variant that "uses SVD (instead of FNN) for feature extraction in the
FE module", with the SVD of the dictionary after McGivney et al.; it was evaluated for D = 8
to 170 features, including D = 10. The author script for it (`scripts/Unet_PCA`) implements
the projection as a frozen 1×1 convolution. There is no learned feature extractor and no
feature-extractor pretraining in this variant.

| Item | Paper / author code | Here |
|---|---|---|
| Input images | NUFFT reconstruction of each undersampled time point (one spiral readout), i.e. aliased | density-compensated NUFFT adjoint of each radial echo (one spoke), explicit MR2 `NonUniformFastFourierOp` |
| Feature extraction | fixed SVD projection of the image series | projection on the ten-coefficient basis common to all DELICS rows |
| Complex input | real and imaginary parts as channels | 20 channels |
| Networks | "One CNN is used for the estimation of one tissue property" | two U-Nets with separate weights |
| U-Net | 3×3 convolutions, 2×2 max pooling, transposed convolutions, skip concatenation, 54×54 receptive field | three pooling steps, one convolution + batch norm + ReLU per resolution, 64/128/256/512 features, linear 3×3 output; receptive field checked to be 54×54 |
| Loss | relative difference, eq. (5); code averages over the tissue mask | `mean_mask(abs(prediction - target) / target)`, per network |
| Optimizer | Adam, learning rate 0.0002, batch size 32, patches of 64×64 | the same; batch = 2 slices × 16 patches (`LOO320-case000.yaml`) |
| Schedule | 400 epochs, constant for 200, then linear decay to zero | 100 epochs (`LOO320-case000.yaml`), constant for first half then linear decay |
| Initialization | Gaussian, mean 0, standard deviation 0.02 | the same; batch-norm weights N(1, 0.02), biases 0 (code) |
| Augmentation | none in the paper; four flip combinations in the code | random left-right and up-down flips per patch |
| Output | linear, unbounded | the same; maps are neither clipped nor projected on the dictionary range |
| M0 | not estimated | not estimated, not returned |

Taken from the author code because the paper does not state them: Adam β1 = 0.5; no bias in
convolutions followed by batch norm; targets scaled by 5000 ms (T1) and 500 ms (T2), here
`output_scales = (5.0, 0.5)` seconds; patches must contain more than 1 % mask voxels; the loss
is averaged over mask voxels; flips.

## Adaptations required by DELICS

1. **Radial instead of spiral, with ramp density compensation.** The paper only says "NUFFT";
   the analytic radial weights of `create_radial_trajectory` are used before the adjoint.
2. **Projection in the subspace.** The adjoint of every echo is projected on the common basis
   (dictionary `dictionary-two.mat`, 360 × 220 grid, first 320 echoes), so that all rows share
   one basis. This equals SVD compression of the aliased image series.
3. **Coil combination.** The paper does not describe how the 32 channels were combined. Here
   Inati sensitivity maps (`mr2.algorithms.csm.inati`, width 11, ten iterations) are estimated
   from the dominant combination of the adjoint coefficient images of the same slice, and the
   coefficient images are combined with their conjugate. This is the calibration rule of the
   DELICS experiment, applied to the adjoint only.
4. **Energy normalization in the subspace.** The paper normalizes the energy of each voxel's
   full signal evolution to one before feature extraction. Here the ten coefficients of each
   voxel are scaled to unit norm, i.e. the energy inside the subspace. The author's own SVD
   script uses no normalization at all. This is a deviation the data do not force; the time
   series energy could be accumulated during gridding if exact agreement is wanted.
5. **Training inputs from coil frames.** Training slices are the cached coil frames of the
   13 training subjects. By default (`use_toeplitz=True`), `DelicsFramePreparation(..., augment=False)`
   computes the DCF-weighted Toeplitz adjoint plus batched cuFINUFFT white noise; setting
   `use_toeplitz=False` uses explicit forward/adjoint NUFFTs. Geometric and bias-field
   augmentation are not applied. The dominant eigenvector in `_features_from_coils` is
   phase-anchored (`dominant * sgn(dominant[..., :1]).conj()`) for batch-independent CSM phase.
6. **Patches.** 16 random 64×64 patches per slice across 2 slices (`32` patches/step) with
   more than 1 % mask voxels, over 100 epochs in `LOO320-case000.yaml`.
7. **Targets and mask.** Targets are the matched DELICS reference maps, limited to the
   dictionary range (0.02–5 s, 0.01–4 s) to keep the relative loss finite. Loss and reporting
   mask are the parameter mask of the experiment (tissue above 10 % of the reference M0 P99).
8. **Checkpoint.** `save_top_k=1, save_last=True` writes the latest epoch and `last.ckpt`.
   Held-out metrics are logged every 5 epochs (`check_val_every_n_epoch: 5`) with cached
   features and select nothing.

Not used: CG or any iterative reconstruction, PINQI networks, EMA, weight decay, learned or
refined sensitivities. Norm gradient clipping (`1.0`) is enabled in `LOO320-case000.yaml`.
`mr2.nn.nets.UNet` is not used because its residual and attention blocks are not the
published network.

## Files

- `fang.py`: `SpatialQuantificationUNet` and `FangModule`, a plain `LightningModule`.
- `train.py`: fit-only `LightningCLI` with `FangModule` and the experiment's
  `SupervisedDataModule`.
- `evaluate.py`: per-fold evaluation.
- `LOO320-case000.yaml`: one fold. For other folds change `train_case_ids`, `val_case_ids`,
  the run name and the two run directories.

No shared source file is changed. The code needs the PINQI MRF package for the data module, datasets, trajectory, dictionary model and
metric functions; `src/pinqi_mrf` of this branch predates them.

## Inputs

- `data.folder`: radial cache `delics_radial_caseNNN.h5` (k-space, mask, reference maps);
  supplies training targets and the held-out k-space.
- `data.frame_folder`: coil-frame cache `caseNNN-t352-c8.h5` for the training subjects.
- `model.reference_dictionary`: `dictionary-two.mat`, used only to compute the basis.

The held-out reference maps are used for metrics only. The held-out subject enters neither
the training set, nor the batch-norm statistics, nor any normalization constant.

## Running

From the repository root on a CUDA node, with the caches staged as in `train.slurm` of the
320-spoke experiment:

```bash
export PYTHONPATH=$PWD/src HDF5_USE_FILE_LOCKING=FALSE
FANG=experiments/delics_comparators/fang

.venv/bin/python -u $FANG/train.py fit -c $FANG/LOO320-case000.yaml \
    --data.folder "$CACHE/delics" --data.frame_folder "$CACHE/frames"

.venv/bin/python -u $FANG/evaluate.py 0 results/fang checkpoints/Fang320-case000/last.ckpt \
    --folder "$CACHE/delics"
```

Training path: coil frames → forward NUFFT → white noise → density compensation → adjoint
NUFFT → basis projection → Inati combination → unit-energy features → flipped random patches
→ two U-Nets → masked relative difference.

Evaluation path: radial k-space of the held-out subject from `DelicsRadialDataset` (noise
seeded per case and slice, RMS 0.008, slices 7–36 by default) → the same adjoint features →
U-Nets on the whole slice.

## Outputs

`evaluate.py` writes to `<root>/caseNNN/`:

- `metrics.csv`: `case, slice, parameter, method, ssim, hfen, mae_ms` with method `fang`.
  The values come from the experiment's `_evaluate_relaxation_time_validation` without
  clipping. The script stops on a non-finite metric.
- `maps.npz`: `slices`, `t1`, `t2`, each map `(n_slices, 256, 256)` in seconds.
- `metadata.json`: checkpoint, epoch, step, noise, training cases and the median inference
  time per slice from k-space to maps (model loading excluded). The script stops if the
  evaluated case is among the training cases.

The CG + dictionary row is not recomputed here; take it from the existing 0.008 evaluation,
which uses the same seeded k-space.

## Checks made, and what was not run

On synthetic data with the default MR2 signal model, because the DELICS caches and the
dictionary are not on this machine: 54×54 receptive field; unit energy and channel layout of
the features; features follow the true coefficient direction of a synthetic multi-coil
object (median correlation 0.97 inside the object); features of a batch equal those of
single slices; patch gathering with flips against explicit slicing; a two-epoch Lightning
fit through the frame-encoding hook with finite losses and held-out metrics; checkpoint
round trip; command-line parsing of the config and instantiation up to data loading.

Not run: any real training, `evaluate.py`, and therefore any metric or H100 timing. The full
256×256, eight-coil frame encoding was not exercised at size; it loops over slices, each
needing 2 560 forward and adjoint transforms per training step.
