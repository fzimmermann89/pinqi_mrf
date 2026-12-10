# Subspace MoDL + dictionary matching

Literature comparator for the 2D, 320-echo DELICS experiment. MoDL reconstructs the ten
complex subspace coefficient images from radial k-space; the ordinary discrete
dictionary matcher of the CG row turns them into maps. Network and training see no
signal model, fit or relaxation map.

This revision defaults to the published 5-layer residual CNN (`denoiser='cnn'`), and also
exposes an optional per-coefficient PINQI image-space U-Net (`denoiser='unet'`, `mr2.nn.nets.UNet`
with `n_features=(48, 64, 96, 128)`, `attention_depths=()`, `cond_dim=0`, no iteration conditioning)
and a `use_toeplitz` flag (default `True`; `False` falls back to explicit NUFFTs).

## Source and provenance

- H. K. Aggarwal, M. P. Mani, M. Jacob, "MoDL: Model-Based Deep Learning Architecture
  for Inverse Problems", IEEE Trans. Med. Imaging 38(2):394-405, 2019,
  [doi:10.1109/TMI.2018.2865356](https://doi.org/10.1109/TMI.2018.2865356). Read in
  full text as arXiv:1712.02862v4 (Fig. 1, Sections III-A to IV-B, Table I).
- Author code: <https://github.com/hkaggarwal/modl> (TensorFlow 1). The repository shows
  no license. It was consulted only through a summary of `README`, `model.py` and
  `trn.py` for values the paper omits; no code was copied or translated.
  `supportingFunctions.py` (data loading and scaling) was not read.
- Implementation: PyTorch and public MR2 operators, with data sets, basis, trajectory
  and matcher from the snapshot `src/pinqi_mrf`.

## Published behavior and what is used here

| Element | Paper (P) / author code (C) | Here |
|---|---|---|
| Recursion | `z_k = D_w(x_k)`, `x_{k+1} = (A^H A + λI)^{-1}(A^H b + λ z_k)` (P Eq. 10b, 11) | same |
| Start | `x_0 = A^H b` enters the first denoiser (P Fig. 1b, 1c; C `dc0 = atb`). The text also says "initialized with `z_0 = 0`", which would skip the first denoiser. | `x_0 = A^H b`, as in figure and code |
| Denoiser | `D_w = I + N_w`; `N_w` has 5 layers of 3x3 convolution without bias, 64 filters, batch normalization in every layer, ReLU in all but the last (P Sec. III-D, Table I; C) | same; with two channels the count is the paper's 113,929 |
| Sharing | one `D_w` and one trainable `λ` in all iterations (P) | same |
| `λ` | unconstrained scalar, initial value 0.05 (C) | strictly positive via `softplus`, initial value 0.05 |
| Iterations | `K = 10` (P) | same |
| CG | at most 10 iterations from zero, stop at squared residual 1e-10 (C) | at most 10 iterations from zero, relative residual 1e-5 |
| Gradient through CG | second CG solve with the same operator (P Eq. 17); C differentiates through the loop | `mr2.operators.ConjugateGradientOp` with implicit backward, i.e. P Eq. 17 |
| Loss | squared error of `x_K` to the target (P Eq. 13); mean over pixels at batch size 1 (C) | mean squared error of complex coefficients |
| Optimizer | Adam (P); default rate 1e-3, gradient values clipped to ±1, batch size 1 (C) | same |
| Two stages | single-iteration model first, its weights initialize the unrolled model (P Sec. III-D); C restores a model named `1K_100E` and sets 50 epochs | `K = 1` for 100 epochs, then `K = 10` for 50 epochs |
| Training noise | Gaussian, standard deviation 0.01 (P Sec. IV-F) | one level, the evaluation RMS 0.008 |

## Adaptations required by DELICS

1. **Encoding.** `A` is sensitivity weighting, expansion of the coefficients in the
   common temporal basis, and a radial NUFFT of each of the 320 echoes. By default
   (`use_toeplitz=True`), training data synthesis uses `DelicsFramePreparation` (per-frame
   Toeplitz normal + batched cuFINUFFT white noise) and the inner normal operator `A^H A`
   inside CG uses MR2's subspace Toeplitz Gram operator (`~2.8e-4` relative error vs explicit
   `E^H E`, ~12x faster). Setting `use_toeplitz=False` switches both to explicit NUFFTs.
   No density compensation or preconditioner is used. Monitoring validation runs periodically
   with cached `A^H b` and CSM.
2. **Operator scale.** The paper's Cartesian `A` has norm at most one. The radial
   encoding is divided by its largest singular value (20 power iterations at setup, one
   constant for all data) so that `λ = 0.05` and the amplitude of `A^H b` have the
   published meaning. In the unnormalized normal equations, the effective weight
   is `encoding_scale * λ`, where `encoding_scale` is the squared encoding norm.
3. **Channels.** The paper stacks real and imaginary part of one image as two channels.
   The ten complex coefficient images are one vector-valued image and enter the CNN as
   20 channels; only the first and last convolution change (134,185 trainable values).
4. **Sensitivity maps.** The paper assumes ESPIRiT maps from central k-space. Here the
   maps come from the undersampled input by the shared estimator of the CG and PINQI
   rows (dominant coefficient combination, Inati). The code repeats that estimator in
   `MoDLModule.estimate_csm`; equality with `BaseModule.estimate_initial_csm` was checked.
5. **Training data.** Cached full-acquisition coil frames of the 13 training subjects.
   Input: Toeplitz frame-normal + batched cuFINUFFT white noise (`use_toeplitz=True`,
   default) or explicit radial NUFFT of the first 320 frames + white noise (`use_toeplitz=False`).
   Target: the same frames projected on the temporal basis and combined by least squares
   with the maps estimated for that input. One set of maps for operator and target gives
   both one phase and intensity gauge; the target inherits errors of the maps.
6. **No sampling-pattern variation.** The paper draws a new mask per slice. The DELICS
   trajectory is fixed.

Not taken from the PINQI experiment: augmentation, noise range, phase or intensity
normalization, Tikhonov start, warm starts, U-Net, mixed precision, compilation, AdamW,
learning-rate schedule, weight average. Data keep the global scale of the caches.

## Ambiguities

- Epochs of the two stages are not in the paper; the values above are read from the
  author code and a directory name in it.
- Weight initialization uses PyTorch defaults; CNN `BatchNorm2d` uses `momentum=0.01` to avoid
  running-statistics jitter across `K=10` shared iterations at batch size 1.
- With ten CG iterations the solve is not converged to the tolerance, so the implicit
  gradient is approximate, as in the paper when CG is truncated.
- `λ` is parameterized through `softplus` (initial 0.05) so the normal system stays positive
  definite; `train/lambda` is logged.

## Inputs

- `data.folder`: radial cache `delics_radial_caseNNN.h5` (k-space derived from coil
  frames, masks, matched reference maps). Evaluation input; in training only the list
  of valid slices is read.
- `data.frame_folder`: frame cache `caseNNN-t352-c8.h5` from
  `experiments/delics/preparation/prepare.py`. Training uses its frames only.
- `model.reference_dictionary`: `dictionary-two.mat`, defining basis and dictionary.

## Execution

```bash
export PYTHONPATH=$PWD/src
MODL=experiments/delics_comparators/modl
# Stage 1: one iteration, 100 epochs
python -u $MODL/train.py fit -c $MODL/LOO320-case000.yaml \
    --model.n_iterations 1 --trainer.max_epochs 100 \
    --trainer.default_root_dir checkpoints/MoDL-K1-case000 \
    --trainer.callbacks.init_args.dirpath checkpoints/MoDL-K1-case000
# Stage 2: ten iterations, 50 epochs, initialized from stage 1 of the same fold
python -u $MODL/train.py fit -c $MODL/LOO320-case000.yaml \
    --model.initial_checkpoint checkpoints/MoDL-K1-case000/last.ckpt
# Held-out evaluation at complex noise RMS 0.008
python -u $MODL/evaluate.py case000 <radial folder> checkpoints/MoDL-case000/last.ckpt <output>/case000
```

Other folds change `train_case_ids`, `val_case_ids` and the checkpoint directories.

Training: `SupervisedDataModule` (frame cache, batch size 1) →
`MoDLModule.on_after_batch_transfer` (Toeplitz + batched cuFINUFFT or explicit NUFFT, noise,
projection) → `MoDLModule.training_step` (sensitivity maps, `SubspaceMoDL`) → squared error.
Monitoring validation runs every `check_val_every_n_epoch` epochs without selecting checkpoints;
`ModelCheckpoint(save_top_k=1, save_last=True, enable_version_counter=False)` writes the latest
epoch and `last.ckpt`. Stage 2 refuses a stage-1 checkpoint with other training cases; resuming
with `--ckpt_path` does not reread it.

Inference: `MoDLModule.reconstruct(kspace)` → coefficient images →
`BaselineReconstruction(...).dictionary_match`, constructed as for the CG row.

`evaluate.py` rejects a case listed among the checkpoint's training cases and nonfinite
MAE or SSIM. An unavailable HFEN is recorded as NaN. It builds an untrained canonical `SupervisedModule` only for the CG
reference (ten Toeplitz CG iterations and matching from the same noisy k-space) and for
the shared mask and metric functions. That module is set up before the loop and takes
no part in the MoDL reconstruction or its timing.

## Outputs

- `metrics.csv`: per slice and parameter, unclipped masked MAE (ms), SSIM and HFEN for
  `modl` and `cg`, by `_evaluate_relaxation_time_validation` as in
  `experiments/delics/evaluation/evaluate.py`.
- `maps.h5`: per slice the metric mask and, per method, complex `m0`, and `t1`, `t2` in
  seconds.
- `metadata.json`: checkpoint, epoch, noise, slices, MoDL seconds per slice.

## Local checks

Run on one shared RTX 4080 with synthetic frames and the default MR2 signal model,
since the DELICS caches and dictionary are not on this machine. No training was run.

- CNN with two channels has 113,929 values including batch-normalization statistics,
  as in Table I.
- Encoding: adjoint test 7e-7; equal to the echo-by-echo NUFFT to 2e-7; scaled Gram
  norm 0.93 with sensitivities.
- Simulated noise RMS 0.0080; sensitivity maps bitwise equal to the shared estimator.
- Finite loss and gradients for `K = 1` and `K = 10`; all-zero k-space stays finite.
- At 256 x 256, 8 coils, batch size 1: data preparation 2.4 s, `K = 10` training step
  14 s with 3.3 GB peak memory, `K = 10` reconstruction and matching 6.6 s.
- Miniature fit (32 x 32): only `last.ckpt` is written, it holds no
  operator buffers, stage 2 loads stage 1 of the same fold and rejects another fold,
  and the checkpoint reloads without the stage-1 file.
- Evaluation parity: basis and dictionary equal to the canonical module, coil adjoint
  equal to `build_coil_rhs` to 2e-7, explicit normal operator equal to the Toeplitz
  operator of the CG reference to 1e-5, and the metric call runs on both outputs.
- CLI parses the config for both stages. `ruff` passes; `mypy` was not available.

## Open points

- **Cost.** At the local 14 s per step, about 360 training slices and 50 epochs give
  roughly 70 GPU hours per fold for stage 2, plus about 4 s per step for 100 epochs in
  stage 1, where the echo-by-echo simulation of the input dominates. Times on an H100
  were not measured.
- **Not exercised:** real frame and radial caches, `dictionary-two.mat`, `evaluate.py`
  end to end, and `SupervisedDataModule` with real files.
- **Scaling.** Images keep the global cache scale and no input normalization is applied,
  as nothing in the sources prescribes one. If training on real data is unstable, a
  fixed scalar from the training subjects would be the smallest change.
- **Author data scaling** in `supportingFunctions.py` remains unread.
