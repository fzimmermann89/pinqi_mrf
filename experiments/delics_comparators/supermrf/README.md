# SuperMRF comparator for 320-spoke radial DELICS

Feedforward comparator for the PINQI MRF thesis study: a ten-layer convolutional network maps three coefficient
images of the density-compensated radial adjoint to T1, T2 and M0, trained with the three SuperMRF losses.

## Provenance

- Method: H. Li, B. L. Eck, M. Yang, J. Kim, R. Liu, P. Huang, D. Liang, X. Li, L. Ying. "SuperMRF: deep robust
  reconstruction for highly accelerated magnetic resonance fingerprinting." Quant Imaging Med Surg 15(4):3480-3500,
  2025. [doi:10.21037/qims-23-1819](https://doi.org/10.21037/qims-23-1819),
  [PMC11994576](https://pmc.ncbi.nlm.nih.gov/articles/PMC11994576/).
- The article is CC BY-NC-ND 4.0. Nothing from it is reproduced here. Method text, equations 2-5 and Figure 1 were
  read from the open-access full text on 2026-11-30.
- The paper names no code repository and none was found. The authors used MATLAB Caffe. This directory is an
  independent reimplementation from the description; no third-party code was copied.
- From the PINQI MRF package it uses the data module, the DELICS signal model and temporal basis,
  the radial trajectory, the coil sensitivity estimate and the validation metrics. It does not use the Toeplitz
  operators, the frame preparation, the PINQI networks, input normalizations, EMA or the CG baseline. No shared
  source file is changed.

## What the paper defines

| Item | Published |
|---|---|
| Network | "10-layer encoder-decoder shaped network with skip connections". Figure 1: five CONV+ReLU blocks `n256k3s1p1`, four DECONV+ReLU blocks `n256k3s1p'1`, one DECONV `n3k3s1p'1`; skips from the outputs of blocks 1-4 to blocks 9, 8, 7, 6 |
| Input | Three SVD coefficient images of the zero-filled inverse FFT of undersampled Cartesian frames (about 95% of the dictionary energy) |
| Output | T1, T2 and M0, each divided by its maximum |
| Loss | `L = Loss1 + λ2 Loss2 + λ3 Loss3`, all L2. Loss1: maps against reference maps. Loss2: `U B(F(x))` against `U B(y)`. Loss3: `U S B(F(x))` against `U S B(y)`, where `S` places patches in the image, applies the k-space mask and returns to the image |
| `B` | Bloch model, replaced during training by the nearest dictionary entry |
| Weights | `λ` "should be selected to ensure that all three losses are of comparable scale"; `λ3 ≈ 1/5500`, the number of patches per image, because Loss3 is evaluated on the whole image; `λ2` is not given |
| Patches | 21 × 21, stride 1, about 200,000 from four subjects |
| Optimizer | Adam, momentum 0.9, decay 1e-4, learning rate 1e-4 for 80 epochs and 2e-5 for 20 more |
| Data | Noise-free single-coil simulation from reference maps, no augmentation; noise was added for testing only |

## Implementation

`supermrf.py` holds the network (`SuperMRFNet`) and the Lightning module (`SuperMRFModule`).

**Encoding.** `A` is the public MR2 `NonUniformFastFourierOp` with one golden-angle spoke per frame, applied
explicitly in both directions. `W` is a ramp density compensation whose centre sample has a quarter of the weight
of its neighbours. `g` is the gain of the frame-averaged `A^H W A` on a broad Gaussian, computed once, so that the
adjoint reproduces smooth images with unit gain, as a zero-filled inverse FFT does.

**Input.** `x = C^H U3^H A^H W y / (g μ)`: adjoint NUFFT per frame, projection onto the first three vectors of the
common temporal basis, coil combination with the shared sensitivity estimate (`estimate_initial_csm`, applied to
the same adjoint), and division by the M0 scale `μ`. Six real channels. No CG, no phase or per-slice amplitude
normalization.

**Output.** Four linear channels: `T1/τ1`, `T2/τ2`, `Re M0/μ`, `Im M0/μ`. The scales `τ1, τ2, μ` are the 99th
percentiles of the reference T1, T2 and |M0| over the tissue voxels of the training subjects, computed at
`on_fit_start` and stored in the checkpoint. At inference T1 and T2 are clamped to `relaxation_bounds`.

**Signal model.** `B(q) = M0 · d(T1, T2)` is the bilinear interpolant of the shared `SubspaceLookup` table of the
DELICS dictionary, in normalized log-time coordinates. It returns the ten-coefficient representation of the
fingerprint and is sampled with `grid_sample`, which equals `SubspaceLookup` to 1e-7. The table is read from the
restored signal model at first use.

**Losses.**

```
Loss1 = mean_Ω (ΔT1/τ1)² + mean_Ω (ΔT2/τ2)² + mean |ΔM0/μ|²
Loss2 = mean Σ_k≤3 |U3^H B(q) − U3^H B(q*)|²
Loss3 = mean Σ_k≤3 |U3^H S B(q) − U3^H S B(q*)|²,   S = g^-1 C^H A^H W A C
L     = Loss1 + λ2 Loss2 + λ3 Loss3,   λ2 = λ3 = 1
```

`Ω` is the reference tissue mask (`_parameter_mask`); an empty mask gives zero for the two relaxation terms. The
other means run over all voxels of the slices, with the reference M0 set to zero outside the supplied mask.
Signals are in units of `μ`. `S` applies the density-weighted subspace normal operator
`g⁻¹ Cᴴ (Uᴴ Aᴴ W A U) C` via the algebraically equivalent MR2 DCF-weighted subspace Toeplitz
Gram operator (`~4.6e-4` relative error vs explicit 320-frame NUFFT, ~230x faster) and returns
three coefficients. Loss3 therefore lives in the domain of the network input and never touches noisy k-space.

**Training data.** `SupervisedDataModule` supplies the cached coil frames and matched reference maps of the
13 training subjects. By default (`use_toeplitz=True`), `on_after_batch_transfer` uses
`DelicsFramePreparation(..., augment=False)` (DCF-weighted per-frame Toeplitz + batched cuFINUFFT white noise);
set `use_toeplitz=False` for explicit forward NUFFT encoding. Geometric and bias-field augmentation are not applied.

**Optimization.** Adam, learning rate 1e-4, weight decay 1e-4, norm gradient clipping 1.0, 100 epochs with one step
to 2e-5 after epoch 80. No EMA. Latest epoch and `last.ckpt` are kept (validation every 5 epochs is monitoring-only).

## Necessary adaptations

| Published | Here | Reason |
|---|---|---|
| Cartesian mask and zero-filled inverse FFT | Explicit radial NUFFT, density-compensated adjoint, gain `g` | DELICS encoding; keeps a unit-gain adjoint input |
| Single-coil simulation | Coil combination with estimated sensitivities, in the input and in `S` | Multicoil DELICS data |
| Real T1, T2, M0 outputs | Complex M0, two channels | Complex coefficient images |
| No phase handling | Reference M0 rotated by one smooth unit phase per slice (11 × 11 box filter of `Σ_k x_k conj(U3^H B(q*))_k`) | The reference M0 phase belongs to other sensitivities. Only the phase gauge of the target changes; T1, T2 and \|M0\| are untouched. Training only |
| Nearest dictionary entry for `B` | Bilinear interpolation | The paper does not state how gradients pass the rounding |
| 21 × 21 patches for Loss1 and Loss2 | Full slices for all losses | The network has a 21 × 21 receptive field, so each voxel is the centre of one published patch; the radial operator is not local. Zero padding at patch borders is not reproduced |
| Unmasked pixel losses | T1 and T2 terms inside the reference mask | Reference relaxation times are undefined outside tissue |
| Noise-free simulation from maps | Coil frames encoded with noise RMS 0.002-0.01 (`frame_noise`) | Inputs must derive from coil frames; evaluation data are noisy. `frame_noise: [0, 0]` gives noise-free training |

## Choices where the paper is underspecified or was deliberately not followed

- `λ2 = λ3 = 1`. The published `λ3` only offsets a patch sum against an image sum; here all terms are means. `λ2`
  is not given.
- Maps are divided by the 99th percentile instead of the maximum of the training references. With the maximum,
  CSF sets the T2 scale and brain tissue T2 gets almost no weight in Loss1. The rule is fixed in advance and uses
  training subjects only.
- Losses are squared L2, as in Caffe's Euclidean loss; the paper does not say whether they are squared.
- Skip connections are additions before the ReLU. "Residual learning" is read as these skips.
- Figure 1 draws Loss3 against the simulated undersampled input, equation 5 against `S B(y)`. Equation 5 is
  implemented.
- Batch size (four slices), weight initialization (PyTorch default) and input normalization (`μ`) are not given.
- The centre weight of the density compensation differs from the shared analytic DCF, which weights the centre
  like its neighbours and adds an offset to the adjoint image.

## Use

Requires the PINQI MRF package on `PYTHONPATH`, as in the PINQI jobs, the radial cache, the
frame cache and the DELICS dictionary named in the config.

```bash
cd ~/code/pinqi_mrf
export PYTHONPATH="$PWD/src"
D=experiments/delics_comparators/supermrf

.venv/bin/python $D/train.py fit -c $D/LOO320-case000.yaml \
    --data.folder "$CACHE/delics" --data.frame_folder "$CACHE/frames" \
    --run_name SuperMRF-LOO320-case000

.venv/bin/python $D/evaluate.py case000 "$CACHE/delics" \
    checkpoints/SuperMRF-LOO320-case000/last.ckpt results/supermrf/case000
```

Other folds change `train_case_ids`, `val_case_ids` and the case argument.

`evaluate.py` uses `DelicsRadialDataset` with the fixed per-slice noise draw at RMS 0.008, slices 7-36, k-space
derived from coil frames, and the unclipped `_evaluate_relaxation_time_validation` with `_parameter_mask`. It
refuses a case that is among the training cases stored in the checkpoint and stops on a non-finite score. It runs
SuperMRF only and writes

- `metrics.csv`: MAE (ms), SSIM and HFEN per slice for T1 and T2;
- `maps.h5`: per slice `t1` and `t2` in seconds, complex `m0`, and the metric `mask`;
- `metadata.json`: checkpoint, training cases, epoch, spokes, noise and seconds per slice (adjoint, sensitivity
  estimate and network; operator setup and the first slice excluded).

The held-out case in `val_case_ids` is logged during training for monitoring. It selects nothing.

## Local checks

Synthetic data and the MR2 default signal model; no DELICS data and no experiment.

- Ten layers, 4.74 M parameters, 21 × 21 receptive field.
- Adjoint input against the clean first three coefficients of a smooth phantom: gain 1.00 to 1.01, relative
  residual 0.06 (64 and 200 spokes at 64 × 64; 320 spokes at 256 × 256).
- `synthesize` against `SubspaceLookup`: relative error 1e-7, also after restoring a checkpoint with a modified
  lookup table.
- Loss with the true maps and a reference M0 rotated by a smooth phase: 1.5e-5 to 2.4e-5.
- Each loss term gives finite gradients on all four output channels; an empty mask gives a finite loss.
- Frame path: explicit encoding returns the expected k-space shape and noise RMS.
- `train.py fit` and `evaluate.py` run end to end on synthetic radial files on CPU; evaluating a training case is
  refused.
- One training step for one 256 × 256 slice with 320 frames and eight coils on a shared RTX 4080: 5.7 GiB and
  about 22 s, measured with one more operator application than the committed code.

## Limitations and blockers

- Not trained or evaluated on DELICS; the frame cache and dictionary are not on this machine.
- Cost with `use_toeplitz=False`: explicit forward/adjoint NUFFTs over 2,560 frame-coil images three times per slice
  took ~19 s/slice on RTX 4080. With the default `use_toeplitz=True`, `sample()` and batch prep are ~16–230x faster.
- The rank-three choice is not verified on the DELICS dictionary. In the synthetic check the first three of ten
  coefficients hold 99.0% to 99.8% of the clean signal energy.
- The radial cache is not checked against a canonical CG reconstruction here; that parity check belongs to a
  separate control.
- The reference phase rotation is approximate; its residual acts as a small M0 phase error in the targets.
- The base class builds PINQI networks before they are dropped, and unused PINQI hyperparameters remain in the
  checkpoint.
- In this checkout `ruff` reports import order (I001) because `src/pinqi_mrf` predates `supervised.py`, and
  `mypy` reports one indexing error in `evaluate.py` from the snapshot's dataset typing.
