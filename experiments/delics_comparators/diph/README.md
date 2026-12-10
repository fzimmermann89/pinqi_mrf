# Unconditional MRF-DiPh (Mode D) for 320-echo radial DELICS

Adaptation of MRF-DiPh to the thesis experiment: 2D 256×256, 320 complex radial echoes after two
preparatory trains, eight compressed coils, ten complex subspace coefficients, ten held-out-subject folds.
This row is the paper's **unconditional ablation (Mode D)**. It is not the conditional base model, which the
paper reports to be better (T1/T2 MAPE 6.75/18.40 % against 11.32/29.78 % for Mode D), and must be labelled
accordingly. It is not an exact reproduction; see [Adaptations](#necessary-adaptations).

## Sources and licence

| Source | Use |
|---|---|
| Mayo, Pirkl, Achim, Menze, Golbabaee: *Physics informed guided diffusion for accelerated multi-parametric MRI reconstruction*, MICCAI 2025, [arXiv:2506.23311v1](https://arxiv.org/abs/2506.23311) | Algorithm 1, Sec. 3.1 implementation details, Sec. 4 ablation D (unconditional prior). |
| Author code [p-mayo/mrf-diph](https://github.com/p-mayo/mrf-diph), commit `66e3e82f0357a25c88fdf748eb68fa5a2e8d1ed2` (17 Sep 2025) | `scripts/mrf_sample_mrfdiph.py`, the two `*_unconditional.sh` scripts, `guided_diffusion/mrf_image_datasets_2d.py`, `mrf_processing/mrf_intensity_inspection.py` were read to resolve details the paper leaves open. |

The repository's only licence file is MIT, "Copyright (c) 2021 OpenAI", inherited from
[openai/guided-diffusion](https://github.com/openai/guided-diffusion). Nothing from it is copied here.
The `guided_diffusion` package (U-Net `MRFModel`, `SpacedDiffusion`, beta schedule, training loss, `update_ema`)
is **imported at run time** from a checkout of that commit. The files under `mrf_processing/` (NUFFT wrapper, CG,
dictionary matching) carry author notices but no separate licence; they are not copied. Their behaviour is
reproduced with public MR2 components (`NonUniformFastFourierOp` forward and adjoint, `algorithms.optimizers.cg`,
`DictionaryMatchOp`). No public checkpoint is assumed: the README of the author repository names weight files that
are not in the tree, and they would be for five coefficients of another sequence anyway.

## What is kept from the method

Per reverse step `k = K … 1`, with `ᾱ_k` from the respaced linear schedule, `σ_k² = (1−ᾱ_k)/ᾱ_k`,
`μ_k = λ/σ_k²`, `γ_k = τ μ_k` (`reconstruct` in [model.py](model.py)):

1. `x̃ = (x_k − √(1−ᾱ_k) ε_θ(x_k, t_k)) / √ᾱ_k`, unclipped, from the EMA weights.
2. `x̂ = prox` of the k-space term around `(μ_k x̃ + γ_k z − v)/(μ_k+γ_k)`, solved as in the released code,
   `(AᴴWA + μ_k + γ_k) x̂ = AᴴWy + μ_k x̃ + γ_k z − v` with density weights `W`, at most 5 CG iterations,
   relative tolerance 1e-5, started from zero in the first step and from the previous `x̂` afterwards.
3. `z, q = DICT-MATCH(x̂ + v/γ_k)`: the Euclidean projection onto the scaled discrete dictionary.
4. `v ← v + γ_k (x̂ − z)`.
5. `ε̂ = (x_k − √ᾱ_k z)/√(1−ᾱ_k)`, `x_{k−1} = √ᾱ_{k−1} z + √(1−ᾱ_{k−1}) (√ξ ε + √(1−ξ) ε̂)`; no noise after the last step.

Output: `q` of the last projection. Defaults are the published `K = 30`, `λ = 1e-4`, `τ = 0.01`, `ξ = 1`.
One ADMM pass per diffusion step, `x_K ~ N(0, I)`, `z_K = v_K = 0`.

Prior training follows Sec. 3.1 and the released script: 1000 steps, linear betas 1e-4 to 0.02, noise prediction
with learned variance (`learn_sigma`, MSE plus variational-bound term), uniform timestep sampling, AdamW without
weight decay, learning rate 1e-4, batch 32, EMA 0.9999, random horizontal and vertical flips, 100k iterations.
The U-Net has six levels with channels 128, 128, 256, 256, 512, 512, two residual blocks each, residual
up/downsampling, scale-shift normalization and four-head attention at the three coarsest levels.

## Published behaviour that is kept

- **Encoding.** `mrf_processing/utils_acquisition2d.py` transforms every coefficient image to all k-space samples
  with an explicit NUFFT, applies the temporal basis in k-space, and multiplies the data by the density compensation
  inside the adjoint. `RadialSubspaceEncoding` in [model.py](model.py) implements the same weighted adjoint and, by
  default (`use_toeplitz=True`), accelerates the CG normal products `Aᴴ W A u` via MR2's DCF-weighted subspace Toeplitz
  Gram (`~2.8e-4` relative error vs explicit NUFFT); set `use_toeplitz=False` for explicit NUFFTs inside CG.
- **Training targets.** The paper estimates reference coefficient images from reference maps with the Bloch model;
  the released `get_tsmis_reference_from_qmaps` builds them as dictionary signal times complex proton density.
  [prepare.py](prepare.py) does the same: dictionary signal of the reference T1 and T2 times a complex density.
- **Prior, schedule, loop, parameters:** as listed above.

## Necessary adaptations

- **Radial density compensation.** The authors load a precomputed density compensation for their spiral. DELICS
  uses the analytical ramp of the shared radial trajectory, normalized to unit mean along the readout
  (`create_radial_trajectory`).
- **Units of λ.** With MR2's orthonormal NUFFT and this weighting, the largest eigenvalue of `SᴴAᴴWAS` was 0.052
  in the synthetic check, against 1.02 for the unweighted operator. The norm of the authors' operator is not
  documented, so the published `λ = 1e-4` and `τ = 0.01` are starting values only. Both must be selected per fold
  on training subjects with `evaluate.py --tuning` and are recorded in `metadata.json`. Nonpositive `λ` or `τ` are
  rejected, since `v/γ` is undefined; the paper's variants without Bloch projection are not implemented.
- **Sensitivity maps.** The released demo is single-coil; the paper names coil sensitivities as part of `A` without
  stating their estimation. The eight-coil DELICS data need them, so the estimator shared by all comparators
  (`estimate_initial_csm` on the unweighted adjoint of the measured data) is used.
- **Complex proton density of the targets.** The stored reference M0 was fitted to frames combined with other
  sensitivity maps and so carries another smooth phase. For each training slice the density is therefore refitted,
  per voxel by least squares, to the reference coil frames projected onto the basis and combined with the
  sensitivities that the inference path estimates from the noise-free radial samples of these frames. T1 and T2
  are the reference maps unchanged; voxels without finite reference times are zero. Signals come from the
  interpolated sequence dictionary on the common basis.
- **Ten coefficients on 256×256.** The network has 20 input and 40 output channels (paper Mode D: 10 and 20). The
  authors crop 230×230 images to 224×224 for the network and zero-pad its output; 256 is divisible by 32, so the
  crop and the hard-coded 5/224/230 shapes are dropped. Attention stays at downsampling factors 8, 16 and 32, now
  on 32×32, 16×16 and 8×8 features (paper: 28, 14, 7).
- **Intensity normalization.** The authors divide by a hand-set constant equal to the 95th percentile of all
  absolute real and imaginary entries of their reference images. The same statistic is computed per fold from the
  13 training subjects, stored in the checkpoint, and applied to the prior samples and the measured data.
- **Bloch projection.** `DICT-MATCH` is the exhaustive `DictionaryMatchOp` over the shared 360×220 dictionary, and
  `z` is the matched atom times its least-squares complex scale. The authors' matcher is likewise exhaustive.
- **Precision.** The authors convert the U-Net to float16 with the OpenAI mixed-precision trainer. Here training
  is single precision: the attention blocks of `guided_diffusion` recompute their forward pass in a custom
  checkpoint during backpropagation, outside Lightning's autocast, so `16-mixed` fails. Sampling uses float16
  autocast for the denoiser (`half_precision`); CG and matching are single precision.
- **Lightning in place of the OpenAI training loop**; no micro-batching, MPI or validation loop.
- **Fold safeguards** without counterpart in the paper: the temporal basis is stored with the targets and compared
  with the model's before training; evaluation refuses training subjects (and, with `--tuning`, held-out ones) and
  rejects nonfinite MAE or SSIM. An unavailable HFEN is recorded as NaN.

Nothing of PINQI enters the comparator: no operator-norm scaling, phase normalization, learned
component or frame augmentation (`use_toeplitz=True` only accelerates CG normal products during sampling).
The inherited `SupervisedModule`/`DelicsFramePreparation` path is not used.

## Ambiguities resolved from the author code

- Eq. 10 restarts from `x̂`, Algorithm 1 line 10 from `z`. The code uses `z` when matching is enabled; so does this.
- Eq. 5 has `f = ‖y − Ax‖²` without ½, while eq. 11 has `μ/2` and `γ/2`. The code solves
  `(AᴴWA + ρ) x = AᴴWy + ρ u`, `ρ = μ+γ`, with the density weights inside its adjoint; that system is used.
- The paper names Adam and 100k iterations. The script uses AdamW with zero weight decay and a learning rate
  decaying linearly to zero at 150k steps, and samples from the 100k checkpoint. Both are reproduced
  (`lr_anneal_steps: 150000`, `max_steps: 100000`).
- The sampling script's λ is 1e-4 for the unconditional and 0.1 for the conditional model; the paper states 1e-4.
- The denoised estimate is taken from `p_sample(...)['pred_xstart']` with `clip_denoised=False`; calling
  `p_mean_variance` gives the same tensor without drawing an unused sample.
- "`γ ∈ [0.01, 0.1]`" in the ablation text is read as the range of `τ`.

## Required inputs

- Canonical snapshot source on `PYTHONPATH` (`pinqi_mrf` with `BaseModule`, `DelicsRadialDataset`), the author
  checkout, and this folder's parent.
- Frame cache `<frames>/<case>-t352-c8.h5` from `experiments/delics/preparation/prepare.py` for all 14 subjects; its
  `frames`, `t1` and `t2` are read.
- Radial cache `<radial>/delics_radial_<case>.h5` (k-space, masks, reference maps) for evaluation.
- `dictionary-two.mat` as in the PINQI fold configurations.

## Execution path

```bash
git clone https://github.com/p-mayo/mrf-diph "$AUTHOR" && git -C "$AUTHOR" checkout 66e3e82f0357a25c88fdf748eb68fa5a2e8d1ed2
export PYTHONPATH=$PINQI/src:$REPO/experiments/delics_comparators:$AUTHOR
cd $REPO/experiments/delics_comparators/diph

# 1. Once for all folds: synthesized reference coefficient images of every subject. No network is built.
python -m diph.prepare --config LOO320-case000.yaml --frame-folder $FRAMES --output $TARGETS \
    --case-ids case000 case001 case002 case003 case004 case005 case006 case007 case008 case009 case100 case101 case200 case201

# 2. Per fold: train the prior on 13 subjects. Other folds override the two case lists and output folders.
python -m diph.train fit -c LOO320-case000.yaml --data.folder $TARGETS --trainer.default_root_dir runs/DIPH320-case000
CKPT=runs/DIPH320-case000/lightning_logs/version_0/checkpoints/last.ckpt

# 3. Per fold: choose lmbda and tau on a training subject. Held-out subjects are refused.
python -m diph.evaluate case001 $CKPT $RADIAL tuning/case000-l1e-4 --tuning --lmbda 1e-4 --tau 0.01

# 4. Per fold: held-out evaluation at noise RMS 0.008 on slices 7 to 36.
python -m diph.evaluate case000 $CKPT $RADIAL results/case000 --lmbda <chosen> --tau <chosen>
```

`diph.train` is a plain `LightningCLI` over `DiphModule` and `DiphDataModule`; the YAML has the native
`data`/`model`/`trainer` layout of the PINQI folds. The final checkpoint is used; nothing is selected on the
held-out subject. The `--tuning` subject is part of the prior's training set, so tuned values are optimistic for
the prior weight; holding a training subject out of the prior for tuning would need an extra training run.

## Outputs

- `metrics.csv`: columns `case, slice, parameter, method, ssim, hfen, mae_ms` exactly as the canonical
  `uncapped/evaluate.py`, with methods `diph` and `cg`. Metrics come from
  `BaseModule._evaluate_relaxation_time_validation` and `_parameter_mask` (unclipped, T2 uncapped). The `cg` rows
  are the canonical Toeplitz CG control, computed separately from the comparator; they must reproduce the CG rows
  of the PINQI evaluation at the same noise and only verify matched inputs.
- `maps.npz`: `m0` (complex, signal units), `t1`, `t2` (seconds), metric `mask`, `slice_index`.
- `metadata.json`: checkpoint, step, training subjects, sampling parameters, normalization, seed, device and mean
  seconds per slice. The time covers sensitivity estimation and all sampling steps with explicit NUFFTs; it
  excludes operator setup and the CG control.

## Checks run

Local only, on synthetic frames (analytic maps, eight analytic coils) with the MR2 `NeuroMRF` fallback dictionary,
a 60×40 grid and a 32-channel network, on a 16 GB GPU:

- adjoint dot test of the explicit encoding: relative error 4e-11; explicit unweighted `AᴴA` against the canonical
  Toeplitz Gram: relative difference 1.5e-5, so both describe the same acquisition;
- preparation without diffusion network; synthesized targets against the generating signal: 6 % magnitude error
  inside the object (estimated against true sensitivities), zero where reference T1 is not finite, 1 % residual
  when re-matched on the coarse check grid;
- three optimizer steps; basis mismatch, `lmbda = 0` and `tau < 0` rejected; checkpoint reload with all 1145
  tensors equal and no Toeplitz state;
- `evaluate.py` end to end on a synthetic radial file: both split guards, finite metrics and maps, CG control
  outside the timing (four sampling steps, 2.5 s per slice with the small network).

## Remaining blockers and limitations

- Nothing was trained beyond three steps, and no DELICS file or `dictionary-two.mat` was read. The published
  138 M-parameter network was instantiated and run forward once, in the first revision.
- `λ` and `τ` are untuned for this operator. The `--tuning` subject is part of the prior's training set, so the
  selection is optimistic for the prior weight; holding a training subject out of the prior would need a further
  training run per fold.
- The norm of the authors' weighted operator could not be determined (`torchkbnufft` and their trajectory file were
  not run), so the published `λ` cannot be transferred by rescaling.
- Single-precision training of the full network at batch 32 is expected to be the dominant cost; memory on one
  H100 was not measured. `trainer.accumulate_grad_batches` with a smaller `data.batch_size` is the fallback.
- Sampling is stochastic for `ξ > 0`; evaluation seeds the generator per slice and reports one sample.
- Evaluation runs with batch size one, as the canonical script does.
