# PGD-Net comparator for 320-echo radial DELICS

Unrolled proximal gradient network of Chen, Davies and Golbabaee, "Deep Unrolling for Magnetic
Resonance Fingerprinting", [arXiv:2201.09375](https://arxiv.org/abs/2201.09375) (2022, technical
report), the non-Cartesian extension of their MICCAI 2020 PGD-Net
([arXiv:2006.15271](https://arxiv.org/abs/2006.15271)). It follows §§2–3 of the 2022 paper and changes
only what DELICS requires. It is not an exact reproduction: see "Deviations".

## Published method, as implemented

Eq. 4, for `T = 5` stages starting at `x = 0`:

    g = x + α_t Hᴴ(y − Hx)        gradient step, one learned α_t for each stage
    m = (T1, T2, ρ) = G(g)        encoder shared by all stages
    x = ρ · Bloch(T1, T2)         frozen, pretrained fingerprint decoder

- By default (`use_toeplitz=True`), training data synthesis uses `DelicsFramePreparation`
  (per-frame Toeplitz normal + batched cuFINUFFT white noise) and the unrolled gradient updates
  `Hᴴ(y − H x) = Hᴴ y − (Hᴴ H) x` use MR2's subspace Toeplitz Gram operator (`~9.4e-5` gradient /
  `~3.8e-7` DC relative error vs explicit NUFFT, ~300x faster). Setting `use_toeplitz=False`
  uses explicit forward/adjoint NUFFTs for both. No density compensation, line search or CG is used.
- Eq. 5: `Σ_j β_j MSE(m_j, m_j^(T)) + λ Σ_t MSE(y, H x^(t))`, `β = [1, 0.3, 0.6]` for T1, T2, ρ and
  `λ = 1e-3`. In the default Toeplitz frame-training path (no k-space `y` formed), the constant
  `‖y‖²` term is omitted from the logged `train/data_consistency` and `train/loss` (preserving
  exact DC gradients, offset by a per-batch constant so logged DC can be negative).
- Adam, learning rate `1e-3` for encoder and step sizes alike (step sizes clamped to `[1e-4, 5.0]`),
  batch size 1, 100 epochs in `PGDNET320-case000.yaml` (paper: 500 on 105 slices), norm gradient
  clipping `1.0`, no LR schedule, weight decay or EMA.
- The encoder is first trained alone on back-projected coefficient images (one stage, map loss only).
- The maps of the last stage are the output. There is no dictionary matching.

## Files

| File | Purpose |
|---|---|
| `pgdnet.py` | `BlochDecoder`, `PGDNet` and the Lightning module `PGDNetModule` |
| `train_decoder.py` | Pretrains the fingerprint decoder on simulated fingerprints |
| `train.py` | LightningCLI training entry point |
| `evaluate.py` | Held-out fold evaluation with the metrics of the PINQI evaluation |
| `PGDNET320-case000.yaml` | Fold with case000 held out |

`PGDNetModule` subclasses `pinqi_mrf.supervised.SupervisedModule` of the experiment snapshot
(`experiments/delics`) for the datasets, folds, signal model, sensitivity
estimation, masks and metrics. The other 13 folds only differ in `train_case_ids` and `val_case_ids`.

## Inputs

- `data.folder`: radial cache `delics_radial_caseXXX.h5` (k-space derived from the coil frames,
  masks, reference maps fitted to 500 frames). Used for validation and evaluation.
- `data.frame_folder`: coil-frame cache `caseXXX-t352-c8.h5` of the training subjects.
- `model.acquisition.reference_dictionary`: `dictionary-two.mat`, fingerprints after two preparatory trains.
- `model.decoder_checkpoint`: written by `train_decoder.py`.

Training data are prepared in `on_after_batch_transfer`: by default (`use_toeplitz=True`) via
`DelicsFramePreparation` (PINQI geometric/bias-field augmentation, per-frame Toeplitz normal,
batched cuFINUFFT white noise RMS 0.002 to 0.01); with `use_toeplitz=False`, `simulate_kspace`
encodes the augmented frames with explicit forward NUFFTs. With equal random draws and no noise
both give the same adjoint data (relative difference 1.5e-6) and identical target maps.

## Execution

Run from the repository root with the environment of `train.slurm` of the experiment, that is
`PYTHONPATH=src`, and adapt paths to the node-local cache.

    P=experiments/delics_comparators/pgdnet
    # 1. Decoder, once for all folds, about two minutes on one GPU. Prints its fingerprint error.
    python $P/train_decoder.py $P/PGDNET320-case000.yaml checkpoints/pgdnet-decoder-320.pt
    # 2. Encoder initialization from back-projected coefficient images.
    python $P/train.py fit -c $P/PGDNET320-case000.yaml --run_name PGDNET320-case000-pre \
        --model.n_stages 1 --model.data_consistency_weight 0 --trainer.max_epochs 30
    # 3. Unrolled training.
    python $P/train.py fit -c $P/PGDNET320-case000.yaml --run_name PGDNET320-case000 \
        --model.encoder_checkpoint checkpoints/PGDNET320-case000-pre/last.ckpt
    # 4. Held-out evaluation at noise RMS 0.008.
    python $P/evaluate.py case000 checkpoints/PGDNET320-case000/last.ckpt results/pgdnet/case000 \
        --folder data/delics/radial

Step 2 is also the non-unrolled encoder of the paper's "W/O" column and can be evaluated with
`evaluate.py`. Held-out monitoring validation runs every 10 epochs (`check_val_every_n_epoch: 10`)
with cached validation inputs and selects nothing (`save_top_k=1, save_last=True` writes the latest
epoch and `last.ckpt`). A module checkpoint contains decoder, encoder
and temporal basis and reloads without the files of steps 1 and 2.

Guards: training refuses to start without a decoder file (unless resumed from a module checkpoint),
with a decoder or encoder file of another temporal basis or relaxation range, with an encoder file of
another fold, and with BrainWeb mixing. `evaluate.py` rejects a training subject and nonfinite MAE or SSIM.
An unavailable HFEN is recorded as NaN.

## Outputs

`evaluate.py` writes to its output directory

- `metrics.csv`: columns `case, slice, parameter, method, ssim, hfen, mae_ms` as in the PINQI
  evaluation (unclipped, same mask), with methods `pgdnet` and `cg`,
- `maps.h5`: for each slice `z###` the metric mask and `{pgdnet,cg}_{t1,t2,m0}`, T1 and T2 in seconds,
- `metadata.json`: checkpoint, epoch, noise and mean seconds per slice of PGD-Net alone.

`cg` is the CG + dictionary reconstruction of the PINQI experiment from the same noisy k-space. It
keeps the Toeplitz operator, serves to confirm that the inputs equal those of the other rows and is
excluded from the PGD-Net time. Operator setup is done before timing.

`PGDNetModule.reconstruct(kspace)` returns `(m0, T1, T2)` with shape `(batch, 1, 1, y, x)`; T1 and T2
are normalized log-time coordinates that `parameter_transform.normalized_to_physical` converts to
seconds, as for the other rows.

## Deviations from the paper and choices it leaves open

1. **Scaling of `H` and `y`** (not stated in the paper). `H` is divided by the square root of the norm
   of its coil-free normal operator, estimated once by power iteration, so that `α = 1`, the initial
   value, is the classical step `1/L`. Each scan is divided by the 99th percentile of the voxel
   magnitude of its back-projection `Hᴴy`. This takes the place of the paper's "inputs were normalized
   such that PD ranged in [0, 1]", which cannot use the unknown PD at test time; on a phantom the
   resulting 99th percentile of ρ was 1.06. `λ` acts on k-space in these units.
2. **Start** `x⁰ = 0` and the initial `α` are not stated; `x⁰ = 0` is what the authors' Cartesian code does.
3. **Encoder.** The paper unrolls the published CICA, SCQ and RCA-U-Net encoders and gives no
   architecture details. Here: the U-Net variant (SCQ row) as one `mr2.nn.nets.UNet` without attention,
   features 64, 128, 256, 512 as in the U-Net of SCQ, 20 real input channels (ten complex
   coefficients) and four outputs. Differences from SCQ: MR2 residual blocks with group normalization
   and SiLU, one network for all maps where SCQ uses one U-Net for each map, and no learned
   feature extraction, which the paper also replaces by the PCA subspace.
4. **Complex data.** ρ and the decoder output are complex (two encoder channels for ρ), because DELICS
   coefficient images are complex. The ρ loss compares magnitudes; the phase depends on the
   sensitivity estimate.
5. **Units of the map loss** are not stated. T1 is compared in seconds and T2 in units of 0.1 s
   (`map_scales`), which makes both of order one in brain tissue and lets `β` act on comparable
   quantities; the encoder outputs T1 and T2 in the same units. ρ is compared in the normalized units
   of item 1 over the whole image. T1 and T2 are compared inside the reference mask of the experiment,
   because the reference maps are undefined outside it.
6. **Bounds.** T1 and T2 are clamped to the range of the DELICS dictionary (0.02 to 5 s, 0.01 to 4 s)
   at the decoder input and in the reported maps. The map loss uses the unclamped encoder output.
7. **Decoder.** One hidden layer of 300 ReLU units (`mr2.nn.nets.MLP`), the width of the authors' code;
   the paper only says "pre-trained using EPG simulations". Inputs are the logarithms of T1 and T2
   scaled to [-1, 1], outputs ten complex coefficients of unit RMS norm. It is trained on the
   experiment's interpolated dictionary of the 320 observed echoes, log-uniformly, with Adam, initial
   learning rate `1e-2`, batch 500, 20000 updates and cosine decay. With MR2's `NeuroMRF` model in
   place of the DELICS dictionary the median relative fingerprint error was 0.1 % and the 99th
   percentile 1 %; the DELICS value is printed in step 1.
8. **Sensitivity maps.** The paper's estimation is not stated. The maps are estimated from the
   coilwise subspace back-projection with the function of the experiment, as for the other rows.
9. **Training data.** Augmentation and noise range of the PINQI runs (see "Inputs"); the paper
   mentions neither. References are the experiment's fitted maps instead of LRTV reconstructions.
10. **Length of the encoder initialization** is not stated; 30 epochs are a guess.

`β`, `λ` and `map_scales` are untuned. Any tuning has to use training subjects only, for example
with one training subject moved to `val_case_ids`.

## Provenance and license

The implementation was written from the paper. The authors' repository
<https://github.com/edongdongchen/PGD-Net> has no license; it was read to resolve details the paper
leaves open (decoder width, `x⁰ = 0`) and no code or weights were taken from it. It implements the
2020 masked-FFT demo with two stages, a small residual encoder and an additional loss on `x`, which the
2022 paper drops. The published weights are for another sequence and are not used.

## Blockers and limitations

- **Cost of the explicit NUFFT.** One forward NUFFT of 320 frames and 8 coils at 256 × 256 took 2 to
  3 s and one adjoint 1.5 to 2 s on a shared RTX 4080. A training step applies about 21 of them (data
  simulation, six adjoints and five forwards, and their transposes in the backward pass), an inference
  ten. The published 500 epochs are about 180000 steps for nine subjects. Unless the H100 is far
  faster, this schedule is not affordable for ten folds and `trainer.max_epochs` has to be reduced;
  about 150 epochs equal the paper's number of updates (500 epochs of 105 slices).
- Checked locally only on synthetic data with a different signal model and, because the GPU was shared,
  mostly at matrix size 128. Nothing was trained on DELICS.
- W&B validation figures come from the base module and label the PGD-Net column "PINQI".
- `BaseModule` builds the PINQI networks before they are deleted, which costs a few seconds at start.
