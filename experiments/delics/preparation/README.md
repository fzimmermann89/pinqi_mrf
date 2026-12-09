# DELICS reference preparation

These scripts turn the released 3D Deli-CS acquisition into the reference maps,
frame caches and radial validation files used for DELICS training.

1. `make_dictionary.py` simulates the dictionary for the acquired train. The
   scanner repeats the inversion-prepared FISP train, so the stored train follows
   two preparatory trains instead of starting from equilibrium. The released
   T1/T2 grid is refined to half its step sizes (319 × 351 entries; T1 steps of
   10 ms below 3 s and 100 ms above, T2 steps of 1 to 50 ms).
2. `reconstruct.py` reconstructs all 500 frames of one subject. It prewhitens
   the raw data and compresses the coils to 12 virtual coils with ROVir. The ROVir
   region is a 30-plane box ending at the vertex of the GRE calibration, which
   suppresses the neck. The field of view is shifted to start at the vertex, and
   all 86 slabs of 3 mm are solved with a soft rank-10 temporal subspace penalty
   and 15 CG iterations. The 40 brain slabs from 30 mm below the vertex are written.
3. `prepare.py` compresses each slab to eight coils by PCA over all 500 frames,
   matches the Walsh-combined signal to the dictionary, refines the match with
   bilinearly interpolated fingerprints within one grid step (eight positions per
   step along T1 and T2), and normalizes M0 so that its 95th percentile inside
   the head mask is one. The frames are scaled by the same factor and the first
   352 frames are written in two forms: as complex half precision for training,
   and as radial k-space with one golden-angle spoke per frame for validation.

All steps run in this package's environment; install the `delics` extra for
cuFINUFFT. The reconstruction of one subject took 20 minutes of CG
and about an hour in total on eight 80 GB A100 GPUs, with a peak of 1.35 TB CPU
memory. `reconstruct.py` uses all visible GPUs; `--gpus N` limits it to the
first N (or select them with `CUDA_VISIBLE_DEVICES`). The input folder must
contain the release's `training/` and `shared/` directories.

```sh
prep=experiments/delics/preparation
python $prep/make_dictionary.py "$DELICS_RAW/shared/dictionary.mat" "$DELICS_DICTIONARY"
for case in case000 case001 case002 case003 case004 case005 case006 case007 case008 case009; do
    python $prep/reconstruct.py $case --input "$DELICS_RAW" \
        --dictionary "$DELICS_DICTIONARY" --output "$DELICS_RECONSTRUCTIONS"
    python $prep/prepare.py $case --reconstructions "$DELICS_RECONSTRUCTIONS" \
        --dictionary "$DELICS_DICTIONARY" --output "$DELICS_CACHE"
done
```

The scripts do not overwrite existing outputs. Remove the files of an interrupted
subject before running it again.
