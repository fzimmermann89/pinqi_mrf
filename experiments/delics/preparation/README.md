# Prepare DELICS references and training inputs

The reference reconstruction uses all 500 frames of the released 3D Deli-CS
acquisition. It prewhitens the raw channels, uses the corrected complex ROVir
compression, and reconstructs 3 mm slabs with a rank-10 subspace and 15 CG
iterations. The fitted maps are references for the accelerated experiment.

1. In the reference reconstruction environment (MRpro source revision
   `4d201903d841de70dddc9d55595c9f4c0cf5ddff`), generate the corrected MAT
   file from the released dictionary. The script retains the third train
   after two preparatory trains. The exact MRpro checkout is archived on HPC at
   `~/code/delics/mrpro`; use that source checkout in the MRpro environment.
2. Run the full 3D reconstruction for each subject. The raw input folder
   must contain the release's `training/` and `shared/` directories.
3. In the PINQI MRF environment, fit the 500-frame reference maps and
   prepare each subject's frame and radial HDF5 caches.

From the repository root, for one subject:

```sh
prep=experiments/delics/preparation
mkdir -p "$DELICS_REFERENCES" "$(dirname "$DELICS_DICTIONARY")"
"$MRPRO_PYTHON" "$prep/make_dictionary.py" "$RELEASED_DICTIONARY" "$DELICS_DICTIONARY"
"$MRPRO_PYTHON" "$prep/reconstruct_slab3.py" case000 --input_path "$DELICS_RAW" \
    --output_path "$DELICS_REFERENCES" --dictionary "$DELICS_DICTIONARY"
python "$prep/fit_maps.py" "$DELICS_REFERENCES/reconstructions_rovir_case000.h5" \
    "$DELICS_DICTIONARY" "$DELICS_REFERENCES/reference_maps_case000.h5"
python "$prep/prepare_cache.py" case000 --source "$DELICS_REFERENCES" --output "$DELICS_CACHE"
```

Generate the dictionary once, then repeat the subject steps for case000–case009.
The fitter stores complex M0 and a per-slab normalization factor. Cache preparation
applies that same factor to the coil images, compresses 12 virtual coils to eight
using the full train, and keeps the first 352 frames in the shared cache format.
The training configuration reads 320 of those frames. Training frames are stored
as complex half precision with LZF compression; the reference maps are copied
without refitting. Each subject has both a radial and a frame file so that it can
be held out in any fold.

New cache pairs record the fitted reference file's SHA-256 digest. If you refit
the maps or need to regenerate caches made before this digest was recorded, use a
fresh cache directory.

To build new caches, the reconstruction and fitted reference must share a
`reconstruction_id`. Reconstruct and refit older inputs that do not record one.
Training checks the selected dictionary against the recorded digest when present.

If a job is killed between publishing the two cache files, check the affected
subject's paths under `radial/` and `frames/`. If exactly one file exists, move
it to a separate directory and rerun that subject. Leave completed pairs for
other subjects in place.
