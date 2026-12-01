# Evaluate the 320-spoke DELICS folds

Use the EMA weights from each fold's final `last.ckpt`. The evaluation uses deterministic
complex k-space noise with RMS 0.008. It removes seven inferior and three
superior slices per subject and scores MAE, SSIM and HFEN against the fitted
reference maps, with no T2 cap. It also exports the example maps used in the
slice figure.

Run inference once for each fold index (0 to 9), using checkpoints from your
own training runs:

```sh
python experiments/delics/evaluation/evaluate.py 0 results /path/to/case000/last.ckpt \
  --radial "$DELICS_CACHE/radial" --dictionary "$DELICS_DICTIONARY"
python experiments/delics/evaluation/render.py results
```

The second command combines all ten fold exports, averages slices within
each subject, and writes the boxplots and slice comparison to `results/`.
Evaluation checks the fold against the run's saved `config.yaml`. If it
was archived separately, point to it with `--fold-config`.
Use `--allow-incomplete` only to replay the historical interrupted folds.
For a repeat evaluation, use a fresh results directory. Each subject is
written only after inference finishes.
