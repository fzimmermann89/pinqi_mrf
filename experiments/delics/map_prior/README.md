# Map prior experiment

The parameter network takes T1, T2 and complex M0 from the preceding fit, predicts
a residual in four real channels and starts as the identity. The first map
estimate comes from an unregularized lookup on the initial CG reconstruction.
The image network still processes one coefficient image at a time.

The pilot used the case007 fold with the tuning overlay below, leaving case000
out of training and validation. Run from the repository root with the data
paths set as in the [DELICS experiment](../README.md):

```sh
PINQI_ENTRYPOINT=pinqi_mrf.parameter_denoiser sbatch experiments/delics/slurm/train.slurm case007 \
  -c experiments/delics/map_prior/tuning-split.yaml \
  --trainer.max_epochs 1 --trainer.limit_train_batches 4 --trainer.limit_val_batches 1
```

The sweep kept the same split and tested parameter U-Net widths
`[64,128,192,256]` and `[32,64,96,128]` at peak learning rates 0.0003 and 0.0006.
Use the same module entry point when loading the resulting checkpoints.
