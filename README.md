# PINQI MRF

PINQI for magnetic resonance fingerprinting experiments.

[BrainWeb saturation-recovery comparison](docs/saturation_recovery.md): CG, MoDL and PINQI with dictionary or L-BFGS fitting.

The [DELICS experiment](experiments/delics/README.md) contains the 320-spoke
recipe, leave-one-subject-out splits and Slurm commands.

The overlays in `configs/ablations/` each change one model setting. Pass one
overlay after the base training config so that the data and training settings
stay the same:

```sh
python -m pinqi_mrf.cli finetune -c base.yaml -c configs/ablations/no-signal-feedback.yaml
```

| Overlay | Change |
| --- | --- |
| `no-image-net.yaml` | Remove the learned image regularizer. |
| `no-parameter-net.yaml` | Fit the parameters without a learned parameter prior. |
| `no-dictionary-match.yaml` | Predict the parameter maps directly with the parameter network. Bilinear sampling of the fingerprint dictionary supplies signal feedback. |
| `no-signal-feedback.yaml` | Send no fitted signal back to later image updates. Training still supervises the intermediate maps. |
| `untied-parameter-net.yaml` | Give each iteration its own parameter network. The image network remains shared. |

Use the same code revision for the reference run and every ablation. Train the
untied variant from scratch: a checkpoint from the shared model contains no
weights for the extra networks.
