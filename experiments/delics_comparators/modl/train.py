"""Train subspace MoDL on the frame cache and folds of the supervised DELICS experiment."""

from pinqi_mrf.cli import configure_runtime  # isort: skip

from lightning.pytorch.cli import LightningCLI
from subspace_modl import MoDLModule

from pinqi_mrf.supervised import SupervisedDataModule


def main() -> None:
    """Run the Lightning CLI; the configuration sets optimizer-independent trainer options."""
    configure_runtime()
    LightningCLI(MoDLModule, SupervisedDataModule, seed_everything_default=42, save_config_kwargs={'overwrite': True})


if __name__ == '__main__':
    main()
