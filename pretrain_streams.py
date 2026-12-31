"""`pretrain.py` with independent data streams per (seed, block).

Same command line, config and training loop as `pretrain.py`; only the dataset class is replaced
by `puzzle_dataset_streams.PuzzleDatasetStreams`. `pretrain.py` is not modified.

    uv run pretrain_streams.py arch=trm seed=1000 ...
"""
import hydra
from omegaconf import DictConfig

import pretrain
from puzzle_dataset_streams import STREAM_SCHEME, PuzzleDatasetStreams

# create_dataloader looks the class up in its module globals.
pretrain.PuzzleDataset = PuzzleDatasetStreams


# Hydra resolves config_path relative to the module that defines the entry function, and "config"
# is not a package, so pretrain.launch cannot be called from here; its undecorated body can.
@hydra.main(config_path="config", config_name="cfg_pretrain", version_base=None)
def launch(hydra_config: DictConfig):
    print(f"[pretrain_streams] data stream scheme: {STREAM_SCHEME}")
    pretrain.launch.__wrapped__(hydra_config)


if __name__ == "__main__":
    launch()
