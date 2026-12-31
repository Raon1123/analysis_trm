"""PuzzleDataset with one independent random stream per (seed, block).

`PuzzleDataset._iter_train` seeds the generator of training block ``i`` (one call of the
iterator, i.e. ``epochs_per_iter`` epochs) with ``Philox(seed=config.seed + i)``. The sum is not
unique: seed ``s + d`` at block ``i`` and seed ``s`` at block ``i + d`` get the same generator, so
two runs whose seeds differ by less than the number of blocks train on partly identical batch
sequences, shifted in time.

This subclass changes the generator only. Block ``i`` of seed ``s`` uses
``Philox(SeedSequence([DOMAIN, s, i]))``, which hashes the pair instead of adding it. Shuffling,
sampling (`_sample_batch`), batching, collation and evaluation are those of the parent, and
`puzzle_dataset.py` is not modified. A run with this class therefore draws from the same
distribution as before but does not reproduce the batches of an older run with the same seed.

Not covered: `_sample_batch` orders the examples *inside* one puzzle with the global numpy
generator, which the DataLoader worker seeds from the torch generator. It has no effect when every
puzzle holds one example.
"""
import numpy as np

from puzzle_dataset import PuzzleDataset, _sample_batch

STREAM_SCHEME = "seedseq-v1"
# Separates these streams from any other SeedSequence([seed, block]) use.
DOMAIN = 0x5A7E


def block_bit_generator(seed: int, block: int) -> np.random.Philox:
    """Bit generator of training block `block` (1-based, as in the parent class)."""
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must fit in 32 bits, got {seed}")
    if not 1 <= block < 2**32:
        raise ValueError(f"block must be in [1, 2**32), got {block}")
    # Three single 32-bit words of fixed length, so distinct pairs are distinct entropy.
    return np.random.Philox(np.random.SeedSequence([DOMAIN, seed, block]))


class PuzzleDatasetStreams(PuzzleDataset):
    def _block_rng(self, block: int) -> np.random.Generator:
        return np.random.Generator(block_bit_generator(self.config.seed, block))

    def _iter_train(self):
        # Copy of PuzzleDataset._iter_train; the only change is the line that builds `rng`.
        for set_name, dataset in self._data.items():  # type: ignore
            self._iters += 1

            rng = self._block_rng(self._iters)

            group_order = np.concatenate([rng.permutation(dataset["group_indices"].size - 1) for _i in range(self.config.epochs_per_iter)])
            start_index = 0

            while start_index < group_order.size:
                start_index, batch_indices, batch_puzzle_indices = _sample_batch(
                    rng,
                    group_order=group_order,
                    puzzle_indices=dataset["puzzle_indices"],
                    group_indices=dataset["group_indices"],
                    start_index=start_index,
                    global_batch_size=self.config.global_batch_size,
                )

                global_effective_batch_size = batch_puzzle_indices.size

                # Drop last batch
                if global_effective_batch_size < self.config.global_batch_size:
                    break

                local = slice(self.config.rank * self.local_batch_size, (self.config.rank + 1) * self.local_batch_size)
                batch_indices = batch_indices[local]
                batch_puzzle_indices = batch_puzzle_indices[local]
                batch = self._collate_batch({
                    "inputs": dataset["inputs"][batch_indices],
                    "labels": dataset["labels"][batch_indices],
                    "puzzle_identifiers": dataset["puzzle_identifiers"][batch_puzzle_indices],
                })

                yield set_name, batch, global_effective_batch_size
