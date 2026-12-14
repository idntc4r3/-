"""Index-based subsets and reproducible dataset splitting."""

from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np

from nanotorch.data.dataset import Dataset


class Subset(Dataset):
    """View selected dataset samples in the order of the given indices.

    Indices are copied at construction. Indexing delegates to the original
    dataset, retaining any autograd graph attached to the returned samples.
    """

    def __init__(self, dataset: Any, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = tuple(indices)

    def __len__(self) -> int:
        """Return the number of selected samples."""
        return len(self.indices)

    def __getitem__(self, index: int) -> Any:
        """Return the sample corresponding to a subset position."""
        return self.dataset[self.indices[index]]


def random_split(dataset: Any, lengths: Sequence[int], seed: int | None = None) -> list[Subset]:
    """Partition an indexable dataset into disjoint subsets of exact lengths.

    A seed makes the NumPy permutation reproducible. The random ordering is
    independent of PyTorch's generator and may therefore differ from it.
    """
    lengths = tuple(lengths)
    if not lengths:
        raise ValueError("at least one split length is required")
    if any(isinstance(length, bool) or not isinstance(length, Integral) for length in lengths):
        raise TypeError("split lengths must be integers")
    if any(length < 0 for length in lengths):
        raise ValueError("split lengths must be non-negative")
    if sum(lengths) != len(dataset):
        raise ValueError("split lengths must sum to the dataset length")
    indices = np.random.default_rng(seed).permutation(len(dataset))
    result = []
    offset = 0
    for length in lengths:
        end = offset + length
        result.append(Subset(dataset, [int(index) for index in indices[offset:end]]))
        offset = end
    return result
