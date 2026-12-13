"""Single-process minibatch loading for indexable datasets."""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from nanotorch.tensor import Tensor


def _collate(samples: list[Any]) -> Any:
    """Stack tensor samples while retaining their computation graphs."""
    first = samples[0]
    if isinstance(first, Tensor):
        if not all(isinstance(item, Tensor) for item in samples):
            raise TypeError("all batch elements must have the same type")
        out = Tensor(np.stack([item.data for item in samples]),
                     requires_grad=any(item.requires_grad for item in samples),
                     _children=tuple(samples), _op="batch_stack")

        def backward() -> None:
            if out.grad is None:
                return
            for index, item in enumerate(samples):
                if item.requires_grad:
                    grad = out.grad[index]
                    item.grad = grad.copy() if item.grad is None else item.grad + grad

        out._backward = backward
        return out
    if isinstance(first, (tuple, list)):
        if any(not isinstance(item, type(first)) or len(item) != len(first) for item in samples):
            raise ValueError("batch sequences must have the same type and length")
        return tuple(_collate(list(column)) for column in zip(*samples))
    if isinstance(first, (int, float, np.number, np.ndarray)):
        return Tensor(np.stack(samples))
    raise TypeError(f"unsupported sample type: {type(first).__name__}")


class DataLoader:
    """Iterate over minibatches from a sized, indexable dataset.

    Seeded shuffling uses a NumPy generator and advances it once per epoch.
    The loader is single-process; custom collation receives a list of samples.
    """

    def __init__(
        self, dataset: Any, batch_size: int = 1, shuffle: bool = False,
        drop_last: bool = False, seed: int | None = None,
        collate_fn: Callable[[list[Any]], Any] | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not isinstance(shuffle, bool) or not isinstance(drop_last, bool):
            raise TypeError("shuffle and drop_last must be bools")
        if collate_fn is not None and not callable(collate_fn):
            raise TypeError("collate_fn must be callable")
        self.dataset, self.batch_size = dataset, batch_size
        self.shuffle, self.drop_last = shuffle, drop_last
        self.collate_fn = collate_fn if collate_fn is not None else _collate
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        """Return the number of batches in an epoch."""
        length = len(self.dataset)
        return length // self.batch_size if self.drop_last else (length + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Any]:
        """Yield batches in sequential or shuffled order."""
        length = len(self.dataset)
        indices = self._rng.permutation(length) if self.shuffle else range(length)
        for start in range(0, length, self.batch_size):
            selected = indices[start:start + self.batch_size]
            if self.drop_last and len(selected) < self.batch_size:
                break
            yield self.collate_fn([self.dataset[int(index)] for index in selected])
