"""Indexable datasets for training and evaluation."""

from typing import Any

from nanotorch.tensor import Tensor


class Dataset:
    """Base class for datasets whose subclasses implement indexed access.

    Subclasses used with batching should also implement ``__len__``.
    """

    def __getitem__(self, index: Any) -> Any:
        """Return a sample at the given index."""
        raise NotImplementedError("subclasses must implement __getitem__")


class TensorDataset(Dataset):
    """Read aligned samples from tensors sharing the first dimension.

    Indexing delegates to the underlying tensors, preserving their autograd
    graphs. At least one non-scalar tensor is required.
    """

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors:
            raise ValueError("at least one tensor is required")
        if any(not isinstance(tensor, Tensor) for tensor in tensors):
            raise TypeError("all inputs must be Tensor objects")
        if any(tensor.ndim == 0 for tensor in tensors):
            raise ValueError("tensors must have a sample dimension")
        if any(tensor.shape[0] != tensors[0].shape[0] for tensor in tensors):
            raise ValueError("all tensors must have the same number of samples")
        self.tensors = tensors

    def __len__(self) -> int:
        """Return the number of aligned samples."""
        return self.tensors[0].shape[0]

    def __getitem__(self, index: Any) -> tuple[Tensor, ...]:
        """Return the indexed sample or slice from every tensor."""
        return tuple(tensor[index] for tensor in self.tensors)
