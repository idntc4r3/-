"""Dataset subset and random splitting behavior."""

import numpy as np
import pytest
import torch

from nanotorch import Tensor
from nanotorch.data import DataLoader, TensorDataset


def test_subset_matches_torch_and_keeps_gradient():
    import nanotorch.data as data
    assert hasattr(data, "Subset")
    values = np.arange(10, dtype=float).reshape(5, 2)
    x = Tensor(values.copy(), True)
    tx = torch.tensor(values, requires_grad=True)
    sub = data.Subset(TensorDataset(x), [3, 1, 3])
    ref = torch.utils.data.Subset(torch.utils.data.TensorDataset(tx), [3, 1, 3])
    assert len(sub) == len(ref) == 3
    for i in [0, -1, 1]:
        sample, = sub[i]
        expected, = ref[i]
        np.testing.assert_array_equal(sample.data, expected.detach().numpy())
        sample.sum().backward()
        expected.sum().backward()
    np.testing.assert_array_equal(x.grad, tx.grad.numpy())


def test_random_split_reproducibility_disjointness_and_batching():
    import nanotorch.data as data
    assert hasattr(data, "random_split")
    dataset = TensorDataset(Tensor(np.arange(20)))
    first = data.random_split(dataset, [12, 5, 3], seed=9)
    second = data.random_split(dataset, [12, 5, 3], seed=9)
    assert [len(part) for part in first] == [12, 5, 3]
    all_samples = []
    for left, right in zip(first, second):
        a = np.concatenate([batch[0].data for batch in DataLoader(left, batch_size=4)])
        b = np.concatenate([batch[0].data for batch in DataLoader(right, batch_size=4)])
        np.testing.assert_array_equal(a, b)
        all_samples.extend(a)
    np.testing.assert_array_equal(np.sort(all_samples), np.arange(20))


def test_empty_splits_and_snapshot_indices():
    from nanotorch.data import Subset, random_split

    dataset = TensorDataset(Tensor([1., 2.]))
    indices = [1]
    sub = Subset(dataset, indices)
    indices[0] = 0
    assert sub[0][0].item() == 2.
    empty, full = random_split(dataset, [0, 2], seed=1)
    assert len(empty) == 0 and list(DataLoader(empty)) == []
    assert len(full) == 2
    with pytest.raises(IndexError):
        sub[1]


@pytest.mark.parametrize("lengths", [[3], [1, 2], [-1, 3], [1.0, 1.0], [True, 1], []])
def test_invalid_split_lengths(lengths):
    from nanotorch.data import random_split

    with pytest.raises((TypeError, ValueError)):
        random_split(TensorDataset(Tensor([1., 2.])), lengths)
