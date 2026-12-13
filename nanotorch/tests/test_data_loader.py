"""DataLoader batching, shuffling and gradients."""

import numpy as np
import pytest
import torch

from nanotorch import Tensor
from nanotorch.data import TensorDataset


@pytest.mark.parametrize("batch_size,drop_last", [(2, False), (2, True), (7, False), (7, True)])
def test_batches_and_length_match_torch(batch_size, drop_last):
    import nanotorch.data as data
    assert hasattr(data, "DataLoader")
    x = np.arange(15, dtype=float).reshape(5, 3)
    y = np.arange(5, dtype=float)
    loader = data.DataLoader(TensorDataset(Tensor(x), Tensor(y)), batch_size=batch_size,
                             drop_last=drop_last)
    ref = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y)),
                                      batch_size=batch_size, drop_last=drop_last)
    batches, expected = list(loader), list(ref)
    assert len(loader) == len(batches) == len(expected)
    for (a, b), (ta, tb) in zip(batches, expected):
        np.testing.assert_array_equal(a.data, ta.numpy())
        np.testing.assert_array_equal(b.data, tb.numpy())


def test_batch_gradients_propagate_to_original_tensor():
    from nanotorch.data import DataLoader

    x = Tensor(np.arange(6, dtype=float).reshape(3, 2), requires_grad=True)
    tx = torch.tensor(x.data.copy(), requires_grad=True)
    batches = DataLoader(TensorDataset(x), batch_size=2)
    ref = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tx), batch_size=2)
    for (batch,), (reference,) in zip(batches, ref):
        (batch * batch).sum().backward()
        (reference * reference).sum().backward()
    np.testing.assert_allclose(x.grad, tx.grad.numpy())


def test_shuffle_is_seeded_and_has_all_samples_each_epoch():
    from nanotorch.data import DataLoader

    dataset = TensorDataset(Tensor(np.arange(20)))
    a = DataLoader(dataset, batch_size=4, shuffle=True, seed=42)
    b = DataLoader(dataset, batch_size=4, shuffle=True, seed=42)
    def order(loader):
        return np.concatenate([batch[0].data for batch in loader])
    first, first_b = order(a), order(b)
    second, second_b = order(a), order(b)
    np.testing.assert_array_equal(first, first_b)
    np.testing.assert_array_equal(second, second_b)
    np.testing.assert_array_equal(np.sort(first), np.arange(20))
    assert not np.array_equal(first, second)


def test_empty_custom_collate_and_validation():
    from nanotorch.data import DataLoader

    assert len(DataLoader(TensorDataset(Tensor(np.empty((0, 2)))), batch_size=2)) == 0
    assert list(DataLoader(TensorDataset(Tensor(np.empty((0, 2)))), batch_size=2)) == []
    loader = DataLoader([1, 2, 3], batch_size=2, collate_fn=sum)
    assert list(loader) == [3, 3]
    for invalid in [0, -1, 1.5, True]:
        with pytest.raises((TypeError, ValueError)):
            DataLoader([1], batch_size=invalid)
