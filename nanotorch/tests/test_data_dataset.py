"""Dataset indexing and gradients compared with PyTorch."""

import numpy as np
import pytest
import torch

from nanotorch import Tensor


@pytest.mark.parametrize("index", [0, -1, slice(1, 3), [2, 0, 2]])
def test_tensor_dataset_matches_torch(index):
    from nanotorch.data import TensorDataset

    data = np.arange(12, dtype=float).reshape(4, 3)
    labels = np.array([3., 1., 4., 1.])
    x, y = Tensor(data.copy(), True), Tensor(labels.copy())
    tx = torch.tensor(data, requires_grad=True)
    ty = torch.tensor(labels)
    dataset = TensorDataset(x, y)
    reference = torch.utils.data.TensorDataset(tx, ty)
    assert len(dataset) == len(reference) == 4
    sample, label = dataset[index]
    expected, expected_label = reference[index]
    np.testing.assert_array_equal(sample.data, expected.detach().numpy())
    np.testing.assert_array_equal(label.data, expected_label.numpy())
    sample.sum().backward()
    expected.sum().backward()
    np.testing.assert_array_equal(x.grad, tx.grad.numpy())


def test_one_tensor_and_empty_dataset():
    from nanotorch.data import TensorDataset

    dataset = TensorDataset(Tensor(np.empty((0, 3))))
    assert len(dataset) == 0
    with pytest.raises(IndexError):
        dataset[0]
    one = TensorDataset(Tensor([[1., 2.]]))
    assert len(one[0]) == 1
    np.testing.assert_array_equal(one[0][0].data, [1., 2.])


def test_invalid_dataset_inputs():
    from nanotorch.data import TensorDataset

    with pytest.raises(ValueError):
        TensorDataset()
    with pytest.raises(ValueError):
        TensorDataset(Tensor([[1.], [2.]]), Tensor([1.]))
    with pytest.raises(ValueError):
        TensorDataset(Tensor(1.))
    with pytest.raises(TypeError):
        TensorDataset(Tensor([1.]), [1.])


def test_dataset_allows_custom_indexable_subclasses():
    from nanotorch.data import Dataset

    class Squares(Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            if not 0 <= index < len(self):
                raise IndexError(index)
            return index * index

    assert list(Squares()) == [0, 1, 4]
    with pytest.raises(NotImplementedError):
        Dataset()[0]
