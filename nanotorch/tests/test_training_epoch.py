"""Training epoch behavior compared with an explicit PyTorch loop."""

import numpy as np
import pytest
import torch

from nanotorch import Tensor
from nanotorch.data import DataLoader, TensorDataset
from nanotorch.loss import MSELoss
from nanotorch.nn import Linear, Sequential
from nanotorch.optim import SGD


def test_training_epoch_matches_torch_with_uneven_batches():
    from nanotorch.training import train_epoch

    x = np.array([[1.], [2.], [3.], [4.], [5.]])
    y = 2 * x + 1
    layer = Linear(1, 1)
    layer.weight.data[:] = [[0.5]]
    layer.bias.data[:] = [0.2]
    model = Sequential(layer)
    model.eval()
    reference = torch.nn.Linear(1, 1, dtype=torch.float64)
    with torch.no_grad():
        reference.weight.copy_(torch.tensor([[0.5]]))
        reference.bias.copy_(torch.tensor([0.2], dtype=torch.float64))
    loader = DataLoader(TensorDataset(Tensor(x), Tensor(y)), batch_size=2)
    opt = SGD(model.parameters(), lr=0.01)
    ref_opt = torch.optim.SGD(reference.parameters(), lr=0.01)
    expected, count = 0., 0
    for xb, yb in torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(x), torch.tensor(y)), batch_size=2
    ):
        ref_opt.zero_grad()
        loss = torch.nn.functional.mse_loss(reference(xb), yb)
        expected += loss.item() * len(xb)
        count += len(xb)
        loss.backward()
        ref_opt.step()
    actual = train_epoch(model, loader, MSELoss(), opt)
    assert model.training
    assert actual == pytest.approx(expected / count, abs=1e-12)
    np.testing.assert_allclose(layer.weight.data, reference.weight.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(layer.bias.data, reference.bias.detach().numpy(), atol=1e-12)


def test_multiple_epochs_reduce_loss():
    from nanotorch.training import train_epoch

    x = np.arange(6, dtype=float).reshape(-1, 1) / 5
    y = 3 * x + 1
    model = Linear(1, 1)
    model.weight.data[:] = 0
    model.bias.data[:] = 0
    loader = DataLoader(TensorDataset(Tensor(x), Tensor(y)), batch_size=3)
    optimizer = SGD(model.parameters(), lr=0.1)
    losses = [train_epoch(model, loader, MSELoss(), optimizer) for _ in range(25)]
    assert losses[-1] < losses[0] * 0.1


def test_empty_loader_and_nonscalar_loss_rejected():
    from nanotorch.training import train_epoch

    layer = Linear(1, 1)
    optimizer = SGD(layer.parameters(), lr=0.1)
    empty = DataLoader(TensorDataset(Tensor(np.empty((0, 1))), Tensor(np.empty((0, 1)))))
    with pytest.raises(ValueError):
        train_epoch(layer, empty, MSELoss(), optimizer)
    loader = DataLoader(TensorDataset(Tensor([[1.], [2.]]), Tensor([[1.], [2.]])), batch_size=2)
    with pytest.raises(ValueError):
        train_epoch(layer, loader, MSELoss(reduction="none"), optimizer)
