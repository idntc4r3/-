"""Evaluation epoch behavior and training-mode restoration."""

import numpy as np
import pytest
import torch

from nanotorch import Tensor
from nanotorch.data import DataLoader, TensorDataset
from nanotorch.loss import MSELoss
from nanotorch.nn import Dropout, Linear, Sequential


@pytest.mark.parametrize("initial_training", [True, False])
def test_evaluate_matches_torch_and_preserves_state(initial_training):
    import nanotorch.training as training
    assert hasattr(training, "evaluate_epoch")
    inputs = np.arange(1., 6.).reshape(-1, 1)
    targets = 2 * inputs + 1
    layer = Linear(1, 1)
    layer.weight.data[:] = [[0.5]]
    layer.bias.data[:] = [0.2]
    model = Sequential(layer, Dropout(1.0))
    model.train(initial_training)
    layer.weight.grad = np.array([[7.]])
    layer.bias.grad = np.array([3.])
    reference = torch.nn.Sequential(torch.nn.Linear(1, 1, dtype=torch.float64), torch.nn.Dropout(1.0))
    with torch.no_grad():
        reference[0].weight.fill_(0.5)
        reference[0].bias.fill_(0.2)
    reference.eval()
    with torch.no_grad():
        expected = torch.nn.functional.mse_loss(reference(torch.tensor(inputs)), torch.tensor(targets)).item()
    loader = DataLoader(TensorDataset(Tensor(inputs), Tensor(targets)), batch_size=2)
    actual = training.evaluate_epoch(model, loader, MSELoss())
    assert actual == pytest.approx(expected, abs=1e-12)
    assert model.training is initial_training
    assert model.layers[1].training is initial_training
    np.testing.assert_array_equal(layer.weight.data, [[0.5]])
    np.testing.assert_array_equal(layer.bias.data, [0.2])
    np.testing.assert_array_equal(layer.weight.grad, [[7.]])
    np.testing.assert_array_equal(layer.bias.grad, [3.])


def test_evaluation_restores_mode_after_error():
    from nanotorch.training import evaluate_epoch

    model = Sequential(Linear(1, 1), Dropout(0.5))
    loader = DataLoader(TensorDataset(Tensor([[1.], [2.]]), Tensor([[1.], [2.]])), batch_size=2)
    with pytest.raises(ValueError):
        evaluate_epoch(model, loader, MSELoss(reduction="none"))
    assert model.training and model.layers[1].training


def test_empty_epoch_and_incompatible_batch_rejected():
    from nanotorch.training import evaluate_epoch

    model = Linear(1, 1)
    empty = DataLoader(TensorDataset(Tensor(np.empty((0, 1))), Tensor(np.empty((0, 1)))))
    with pytest.raises(ValueError):
        evaluate_epoch(model, empty, MSELoss())
    with pytest.raises(ValueError):
        evaluate_epoch(model, [(Tensor([[1.], [2.]]), Tensor([[1.]]))], MSELoss())
