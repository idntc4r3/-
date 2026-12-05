"""Huber loss values and gradients against PyTorch."""

import warnings

import numpy as np
import pytest
import torch

from nanotorch.loss import HuberLoss
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("delta", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("broadcast", [False, True])
def test_huber_matches_torch(reduction, delta, broadcast):
    values = np.array([[-2., -1., 0.], [0.5, 1., 3.]]) * delta
    labels = np.array([[0., 0., 0.]]) if broadcast else np.zeros((2, 3))
    x, target = Tensor(values, True), Tensor(labels, True)
    tx = torch.tensor(values, requires_grad=True)
    tt = torch.tensor(labels, requires_grad=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = HuberLoss(reduction=reduction, delta=delta)(x, target)
        reference = torch.nn.HuberLoss(reduction=reduction, delta=delta)(tx, tt)
    seed = np.full(result.shape, 0.7)
    result.backward(seed)
    reference.backward(torch.tensor(seed))
    np.testing.assert_allclose(result.data, reference.detach().numpy())
    np.testing.assert_allclose(x.grad, tx.grad.numpy())
    np.testing.assert_allclose(target.grad, tt.grad.numpy())


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_empty(reduction):
    x, target = Tensor(np.empty(0), True), Tensor(np.empty(0), True)
    tx = torch.tensor([], dtype=torch.float64, requires_grad=True)
    tt = torch.tensor([], dtype=torch.float64, requires_grad=True)
    result = HuberLoss(reduction=reduction)(x, target)
    reference = torch.nn.HuberLoss(reduction=reduction)(tx, tt)
    np.testing.assert_allclose(result.data, reference.detach().numpy(), equal_nan=True)
    result.backward()
    reference.backward(torch.ones_like(reference))
    np.testing.assert_allclose(x.grad, tx.grad.numpy())
    np.testing.assert_allclose(target.grad, tt.grad.numpy())


def test_validation_and_saved_forward_values():
    with pytest.raises(ValueError):
        HuberLoss(delta=0)
    with pytest.raises(ValueError):
        HuberLoss(reduction="invalid")
    with pytest.raises(TypeError):
        HuberLoss()(Tensor([1.]), [1.])
    x, target = Tensor([2.], True), Tensor([0.], True)
    result = HuberLoss()(x, target)
    x.data[0] = 0.
    target.data[0] = 2.
    result.backward()
    np.testing.assert_allclose(x.grad, [1.])
    np.testing.assert_allclose(target.grad, [-1.])
