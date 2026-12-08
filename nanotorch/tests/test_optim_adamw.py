"""AdamW behavior compared to PyTorch."""

import numpy as np
import pytest
import torch

from nanotorch import optim
from nanotorch.tensor import Tensor


@pytest.mark.parametrize("options", [
    {}, {"weight_decay": 0}, {"weight_decay": 0.3},
    {"betas": (0.5, 0.8), "eps": 1e-5, "weight_decay": 0.2},
    {"amsgrad": True, "weight_decay": 0.4},
    {"maximize": True, "amsgrad": True, "weight_decay": 0.1},
])
def test_steps_match_torch_with_missing_gradients(options):
    assert hasattr(optim, "AdamW")
    params = [Tensor([2., -1.], True), Tensor([3.], True)]
    refs = [torch.tensor(p.data.copy(), requires_grad=True) for p in params]
    optimizer = optim.AdamW(iter(params), lr=0.03, **options)
    reference = torch.optim.AdamW(refs, lr=0.03, **options)
    for gradients in [([1., -2.], None), ([0.2, 0.3], [0.5]),
                      (None, [-2.]), ([-0.5, 1.], [0.1]), ([0., 0.], [0.])]:
        for p, q, grad in zip(params, refs, gradients):
            p.grad = None if grad is None else np.array(grad)
            q.grad = None if grad is None else torch.tensor(grad, dtype=torch.float64)
        optimizer.step()
        reference.step()
        for p, q in zip(params, refs):
            np.testing.assert_allclose(p.data, q.detach().numpy(), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("set_to_none", [True, False])
def test_training_and_gradient_reset_match_torch(set_to_none):
    assert hasattr(optim, "AdamW")
    p = Tensor([2., -1.], True)
    q = torch.tensor([2., -1.], dtype=torch.float64, requires_grad=True)
    optimizer = optim.AdamW([p], lr=0.05, weight_decay=0.2)
    reference = torch.optim.AdamW([q], lr=0.05, weight_decay=0.2)
    for _ in range(5):
        optimizer.zero_grad(set_to_none=set_to_none)
        reference.zero_grad(set_to_none=set_to_none)
        ((p - Tensor([1., 3.])) ** 2).sum().backward()
        ((q - torch.tensor([1., 3.])) ** 2).sum().backward()
        np.testing.assert_allclose(p.grad, q.grad.numpy())
        optimizer.step()
        reference.step()
        np.testing.assert_allclose(p.data, q.detach().numpy(), rtol=1e-12, atol=1e-12)
    optimizer.zero_grad(set_to_none=set_to_none)
    if set_to_none:
        assert p.grad is None
    else:
        np.testing.assert_array_equal(p.grad, [0., 0.])


def test_zero_gradient_decays_weight_but_missing_gradient_does_not():
    assert hasattr(optim, "AdamW")
    p, untouched = Tensor([2.], True), Tensor([3.], True)
    p.grad = np.array([0.])
    optimizer = optim.AdamW([p, untouched], lr=0.1, weight_decay=0.5)
    optimizer.step()
    np.testing.assert_allclose(p.data, [1.9])
    np.testing.assert_array_equal(untouched.data, [3.])


@pytest.mark.parametrize("kwargs", [
    {"lr": -1}, {"eps": -1}, {"weight_decay": -1},
    {"betas": (-0.1, 0.99)}, {"betas": (1, 0.99)},
    {"betas": (0.9, -0.1)}, {"betas": (0.9, 1)},
])
def test_invalid_hyperparameters(kwargs):
    assert hasattr(optim, "AdamW")
    with pytest.raises(ValueError):
        optim.AdamW([Tensor([1.], True)], **kwargs)


def test_readonly_gradient_reset_and_invalid_params():
    assert hasattr(optim, "AdamW")
    p = Tensor([1., 2.], True)
    p.grad = np.broadcast_to(np.array(1.), (2,))
    optimizer = optim.AdamW([p])
    optimizer.zero_grad(set_to_none=False)
    np.testing.assert_array_equal(p.grad, [0., 0.])
    with pytest.raises(ValueError):
        optim.AdamW([])
    with pytest.raises(TypeError):
        optim.AdamW([1])
