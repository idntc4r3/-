"""Loss functions for training NanoTorch models."""

from nanotorch.loss.mse import MSELoss
from nanotorch.loss.l1 import L1Loss
from nanotorch.loss.cross_entropy import CrossEntropyLoss
from nanotorch.loss.bce_logits import BCEWithLogitsLoss
from nanotorch.loss.huber import HuberLoss

__all__ = ["MSELoss", "L1Loss", "CrossEntropyLoss", "BCEWithLogitsLoss", "HuberLoss"]
