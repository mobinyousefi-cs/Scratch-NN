#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: losses.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Loss function implementations with their derivatives.

Usage:
from scratch_nn.losses import MSELoss, BinaryCrossEntropyLoss

Notes:
- Loss functions operate on model predictions and targets.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Loss(ABC):
    """Abstract base class for loss functions."""

    @abstractmethod
    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute scalar loss value."""

    @abstractmethod
    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Compute gradient of the loss w.r.t. predictions."""


class MSELoss(Loss):
    """Mean Squared Error loss."""

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        return float(np.mean((y_pred - y_true) ** 2))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        return 2.0 * (y_pred - y_true) / y_true.shape[0]


class BinaryCrossEntropyLoss(Loss):
    """Binary cross-entropy loss for outputs in (0, 1)."""

    def __init__(self, eps: float = 1e-7) -> None:
        self.eps = eps

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        y_pred_clipped = np.clip(y_pred, self.eps, 1.0 - self.eps)
        loss = -(
            y_true * np.log(y_pred_clipped)
            + (1.0 - y_true) * np.log(1.0 - y_pred_clipped)
        )
        return float(np.mean(loss))

    def backward(self, y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        y_pred_clipped = np.clip(y_pred, self.eps, 1.0 - self.eps)
        grad = (y_pred_clipped - y_true) / (
            y_pred_clipped * (1.0 - y_pred_clipped) * y_true.shape[0]
        )
        return grad
