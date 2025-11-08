#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: optimizers.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Simple optimization algorithms for training neural networks.

Usage:
from scratch_nn.optimizers import SGD

Notes:
- Optimizers operate on layers' params and grads.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence

import numpy as np

from .layers import Layer


class Optimizer(ABC):
    """Abstract optimizer interface."""

    @abstractmethod
    def step(self, layers: Iterable[Layer]) -> None:
        """Update parameters of the given layers."""


class SGD(Optimizer):
    """
    Stochastic Gradient Descent with optional momentum.
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.0) -> None:
        assert lr > 0.0, "Learning rate must be positive."
        assert 0.0 <= momentum < 1.0, "Momentum must be in [0, 1)."

        self.lr = lr
        self.momentum = momentum
        self._velocity: List[np.ndarray] | None = None

    def step(self, layers: Iterable[Layer]) -> None:
        """Update parameters of all layers in-place."""
        params_and_grads: List[tuple[np.ndarray, np.ndarray]] = []

        for layer in layers:
            for p, g in zip(layer.params, layer.grads):
                params_and_grads.append((p, g))

        if self._velocity is None:
            self._velocity = [np.zeros_like(p) for p, _ in params_and_grads]

        for i, (param, grad) in enumerate(params_and_grads):
            v = self._velocity[i]
            v[:] = self.momentum * v - self.lr * grad
            param += v
