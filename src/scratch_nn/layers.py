#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: layers.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Core layer abstractions and fully-connected (Dense) layer implementation.

Usage:
from scratch_nn.layers import Dense

Notes:
- All layers implement forward and backward methods and expose params/grads.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Sequence, Tuple

import numpy as np


class Layer(ABC):
    """Abstract base class for all layers."""

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Compute forward pass."""

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Compute backward pass.

        Parameters
        ----------
        grad_output : np.ndarray
            Gradient of the loss with respect to the output of this layer.

        Returns
        -------
        grad_input : np.ndarray
            Gradient of the loss with respect to the input of this layer.
        """

    @property
    def params(self) -> Sequence[np.ndarray]:
        """Trainable parameters (empty for parameter-free layers)."""
        return ()

    @property
    def grads(self) -> Sequence[np.ndarray]:
        """Gradients corresponding to `params` (same order)."""
        return ()


class Dense(Layer):
    """
    Fully-connected (affine) layer: y = x W + b
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_scale: float | None = None,
    ) -> None:
        """
        Parameters
        ----------
        in_features : int
            Number of input features.
        out_features : int
            Number of output features.
        weight_scale : float | None
            If provided, weights are initialized with N(0, weight_scale^2).
            If None, uses Xavier-like scaling.
        """
        if weight_scale is None:
            limit = np.sqrt(6.0 / (in_features + out_features))
            self.W = np.random.uniform(-limit, limit, (in_features, out_features)).astype(
                np.float32
            )
        else:
            self.W = (
                np.random.normal(0.0, weight_scale, (in_features, out_features))
                .astype(np.float32)
            )

        self.b = np.zeros((out_features,), dtype=np.float32)

        self._grad_W = np.zeros_like(self.W)
        self._grad_b = np.zeros_like(self.b)

        self._input: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        return x @ self.W + self.b

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        assert self._input is not None, "Must call forward() before backward()."
        x = self._input

        batch_size = x.shape[0]

        # Gradients w.r.t parameters
        self._grad_W = x.T @ grad_output / batch_size
        self._grad_b = grad_output.mean(axis=0)

        # Gradient w.r.t inputs
        grad_input = grad_output @ self.W.T
        return grad_input

    @property
    def params(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.W, self.b

    @property
    def grads(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._grad_W, self._grad_b
