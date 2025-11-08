#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: activations.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Activation functions implemented as layers (Sigmoid, Tanh, ReLU).

Usage:
from scratch_nn.activations import Sigmoid, Tanh, ReLU

Notes:
- These layers are parameter-free (no trainable parameters).
"""

from __future__ import annotations

import numpy as np

from .layers import Layer


class Sigmoid(Layer):
    """Element-wise sigmoid activation."""

    def __init__(self) -> None:
        self._output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._output = 1.0 / (1.0 + np.exp(-x))
        return self._output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        assert self._output is not None, "Must call forward() before backward()."
        sig = self._output
        return grad_output * sig * (1.0 - sig)


class Tanh(Layer):
    """Element-wise hyperbolic tangent activation."""

    def __init__(self) -> None:
        self._output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._output = np.tanh(x)
        return self._output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        assert self._output is not None, "Must call forward() before backward()."
        return grad_output * (1.0 - self._output**2)


class ReLU(Layer):
    """Element-wise Rectified Linear Unit activation."""

    def __init__(self) -> None:
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        assert self._mask is not None, "Must call forward() before backward()."
        return grad_output * self._mask
