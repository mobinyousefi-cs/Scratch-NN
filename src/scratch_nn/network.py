#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: network.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
NeuralNetwork class that wires layers, loss, and optimizer together.

Usage:
from scratch_nn.network import NeuralNetwork

Notes:
- Provides a simple fit/predict API similar to common DL frameworks,
  but everything is implemented from scratch using NumPy.
"""

from __future__ import annotations

from typing import Iterable, List

import numpy as np

from .layers import Layer
from .losses import Loss
from .optimizers import Optimizer


class NeuralNetwork:
    """Simple feed-forward neural network."""

    def __init__(
        self,
        layers: List[Layer],
        loss: Loss,
        optimizer: Optimizer,
    ) -> None:
        assert len(layers) > 0, "At least one layer is required."
        self.layers = layers
        self.loss = loss
        self.optimizer = optimizer

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Run a forward pass through all layers."""
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def _backward(self, grad_loss: np.ndarray) -> None:
        """Run the backward pass through all layers (in reverse)."""
        grad = grad_loss
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def _iterate_minibatches(
        self, X: np.ndarray, y: np.ndarray, batch_size: int
    ) -> Iterable[tuple[np.ndarray, np.ndarray]]:
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        np.random.shuffle(indices)

        for start in range(0, n_samples, batch_size):
            end = start + batch_size
            batch_idx = indices[start:end]
            yield X[batch_idx], y[batch_idx]

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        verbose_every: int = 10,
    ) -> None:
        """
        Train the network using mini-batch gradient descent.

        Parameters
        ----------
        X : np.ndarray
            Input data of shape (n_samples, n_features).
        y : np.ndarray
            Targets of shape (n_samples, ...).
        epochs : int
            Number of epochs.
        batch_size : int
            Mini-batch size.
        verbose_every : int
            Print training progress every N epochs (0 to disable).
        """
        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            n_batches = 0

            for X_batch, y_batch in self._iterate_minibatches(X, y, batch_size):
                # Forward
                y_pred = self.forward(X_batch)

                # Loss
                loss_value = self.loss.forward(y_pred, y_batch)
                epoch_loss += loss_value
                n_batches += 1

                # Backward
                grad_loss = self.loss.backward(y_pred, y_batch)
                self._backward(grad_loss)

                # Update parameters
                self.optimizer.step(self.layers)

            avg_loss = epoch_loss / max(n_batches, 1)

            if verbose_every > 0 and epoch % verbose_every == 0:
                print(f"[Epoch {epoch:4d}] loss = {avg_loss:.6f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Run a forward pass and return predictions.

        For classification tasks, you may want to apply an additional step
        (e.g., thresholding for binary classification).
        """
        return self.forward(X)
