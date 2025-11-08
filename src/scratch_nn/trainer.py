#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: trainer.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
High-level training utilities and a ready-to-run XOR demo.

Usage:
from scratch_nn.trainer import train_xor_demo

Notes:
- Keeps example code separate from core library code.
"""

from __future__ import annotations

import numpy as np

from .activations import Sigmoid, Tanh
from .config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_MOMENTUM,
    DEFAULT_SEED,
)
from .dataset import make_xor
from .losses import BinaryCrossEntropyLoss
from .metrics import binary_accuracy
from .network import NeuralNetwork
from .layers import Dense
from .optimizers import SGD
from .utils import set_random_seed


def build_xor_model() -> NeuralNetwork:
    """Construct a small MLP suitable for solving XOR."""
    model = NeuralNetwork(
        layers=[
            Dense(2, 4),
            Tanh(),
            Dense(4, 1),
            Sigmoid(),
        ],
        loss=BinaryCrossEntropyLoss(),
        optimizer=SGD(lr=DEFAULT_LR, momentum=DEFAULT_MOMENTUM),
    )
    return model


def train_xor_demo(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
) -> None:
    """
    Train a small neural network on the XOR dataset and print results.
    """
    set_random_seed(seed)

    X, y = make_xor()
    model = build_xor_model()

    print("Training XOR model...")
    model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose_every=max(epochs // 10, 1))

    preds = model.predict(X)
    acc = binary_accuracy(preds, y)

    print("\nFinal predictions:")
    for i in range(X.shape[0]):
        print(
            f"Input: {X[i]}  Target: {y[i, 0]:.0f}  "
            f"Pred: {preds[i, 0]:.4f}"
        )

    print(f"\nBinary accuracy: {acc * 100:.2f}%")
