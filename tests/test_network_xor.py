#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: test_network_xor.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Sanity test that the network can learn XOR to high accuracy.

Usage:
pytest tests/test_network_xor.py

Notes:
- This is a small integration test, not a strict convergence proof.
"""

import numpy as np

from scratch_nn.activations import Sigmoid, Tanh
from scratch_nn.dataset import make_xor
from scratch_nn.layers import Dense
from scratch_nn.losses import BinaryCrossEntropyLoss
from scratch_nn.metrics import binary_accuracy
from scratch_nn.network import NeuralNetwork
from scratch_nn.optimizers import SGD
from scratch_nn.utils import set_random_seed


def test_xor_training_reaches_high_accuracy() -> None:
    set_random_seed(123)

    X, y = make_xor()

    model = NeuralNetwork(
        layers=[
            Dense(2, 4),
            Tanh(),
            Dense(4, 1),
            Sigmoid(),
        ],
        loss=BinaryCrossEntropyLoss(),
        optimizer=SGD(lr=0.1, momentum=0.9),
    )

    model.fit(X, y, epochs=2000, batch_size=4, verbose_every=0)
    preds = model.predict(X)
    acc = binary_accuracy(preds, y)

    assert acc >= 0.95
