#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: test_layers.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Basic unit tests for layer forward/backward behavior.

Usage:
pytest tests/test_layers.py

Notes:
- Not exhaustive, but enough to catch obvious shape issues.
"""

import numpy as np

from scratch_nn.layers import Dense


def test_dense_forward_backward_shapes() -> None:
    n_samples, in_features, out_features = 8, 5, 3
    x = np.random.randn(n_samples, in_features).astype(np.float32)

    layer = Dense(in_features, out_features)
    out = layer.forward(x)
    assert out.shape == (n_samples, out_features)

    grad_out = np.random.randn(n_samples, out_features).astype(np.float32)
    grad_in = layer.backward(grad_out)
    assert grad_in.shape == (n_samples, in_features)

    # Params and grads must match in shape
    for p, g in zip(layer.params, layer.grads):
        assert p.shape == g.shape
