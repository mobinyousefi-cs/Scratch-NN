#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: utils.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Utility helpers such as seeding and simple train/test splitting.

Usage:
from scratch_nn.utils import set_random_seed, train_test_split

Notes:
- Keeps dependencies minimal and focused around NumPy.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def set_random_seed(seed: int) -> None:
    """Set the NumPy random seed for reproducibility."""
    np.random.seed(seed)


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    shuffle: bool = True,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split arrays into random train and test subsets.

    Parameters
    ----------
    X : np.ndarray
        Input features of shape (n_samples, n_features).
    y : np.ndarray
        Targets of shape (n_samples, ...).
    test_size : float
        Fraction of samples to allocate to the test set.
    shuffle : bool
        Whether to shuffle before splitting.
    seed : int | None
        Optional random seed for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    assert 0.0 < test_size < 1.0, "test_size must be between 0 and 1."

    n_samples = X.shape[0]
    n_test = int(math.floor(n_samples * test_size))

    indices = np.arange(n_samples)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    test_idx = indices[:n_test]
    train_idx = indices[n_test:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
