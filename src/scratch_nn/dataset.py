#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: dataset.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Small synthetic datasets for demonstrating the neural network implementation.

Usage:
from scratch_nn.dataset import make_xor

Notes:
- Designed to keep the project self-contained (no external datasets required).
"""

from __future__ import annotations

import numpy as np


def make_xor() -> tuple[np.ndarray, np.ndarray]:
    """
    Create the classic XOR dataset.

    Returns
    -------
    X : np.ndarray
        Input data of shape (4, 2).
    y : np.ndarray
        Binary targets of shape (4, 1).
    """
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float32)
    return X, y


def make_two_gaussians(
    n_samples: int = 200, distance: float = 2.0, seed: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a simple 2D two-class dataset with two Gaussian blobs.

    Parameters
    ----------
    n_samples : int
        Total number of samples (will be split evenly between classes).
    distance : float
        Distance between the two class centers.
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    X : np.ndarray of shape (n_samples, 2)
    y : np.ndarray of shape (n_samples, 1)
    """
    rng = np.random.default_rng(seed)
    n_per_class = n_samples // 2

    mean0 = np.array([-distance / 2.0, 0.0])
    mean1 = np.array([distance / 2.0, 0.0])

    cov = np.array([[0.5, 0.0], [0.0, 0.5]])

    X0 = rng.multivariate_normal(mean0, cov, size=n_per_class)
    X1 = rng.multivariate_normal(mean1, cov, size=n_per_class)

    X = np.vstack([X0, X1]).astype(np.float32)
    y = np.vstack([np.zeros((n_per_class, 1)), np.ones((n_per_class, 1))]).astype(
        np.float32
    )

    return X, y
