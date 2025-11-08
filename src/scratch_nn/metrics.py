#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: metrics.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Evaluation metrics for model predictions.

Usage:
from scratch_nn.metrics import binary_accuracy

Notes:
- Keep metrics simple and independent of the core training loop.
"""

from __future__ import annotations

import numpy as np


def binary_accuracy(y_pred: np.ndarray, y_true: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute binary classification accuracy.

    Parameters
    ----------
    y_pred : np.ndarray
        Model predictions in [0, 1].
    y_true : np.ndarray
        Ground-truth binary labels.
    threshold : float
        Threshold for converting probabilities to class labels.

    Returns
    -------
    acc : float
        Accuracy in [0, 1].
    """
    y_hat = (y_pred >= threshold).astype(np.float32)
    correct = (y_hat == y_true).astype(np.float32)
    return float(correct.mean())
