#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: __init__.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Package initializer for the scratch_nn project. Exposes the public API.

Usage:
import scratch_nn

Notes:
- This file re-exports the most commonly used classes for convenience.
"""

from .layers import Dense
from .activations import Sigmoid, Tanh, ReLU
from .losses import MSELoss, BinaryCrossEntropyLoss
from .optimizers import SGD
from .network import NeuralNetwork

__all__ = [
    "Dense",
    "Sigmoid",
    "Tanh",
    "ReLU",
    "MSELoss",
    "BinaryCrossEntropyLoss",
    "SGD",
    "NeuralNetwork",
]