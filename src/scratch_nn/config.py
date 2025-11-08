#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: config.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Central configuration values and hyperparameters.

Usage:
from scratch_nn.config import DEFAULT_EPOCHS, DEFAULT_LR

Notes:
- These defaults are mainly used by the CLI demo.
"""

DEFAULT_SEED: int = 42
DEFAULT_LR: float = 0.1
DEFAULT_MOMENTUM: float = 0.9
DEFAULT_EPOCHS: int = 2000
DEFAULT_BATCH_SIZE: int = 4
