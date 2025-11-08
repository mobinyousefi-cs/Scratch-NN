#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=========================================================================================================
Project: Build Your Own Neural Net from Scratch
File: cli.py
Author: Mobin Yousefi (GitHub: https://github.com/mobinyousefi-cs)
Created: 2025-11-08
Updated: 2025-11-08
License: MIT License (see LICENSE file for details)
=========================================================================================================

Description:
Command-line interface for running demos and experiments.

Usage:
python -m scratch_nn.cli xor-demo --epochs 1000

Notes:
- Extend this module with additional subcommands for new experiments.
"""

from __future__ import annotations

import argparse

from .trainer import train_xor_demo


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scratch NN – small neural network library from scratch."
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # XOR demo
    xor_parser = subparsers.add_parser(
        "xor-demo", help="Train a small network on the XOR dataset."
    )
    xor_parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (default is config.DEFAULT_EPOCHS).",
    )
    xor_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Mini-batch size (default is config.DEFAULT_BATCH_SIZE).",
    )
    xor_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default is config.DEFAULT_SEED).",
    )

    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.command == "xor-demo":
        kwargs = {}
        if args.epochs is not None:
            kwargs["epochs"] = args.epochs
        if args.batch_size is not None:
            kwargs["batch_size"] = args.batch_size
        if args.seed is not None:
            kwargs["seed"] = args.seed

        train_xor_demo(**kwargs)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
