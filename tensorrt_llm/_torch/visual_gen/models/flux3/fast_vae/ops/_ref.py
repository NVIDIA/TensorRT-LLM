# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Precision contexts for the VAE ops' plain-torch references."""

from __future__ import annotations

import contextlib

import torch


@contextlib.contextmanager
def true_fp32_conv():
    """Make cuDNN's fp32 convolutions actually fp32 (no TF32) for the duration.

    Like ``catalog._op.true_fp32_matmul`` for convolutions: ``allow_tf32`` and, where
    torch has it, ``conv.fp32_precision`` both have to move.
    """
    cudnn = torch.backends.cudnn
    prev_allow = cudnn.allow_tf32
    conv = getattr(cudnn, "conv", None)
    prev_prec = getattr(conv, "fp32_precision", None)
    cudnn.allow_tf32 = False
    if prev_prec is not None:
        conv.fp32_precision = "ieee"
    try:
        yield
    finally:
        cudnn.allow_tf32 = prev_allow
        if prev_prec is not None:
            conv.fp32_precision = prev_prec


@contextlib.contextmanager
def true_fp32_matmul():
    """Make cuBLAS fp32 matmuls actually fp32 (no TF32) for the duration."""
    matmul = torch.backends.cuda.matmul
    prev_allow = matmul.allow_tf32
    prev_prec = getattr(matmul, "fp32_precision", None)
    matmul.allow_tf32 = False
    if prev_prec is not None:
        matmul.fp32_precision = "ieee"
    try:
        yield
    finally:
        matmul.allow_tf32 = prev_allow
        if prev_prec is not None:
            matmul.fp32_precision = prev_prec
