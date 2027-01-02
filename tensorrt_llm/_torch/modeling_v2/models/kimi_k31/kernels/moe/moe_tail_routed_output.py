# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The routed experts' output before the top-k weighted sum (no CuTe DSL dependency)."""

from __future__ import annotations

from typing import NamedTuple

import torch


class UnfinalizedRoutedOutput(NamedTuple):
    """Routed-expert output before the top-k weighted sum.

    ``gemm2_permuted`` is ``[permuted rows, latent]`` BF16, ``expert_weights``
    ``[M, top_k]`` BF16 and ``expanded_idx_to_permuted_idx`` ``[M, top_k]``
    int32 (negative for routes this rank does not own).
    """

    gemm2_permuted: torch.Tensor
    expert_weights: torch.Tensor
    expanded_idx_to_permuted_idx: torch.Tensor


class PreroutedFC2Output(UnfinalizedRoutedOutput):
    """The row map and weights precede FC1. Only ``gemm2_permuted`` depends on FC2."""

    __slots__ = ()


class PublishedRoutedOutput(UnfinalizedRoutedOutput):
    """Routed experts that already did the top-k sum and multicast this rank's latent fragment into the
    one-kernel tail's region (``moe_tail_wave``): the tail then reads neither the rows nor waits for the
    experts. ``gemm2_permuted`` is the experts' output buffer, kept for the reference path."""

    __slots__ = ()
