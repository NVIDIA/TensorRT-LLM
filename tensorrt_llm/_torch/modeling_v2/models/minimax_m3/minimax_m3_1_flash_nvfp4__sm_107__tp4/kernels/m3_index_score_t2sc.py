# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp4 target's T2SC index scorer runner: the family ``kernels/m3_index_score_t2sc`` runner (its default schedule,
no ``qown`` kernel) with this target's own compiled kernels."""

from ...kernels import m3_index_score_t2sc as _family
from ...kernels.m3_index_score_t2sc import IndexDecodeScoreKernel

__all__ = ["IndexDecodeScoreKernel", "IndexScoreRunner"]


class IndexScoreRunner(_family.IndexScoreRunner):
    """The family runner with its own compiled kernels."""

    kernel_cache: dict = {}
