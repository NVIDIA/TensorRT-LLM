# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""stream_gemm: weight-streaming swap-AB tcgen05 BF16 GEMM for decode row counts (``kernel.py``,
adapted from the GLM-5.2 TP8 target's stream GEMM), used by this target's attention projections
(``attn_gemm.py``)."""

from .gemm import MAX_ROWS, Schedule, default_schedule, n_mma_for, stream_gemm

__all__ = ["MAX_ROWS", "Schedule", "default_schedule", "n_mma_for", "stream_gemm"]
