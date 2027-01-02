# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FlashInfer's tcgen05 helper module (flashinfer/gdn_kernels/_umma_helpers.py) as `U`, for what the CuTe DSL has no
built-in for: the tcgen05 thread-sync fences, tcgen05.mma with SMEM / TMEM operands and their descriptors, packed
FP16 / BF16 conversions. TMEM allocation, the TMEM load / store waits, tcgen05.commit and TMA copies use the DSL's own
APIs. (`U` is FlashInfer's own alias for it.)"""

from . import _umma_helpers as U

__all__ = ["U"]
