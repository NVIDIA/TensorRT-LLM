# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FC1 weights and dimensions for the CuTe DSL grouped GEMM tests."""

import torch

# FC1 rows are [up (intermediate) | gate (intermediate)]; K is packed FP4 bytes.
INTERMEDIATE = 256
FC1_ROWS = 2 * INTERMEDIATE
HIDDEN = 512
SF_VEC = 16


def _raw_fc1(num_experts: int = 1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (num_experts, FC1_ROWS, HIDDEN // 2), dtype=torch.uint8, generator=g
    )
