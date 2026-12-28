# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dummy initialization shared by the Ultra weight tables."""

import torch
from torch import nn


def restore_dummy_weight_invariants(weights: nn.ParameterDict) -> None:
    """Restore Ultra's calibration and recurrent weight invariants after random filling."""
    for name, param in weights.items():
        if name.endswith(("_k_scale", "_v_scale", "_is", "_ws", "_ws2")):
            # The KV cache has unit scale. Expert input scales must agree across ranks.
            param.fill_(1.0)
        elif name.endswith(("_ex_fc1_s", "_ex_fc2_s")):
            # NVFP4 block scales are stored as swizzled E4M3 bytes.
            param.view(torch.float8_e4m3fn).fill_(1.0)
        elif name.endswith("_A"):
            # Match the checkpoint's -exp(A_log) transform for stable long contexts.
            param.exp_().neg_()
        elif name.endswith("_D"):
            # Cake requires an exact BF16 copy of the FP32 skip coefficient.
            param.copy_(param.bfloat16())
