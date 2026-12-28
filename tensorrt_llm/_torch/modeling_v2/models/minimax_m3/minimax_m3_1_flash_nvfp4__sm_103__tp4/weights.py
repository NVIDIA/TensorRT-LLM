# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight table and loader: MiniMax-M3.1 (MXFP8 + packed NVFP4 experts) / sm_103 / tp4.

The table, its transforms and the loader are the family's (`m31_weights`); the tensor-parallel splits follow the
engine's mapping. The DSpark drafter's weights load through the drafter's own loader (`dspark`).
"""

from ..m31_weights import MiniMaxM31Weights

__all__ = ["MODEL_WEIGHTS"]

MODEL_WEIGHTS = MiniMaxM31Weights("tp4")
