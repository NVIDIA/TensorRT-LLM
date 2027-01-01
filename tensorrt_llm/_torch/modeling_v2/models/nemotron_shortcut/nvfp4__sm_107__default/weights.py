# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 ModelCore weight bindings for Rubin SM107."""

from functools import partial

from .._nvfp4_weights import load
from .._nvfp4_weights import plan_weights as _plan_weights

__all__ = ["load", "plan_weights"]

plan_weights = partial(_plan_weights, sm107=True)
