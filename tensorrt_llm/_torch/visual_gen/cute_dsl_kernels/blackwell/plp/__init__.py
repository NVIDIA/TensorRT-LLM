# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PLP attention for Blackwell: full attention on quantized operands.

One kernel per format of the stored queries and keys:

nvfp4.py       — operand preparation and launch of the NVFP4 kernel
plp_fp6_fp8.py — launch of the FP6 and of the FP8 kernel
kernels/       — the CuTe DSL kernels
"""

from collections.abc import Callable

import torch

from .constants import HEAD_DIM

# The GPU architectures the kernels run on.
GPU_ARCHS = ("sm_100a", "sm_103a")


def plp_gpu_arch(device: torch.device | None = None) -> str:
    """The architecture of a GPU the PLP kernels run on, one of GPU_ARCHS; raises ValueError
    for another GPU."""
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}a"
    if arch not in GPU_ARCHS:
        raise ValueError(
            f"Unsupported GPU architecture {arch}. Supported architectures: {', '.join(GPU_ARCHS)}."
        )
    return arch


def plp_attention_launcher(qk_dtype: str) -> Callable:
    """The launcher of the kernel that stores Q and K as `qk_dtype`: a function (q, k, v, out)
    that writes the full attention of q [B, S_q, H, HEAD_DIM] over k, v [B, S_k, H_kv,
    HEAD_DIM] into out (the shape of q), all contiguous BF16 on one CUDA device. Loads the
    kernel's modules."""
    match qk_dtype:
        case "nvfp4":
            from .nvfp4 import cute_dsl_fmha_plp_nvfp4_fwd as launcher
        case "fp6":
            from .plp_fp6_fp8 import cute_dsl_fmha_plp_fp6_fwd as launcher
        case "fp8":
            from .plp_fp6_fp8 import cute_dsl_fmha_plp_fp8_fwd as launcher
        case _:
            raise ValueError(f"PLP attention has no kernel that stores Q and K as {qk_dtype!r}.")
    return launcher
