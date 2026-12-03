# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TRTLLM_MLA_ROPE_HADAMARD``: the RoPE part of the MLA keys and queries in a mixed basis.

With ``TRTLLM_MLA_ROPE_HADAMARD=1`` the MLA RoPE kernels of the TRTLLM attention backend
(``cpp/tensorrt_llm/kernels/mlaKernels.cu``) multiply the 64 rotated RoPE coordinates of every query
head and of every key by one orthogonal matrix, an 8 x 8 Hadamard matrix scaled by 1 / sqrt(8) over
the coordinates {j, j + 8, ..., j + 56}, before they are stored or quantized. The attention scores do
not change, and the rounding error of an FP8 or NVFP4 KV cache is spread over the head instead of
falling on the few low-frequency coordinates that carry most of a score.

The kernels read the switch once per process. Code that writes or reads the RoPE part of an MLA cache
with other kernels checks the switch here and refuses to run with it.
"""

import os

MLA_ROPE_HADAMARD_ENV = "TRTLLM_MLA_ROPE_HADAMARD"


def mla_rope_hadamard_enabled() -> bool:
    """Whether ``TRTLLM_MLA_ROPE_HADAMARD`` is on; as for the C++ kernels, only ``1`` turns it on."""
    return os.environ.get(MLA_ROPE_HADAMARD_ENV) == "1"
