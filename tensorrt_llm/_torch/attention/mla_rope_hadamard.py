# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TRTLLM_MLA_ROPE_HADAMARD``: the RoPE part of the MLA keys and queries in a mixed basis.

With ``TRTLLM_MLA_ROPE_HADAMARD=1`` the MLA RoPE kernels of the TRTLLM attention backend
(``cpp/tensorrt_llm/kernels/mlaKernels.cu``) multiply the 64 rotated RoPE coordinates of every query
head and of every key by one orthogonal matrix, an 8 x 8 Hadamard matrix scaled by 1 / sqrt(8) over
the coordinates {j, j + 8, ..., j + 56}, before they are stored or quantized. The attention scores do
not change, and the rounding error of an FP8 or NVFP4 KV cache is spread over the head instead of
falling on the few low-frequency coordinates that carry most of a score.

The kernels read the switch once per process, and so does ``mla_rope_hadamard_enabled``. Code that
applies the RoPE of the MLA keys or queries without those kernels refuses to run with the switch
(``reject_mla_rope_hadamard``).
"""

import functools
import os

MLA_ROPE_HADAMARD_ENV = "TRTLLM_MLA_ROPE_HADAMARD"


@functools.cache
def mla_rope_hadamard_enabled() -> bool:
    """Whether ``TRTLLM_MLA_ROPE_HADAMARD`` is on; as for the C++ kernels, only ``1`` turns it on.

    The value is read on the first call and kept for the life of the process, as the kernels keep
    theirs.
    """
    return os.environ.get(MLA_ROPE_HADAMARD_ENV) == "1"


def reject_mla_rope_hadamard(path: str) -> None:
    """Raise ``NotImplementedError`` under the switch: ``path`` applies the MLA RoPE without the mixing.

    Args:
        path: What applies the RoPE of the MLA keys or queries outside the mixing kernels, as it
            should appear in the error.
    """
    if mla_rope_hadamard_enabled():
        raise NotImplementedError(
            f"{MLA_ROPE_HADAMARD_ENV}=1 is not supported by {path}, which applies the RoPE of the "
            "MLA keys or queries without the mixing"
        )
