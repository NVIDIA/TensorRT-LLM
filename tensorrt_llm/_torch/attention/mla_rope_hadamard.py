# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TRTLLM_MLA_ROPE_HADAMARD``: the RoPE part of the MLA keys and queries in a mixed basis.

With ``TRTLLM_MLA_ROPE_HADAMARD=1`` (experimental) the MLA RoPE kernels of the TRTLLM attention
backend (``cpp/tensorrt_llm/kernels/mlaKernels.cu``) multiply the 64 rotated RoPE coordinates of every
query head and of every key by one orthogonal matrix, an 8 x 8 Hadamard matrix scaled by 1 / sqrt(8)
over the coordinates {j, j + 8, ..., j + 56}, before they are stored or quantized. In exact arithmetic
the attention scores do not change, and the rounding error of an FP8 or NVFP4 KV cache is spread over
the head instead of falling on the few low-frequency coordinates that carry most of a score.

The kernels read the switch once per process, and ``mla_rope_hadamard_enabled`` asks them for that
value. Code of the built-in model implementations that applies the RoPE of the MLA keys or queries
without those kernels refuses to run with the switch (``reject_mla_rope_hadamard``). A Modeling V2
ModelCore decides for itself whether it follows the switch; one whose own RoPE kernels do not mix
has to be declined by its route while the switch is on.
"""

import functools

import torch

MLA_ROPE_HADAMARD_ENV = "TRTLLM_MLA_ROPE_HADAMARD"


@functools.cache
def mla_rope_hadamard_enabled() -> bool:
    """Whether ``TRTLLM_MLA_ROPE_HADAMARD`` is on, as the MLA RoPE kernels read it.

    Only ``1`` turns it on. The kernels read the environment once per process, and this returns
    their value, so Python and C++ agree whichever reads it first; a later change of the
    environment is seen by neither.
    """
    return bool(torch.ops.trtllm.mla_rope_hadamard_enabled())


def reject_mla_rope_hadamard(what: str) -> None:
    """Raise ``NotImplementedError`` under the switch: ``what`` applies the MLA RoPE without the mixing.

    Args:
        what: The layer, backend or cache that applies the RoPE of the MLA keys or queries outside the
            mixing kernels, as it should appear in the error.
    """
    if mla_rope_hadamard_enabled():
        raise NotImplementedError(
            f"{MLA_ROPE_HADAMARD_ENV}=1 is not supported by {what}, which applies the RoPE of the "
            "MLA keys or queries without the mixing"
        )
