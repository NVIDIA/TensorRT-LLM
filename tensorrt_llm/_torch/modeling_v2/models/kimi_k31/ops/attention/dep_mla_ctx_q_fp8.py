# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 latent query for GB300 DEP sparse MLA context attention."""

import torch

from ...kernels.attention.dep_mla_ctx_q_fp8 import fill_latent_fp8, fill_latent_fp8_and_pad_pe


def dep_mla_ctx_q_fp8(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Fill the 512 latent columns of the FP8 query; the context RoPE kernel fills its last 64."""
    fill_latent_fp8(dst, src)
    return dst


def dep_mla_ctx_q_fp8_and_pad_pe(
    dst: torch.Tensor, src: torch.Tensor, q_pe: torch.Tensor
) -> torch.Tensor:
    """Quantize the latent query and return its padded BF16 positional columns for context RoPE."""
    fill_latent_fp8_and_pad_pe(dst, src, q_pe)
    return src[..., 512:]
