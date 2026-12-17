# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-time FP8 module installation for the H3 video decoder."""

from torch import nn


def prepare_fp8_decoder(
    decoder: nn.Module,
    *,
    mlp_tile: tuple[int, int, int],
    q_tile: tuple[int, int, int],
) -> int:
    """Pack loaded weights and install FP8 modules before decoder compilation."""
    from ..kernels.vae_decoder_fp8 import convert_decoder_linears_fp8, set_tiles

    set_tiles(mlp=mlp_tile, q=q_tile)
    return convert_decoder_linears_fp8(decoder)
