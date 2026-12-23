# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact conversions between block and per-row UE8M0 weight scales."""

import torch


def block_scale_values(scale: torch.Tensor) -> torch.Tensor:
    """Decode raw UE8M0 bytes or convert typed multipliers to FP32."""
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.float8_e8m0fnu)
    return scale.float()


def ue8m0_codes(scale: torch.Tensor) -> torch.Tensor:
    """Return UE8M0 bytes from a scale grid without rounding the multipliers."""
    if scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        codes = scale.view(torch.uint8)
        if bool((codes == 255).any()):
            raise ValueError("UE8M0 scale contains NaN")
        return codes
    if scale.dtype != torch.float32:
        raise ValueError(f"Unsupported scale type {scale.dtype}")
    # log2 can round a value next to a power of two to an integer.
    mantissa, exponent = torch.frexp(scale)
    if not bool(((mantissa == 0.5) & (exponent >= -126) & (exponent <= 128)).all()):
        raise ValueError("Scales must be exact UE8M0 values")
    return (exponent + 126).to(torch.uint8)


def pack_k32_scales(blocks: torch.Tensor) -> torch.Tensor:
    """Pack uint8 [N/32, K/32] codes into MN-major int32 [N, K/128] for DeepGEMM."""
    if blocks.ndim != 2 or blocks.dtype != torch.uint8 or blocks.shape[1] % 4:
        raise ValueError("Expected 32x32 UE8M0 blocks with K divisible by 128")
    words = blocks.contiguous().view(torch.int32)
    return words.t().repeat_interleave(32, dim=1).t()


def k32_shared_piece(
    gate_up: torch.Tensor,
    gate_up_sf: torch.Tensor,
    down: torch.Tensor,
    down_sf: torch.Tensor,
    piece: int,
    pieces: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split a shared expert shard between its TP replicas for BF16 decode."""
    hidden, inter = down.shape
    if not 0 <= piece < pieces or inter % (32 * pieces):
        raise ValueError("The shared expert piece must align with the K32 scale grid")
    width = inter // pieces
    start = piece * width
    # The low-M down projection consumes 64 columns per step.
    pad = -width % 64
    gate_rows = slice(start, start + width)
    gate = gate_up.view(2, inter, hidden)[:, gate_rows]
    # A single packed column can be contiguous with a non-unit last stride.
    gate_words = gate_up_sf.view(2, inter, -1)[:, gate_rows]
    gate_sf = gate_words.flatten().view(torch.uint8).view(2, width, -1)
    down_codes = down_sf.flatten().view(torch.uint8).view(hidden, -1)
    down_codes = down_codes[:, start // 32 : (start + width) // 32]
    return (
        torch.nn.functional.pad(gate.view(torch.uint8), (0, 0, 0, pad))
        .flatten(0, 1)
        .view(gate_up.dtype),
        torch.nn.functional.pad(gate_sf, (0, 0, 0, pad), value=127).flatten(0, 1),
        torch.nn.functional.pad(down[:, gate_rows].view(torch.uint8), (0, pad)).view(down.dtype),
        torch.nn.functional.pad(down_codes, (0, pad // 32), value=127),
    )
