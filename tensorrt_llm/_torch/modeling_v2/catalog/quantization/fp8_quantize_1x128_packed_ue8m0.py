# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic 1x128 FP8 quantization with packed UE8M0 scales (`fp8_quantize_1x128_packed_ue8m0`)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

BLOCK = 128
E4M3_MAX = 448.0
AMAX_FLOOR = 1e-10
UE8M0_BIAS = 127
UE8M0_MAX_EXP = 127
BLOCKS_PER_WORD = 4


def scale_leading_dim(m: int) -> int:
    """Column stride of the MN-major packed int32 scale tensor: M rounded up to 4."""
    return (m + 3) // 4 * 4


def block_exponents(input: torch.Tensor) -> torch.Tensor:
    """`[M, ceil(K/128)]` int64 exponents `ceil(log2(amax / 448))` per 1x128 block."""
    m, k = input.shape
    nb = (k + BLOCK - 1) // BLOCK
    mag = input.float().abs()
    mag = torch.where(mag.isnan(), torch.zeros_like(mag), mag)
    mag = torch.nn.functional.pad(mag, (0, nb * BLOCK - k))
    amax = mag.reshape(m, nb, BLOCK).amax(dim=2).clamp(min=AMAX_FLOOR)
    mant, exp = torch.frexp(amax.double() / E4M3_MAX)
    e = torch.where(mant == 0.5, exp - 1, exp).long()
    return torch.where(amax.isinf(), UE8M0_MAX_EXP, e).clamp(max=UE8M0_MAX_EXP)


def pack_r128c4_scales(exponents: torch.Tensor) -> torch.Tensor:
    """Pack `[M, nb]` signed exponents into 1-D `uint8` R128c4 scales (replicated x4 along K32)."""
    m, nb = exponents.shape
    pad_m = (m + 127) // 128 * 128
    # Output K32 blocks = nb * 4; pad_c in K128 words is nb (every K128 = 4 K32 slots).
    bytes_128 = torch.zeros((pad_m, nb), dtype=torch.uint8, device=exponents.device)
    bytes_128[:m, :] = (exponents + UE8M0_BIAS).to(torch.uint8)
    # Reshape [pad_m//128, 4 (m//32), 32 (m%32), nb, 4 (k32 replicate)] -> [pad_m//128, nb, 32, 4, 4].
    tiled = bytes_128.reshape(pad_m // 128, 4, 32, nb, 1).expand(-1, -1, -1, -1, 4)
    return tiled.permute(0, 3, 2, 1, 4).contiguous().reshape(-1)


def pack_mn_major_scales(exponents: torch.Tensor) -> torch.Tensor:
    """Pack `[M, nb]` exponents into DeepGEMM strided `[M, ceil(nb/4)]` int32 (`stride=(1, align4(M))`)."""
    m, nb = exponents.shape
    cols = (nb + BLOCKS_PER_WORD - 1) // BLOCKS_PER_WORD
    byte = torch.nn.functional.pad(exponents + UE8M0_BIAS, (0, cols * BLOCKS_PER_WORD - nb))
    words = byte.to(torch.uint8).reshape(m, cols, BLOCKS_PER_WORD).view(torch.int32).squeeze(-1)
    scale = torch.empty_strided(
        (m, cols), (1, scale_leading_dim(m)), dtype=torch.int32, device=exponents.device
    )
    scale.copy_(words)
    return scale


class Fp8Quantize1x128PackedUe8m0(OpWrapper):
    """Quantize a bf16 `[M, K]` matrix to e4m3 with packed power-of-two UE8M0 block scales.

    Per row `t` and 1x128 block `b`, `s = 2**ceil(log2(max(|x|, 1e-10) / 448))` and
    `codes[t, block] = e4m3(x / s)`.

    - `use_r128c4_layout=True` (default): returns `(codes [M, K], scales 1-D uint8)` in
      128x4 swizzled R128c4 K32-replicated layout (`K % 128 == 0`).
    - `use_r128c4_layout=False`: returns `(codes [M, K], scales [M, ceil(K/512)] int32)`
      with strided MN-major packing `(1, align4(M))` for DeepGEMM (`K % 16 == 0`).

    Fusion boundary: amax reduction, UE8M0 power-of-two rounding, e4m3 cast, and scale packing.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="MN-major DeepGEMM layout, non-multiple-of-4 rows (M=5, K=2048)",
            spec=dict(m=5, k=2048, use_r128c4_layout=False),
        ),
        Cell(
            why="MN-major DeepGEMM layout with partial trailing scale word (M=17, K=768)",
            spec=dict(m=17, k=768, use_r128c4_layout=False),
        ),
        Cell(
            why="MN-major DeepGEMM layout, prefill M=2048 x K=6144",
            spec=dict(m=2048, k=6144, use_r128c4_layout=False),
        ),
        Cell(
            why="R128c4 layout, single row decode M=1 x K=128",
            spec=dict(m=1, k=128, use_r128c4_layout=True),
        ),
        Cell(
            why="R128c4 layout, non-tile row count M=129 x K=640",
            spec=dict(m=129, k=640, use_r128c4_layout=True),
        ),
        Cell(
            why="R128c4 layout, prefill M=1024 x K=4096",
            spec=dict(m=1024, k=4096, use_r128c4_layout=True),
        ),
    )

    note = """
    Preconditions enforced by the op: SM100-family GPU; 2-D contiguous CUDA bfloat16 `input`;
    `K % 128 == 0` when `use_r128c4_layout=True`, `K % 16 == 0` when `False`.

    Silent hazards guarded in `is_valid`:
    - `input.shape[0] > 0`: `M == 0` with `use_r128c4_layout=False` fails inside the empty scale wrapper
    - `input.data_ptr() % 16 == 0`: the packed CUDA kernel uses vectorized loads and faults on
      misaligned pointers
    """

    def __call__(
        self,
        input: torch.Tensor,
        use_r128c4_layout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(input, use_r128c4_layout)

    def reference(
        self,
        input: torch.Tensor,
        use_r128c4_layout: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact `(codes, scale)` in either R128c4 (`uint8`) or MN-major (`int32`) layout."""
        _, k = input.shape
        e = block_exponents(input)
        s = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e)
        q = (input.double() / s.repeat_interleave(BLOCK, dim=1)[:, :k]).float()
        codes = q.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        scale = pack_r128c4_scales(e) if use_r128c4_layout else pack_mn_major_scales(e)
        return codes, scale

    def is_valid(
        self,
        input: torch.Tensor,
        use_r128c4_layout: bool = True,
    ) -> None:
        assert input.shape[0] > 0, "M must be positive (empty input fails in scale packing)"
        assert input.data_ptr() % 16 == 0, (
            f"input must be 16-byte aligned for vectorized loads; offset is {input.data_ptr() % 16}"
        )


fp8_quantize_1x128_packed_ue8m0 = Fp8Quantize1x128PackedUe8m0()
