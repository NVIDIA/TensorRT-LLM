# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SWQ: the shared expert's SwiGLU-OAI activation written straight in MXFP8 for its down projection (a decode step of
9..32 rows: past the 1..8-row MoE engine, which folds the shared expert in), the kernel picked by rows: the family's
native ``minimax_m31_swiglu_oai_mxfp8_decode`` (one launch, no Triton on the decode graph) up to ``CPP_MAX_ROWS``
rows, the Triton ``m3_shared_swiglu_mxfp8`` above. Whether the native op serves this checkpoint (the build carries
it, the SwiGLU-OAI constants it hard-codes, an intermediate it takes) is decided once at load (``cpp_serves``)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....native import family_ops
from ....ops.activation.m3_shared_swiglu_mxfp8 import m3_shared_swiglu_mxfp8

#: The most rows the native producer takes here (two requests at draft length 7); Triton keeps 17..32.
CPP_MAX_ROWS = 16  # capacity: fixed: the native producer's rows
#: The native op (mv2_minimax_m3::minimax_m31_swiglu_oai_mxfp8_decode).
CPP_OP = "minimax_m31_swiglu_oai_mxfp8_decode"

# The TP8 shared expert's intermediate per rank (gate | up is 2 x 384 wide).
_I = 384


def cpp_serves(
    inter: int, limit: Optional[float], alpha: Optional[float], beta: Optional[float]
) -> bool:
    """Whether the native producer serves a down projection of intermediate ``inter`` at these SwiGLU constants (its
    swigluOaiBf16x2 is the limit 7 / alpha 1.702 / beta 1 sequence) in this build: decided once, at load."""
    return (
        (limit, alpha, beta) == (7.0, 1.702, 1.0)
        and inter % 32 == 0
        and inter <= 8192
        and hasattr(family_ops(), CPP_OP)
    )


class M3Swq(OpWrapper):
    """``silu_and_mul`` (SwiGLU-OAI) over ``gu = [g | u]`` (bf16 [M, 2I]) rounded to bf16, then MXFP8-quantized as
    ``trtllm::mxfp8_quantize(h, True)``: (E4M3 [M, I], UE8M0 scales in the 128x4-swizzled layout).

    Up to ``CPP_MAX_ROWS`` rows with ``cpp`` (``cpp_serves``, at load) and the native op's layout (contiguous columns,
    16-byte aligned start, rows at 16-byte strides of at least the full width): the native op with ``finite_code0``
    (every q and scale byte the Triton op's, padding and scale-code-0 blocks included). Otherwise the Triton op. Both
    are bit for bit ``reference`` (``m3_shared_swiglu_mxfp8.note``: a scale-code-0 block is kept finite)."""

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="native: the first SWQ row count (past the MoE engine's 8)",
            spec=dict(m=9, inter=_I, cpp=True),
        ),
        Cell(
            why="native: two DSpark verifies (16 rows, its last)",
            spec=dict(m=16, inter=_I, cpp=True),
        ),
        Cell(
            why="Triton: the first row past the native producer (17)",
            spec=dict(m=17, inter=_I, cpp=True),
        ),
        Cell(
            why="Triton: four DSpark verifies (32 rows, the decode bound)",
            spec=dict(m=32, inter=_I, cpp=True),
        ),
        Cell(
            why="Triton at 16 rows in a build without the native op",
            spec=dict(m=16, inter=_I, cpp=False),
        ),
    )

    note = """
    Bitwise to the two-kernel path (silu_and_mul, then mxfp8_quantize), q bytes and the scale bytes of the valid rows,
    on both producers (`m3_shared_swiglu_mxfp8.note`; the native op with finite_code0 is held to the Triton op byte for
    byte). `cpp` is decided at load; `__call__` looks nothing up.
    """

    def __call__(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        cpp: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows, inter = gu.shape[0], gu.shape[1] // 2
        if (
            cpp
            and rows <= CPP_MAX_ROWS
            and gu.stride(-1) == 1
            and (rows <= 1 or (gu.stride(0) % 8 == 0 and gu.stride(0) >= 2 * inter))
            and gu.data_ptr() % 16 == 0
        ):
            nb_pad = (inter // 32 + 3) // 4 * 4
            q = torch.empty(rows, inter, dtype=torch.float8_e4m3fn, device=gu.device)
            sf = torch.empty(
                (rows + 127) // 128 * 128 * nb_pad, dtype=torch.uint8, device=gu.device
            )
            getattr(family_ops(), CPP_OP)(gu, q, sf, True)
            return q, sf
        return m3_shared_swiglu_mxfp8(gu, limit, alpha, beta)

    def reference(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        cpp: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """silu_and_mul then mxfp8_quantize (``m3_shared_swiglu_mxfp8.reference``); ``cpp`` only says which kernel."""
        return m3_shared_swiglu_mxfp8.reference(gu, limit, alpha, beta)

    def is_valid(
        self,
        gu: torch.Tensor,
        limit: Optional[float],
        alpha: Optional[float],
        beta: Optional[float],
        cpp: bool,
    ) -> None:
        assert gu.dtype == torch.bfloat16 and gu.stride(-1) == 1, (
            "bf16 [M, 2I] with contiguous rows"
        )
        assert (gu.shape[1] // 2) % 32 == 0, "I must be a multiple of the 32-element MXFP8 block"


m3_swq = M3Swq()
