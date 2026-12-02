# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MXFP8 activation quantize (swizzled scales) of the M3.1 context ModelCores' prefill GEMMs (dep2ctx, tp2ctx) on
rows no boundary quantized. The two ModelCores' copies differed only in their cells; each cell names its ModelCore."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize

__all__ = ["m31_ctx_mxfp8_quantize"]


class M31CtxMxfp8Quantize(Mxfp8Quantize):
    """The catalog's ``mxfp8_quantize`` (E4M3 data and UE8M0 scales per 32 elements, here always the 128x4 swizzled
    scale order and the 32-element alignment) on sm_107. Same arguments, contract and reference as the catalog entry.

    This target quantizes with it where a GEMM's input rows were not published by a boundary: the fused QKV GEMM +
    producer (A1, above 1024 rows) and its GEMM-only form under a breakable capture (K = hidden 6144), and the pinned
    cuBLASLt projections (o_proj K = 8192, the shared expert's down K = 3072, the dense MLP's down K = 12288).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep2ctx (attention DP): the fused QKV GEMM's smallest step (1025 rows, hidden 6144)",
            spec=dict(shape=(1025, 6144), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
        Cell(
            why="dep2ctx (attention DP): a full prefill chunk into the fused QKV GEMM (8192 rows)",
            spec=dict(shape=(8192, 6144), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
        Cell(
            why="dep2ctx (attention DP): o_proj's input on the pinned cuBLASLt GEMM (K 8192)",
            spec=dict(shape=(4096, 8192), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
        Cell(
            why="dep2ctx (attention DP): the dense MLP's down projection input (K 12288), the pinned band's first rows",
            spec=dict(shape=(1024, 12288), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
        Cell(
            why="tp2ctx (TP2): the fused QKV GEMM's smallest step (1025 rows, hidden 6144)",
            spec=dict(shape=(1025, 6144), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
        Cell(
            why="tp2ctx (TP2): a full prefill chunk into the fused QKV GEMM (8192 rows)",
            spec=dict(shape=(8192, 6144), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
        Cell(
            why="tp2ctx (TP2): o_proj's input on the pinned cuBLASLt GEMM (K 4096)",
            spec=dict(shape=(4096, 4096), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
        Cell(
            why="tp2ctx (TP2): the shared expert's down projection input (K 1536), the pinned band's first rows",
            spec=dict(shape=(1024, 1536), dtype=torch.bfloat16, swizzled=True, alignment=32),
        ),
    )


m31_ctx_mxfp8_quantize = M31CtxMxfp8Quantize()
