# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE router above 128 rows (above 32 on sm103): the built-in CuTe BF16x3 router GEMM with split-K of at least 4.

The built-in model runs this kernel above 128 rows when ``MUSESPARK_OPEN_BF16X3_ROUTER`` is set
(``MuseSparkOpenMoE.router_logits``); the target calls it there unconditionally, so the
deployment switch is not needed. Same function, same arguments: ``bf16x3_router_gemm(x, w,
min_split_k=4) * scale``.

Where the band starts is per GPU (``MIN_ROWS_EXCLUSIVE_BY_SM``). On GB300 (sm103) it starts right
after the 3..32-row ``router_bf16x3``: there the built-in TF32x3 router (``_router_tensorcore_kernel``,
16-row tiles, the weight re-read per tile) is slower than this kernel at 40..128 rows, with the same
error against FP64 (max |error| / max |logit| about 2e-7, every row's top-8 set equal). On VR (sm107)
the band keeps its start above 128 rows.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

EXPERTS = 256
HIDDEN = 8192
#: The band starts above this many rows (below it the built-in tensor-core router and the
#: 3..32-row ``router_bf16x3`` run).
MIN_ROWS_EXCLUSIVE = 128
#: The band's start per GPU (SM version): sm103 right after the 3..32-row op, sm107 above 128 rows.
MIN_ROWS_EXCLUSIVE_BY_SM = {103: 32, 107: MIN_ROWS_EXCLUSIVE}
#: The built-in call's minimum split of the hidden dimension: long FP32 accumulation chains
#: are cut even when occupancy needs no split.
MIN_SPLIT_K = 4


def min_rows_exclusive(sm: int) -> int:
    """The band starts above this many rows on a GPU of SM version ``sm`` (``MIN_ROWS_EXCLUSIVE``
    off the table)."""
    return MIN_ROWS_EXCLUSIVE_BY_SM.get(int(sm), MIN_ROWS_EXCLUSIVE)


def device_sm(device=None) -> int:
    major, minor = torch.cuda.get_device_capability(device)
    return 10 * major + minor


class RouterBf16x3Large(OpWrapper):
    """``logits = (x @ w.T) * scale`` for more than 128 BF16 rows (32 on sm103) ``x [T, 8192]`` and the FP32
    router weight ``w [256, 8192]``; FP32 ``[T, 256]`` out.

    Fusion boundary: the pre-FFN norm producing ``x`` is before; the top-8 routing is after.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the sm103 band's first row count (5 DFlash requests: 40 rows start above it)",
            spec=dict(rows=33),
        ),
        Cell(why="an sm103 decode step of 8 requests (64 verify rows)", spec=dict(rows=64)),
        Cell(why="an sm103 decode step of 16 requests (128 verify rows)", spec=dict(rows=128)),
        Cell(why="the band's first row count", spec=dict(rows=129)),
        Cell(why="the prefill CUDA-graph bucket 256", spec=dict(rows=256)),
        Cell(
            why="the prefill CUDA-graph bucket 1792 (a 1,600-token context step)",
            spec=dict(rows=1792),
        ),
        Cell(why="the eager 8,000-token context step", spec=dict(rows=8000)),
    )

    note = """
    Bitwise the built-in ``router_logits`` above 128 rows with ``MUSESPARK_OPEN_BF16X3_ROUTER``
    set: the same CuTe kernel, the same ``min_split_k``, the same scale multiply; its test
    compares the two bit for bit. At 33..128 rows (the sm103 band only) it is that same
    expression, which the built-in model does not run there (it runs the TF32x3 router): not
    bitwise the built-in there, gated against FP64 like the 3..32-row op. \
The kernel's split-K count is chosen from the row count
    (``max(min_split_k, SMs / CTAs)``), so a row's logits change with the step's total rows
    (batch variance inside the band, the built-in's own) and differ from the 3..32-row
    ``router_bf16x3`` at FP32 rounding.
    """

    def __call__(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float
    ) -> torch.Tensor:
        from tensorrt_llm._torch.cute_dsl_kernels.blackwell.bf16x3_router_gemm import (
            bf16x3_router_gemm,
        )

        return bf16x3_router_gemm(hidden_states, weight, min_split_k=MIN_SPLIT_K) * scale

    def reference(
        self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float
    ) -> torch.Tensor:
        """FP64 product of the BF16 rows and the FP32 weight, times ``scale``, rounded to FP32 once."""
        return ((hidden_states.double() @ weight.double().t()) * scale).float()

    def is_valid(self, hidden_states: torch.Tensor, weight: torch.Tensor, scale: float) -> None:
        """Up to the device's band start (``min_rows_exclusive``: 128 rows, 32 on sm103) is another
        band's; the kernel takes dense BF16 rows and the dense FP32 weight of the checkpoint's widths."""
        rows = hidden_states.shape[0]
        start = min_rows_exclusive(device_sm(hidden_states.device))
        if rows <= start:
            raise ValueError(f"router_bf16x3_large is the band above {start} rows, got {rows}")
        if hidden_states.dtype != torch.bfloat16 or tuple(hidden_states.shape[1:]) != (HIDDEN,):
            raise ValueError(f"router_bf16x3_large takes BF16 [T, {HIDDEN}] rows")
        if weight.dtype != torch.float32 or tuple(weight.shape) != (EXPERTS, HIDDEN):
            raise ValueError(
                f"router_bf16x3_large takes the FP32 [{EXPERTS}, {HIDDEN}] router weight"
            )
        if not (hidden_states.is_contiguous() and weight.is_contiguous()):
            raise ValueError("router_bf16x3_large reads both operands as dense row-major")


router_bf16x3_large = RouterBf16x3Large()
