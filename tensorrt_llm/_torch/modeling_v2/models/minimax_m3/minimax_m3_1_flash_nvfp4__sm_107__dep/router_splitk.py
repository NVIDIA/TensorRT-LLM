# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_SPLITK_REDUCE: the MoE gate's GEMM as its own split-K partials plus one many-CTA reduce launch.

The gate's stock GEMM (``cublas_mm(operand, split_weight.t())``, FP32 out) is cuBLASLt's split-K kernel followed by its
reduce launch, which adds the FP32 partial products of S contiguous K chunks in chunk order with a few CTAs; at the
decode rows that reduce sits on the step's critical path for longer than the work in it takes. Here one
``minimax_m31_router_fold_gemm`` launch writes the partials of the same S chunks (a strided-batched cuBLASLt GEMM) and
``minimax_m31_router_splitk_reduce`` adds them in the same order, one thread per logit: the logits are the stock gate's
bit for bit.

S is the stock GEMM's split count at that row count. ``calibrate`` finds it for 1 .. ``MAX_ROWS`` rows once, outside
graph capture: the S of ``SPLITS`` whose two-launch logits equal the stock GEMM's on three operand sets (plain,
wide-exponent and cancelling rows), else none and the row count keeps the stock GEMM. A row count not calibrated yet is
calibrated on its first call outside capture; under capture it keeps the stock GEMM.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from ..native import family_ops

#: Split counts the reduce launch adds (``routerSplitkReduceSplits``): the stock GEMM's at the decode rows.
SPLITS = (16, 32)
#: Row counts the item serves (the decode rows of a rank at EP8 up to the 128-token bucket).
MAX_ROWS = 128

# (device index, rows, K, experts) -> the split count of the stock GEMM, or None (no exact candidate).
_TABLE: Dict[Tuple[int, int, int, int], Optional[int]] = {}


def ops_built() -> bool:
    """Whether this build carries both launches."""
    return all(
        getattr(family_ops(), name, None) is not None
        for name in ("minimax_m31_router_fold_gemm", "minimax_m31_router_splitk_reduce")
    )


def _stock(operand: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.trtllm.cublas_mm(operand, weight.t(), bias=None, out_dtype=torch.float32)


def _two_launch(operand: torch.Tensor, weight: torch.Tensor, splits: int) -> torch.Tensor:
    rows = operand.shape[0]
    partials = torch.empty(
        (splits, rows, weight.shape[0]), dtype=torch.float32, device=operand.device
    )
    family_ops().minimax_m31_router_fold_gemm(operand, weight, partials)
    logits = torch.empty((rows, weight.shape[0]), dtype=torch.float32, device=operand.device)
    family_ops().minimax_m31_router_splitk_reduce(partials, logits, get_env_enable_pdl())
    return logits


def _operand_sets(device, rows: int, k: int, experts: int):
    gen = torch.Generator(device=device).manual_seed(7919 * rows + k)
    for kind in range(3):
        x = torch.randn(rows, k, device=device, generator=gen)
        w = torch.randn(experts, k, device=device, generator=gen) * 0.02
        if kind == 1:
            x = x * torch.exp2(
                torch.randint(-20, 21, (rows, k), device=device, generator=gen).float()
            )
            w = w * torch.exp2(
                torch.randint(-30, 7, (experts, k), device=device, generator=gen).float()
            )
        elif kind == 2:
            x[:, k // 2 : 2 * (k // 2)] = -x[:, : k // 2]
        yield x.to(torch.bfloat16).contiguous(), w.to(torch.bfloat16).contiguous()


def _calibrate_rows(device, rows: int, k: int, experts: int) -> Optional[int]:
    for splits in SPLITS:
        if k % (8 * splits) != 0:
            continue
        if all(
            torch.equal(_two_launch(x, w, splits), _stock(x, w))
            for x, w in _operand_sets(device, rows, k, experts)
        ):
            return splits
    return None


def calibrate(device, k: int, experts: int, max_rows: int = MAX_ROWS) -> Dict[int, Optional[int]]:
    """The split count per row count 1 .. ``max_rows`` for a [rows, k] x [experts, k] gate GEMM on ``device`` (None:
    the stock GEMM). Launches GEMMs and compares on the host: call it outside graph capture."""
    if not ops_built():
        return {}
    index = torch.device(device).index
    table = {}
    for rows in range(1, max_rows + 1):
        key = (index, rows, k, experts)
        if key not in _TABLE:
            _TABLE[key] = _calibrate_rows(device, rows, k, experts)
        table[rows] = _TABLE[key]
    return table


def _splits(operand: torch.Tensor, weight: torch.Tensor) -> Optional[int]:
    rows, k = operand.shape
    key = (operand.device.index, rows, k, weight.shape[0])
    if key not in _TABLE:
        if torch.cuda.is_current_stream_capturing():
            return None
        _TABLE[key] = _calibrate_rows(operand.device, rows, k, weight.shape[0])
    return _TABLE[key]


def logits(operand: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """The gate's logits ``cublas_mm(operand, weight.t())`` (FP32 [rows, experts]) by the two launches, bit for bit;
    None where the item does not serve the call (the caller runs the stock GEMM)."""
    if not ops_built():
        return None
    if (
        operand.dim() != 2
        or weight.dim() != 2
        or not 0 < operand.shape[0] <= MAX_ROWS
        or operand.shape[1] != weight.shape[1]
        or operand.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not (operand.is_contiguous() and weight.is_contiguous())
        or operand.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
        or operand.device != weight.device
    ):
        return None
    splits = _splits(operand, weight)
    if splits is None:
        return None
    return _two_launch(operand, weight, splits)


def status(table: Dict[int, Optional[int]]) -> str:
    """The engagement line of a ``calibrate`` table."""
    if not ops_built():
        return "not built (minimax_m31_router_splitk_reduce missing); the stock GEMM"
    exact = sorted(rows for rows, splits in table.items() if splits is not None)
    if not exact:
        return "no exact split count; the stock GEMM"
    counts = sorted({table[rows] for rows in exact})
    declined = sorted(set(table) - set(exact))
    return f"split counts {counts} at {len(exact)} of {len(table)} row counts (1..{max(table)})" + (
        f"; the stock GEMM at {declined[:8]}" if declined else ""
    )
