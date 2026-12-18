# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-order summation of rank-major collective buffers."""

from typing import TYPE_CHECKING, cast

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import mpi_disabled

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

# Bound each rank-major AllGather buffer while amortizing collective launches for long prefills.
DETERMINISTIC_ALLREDUCE_CHUNK_BYTES = 128 << 20


@triton.jit
def _sum_rank_ordered_kernel(X, Y, N, RANKS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0, tl.float32)
    rank_stride = tl.cast(N, tl.int64)
    for rank in range(RANKS):
        value = tl.load(X + rank * rank_stride + offsets, offsets < N, other=0).to(tl.float32)
        accumulator = accumulator + value
    tl.store(Y + offsets, accumulator, offsets < N)


def allreduce_rank_ordered(
    input: torch.Tensor,
    mapping: "Mapping",
    chunk_bytes: int | None = None,
) -> torch.Tensor:
    """All-reduce `input` over the TP group with a fixed, rank-ordered sum.

    Each rank's contribution to an element is added in rank order in FP32,
    independent of the message size, the collective algorithm and the chunk
    size: chunking only bounds the transient gathered buffer, it never
    changes which additions an element sees. The returned tensor has the
    shape and dtype of `input`. `AllReduce.forward` calls this for MPI TP
    groups only. A TP group without MPI uses its configured all-reduce strategy.
    """
    group_name = mapping.tp_group_name if mpi_disabled() else None
    if chunk_bytes is None:
        chunk_bytes = DETERMINISTIC_ALLREDUCE_CHUNK_BYTES
    return torch.ops.trtllm.allreduce_rank_ordered(
        input, mapping.tp_group, mapping.tp_rank, group_name, chunk_bytes
    )


@torch.library.custom_op("trtllm::allreduce_rank_ordered", mutates_args=())
def _allreduce_rank_ordered(
    input: torch.Tensor, group: list[int], rank: int, group_name: str | None, chunk_bytes: int
) -> torch.Tensor:
    """Keep the number of collective calls inside the op for dynamic-shape compilation."""
    from .ops import _allgather

    flat = input.reshape(-1)
    chunk = max(1, chunk_bytes // (flat.element_size() * len(group)))
    output = torch.empty_like(flat)
    for start in range(0, flat.numel(), chunk):
        piece = flat[start : start + chunk]
        gathered = cast(torch.Tensor, _allgather(piece.view(1, -1), group, rank, group_name, dim=0))
        elements = piece.numel()
        _sum_rank_ordered_kernel[(triton.cdiv(elements, 256),)](
            gathered, output[start : start + elements], elements, len(group), 256, num_warps=4
        )
        del gathered
    return output.view(input.shape)


@_allreduce_rank_ordered.register_fake
def _(
    input: torch.Tensor, group: list[int], rank: int, group_name: str | None, chunk_bytes: int
) -> torch.Tensor:
    return torch.empty_like(input, memory_format=torch.contiguous_format)


@triton.jit
def _rms_norm_kernel(
    X,
    RESIDUAL,
    WEIGHT,
    BIAS,
    Y,
    RESIDUAL_OUT,
    H: tl.constexpr,
    EPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    value = tl.load(X + row * H + cols, mask, other=0)
    if HAS_BIAS:
        bias = tl.load(BIAS + cols, mask, other=0)
        value = (value.to(tl.float32) + bias.to(tl.float32)).to(X.dtype.element_ty)
    if HAS_RESIDUAL:
        residual = tl.load(RESIDUAL + row * H + cols, mask, other=0)
        value = (value.to(tl.float32) + residual.to(tl.float32)).to(X.dtype.element_ty)
        tl.store(RESIDUAL_OUT + row * H + cols, value, mask)
    value_f32 = value.to(tl.float32)
    variance = tl.sum(value_f32 * value_f32, axis=0) / H
    normalized = value_f32 * tl.rsqrt(variance + EPS)
    if HAS_WEIGHT:
        normalized = normalized * tl.load(WEIGHT + cols, mask, other=0).to(tl.float32)
    tl.store(Y + row * H + cols, normalized, mask)


def _contiguous_norm_operand(
    value: torch.Tensor | None, elements: int, device: torch.device, name: str
) -> torch.Tensor | None:
    if value is None:
        return None
    if value.device != device or value.numel() != elements:
        raise ValueError(
            f"{name} must have {elements} elements on {device}, got {value.numel()} on {value.device}"
        )
    return value.contiguous()


def rms_norm_after_allreduce(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the unquantized AllReduce epilogue without changing its rounding.

    Bias and residual additions each round to the input dtype before the
    FP32 RMS reduction. Residuals have one value per input element; weights
    and bias have one value per hidden dimension.
    """
    hidden = x.shape[-1]
    residual = _contiguous_norm_operand(residual, x.numel(), x.device, "residual")
    weight = _contiguous_norm_operand(weight, hidden, x.device, "weight")
    bias = _contiguous_norm_operand(bias, hidden, x.device, "bias")
    output = torch.empty_like(x)
    residual_out = torch.empty_like(x) if residual is not None else x
    if x.numel():
        rows = x.numel() // hidden
        _rms_norm_kernel[(rows,)](
            x,
            residual,
            weight,
            bias,
            output,
            residual_out,
            hidden,
            eps,
            residual is not None,
            weight is not None,
            bias is not None,
            triton.next_power_of_2(hidden),
            num_warps=4,
        )
    return output, residual_out
