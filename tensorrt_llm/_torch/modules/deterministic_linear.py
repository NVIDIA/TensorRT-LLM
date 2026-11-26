# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 linear with a fixed K reduction, independent of the token count.

``FORCE_DETERMINISTIC=1``, or ``FORCE_LINEAR_KERNEL_DETERMINISTIC=1`` for this
kernel alone, routes the BF16 GEMMs of ``Linear``, the LM head, the context
logits, the fused GDN input projection and the MoE routers that call
``use_deterministic_linear`` here. The small-batch router and projection
kernels of GPT-OSS and DeepSeek-V3 step aside for the same calls.

The K tile and the accumulation order are fixed, but the row tile changes with
the token count (16, 64 or 128 rows). Equal bits across token counts therefore
also need Triton to lower ``tl.dot`` for these tiles to Tensor Core
instructions that round alike. The zero-tolerance tests pin that on SM100
only, so the switches have no effect on other architectures.
"""

import functools
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

# Elements of K reduced per step, the same for every token count.
_K_TILE = 128
# (rows below which the tile applies, row tile, column tile), then the tile of
# every larger token count.
_SMALL_ROW_TILES = ((32, 16, 64), (256, 64, 64))
_LARGE_ROW_TILE = (128, 128)


def _row_tile(rows: int) -> tuple[int, int]:
    for limit, block_m, block_n in _SMALL_ROW_TILES:
        if rows < limit:
            return block_m, block_n
    return _LARGE_ROW_TILE


def row_counts_per_tile() -> tuple[int, ...]:
    """One token count for each row tile, so a caller can load every kernel
    variant of a weight before it serves."""
    return (1, *(limit for limit, _, _ in _SMALL_ROW_TILES))


# M only feeds the row masks, so one compiled variant serves every token count
# of a row tile.
@triton.jit(do_not_specialize=["M"])
def _linear_kernel(
    X,
    W,
    Y,
    BIAS,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SXM: tl.constexpr,
    SXK: tl.constexpr,
    SWN: tl.constexpr,
    SWK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    cols = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        inner = block * BK + k
        a = tl.load(
            X + rows[:, None] * SXM + inner[None, :] * SXK,
            (rows[:, None] < M) & (inner[None, :] < K),
            other=0,
        )
        b = tl.load(
            W + inner[:, None] * SWK + cols[None, :] * SWN,
            (inner[:, None] < K) & (cols[None, :] < N),
            other=0,
        )
        acc = tl.dot(a, b, acc)
    if HAS_BIAS:
        acc += tl.load(BIAS + cols, cols < N, other=0).to(tl.float32)[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


def _switches_from_environment() -> bool:
    return get_sm_version() == 100 and (
        os.getenv("FORCE_DETERMINISTIC", "0") == "1"
        or os.getenv("FORCE_LINEAR_KERNEL_DETERMINISTIC", "0") == "1"
    )


@functools.lru_cache(maxsize=1)
def deterministic_linear_enabled() -> bool:
    """Whether the environment selects the fixed K reduction on this GPU.

    The switches are read at the first call and kept for the process, so the
    GEMMs do not read the environment. A worker makes that call after it has
    replayed ``env_overrides``. A later change of the switches in the same
    process is not followed; ``warn_if_deterministic_linear_switch_changed``
    reports it. ``cache_clear()`` is for tests.
    """
    return _switches_from_environment()


def warn_if_deterministic_linear_switch_changed() -> None:
    """Warn when the environment no longer matches the value this process keeps.

    An executor calls this after it has replayed ``env_overrides``. The GEMMs
    of an LLM that is already serving must not change under it, so the first
    value stays.
    """
    if (
        deterministic_linear_enabled.cache_info().currsize
        and deterministic_linear_enabled() != _switches_from_environment()
    ):
        logger.warning(
            "FORCE_DETERMINISTIC / FORCE_LINEAR_KERNEL_DETERMINISTIC changed after this process "
            f"first read them; BF16 GEMMs keep the earlier setting ({deterministic_linear_enabled()}). "
            "Set the switches before the first LLM, or start a new process."
        )


def use_deterministic_linear(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``x @ weight.T`` runs ``deterministic_linear``.

    True when the switch is on (SM100 only), ``x`` is on CUDA and both tensors
    are BF16. Every caller asks here, so the condition is the same for all of
    them.
    """
    return (
        deterministic_linear_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
    )


def _launch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    output_dtype: Optional[torch.dtype],
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    shape = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    m, k = x.shape
    if weight.dim() != 2 or weight.shape[1] != k:
        raise ValueError(f"weight of shape {tuple(weight.shape)} does not match {k} input features")
    n = weight.shape[0]
    if bias is not None:
        if bias.shape != (n,):
            raise ValueError(
                f"bias of shape {tuple(bias.shape)} does not match {n} output features"
            )
        # The kernel reads the bias with unit stride.
        bias = bias.contiguous()
    bm, bn = _row_tile(m)
    if out is None:
        output = torch.empty((m, n), device=x.device, dtype=output_dtype or x.dtype)
    else:
        assert out.shape == (m, n) and out.is_contiguous()
        output = out
    if m and n:
        _linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x,
            weight,
            output,
            bias,
            m,
            n,
            k,
            *x.stride(),
            *weight.stride(),
            bm,
            bn,
            _K_TILE,
            bias is not None,
            num_warps=4,
            num_stages=3,
        )
    return output.view(*shape, n)


@torch.library.custom_op("trtllm::deterministic_linear", mutates_args=())
def _deterministic_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    output_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    return _launch(x, weight, bias, output_dtype, None)


@_deterministic_linear_op.register_fake
def _(x, weight, bias, output_dtype):
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=output_dtype or x.dtype)


def deterministic_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    output_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16 linear with FP32 accumulation and a fixed 128-element K tile.

    Output tiles may vary with M; the reduction tile and accumulation order
    are independent of M. Bias is added before rounding to the output dtype.
    Routers can retain FP32 accumulation through ``output_dtype``.

    Args:
        x: ``[..., K]`` BF16 input on CUDA, of any stride.
        weight: ``[N, K]`` BF16 weight, of any stride.
        bias: Optional ``[N]`` bias.
        output_dtype: Dtype of a new output; the dtype of ``x`` by default.
        out: Optional contiguous ``[M, N]`` buffer to write instead of a new
            tensor, with ``M`` the product of the leading dimensions of ``x``.
            Its dtype is the output dtype.

    Returns:
        ``[..., N]`` output; a view of ``out`` when it is given.
    """
    if out is None and torch.compiler.is_compiling():
        # One opaque node: a traced launch would clone the output on every
        # call and specialize the graph on the row-tile thresholds.
        return _deterministic_linear_op(x, weight, bias, output_dtype)
    return _launch(x, weight, bias, output_dtype, out)
