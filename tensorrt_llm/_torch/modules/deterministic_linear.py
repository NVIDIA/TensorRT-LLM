# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 linear with a fixed K reduction, independent of the token count.

``FORCE_DETERMINISTIC=1``, or ``FORCE_LINEAR_KERNEL_DETERMINISTIC=1`` for this
kernel alone, routes the BF16 GEMMs of ``Linear``, the LM head, the context
logits, the fused GDN input projection and the MoE routers that call
``use_deterministic_linear`` here. The small-batch router and projection
kernels of GPT-OSS and DeepSeek-V3 step aside for the same calls.

Two kernels compute the GEMM and give the same bits. DeepGEMM
``bf16_gemm_nt`` in its deterministic mode takes the calls it supports; the
Triton kernel below takes the rest (a strided weight, a K or N that DeepGEMM
refuses, a build without DeepGEMM). Both accumulate K in FP32 in a fixed
order, but their row tiles change with the token count. Equal bits across
token counts and between the two kernels therefore also need the Tensor Core
instructions of these tiles to round alike. The zero-tolerance tests pin that
on SM100 only, so the switches have no effect on other architectures.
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
    """One token count for each row tile of the Triton kernel."""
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


@functools.lru_cache(maxsize=1)
def _deep_gemm():
    """The vendored DeepGEMM, or None when this build has no BF16 GEMM in it."""
    try:
        from tensorrt_llm import deep_gemm
    except ImportError:
        return None
    return deep_gemm if hasattr(deep_gemm, "bf16_gemm_nt") else None


# (K, N, output dtype) of the GEMMs DeepGEMM refused. They stay on the Triton
# kernel for every token count.
_DEEP_GEMM_REFUSED: set[tuple[int, int, torch.dtype]] = set()


def _launch_deep_gemm(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], output: torch.Tensor
) -> bool:
    """Run the GEMM with DeepGEMM ``bf16_gemm_nt``; False when it does not take it.

    The deterministic mode keeps the GEMM off cuBLASLt. It is process-wide in
    DeepGEMM, so it is set before every call. The bias is added in FP32
    before rounding, as in the Triton kernel.

    DeepGEMM picks its tiles from M and N and compiles a kernel the first
    time it meets a tile layout. Without compiled dimensions the kernels are
    shared by every weight shape, so their number is bounded for the process;
    they are kept in the DeepGEMM disk cache.

    Args:
        x: ``[M, K]`` BF16 input.
        weight: ``[N, K]`` BF16 weight.
        bias: Optional ``[N]`` bias.
        output: Contiguous ``[M, N]`` output.
    """
    deep_gemm = _deep_gemm()
    if (
        deep_gemm is None
        or output.dtype not in (torch.bfloat16, torch.float32)
        or not weight.is_contiguous()
    ):
        return False
    key = (weight.shape[1], weight.shape[0], output.dtype)
    if key in _DEEP_GEMM_REFUSED:
        return False
    target = output
    if bias is not None and output.dtype != torch.float32:
        target = torch.empty(output.shape, device=output.device, dtype=torch.float32)
    deep_gemm.use_deterministic_algorithms(True)
    try:
        deep_gemm.bf16_gemm_nt(x.contiguous(), weight, target, compiled_dims="")
    except RuntimeError as error:
        _DEEP_GEMM_REFUSED.add(key)
        logger.warning(
            f"DeepGEMM does not take the BF16 GEMM with K={key[0]}, N={key[1]}, output "
            f"{output.dtype} ({str(error)[:200]}); it stays on the Triton kernel."
        )
        return False
    if bias is not None:
        target += bias
        if target is not output:
            output.copy_(target)
    return True


def _launch_triton(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], output: torch.Tensor
) -> None:
    """Run the GEMM with the Triton kernel; arguments as in ``_launch_deep_gemm``."""
    m, k = x.shape
    n = weight.shape[0]
    bm, bn = _row_tile(m)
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


def load_triton_kernels(weight: torch.Tensor, output_dtype: torch.dtype) -> None:
    """Launch the Triton kernel once per row tile for this weight and output dtype.

    A Triton variant is loaded on its first launch. A caller that must not
    meet a load failure while it serves calls this first: a GEMM that
    DeepGEMM does not take later then finds its kernel loaded.

    Args:
        weight: ``[N, K]`` BF16 weight on CUDA.
        output_dtype: Dtype of the outputs that will be written.
    """
    n, k = weight.shape
    for rows in row_counts_per_tile():
        x = torch.zeros((rows, k), dtype=weight.dtype, device=weight.device)
        output = torch.empty((rows, n), dtype=output_dtype, device=weight.device)
        _launch_triton(x, weight, None, output)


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
    if out is None:
        output = torch.empty((m, n), device=x.device, dtype=output_dtype or x.dtype)
    else:
        assert out.shape == (m, n) and out.is_contiguous()
        output = out
    if m and n and not _launch_deep_gemm(x, weight, bias, output):
        _launch_triton(x, weight, bias, output)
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
    """BF16 linear with FP32 accumulation of K in an order independent of M.

    Output tiles may vary with M. Bias is added before rounding to the output
    dtype.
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
