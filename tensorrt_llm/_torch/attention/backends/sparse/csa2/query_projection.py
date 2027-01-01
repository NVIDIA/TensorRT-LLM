# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 query projection with BF16 RoPE and speculative unit-scale FP8 output."""

from functools import cache
from typing import ClassVar, NamedTuple

import torch
import triton
import triton.language as tl

from tensorrt_llm import _jit_share as jit_share
from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    BuildStrategy,
    DistributedTuningStrategy,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
    autotune,
)
from tensorrt_llm._torch.modules.mxfp8_swapab import (
    alloc_tma_padded,
    cached_max_active_clusters,
    can_tma_pad_input,
    tma_padded_row_target,
)
from tensorrt_llm._utils import get_sm_version, is_blackwell_datacenter
from tensorrt_llm.logger import logger


@cache
def _kernel_type() -> type:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.dense_blockscaled_gemm_persistent import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    class QueryGemm(Sm100BlockScaledPersistentDenseGemmKernel):
        @cute.jit
        def wrapper_query(
            self,
            m: cutlass.Int64,
            n: cutlass.Int64,
            k: cutlass.Int64,
            sf_m: cutlass.Int64,
            sf_n: cutlass.Int64,
            sf_k: cutlass.Int64,
            cos_sin_rows: cutlass.Int64,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            sb: cute.Pointer,
            q: cute.Pointer,
            q_fp8: cute.Pointer,
            positions: cute.Pointer,
            cos_sin: cute.Pointer,
            alpha: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
            quantize: cutlass.Constexpr,
        ):
            a_tensor = cute.make_tensor(a, cute.make_ordered_layout((m, k, 1), order=(1, 0, 2)))
            b_tensor = cute.make_tensor(b, cute.make_ordered_layout((n, k, 1), order=(1, 0, 2)))
            sa_tensor = cute.make_tensor(
                sa, cute.make_ordered_layout((32, 4, sf_m, 4, sf_k, 1), order=(2, 1, 4, 0, 3, 5))
            )
            sb_tensor = cute.make_tensor(
                sb, cute.make_ordered_layout((32, 4, sf_n, 4, sf_k, 1), order=(2, 1, 4, 0, 3, 5))
            )
            q_tensor = cute.make_tensor(q, cute.make_ordered_layout((m, n, 1), order=(1, 0, 2)))
            quant_tensor = None
            if cutlass.const_expr(quantize):
                quant_tensor = cute.make_tensor(
                    q_fp8, cute.make_ordered_layout((m, n, 1), order=(1, 0, 2))
                )
            position_tensor = cute.make_tensor(positions, cute.make_layout((m,)))
            rope_tensor = cute.make_tensor(
                cos_sin, cute.make_ordered_layout((cos_sin_rows, 64), order=(1, 0))
            )
            self(
                a_tensor,
                b_tensor,
                sa_tensor,
                sb_tensor,
                q_tensor,
                alpha,
                max_active_clusters,
                stream,
                position_ids_tensor=position_tensor,
                cos_sin_cache_tensor=rope_tensor,
                q_fp8_tensor=quant_tensor,
            )

        @cute.jit
        def wrapper_query_fp8(
            self,
            m: cutlass.Int64,
            m_exec: cutlass.Int64,
            sf_m: cutlass.Int64,
            cos_sin_rows: cutlass.Int64,
            n: cutlass.Constexpr,
            k: cutlass.Constexpr,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            sb: cute.Pointer,
            shape: cute.Pointer,
            q_fp8: cute.Pointer,
            positions: cute.Pointer,
            cos_sin: cute.Pointer,
            amax: cute.Pointer,
            alpha: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            # ``m_exec`` sizes the TMA-aligned input/output tiles (e.g. 64 for M=48 on SM103),
            # while ``position_ids_tensor`` stays sized to the real token count ``m`` so padding
            # rows never read positions/cos_sin or contribute to ``q_amax``.
            self(
                cute.make_tensor(a, cute.make_ordered_layout((m_exec, k, 1), order=(1, 0, 2))),
                cute.make_tensor(b, cute.make_ordered_layout((n, k, 1), order=(1, 0, 2))),
                cute.make_tensor(
                    sa,
                    cute.make_ordered_layout(
                        (32, 4, sf_m, 4, k // 128, 1), order=(2, 1, 4, 0, 3, 5)
                    ),
                ),
                cute.make_tensor(
                    sb,
                    cute.make_ordered_layout(
                        (32, 4, n // 128, 4, k // 128, 1), order=(2, 1, 4, 0, 3, 5)
                    ),
                ),
                cute.make_tensor(shape, cute.make_ordered_layout((m_exec, n, 1), order=(1, 0, 2))),
                alpha,
                max_active_clusters,
                stream,
                position_ids_tensor=cute.make_tensor(positions, cute.make_layout((m,))),
                cos_sin_cache_tensor=cute.make_tensor(
                    cos_sin, cute.make_ordered_layout((cos_sin_rows, 64), order=(1, 0))
                ),
                q_fp8_tensor=cute.make_tensor(
                    q_fp8, cute.make_ordered_layout((m_exec, n, 1), order=(1, 0, 2))
                ),
                q_amax_tensor=(
                    cute.make_tensor(amax, cute.make_layout((1,))) if self.q_fp8_amax else None
                ),
            )

    return QueryGemm


_COMPILED = {}


def _check_query_inputs(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
) -> None:
    if (
        activation.ndim != 2
        or activation.shape[0] == 0
        or activation.shape[1] == 0
        or activation.shape[1] % 128
        or weight.ndim != 2
        or weight.shape[0] == 0
        or weight.shape[0] % 512
        or weight.shape[1] != activation.shape[1]
        or activation.dtype != torch.float8_e4m3fn
        or weight.dtype != activation.dtype
        or positions.shape != (activation.shape[0],)
        or positions.dtype not in (torch.int32, torch.int64)
        or cos_sin.dtype != torch.float32
        or cos_sin.numel() % 64
        or alpha.dtype != torch.float32
        or alpha.numel() != 1
        or activation_scale.dtype != torch.uint8
        or weight_scale.dtype != torch.uint8
        or any(
            not value.is_cuda or value.device != activation.device or not value.is_contiguous()
            for value in (
                activation,
                activation_scale,
                weight,
                weight_scale,
                alpha,
                positions,
                cos_sin,
            )
        )
    ):
        raise ValueError(
            "CSA2 query fusion requires contiguous CUDA MXFP8 [M, K] / [heads * 512, K] "
            "inputs with 128-aligned K and GPT-J RoPE"
        )
    m, k = activation.shape
    if activation_scale.numel() != triton.cdiv(m, 128) * 128 * (
        k // 32
    ) or weight_scale.numel() != weight.shape[0] * (k // 32):
        raise ValueError("CSA2 query fusion requires CUTLASS-swizzled 128x4 MXFP8 scales")


def query_gemm_rope(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    quantize: bool,
    quant_q: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    tile: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project 512-channel MXFP8 query heads and apply their 64-channel GPT-J RoPE tails.

    ``alpha`` is the native linear layer's immutable unit MXFP8 alpha. Optional
    FP8 output uses scale one; ``fixup_fp8_query`` resolves the live context scale.
    ``out`` (contiguous BF16 [M, N]) receives Q when given.
    """
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    _check_query_inputs(
        activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin
    )
    m, k = activation.shape
    n = weight.shape[0]
    if quant_q is not None and (
        not quantize
        or quant_q.shape != (m, n)
        or quant_q.dtype != torch.float8_e4m3fn
        or quant_q.device != activation.device
        or not quant_q.is_contiguous()
    ):
        raise ValueError("CSA2 query fusion requires a contiguous FP8 output matching [M, N]")
    if out is not None and (
        out.shape != (m, n)
        or out.dtype != torch.bfloat16
        or out.device != activation.device
        or not out.is_contiguous()
    ):
        raise ValueError("CSA2 query fusion requires a contiguous BF16 output matching [M, N]")
    q = torch.empty((m, n), device=activation.device, dtype=torch.bfloat16) if out is None else out
    q_fp8 = quant_q
    if quantize and q_fp8 is None:
        q_fp8 = torch.empty((m, n), device=activation.device, dtype=torch.float8_e4m3fn)
    tile = tile or ((128, 128) if m <= 128 else (256, 256))
    cluster = (tile[0] // 128, 1)
    key = (activation.device.index, tile, positions.dtype, alpha.ndim, quantize)
    shape_args = (
        m,
        n,
        k,
        triton.cdiv(m, 128),
        triton.cdiv(n, 128),
        triton.cdiv(k // 32, 4),
        cos_sin.numel() // 64,
    )
    tensors = (
        activation,
        weight,
        activation_scale,
        weight_scale,
        q,
        q_fp8 if quantize else q,
        positions,
        cos_sin,
    )
    if key not in _COMPILED:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E8M0FNU,
            cutlass.BFloat16,
            cutlass.Float8E4M3FN,
            cutlass.Int32 if positions.dtype == torch.int32 else cutlass.Int64,
            cutlass.Float32,
        )
        pointers = [
            make_ptr(
                dtype,
                tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16 if i != 6 else positions.element_size(),
            )
            for i, (tensor, dtype) in enumerate(zip(tensors, dtypes))
        ]
        kernel = _kernel_type()(32, tile, cluster, q_rope_fusion=True)
        active = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0])
        _COMPILED[key] = cute.compile(
            kernel.wrapper_query,
            *shape_args,
            *pointers,
            cute.runtime.from_dlpack(alpha),
            active,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            quantize,
            options="--opt-level 2 --enable-tvm-ffi",
        )
    _COMPILED[key](*shape_args, *(tensor.data_ptr() for tensor in tensors), alpha)
    return q, q_fp8


@triton.jit(do_not_specialize=["N"])
def _fixup_fp8_query(Q, QUANT_Q, SCALE, N: tl.int64, BLOCK: tl.constexpr):
    scale = tl.load(SCALE)
    if scale != 1.0:
        for block in range(tl.program_id(0), tl.cdiv(N, BLOCK), tl.num_programs(0)):
            offset = block * BLOCK + tl.arange(0, BLOCK)
            values = tl.load(Q + offset, offset < N, 0).to(tl.float32)
            quantized = (values * scale).to(tl.float8e4nv)
            tl.store(QUANT_Q + offset, quantized, offset < N)


def fixup_fp8_query(q: torch.Tensor, quant_q: torch.Tensor, quant_scale: torch.Tensor) -> None:
    """Requantize from BF16 only when the live scale differs from the epilogue's unit scale."""
    _fixup_fp8_query[(min(triton.cdiv(q.numel(), 1024), 1024),)](
        q, quant_q, quant_scale, q.numel(), 1024
    )


_FIXUP_PREWARMED: set[int] = set()


def prewarm_query_gemm_rope(
    device: torch.device,
    *,
    quantize: bool,
    positions_dtype: torch.dtype = torch.int32,
    fixup: bool = False,
) -> int:
    """Compile the 256x256 ``query_gemm_rope`` variant (and optional FP8 fixup) once per device.

    ``query_gemm_rope`` keys its CuTe cache on ``(device, tile, positions.dtype, alpha.ndim,
    quantize)`` rather than M/N/K, and ``_fixup_fp8_query`` does not specialize on ``N``, so
    one minimal 256-row launch warms every >= 1024-token serving step using that variant.
    Returns the number of kernels compiled on this call.
    """
    if torch.cuda.is_current_stream_capturing():
        return 0
    resolved_device = torch.device(device)
    device_index = (
        resolved_device.index if resolved_device.index is not None else torch.cuda.current_device()
    )
    resolved_device = torch.device("cuda", device_index)
    key = (device_index, (256, 256), positions_dtype, 1, quantize)
    need_gemm = key not in _COMPILED
    need_fixup = fixup and device_index not in _FIXUP_PREWARMED
    if not need_gemm and not need_fixup:
        return 0
    compiled = 0
    with torch.cuda.device(resolved_device):
        query: torch.Tensor | None = None
        quant_query: torch.Tensor | None = None
        if need_gemm:
            num_rows, out_dim, in_dim = 256, 512, 128
            activation = torch.zeros(
                (num_rows, in_dim), dtype=torch.float8_e4m3fn, device=resolved_device
            )
            activation_scale = torch.full(
                (triton.cdiv(num_rows, 128) * 128 * (in_dim // 32),),
                127,
                dtype=torch.uint8,
                device=resolved_device,
            )
            weight = torch.zeros(
                (out_dim, in_dim), dtype=torch.float8_e4m3fn, device=resolved_device
            )
            weight_scale = torch.full(
                (out_dim * (in_dim // 32),), 127, dtype=torch.uint8, device=resolved_device
            )
            alpha = torch.ones(1, dtype=torch.float32, device=resolved_device)
            positions = torch.zeros(num_rows, dtype=positions_dtype, device=resolved_device)
            cos_sin = torch.zeros((1, 64), dtype=torch.float32, device=resolved_device)
            query, quant_query = query_gemm_rope(
                activation,
                activation_scale,
                weight,
                weight_scale,
                alpha,
                positions,
                cos_sin,
                quantize=quantize,
            )
            compiled += 1
        if need_fixup:
            if query is None or quant_query is None:
                query = torch.zeros((256, 512), dtype=torch.bfloat16, device=resolved_device)
                quant_query = torch.zeros(
                    (256, 512), dtype=torch.float8_e4m3fn, device=resolved_device
                )
            fixup_fp8_query(
                query, quant_query, torch.ones(1, dtype=torch.float32, device=resolved_device)
            )
            _FIXUP_PREWARMED.add(device_index)
            compiled += 1
    return compiled


def _max_active_clusters(cluster_size: int, device_index: int | None = None) -> int | None:
    dev = torch.cuda.current_device() if device_index is None else device_index
    return cached_max_active_clusters(dev, cluster_size)


# Rows from which 2-CTA 256x256 tiles beat 256x192 ones on GB300.
_FP8_QUERY_WIDE_TILE_MIN_ROWS = 4096  # 4K
# Up to this many rows one 128x256 tile per CTA beats two 128x128 tiles on SM100/SM103.
_FP8_QUERY_WIDE_N_MAX_ROWS = 64


def _fp8_query_tile(m: int, n: int = 0) -> tuple[int, int]:
    # Measured on GB300: with only the E4M3 output, 2-CTA 256x192 tiles beat 256x256 ones
    # from 129 to 3072 rows; from 257 to 384 rows, where a second 256-row tile is mostly
    # padding, 128x128 tiles beat both.
    if m <= _FP8_QUERY_WIDE_N_MAX_ROWS and n % 256 == 0 and is_blackwell_datacenter():
        return (128, 256)
    if m <= 128 or 256 < m <= 384:
        return (128, 128)
    return (256, 192) if m < _FP8_QUERY_WIDE_TILE_MIN_ROWS else (256, 256)


def fp8_query_single_tile_row(m: int) -> bool:
    """Whether ``fp8_query_gemm`` keeps ``m`` rows in one row of tiles.

    It then runs on the fewest clusters that finish in as many rounds as all of them.
    """
    return m <= _fp8_query_tile(m)[0]


CSA2_FP8_QUERY_AUTOTUNED_OP = "trtllm::csa2_fp8_query_gemm"
_COLD_L2_FLUSH_BYTES = 256 << 20  # 256 MiB


class _FP8QueryTactic(NamedTuple):
    tile: tuple[int, int]
    cluster: tuple[int, int]
    swizzle_size: int = 1
    raster_along_m: bool = True
    b_evict_first: bool = False
    early_pdl_mode: int = 0
    pdl_prefetch_b: int = 0
    min_rows: int = 1
    max_rows: int | None = None


QB_OUT_FEATURES, QB_IN_FEATURES = 32768, 1280

# SM107: from this many rows the 64-head Q-B with a unit alpha runs on the TMEM-A kernel (`qb_tmem_a_sm107`), which
# writes the K64 256x256 tile's E4M3 bytes (the 1024..2048-row form below) faster at every context-chunk size.
_SM107_TMEM_A_MIN_ROWS = 1024
# SM107 decode steps of this many rows (up to the context form) take the same kernel under PDL when the caller shares
# the step's RoPE rows (built per call, the table costs what the kernel saves at decode rows).
_SM107_TMEM_A_DECODE_MIN_ROWS = 768
# SM107 decode rows on the K64 MXFP8 MMA where it beats the autotuned K32 tactics: (first row, last row, tile, cluster).
_SM107_DECODE_QB_BANDS = (
    (17, 64, (128, 256), (1, 1)),
    (257, 384, (128, 256), (1, 1)),
)
# The most SM107 decode rows that release their dependents early: the decode steps of attention-DP ranks.
_SM107_DECODE_EARLY_RELEASE_MAX_ROWS = 256


def qb_rope_rows_used(m: int, n: int, k: int) -> bool:
    """Whether ``fp8_query_gemm(unit_alpha=True)`` of ``m`` rows over an ``[n, k]`` weight reads ``rope_rows`` (the
    SM107 TMEM-A kernel's rows: context steps from 1024 rows, decode steps from 768 given the step's shared rows)."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    return (
        IS_CUTLASS_DSL_RUBIN_AVAILABLE
        and get_sm_version() == 107
        and (n, k) == (QB_OUT_FEATURES, QB_IN_FEATURES)
        and m >= _SM107_TMEM_A_DECODE_MIN_ROWS
    )


def _sm107_decode_qb_band(m: int, n: int, k: int) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """``(tile, cluster)`` of the SM107 K64 Q-B decode band covering ``m`` rows, else None."""
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    if (n, k) != (QB_OUT_FEATURES, QB_IN_FEATURES) or not (
        IS_CUTLASS_DSL_RUBIN_AVAILABLE and get_sm_version() == 107
    ):
        return None
    for lo, hi, tile, cluster in _SM107_DECODE_QB_BANDS:
        if lo <= m <= hi:
            return tile, cluster
    return None


def _sm107_decode_early_pdl_mode(m: int, n: int, k: int) -> int:
    """``early_pdl_mode`` 1 (dependents launch after the TMA warp's last load) for an SM107 64-head Q-B decode step of
    at most `_SM107_DECODE_EARLY_RELEASE_MAX_ROWS` rows under PDL, else 0."""
    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    return int(
        TRTLLM_ENABLE_PDL
        and m <= _SM107_DECODE_EARLY_RELEASE_MAX_ROWS
        and (n, k) == (QB_OUT_FEATURES, QB_IN_FEATURES)
        and get_sm_version() == 107
    )


def qb_rope_rows(positions: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    """The SM107 TMEM-A Q-B kernel's RoPE operand: each row's 64 (cos, sin) values at its position, ``[16, M, 4]``
    float32. A step's layers that share the positions and the table can share it (``fp8_query_gemm(rope_rows=)``)."""
    m = positions.shape[0]
    return cos_sin.index_select(0, positions.long()).view(m, 16, 4).permute(1, 0, 2).contiguous()


# Curated Low-M / Mid-M / High-M FP8 Q-B persistent CuTe DSL tactics.
# Indices are stable for AutoTuner JSON cache serialization (append-only).
_FP8_QUERY_TACTICS: tuple[_FP8QueryTactic, ...] = (
    # Low-M (m <= 128)
    _FP8QueryTactic((128, 256), (1, 1), 1, True, True, 0, 0, min_rows=1, max_rows=128),
    _FP8QueryTactic((128, 256), (1, 1), 1, True, True, 1, 4, min_rows=1, max_rows=128),
    _FP8QueryTactic((128, 128), (1, 1), 1, True, True, 0, 0, min_rows=1, max_rows=128),
    _FP8QueryTactic((128, 128), (1, 1), 1, True, True, 1, 4, min_rows=1, max_rows=128),
    # Mid-M 1-CTA option (256 < m <= 384) and 2-CTA / 4-CTA High-M persistent schedules
    _FP8QueryTactic((128, 128), (1, 1), 1, True, False, 0, 0, min_rows=257, max_rows=384),
    _FP8QueryTactic((256, 192), (2, 1), 1, True, True, 0, 0, min_rows=129),
    _FP8QueryTactic((256, 192), (2, 1), 1, True, False, 0, 4, min_rows=129),
    _FP8QueryTactic((256, 256), (2, 1), 1, True, False, 0, 0, min_rows=129),
    _FP8QueryTactic((256, 256), (2, 1), 4, True, False, 0, 0, min_rows=1024),
    _FP8QueryTactic((256, 256), (2, 1), 8, False, False, 0, 0, min_rows=4096),
    _FP8QueryTactic((256, 192), (4, 1), 32, False, False, 0, 0, min_rows=4096),
    _FP8QueryTactic((256, 192), (2, 2), b_evict_first=True, min_rows=1024, max_rows=2048),
)
_HIGH_QUERY_TACTIC_INDEX = 11
_TMEM_A_TACTIC_INDEX = -2


def _zero_positions_pre_hook(inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    # Profiling inputs are allocated uninitialized; zero positions so cos_sin[pos] stays in bounds.
    out = list(inputs)
    out[5] = torch.zeros_like(inputs[5])
    return out


def _run_fp8_query_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    quant_q: torch.Tensor,
    amax: torch.Tensor | None,
    *,
    tile: tuple[int, int],
    cluster: tuple[int, int],
    swizzle_size: int = 1,
    raster_along_m: bool = True,
    b_evict_first: bool = False,
    early_pdl_mode: int = 0,
    pdl_prefetch_b: int = 0,
    use_sm107_mma: bool = False,
    output_padded_rows: int = 0,
    cache: dict | None = None,
) -> bool:
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    m, k = activation.shape
    n = weight.shape[0]
    active = _max_active_clusters(cluster[0] * cluster[1], activation.device.index)
    if active is None:
        logger.warning(
            "[CSA2] Skipping fp8_query_gemm during CUDA graph capture: occupancy not cached for "
            "cluster=%s shape=(m=%d, n=%d, k=%d)",
            cluster,
            m,
            n,
            k,
        )
        return False
    if cluster == (tile[0] // 128, 1) and m <= tile[0]:
        # With every row in one row of tiles, the fewest clusters that finish in as many rounds
        # leave the other SMs to the KV-cache write and staging running beside Q-B.
        tiles = triton.cdiv(n, tile[1])
        active = triton.cdiv(tiles, triton.cdiv(tiles, active))
    reclaim_sc = not use_sm107_mma
    wide_fp8_epi = not use_sm107_mma and tile[1] % 64 == 0 and n % 64 == 0
    store = cache if isinstance(cache, jit_share.SharedKernelCache) else _COMPILED
    # Keep ``active`` as the final key element (asserted by cluster-count unit tests).
    key = (
        "fp8",
        use_sm107_mma,
        amax is not None,
        activation.device.index,
        tile,
        cluster,
        swizzle_size,
        raster_along_m,
        b_evict_first,
        early_pdl_mode,
        pdl_prefetch_b,
        reclaim_sc,
        wide_fp8_epi,
        positions.dtype,
        n,
        k,
        active,
    )
    if key not in store and torch.cuda.is_current_stream_capturing():
        logger.warning(
            "[CSA2] Skipping fp8_query_gemm during CUDA graph capture: uncompiled kernel for "
            "tile=%s cluster=%s shape=(m=%d, n=%d, k=%d)",
            tile,
            cluster,
            m,
            n,
            k,
        )
        return False
    target_m = tma_padded_row_target(m)
    m_exec = (
        target_m
        if (
            not use_sm107_mma
            and target_m > m
            and output_padded_rows >= target_m
            and can_tma_pad_input(activation, target_m)
            and can_tma_pad_input(quant_q, target_m)
        )
        else m
    )
    shape_args = (m, m_exec, triton.cdiv(m_exec, 128), cos_sin.numel() // 64)
    tensors = (
        activation,
        weight,
        activation_scale,
        weight_scale,
        quant_q,
        quant_q,
        positions,
        cos_sin,
        positions if amax is None else amax,
    )
    if key not in store:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E8M0FNU,
            cutlass.BFloat16,
            cutlass.Float8E4M3FN,
            cutlass.Int32 if positions.dtype == torch.int32 else cutlass.Int64,
            cutlass.Float32,
            cutlass.Int32,
        )
        pointers = [
            make_ptr(
                dtype,
                tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=positions.element_size() if i == 6 else 4 if i == 8 else 16,
            )
            for i, (tensor, dtype) in enumerate(zip(tensors, dtypes))
        ]
        kernel = _kernel_type()(
            32,
            tile,
            cluster,
            swizzle_size=swizzle_size,
            raster_along_m=raster_along_m,
            q_rope_fusion=True,
            q_fp8_amax=amax is not None,
            q_fp8_only=True,
            use_sm107_mma=use_sm107_mma,
            reclaim_sc=reclaim_sc,
            b_evict_first=b_evict_first,
            wide_fp8_epi=wide_fp8_epi,
            early_pdl=early_pdl_mode > 0,
            early_pdl_mode=early_pdl_mode if early_pdl_mode > 0 else 1,
            pdl_prefetch_b=pdl_prefetch_b,
        )
        store[key] = cute.compile(
            kernel.wrapper_query_fp8,
            *shape_args,
            n,
            k,
            *pointers,
            cute.runtime.from_dlpack(alpha),
            active,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
    store[key](*shape_args, *(tensor.data_ptr() for tensor in tensors), alpha)
    return True


class FP8QueryGemmRunner(TunableRunner):
    """AutoTuner runner for the fused MXFP8 Q-B + GPT-J RoPE + FP8 output GEMM."""

    # Tune independently per rank so attention-DP ranks that take different Q branches never stall
    # on host collectives inside choose_one; agree_mxfp8_tactics() merges winners after warmup.
    tuning_config = TuningConfig(
        cold_l2_flush_bytes=_COLD_L2_FLUSH_BYTES,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
        build_strategy=BuildStrategy.SHARED,
        inputs_pre_hook=_zero_positions_pre_hook,
    )
    kernel_cache: ClassVar[dict] = _COMPILED
    primes_cached_tactics: ClassVar[bool] = True

    def __init__(
        self,
        with_amax: bool,
        positions_dtype: torch.dtype,
        *,
        high_tactic: bool = False,
        tmem_a: bool = False,
    ) -> None:
        self.with_amax = with_amax
        self.positions_dtype = positions_dtype
        self.high_tactic = high_tactic and not with_amax
        self.tmem_a = tmem_a and not with_amax

    def unique_id(self) -> tuple[bool, torch.dtype]:
        return (self.with_amax, self.positions_dtype)

    def tactic_space_key(self) -> tuple[str, ...] | None:
        if self.tmem_a:
            return ("sm103_tmem_a_qb",)
        return ("sm103_high_qb",) if self.high_tactic else None

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        activation, _, weight, _, _, _, _ = inputs
        m = activation.shape[0]
        n = weight.shape[0]
        valid: list[int] = []
        for idx, tactic in enumerate(_FP8_QUERY_TACTICS):
            if m < tactic.min_rows or (tactic.max_rows is not None and m > tactic.max_rows):
                continue
            if tactic.tile[1] == 256 and n % 256 != 0:
                continue
            if tactic.tile == (128, 256) and not is_blackwell_datacenter():
                continue
            if idx == _HIGH_QUERY_TACTIC_INDEX and not self.high_tactic:
                continue
            valid.append(idx)
        return valid + [_TMEM_A_TACTIC_INDEX] if self.tmem_a else valid

    def forward(
        self,
        inputs: list[torch.Tensor],
        *,
        tactic: int = -1,
        quant_q: torch.Tensor | None = None,
        amax: torch.Tensor | None = None,
        output_padded_rows: int = 0,
        early_pdl_mode: int = 0,
    ) -> bool:
        """``early_pdl_mode``: the PDL trigger of a tactic that has none of its own (launch timing only)."""
        activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin = inputs
        m = activation.shape[0]
        n = weight.shape[0]
        if quant_q is None:
            quant_q, output_padded_rows = alloc_tma_padded(
                m, n, dtype=torch.float8_e4m3fn, device=activation.device
            )
            if self.with_amax and amax is None:
                amax = torch.zeros(1, dtype=torch.int32, device=activation.device)
        if tactic == _TMEM_A_TACTIC_INDEX:
            from .qb_tmem_a_sm103 import run_qb_tmem_a_sm103

            if self.tmem_a and amax is None and run_qb_tmem_a_sm103(inputs, quant_q):
                return True
            tactic = -1
        if tactic == _HIGH_QUERY_TACTIC_INDEX and (not self.high_tactic or amax is not None):
            tactic = -1
        if tactic == -1:
            tile = _fp8_query_tile(m, n)
            cluster = (tile[0] // 128, 1)
            cfg = _FP8QueryTactic(tile, cluster, b_evict_first=(m <= 1408))
        else:
            cfg = _FP8_QUERY_TACTICS[tactic]
        if early_pdl_mode and not cfg.early_pdl_mode:
            cfg = cfg._replace(early_pdl_mode=early_pdl_mode)
        return _run_fp8_query_gemm(
            activation,
            activation_scale,
            weight,
            weight_scale,
            alpha,
            positions,
            cos_sin,
            quant_q,
            amax,
            tile=cfg.tile,
            cluster=cfg.cluster,
            swizzle_size=cfg.swizzle_size,
            raster_along_m=cfg.raster_along_m,
            b_evict_first=cfg.b_evict_first,
            early_pdl_mode=cfg.early_pdl_mode,
            pdl_prefetch_b=cfg.pdl_prefetch_b,
            output_padded_rows=output_padded_rows,
            cache=self.kernel_cache,
        )


def fp8_query_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    quant_q: torch.Tensor,
    amax: torch.Tensor | None = None,
    *,
    tile: tuple[int, int] | None = None,
    cluster: tuple[int, int] | None = None,
    output_padded_rows: int = 0,
    tune: bool | None = None,
    rope_rows: torch.Tensor | None = None,
    unit_alpha: bool = False,
    early_release: bool = False,
) -> bool:
    """``query_gemm_rope`` emitting only its unit-scale E4M3 Q, and optionally Q's amax.

    Writes ``static_quantize_e4m3_per_tensor(q, 1)`` into ``quant_q`` without storing
    ``q``. With ``amax`` (int32), also raises ``amax[0]`` (zero on entry) to the FP32 bits
    of ``amax(|q|)``. Returns False, writing nothing, while a graph capture would have to
    compile it.

    ``unit_alpha``: ``alpha`` is an immutable one, so SM107 may run the 64-head Q-B on its TMEM-A kernel (no alpha).
    ``rope_rows``: ``qb_rope_rows(positions, cos_sin)`` shared by a step's layers (built per call otherwise).
    ``early_release``: every reader of ``quant_q`` waits for this grid; SM107 decode Q-B releases dependents early.
    """
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    _check_query_inputs(
        activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin
    )
    m, k = activation.shape
    n = weight.shape[0]
    if (
        quant_q.shape != (m, n)
        or quant_q.dtype != torch.float8_e4m3fn
        or quant_q.device != activation.device
        or not quant_q.is_contiguous()
        or (
            amax is not None
            and (amax.dtype != torch.int32 or amax.device != activation.device or amax.numel() < 1)
        )
    ):
        raise ValueError("CSA2 FP8 query needs a contiguous E4M3 [M, N] output and an int32 word")
    decode = m < _SM107_TMEM_A_MIN_ROWS
    if (
        unit_alpha
        and amax is None
        and tile is None
        and cluster is None
        and qb_rope_rows_used(m, n, k)
        and (rope_rows is not None or not decode)
        and all(
            t.data_ptr() % 16 == 0
            for t in (activation, activation_scale, weight, weight_scale, quant_q)
        )
    ):
        from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

        from .qb_tmem_a_sm107 import qb_tmem_a_sm107_compiled, run_qb_tmem_a_sm107

        # Decode steps run under PDL with evict-first weights; dependents launch early only under early_release.
        forms = (
            {"use_pdl": True, "early_ld_mode": 2 if early_release else 0, "b_evict_first": True}
            if decode and TRTLLM_ENABLE_PDL
            else {}
        )
        if not torch.cuda.is_current_stream_capturing() or qb_tmem_a_sm107_compiled(
            m, activation.device.index, **forms
        ):
            rows = rope_rows if rope_rows is not None else qb_rope_rows(positions, cos_sin)
            if (
                rows.shape != (16, m, 4)
                or rows.dtype != torch.float32
                or not rows.is_contiguous()
                or rows.data_ptr() % 16
            ):
                raise ValueError(
                    "CSA2 FP8 query: rope_rows must be qb_rope_rows(positions, cos_sin)"
                )
            if run_qb_tmem_a_sm107(
                activation, activation_scale, weight, weight_scale, rows, quant_q, **forms
            ):
                return True
    band = (
        _sm107_decode_qb_band(m, n, k)
        if tile is None and cluster is None and amax is None
        else None
    )
    early = (
        _sm107_decode_early_pdl_mode(m, n, k)
        if early_release and tile is None and cluster is None
        else 0
    )
    if band is not None:
        return _run_fp8_query_gemm(
            activation,
            activation_scale,
            weight,
            weight_scale,
            alpha,
            positions,
            cos_sin,
            quant_q,
            amax,
            tile=band[0],
            cluster=band[1],
            early_pdl_mode=early,
            use_sm107_mma=True,
            output_padded_rows=output_padded_rows,
        )
    # SM107 runs the prefill-sized DS-V4.1 Q-B on its K64 MXFP8 MMA with 256x256 tiles.
    use_sm107_mma = (
        IS_CUTLASS_DSL_RUBIN_AVAILABLE
        and get_sm_version() == 107
        and 1024 <= m <= 2048
        and n == 32768
        and k == 1280
    )
    if use_sm107_mma or tile is not None or cluster is not None:
        resolved_tile = tile or ((256, 256) if use_sm107_mma else _fp8_query_tile(m, n))
        resolved_cluster = cluster or (resolved_tile[0] // 128, 1)
        return _run_fp8_query_gemm(
            activation,
            activation_scale,
            weight,
            weight_scale,
            alpha,
            positions,
            cos_sin,
            quant_q,
            amax,
            tile=resolved_tile,
            cluster=resolved_cluster,
            use_sm107_mma=use_sm107_mma,
            output_padded_rows=output_padded_rows,
        )
    sm103_qb = (
        amax is None
        and (n, k) == (QB_OUT_FEATURES, QB_IN_FEATURES)
        and torch.cuda.get_device_capability(activation.device) == (10, 3)
    )
    # Every multicast cluster needs two live M tiles.
    tmem_a = (
        sm103_qb
        and m >= 16384
        and triton.cdiv(m, 128) % 2 == 0
        and all(
            t.data_ptr() % 16 == 0
            for t in (activation, activation_scale, weight, weight_scale, quant_q, cos_sin)
        )
    )
    runner = FP8QueryGemmRunner(
        amax is not None, positions.dtype, high_tactic=sm103_qb and 1024 <= m <= 2048, tmem_a=tmem_a
    )
    if tune is None:
        from tensorrt_llm._torch.modules.linear import _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE

        tune = _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get() or AutoTuner.get().is_tuning_mode
    inputs = [activation, activation_scale, weight, weight_scale, alpha, positions, cos_sin]
    tuner = AutoTuner.get()
    if tune:
        with autotune(tune_mode=True, skip_dynamic_tuning_buckets=True, quiet=True):
            _, tactic = tuner.choose_one(
                CSA2_FP8_QUERY_AUTOTUNED_OP, [runner], runner.tuning_config, inputs
            )
    else:
        cached_runners: list[TunableRunner] = (
            [runner, FP8QueryGemmRunner(False, positions.dtype)] if tmem_a else [runner]
        )
        hit, _, tactic, _ = tuner.profiling_cache.search_cache(
            CSA2_FP8_QUERY_AUTOTUNED_OP,
            cached_runners,
            tuple(t.shape for t in inputs),
            runner.tuning_config,
            apply_map_to_tuning_buckets=False,
        )
        if not hit:
            tactic = -1
    return runner(
        inputs,
        tactic=tactic,
        quant_q=quant_q,
        amax=amax,
        output_padded_rows=output_padded_rows,
        early_pdl_mode=early,
    )


@triton.jit
def _rescale_fp8_query(QUANT_Q, SCALE, N, BLOCK: tl.constexpr):
    factor = tl.math.div_rn(1.0, tl.load(SCALE))
    if factor != 1.0:
        for block in range(tl.program_id(0), tl.cdiv(N, BLOCK), tl.num_programs(0)):
            offset = block * BLOCK + tl.arange(0, BLOCK)
            values = tl.load(QUANT_Q + offset, offset < N).to(tl.float32)
            tl.store(QUANT_Q + offset, (values * factor).to(tl.float8e4nv), offset < N)


def rescale_fp8_query(quant_q: torch.Tensor, scale: torch.Tensor) -> None:
    """Move unit-scale E4M3 Q to the live scale in place; nothing happens at a unit scale.

    The staging scale is a power of two whose exponent Q's amax caps, so the rescaled
    codes stay in range and every normal E4M3 code rescales exactly; only codes that
    were subnormal at the unit scale keep their coarser resolution.
    """
    _rescale_fp8_query[(min(triton.cdiv(quant_q.numel(), 4096), 1024),)](
        quant_q, scale, quant_q.numel(), 4096
    )
