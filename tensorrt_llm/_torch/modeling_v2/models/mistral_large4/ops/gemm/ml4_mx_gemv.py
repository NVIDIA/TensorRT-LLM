# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: mistral_large4/mistral_large_4_nvfp4__sm_107__tp/ops/gemm/ml4_mx_gemv.py
"""Mistral Large 4 low-M FP8 GEMV and fused SwiGLU on GB300 (SM103, 152 SMs).

Uses tcgen05 cluster DSMEM split-K reduction across ML4 TP4/TP8/TP16 FP8 linear projections
(``wq``, ``wo``, ``ix_wq_b``, ``dense0``, ``shared``) with ``locality_mode="none"`` and dual
weight-scale support: precomputed R128c4 ``uint8`` scales for ``M <= MAX_TOKENS`` and DeepGEMM
MN-major ``int32`` packed UE8M0 scales for ``M > MAX_TOKENS`` / unserved shapes.
"""

from __future__ import annotations

import threading
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.activation.flashinfer_silu_and_mul import (
    flashinfer_silu_and_mul as _silu_and_mul,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_scaling_fused_q import (  # noqa: E501
    ssmax_scaling_fused_q as _ssmax_fused_q,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    _per_element_scale,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (
    fp8_prequantized_swap_ab_gemm as _deepgemm_swap_ab,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0 as _fp8_quantize,
)

__all__ = [
    "MAX_TOKENS",
    "MMA_WIDTHS",
    "ML4_GEMV_CONFIGS",
    "ML4_GEMV_MAX_M",
    "ML4_PROJECTIONS",
    "Q_ABSORB_CONFIGS",
    "Q_ABSORB_MAX_TOKENS",
    "Ml4MxGemv",
    "Ml4MxGemvQAbsorb",
    "Ml4MxGemvSwiglu",
    "ar_push_tuple_from_lamport",
    "get_config",
    "ml4_mx_gemv",
    "ml4_mx_gemv_q_absorb",
    "ml4_mx_gemv_swiglu",
    "precompile",
    "precompile_q_absorb",
    "prepare_r128c4_weight_scale",
    "r128c4_to_deepgemm_weight_scale",
    "serves",
    "serves_q_absorb",
]

MAX_TOKENS = 48
MMA_WIDTHS = (8, 16, 32, 48)
_LOW_M_BOUNDARY = 8
_MID_M_BOUNDARY = 16
_MAX_SWIGLU_TOKENS = 8
_MAX_SWIGLU_TOKENS_SMALL_K = 16
_SWIGLU_SMALL_K = 768
_MAX_SWIGLU_K = 1536
_SMEM_LIMIT = 220 * 1024
_MAX_QUANT_ROUNDS = 18
_CONTIG = True
_NACC = 1
_A_TMEM = True
_ST_ASYNC = True

# Every ML4 TP4 / TP8 / TP16 FP8_PB_WO linear projection (N, K).
ML4_PROJECTIONS: dict[str, tuple[int, int]] = {
    # TP16 (world=16, 4 Q heads/rank, I_moe=384, I_dense=1536)
    "tp16_wq": (512, 6144),
    "tp16_wo": (6144, 512),
    "tp16_shared_gu": (768, 6144),
    "tp16_shared_dn": (6144, 384),
    "tp16_dense0_gu": (3072, 6144),
    "tp16_dense0_dn": (6144, 1536),
    # TP8 (world=8, 8 Q heads/rank, I_moe=768, I_dense=3072)
    "tp8_wq": (1024, 6144),
    "tp8_wo": (6144, 1024),
    "tp8_shared_gu": (1536, 6144),
    "tp8_shared_dn": (6144, 768),
    "tp8_dense0_gu": (6144, 6144),
    "tp8_dense0_dn": (6144, 3072),
    # Replicated across TP4/TP8/TP16
    "ix_wq_b": (4096, 6144),
    # TP4 (world=4, 16 Q heads/rank, I_moe=1536, I_dense=6144)
    "tp4_wq": (2048, 6144),
    "tp4_wo": (6144, 2048),
    "tp4_dense0_gu": (12288, 6144),
}

# (N, K) -> (split, ring, contig[, nacc, a_tmem, st_async]) tuned on GB300 (152 SMs) for M <= 8.
# TP4 dense0_gu (12288, 6144) is omitted so it stays on DeepGEMM (faster for M >= 4).
ML4_GEMV_CONFIGS: dict[tuple[int, int], tuple] = {
    # TP16
    (512, 6144): (16, 3, 1),
    (6144, 512): (1, 4, 1),
    (768, 6144): (8, 6, 0),
    (6144, 384): (1, 3, 0),
    (3072, 6144): (4, 12, 0),
    (6144, 1536): (4, 3, 0),
    # TP8
    (1024, 6144): (8, 4, 0),
    (6144, 1024): (2, 4, 0),
    (1536, 6144): (8, 4, 0),
    (6144, 768): (2, 3, 0),
    (6144, 6144): (2, 12, 0, 1, 0, 1),
    (6144, 3072): (2, 12, 0),
    # Replicated indexer wq_b
    (4096, 6144): (4, 8, 1),
    # TP4
    (2048, 6144): (4, 12, 0),
    (6144, 2048): (4, 4, 0),
}

# GB300 mid-M overrides for M > 8 (aligned with MMA_WIDTHS buckets 16/32/48).
_MID_M_CONFIGS: dict[tuple[int, int], tuple] = {
    (512, 6144): (8, 6, 1),
    (768, 6144): (8, 4, 0),
    (1024, 6144): (8, 6, 0),
    (2048, 6144): (4, 6, 1),
    (3072, 6144): (4, 6, 1),
    (4096, 6144): (4, 6, 1),
    (6144, 1536): (2, 6, 0),
    (6144, 3072): (2, 6, 0),
}

# GB300 high-M overrides for M > 16 (MMA_WIDTHS buckets 32/48).
_HIGH_M_CONFIGS: dict[tuple[int, int], tuple] = {
    (1536, 6144): (8, 6, 0),
    (6144, 2048): (2, 4, 0),
}

# Per-shape GB300 M cutoffs where tcgen05 GEMV strictly beats DeepGEMM.
ML4_GEMV_MAX_M: dict[tuple[int, int], int] = {
    (512, 6144): 48,
    (6144, 512): 48,
    (768, 6144): 48,
    (6144, 384): 48,
    (3072, 6144): 32,
    (6144, 1536): 32,
    (1024, 6144): 48,
    (6144, 1024): 48,
    (1536, 6144): 48,
    (6144, 768): 48,
    (6144, 6144): 16,
    (6144, 3072): 32,
    (4096, 6144): 32,
    (2048, 6144): 32,
    (6144, 2048): 32,
}

_LOCK = threading.Lock()
_COMPILED: dict[tuple, object] = {}
_PLACEHOLDERS: dict[tuple, torch.Tensor] = {}


# =============================================================================
# Dual weight-scale layout conversion (DeepGEMM MN-major int32 <-> R128c4 uint8).
# =============================================================================


def prepare_r128c4_weight_scale(packed: torch.Tensor, k: int) -> torch.Tensor:
    """MN-major int32 K128 scales -> R128c4 uint8 K32 scales, without requantization."""
    rows = packed.shape[0]
    exponents = packed.reshape(-1).view(torch.uint8).reshape(rows, -1)[:, : k // 128]
    k32 = exponents.repeat_interleave(4, dim=1)
    if k32.is_cuda:
        return torch.ops.trtllm.block_scale_interleave(k32)
    padded_rows = (rows + 127) // 128 * 128
    if padded_rows != rows:
        k32 = torch.nn.functional.pad(k32, (0, 0, 0, padded_rows - rows))
    cols = k32.shape[1]
    return (
        k32.reshape(padded_rows // 128, 4, 32, cols // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def r128c4_to_deepgemm_weight_scale(weight_scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """R128c4 uint8 K32 scales -> DeepGEMM MN-major int32 ``[N, ceil(K/512)]`` view."""
    padded_n = (n + 127) // 128 * 128
    k_blocks = k // 128
    exp_k128 = (
        weight_scale.view(torch.uint8)
        .reshape(padded_n // 128, k_blocks, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)[..., 0]
        .reshape(padded_n, k_blocks)[:n]
    )
    words = (k_blocks + 3) // 4
    pad = words * 4 - k_blocks
    if pad:
        exp_k128 = torch.nn.functional.pad(exp_k128, (0, pad))
    return (
        exp_k128.reshape(n, words, 4)
        .permute(1, 0, 2)
        .contiguous()
        .view(torch.int32)
        .reshape(words, n)
        .t()
    )


def _r128c4_weight_scales_fp32(scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Unswizzle R128c4 into logical fp32 ``[N, K/32]`` scales for reference computation."""
    padded_n = (n + 127) // 128 * 128
    columns = k // 32
    exponent = (
        scale.view(torch.uint8)
        .reshape(padded_n // 128, columns // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded_n, columns)[:n]
    )
    return (exponent.to(torch.int32) << 23).contiguous().view(torch.float32)


def _deepgemm_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_dg: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n, k = weight.shape
    dg_sf = (
        weight_scale_dg
        if weight_scale_dg is not None
        else r128c4_to_deepgemm_weight_scale(weight_scale, n, k)
    )
    codes, scale = _fp8_quantize(x)
    return _deepgemm_swap_ab(codes, scale, weight, dg_sf, torch.bfloat16, True)


def _reference_linear(
    input: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    codes, scale = _fp8_quantize.reference(input)
    m, k = input.shape
    n = weight.shape[0]
    activation = codes.float() * _per_element_scale(scale, m, k)
    weights = weight.float() * _r128c4_weight_scales_fp32(weight_scale, n, k).repeat_interleave(
        32, dim=1
    )
    with true_fp32_matmul():
        output = activation @ weights.t()
    return output.to(torch.bfloat16)


# =============================================================================
# Pure-Python host config & shape planning (CPU-testable).
# =============================================================================


def _mma_n(m: int) -> int:
    return next(w for w in MMA_WIDTHS if m <= w)


def _smem_bytes(ring: int, tiles: int, split: int, mma_n: int) -> int:
    return (
        ring * (128 * 128 + 512)
        + tiles * (mma_n * 128 + 512)
        + split * (128 // split) * (mma_n + 4) * 4
        + 1024
    )


def get_config(n: int, k: int, m: Optional[int] = None) -> Optional[tuple]:
    """Return ``(split, ring[, contig, ...])`` for an ML4 FP8 linear shape, or None."""
    if m is not None and m > _MID_M_BOUNDARY and (n, k) in _HIGH_M_CONFIGS:
        cfg = _HIGH_M_CONFIGS[(n, k)]
    elif m is not None and m > _LOW_M_BOUNDARY and (n, k) in _MID_M_CONFIGS:
        cfg = _MID_M_CONFIGS[(n, k)]
    else:
        cfg = ML4_GEMV_CONFIGS.get((n, k))
    if cfg is None or n % 128 != 0 or k % 128 != 0 or (k // 128) % cfg[0] != 0 or 128 % cfg[0] != 0:
        return None
    return cfg


def serves(
    n: int,
    k: int,
    m: int,
    *,
    x_bf16: bool = True,
    x_swiglu: bool = False,
    cfg: Optional[tuple] = None,
) -> bool:
    """Whether :data:`ml4_mx_gemv` / :data:`ml4_mx_gemv_swiglu` serves ``[M, K] x [N, K]^T``."""
    resolved = cfg or get_config(n, k, m)
    if resolved is None:
        return False
    split, ring = resolved[0], resolved[1]
    if not (0 < m <= MAX_TOKENS) or 128 % split != 0 or (k // 128) % split != 0:
        return False
    if cfg is None:
        if m > ML4_GEMV_MAX_M.get((n, k), MAX_TOKENS):
            return False
        max_swiglu_m = _MAX_SWIGLU_TOKENS_SMALL_K if k <= _SWIGLU_SMALL_K else _MAX_SWIGLU_TOKENS
        if x_swiglu and (m > max_swiglu_m or k > _MAX_SWIGLU_K):
            return False
    if x_swiglu and not x_bf16:
        return False
    tiles = (k // 128) // split
    mma_n = _mma_n(m)
    if x_bf16 and cfg is None and tiles * 4 * mma_n > _MAX_QUANT_ROUNDS * 128:
        return False
    return _smem_bytes(min(ring, tiles, 2), tiles, split, mma_n) <= _SMEM_LIMIT


# =============================================================================
# Runtime dispatch & precompilation.
# =============================================================================


def _arg(t: torch.Tensor, align: int = 16):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=t.dim() - 1)


def _placeholder_scales(k: int, device) -> torch.Tensor:
    key = ("sf", k, device)
    t = _PLACEHOLDERS.get(key)
    if t is None:
        t = _PLACEHOLDERS[key] = torch.zeros((k // 128) * 512, dtype=torch.uint8, device=device)
    return t


def _unpack_ssmax(
    ssmax: tuple,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, Optional[torch.Tensor]]:
    if len(ssmax) == 6:
        positions, ss_s, ss_b, tail, rope, rope_table = ssmax
        return positions, ss_s, ss_b, tail, bool(rope), rope_table
    if len(ssmax) == 5:
        positions, ss_s, ss_b, tail, rope = ssmax
        return positions, ss_s, ss_b, tail, bool(rope), None
    raise ValueError(f"ml4_mx_gemv: ssmax must be a 5- or 6-tuple, got length {len(ssmax)}")


def ar_push_tuple_from_lamport(
    workspace, *, ar_push: int = 1, max_tokens: Optional[int] = None
) -> Optional[tuple]:
    """Build a ``mode=1`` AR-push tuple from ML4's ``LamportWorkspace``, or None if unsupported."""
    mc = int(getattr(workspace, "multicast_base", 0) or 0)
    world = int(getattr(workspace, "world", 0))
    if mc == 0 or world not in (4, 8, 16):
        return None
    cap = workspace.max_rows if max_tokens is None else max_tokens
    return (mc, int(workspace.state.data_ptr()), int(workspace.rank), world, int(cap), ar_push, 1)


def _run(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    x_swiglu: bool = False,
    trigger_early: bool = True,
    cfg: Optional[tuple] = None,
    use_pdl: Optional[bool] = None,
    ar: Optional[tuple] = None,
    ssmax: Optional[tuple] = None,
    compile_only: bool = False,
) -> Optional[torch.Tensor]:
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    from ...kernels import _ml4_mx_gemv_dsl as dsl

    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16 != 0:
        return None
    m, k_in = x.shape
    k = k_in // 2 if x_swiglu else k_in
    n, w_k = weight.shape
    if w_k != k:
        return None

    resolved = cfg or get_config(n, k, m)
    if resolved is None or not serves(n, k, m, x_bf16=True, x_swiglu=x_swiglu, cfg=resolved):
        return None

    split, ring = resolved[0], resolved[1]
    contig = bool(resolved[2]) if len(resolved) > 2 else _CONTIG
    nacc = int(resolved[3]) if len(resolved) > 3 else _NACC
    a_tmem = bool(resolved[4]) if len(resolved) > 4 else _A_TMEM
    st_async = bool(resolved[5]) if len(resolved) > 5 else _ST_ASYNC
    if nacc != 1:
        return None

    tiles = (k // 128) // split
    ring = min(ring, tiles)
    mma_n = _mma_n(m)
    while ring > 2 and _smem_bytes(ring, tiles, split, mma_n) > _SMEM_LIMIT:
        ring -= 1
    if a_tmem and dsl.tmem_cols(ring, nacc, True, tiles, mma_n) > 512:
        a_tmem = False

    ar_ws, ar_flags, ar_rank, ar_mode, ar_push, ar_world, ar_maxt = (0, 0, 0, 0, 0, 1, 8)
    if ar is not None:
        if split > 4 or n % 8 != 0:
            raise ValueError(
                f"ml4_mx_gemv: fused allreduce requires split <= 4 and N % 8 == 0, got split={split}, n={n}"
            )
        if len(ar) == 7:
            ar_ws, ar_flags, ar_rank, ar_world, ar_maxt, ar_push, ar_mode = ar
        else:
            ar_ws, ar_flags, ar_rank, ar_world, ar_maxt, ar_push = ar
            ar_mode = 0
        if ar_push == 2:
            trigger_early = False

    (
        ssmax_pos_ptr,
        ssmax_s_ptr,
        ssmax_b_ptr,
        ssmax_tail_ptr,
        ssmax_s_st,
        ssmax_b_st,
        ssmax_tail_st,
        ssmax_tail_sh,
        ssmax_rope_ptr,
        ssmax_rope_max_pos,
        ssmax_mode,
        ssmax_pos_i64,
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False)
    if ssmax is not None:
        if ar_push > 0 or x_swiglu:
            raise ValueError("ml4_mx_gemv: ssmax epilogue cannot be combined with ar or x_swiglu")
        positions, ss_s, ss_b, tail, rope, rope_table = _unpack_ssmax(ssmax)
        heads = n // 128
        if (
            positions.dtype not in (torch.int32, torch.int64)
            or tuple(positions.shape) != (m,)
            or not positions.is_contiguous()
            or ss_s.dtype != torch.bfloat16
            or ss_b.dtype != torch.bfloat16
            or tuple(ss_s.shape) != (heads,)
            or tuple(ss_b.shape) != (heads,)
            or tail.dtype != torch.bfloat16
            or tuple(tail.shape) != (m, heads, 64)
            or tail.stride(2) != 1
        ):
            raise ValueError(
                "ml4_mx_gemv: invalid ssmax operands "
                f"(m={m}, heads={heads}, pos={tuple(positions.shape)}/{positions.dtype}, "
                f"s={tuple(ss_s.shape)}/{ss_s.dtype}, b={tuple(ss_b.shape)}/{ss_b.dtype}, "
                f"tail={tuple(tail.shape)}/{tail.stride()})"
            )
        if rope and rope_table is not None:
            if (
                rope_table.dim() != 2
                or rope_table.shape[1] != 64
                or rope_table.dtype != torch.float32
                or not rope_table.is_contiguous()
            ):
                raise ValueError("ml4_mx_gemv: rope_table must be contiguous fp32 [positions, 64]")
            ssmax_rope_ptr = int(rope_table.data_ptr())
            ssmax_rope_max_pos = int(rope_table.shape[0] - 1)
            ssmax_mode = 3
        else:
            ssmax_mode = 2 if rope else 1
        ssmax_pos_ptr = int(positions.data_ptr())
        ssmax_s_ptr = int(ss_s.data_ptr())
        ssmax_b_ptr = int(ss_b.data_ptr())
        ssmax_tail_ptr = int(tail.data_ptr())
        ssmax_s_st = int(ss_s.stride(0))
        ssmax_b_st = int(ss_b.stride(0))
        ssmax_tail_st = int(tail.stride(0))
        ssmax_tail_sh = int(tail.stride(1))
        ssmax_pos_i64 = positions.dtype == torch.int64

    use_pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)

    key = (
        n,
        k,
        split,
        ring,
        trigger_early,
        contig,
        nacc,
        a_tmem,
        st_async,
        True,  # x_bf16
        x_swiglu,
        ar_mode,
        ar_push,
        ar_world,
        ar_maxt,
        mma_n,
        ssmax_mode,
        ssmax_pos_i64,
        use_pdl,
    )

    dev = x.device
    y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    psf = _placeholder_scales(k, dev)

    w0 = weight.view(torch.uint8)
    wsf0 = weight_scale.view(torch.uint8).reshape(-1)

    tensor_args = (
        _arg(w0),
        _arg(wsf0),
        _arg(x.view(torch.uint8)),
        _arg(psf),
        _arg(y.view(-1)),
        _arg(x.view(torch.int32).reshape(-1)),
    )
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"ml4_mx_gemv must be precompiled before CUDA graph capture for shape ({m}, {n}, {k})"
            )
        with _LOCK:
            fn = _COMPILED.get(key)
            if fn is None:
                fn = _COMPILED[key] = cute.compile(
                    dsl.ml4_mx_gemv_jit,
                    *tensor_args,
                    m,
                    n,
                    k,
                    split,
                    ring,
                    trigger_early,
                    contig,
                    nacc,
                    a_tmem,
                    st_async,
                    True,
                    x_swiglu,
                    ar_ws,
                    ar_flags,
                    ar_rank,
                    ar_mode,
                    ar_push,
                    ar_world,
                    ar_maxt,
                    mma_n,
                    ssmax_pos_ptr,
                    ssmax_s_ptr,
                    ssmax_b_ptr,
                    ssmax_tail_ptr,
                    ssmax_s_st,
                    ssmax_b_st,
                    ssmax_tail_st,
                    ssmax_tail_sh,
                    ssmax_rope_ptr,
                    ssmax_rope_max_pos,
                    ssmax_mode,
                    ssmax_pos_i64,
                    use_pdl,
                    stream,
                )
    if not compile_only:
        fn(
            *tensor_args,
            m,
            ar_ws,
            ar_flags,
            ar_rank,
            ssmax_pos_ptr,
            ssmax_s_ptr,
            ssmax_b_ptr,
            ssmax_tail_ptr,
            ssmax_s_st,
            ssmax_b_st,
            ssmax_tail_st,
            ssmax_tail_sh,
            ssmax_rope_ptr,
            ssmax_rope_max_pos,
            stream,
        )
    return y


def precompile(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    m: int,
    *,
    x_swiglu: bool = False,
    use_pdl: Optional[bool] = None,
    ssmax_rope: Optional[bool] = None,
    ssmax_apply_rope: bool = False,
    ssmax_pos_dtype: torch.dtype = torch.int32,
    ar: Optional[tuple] = None,
) -> bool:
    """Compile the kernel for ``(weight.shape, m, options)`` ahead of CUDA-graph capture."""
    n, k = tuple(weight.shape)
    if not serves(n, k, m, x_bf16=True, x_swiglu=x_swiglu):
        return False
    dev = weight.device
    x = torch.zeros((m, 2 * k if x_swiglu else k), dtype=torch.bfloat16, device=dev)
    ssmax = None
    if ssmax_rope is not None:
        heads = n // 128
        pos = torch.zeros((m,), dtype=ssmax_pos_dtype, device=dev)
        ss_s = torch.zeros((heads,), dtype=torch.bfloat16, device=dev)
        ss_b = torch.ones((heads,), dtype=torch.bfloat16, device=dev)
        tail = torch.empty((m, heads, 64), dtype=torch.bfloat16, device=dev)
        if ssmax_rope and ssmax_apply_rope:
            rope_table = torch.zeros((1, 64), dtype=torch.float32, device=dev)
            ssmax = (pos, ss_s, ss_b, tail, True, rope_table)
        else:
            ssmax = (pos, ss_s, ss_b, tail, bool(ssmax_rope))
    out = _run(
        x,
        weight,
        weight_scale,
        x_swiglu=x_swiglu,
        use_pdl=use_pdl,
        ar=ar,
        ssmax=ssmax,
        compile_only=(ar is not None),
    )
    return out is not None


class Ml4MxGemv(OpWrapper):
    """ML4 low-M FP8 GEMV (1x128 quant + tcgen05 cluster split-K) on SM103.

    Dispatches by shape: uses the CuTe DSL cluster split-K GEMV when ``serves(...)`` holds, and
    falls back to DeepGEMM (``fp8_quantize_1x128_packed_ue8m0`` +
    ``fp8_prequantized_swap_ab_gemm``) for shapes past ``MAX_TOKENS``.
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="ML4 SM103 TP4 wq (2048x6144), M=4 (split=4)", spec=dict(m=4, n=2048, k=6144)),
        Cell(
            why="ML4 SM103 TP4 wq (2048x6144), M=32 (mid-M split=4 ring=6)",
            spec=dict(m=32, n=2048, k=6144),
        ),
        Cell(why="ML4 SM103 TP4 wo (6144x2048), M=8 (split=4)", spec=dict(m=8, n=6144, k=2048)),
        Cell(why="ML4 SM103 TP8 wq (1024x6144), M=4 (split=8)", spec=dict(m=4, n=1024, k=6144)),
        Cell(why="ML4 SM103 TP16 wq (512x6144), M=1 (split=8)", spec=dict(m=1, n=512, k=6144)),
        Cell(
            why="ML4 SM103 TP4 dense0_gu (12288x6144), M=4 (DeepGEMM fallback)",
            spec=dict(m=4, n=12288, k=6144),
        ),
        Cell(
            why="ML4 SM103 TP4 wq (2048x6144), M=64 (>MAX_TOKENS DeepGEMM fallback)",
            spec=dict(m=64, n=2048, k=6144),
        ),
    )

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        weight_scale_dg: Optional[torch.Tensor] = None,
        trigger_early: bool = True,
        cfg: Optional[tuple] = None,
        use_pdl: Optional[bool] = None,
        ar: Optional[tuple] = None,
        ssmax: Optional[tuple] = None,
    ) -> torch.Tensor:
        n, k = weight.shape
        m = input.shape[0]
        if serves(n, k, m, x_bf16=True, x_swiglu=False, cfg=cfg):
            out = _run(
                input,
                weight,
                weight_scale,
                trigger_early=trigger_early,
                cfg=cfg,
                use_pdl=use_pdl,
                ar=ar,
                ssmax=ssmax,
            )
            if out is None:
                raise RuntimeError(f"ml4_mx_gemv rejected served shape ({m}, {n}, {k})")
            return out
        if cfg is not None or ar is not None:
            raise ValueError(f"ml4_mx_gemv: unsupported shape (m={m}, n={n}, k={k})")
        out = _deepgemm_linear(input, weight, weight_scale, weight_scale_dg)
        if ssmax is not None:
            positions, ss_s, ss_b, tail, rope, rope_table = _unpack_ssmax(ssmax)
            q3 = out.view(m, n // 128, 128)
            _ssmax_fused_q(q3, positions, ss_s, ss_b, q3, tail, rope, rope_table=rope_table)
        return out

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        out = _reference_linear(input, weight, weight_scale)
        ssmax = kwargs.get("ssmax")
        if ssmax is not None:
            positions, ss_s, ss_b, _tail, rope, rope_table = _unpack_ssmax(ssmax)
            q3 = out.view(input.shape[0], weight.shape[0] // 128, 128)
            scaled, _ = _ssmax_fused_q.reference(
                q3, positions, ss_s, ss_b, q3, _tail, rope, rope_table=rope_table
            )
            return scaled.reshape(out.shape)
        return out

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        weight_scale_dg: Optional[torch.Tensor] = None,
        trigger_early: bool = True,
        cfg: Optional[tuple] = None,
        use_pdl: Optional[bool] = None,
        ar: Optional[tuple] = None,
        ssmax: Optional[tuple] = None,
    ) -> None:
        del weight_scale_dg, trigger_early, use_pdl
        assert input.dtype == torch.bfloat16 and input.dim() == 2 and input.is_contiguous(), (
            f"ml4_mx_gemv: input must be contiguous 2-D bf16, got {input.dtype} {tuple(input.shape)}"
        )
        assert input.data_ptr() % 16 == 0, "ml4_mx_gemv: input must be 16-byte aligned"
        m, k = input.shape
        n, w_k = weight.shape
        assert w_k == k, f"ml4_mx_gemv: weight K {w_k} != input K {k}"
        if cfg is not None or ar is not None:
            assert serves(n, k, m, x_bf16=True, x_swiglu=False, cfg=cfg), (
                f"ml4_mx_gemv: unsupported shape (m={m}, n={n}, k={k})"
            )
        if ssmax is not None:
            assert ar is None, "ml4_mx_gemv: ssmax and ar are mutually exclusive"
            positions, ss_s, ss_b, tail, _rope, rope_table = _unpack_ssmax(ssmax)
            heads = n // 128
            assert tuple(positions.shape) == (m,)
            assert tuple(ss_s.shape) == (heads,) and tuple(ss_b.shape) == (heads,)
            assert tuple(tail.shape) == (m, heads, 64) and tail.stride(2) == 1
            if rope_table is not None:
                assert (
                    rope_table.dim() == 2
                    and rope_table.shape[1] == 64
                    and rope_table.dtype == torch.float32
                    and rope_table.is_contiguous()
                )


class Ml4MxGemvSwiglu(OpWrapper):
    """Single-launch ``ml4_mx_gemv(silu_and_mul(gate_up), weight, weight_scale)`` (standard
    SwiGLU fused into the 1x128 FP8 quant + tcgen05 cluster split-K GEMV prologue), with
    shape-boundary fallback to :data:`flashinfer_silu_and_mul` + :data:`ml4_mx_gemv`."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 SM103 TP4 shared_dn (6144x1536) fused SwiGLU, M=4 (split=4)",
            spec=dict(m=4, n=6144, k=1536),
        ),
        Cell(
            why="ML4 SM103 TP4 shared_dn (6144x1536) M=32 (silu + GEMV fallback)",
            spec=dict(m=32, n=6144, k=1536),
        ),
        Cell(
            why="ML4 SM103 TP8 shared_dn (6144x768) fused SwiGLU, M=4 (split=2)",
            spec=dict(m=4, n=6144, k=768),
        ),
        Cell(
            why="ML4 SM103 TP16 shared_dn (6144x384) fused SwiGLU, M=4 (split=1)",
            spec=dict(m=4, n=6144, k=384),
        ),
        Cell(
            why="ML4 SM103 TP4 shared_dn (6144x1536) M=64 (>MAX_TOKENS DeepGEMM fallback)",
            spec=dict(m=64, n=6144, k=1536),
        ),
    )

    def __call__(
        self,
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        weight_scale_dg: Optional[torch.Tensor] = None,
        trigger_early: bool = True,
        cfg: Optional[tuple] = None,
        use_pdl: Optional[bool] = None,
        ar: Optional[tuple] = None,
    ) -> torch.Tensor:
        m, k_in = gate_up.shape
        k = k_in // 2
        n = weight.shape[0]
        if serves(n, k, m, x_bf16=True, x_swiglu=True, cfg=cfg):
            out = _run(
                gate_up,
                weight,
                weight_scale,
                x_swiglu=True,
                trigger_early=trigger_early,
                cfg=cfg,
                use_pdl=use_pdl,
                ar=ar,
            )
            if out is None:
                raise RuntimeError(f"ml4_mx_gemv_swiglu rejected served shape ({m}, {n}, {k})")
            return out
        if cfg is not None or ar is not None:
            raise ValueError(f"ml4_mx_gemv_swiglu: unsupported shape (m={m}, n={n}, k={k})")
        # MV2-EXCEPTION(op): shape-boundary fallback past MAX_TOKENS (or unconfigured shape)
        # executes flashinfer_silu_and_mul followed by ml4_mx_gemv (or DeepGEMM) in sequence.
        act = _silu_and_mul(gate_up)
        return ml4_mx_gemv(
            act, weight, weight_scale, weight_scale_dg=weight_scale_dg, use_pdl=use_pdl
        )

    def reference(
        self,
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        half = gate_up.shape[-1] // 2
        gate = gate_up[:, :half].float()
        up = gate_up[:, half:].float()
        act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
        return _reference_linear(act, weight, weight_scale)

    def is_valid(
        self,
        gate_up: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        weight_scale_dg: Optional[torch.Tensor] = None,
        trigger_early: bool = True,
        cfg: Optional[tuple] = None,
        use_pdl: Optional[bool] = None,
        ar: Optional[tuple] = None,
    ) -> None:
        del weight_scale_dg, trigger_early, use_pdl
        assert gate_up.dtype == torch.bfloat16 and gate_up.dim() == 2 and gate_up.is_contiguous(), (
            f"ml4_mx_gemv_swiglu: gate_up must be contiguous 2-D bf16, "
            f"got {gate_up.dtype} {tuple(gate_up.shape)}"
        )
        assert gate_up.data_ptr() % 16 == 0, "ml4_mx_gemv_swiglu: gate_up must be 16-byte aligned"
        m, k_in = gate_up.shape
        assert k_in % 2 == 0, f"ml4_mx_gemv_swiglu: gate_up width {k_in} must be even"
        k = k_in // 2
        n, w_k = weight.shape
        assert w_k == k, f"ml4_mx_gemv_swiglu: weight K {w_k} != gate_up K/2 {k}"
        if cfg is not None or ar is not None:
            assert serves(n, k, m, x_bf16=True, x_swiglu=True, cfg=cfg), (
                f"ml4_mx_gemv_swiglu: unsupported shape (m={m}, n={n}, k={k})"
            )


Q_ABSORB_MAX_TOKENS = 8
Q_ABSORB_CONFIGS: dict[tuple[int, int], tuple[int, int, int]] = {
    (512, 6144): (8, 6, 0),  # TP16: 4 heads x 8 = 32 CTAs (beats split=16 cluster overhead)
    (1024, 6144): (8, 4, 0),  # TP8: 8 heads x 8 = 64 CTAs (matches ML4_GEMV_CONFIGS)
    (2048, 6144): (4, 12, 0),  # TP4: 16 heads x 4 = 64 CTAs (matches ML4_GEMV_CONFIGS)
}
_Q_ABSORB_COMPILED: dict[tuple, object] = {}


def _q_absorb_smem_bytes(ring: int, tiles: int, split: int, is_rope: bool) -> int:
    nope = 64 if is_rope else 128
    kb_cols = 512 // split
    return (
        ring * (128 * 128)
        + ((ring * 512 + 1023) // 1024) * 1024
        + tiles * (8 * 128)
        + ((tiles * 512 + 1023) // 1024) * 1024
        + ((nope * kb_cols * 2 + 1023) // 1024) * 1024
        + nope * 16
        + split * (128 // split) * (8 + 4) * 4
        + (2048 if is_rope else 0)
        + 2048
    )


def serves_q_absorb(n: int, k: int, m: int, *, cfg: Optional[tuple] = None) -> bool:
    """Return True iff ``(m, n, k)`` is served by the fused ``wq + ssmax + rope + k_b`` kernel."""
    if m <= 0 or m > Q_ABSORB_MAX_TOKENS or n % 128 != 0 or k % 128 != 0:
        return False
    resolved = cfg or Q_ABSORB_CONFIGS.get((n, k))
    if resolved is None:
        return False
    split = int(resolved[0])
    if split not in (4, 8, 16) or (k // 128) % split != 0:
        return False
    tiles = (k // 128) // split
    return _q_absorb_smem_bytes(min(int(resolved[1]), tiles, 2), tiles, split, False) <= _SMEM_LIMIT


def _run_q_absorb(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    k_b: torch.Tensor,
    positions: torch.Tensor,
    ss_s: torch.Tensor,
    ss_b: torch.Tensor,
    out: torch.Tensor,
    is_rope: bool,
    rope_table: Optional[torch.Tensor] = None,
    *,
    cfg: Optional[tuple] = None,
    use_pdl: Optional[bool] = None,
    compile_only: bool = False,
) -> Optional[torch.Tensor]:
    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    from ...kernels import _ml4_mx_gemv_dsl as base_dsl
    from ...kernels import _ml4_mx_gemv_q_absorb_dsl as qa_dsl

    if x.dtype != torch.bfloat16 or x.dim() != 2 or not x.is_contiguous() or x.data_ptr() % 16 != 0:
        return None
    m, k = x.shape
    n, w_k = weight.shape
    if w_k != k or not serves_q_absorb(n, k, m, cfg=cfg):
        return None
    heads = n // 128
    nope = 64 if is_rope else 128
    if (
        k_b.dtype != torch.bfloat16
        or not k_b.is_contiguous()
        or tuple(k_b.shape) != (heads, nope, 512)
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or tuple(positions.shape) != (m,)
        or ss_s.dtype != torch.bfloat16
        or ss_b.dtype != torch.bfloat16
        or tuple(ss_s.shape) != (heads,)
        or tuple(ss_b.shape) != (heads,)
        or out.dtype != torch.bfloat16
        or tuple(out.shape) != (m, heads, 576)
        or out.stride(2) != 1
        or out.stride(0) % 8 != 0
        or out.stride(1) % 8 != 0
        or out.data_ptr() % 16 != 0
    ):
        return None
    rope_ptr = 0
    rope_max_pos = 0
    if is_rope:
        if (
            rope_table is None
            or rope_table.dim() != 2
            or rope_table.shape[1] != 64
            or rope_table.dtype != torch.float32
            or not rope_table.is_contiguous()
        ):
            return None
        rope_ptr = int(rope_table.data_ptr())
        rope_max_pos = int(rope_table.shape[0] - 1)

    resolved = cfg or Q_ABSORB_CONFIGS[(n, k)]
    split = int(resolved[0])
    tiles = (k // 128) // split
    ring = min(int(resolved[1]), tiles)
    while ring > 2 and _q_absorb_smem_bytes(ring, tiles, split, bool(is_rope)) > _SMEM_LIMIT:
        ring -= 1
    contig = bool(resolved[2]) if len(resolved) > 2 else _CONTIG
    a_tmem = bool(resolved[3]) if len(resolved) > 3 else _A_TMEM
    if a_tmem and base_dsl.tmem_cols(ring, 1, True, tiles, qa_dsl.Q_ABSORB_MMA_N) > 512:
        a_tmem = False
    pos_i64 = positions.dtype == torch.int64
    use_pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)

    key = (n, k, split, ring, contig, a_tmem, bool(is_rope), pos_i64, use_pdl)
    dev = x.device
    w0 = weight.view(torch.uint8)
    wsf0 = weight_scale.view(torch.uint8).reshape(-1)
    kb_u16 = k_b.view(torch.uint16).reshape(heads * nope, 512)
    x_words = x.view(torch.int32).reshape(-1)

    tensor_args = (_arg(w0), _arg(wsf0), _arg(kb_u16), _arg(x_words))
    scalar_args = (
        int(m),
        int(positions.data_ptr()),
        int(ss_s.data_ptr()),
        int(ss_b.data_ptr()),
        int(out.data_ptr()),
        int(ss_s.stride(0)),
        int(ss_b.stride(0)),
        int(out.stride(0)),
        int(out.stride(1)),
        rope_ptr,
        rope_max_pos,
    )
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    fn = _Q_ABSORB_COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"ml4_mx_gemv_q_absorb must be precompiled before CUDA graph capture for "
                f"shape ({m}, {n}, {k}, is_rope={is_rope})"
            )
        with _LOCK:
            fn = _Q_ABSORB_COMPILED.get(key)
            if fn is None:
                kernel_obj = qa_dsl.Ml4MxGemvQAbsorbKernel(
                    n_out=n,
                    k_in=k,
                    split=split,
                    ring=ring,
                    contig=contig,
                    a_tmem=a_tmem,
                    is_rope=bool(is_rope),
                    pos_i64=pos_i64,
                    use_pdl=bool(use_pdl),
                )
                fn = _Q_ABSORB_COMPILED[key] = cute.compile(
                    kernel_obj,
                    *tensor_args,
                    *scalar_args,
                    stream,
                )
    if not compile_only:
        fn(*tensor_args, *scalar_args, stream)
    return out


def precompile_q_absorb(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    is_rope: bool,
    *,
    pos_dtype: torch.dtype = torch.int32,
    use_pdl: Optional[bool] = None,
    cfg: Optional[tuple] = None,
) -> bool:
    """Precompile ``Ml4MxGemvQAbsorbKernel`` for ``(weight.shape, is_rope, pos_dtype)``."""
    n, k = tuple(weight.shape)
    if not serves_q_absorb(n, k, 1, cfg=cfg):
        return False
    dev = weight.device
    heads = n // 128
    nope = 64 if is_rope else 128
    x = torch.zeros((1, k), dtype=torch.bfloat16, device=dev)
    k_b = torch.zeros((heads, nope, 512), dtype=torch.bfloat16, device=dev)
    pos = torch.zeros((1,), dtype=pos_dtype, device=dev)
    ss_s = torch.zeros((heads,), dtype=torch.bfloat16, device=dev)
    ss_b = torch.ones((heads,), dtype=torch.bfloat16, device=dev)
    out = torch.empty((1, heads, 576), dtype=torch.bfloat16, device=dev)
    rope_table = torch.zeros((1, 64), dtype=torch.float32, device=dev) if is_rope else None
    res = _run_q_absorb(
        x,
        weight,
        weight_scale,
        k_b,
        pos,
        ss_s,
        ss_b,
        out,
        is_rope,
        rope_table,
        cfg=cfg,
        use_pdl=use_pdl,
        compile_only=True,
    )
    return res is not None


class Ml4MxGemvQAbsorb(OpWrapper):
    """Single-launch ``wq + SSMax + RoPE + q_nope @ k_b -> fused_q[M, H, 576]`` for M <= 8."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 SM103 TP8 wq+ssmax+rope+k_b RoPE M=4 (H=8, split=16)",
            spec=dict(m=4, heads=8, rope=True),
        ),
        Cell(
            why="ML4 SM103 TP8 wq+ssmax+rope+k_b RoPE M=8 (H=8, split=16)",
            spec=dict(m=8, heads=8, rope=True),
        ),
        Cell(
            why="ML4 SM103 TP8 wq+ssmax+k_b NoPE M=4 (H=8, split=16)",
            spec=dict(m=4, heads=8, rope=False),
        ),
        Cell(
            why="ML4 SM103 TP16 wq+ssmax+rope+k_b RoPE M=4 (H=4, split=16)",
            spec=dict(m=4, heads=4, rope=True),
        ),
        Cell(
            why="ML4 SM103 TP16 wq+ssmax+k_b NoPE M=8 (H=4, split=16)",
            spec=dict(m=8, heads=4, rope=False),
        ),
    )

    def __call__(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        k_b: torch.Tensor,
        positions: torch.Tensor,
        ss_s: torch.Tensor,
        ss_b: torch.Tensor,
        out: torch.Tensor,
        is_rope: bool,
        rope_table: Optional[torch.Tensor] = None,
        *,
        cfg: Optional[tuple] = None,
        use_pdl: Optional[bool] = None,
    ) -> torch.Tensor:
        res = _run_q_absorb(
            input,
            weight,
            weight_scale,
            k_b,
            positions,
            ss_s,
            ss_b,
            out,
            is_rope,
            rope_table,
            cfg=cfg,
            use_pdl=use_pdl,
        )
        if res is None:
            raise ValueError(
                f"ml4_mx_gemv_q_absorb: unsupported operands "
                f"(x={tuple(input.shape)}, w={tuple(weight.shape)}, k_b={tuple(k_b.shape)}, "
                f"is_rope={is_rope})"
            )
        return res

    def reference(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        k_b: torch.Tensor,
        positions: torch.Tensor,
        ss_s: torch.Tensor,
        ss_b: torch.Tensor,
        out: torch.Tensor,
        is_rope: bool,
        rope_table: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        m = input.shape[0]
        heads = weight.shape[0] // 128
        nope = 64 if is_rope else 128
        q = _reference_linear(input, weight, weight_scale).reshape(m, heads, 128)
        ref_out = torch.empty_like(out)
        scaled = torch.empty_like(q)
        _ssmax_fused_q(
            q,
            positions,
            ss_s,
            ss_b,
            scaled,
            ref_out[..., 512:],
            is_rope,
            rope_table=rope_table,
        )
        ref_out[..., :512].copy_(
            torch.bmm(scaled[..., :nope].float().transpose(0, 1), k_b.float())
            .transpose(0, 1)
            .to(torch.bfloat16)
        )
        return ref_out

    def is_valid(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        k_b: torch.Tensor,
        positions: torch.Tensor,
        ss_s: torch.Tensor,
        ss_b: torch.Tensor,
        out: torch.Tensor,
        is_rope: bool,
        rope_table: Optional[torch.Tensor] = None,
        *,
        cfg: Optional[tuple] = None,
        use_pdl: Optional[bool] = None,
    ) -> None:
        del weight_scale, use_pdl
        m, k = input.shape
        n, w_k = weight.shape
        assert w_k == k and serves_q_absorb(n, k, m, cfg=cfg)
        heads = n // 128
        nope = 64 if is_rope else 128
        assert tuple(k_b.shape) == (heads, nope, 512) and k_b.is_contiguous()
        assert tuple(out.shape) == (m, heads, 576) and out.stride(2) == 1
        assert tuple(positions.shape) == (m,)
        assert tuple(ss_s.shape) == (heads,) and tuple(ss_b.shape) == (heads,)
        if is_rope:
            assert rope_table is not None and rope_table.shape[1] == 64


ml4_mx_gemv = Ml4MxGemv()
ml4_mx_gemv_q_absorb = Ml4MxGemvQAbsorb()
ml4_mx_gemv_swiglu = Ml4MxGemvSwiglu()
