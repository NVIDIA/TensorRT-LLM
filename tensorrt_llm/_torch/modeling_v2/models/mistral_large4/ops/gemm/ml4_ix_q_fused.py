# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): SM103 152-SM specialization of
# mistral_large4/mistral_large_4_nvfp4__sm_107__tp/ops/gemm/ml4_ix_q_fused.py promoted to family
# level for SM103 TP/TEP/DEP while leaving sm_107__tp untouched.
"""Fused 1-launch Indexer Q projection for Mistral Large 4 on SM103 (GB300, 152 SMs).

Fuses the per-leader-layer indexer Q path into a single tcgen05 CuTe DSL launch (128 CTAs <= 152
SMs on GB300):

1. ``ix_q_input_norm`` — 2-pass cancellation-free Chan's parallel-variance FP32 LayerNorm over
   ``K = 6144`` with bf16 output rounding, parallelized across 32 threads/token (``M <= 4``) or
   16 threads/token (``M <= 8``) using SMEM-cached ``x`` and hidden behind weight TMA/TMEM staging.
2. ``ix_wq_b`` — ``[M, 6144] x [4096, 6144]^T`` FP8_PB_WO block-scaled GEMV (``N = 4096`` =
   ``32 heads x 128 head_dim``, so every ``CTA_M = 128`` N-tile maps 1:1 to one indexer head),
   supporting both cluster DSMEM reduction (``split in {4, 8}``) and cluster-free L2 partial
   reduction (``split in {4, 6, 8}``).
3. ``ssmax_indexer_q_side_fused`` — exact SSMax scaling (``s * log(pos + 1) + b`` with Cody-Waite
   exact ``logf``), interleaved RoPE / NoPE, NaN-propagating head amax, UE8M0 power-of-two FP8
   e4m3 quantization, and head-weight scaling (computing ``x @ wp^T`` inline on the otherwise idle
   warp 3 to decouple from side-stream ``wk_wp``, or reading external ``kw[:, 128:]``).

For ``M > MAX_TOKENS`` (8), falls back cleanly to ``layer_norm`` + :data:`ml4_mx_gemv` (which
itself uses tcgen05 GEMV for ``M <= 48`` and DeepGEMM for ``M > 48``) +
``ssmax_indexer_q_side_fused``.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Optional

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python host helpers work without torch
    torch = None  # type: ignore[assignment]

from ...kernels._ml4_ix_q_fused_dsl import build_dsl as _build_dsl

__all__ = [
    "CANDIDATE_CONFIGS",
    "DEFAULT_CONFIG",
    "DEFAULT_MAX_TOKENS",
    "HEADS",
    "HEAD_DIM",
    "K_IN",
    "MAX_TOKENS",
    "N_OUT",
    "ROPE_DIM",
    "IxQFusedConfig",
    "Ml4IxQFused",
    "exact_log_bf16_host",
    "get_config",
    "ml4_ix_q_fused",
    "precompile",
    "serves",
    "smem_bytes",
    "tmem_cols",
]

HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
N_OUT = HEADS * HEAD_DIM  # 4096
K_IN = 6144
CTA_M = 128
CTA_K = 128
MMA_INST_K = 32
K_BLOCKS = CTA_K // MMA_INST_K  # 4
K_TILES = K_IN // CTA_K  # 48
N_TILES = N_OUT // CTA_M  # 32
MMA_N = 8
MAX_TOKENS = 8
DEFAULT_MAX_TOKENS = 8
THREADS = 256
SF_ATOM_BYTES = 512
SF_ATOM_U16 = SF_ATOM_BYTES // 2
SF_COLS = 4
W_TILE_BYTES = CTA_M * CTA_K
A_COLS_PER_MMA = MMA_INST_K // 4
EVICT_FIRST = 0x12F0000000000000
_SMEM_LIMIT = 220 * 1024


@dataclass(frozen=True)
class IxQFusedConfig:
    """Launch geometry for :func:`ml4_ix_q_fused`."""

    reduce_mode: str  # "cluster" or "l2"
    split: int  # K-split factor dividing 48: {4, 8} for cluster, {4, 6, 8} for l2
    ring: int  # TMA weight pipeline stages
    contig: bool = False  # False = strided K-tiles, True = contiguous K-tiles
    a_tmem: bool = True  # Stage W in TMEM concurrently with LN + activation quant
    trigger_early: bool = False  # PDL early trigger (safe for cluster mode)


CANDIDATE_CONFIGS: tuple[IxQFusedConfig, ...] = (
    IxQFusedConfig("cluster", 4, 7, True, True, True),
    IxQFusedConfig("cluster", 4, 6, True, True, True),
    IxQFusedConfig("cluster", 4, 8, True, True, True),
    IxQFusedConfig("cluster", 4, 9, True, True, True),
    IxQFusedConfig("cluster", 4, 8, False, True, True),
    IxQFusedConfig("cluster", 4, 9, False, True, True),
    IxQFusedConfig("l2", 4, 11, False, True, False),
    IxQFusedConfig("l2", 6, 4, False, True, False),
    IxQFusedConfig("l2", 6, 6, False, True, False),
    IxQFusedConfig("l2", 6, 8, False, True, False),
    IxQFusedConfig("l2", 6, 4, False, False, False),
    IxQFusedConfig("l2", 8, 3, False, True, False),
    IxQFusedConfig("l2", 8, 3, False, False, False),
)

# 32 heads * split=4 = 128 CTAs <= 152 SMs on GB300 (single wave).
DEFAULT_CONFIG = IxQFusedConfig("cluster", 4, 7, True, True, True)

_LOCK = threading.Lock()
_COMPILED: dict[tuple, object] = {}
_WORKSPACES: dict[tuple, tuple] = {}
_PLACEHOLDERS: dict[tuple, object] = {}


# =============================================================================
# Pure-Python host planning, SMEM/TMEM sizing, and numerical verification helpers.
# =============================================================================


def _acc_cols(nacc: int = 1, mma_n: int = MMA_N) -> int:
    return max(16, nacc * mma_n)


def _a_col0(my_tiles: int, nacc: int = 1, mma_n: int = MMA_N) -> int:
    return (_acc_cols(nacc, mma_n) + (my_tiles + 1) * SF_COLS + 31) // 32 * 32


def tmem_cols(ring: int, my_tiles: int, a_tmem: bool = True, mma_n: int = MMA_N) -> int:
    """TMEM columns allocated per CTA (power of two)."""
    need = _acc_cols(1, mma_n) + 2 * ring * SF_COLS
    if a_tmem:
        need = _a_col0(my_tiles, 1, mma_n) + my_tiles * K_BLOCKS * A_COLS_PER_MMA
    cols = 32
    while cols < need:
        cols *= 2
    return cols


def smem_bytes(cfg: IxQFusedConfig, max_m: int = MAX_TOKENS) -> int:
    """Estimated per-CTA shared memory usage in bytes for ``cfg``."""
    my_tiles = K_TILES // cfg.split
    ring = min(cfg.ring, my_tiles)
    if cfg.reduce_mode == "cluster" and cfg.split > 1:
        mb = cfg.split * (CTA_M // cfg.split) * max_m * 4
        ln_cache = (max_m + 2) * my_tiles * 64 * 4
    else:
        mb = 0
        ln_cache = 0
    return (
        ring * (W_TILE_BYTES + SF_ATOM_BYTES)
        + my_tiles * (MMA_N * CTA_K + SF_ATOM_BYTES)
        + mb
        + ln_cache
        + 4096
    )


def get_config(cfg: Optional[IxQFusedConfig] = None) -> Optional[IxQFusedConfig]:
    """Validate and resolve a launch config for ``(N=4096, K=6144)``."""
    resolved = cfg if cfg is not None else DEFAULT_CONFIG
    if resolved.reduce_mode not in ("l2", "cluster"):
        return None
    if resolved.split <= 0 or K_TILES % resolved.split != 0:
        return None
    if resolved.reduce_mode == "cluster" and (
        resolved.split not in (4, 8) or CTA_M % resolved.split != 0
    ):
        return None
    if resolved.reduce_mode == "l2" and resolved.split < 1:
        return None
    my_tiles = K_TILES // resolved.split
    ring = min(max(2, resolved.ring), my_tiles)
    trig = resolved.trigger_early and resolved.reduce_mode == "cluster"
    cand = IxQFusedConfig(
        resolved.reduce_mode,
        resolved.split,
        ring,
        resolved.contig,
        resolved.a_tmem,
        trig,
    )
    while cand.ring > 2 and smem_bytes(cand) > _SMEM_LIMIT:
        cand = IxQFusedConfig(
            cand.reduce_mode,
            cand.split,
            cand.ring - 1,
            cand.contig,
            cand.a_tmem,
            cand.trigger_early,
        )
    if smem_bytes(cand) > _SMEM_LIMIT:
        return None
    if cand.a_tmem and tmem_cols(cand.ring, my_tiles, True) > 512:
        cand = IxQFusedConfig(
            cand.reduce_mode,
            cand.split,
            cand.ring,
            cand.contig,
            False,
            cand.trigger_early,
        )
    return cand


def serves(m: int, *, cfg: Optional[IxQFusedConfig] = None) -> bool:
    """Whether :data:`ml4_ix_q_fused` serves ``m`` tokens with the given config."""
    limit = MAX_TOKENS if cfg is not None else DEFAULT_MAX_TOKENS
    if not (0 < m <= limit):
        return False
    return get_config(cfg) is not None


def exact_log_bf16_host(pos: int) -> float:
    """Host mirror of the kernel's Cody-Waite FP32 ``log(pos + 1.0)`` helper."""
    import struct

    x = float(pos) + 1.0
    bits = struct.unpack("<i", struct.pack("<f", x))[0]
    adj = bits + 0x004AFB0D
    exp_i = (adj >> 23) - 127
    m_bits = (adj & 0x007FFFFF) + 0x3F3504F3
    m = struct.unpack("<f", struct.pack("<i", m_bits))[0]

    def f32(v: float) -> float:
        return struct.unpack("<f", struct.pack("<f", v))[0]

    u = f32(f32(m - 1.0) / f32(m + 1.0))
    s = f32(u * u)
    poly = f32(1.0 / 9.0)
    poly = f32(f32(s * poly) + f32(1.0 / 7.0))
    poly = f32(f32(s * poly) + f32(1.0 / 5.0))
    poly = f32(f32(s * poly) + f32(1.0 / 3.0))
    ef = f32(float(exp_i))
    ln2_hi = f32(0.693145751953125)
    ln2_lo = f32(1.428606765330187e-6)
    rem = f32(f32(f32(2.0 * u) * f32(s * poly)) + f32(ef * ln2_lo))
    return f32(f32(ef * ln2_hi) + f32(f32(2.0 * u) + rem))


# =============================================================================
# Runtime dispatch, workspace management, and OpWrapper.
# =============================================================================


def _arg(t: "torch.Tensor", align: int = 16):
    from cutlass.cute.runtime import from_dlpack

    return from_dlpack(t.detach(), assumed_align=align).mark_layout_dynamic(leading_dim=t.dim() - 1)


def _placeholder_i32(device) -> "torch.Tensor":
    key = ("i32", device)
    t = _PLACEHOLDERS.get(key)
    if t is None:
        t = _PLACEHOLDERS[key] = torch.zeros(16, dtype=torch.int32, device=device)
    return t  # type: ignore[return-value]


def _placeholder_bf16(device) -> "torch.Tensor":
    key = ("bf16", device)
    t = _PLACEHOLDERS.get(key)
    if t is None:
        t = _PLACEHOLDERS[key] = torch.zeros(64, dtype=torch.bfloat16, device=device)
    return t  # type: ignore[return-value]


def _placeholder_f32(device) -> "torch.Tensor":
    key = ("f32", device)
    t = _PLACEHOLDERS.get(key)
    if t is None:
        t = _PLACEHOLDERS[key] = torch.zeros(16, dtype=torch.float32, device=device)
    return t  # type: ignore[return-value]


def _get_l2_workspace(device, split: int) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    key = (device, split)
    ws = _WORKSPACES.get(key)
    if ws is None:
        with _LOCK:
            ws = _WORKSPACES.get(key)
            if ws is None:
                partials = torch.empty(
                    N_TILES * split * 8 * CTA_M, dtype=torch.float32, device=device
                )
                wp_partials = torch.empty(N_TILES * split * 8, dtype=torch.float32, device=device)
                counters = torch.zeros(N_TILES, dtype=torch.int32, device=device)
                ws = _WORKSPACES[key] = (partials, wp_partials, counters)
    return ws  # type: ignore[return-value]


def _run(
    x: "torch.Tensor",
    norm_weight: "torch.Tensor",
    norm_bias: "torch.Tensor",
    eps: float,
    weight: "torch.Tensor",
    weight_scale: "torch.Tensor",
    positions: "torch.Tensor",
    ssmax_s: "torch.Tensor",
    ssmax_b: "torch.Tensor",
    cos_sin: "torch.Tensor",
    head_weight_scale: float,
    q_fp8_out: "torch.Tensor",
    weights_out: "torch.Tensor",
    *,
    wp: Optional["torch.Tensor"] = None,
    kw_w: Optional["torch.Tensor"] = None,
    cfg: Optional[IxQFusedConfig] = None,
    use_pdl: Optional[bool] = None,
) -> bool:
    if torch is None:
        return False
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() != 2
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or x.shape[1] != K_IN
    ):
        return False
    m = x.shape[0]
    resolved = get_config(cfg)
    if resolved is None or not (0 < m <= MAX_TOKENS):
        return False
    if (
        norm_weight.dtype != torch.bfloat16
        or norm_bias.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
        or not norm_bias.is_contiguous()
        or norm_weight.numel() != K_IN
        or norm_bias.numel() != K_IN
    ):
        return False
    if (
        positions.dtype != torch.int32
        or positions.shape != (m,)
        or not positions.is_contiguous()
        or ssmax_s.dtype != torch.bfloat16
        or ssmax_b.dtype != torch.bfloat16
        or ssmax_s.shape != (HEADS,)
        or ssmax_b.shape != (HEADS,)
        or not ssmax_s.is_contiguous()
        or not ssmax_b.is_contiguous()
        or cos_sin.dtype != torch.float32
        or cos_sin.dim() != 2
        or cos_sin.shape[0] <= 0
        or cos_sin.shape[1] != ROPE_DIM
        or not cos_sin.is_contiguous()
        or q_fp8_out.dtype != torch.float8_e4m3fn
        or tuple(q_fp8_out.shape) != (m, HEADS, HEAD_DIM)
        or not q_fp8_out.is_contiguous()
        or q_fp8_out.data_ptr() % 4 != 0
        or weights_out.dtype != torch.float32
        or tuple(weights_out.shape) != (m, HEADS)
        or not weights_out.is_contiguous()
    ):
        return False

    inline_wp = wp is not None
    if inline_wp:
        if (
            wp.dtype != torch.bfloat16
            or tuple(wp.shape) != (HEADS, K_IN)
            or not wp.is_contiguous()
            or wp.data_ptr() % 16 != 0
        ):
            return False
    else:
        if (
            kw_w is None
            or kw_w.dtype != torch.bfloat16
            or tuple(kw_w.shape) != (m, HEADS)
            or kw_w.stride(1) != 1
        ):
            return False

    if tuple(weight.shape) != (N_OUT, K_IN) or not weight.is_contiguous():
        return False

    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute

    dev = x.device
    use_cluster = resolved.reduce_mode == "cluster"
    trigger_early = resolved.trigger_early
    max_m = 4 if m <= 4 else 8
    use_pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)

    key = (
        resolved.reduce_mode,
        resolved.split,
        resolved.ring,
        resolved.contig,
        resolved.a_tmem,
        trigger_early,
        inline_wp,
        max_m,
        use_pdl,
    )

    pi32 = _placeholder_i32(dev)
    pbf16 = _placeholder_bf16(dev)
    pf32 = _placeholder_f32(dev)

    w0 = weight.view(torch.uint8)
    wsf0 = weight_scale.view(torch.uint8).reshape(-1)
    if use_cluster:
        l2_p, l2_wp, l2_ctr = pf32, pf32, pi32
    else:
        l2_p, l2_wp, l2_ctr = _get_l2_workspace(dev, resolved.split)

    wp_arg = wp.view(torch.int32).reshape(-1) if inline_wp else pi32
    if inline_wp:
        kw_bf16_arg = pbf16
        kw_stride_i = 0
    else:
        kw_stride_i = int(kw_w.stride(0))
        flat_elems = (m - 1) * kw_stride_i + HEADS
        kw_bf16_arg = torch.as_strided(kw_w, (flat_elems,), (1,), kw_w.storage_offset())

    tensor_args = (
        _arg(w0),
        _arg(wsf0),
        _arg(x.view(torch.int32).reshape(-1)),
        _arg(norm_weight.view(torch.int32).reshape(-1)),
        _arg(norm_bias.view(torch.int32).reshape(-1)),
        float(eps),
        _arg(positions, align=4),
        _arg(ssmax_s.view(torch.int32), align=4),
        _arg(ssmax_b.view(torch.int32), align=4),
        _arg(cos_sin.reshape(-1), align=4),
        _arg(wp_arg, align=16 if inline_wp else 4),
        _arg(kw_bf16_arg, align=2),
        int(kw_stride_i),
        float(head_weight_scale),
        _arg(q_fp8_out.view(torch.int32).reshape(-1), align=4),
        _arg(weights_out.reshape(-1), align=4),
        _arg(l2_p, align=4),
        _arg(l2_wp, align=4),
        _arg(l2_ctr, align=4),
    )
    max_pos = int(cos_sin.shape[0] - 1)
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)

    fn = _COMPILED.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"ml4_ix_q_fused must be precompiled before CUDA graph capture for M={m}"
            )
        with _LOCK:
            fn = _COMPILED.get(key)
            if fn is None:
                jit_fn = _build_dsl()
                fn = _COMPILED[key] = cute.compile(
                    jit_fn,
                    *tensor_args,
                    m,
                    max_pos,
                    resolved.split,
                    resolved.ring,
                    resolved.contig,
                    resolved.a_tmem,
                    use_cluster,
                    trigger_early,
                    inline_wp,
                    max_m,
                    use_pdl,
                    stream,
                )
    fn(*tensor_args, m, max_pos, stream)
    return True


def precompile(
    weight: "torch.Tensor",
    weight_scale: "torch.Tensor",
    m: int,
    *,
    inline_wp: bool = True,
    cfg: Optional[IxQFusedConfig] = None,
    use_pdl: Optional[bool] = None,
) -> bool:
    """Compile the fused indexer Q kernel ahead of CUDA-graph capture."""
    if torch is None or not serves(m, cfg=cfg):
        return False
    dev = weight.device
    x = torch.zeros((m, K_IN), dtype=torch.bfloat16, device=dev)
    ln_w = torch.ones((K_IN,), dtype=torch.bfloat16, device=dev)
    ln_b = torch.zeros((K_IN,), dtype=torch.bfloat16, device=dev)
    pos = torch.zeros((m,), dtype=torch.int32, device=dev)
    s = torch.zeros((HEADS,), dtype=torch.bfloat16, device=dev)
    b = torch.ones((HEADS,), dtype=torch.bfloat16, device=dev)
    cs = torch.zeros((4, ROPE_DIM), dtype=torch.float32, device=dev)
    q_fp8 = torch.empty((m, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
    weights = torch.empty((m, HEADS), dtype=torch.float32, device=dev)
    wp = torch.zeros((HEADS, K_IN), dtype=torch.bfloat16, device=dev) if inline_wp else None
    kw_w = None if inline_wp else torch.zeros((m, HEADS), dtype=torch.bfloat16, device=dev)
    return _run(
        x,
        ln_w,
        ln_b,
        1e-6,
        weight,
        weight_scale,
        pos,
        s,
        b,
        cs,
        1.0 / math.sqrt(HEAD_DIM),
        q_fp8,
        weights,
        wp=wp,
        kw_w=kw_w,
        cfg=cfg,
        use_pdl=use_pdl,
    )


from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper  # noqa: E402
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.ssmax_indexer_q_side_fused import (  # noqa: E402, E501
    ssmax_indexer_q_side_fused as _ssmax_q_side,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E402, E501
    fp8_prequantized_swap_ab_gemm as _deepgemm_swap_ab,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import (  # noqa: E402
    layer_norm as _layer_norm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_dg_prologues import (  # noqa: E402, E501
    layer_norm_fp8_quantize_dg as _layer_norm_fp8_quantize_dg,
)

from .ml4_mx_gemv import ml4_mx_gemv as _ml4_mx_gemv  # noqa: E402
from .ml4_mx_gemv import r128c4_to_deepgemm_weight_scale as _r128c4_to_dg  # noqa: E402

#: Row-count crossover above which fused Triton LayerNorm+FP8 quant + DeepGEMM beats LN + GEMV.
TRITON_LN_MIN_TOKENS = 17


class Ml4IxQFused(OpWrapper):
    """Single-launch ``LayerNorm + ix_wq_b + SSMax + RoPE + UE8M0 E4M3 + head weights``,
    with shape-boundary fallback to ``layer_norm + ml4_mx_gemv + ssmax_indexer_q_side_fused``
    for ``M > MAX_TOKENS`` (8) or non-CUDA execution."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="ML4 SM103 fused indexer Q (LN+wq_b+SSMax+RoPE+E4M3), M=1, rope=True",
            spec=dict(m=1, rope=True),
        ),
        Cell(
            why="ML4 SM103 fused indexer Q (LN+wq_b+SSMax+RoPE+E4M3), M=4, rope=True (DSpark B1)",
            spec=dict(m=4, rope=True),
        ),
        Cell(
            why="ML4 SM103 fused indexer Q (LN+wq_b+SSMax+NoPE+E4M3), M=4, rope=False",
            spec=dict(m=4, rope=False),
        ),
        Cell(
            why="ML4 SM103 fused indexer Q (LN+wq_b+SSMax+RoPE+E4M3), M=8 (DSpark B2)",
            spec=dict(m=8, rope=True),
        ),
        Cell(
            why="ML4 SM103 indexer Q M=16 (>MAX_TOKENS fallback to LN+GEMV+ssmax_q_side)",
            spec=dict(m=16, rope=True),
        ),
        Cell(
            why="ML4 SM103 indexer Q M=64 (>GEMV fallback to LN+DeepGEMM+ssmax_q_side)",
            spec=dict(m=64, rope=True),
        ),
    )

    def __call__(
        self,
        x: "torch.Tensor",
        norm_weight: "torch.Tensor",
        norm_bias: "torch.Tensor",
        eps: float,
        weight: "torch.Tensor",
        weight_scale: "torch.Tensor",
        positions: "torch.Tensor",
        ssmax_s: "torch.Tensor",
        ssmax_b: "torch.Tensor",
        cos_sin: "torch.Tensor",
        head_weight_scale: float,
        q_fp8_out: "torch.Tensor",
        weights_out: "torch.Tensor",
        *,
        wp: Optional["torch.Tensor"] = None,
        kw_w: Optional["torch.Tensor"] = None,
        weight_scale_dg: Optional["torch.Tensor"] = None,
        keys_ready: Optional["torch.cuda.Event"] = None,
        cfg: Optional[IxQFusedConfig] = None,
        use_pdl: Optional[bool] = None,
    ) -> bool:
        rows = x.shape[0]
        if x.is_cuda and serves(rows, cfg=cfg):
            external_kw = wp is None and kw_w is not None
            if external_kw and keys_ready is not None:
                keys_ready.wait()
            ok = _run(
                x,
                norm_weight,
                norm_bias,
                eps,
                weight,
                weight_scale,
                positions,
                ssmax_s,
                ssmax_b,
                cos_sin,
                head_weight_scale,
                q_fp8_out,
                weights_out,
                wp=wp,
                kw_w=kw_w,
                cfg=cfg,
                use_pdl=use_pdl,
            )
            if not ok:
                raise RuntimeError(f"ml4_ix_q_fused rejected served row count {rows}")
            if not external_kw and keys_ready is not None:
                keys_ready.wait()
            return True
        if cfg is not None:
            return False
        # MV2-EXCEPTION(op): shape-boundary fallback past DEFAULT_MAX_TOKENS runs fused Triton
        # LayerNorm+FP8 quant + DeepGEMM for M >= TRITON_LN_MIN_TOKENS, or layer_norm +
        # ml4_mx_gemv for 5..23, followed by ssmax_indexer_q_side_fused while preserving
        # side-stream keys_ready overlap.
        if x.is_cuda and rows >= TRITON_LN_MIN_TOKENS:
            dg_sf = (
                weight_scale_dg
                if weight_scale_dg is not None
                else _r128c4_to_dg(weight_scale, N_OUT, K_IN)
            )
            codes, scale = _layer_norm_fp8_quantize_dg(
                x, norm_weight, norm_bias, eps, use_pdl=use_pdl
            )
            q = torch.reshape(
                _deepgemm_swap_ab(codes, scale, weight, dg_sf, torch.bfloat16, True),
                [rows, HEADS, -1],
            )
        else:
            qn = _layer_norm(x, norm_weight, norm_bias, eps)
            q = torch.reshape(
                _ml4_mx_gemv(
                    qn, weight, weight_scale, weight_scale_dg=weight_scale_dg, use_pdl=use_pdl
                ),
                [rows, HEADS, -1],
            )
        if keys_ready is not None:
            keys_ready.wait()
        wq = kw_w if kw_w is not None else (x.float() @ wp.float().t()).to(x.dtype)
        _ssmax_q_side(
            q,
            positions,
            ssmax_s,
            ssmax_b,
            cos_sin,
            wq,
            head_weight_scale,
            q_fp8_out,
            weights_out,
            use_pdl=get_env_enable_pdl() if use_pdl is None else bool(use_pdl),
        )
        return True

    def reference(
        self,
        x: "torch.Tensor",
        norm_weight: "torch.Tensor",
        norm_bias: "torch.Tensor",
        eps: float,
        weight: "torch.Tensor",
        weight_scale: "torch.Tensor",
        positions: "torch.Tensor",
        ssmax_s: "torch.Tensor",
        ssmax_b: "torch.Tensor",
        cos_sin: "torch.Tensor",
        head_weight_scale: float,
        q_fp8_out: "torch.Tensor",
        weights_out: "torch.Tensor",
        *,
        wp: Optional["torch.Tensor"] = None,
        kw_w: Optional["torch.Tensor"] = None,
        **kwargs,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        qn = _layer_norm.reference(x, norm_weight, norm_bias, eps)
        q = _ml4_mx_gemv.reference(qn, weight, weight_scale).reshape(x.shape[0], HEADS, HEAD_DIM)
        wq = (x.float() @ wp.float().t()).to(torch.bfloat16) if wp is not None else kw_w
        assert wq is not None
        return _ssmax_q_side.reference(
            q,
            positions,
            ssmax_s,
            ssmax_b,
            cos_sin,
            wq,
            head_weight_scale,
            q_fp8_out,
            weights_out,
        )

    def is_valid(
        self,
        x: "torch.Tensor",
        norm_weight: "torch.Tensor",
        norm_bias: "torch.Tensor",
        eps: float,
        weight: "torch.Tensor",
        weight_scale: "torch.Tensor",
        positions: "torch.Tensor",
        ssmax_s: "torch.Tensor",
        ssmax_b: "torch.Tensor",
        cos_sin: "torch.Tensor",
        head_weight_scale: float,
        q_fp8_out: "torch.Tensor",
        weights_out: "torch.Tensor",
        *,
        wp: Optional["torch.Tensor"] = None,
        kw_w: Optional["torch.Tensor"] = None,
        weight_scale_dg: Optional["torch.Tensor"] = None,
        keys_ready: Optional["torch.cuda.Event"] = None,
        cfg: Optional[IxQFusedConfig] = None,
        use_pdl: Optional[bool] = None,
    ) -> None:
        del eps, weight_scale, weight_scale_dg, head_weight_scale, keys_ready, use_pdl
        assert x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous(), (
            f"ml4_ix_q_fused: x must be contiguous 2-D bf16, got {x.dtype} {tuple(x.shape)}"
        )
        assert x.shape[1] == K_IN and x.data_ptr() % 16 == 0, (
            f"ml4_ix_q_fused: x must be 16-byte aligned [M, {K_IN}]"
        )
        m = x.shape[0]
        assert m > 0, f"ml4_ix_q_fused: M must be positive, got {m}"
        if cfg is not None:
            assert serves(m, cfg=cfg), f"ml4_ix_q_fused: unsupported M={m} or cfg={cfg}"
        assert norm_weight.dtype == torch.bfloat16 and norm_bias.dtype == torch.bfloat16
        assert norm_weight.numel() == K_IN and norm_bias.numel() == K_IN
        assert tuple(weight.shape) == (N_OUT, K_IN) and weight.is_contiguous()
        assert positions.dtype == torch.int32 and positions.shape == (m,)
        assert ssmax_s.shape == (HEADS,) and ssmax_b.shape == (HEADS,)
        assert (
            cos_sin.dtype == torch.float32
            and cos_sin.dim() == 2
            and cos_sin.shape[0] > 0
            and cos_sin.shape[1] == ROPE_DIM
        )
        assert q_fp8_out.dtype == torch.float8_e4m3fn and tuple(q_fp8_out.shape) == (
            m,
            HEADS,
            HEAD_DIM,
        )
        assert weights_out.dtype == torch.float32 and tuple(weights_out.shape) == (m, HEADS)
        assert (wp is not None) or (kw_w is not None), "ml4_ix_q_fused requires wp or kw_w"
        if wp is not None:
            assert wp.dtype == torch.bfloat16 and tuple(wp.shape) == (HEADS, K_IN)
        else:
            assert (
                kw_w is not None
                and kw_w.dtype == torch.bfloat16
                and tuple(kw_w.shape) == (m, HEADS)
            )


ml4_ix_q_fused = Ml4IxQFused()
