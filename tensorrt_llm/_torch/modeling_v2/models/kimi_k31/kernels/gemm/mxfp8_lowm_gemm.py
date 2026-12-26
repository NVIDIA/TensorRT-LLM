# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native SM103 MXFP8 low-M, mid-M, prequantized, and Lamport Push-AR GEMMs (CuTe DSL).

Computes ``out[M, N] = x[M, K] @ dequant(W[N, K], W_sf)^T`` for native MXFP8 weights (E4M3 codes
with 1x32 UE8M0 scales in flat R128c4 order, directly consuming ``K31Mxfp8Linear.swizzled_scale``)
at ``1 <= M <= 256`` with zero duplicate weight or scale storage:

* **Low-M kernel** (:class:`Mxfp8LowMGemmKernel`, ``M <= 64``): swap-AB tcgen05 block-scaled MMA
  with cluster split-K DSMEM reduce-scatter. Warp 0 streams 128x128 weight tiles (``EVICT_FIRST``
  TMA) together with their 512 B R128c4 scale atoms on the same barrier without waiting on the
  previous grid (PDL weight prefetch). Warp 2 loads BF16 activations (or prequantized E4M3 codes
  plus 512 B R128c4 activation scale atoms when ``preq=True``, eliminating the BF16 SMEM ring and
  quantization warps). Warps 4+ quantize BF16 activations in registers when ``preq=False`` and run
  the BF16 store or MNNVL Lamport push epilogue (``AR_PUSH_ONE_SHOT`` / ``AR_PUSH_TWO_SHOT``,
  ``split_k = 1`` and ``split_k > 1``).
* **Mid-M kernel** (:class:`Mxfp8MidMGemmKernel`, up to ``M = 256``): swap-AB tcgen05 block-scaled
  MMA fed by prequantized FP8 activations and 1x32 scales (either produced by the PDL-chained
  :class:`Mxfp8MidQuantKernel` or passed directly in R128c4 layout with ``act_r128c4=True``).
  Supports multi-M-tile grids (``m_tiles > 1`` with ``mma_n = 128`` for ``M = 129..256``),
  streamed 512 B/stage weight scales, cluster split-K, and MNNVL Lamport Push-AR (``M = 65..128``).
"""

from __future__ import annotations

import dataclasses
import functools
import os
from typing import Optional, Tuple, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl

from ..comm import lamport_ar as _lam
from .low_m_gemm import is_full_sm103

#: Opt-out environment toggle (default enabled) for native SM103 MXFP8 low-M/mid-M kernels.
ENV_MXFP8_LOWM = "TRTLLM_K31_MXFP8_LOWM"

#: K extent of one pipeline stage (four 1x32 MXFP8 scale groups).
CTA_K = 128
#: Weight rows per CTA tile (UMMA M); equals one 128-row R128c4 scale tile.
MMA_M = 128
#: MXFP8 scale vector length.
SF_VEC = 32
#: Granularity of N (16-byte aligned BF16 output rows; TMA zero-fills partial last 128-row tile).
N_ALIGN = 16
#: Supported padded token tiles of the low-M kernel.
SUPPORTED_MMA_N = (8, 16, 32, 64)
#: Largest M served by the low-M kernel.
LOW_M_MAX = 64
#: Largest M served by the native MXFP8 low-M/mid-M stack.
MAX_M = 256
#: Largest M served by the native MXFP8 Lamport Push-AR path.
AR_PUSH_MAX_M = 128
#: Supported token tiles of the mid-M kernel (multiple of 32 for 32-column TMEM drain).
SUPPORTED_MID_MMA_N = (64, 96, 128, 160, 192, 224, 256)

#: Lamport all-reduce push epilogue modes.
AR_PUSH_TWO_SHOT = 1
AR_PUSH_ONE_SHOT = 2

_TMA_WARP = 0
_MMA_WARP = 1
_X_WARP = 2
_QUANT_WARP0 = 4
_QUANT_BARRIER_ID = 1
_QUANT_DONE_BARRIER_ID = 2
_EPI_BARRIER_ID = 3
_TMEM_COLS = 128
_SF_TMEM_COLS = 16
#: L2 eviction hint for streamed weights (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000
#: BF16 bit pattern of ~1e-4; activation groups below this amax share its scale.
_AMAX_FLOOR_BF16 = 0x38D2

_SMEM_CAPACITY = utils.get_smem_capacity_in_bytes("sm_100")
#: Reserve 2 KiB for co-resident mid-M quantization CTAs launched under PDL.
_MID_SMEM_CAPACITY = _SMEM_CAPACITY - 2048

#: Supported KDA o_proj shapes for native MXFP8 Lamport Push-AR.
_AR_PUSH_SHAPES = frozenset({(7168, 384), (7168, 768), (7168, 1536)})


def mxfp8_lowm_enabled() -> bool:
    """Return True unless ``TRTLLM_K31_MXFP8_LOWM`` is explicitly disabled."""
    return os.environ.get(ENV_MXFP8_LOWM, "1").strip().lower() not in ("0", "false", "no", "off")


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_up(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


def _sf_blocks(mma_n: int) -> int:
    """Number of 128-row R128c4 scale-factor atoms covering ``mma_n`` tokens."""
    return _ceil_div(mma_n, MMA_M)


@dataclasses.dataclass(frozen=True)
class Mxfp8LowMTactic:
    """Kernel specialization for :class:`Mxfp8LowMGemmKernel`."""

    mma_n: int
    split_k: int
    a_stages: int
    x_stages: int = 4
    b_stages: int = 4
    quant_warps: int = 4
    quant_groups: int = 4
    weight_panels: bool = False


@dataclasses.dataclass(frozen=True)
class Mxfp8MidMTactic:
    """Kernel specialization for :class:`Mxfp8MidMGemmKernel`."""

    mma_n: int
    split_k: int
    a_stages: int
    b_stages: int = 4
    m_tiles: int = 1
    packed_output: bool = False
    paired_ctas: bool = False
    weight_panels: bool = False
    persistent_sms: int = 0


def is_weight_panels(w: torch.Tensor) -> bool:
    """Return True if ``w`` is stored in contiguous 128x128 panel-tile order."""
    return bool(getattr(w, "_k31_weight_panels", False))


def clear_mxfp8_weight_panels(w: torch.Tensor) -> None:
    """Drop the layout tag when a row-major checkpoint replaces the weight bytes."""
    if hasattr(w, "_k31_weight_panels"):
        del w._k31_weight_panels


def pack_mxfp8_weight_panels_inplace(
    w: torch.Tensor, *, aliases: tuple[torch.Tensor, ...] = ()
) -> torch.Tensor:
    """Repack a contiguous ``[N, K]`` E4M3 weight in-place into ``[N//128, K//128, 128, 128]``
    16 KiB contiguous TMA tiles with O(128 * K) temporary memory.

    Each alias is a parameter covering whole 128-row strips of the same storage.
    """
    if is_weight_panels(w):
        return w
    if w.dim() != 2 or w.dtype != torch.float8_e4m3fn or not w.is_contiguous():
        raise ValueError("weight_panels requires a contiguous 2D float8_e4m3fn [N, K] tensor")
    n, k = w.shape
    if n % MMA_M or k % CTA_K:
        raise ValueError(f"weight_panels requires N%128==0 and K%128==0, got ({n}, {k})")
    kt_total = k // CTA_K
    u8 = w.view(torch.uint8)
    scratch = torch.empty((MMA_M, k), dtype=torch.uint8, device=u8.device)
    for nt in range(n // MMA_M):
        row0 = nt * MMA_M
        strip = u8[row0 : row0 + MMA_M]
        scratch.view(kt_total, MMA_M, CTA_K).copy_(
            strip.view(MMA_M, kt_total, CTA_K).transpose(0, 1)
        )
        strip.copy_(scratch)
    w._k31_weight_panels = True
    for alias in aliases:
        alias._k31_weight_panels = True
    if _RECORDED_PANELS is not None:
        _RECORDED_PANELS.add((n, k))
    return w


def unpack_mxfp8_weight_panels(w: torch.Tensor) -> torch.Tensor:
    """Return a row-major ``[N, K]`` E4M3 copy of a panel-packed weight."""
    if not is_weight_panels(w):
        return w
    n, k = w.shape
    return (
        w.view(torch.uint8)
        .view(n // MMA_M, k // CTA_K, MMA_M, CTA_K)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(n, k)
        .view(torch.float8_e4m3fn)
    )


@functools.cache
def panel_tactic(
    tactic: Mxfp8LowMTactic | Mxfp8MidMTactic, n: int, k: int
) -> Mxfp8LowMTactic | Mxfp8MidMTactic:
    """Specialize the row-major tactic for panel storage on a full SM103 generation worker."""
    if (
        isinstance(tactic, Mxfp8MidMTactic)
        and (n, k) == (49152, 7168)
        and tactic.mma_n == 192
        and tactic.packed_output
        and tactic.split_k == tactic.m_tiles == 1
    ):
        return dataclasses.replace(tactic, weight_panels=True, persistent_sms=152)
    return dataclasses.replace(tactic, weight_panels=True)


def smem_bytes(n: int, k: int, tactic: Mxfp8LowMTactic, *, preq: bool = False) -> int:
    """Conservative host-side estimate of :class:`Mxfp8LowMGemmKernel` shared memory bytes."""
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    a_st = min(tactic.a_stages, kt_max)
    x_st = 1 if preq else min(tactic.x_stages, kt_max)
    b_st = min(tactic.b_stages, kt_max)
    mbox = (tactic.split_k - 1) * _ceil_div(tactic.mma_n // 4, tactic.split_k) * MMA_M * 16
    total = 8 * (2 * (a_st + x_st + b_st) + 5) + 4
    staging = tactic.split_k * _ceil_div(tactic.mma_n // 4, tactic.split_k) * MMA_M * 16
    a_bytes = max(a_st * MMA_M * CTA_K, staging if tactic.split_k > 1 else 0)
    total = _align_up(total, 1024) + a_bytes
    total = _align_up(total, 1024) + b_st * tactic.mma_n * CTA_K
    x_ring = 0 if preq else x_st * tactic.mma_n * CTA_K * 2
    total = _align_up(total, 128) + max(x_ring, mbox, 128)
    total = _align_up(total, 128) + a_st * 512
    total = _align_up(total, 128) + b_st * 512
    return total + 1024


def validate_tactic(n: int, k: int, tactic: Mxfp8LowMTactic, *, preq: bool = False) -> None:
    """Validate :class:`Mxfp8LowMTactic` constraints and shared-memory budget."""
    if tactic.mma_n not in SUPPORTED_MMA_N:
        raise ValueError(f"mma_n must be one of {SUPPORTED_MMA_N}, got {tactic.mma_n}")
    if n % N_ALIGN or k % CTA_K:
        raise ValueError(f"N={n} must be a multiple of {N_ALIGN} and K={k} of {CTA_K}")
    if not 1 <= tactic.split_k <= min(16, k // CTA_K):
        raise ValueError(f"split_k={tactic.split_k} invalid for K={k}")
    for name in ("a_stages", "x_stages", "b_stages"):
        if getattr(tactic, name) < 1:
            raise ValueError(f"{name} must be >= 1")
    groups, warps = tactic.quant_groups, tactic.quant_warps
    if warps < 4 or groups < 1 or warps % groups or (warps // groups) * 32 > tactic.mma_n * 4:
        raise ValueError(f"invalid quant_warps={warps} / quant_groups={groups}")
    if 32 * (_QUANT_WARP0 + warps) > 1024:
        raise ValueError(f"quant_warps={warps} exceeds the CTA thread limit")
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    if not preq:
        for name in ("x_stages", "b_stages"):
            stages = getattr(tactic, name)
            if stages < kt_max and stages % groups:
                raise ValueError(f"{name}={stages} must be a multiple of quant_groups={groups}")
    need = smem_bytes(n, k, tactic, preq=preq)
    if need > _SMEM_CAPACITY:
        raise ValueError(f"tactic {tactic} needs {need} B SMEM > {_SMEM_CAPACITY} B")


def max_a_stages(n: int, k: int, tactic: Mxfp8LowMTactic, *, preq: bool = False) -> int:
    """Return the deepest weight ring that fits within SMEM."""
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    best = 1
    for a in range(1, kt_max + 1):
        if smem_bytes(n, k, dataclasses.replace(tactic, a_stages=a), preq=preq) <= _SMEM_CAPACITY:
            best = a
    return best


def _mid_mailbox_bytes(tactic: Mxfp8MidMTactic) -> int:
    if tactic.split_k == 1:
        return 0
    return (tactic.split_k - 1) * _ceil_div(tactic.mma_n // 4, tactic.split_k) * MMA_M * 16


def mid_smem_bytes(n: int, k: int, tactic: Mxfp8MidMTactic) -> int:
    """Conservative host-side estimate of :class:`Mxfp8MidMGemmKernel` shared memory bytes."""
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    a_st = min(tactic.a_stages, kt_max)
    b_st = min(tactic.b_stages, kt_max)
    total = 8 * (2 * (a_st + b_st) + 5) + 4
    total = _align_up(total, 1024) + max(a_st * MMA_M * CTA_K, _mid_mailbox_bytes(tactic))
    out_stage = tactic.mma_n * MMA_M * 2
    total = _align_up(total, 1024) + max(b_st * tactic.mma_n * CTA_K, out_stage)
    total = _align_up(total, 128) + a_st * 512
    total = _align_up(total, 128) + b_st * _sf_blocks(tactic.mma_n) * 512
    return total + 1024


def validate_mid_tactic(n: int, k: int, tactic: Mxfp8MidMTactic) -> None:
    """Validate :class:`Mxfp8MidMTactic` constraints and shared-memory budget."""
    if tactic.mma_n not in SUPPORTED_MID_MMA_N:
        raise ValueError(f"mma_n must be one of {SUPPORTED_MID_MMA_N}, got {tactic.mma_n}")
    if n % N_ALIGN or k % CTA_K:
        raise ValueError(f"N={n} must be a multiple of {N_ALIGN} and K={k} of {CTA_K}")
    if not 1 <= tactic.split_k <= min(16, k // CTA_K):
        raise ValueError(f"split_k={tactic.split_k} invalid for K={k}")
    if tactic.a_stages < 1 or tactic.b_stages < 1:
        raise ValueError("a_stages and b_stages must be >= 1")
    if tactic.m_tiles < 1 or (tactic.m_tiles > 1 and tactic.mma_n % MMA_M):
        raise ValueError(
            f"m_tiles={tactic.m_tiles} requires mma_n a multiple of {MMA_M}, got {tactic.mma_n}"
        )
    need = mid_smem_bytes(n, k, tactic)
    if need > _MID_SMEM_CAPACITY:
        raise ValueError(f"tactic {tactic} needs {need} B SMEM > {_MID_SMEM_CAPACITY} B")


def max_mid_a_stages(n: int, k: int, tactic: Mxfp8MidMTactic) -> int:
    """Return the deepest mid-M weight ring that fits within SMEM."""
    kt_max = _ceil_div(k // CTA_K, tactic.split_k)
    best = 1
    for a in range(1, kt_max + 1):
        if mid_smem_bytes(n, k, dataclasses.replace(tactic, a_stages=a)) <= _MID_SMEM_CAPACITY:
            best = a
    return best


# ---------------------------------------------------------------------------
# Inline PTX helpers
# ---------------------------------------------------------------------------


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _iv(value, *, loc=None, ip=None):
    return Int32(value).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _lds_v4_b32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _lds_v4_f32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [_iv(addr, loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _sts_v2_b32(addr, v0, v1, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(v0, loc=loc, ip=ip), _iv(v1, loc=loc, ip=ip)],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_u8(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.shared.u8 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_u16(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(addr, loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.shared.u16 [$0], $1;",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _sts_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [
            _iv(addr, loc=loc, ip=ip),
            *(cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldg_v4_b32(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _stg_v4_b32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)] + [_iv(v, loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stg_u8(addr, value, *, loc=None, ip=None):
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), _iv(value, loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _abs_max_bf16x32(words, *, loc=None, ip=None):
    """|x| max of 32 BF16 values (16 packed words) as two packed BF16 magnitudes."""
    body = "".join(f"max.xorsign.abs.bf16x2 m{i}, ${2 * i + 1}, ${2 * i + 2};\n" for i in range(8))
    body += (
        "max.xorsign.abs.bf16x2 m0, m0, m1;\n"
        "max.xorsign.abs.bf16x2 m2, m2, m3;\n"
        "max.xorsign.abs.bf16x2 m4, m4, m5;\n"
        "max.xorsign.abs.bf16x2 m6, m6, m7;\n"
        "max.xorsign.abs.bf16x2 m0, m0, m2;\n"
        "max.xorsign.abs.bf16x2 m4, m4, m6;\n"
        "max.xorsign.abs.bf16x2 $0, m0, m4;\n"
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in words],
            "{\n.reg .b32 m0, m1, m2, m3, m4, m5, m6, m7;\n" + body + "}",
            "=r," + ",".join(["r"] * 16),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ue8m0_of_amax(packed_amax, *, loc=None, ip=None):
    """Biased UE8M0 exponent of ``2^ceil(log2(amax / 448))`` from two packed BF16 magnitudes."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(packed_amax, loc=loc, ip=ip)],
            "{\n"
            ".reg .b32 lo, hi, a, e, mant;\n"
            ".reg .pred p;\n"
            "and.b32 lo, $1, 0x7fff;\n"
            "shr.u32 hi, $1, 16;\n"
            "and.b32 hi, hi, 0x7fff;\n"
            "max.u32 a, lo, hi;\n"
            f"max.u32 a, a, {_AMAX_FLOOR_BF16};\n"
            "shr.u32 e, a, 7;\n"
            "and.b32 mant, a, 0x7f;\n"
            "setp.gt.u32 p, mant, 0x60;\n"
            "sub.u32 e, e, 8;\n"
            "@p add.u32 e, e, 1;\n"
            "mov.b32 $0, e;\n"
            "}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_inv_scale(ue8m0, *, loc=None, ip=None):
    """Packed BF16x2 ``2^(127 - ue8m0)``."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(ue8m0, loc=loc, ip=ip)],
            "{\n"
            ".reg .b32 s, t;\n"
            "sub.u32 s, 254, $1;\n"
            "shl.b32 s, s, 7;\n"
            "shl.b32 t, s, 16;\n"
            "or.b32 $0, s, t;\n"
            "}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _quant_bf16x8_to_e4m3(w0, w1, w2, w3, inv_scale, *, loc=None, ip=None):
    """Scale eight BF16 values by exact power-of-two ``inv_scale`` and round to E4M3."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [_iv(x, loc=loc, ip=ip) for x in (w0, w1, w2, w3, inv_scale)],
        "{\n"
        ".reg .b32 p0, p1, p2, p3;\n"
        ".reg .b16 h0, h1, h2, h3;\n"
        "mul.rn.bf16x2 p0, $2, $6;\n"
        "mul.rn.bf16x2 p1, $3, $6;\n"
        "mul.rn.bf16x2 p2, $4, $6;\n"
        "mul.rn.bf16x2 p3, $5, $6;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h0, p0;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h1, p1;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h2, p2;\n"
        "cvt.rn.satfinite.e4m3x2.bf16x2 h3, p3;\n"
        "mov.b32 $0, {h0, h1};\n"
        "mov.b32 $1, {h2, h3};\n"
        "}",
        "=r,=r,r,r,r,r,r",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32_to_bf16_bits(value, *, loc=None, ip=None):
    """Round FP32 to BF16 (nearest even), returned in the low 16 bits of Int32."""
    return Int32(
        _asm(
            T.i32(),
            [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
            "{\n.reg .b16 h;\ncvt.rn.bf16.f32 h, $1;\ncvt.u32.u16 $0, h;\n}",
            "=r,f",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_output_pair(addr, byte_order, valid, first, second, *, loc=None, ip=None):
    """Transpose a 2-token × 2-feature fragment into two adjacent BF16 output features."""
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            _iv(byte_order, loc=loc, ip=ip),
            _iv(valid, loc=loc, ip=ip),
            cutlass.Float32(first).ir_value(loc=loc, ip=ip),
            cutlass.Float32(second).ir_value(loc=loc, ip=ip),
        ],
        "{\n.reg .b32 own, peer, word;\n.reg .pred store;\n"
        "cvt.rn.bf16x2.f32 own, $4, $3;\n"
        "shfl.sync.bfly.b32 peer, own, 1, 31, 0xffffffff;\n"
        "prmt.b32 word, own, peer, $1;\n"
        "setp.ne.s32 store, $2, 0;\n"
        "@store st.global.u32 [$0], word;\n}",
        "l,r,r,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _min_s32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "min.s32 $0, $1, $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bulk_load_g2s(dst_smem, src_gmem, nbytes, mbar, *, loc=None, ip=None):
    """Bulk-copy ``nbytes`` from global memory into SMEM, crediting ``mbar``."""
    _asm(
        None,
        [
            _iv(dst_smem, loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
            _iv(nbytes, loc=loc, ip=ip),
            _iv(mbar, loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_copy_to_peer(dst_local, src, nbytes, mbar_local, peer, *, loc=None, ip=None):
    """Bulk-copy ``nbytes`` of local SMEM into a cluster peer's SMEM, crediting its mbarrier."""
    _asm(
        None,
        [_iv(x, loc=loc, ip=ip) for x in (dst_local, src, nbytes, mbar_local, peer)],
        "{\n"
        ".reg .b32 rd, rb;\n"
        "mapa.shared::cluster.u32 rd, $0, $4;\n"
        "mapa.shared::cluster.u32 rb, $3, $4;\n"
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "
        "[rd], [$1], $2, [rb];\n"
        "}",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.commit_group;", "", loc=loc, ip=ip)


@dsl_user_op
def _bulk_wait_read(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.wait_group.read 0;", "", loc=loc, ip=ip)


@dsl_user_op
def _st_async_v4_f32(local_addr, v0, v1, v2, v3, local_mbar, peer, *, loc=None, ip=None):
    """Store four FP32 partials into a cluster peer's SMEM, crediting its mbarrier."""
    _asm(
        None,
        [
            _iv(local_addr, loc=loc, ip=ip),
            *(cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)),
            _iv(local_mbar, loc=loc, ip=ip),
            _iv(peer, loc=loc, ip=ip),
        ],
        "{\n"
        ".reg .b32 ra, rb;\n"
        "mapa.shared::cluster.u32 ra, $0, $6;\n"
        "mapa.shared::cluster.u32 rb, $5, $6;\n"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {$1, $2, $3, $4}, [rb];\n"
        "}",
        "r,f,f,f,f,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_arrive_remote(local_mbar, peer, *, loc=None, ip=None):
    _asm(
        None,
        [_iv(local_mbar, loc=loc, ip=ip), _iv(peer, loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 rb;\n"
        "mapa.shared::cluster.u32 rb, $0, $1;\n"
        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [rb];\n"
        "}",
        "r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _griddepcontrol_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "", loc=loc, ip=ip)


@dsl_user_op
def _griddepcontrol_launch_dependents(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "", loc=loc, ip=ip)


def _s2t_partition_sf(sSF: cute.Tensor, tSF: cute.Tensor, cta_group=tcgen05.CtaGroup.ONE):
    """Partition an S2T (SMEM -> TMEM) copy of a scale-factor operand."""
    tCsSF_compact = cute.filter_zeros(sSF)
    tCtSF_compact = cute.filter_zeros(tSF)
    copy_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(cta_group), cutlass.Float8E8M0FNU)
    tiled_copy = tcgen05.make_s2t_copy(copy_atom, tCtSF_compact)
    thr_copy = tiled_copy.get_slice(0)
    tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr_copy.partition_S(tCsSF_compact))
    tCtSF_s2t = thr_copy.partition_D(tCtSF_compact)
    return tiled_copy, tCsSF_s2t, tCtSF_s2t


# ---------------------------------------------------------------------------
# Low-M Native MXFP8 Kernel (BF16-in, Pre-quantized E4M3-in, and Lamport Push-AR)
# ---------------------------------------------------------------------------


class Mxfp8LowMGemmKernel:
    """Swap-AB native MXFP8 GEMM for ``M <= 64`` with streamed 1x32 weight scales.

    Supports three modes:
    * BF16 activation input with in-kernel quantization (``preq=False, ar_push=0``),
    * prequantized E4M3 + R128c4 activation input (``preq=True, ar_push=0``), skipping the BF16
      activation ring and quantization warps,
    * MNNVL Lamport Push-AR epilogue (``ar_push in (AR_PUSH_TWO_SHOT, AR_PUSH_ONE_SHOT)``) for
      both ``split_k == 1`` and ``split_k > 1``.
    """

    def __init__(
        self,
        n: int,
        k: int,
        tactic: Mxfp8LowMTactic,
        use_pdl: bool,
        *,
        preq: bool = False,
        ar_push: int = 0,
        ar_world: int = 0,
    ):
        validate_tactic(n, k, tactic, preq=preq)
        if preq and ar_push:
            raise ValueError("preq and ar_push are not combined")
        if ar_push:
            if ar_push not in (AR_PUSH_TWO_SHOT, AR_PUSH_ONE_SHOT) or ar_world < 2:
                raise ValueError(f"invalid ar_push={ar_push} over ar_world={ar_world}")
        self.preq = preq
        self.ar_push = ar_push
        self.ar_world = ar_world
        self.n = n
        self.k = k
        self.mma_n = tactic.mma_n
        self.split_k = tactic.split_k
        self.kt_total = k // CTA_K
        self.kt_max = _ceil_div(self.kt_total, self.split_k)
        self.a_stages = min(tactic.a_stages, self.kt_max)
        self.x_stages = 1 if preq else min(tactic.x_stages, self.kt_max)
        self.b_stages = min(tactic.b_stages, self.kt_max)
        self.n_tiles = _ceil_div(n, MMA_M)
        self.use_pdl = use_pdl
        self.weight_panels = tactic.weight_panels
        if self.weight_panels and n % MMA_M:
            raise ValueError(f"weight_panels requires N % {MMA_M} == 0, got N={n}")
        self.chunks_cap = _ceil_div(self.mma_n // 4, self.split_k)
        mailbox_bytes = (self.split_k - 1) * self.chunks_cap * MMA_M * 16
        x_ring_bytes = 0 if preq else self.x_stages * self.mma_n * CTA_K * 2
        self.xm_bytes = max(x_ring_bytes, mailbox_bytes, 128)
        self.staging_bytes = self.split_k * self.chunks_cap * MMA_M * 16 if self.split_k > 1 else 0
        self.mma_tiler = (MMA_M, self.mma_n, CTA_K)
        self.a_stage_bytes = MMA_M * CTA_K
        self.b_stage_bytes = self.mma_n * CTA_K
        self.x_stage_bytes = self.mma_n * CTA_K * 2
        self.sf_stage_bytes = 512
        self.quant_warps = tactic.quant_warps
        self.quant_groups = tactic.quant_groups
        self.warps_per_group = tactic.quant_warps // tactic.quant_groups
        self.quant_threads = 32 * tactic.quant_warps
        self.threads = 32 * _QUANT_WARP0 + self.quant_threads
        if ar_push and self.split_k > 1:
            if self.b_stages * self.b_stage_bytes < self.mma_n * MMA_M * 2:
                raise ValueError("split-K ar_push requires b_stages >= 2 for BF16 row staging")

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(w_ptr, x_ptr, xs_ptr, ws_ptr, out_ptr, m, stream)

    @cute.jit
    def call_ar_push(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        m: Int32,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            w_ptr,
            x_ptr,
            ws_ptr,
            ws_ptr,
            x_ptr,
            m,
            stream,
            ar_peers=peer_ptrs,
            ar_mc=mc_base,
            ar_flags=flags,
            ar_rank=rank,
        )

    @cute.jit
    def _launch(
        self,
        w_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
        ar_peers=None,
        ar_mc=None,
        ar_flags=None,
        ar_rank=None,
    ):
        n, k = self.n, self.k
        if cutlass.const_expr(self.weight_panels):
            mW = cute.make_tensor(
                w_ptr,
                cute.make_layout(
                    (MMA_M, CTA_K, self.n_tiles * self.kt_total),
                    stride=(CTA_K, 1, MMA_M * CTA_K),
                ),
            )
        else:
            mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mWS = cute.make_tensor(
            ws_ptr, cute.make_layout((_ceil_div(n, MMA_M) * (k // CTA_K) * 512,))
        )
        mOut = cute.make_tensor(out_ptr, cute.make_layout((m, n), stride=(n, 1)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (MMA_M, self.mma_n),
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC, self.a_stages
        )
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.b_stages
        )
        x_layout = cute.make_layout(
            (self.mma_n, CTA_K, self.x_stages), stride=(CTA_K, 1, self.mma_n * CTA_K)
        )

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mW,
            cute.slice_(a_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        if cutlass.const_expr(self.preq):
            mXq = cute.make_tensor(x_ptr, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
            tma_atom_x, tma_tensor_x = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                mXq,
                cute.slice_(b_layout, (None, None, None, 0)),
                self.mma_tiler,
                tiled_mma,
                cluster_layout_vmnk.shape,
            )
        else:
            mX = cute.make_tensor(x_ptr, cute.make_layout((m, k), stride=(k, 1)))
            tma_atom_x, tma_tensor_x = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                mX,
                cute.slice_(x_layout, (None, None, 0)),
                (self.mma_n, CTA_K),
            )

        a_region = max(
            cute.cosize(a_layout.outer),
            self.staging_bytes,
            self.mma_n * MMA_M * 2 if self.ar_push and self.split_k == 1 else 0,
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            x_full: cute.struct.MemRange[cutlass.Int64, self.x_stages]
            x_empty: cute.struct.MemRange[cutlass.Int64, self.x_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            acc_full: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            mbox_full: cutlass.Int64
            peers_quantized: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Float8E4M3FN, a_region], 1024]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
            ]
            sXM: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.xm_bytes], 128]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_x,
            tma_tensor_x,
            xs_ptr,
            mWS,
            mOut,
            m,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            x_layout,
            ar_peers,
            ar_mc,
            ar_flags,
            ar_rank,
        ).launch(
            grid=(self.n_tiles * self.split_k, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.split_k, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_x: cute.CopyAtom,
        mXt: cute.Tensor,
        xs_ptr: cute.Pointer,
        mWS: cute.Tensor,
        mOut: cute.Tensor,
        m: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        x_layout: cute.Layout,
        ar_peers: Optional[Int64],
        ar_mc: Optional[Int64],
        ar_flags: Optional[Int64],
        ar_rank: Optional[Int32],
    ):
        S = self.split_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        rank = Int32(0)
        if cutlass.const_expr(S > 1):
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_tile = bidx // S

        kt_base = self.kt_total // S
        kt_rem = self.kt_total % S
        kt_count = Int32(kt_base)
        kt_start = rank * kt_base
        if cutlass.const_expr(kt_rem > 0):
            if rank < kt_rem:
                kt_count = kt_count + 1
                kt_start = kt_start + rank
            else:
                kt_start = kt_start + kt_rem

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        x_full = storage.x_full.data_ptr()
        x_empty = storage.x_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()
        acc_full = storage.acc_full
        tmem_ready = storage.tmem_ready
        tmem_free = storage.tmem_free
        mbox_full = storage.mbox_full
        peers_quantized = storage.peers_quantized
        tmem_holding_buf = storage.tmem_holding_buf

        if warp_idx == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_x)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(a_empty + i, 1)
                for i in cutlass.range_constexpr(self.x_stages):
                    cute.arch.mbarrier_init(x_full + i, 1)
                    cute.arch.mbarrier_init(x_empty + i, self.warps_per_group)
                for i in cutlass.range_constexpr(self.b_stages):
                    cute.arch.mbarrier_init(b_full + i, 1 if self.preq else self.warps_per_group)
                    cute.arch.mbarrier_init(b_empty + i, 1)
                cute.arch.mbarrier_init(acc_full, 1)
                cute.arch.mbarrier_init(tmem_ready, 1)
                cute.arch.mbarrier_init(tmem_free, 4)
                cute.arch.mbarrier_init(mbox_full, 1)
                cute.arch.mbarrier_init(peers_quantized, max(S - 1, 1))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(S > 1):
            cute.arch.cluster_arrive_relaxed()

        if warp_idx == _TMA_WARP:
            # Weight producer: streams before griddepcontrol.wait (PDL weight prefetch).
            if cutlass.const_expr(self.use_pdl and self.ar_push == 0):
                _griddepcontrol_launch_dependents()
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            sfa_src = mWS.iterator.toint() + Int64(n_tile * self.kt_total + kt_start) * 512
            sfa_dst = storage.sSFA.data_ptr().toint()
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.a_stages
                if kt >= self.a_stages:
                    cute.arch.mbarrier_wait(a_empty + stage, ((kt // self.a_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        a_full + stage, self.a_stage_bytes + 512
                    )
                    _bulk_load_g2s(
                        sfa_dst + stage * 512,
                        sfa_src + Int64(kt) * 512,
                        512,
                        (a_full + stage).toint(),
                    )
                if cutlass.const_expr(self.weight_panels):
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, 0, 0, n_tile * self.kt_total + kt_start + kt)],
                        tAsA[(None, stage)],
                        tma_bar_ptr=a_full + stage,
                        cache_policy=Int64(_EVICT_FIRST),
                    )
                else:
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, n_tile, kt_start + kt, 0)],
                        tAsA[(None, stage)],
                        tma_bar_ptr=a_full + stage,
                        cache_policy=Int64(_EVICT_FIRST),
                    )
        elif warp_idx == _X_WARP:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
                if cutlass.const_expr(self.ar_push != 0):
                    # Release the Lamport finish / attn_res grid only after every preceding grid
                    # on the workspace has completed.
                    _griddepcontrol_launch_dependents()
            if cutlass.const_expr(self.preq):
                sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
                gB = cute.local_tile(
                    mXt, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
                )
                tCgB = tiled_mma.get_slice(0).partition_B(gB)
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_x,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
                sfb_base = storage.sSFB.data_ptr().toint()
                for kt in cutlass.range(kt_count, unroll=1):
                    stage = kt % self.b_stages
                    if kt >= self.b_stages:
                        cute.arch.mbarrier_wait(b_empty + stage, ((kt // self.b_stages) & 1) ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            b_full + stage, self.b_stage_bytes + self.sf_stage_bytes
                        )
                        _bulk_load_g2s(
                            sfb_base + stage * self.sf_stage_bytes,
                            xs_ptr.toint() + Int64((kt_start + kt) * self.sf_stage_bytes),
                            self.sf_stage_bytes,
                            (b_full + stage).toint(),
                        )
                    cute.copy(
                        tma_atom_x,
                        tBgB[(None, 0, kt_start + kt, 0)],
                        tBsB[(None, stage)],
                        tma_bar_ptr=b_full + stage,
                    )
            else:
                sX = cute.make_tensor(
                    cute.recast_ptr(storage.sXM.data_ptr(), dtype=cutlass.BFloat16), x_layout
                )
                gX = cute.local_tile(mXt, (self.mma_n, CTA_K), (0, None))
                tXsX, tXgX = cpasync.tma_partition(
                    tma_atom_x,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sX, 0, 2),
                    cute.group_modes(gX, 0, 2),
                )
                for kt in cutlass.range(kt_count, unroll=1):
                    stage = kt % self.x_stages
                    if kt >= self.x_stages:
                        cute.arch.mbarrier_wait(x_empty + stage, ((kt // self.x_stages) & 1) ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(x_full + stage, self.x_stage_bytes)
                    cute.copy(
                        tma_atom_x,
                        tXgX[(None, kt_start + kt)],
                        tXsX[(None, stage)],
                        tma_bar_ptr=x_full + stage,
                    )
        elif warp_idx == _MMA_WARP:
            self.mma_warp(
                tiled_mma,
                storage,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
                a_full,
                a_empty,
                b_full,
                b_empty,
                acc_full,
                tmem_ready,
                tmem_free,
                tmem_holding_buf,
                kt_count,
            )
        elif warp_idx >= _QUANT_WARP0:
            q = tidx - _QUANT_WARP0 * 32
            if cutlass.const_expr(not self.preq):
                self.quantize_activations(
                    storage,
                    q,
                    kt_count,
                    x_full,
                    x_empty,
                    b_full,
                    b_empty,
                )
            if cutlass.const_expr(S > 1):
                cute.arch.barrier(
                    barrier_id=_QUANT_DONE_BARRIER_ID, number_of_threads=self.quant_threads
                )
                if warp_idx < _QUANT_WARP0 + 4:
                    cute.arch.cluster_wait()
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if q == 0:
                        for p in cutlass.range_constexpr(1, S):
                            _mbarrier_arrive_remote(peers_quantized.toint(), (rank + p) % S)
            if warp_idx < _QUANT_WARP0 + 4:
                self.epilogue(
                    tiled_mma,
                    storage,
                    mOut,
                    m,
                    q,
                    n_tile,
                    rank,
                    acc_full,
                    tmem_ready,
                    tmem_free,
                    mbox_full,
                    peers_quantized,
                    tmem_holding_buf,
                    ar_peers,
                    ar_mc,
                    ar_flags,
                    ar_rank,
                )
        if cutlass.const_expr(S > 1):
            if warp_idx < _QUANT_WARP0 or warp_idx >= _QUANT_WARP0 + 4:
                cute.arch.cluster_wait()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

    @cute.jit
    def mma_warp(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        a_full,
        a_empty,
        b_full,
        b_empty,
        acc_full,
        tmem_ready,
        tmem_free,
        tmem_holding_buf,
        kt_count: Int32,
    ):
        cute.arch.alloc_tmem(_TMEM_COLS, tmem_holding_buf)
        cute.arch.relinquish_tmem_alloc_permit()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(tmem_ready)

        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfa_layout, (None, None, None, 0))
            ),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n + _SF_TMEM_COLS, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfb_layout, (None, None, None, 0))
            ),
        )
        s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_partition_sf(
            storage.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_partition_sf(
            storage.sSFB.get_tensor(sfb_layout), tCtSFB
        )
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        num_kphases = cute.size(tCrA, mode=[2])

        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        for kt in cutlass.range(kt_count, unroll=1):
            a_stage = kt % self.a_stages
            b_stage = kt % self.b_stages
            cute.arch.mbarrier_wait(a_full + a_stage, (kt // self.a_stages) & 1)
            cute.arch.mbarrier_wait(b_full + b_stage, (kt // self.b_stages) & 1)
            cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, a_stage)], tCtSFA_s2t)
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, b_stage)], tCtSFB_s2t)
            for kp in cutlass.range_constexpr(num_kphases):
                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[(None, None, kp, a_stage)],
                    tCrB[(None, None, kp, b_stage)],
                    tCtAcc,
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(a_empty + a_stage)
                tcgen05.commit(b_empty + b_stage)
        with cute.arch.elect_one():
            tcgen05.commit(acc_full)

        cute.arch.mbarrier_wait(tmem_free, 0)
        cute.arch.dealloc_tmem(acc_tmem_ptr, _TMEM_COLS)

    @cute.jit
    def quantize_activations(
        self,
        storage,
        q: Int32,
        kt_count: Int32,
        x_full,
        x_empty,
        b_full,
        b_empty,
    ):
        """Quantize BF16 activation tiles into the swizzled MXFP8 UMMA B layout."""
        x_base = storage.sXM.data_ptr().toint()
        b_base = storage.sB.data_ptr().toint()
        sf_base = storage.sSFB.data_ptr().toint()
        group_threads = 32 * self.warps_per_group
        gq = q % group_threads
        for kt in cutlass.range(q // group_threads, kt_count, self.quant_groups, unroll=1):
            x_stage = kt % self.x_stages
            b_stage = kt % self.b_stages
            cute.arch.mbarrier_wait(x_full + x_stage, (kt // self.x_stages) & 1)
            if kt >= self.b_stages:
                cute.arch.mbarrier_wait(b_empty + b_stage, ((kt // self.b_stages) & 1) ^ 1)
            xs = x_base + x_stage * self.x_stage_bytes
            bs = b_base + b_stage * self.b_stage_bytes
            ss = sf_base + b_stage * self.sf_stage_bytes
            for j in cutlass.range_constexpr(self.mma_n * 4 // group_threads):
                item = gq + group_threads * j
                r = item >> 2
                g = item & 3
                rot = item >> 1
                xrow = xs + r * (CTA_K * 2) + g * 64
                ws = []
                for v in cutlass.range_constexpr(4):
                    ws.append(_lds_v4_b32(xrow + ((v + rot) & 3) * 16))
                amax = _abs_max_bf16x32([w for quad in ws for w in quad])
                e_a = _ue8m0_of_amax(amax)
                inv = _bf16x2_inv_scale(e_a)
                brow = bs + r * CTA_K
                swz = r & 7
                for v in cutlass.range_constexpr(4):
                    sub = (v + rot) & 3
                    p0, p1 = _quant_bf16x8_to_e4m3(*ws[v], inv)
                    unit = g * 2 + (sub >> 1)
                    _sts_v2_b32(brow + ((unit ^ swz) << 4) + (sub & 1) * 8, p0, p1)
                _sts_u8(ss + (r & 31) * 16 + (r >> 5) * 4 + g, e_a)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(x_empty + x_stage)
                cute.arch.mbarrier_arrive(b_full + b_stage)

    @cute.jit
    def epilogue(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        mOut: cute.Tensor,
        m: Int32,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
        acc_full,
        tmem_ready,
        tmem_free,
        mbox_full,
        peers_quantized,
        tmem_holding_buf,
        ar_peers: Optional[Int64] = None,
        ar_mc: Optional[Int64] = None,
        ar_flags: Optional[Int64] = None,
        ar_rank: Optional[Int32] = None,
    ):
        S = self.split_k
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        cute.arch.mbarrier_wait(tmem_ready, 0)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tAcc = tCtAcc[((None, None), 0, 0)]
        copy_atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(self.mma_n)), cutlass.Float32
        )
        tiled_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc)
        thr_t2r = tiled_t2r.get_slice(q)
        tTR_tAcc = thr_t2r.partition_S(tAcc)
        tTR_cAcc = thr_t2r.partition_D(cute.make_identity_tensor((MMA_M, self.mma_n)))
        rAcc = cute.make_rmem_tensor(tTR_cAcc.shape, cutlass.Float32)

        cute.arch.mbarrier_wait(acc_full, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute.copy(tiled_t2r, tTR_tAcc, rAcc)
        cute.arch.fence_view_async_tmem_load()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(tmem_free)

        n_base = n_tile * MMA_M
        nchunks = cute.size(rAcc) // 4
        m_store = m
        if cutlass.const_expr(self.n % MMA_M != 0):
            row0, _ = tTR_cAcc[0]
            if n_base + row0 >= self.n:
                m_store = Int32(0)
        stage_out = storage.sB.data_ptr().toint()
        if cutlass.const_expr(self.ar_push != 0 and S == 1):
            self._push_lamport(
                storage,
                rAcc,
                tTR_cAcc,
                m,
                q,
                n_base,
                ar_peers,
                ar_mc,
                ar_flags,
                ar_rank,
            )
        elif cutlass.const_expr(S == 1):
            for i in cutlass.range_constexpr(nchunks * 4):
                row, col = tTR_cAcc[i]
                if col < m_store:
                    mOut[col, n_base + row] = rAcc[i].to(cutlass.BFloat16)
        else:
            mbox_base = storage.sXM.data_ptr().toint()
            stage_base = storage.sA.data_ptr().toint()
            mbar_addr = mbox_full.toint()
            slot_bytes = self.chunks_cap * MMA_M * 16
            my_chunks = Int32(0)
            for c in cutlass.range_constexpr(nchunks):
                _, col0 = tTR_cAcc[4 * c]
                if col0 < m:
                    if rank == c % S:
                        my_chunks = my_chunks + 1
                    else:
                        _sts_v4_f32(
                            stage_base + (c % S) * slot_bytes + ((c // S) * MMA_M + q) * 16,
                            rAcc[4 * c],
                            rAcc[4 * c + 1],
                            rAcc[4 * c + 2],
                            rAcc[4 * c + 3],
                        )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
            if q == 0:
                cute.arch.mbarrier_wait(peers_quantized, 0)
                for o in cutlass.range_constexpr(S):
                    if rank != o:
                        sent = Int32(0)
                        for c in cutlass.range_constexpr(o, nchunks, S):
                            _, col0 = tTR_cAcc[4 * c]
                            if col0 < m:
                                sent = sent + 1
                        if sent > 0:
                            slot = rank
                            if rank > o:
                                slot = rank - 1
                            _bulk_copy_to_peer(
                                mbox_base + slot * slot_bytes,
                                stage_base + o * slot_bytes,
                                sent * (MMA_M * 16),
                                mbar_addr,
                                o,
                            )
                _bulk_commit()
            if my_chunks > 0:
                if q == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbox_full, my_chunks * ((S - 1) * MMA_M * 16)
                    )
                cute.arch.mbarrier_wait(mbox_full, 0)
                for c in cutlass.range_constexpr(nchunks):
                    _, col0 = tTR_cAcc[4 * c]
                    if col0 < m:
                        if rank == c % S:
                            for p in cutlass.range_constexpr(S - 1):
                                v0, v1, v2, v3 = _lds_v4_f32(
                                    mbox_base + p * slot_bytes + ((c // S) * MMA_M + q) * 16
                                )
                                rAcc[4 * c] = rAcc[4 * c] + v0
                                rAcc[4 * c + 1] = rAcc[4 * c + 1] + v1
                                rAcc[4 * c + 2] = rAcc[4 * c + 2] + v2
                                rAcc[4 * c + 3] = rAcc[4 * c + 3] + v3
                            for j in cutlass.range_constexpr(4):
                                row, col = tTR_cAcc[4 * c + j]
                                if cutlass.const_expr(self.ar_push == 0):
                                    if col < m_store:
                                        mOut[col, n_base + row] = rAcc[4 * c + j].to(
                                            cutlass.BFloat16
                                        )
                                else:
                                    if col < m:
                                        _sts_u16(
                                            stage_out + col * (MMA_M * 2) + row * 2,
                                            _f32_to_bf16_bits(rAcc[4 * c + j]),
                                        )
                if cutlass.const_expr(self.ar_push != 0):
                    cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
                    self._push_owned_rows(
                        stage_out,
                        my_chunks * 4,
                        rank,
                        m,
                        n_base,
                        q,
                        ar_peers,
                        ar_mc,
                        ar_flags,
                        ar_rank,
                    )
            if q == 0:
                _bulk_wait_read()

    @cute.jit
    def _push_lamport(
        self,
        storage,
        rAcc: cute.Tensor,
        tTR_cAcc: cute.Tensor,
        m: Int32,
        q: Int32,
        n_base: Int32,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        ar_rank: Int32,
    ):
        """Stage BF16 rows token-major in dead sA and push 16-byte vectors to Lamport slots."""
        stage_base = storage.sA.data_ptr().toint()
        tile_row = MMA_M * 2
        for i in cutlass.range_constexpr(cute.size(rAcc)):
            row, col = tTR_cAcc[i]
            _sts_u16(stage_base + col * tile_row + row * 2, _f32_to_bf16_bits(rAcc[i]))
        cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
        cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
        one_shot = self.ar_push == AR_PUSH_ONE_SHOT
        vecs = MMA_M // 8
        for p in cutlass.range_constexpr(self.mma_n * vecs // MMA_M):
            j = q + p * MMA_M
            t = j // vecs
            c = j - t * vecs
            if t < m and n_base + c * 8 < self.n:
                w = _lds_v4_b32(stage_base + t * tile_row + c * 16)
                dst = _lam.push_slot(
                    peer_ptrs,
                    mc_base,
                    cur,
                    nbytes,
                    t,
                    ar_rank,
                    n_base + c * 8,
                    self.ar_world,
                    self.n,
                    one_shot,
                )
                _lam.push_v4(dst, *w, one_shot)

    @cute.jit
    def _push_owned_rows(
        self,
        stage_base,
        nrows: Int32,
        rank: Int32,
        m: Int32,
        n_base: Int32,
        q: Int32,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        ar_rank: Int32,
    ):
        """Push the reduced token rows owned by this cluster rank into Lamport slots."""
        cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
        one_shot = self.ar_push == AR_PUSH_ONE_SHOT
        for p in cutlass.range(q, nrows * 16, MMA_M, unroll=1):
            r = p >> 4
            t = 4 * (rank + (r >> 2) * self.split_k) + (r & 3)
            c = p & 15
            if t < m and n_base + c * 8 < self.n:
                w = _lds_v4_b32(stage_base + t * (MMA_M * 2) + c * 16)
                dst = _lam.push_slot(
                    peer_ptrs,
                    mc_base,
                    cur,
                    nbytes,
                    t,
                    ar_rank,
                    n_base + c * 8,
                    self.ar_world,
                    self.n,
                    one_shot,
                )
                _lam.push_v4(dst, *w, one_shot)


Mxfp8LowMGemmKernel.kernel.set_name_prefix(
    Mxfp8LowMGemmKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# Mid-M Activation Quantizer + Native MXFP8 Mid-M GEMM (with R128c4 & Push-AR)
# ---------------------------------------------------------------------------


@dsl_user_op
def _paired_abs_max_bf16x32(words, *, loc=None, ip=None):
    """Reduce 16 packed BF16 values per lane across two adjacent lanes."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(word, loc=loc, ip=ip) for word in words],
            "{\n.reg .b32 a, b, c, d;\n"
            "max.xorsign.abs.bf16x2 a, $1, $2;\n"
            "max.xorsign.abs.bf16x2 b, $3, $4;\n"
            "max.xorsign.abs.bf16x2 c, $5, $6;\n"
            "max.xorsign.abs.bf16x2 d, $7, $8;\n"
            "max.xorsign.abs.bf16x2 a, a, b;\n"
            "max.xorsign.abs.bf16x2 c, c, d;\n"
            "max.xorsign.abs.bf16x2 a, a, c;\n"
            "shfl.sync.bfly.b32 b, a, 1, 31, 0xffffffff;\n"
            "max.xorsign.abs.bf16x2 $0, a, b;\n}",
            "=r,r,r,r,r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


class Mxfp8KdaOutputQuantKernel:
    """Quantize a contiguous KDA output using a lane pair per 32-value MXFP8 group."""

    THREADS = 128
    VALUES_PER_LANE = 16

    def __init__(self, k: int, sf_blocks: int, use_pdl: bool) -> None:
        self.k = k
        self.sf_blocks = sf_blocks
        self.use_pdl = use_pdl
        self.segments_per_row = k // self.VALUES_PER_LANE
        self.ctas = MMA_M * sf_blocks * self.segments_per_row // self.THREADS

    @cute.kernel
    def kernel(self, x_ptr: cute.Pointer, xq_ptr: cute.Pointer, xs_ptr: cute.Pointer, m: Int32):
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_launch_dependents()
            _griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        segment = bid * self.THREADS + tid
        row = segment // self.segments_per_row
        col = segment % self.segments_per_row * self.VALUES_PER_LANE
        sf = Int32(127)
        if row < m:
            offset = Int64(row) * self.k + col
            src = x_ptr.toint() + offset * 2
            first = _ldg_v4_b32(src)
            second = _ldg_v4_b32(src + 16)
            sf = _ue8m0_of_amax(_paired_abs_max_bf16x32((*first, *second)))
            inv = _bf16x2_inv_scale(sf)
            lo0, lo1 = _quant_bf16x8_to_e4m3(*first, inv)
            hi0, hi1 = _quant_bf16x8_to_e4m3(*second, inv)
            _stg_v4_b32(xq_ptr.toint() + offset, lo0, lo1, hi0, hi1)

        if (tid & 1) == 0:
            tile = Int64(col // CTA_K) * self.sf_blocks + row // MMA_M
            byte = (row & 31) * 16 + ((row >> 5) & 3) * 4 + ((col // SF_VEC) & 3)
            _stg_u8(xs_ptr.toint() + tile * 512 + byte, sf)


Mxfp8KdaOutputQuantKernel.kernel.set_name_prefix(
    Mxfp8KdaOutputQuantKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Mxfp8MidQuantKernel:
    """Quantize BF16 ``[M, K]`` to E4M3 + mid-M scale layout ``[K/128][sf_blocks][512 B]``.

    Small CTAs co-reside with the PDL-chained :class:`Mxfp8MidMGemmKernel` so weight TMA streams
    overlap activation quantization.
    """

    _THREADS = 128
    _ITEMS = 2

    def __init__(self, k: int, sf_blocks: int, use_pdl: bool):
        self.k = k
        self.sf_blocks = sf_blocks
        self.groups = k // SF_VEC
        self.items = MMA_M * sf_blocks * self.groups
        self.items_per_thread = self._ITEMS
        self.ctas = _ceil_div(self.items, self._THREADS * self._ITEMS)
        self.use_pdl = use_pdl
        if k == 12288:
            self.kda_output = Mxfp8KdaOutputQuantKernel(k, sf_blocks, use_pdl)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.k == 12288):
            if (m >= 120) & (m <= 192):
                self.kda_output.kernel(x_ptr, xq_ptr, xs_ptr, m).launch(
                    grid=(self.kda_output.ctas, 1, 1),
                    block=(Mxfp8KdaOutputQuantKernel.THREADS, 1, 1),
                    stream=stream,
                    use_pdl=self.use_pdl,
                )
            else:
                self.launch_scalar(x_ptr, xq_ptr, xs_ptr, m, stream)
        else:
            self.launch_scalar(x_ptr, xq_ptr, xs_ptr, m, stream)

    @cute.jit
    def launch_scalar(
        self,
        x_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(x_ptr, xq_ptr, xs_ptr, m).launch(
            grid=(self.ctas, 1, 1),
            block=(self._THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, x_ptr: cute.Pointer, xq_ptr: cute.Pointer, xs_ptr: cute.Pointer, m: Int32):
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_launch_dependents()
            _griddepcontrol_wait()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        ipt = self.items_per_thread
        rX = cute.make_rmem_tensor((ipt * 16,), Int32)
        for it in cutlass.range_constexpr(ipt):
            item = _min_s32(
                bidx * self._THREADS + tidx + it * (self.ctas * self._THREADS), self.items - 1
            )
            r = _min_s32(item // self.groups, m - 1)
            g = item - (item // self.groups) * self.groups
            src = x_ptr.toint() + Int64(r * self.k + g * SF_VEC) * 2
            for v in cutlass.range_constexpr(4):
                w0, w1, w2, w3 = _ldg_v4_b32(src + v * 16)
                rX[it * 16 + v * 4] = w0
                rX[it * 16 + v * 4 + 1] = w1
                rX[it * 16 + v * 4 + 2] = w2
                rX[it * 16 + v * 4 + 3] = w3
        for it in cutlass.range_constexpr(ipt):
            item = bidx * self._THREADS + tidx + it * (self.ctas * self._THREADS)
            if item < self.items:
                r = item // self.groups
                g = item - r * self.groups
                rr = r & (MMA_M - 1)
                sf_off = ((g >> 2) * self.sf_blocks + (r >> 7)) * 512
                sf_off = sf_off + (rr & 31) * 16 + (rr >> 5) * 4 + (g & 3)
                sf_addr = xs_ptr.toint() + Int64(sf_off)
                if r < m:
                    ws = [rX[it * 16 + i] for i in range(16)]
                    e_a = _ue8m0_of_amax(_abs_max_bf16x32(ws))
                    inv = _bf16x2_inv_scale(e_a)
                    packed = []
                    for v in cutlass.range_constexpr(4):
                        p0, p1 = _quant_bf16x8_to_e4m3(*ws[4 * v : 4 * v + 4], inv)
                        packed.extend((p0, p1))
                    dst = xq_ptr.toint() + Int64(r * self.k + g * SF_VEC)
                    _stg_v4_b32(dst, *packed[:4])
                    _stg_v4_b32(dst + 16, *packed[4:])
                    _stg_u8(sf_addr, e_a)
                else:
                    _stg_u8(sf_addr, Int32(127))


Mxfp8MidQuantKernel.kernel.set_name_prefix(
    Mxfp8MidQuantKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Mxfp8MidMGemmKernel:
    """Swap-AB native MXFP8 GEMM fed by prequantized FP8 activations (``33 <= M <= 256``).

    Supports streamed 512 B/stage weight scales, ``m_tiles >= 1`` (for ``M = 129..256``),
    ``act_r128c4=True`` (consuming R128c4 scales directly from ``situ_and_mul_mxfp8`` or
    ``mxfp8_quantize_r128c4``), cluster split-K, and MNNVL Lamport Push-AR.
    """

    _THREADS = 256
    _B_WARP = 2
    _EPI_WARP0 = 4

    def __init__(
        self,
        n: int,
        k: int,
        tactic: Mxfp8MidMTactic,
        use_pdl: bool,
        *,
        act_r128c4: bool = False,
        ar_push: int = 0,
        ar_world: int = 0,
        rows_per_owner: int = 0,
    ):
        validate_mid_tactic(n, k, tactic)
        if ar_push:
            if ar_push not in (AR_PUSH_TWO_SHOT, AR_PUSH_ONE_SHOT) or ar_world < 2:
                raise ValueError(f"invalid ar_push={ar_push} over ar_world={ar_world}")
            if tactic.m_tiles > 1:
                raise ValueError("mid-M ar_push requires m_tiles == 1")
        self.rows_per_owner = rows_per_owner
        self.act_r128c4 = act_r128c4
        self.ar_push = ar_push
        self.ar_world = ar_world
        self.n = n
        self.k = k
        self.mma_n = tactic.mma_n
        self.split_k = tactic.split_k
        self.kt_total = k // CTA_K
        self.kt_max = _ceil_div(self.kt_total, self.split_k)
        self.a_stages = min(tactic.a_stages, self.kt_max)
        self.b_stages = min(tactic.b_stages, self.kt_max)
        self.n_tiles = _ceil_div(n, MMA_M)
        self.use_pdl = use_pdl
        self.weight_panels = tactic.weight_panels
        if self.weight_panels and n % MMA_M:
            raise ValueError(f"weight_panels requires N % {MMA_M} == 0, got N={n}")
        self.mma_tiler = (MMA_M, self.mma_n, CTA_K)
        self.a_stage_bytes = MMA_M * CTA_K
        self.b_stage_bytes = self.mma_n * CTA_K
        self.sf_blocks = _sf_blocks(self.mma_n)
        self.sfb_stage_bytes = self.sf_blocks * 512
        self.m_tiles = tactic.m_tiles
        self.packed_output = (
            tactic.packed_output and ar_push == 0 and tactic.split_k == 1 and n % MMA_M == 0
        )
        self.sf_total = self.sf_blocks * self.m_tiles
        self.chunks = self.mma_n // 4
        self.chunks_cap = _ceil_div(self.chunks, self.split_k)
        self.a_region_bytes = max(self.a_stages * self.a_stage_bytes, _mid_mailbox_bytes(tactic))
        self.out_stage_bytes = self.mma_n * MMA_M * 2
        cols = self.mma_n + 2 * _SF_TMEM_COLS
        self.tmem_cols = 1 << (cols - 1).bit_length()

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(w_ptr, xq_ptr, xs_ptr, ws_ptr, out_ptr, m, stream)

    @cute.jit
    def call_ar_push(
        self,
        w_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        m: Int32,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            w_ptr,
            xq_ptr,
            xs_ptr,
            ws_ptr,
            xs_ptr,
            m,
            stream,
            ar_peers=peer_ptrs,
            ar_mc=mc_base,
            ar_flags=flags,
            ar_rank=rank,
        )

    @cute.jit
    def _launch(
        self,
        w_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
        ar_peers=None,
        ar_mc=None,
        ar_flags=None,
        ar_rank=None,
    ):
        n, k = self.n, self.k
        if cutlass.const_expr(self.weight_panels):
            mW = cute.make_tensor(
                w_ptr,
                cute.make_layout(
                    (MMA_M, CTA_K, self.n_tiles * self.kt_total),
                    stride=(CTA_K, 1, MMA_M * CTA_K),
                ),
            )
        else:
            mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mXq = cute.make_tensor(xq_ptr, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
        mWS = cute.make_tensor(
            ws_ptr, cute.make_layout((_ceil_div(n, MMA_M) * (k // CTA_K) * 512,))
        )
        mOut = cute.make_tensor(out_ptr, cute.make_layout((m, n), stride=(n, 1)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (MMA_M, self.mma_n),
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC, self.a_stages
        )
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.b_stages
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mW,
            cute.slice_(a_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mXq,
            cute.slice_(b_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            acc_full: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            mbox_full: cutlass.Int64
            peers_done: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, self.a_region_bytes], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, max(cute.cosize(b_layout.outer), self.out_stage_bytes)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            xs_ptr,
            mWS,
            mOut,
            m,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
            ar_peers,
            ar_mc,
            ar_flags,
            ar_rank,
        ).launch(
            grid=(self.n_tiles * self.m_tiles * self.split_k, 1, 1),
            block=(self._THREADS, 1, 1),
            cluster=(self.split_k, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        xs_ptr: cute.Pointer,
        mWS: cute.Tensor,
        mOut: cute.Tensor,
        m: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        ar_peers: Optional[Int64],
        ar_mc: Optional[Int64],
        ar_flags: Optional[Int64],
        ar_rank: Optional[Int32],
    ):
        S = self.split_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        rank = Int32(0)
        if cutlass.const_expr(S > 1):
            rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        tile = bidx // S
        n_tile = tile
        m_tile = Int32(0)
        if cutlass.const_expr(self.m_tiles > 1):
            n_tile = tile // self.m_tiles
            m_tile = tile - n_tile * self.m_tiles

        kt_base = self.kt_total // S
        kt_rem = self.kt_total % S
        kt_count = Int32(kt_base)
        kt_start = rank * kt_base
        if cutlass.const_expr(kt_rem > 0):
            if rank < kt_rem:
                kt_count = kt_count + 1
                kt_start = kt_start + rank
            else:
                kt_start = kt_start + kt_rem

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()

        if warp_idx == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(a_empty + i, 1)
                for i in cutlass.range_constexpr(self.b_stages):
                    cute.arch.mbarrier_init(b_full + i, 1)
                    cute.arch.mbarrier_init(b_empty + i, 1)
                cute.arch.mbarrier_init(storage.acc_full, 1)
                cute.arch.mbarrier_init(storage.tmem_ready, 1)
                cute.arch.mbarrier_init(storage.tmem_free, 4)
                cute.arch.mbarrier_init(storage.mbox_full, 1)
                cute.arch.mbarrier_init(storage.peers_done, max(S - 1, 1))
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(S > 1):
            cute.arch.cluster_arrive_relaxed()

        if warp_idx == _TMA_WARP:
            if cutlass.const_expr(self.use_pdl and self.ar_push == 0):
                _griddepcontrol_launch_dependents()
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            sfa_src = mWS.iterator.toint() + Int64(n_tile * self.kt_total + kt_start) * 512
            sfa_dst = storage.sSFA.data_ptr().toint()
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.a_stages
                if kt >= self.a_stages:
                    cute.arch.mbarrier_wait(a_empty + stage, ((kt // self.a_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        a_full + stage, self.a_stage_bytes + 512
                    )
                    _bulk_load_g2s(
                        sfa_dst + stage * 512,
                        sfa_src + Int64(kt) * 512,
                        512,
                        (a_full + stage).toint(),
                    )
                if cutlass.const_expr(self.weight_panels):
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, 0, 0, n_tile * self.kt_total + kt_start + kt)],
                        tAsA[(None, stage)],
                        tma_bar_ptr=a_full + stage,
                        cache_policy=Int64(_EVICT_FIRST),
                    )
                else:
                    cute.copy(
                        tma_atom_a,
                        tAgA[(None, n_tile, kt_start + kt, 0)],
                        tAsA[(None, stage)],
                        tma_bar_ptr=a_full + stage,
                        cache_policy=Int64(_EVICT_FIRST),
                    )
        elif warp_idx == self._B_WARP:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
                if cutlass.const_expr(self.ar_push != 0):
                    _griddepcontrol_launch_dependents()
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tCgB = tiled_mma.get_slice(0).partition_B(gB)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            sfb_base = storage.sSFB.data_ptr().toint()
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.b_stages
                if kt >= self.b_stages:
                    cute.arch.mbarrier_wait(b_empty + stage, ((kt // self.b_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        b_full + stage, self.b_stage_bytes + self.sfb_stage_bytes
                    )
                    if cutlass.const_expr(self.act_r128c4):
                        for rb in cutlass.range_constexpr(self.sf_blocks):
                            _bulk_load_g2s(
                                sfb_base + stage * self.sfb_stage_bytes + rb * 512,
                                xs_ptr.toint()
                                + Int64(
                                    ((m_tile * self.sf_blocks + rb) * self.kt_total + kt_start + kt)
                                    * 512
                                ),
                                512,
                                (b_full + stage).toint(),
                            )
                    else:
                        _bulk_load_g2s(
                            sfb_base + stage * self.sfb_stage_bytes,
                            xs_ptr.toint()
                            + Int64(
                                ((kt_start + kt) * self.sf_total + m_tile * self.sf_blocks) * 512
                            ),
                            self.sfb_stage_bytes,
                            (b_full + stage).toint(),
                        )
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, m_tile, kt_start + kt, 0)],
                    tBsB[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
        elif warp_idx == _MMA_WARP:
            self.mma_warp(
                tiled_mma,
                storage,
                kt_count,
                a_layout,
                b_layout,
                sfa_layout,
                sfb_layout,
            )
        elif warp_idx >= self._EPI_WARP0:
            m_epi = m
            m_off = Int32(0)
            if cutlass.const_expr(self.m_tiles > 1):
                m_off = m_tile * self.mma_n
                m_epi = _min_s32(m - m_off, Int32(self.mma_n))
            self.epilogue(
                tiled_mma,
                storage,
                mOut,
                m_epi,
                tidx - 32 * self._EPI_WARP0,
                n_tile,
                rank,
                ar_peers,
                ar_mc,
                ar_flags,
                ar_rank,
                m_off,
            )
        if cutlass.const_expr(S > 1):
            if warp_idx < self._EPI_WARP0:
                cute.arch.cluster_wait()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

    @cute.jit
    def mma_warp(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        kt_count: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
    ):
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()

        cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding_buf)
        cute.arch.relinquish_tmem_alloc_permit()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_ready)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfa_layout, (None, None, None, 0))
            ),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_tmem_ptr + self.mma_n + _SF_TMEM_COLS, dtype=cutlass.Float8E8M0FNU),
            blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma, self.mma_tiler, SF_VEC, cute.slice_(sfb_layout, (None, None, None, 0))
            ),
        )
        s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_partition_sf(
            storage.sSFA.get_tensor(sfa_layout), tCtSFA
        )
        s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_partition_sf(
            storage.sSFB.get_tensor(sfb_layout), tCtSFB
        )
        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        num_kphases = cute.size(tCrA, mode=[2])

        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        for kt in cutlass.range(kt_count, unroll=1):
            a_stage = kt % self.a_stages
            b_stage = kt % self.b_stages
            cute.arch.mbarrier_wait(a_full + a_stage, (kt // self.a_stages) & 1)
            cute.arch.mbarrier_wait(b_full + b_stage, (kt // self.b_stages) & 1)
            cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, a_stage)], tCtSFA_s2t)
            cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, b_stage)], tCtSFB_s2t)
            for kp in cutlass.range_constexpr(num_kphases):
                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[(None, None, kp, a_stage)],
                    tCrB[(None, None, kp, b_stage)],
                    tCtAcc,
                )
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            with cute.arch.elect_one():
                tcgen05.commit(a_empty + a_stage)
                tcgen05.commit(b_empty + b_stage)
        with cute.arch.elect_one():
            tcgen05.commit(storage.acc_full)

        cute.arch.mbarrier_wait(storage.tmem_free, 0)
        cute.arch.dealloc_tmem(acc_tmem_ptr, self.tmem_cols)

    @cute.jit
    def epilogue(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        mOut: cute.Tensor,
        m: Int32,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
        ar_peers: Optional[Int64],
        ar_mc: Optional[Int64],
        ar_flags: Optional[Int64],
        ar_rank: Optional[Int32],
        m_off: Optional[Int32] = None,
    ):
        S = self.split_k
        if cutlass.const_expr(self.use_pdl):
            _griddepcontrol_wait()
        cute.arch.mbarrier_wait(storage.tmem_ready, 0)
        acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        tAcc = tCtAcc[((None, None), 0, 0)]
        cAcc = cute.make_identity_tensor((MMA_M, self.mma_n))
        blk = 32
        tiled_t2r = tcgen05.make_tmem_copy(
            cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(blk)), cutlass.Float32),
            cute.local_tile(tAcc, (MMA_M, blk), (0, 0)),
        )
        thr_t2r = tiled_t2r.get_slice(q)
        out_base = storage.sB.data_ptr().toint()
        out_gmem = mOut.iterator.toint() + Int64(n_tile * MMA_M * 2)
        if cutlass.const_expr(self.m_tiles > 1):
            out_gmem = out_gmem + Int64(m_off) * Int64(self.n * 2)
        row_stride = Int64(self.n * 2)
        store_cols = Int32(16)
        if cutlass.const_expr(self.n % MMA_M != 0):
            if n_tile * MMA_M + (q & 15) * 8 >= self.n:
                store_cols = Int32(0)

        if cutlass.const_expr(self.packed_output):
            # Each lane owns two tokens for a single feature. Even lanes store the first
            # token from both lanes; odd lanes store the second in the same feature order.
            byte_order = Int32(0x5410)
            if (q & 1) != 0:
                byte_order = Int32(0x3276)

        cute.arch.mbarrier_wait(storage.acc_full, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        if cutlass.const_expr(S > 1):
            cute.arch.cluster_wait()
            cute.arch.fence_proxy("async.shared", space="cta")
            if q == 0:
                for p in cutlass.range_constexpr(1, S):
                    _mbarrier_arrive_remote(storage.peers_done.toint(), (rank + p) % S)
            cute.arch.mbarrier_wait(storage.peers_done, 0)

        mbox_base = storage.sA.data_ptr().toint()
        mbar_addr = storage.mbox_full.toint()
        slot_bytes = self.chunks_cap * MMA_M * 16
        rOwn = cute.make_rmem_tensor((self.chunks_cap * 4,), cutlass.Float32)
        nblk = self.mma_n // blk
        tTR_cAcc0 = thr_t2r.partition_D(cute.local_tile(cAcc, (MMA_M, blk), (0, 0)))
        rBuf = [cute.make_rmem_tensor(tTR_cAcc0.shape, cutlass.Float32) for _ in range(2)]
        cute.copy(
            tiled_t2r, thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, 0))), rBuf[0]
        )
        for j in cutlass.range_constexpr(nblk):
            cute.arch.fence_view_async_tmem_load()
            rAcc = rBuf[j % 2]
            if cutlass.const_expr(j + 1 < nblk):
                cute.copy(
                    tiled_t2r,
                    thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, j + 1))),
                    rBuf[(j + 1) % 2],
                )
            for c4 in cutlass.range_constexpr(blk // 4):
                c = j * (blk // 4) + c4
                if cutlass.const_expr(self.packed_output):
                    for pair in cutlass.range_constexpr(2):
                        row = 4 * c + 2 * pair + (q & 1)
                        addr = out_gmem + Int64(row) * row_stride + Int64(q & ~1) * 2
                        _store_output_pair(
                            addr,
                            byte_order,
                            Int32(row < m),
                            rAcc[4 * c4 + 2 * pair],
                            rAcc[4 * c4 + 2 * pair + 1],
                        )
                elif cutlass.const_expr(S == 1):
                    if 4 * c < m:
                        for v in cutlass.range_constexpr(4):
                            _sts_u16(
                                out_base + (4 * c + v) * (MMA_M * 2) + q * 2,
                                _f32_to_bf16_bits(rAcc[4 * c4 + v]),
                            )
                else:
                    if rank == c % S:
                        for v in cutlass.range_constexpr(4):
                            rOwn[(c // S) * 4 + v] = rAcc[4 * c4 + v]
                    else:
                        if 4 * c < m:
                            slot = rank
                            if rank > c % S:
                                slot = rank - 1
                            _st_async_v4_f32(
                                mbox_base + slot * slot_bytes + ((c // S) * MMA_M + q) * 16,
                                rAcc[4 * c4],
                                rAcc[4 * c4 + 1],
                                rAcc[4 * c4 + 2],
                                rAcc[4 * c4 + 3],
                                mbar_addr,
                                c % S,
                            )
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_free)

        if cutlass.const_expr(S == 1 and not self.packed_output):
            cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
            if cutlass.const_expr(self.ar_push != 0):
                self._push_staged_rows(
                    out_base, m, rank, m, n_tile, q, store_cols, ar_peers, ar_mc, ar_flags, ar_rank
                )
            else:
                for p in cutlass.range(q, m * store_cols, MMA_M, unroll=1):
                    t = p >> 4
                    col = (p & 15) * 16
                    w0, w1, w2, w3 = _lds_v4_b32(out_base + t * (MMA_M * 2) + col)
                    if cutlass.const_expr(self.rows_per_owner):
                        address = self._owner_address(mOut.iterator, m_off + t, n_tile, col)
                    else:
                        address = out_gmem + Int64(t) * row_stride + col
                    _stg_v4_b32(address, w0, w1, w2, w3)
        elif cutlass.const_expr(S > 1):
            active = (m + 3) >> 2
            my_chunks = Int32(0)
            if active > rank:
                my_chunks = (active - rank + S - 1) // S
            if my_chunks > 0:
                if q == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        storage.mbox_full, my_chunks * ((S - 1) * MMA_M * 16)
                    )
                cute.arch.mbarrier_wait(storage.mbox_full, 0)
                for i in cutlass.range_constexpr(self.chunks_cap):
                    if i < my_chunks:
                        acc = [rOwn[i * 4 + v] for v in range(4)]
                        for p in cutlass.range_constexpr(S - 1):
                            v0, v1, v2, v3 = _lds_v4_f32(
                                mbox_base + p * slot_bytes + (i * MMA_M + q) * 16
                            )
                            acc[0] = acc[0] + v0
                            acc[1] = acc[1] + v1
                            acc[2] = acc[2] + v2
                            acc[3] = acc[3] + v3
                        for v in cutlass.range_constexpr(4):
                            _sts_u16(
                                out_base + (4 * (rank + i * S) + v) * (MMA_M * 2) + q * 2,
                                _f32_to_bf16_bits(acc[v]),
                            )
                cute.arch.barrier(barrier_id=_EPI_BARRIER_ID, number_of_threads=MMA_M)
                if cutlass.const_expr(self.ar_push != 0):
                    self._push_staged_rows(
                        out_base,
                        my_chunks * 4,
                        rank,
                        m,
                        n_tile,
                        q,
                        store_cols,
                        ar_peers,
                        ar_mc,
                        ar_flags,
                        ar_rank,
                    )
                else:
                    for p in cutlass.range(q, my_chunks * 4 * store_cols, MMA_M, unroll=1):
                        r = p >> 4
                        t = 4 * (rank + (r >> 2) * S) + (r & 3)
                        if t < m:
                            col = (p & 15) * 16
                            w0, w1, w2, w3 = _lds_v4_b32(out_base + t * (MMA_M * 2) + col)
                            _stg_v4_b32(out_gmem + Int64(t) * row_stride + col, w0, w1, w2, w3)

    @cute.jit
    def _owner_address(self, destinations, token: Int32, tile: Int32, column_bytes: Int32):
        # Each peer consumes all four projections for its own rows.
        owner = token // self.rows_per_owner
        local_row = token % self.rows_per_owner
        base = cute.arch.load(destinations + owner, Int64)
        return base + Int64(local_row * self.n * 2 + tile * MMA_M * 2 + column_bytes)

    @cute.jit
    def _push_staged_rows(
        self,
        stage_base,
        nrows: Int32,
        rank: Int32,
        m: Int32,
        n_tile: Int32,
        q: Int32,
        store_cols: Int32,
        peer_ptrs: Int64,
        mc_base: Int64,
        flags: Int64,
        ar_rank: Int32,
    ):
        cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
        one_shot = self.ar_push == AR_PUSH_ONE_SHOT
        for p in cutlass.range(q, nrows * store_cols, MMA_M, unroll=1):
            r = p >> 4
            t = r
            if cutlass.const_expr(self.split_k > 1):
                t = 4 * (rank + (r >> 2) * self.split_k) + (r & 3)
            if t < m:
                c = p & 15
                w0, w1, w2, w3 = _lds_v4_b32(stage_base + t * (MMA_M * 2) + c * 16)
                dst = _lam.push_slot(
                    peer_ptrs,
                    mc_base,
                    cur,
                    nbytes,
                    t,
                    ar_rank,
                    n_tile * MMA_M + c * 8,
                    self.ar_world,
                    self.n,
                    one_shot,
                )
                _lam.push_v4(dst, w0, w1, w2, w3, one_shot)


Mxfp8MidMGemmKernel.kernel.set_name_prefix(
    Mxfp8MidMGemmKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


class Mxfp8MidPersistentGemmKernel:
    """Persistent SM103 mid-M MXFP8 GEMM (``split_k == 1``, ``m_tiles == 1``, ``packed_output``).

    Launches ``min(tactic.persistent_sms, n_tiles)`` CTAs that stride over N-tiles while keeping
    the weight/activation TMA rings and TMEM allocation hot across wave boundaries. Produces
    bit-identical outputs to :class:`Mxfp8MidMGemmKernel`.
    """

    _B_WARP = 2
    _EPI_WARP0 = 4
    _THREADS = 256

    def __init__(self, n: int, k: int, tactic: Mxfp8MidMTactic, use_pdl: bool):
        validate_mid_tactic(n, k, tactic)
        if (
            tactic.split_k != 1
            or tactic.m_tiles != 1
            or not tactic.packed_output
            or n % MMA_M != 0
            or tactic.persistent_sms < 1
        ):
            raise ValueError(f"invalid persistent mid-M tactic {tactic} for N={n}, K={k}")
        self.n = n
        self.k = k
        self.mma_n = tactic.mma_n
        self.kt_total = k // CTA_K
        self.a_stages = min(tactic.a_stages, self.kt_total)
        self.b_stages = min(tactic.b_stages, self.kt_total)
        self.n_tiles = n // MMA_M
        self.num_sms = min(tactic.persistent_sms, self.n_tiles)
        self.use_pdl = use_pdl
        self.weight_panels = tactic.weight_panels
        self.mma_tiler = (MMA_M, self.mma_n, CTA_K)
        self.a_stage_bytes = MMA_M * CTA_K
        self.b_stage_bytes = self.mma_n * CTA_K
        self.sf_blocks = _sf_blocks(self.mma_n)
        self.sfb_stage_bytes = self.sf_blocks * 512
        self.blk = 32 if self.mma_n % 32 == 0 else 16
        cols = self.mma_n + 2 * _SF_TMEM_COLS
        self.tmem_cols = 1 << (cols - 1).bit_length()

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        m: Int32,
        stream: cuda.CUstream,
    ):
        n, k = self.n, self.k
        if cutlass.const_expr(self.weight_panels):
            mW = cute.make_tensor(
                w_ptr,
                cute.make_layout(
                    (MMA_M, CTA_K, self.n_tiles * self.kt_total),
                    stride=(CTA_K, 1, MMA_M * CTA_K),
                ),
            )
        else:
            mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mXq = cute.make_tensor(xq_ptr, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
        mWS = cute.make_tensor(ws_ptr, cute.make_layout((self.n_tiles * self.kt_total * 512,)))
        mOut = cute.make_tensor(out_ptr, cute.make_layout((m, n), stride=(n, 1)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            SF_VEC,
            tcgen05.CtaGroup.ONE,
            (MMA_M, self.mma_n),
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, SF_VEC, self.a_stages
        )
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, SF_VEC, self.b_stages
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mW,
            cute.slice_(a_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mXq,
            cute.slice_(b_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )

        @cute.struct
        class SharedStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            acc_full: cutlass.Int64
            acc_empty: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(a_layout.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_layout.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            xs_ptr,
            mWS,
            mOut,
            m,
            a_layout,
            b_layout,
            sfa_layout,
            sfb_layout,
        ).launch(
            grid=(self.num_sms, 1, 1),
            block=(self._THREADS, 1, 1),
            cluster=(1, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        xs_ptr: cute.Pointer,
        mWS: cute.Tensor,
        mOut: cute.Tensor,
        m: Int32,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        storage = utils.SmemAllocator().allocate(self.shared_storage)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()

        if warp_idx == _TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(self.a_stages):
                    cute.arch.mbarrier_init(a_full + i, 1)
                    cute.arch.mbarrier_init(a_empty + i, 1)
                for i in cutlass.range_constexpr(self.b_stages):
                    cute.arch.mbarrier_init(b_full + i, 1)
                    cute.arch.mbarrier_init(b_empty + i, 1)
                cute.arch.mbarrier_init(storage.acc_full, 1)
                cute.arch.mbarrier_init(storage.acc_empty, 4)
                cute.arch.mbarrier_init(storage.tmem_ready, 1)
                cute.arch.mbarrier_init(storage.tmem_free, 4)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        nt_step = Int32(self.num_sms)
        if warp_idx == _TMA_WARP:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_launch_dependents()
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tiled_mma.get_slice(0).partition_A(gA), 0, 3),
            )
            sfa_dst = storage.sSFA.data_ptr().toint()
            ws_base = mWS.iterator.toint()
            step = Int32(0)
            nt = bidx
            while nt < self.n_tiles:
                for kt in cutlass.range(self.kt_total, unroll=1):
                    stage = step % self.a_stages
                    if step >= self.a_stages:
                        cute.arch.mbarrier_wait(a_empty + stage, ((step // self.a_stages) & 1) ^ 1)
                    tl_idx = nt * self.kt_total + kt
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            a_full + stage, self.a_stage_bytes + 512
                        )
                        _bulk_load_g2s(
                            sfa_dst + stage * 512,
                            ws_base + Int64(tl_idx) * 512,
                            512,
                            (a_full + stage).toint(),
                        )
                    if cutlass.const_expr(self.weight_panels):
                        cute.copy(
                            tma_atom_a,
                            tAgA[(None, 0, 0, tl_idx)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=a_full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                    else:
                        cute.copy(
                            tma_atom_a,
                            tAgA[(None, nt, kt, 0)],
                            tAsA[(None, stage)],
                            tma_bar_ptr=a_full + stage,
                            cache_policy=Int64(_EVICT_FIRST),
                        )
                    step = step + 1
                nt = nt + nt_step

        elif warp_idx == self._B_WARP:
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tiled_mma.get_slice(0).partition_B(gB), 0, 3),
            )
            sfb_base = storage.sSFB.data_ptr().toint()
            xs_base = xs_ptr.toint()
            step = Int32(0)
            nt = bidx
            while nt < self.n_tiles:
                for kt in cutlass.range(self.kt_total, unroll=1):
                    stage = step % self.b_stages
                    if step >= self.b_stages:
                        cute.arch.mbarrier_wait(b_empty + stage, ((step // self.b_stages) & 1) ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            b_full + stage, self.b_stage_bytes + self.sfb_stage_bytes
                        )
                        _bulk_load_g2s(
                            sfb_base + stage * self.sfb_stage_bytes,
                            xs_base + Int64(kt * self.sf_blocks) * 512,
                            self.sfb_stage_bytes,
                            (b_full + stage).toint(),
                        )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, 0, kt, 0)],
                        tBsB[(None, stage)],
                        tma_bar_ptr=b_full + stage,
                    )
                    step = step + 1
                nt = nt + nt_step

        elif warp_idx == _MMA_WARP:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding_buf)
            cute.arch.relinquish_tmem_alloc_permit()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(storage.tmem_ready)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
            )
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
            tCtSFA = cute.make_tensor(
                cute.recast_ptr(acc_tmem_ptr + self.mma_n, dtype=cutlass.Float8E8M0FNU),
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    self.mma_tiler,
                    SF_VEC,
                    cute.slice_(sfa_layout, (None, None, None, 0)),
                ),
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(
                    acc_tmem_ptr + self.mma_n + _SF_TMEM_COLS, dtype=cutlass.Float8E8M0FNU
                ),
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    self.mma_tiler,
                    SF_VEC,
                    cute.slice_(sfb_layout, (None, None, None, 0)),
                ),
            )
            s2t_sfa, tCsSFA_s2t, tCtSFA_s2t = _s2t_partition_sf(
                storage.sSFA.get_tensor(sfa_layout), tCtSFA
            )
            s2t_sfb, tCsSFB_s2t, tCtSFB_s2t = _s2t_partition_sf(
                storage.sSFB.get_tensor(sfb_layout), tCtSFB
            )
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            num_kphases = cute.size(tCrA, mode=[2])

            step = Int32(0)
            seg = Int32(0)
            nt = bidx
            while nt < self.n_tiles:
                if seg >= 1:
                    cute.arch.mbarrier_wait(storage.acc_empty, (seg & 1) ^ 1)
                    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kt in cutlass.range(self.kt_total, unroll=1):
                    a_stage = step % self.a_stages
                    b_stage = step % self.b_stages
                    cute.arch.mbarrier_wait(a_full + a_stage, (step // self.a_stages) & 1)
                    cute.arch.mbarrier_wait(b_full + b_stage, (step // self.b_stages) & 1)
                    cute.copy(s2t_sfa, tCsSFA_s2t[(None, None, None, None, a_stage)], tCtSFA_s2t)
                    cute.copy(s2t_sfb, tCsSFB_s2t[(None, None, None, None, b_stage)], tCtSFB_s2t)
                    for kp in cutlass.range_constexpr(num_kphases):
                        tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kp)].iterator)
                        tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kp)].iterator)
                        cute.gemm(
                            tiled_mma,
                            tCtAcc,
                            tCrA[(None, None, kp, a_stage)],
                            tCrB[(None, None, kp, b_stage)],
                            tCtAcc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(a_empty + a_stage)
                        tcgen05.commit(b_empty + b_stage)
                    step = step + 1
                with cute.arch.elect_one():
                    tcgen05.commit(storage.acc_full)
                seg = seg + 1
                nt = nt + nt_step

            cute.arch.mbarrier_wait(storage.tmem_free, 0)
            cute.arch.dealloc_tmem(acc_tmem_ptr, self.tmem_cols)

        elif warp_idx >= self._EPI_WARP0:
            q = tidx - 32 * self._EPI_WARP0
            if cutlass.const_expr(self.use_pdl):
                _griddepcontrol_wait()
            cute.arch.mbarrier_wait(storage.tmem_ready, 0)
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
            )
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tAcc = cute.make_tensor(acc_tmem_ptr, tiled_mma.make_fragment_C(acc_shape).layout)[
                ((None, None), 0, 0)
            ]
            cAcc = cute.make_identity_tensor((MMA_M, self.mma_n))
            blk = self.blk
            tiled_t2r = tcgen05.make_tmem_copy(
                cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(blk)), cutlass.Float32),
                cute.local_tile(tAcc, (MMA_M, blk), (0, 0)),
            )
            thr_t2r = tiled_t2r.get_slice(q)
            nblk = self.mma_n // blk
            tTR_cAcc0 = thr_t2r.partition_D(cute.local_tile(cAcc, (MMA_M, blk), (0, 0)))
            rBuf = [cute.make_rmem_tensor(tTR_cAcc0.shape, cutlass.Float32) for _ in range(2)]
            byte_order = Int32(0x5410)
            if (q & 1) != 0:
                byte_order = Int32(0x3276)
            row_stride = Int64(self.n * 2)
            out_base = mOut.iterator.toint()
            seg = Int32(0)
            nt = bidx
            while nt < self.n_tiles:
                cute.arch.mbarrier_wait(storage.acc_full, seg & 1)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                out_gmem = out_base + Int64(nt * MMA_M * 2)
                cute.copy(
                    tiled_t2r,
                    thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, 0))),
                    rBuf[0],
                )
                for j in cutlass.range_constexpr(nblk):
                    cute.arch.fence_view_async_tmem_load()
                    rAcc = rBuf[j % 2]
                    if cutlass.const_expr(j + 1 < nblk):
                        cute.copy(
                            tiled_t2r,
                            thr_t2r.partition_S(cute.local_tile(tAcc, (MMA_M, blk), (0, j + 1))),
                            rBuf[(j + 1) % 2],
                        )
                    for c4 in cutlass.range_constexpr(blk // 4):
                        c = j * (blk // 4) + c4
                        for pair in cutlass.range_constexpr(2):
                            row = 4 * c + 2 * pair + (q & 1)
                            addr = out_gmem + Int64(row) * row_stride + Int64(q & ~1) * 2
                            _store_output_pair(
                                addr,
                                byte_order,
                                Int32(row < m),
                                rAcc[4 * c4 + 2 * pair],
                                rAcc[4 * c4 + 2 * pair + 1],
                            )
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(storage.acc_empty)
                seg = seg + 1
                nt = nt + nt_step
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(storage.tmem_free)


Mxfp8MidPersistentGemmKernel.kernel.set_name_prefix(
    Mxfp8MidPersistentGemmKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# ---------------------------------------------------------------------------
# SM103 Tactic Selection & Compilation Cache
# ---------------------------------------------------------------------------


def mma_n_for(m: int) -> int:
    for mma_n in SUPPORTED_MMA_N:
        if m <= mma_n:
            return mma_n
    raise ValueError(f"M={m} exceeds LOW_M_MAX={LOW_M_MAX}")


def mid_mma_n_for(m: int) -> int:
    for mma_n in SUPPORTED_MID_MMA_N:
        if m <= mma_n:
            return mma_n
    raise ValueError(f"M={m} exceeds MAX_M={MAX_M}")


def _build_low_tactic(
    m: int,
    n: int,
    k: int,
    split_k: int,
    *,
    a_stages: Optional[int] = None,
    xs: int = 8,
    bs: int = 4,
    qw: Optional[int] = None,
    qg: int = 4,
    preq: bool = False,
) -> Mxfp8LowMTactic:
    mn = mma_n_for(m)
    sk = min(split_k, k // CTA_K, 16)
    while sk >= 1:
        kt_max = _ceil_div(k // CTA_K, sk)
        if preq:
            q_w, q_g = 4, 4
            x_st = 1
            b_st = min(bs, kt_max)
        else:
            q_w = qw if qw is not None else (4 if mn <= 8 else 8)
            q_g = min(qg, q_w)
            x_st = min(xs, kt_max)
            if x_st < kt_max and x_st % q_g:
                x_st = max(q_g, (x_st // q_g) * q_g)
            b_st = min(bs, kt_max)
            if b_st < kt_max and b_st % q_g:
                b_st = max(q_g, (b_st // q_g) * q_g)
        base = Mxfp8LowMTactic(
            mma_n=mn,
            split_k=sk,
            a_stages=1,
            x_stages=x_st,
            b_stages=b_st,
            quant_warps=q_w,
            quant_groups=q_g,
        )
        if smem_bytes(n, k, base, preq=preq) <= _SMEM_CAPACITY:
            max_a = max_a_stages(n, k, base, preq=preq)
            a_st = min(a_stages, max_a) if a_stages is not None else max_a
            t = dataclasses.replace(base, a_stages=a_st)
            validate_tactic(n, k, t, preq=preq)
            return t
        sk -= 1
    raise ValueError(f"no valid Mxfp8LowMTactic for M={m}, N={n}, K={k}, preq={preq}")


def _build_mid_tactic(
    m: int,
    n: int,
    k: int,
    split_k: int,
    *,
    mma_n: Optional[int] = None,
    m_tiles: int = 1,
    bs: int = 4,
) -> Mxfp8MidMTactic:
    mn = mma_n if mma_n is not None else mid_mma_n_for(m)
    sk = min(split_k, k // CTA_K, 16)
    while sk >= 1:
        kt_max = _ceil_div(k // CTA_K, sk)
        for b_try in range(min(bs, kt_max), 0, -1):
            base = Mxfp8MidMTactic(
                mma_n=mn, split_k=sk, a_stages=1, b_stages=b_try, m_tiles=m_tiles
            )
            if mid_smem_bytes(n, k, base) <= _MID_SMEM_CAPACITY:
                t = dataclasses.replace(base, a_stages=max_mid_a_stages(n, k, base))
                validate_mid_tactic(n, k, t)
                return t
        sk -= 1
    raise ValueError(f"no valid Mxfp8MidMTactic for M={m}, N={n}, K={k}")


def _heuristic_split(n: int, k: int) -> int:
    """Cluster split-K fallback for unpinned shapes on SM103 (148 SMs)."""
    n_tiles = _ceil_div(n, MMA_M)
    kt_total = k // CTA_K
    target = max(1, 148 // max(1, n_tiles))
    return max(1, min(16, kt_total, target))


def select_lowm_tactic(
    m: int, n: int, k: int, *, device_index: int | None = None
) -> Union[Mxfp8LowMTactic, Mxfp8MidMTactic]:
    """Select the SM103 tactic for BF16-input MXFP8 GEMM ``[m, k] @ [n, k]^T``."""
    paired = (
        (n, k) == (49152, 7168)
        and 192 < m <= 240
        and (device_index is not None or torch.cuda.is_available())
        and is_full_sm103(torch.cuda.current_device() if device_index is None else device_index)
    )
    return _lowm_tactic(m, n, k, paired)


@functools.cache
def _lowm_tactic(m: int, n: int, k: int, paired: bool) -> Union[Mxfp8LowMTactic, Mxfp8MidMTactic]:
    # TP16 shapes
    if (n, k) == (3072, 7168):
        if m <= 32:
            return _build_low_tactic(m, n, k, 4, a_stages=7 if m == 6 else None)
        if m <= 128:
            return _build_mid_tactic(m, n, k, 4)
        return _build_mid_tactic(m, n, k, 2)
    if (n, k) == (768, 7168):
        if m <= 64:
            return _build_low_tactic(m, n, k, 8)
        if m <= 128:
            return _build_mid_tactic(m, n, k, 8)
        return _build_mid_tactic(m, n, k, 8, mma_n=128, m_tiles=2)
    if (n, k) == (7168, 768):
        if m <= 64:
            return _build_low_tactic(m, n, k, 1)
        return _build_mid_tactic(m, n, k, 1)
    if (n, k) == (7168, 384):
        if m <= 64:
            return _build_low_tactic(m, n, k, 1, a_stages=3, xs=3, bs=3)
        return _build_mid_tactic(m, n, k, 1, bs=3)
    if (n, k) == (7168, 256):
        if m <= 64:
            return _build_low_tactic(m, n, k, 1, xs=2, bs=2)
        return _build_mid_tactic(m, n, k, 1, bs=2)

    # TP8 & TP32 shared shapes
    if (n, k) == (6144, 7168):
        if m <= 32:
            return _build_low_tactic(m, n, k, 2, a_stages=6 if m in (6, 12) else None)
        return _build_mid_tactic(m, n, k, 2)
    if (n, k) == (7168, 1536):
        if m <= 64:
            return _build_low_tactic(m, n, k, 2)
        if m <= 128:
            return _build_mid_tactic(m, n, k, 2)
        return _build_mid_tactic(m, n, k, 1, mma_n=128, m_tiles=2)
    if (n, k) == (1536, 7168):
        if m <= 8:
            return _build_low_tactic(m, n, k, 12)
        if m <= 32:
            return _build_low_tactic(m, n, k, 8)
        if m <= 128:
            return _build_mid_tactic(m, n, k, 8)
        return _build_mid_tactic(m, n, k, 4, mma_n=128, m_tiles=2)
    if (n, k) == (384, 7168):
        if m <= 64:
            return _build_low_tactic(m, n, k, 16)
        if m <= 128:
            return _build_mid_tactic(m, n, k, 8)
        return _build_mid_tactic(m, n, k, 8, mma_n=128, m_tiles=2)

    # DEP shapes
    if (n, k) == (49152, 7168):
        if m <= 32:
            return _build_low_tactic(m, n, k, 1)
        tactic = _build_mid_tactic(m, n, k, 1)
        if 108 <= m <= 240:
            return dataclasses.replace(tactic, packed_output=True, paired_ctas=paired)
        return tactic
    if (n, k) == (7168, 12288):
        if m <= 32:
            return _build_low_tactic(m, n, k, 2)
        if m <= 192:
            return _build_mid_tactic(m, n, k, 2)
        return _build_mid_tactic(m, n, k, 1, mma_n=128, m_tiles=2)
    if (n, k) == (12288, 7168):
        if m <= 32:
            return _build_low_tactic(m, n, k, 1)
        return _build_mid_tactic(m, n, k, 1)
    if (n, k) == (7168, 6144):
        if m <= 32:
            return _build_low_tactic(m, n, k, 2)
        if m <= 160:
            return _build_mid_tactic(m, n, k, 2)
        return _build_mid_tactic(m, n, k, 1, mma_n=128, m_tiles=2)

    # KDA [f_a | b] shapes
    if (n, k) in ((224, 7168), (160, 7168)):
        if m <= 32:
            return _build_low_tactic(m, n, k, 8)
        if m <= 64:
            return _build_low_tactic(m, n, k, 14)
        if m <= 128:
            return _build_mid_tactic(m, n, k, 8)
        return _build_mid_tactic(m, n, k, 8, mma_n=128, m_tiles=2)

    # Generic fallback for any other (N, K) with N % 16 == 0, K % 128 == 0
    sk = _heuristic_split(n, k)
    if m <= 32 or (m <= 64 and k <= 1536):
        return _build_low_tactic(m, n, k, sk)
    return _build_mid_tactic(m, n, k, sk)


@functools.cache
def select_shared_verify_tactic(
    m: int, n: int, k: int
) -> Optional[Union[Mxfp8LowMTactic, Mxfp8MidMTactic]]:
    """Shorten the load pipelines of shared experts running beside the DEP32 routed experts."""
    if m not in range(18, 61, 6) or (n, k) not in ((12288, 7168), (7168, 6144)):
        return None
    if m <= 32 and n == 12288:
        return None
    tactic = _lowm_tactic(m, n, k, False)
    return dataclasses.replace(tactic, a_stages=3, b_stages=4 if m <= 32 else 2)


@functools.cache
def select_shared_verify_preq_tactic(m: int, n: int, k: int) -> Optional[Mxfp8LowMTactic]:
    """Short three-stage prequantized down-projection tactic for narrow DEP shared verify."""
    if m not in range(18, 61, 6) or (n, k) != (7168, 6144):
        return None
    return _build_low_tactic(m, n, k, 2, a_stages=3, preq=True)


@functools.cache
def select_preq_tactic(m: int, n: int, k: int) -> Union[Mxfp8LowMTactic, Mxfp8MidMTactic]:
    """Select the SM103 tactic for prequantized R128c4 MXFP8 GEMM ``[m, k] @ [n, k]^T``."""
    if (n, k) in ((7168, 256), (7168, 384), (7168, 768)):
        if m <= 64:
            return _build_low_tactic(m, n, k, 1, preq=True)
        return _build_mid_tactic(m, n, k, 1)
    if (n, k) == (7168, 6144):
        if m <= 32:
            return _build_low_tactic(m, n, k, 2, preq=True)
        if m <= 160:
            return _build_mid_tactic(m, n, k, 2)
        return _build_mid_tactic(m, n, k, 1, mma_n=128, m_tiles=2)
    base = _lowm_tactic(m, n, k, False)
    if isinstance(base, Mxfp8LowMTactic):
        return _build_low_tactic(m, n, k, base.split_k, preq=True)
    return base


@functools.cache
def select_ar_push_tactic(
    m: int, n: int, k: int
) -> Optional[Union[Mxfp8LowMTactic, Mxfp8MidMTactic]]:
    """Select the SM103 Lamport Push-AR tactic for KDA ``o_proj``, or None outside coverage."""
    if not 1 <= m <= AR_PUSH_MAX_M or (n, k) not in _AR_PUSH_SHAPES:
        return None
    if (n, k) == (7168, 1536):
        if m <= 8:
            return _build_low_tactic(m, n, k, 2)
        if m <= 32:
            return _build_low_tactic(m, n, k, 1)
        if m <= 64:
            return _build_low_tactic(m, n, k, 2)
        return _build_mid_tactic(m, n, k, 2)
    if (n, k) == (7168, 768):
        if m <= 64:
            return _build_low_tactic(m, n, k, 1)
        return _build_mid_tactic(m, n, k, 1)
    # (7168, 384) TP32 o_proj
    if m <= 64:
        return _build_low_tactic(m, n, k, 1, a_stages=3, xs=3, bs=3)
    return _build_mid_tactic(m, n, k, 1, bs=3)


def _gmem_ptr(dtype, tensor: torch.Tensor):
    return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def _dummy_ptr(dtype):
    return make_ptr(dtype, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)


@functools.cache
def _compiled_low_kernel(n: int, k: int, tactic: Mxfp8LowMTactic, use_pdl: bool, preq: bool):
    kernel = Mxfp8LowMGemmKernel(n, k, tactic, use_pdl, preq=preq)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.Float8E4M3FN if preq else cutlass.BFloat16),
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(cutlass.BFloat16),
        Int32(1),
        stream,
    )


@functools.cache
def _compiled_low_ar_push_kernel(
    n: int, k: int, tactic: Mxfp8LowMTactic, use_pdl: bool, ar_push: int, ar_world: int
):
    kernel = Mxfp8LowMGemmKernel(
        n, k, tactic, use_pdl, preq=False, ar_push=ar_push, ar_world=ar_world
    )
    addr = Int64(1 << 20)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel.call_ar_push,
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.BFloat16),
        _dummy_ptr(cutlass.Uint8),
        Int32(1),
        addr,
        addr,
        addr,
        Int32(0),
        stream,
    )


@functools.cache
def _compiled_mid_quant(k: int, sf_blocks: int, use_pdl: bool):
    kernel = Mxfp8MidQuantKernel(k, sf_blocks, use_pdl)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        _dummy_ptr(cutlass.BFloat16),
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.Uint8),
        Int32(1),
        stream,
    )


@functools.cache
def _compiled_mid_kernel(
    n: int,
    k: int,
    tactic: Mxfp8MidMTactic,
    use_pdl: bool,
    act_r128c4: bool,
    rows_per_owner: int = 0,
):
    if tactic.paired_ctas and use_pdl and not act_r128c4 and not tactic.weight_panels:
        from .mxfp8_qkvg_paired import Mxfp8QkvgPairedGemmKernel

        kernel = Mxfp8QkvgPairedGemmKernel(n, k, tactic.mma_n, use_pdl)
    elif (
        tactic.persistent_sms > 0
        and not act_r128c4
        and rows_per_owner == 0
        and tactic.split_k == 1
        and tactic.m_tiles == 1
        and tactic.packed_output
        and n % MMA_M == 0
    ):
        kernel = Mxfp8MidPersistentGemmKernel(n, k, tactic, use_pdl)
    else:
        kernel = Mxfp8MidMGemmKernel(
            n, k, tactic, use_pdl, act_r128c4=act_r128c4, rows_per_owner=rows_per_owner
        )
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel,
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(Int64 if rows_per_owner else cutlass.BFloat16),
        Int32(1),
        stream,
    )


@functools.cache
def _compiled_mid_ar_push_kernel(
    n: int, k: int, tactic: Mxfp8MidMTactic, use_pdl: bool, ar_push: int, ar_world: int
):
    kernel = Mxfp8MidMGemmKernel(
        n, k, tactic, use_pdl, act_r128c4=False, ar_push=ar_push, ar_world=ar_world
    )
    addr = Int64(1 << 20)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    return cute.compile(
        kernel.call_ar_push,
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.Float8E4M3FN),
        _dummy_ptr(cutlass.Uint8),
        _dummy_ptr(cutlass.Uint8),
        Int32(1),
        addr,
        addr,
        addr,
        Int32(0),
        stream,
    )


# ---------------------------------------------------------------------------
# Public Entrypoints & Validation
# ---------------------------------------------------------------------------


@functools.cache
def _is_supported_device(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 3)


def _check_weight_and_scale(w: torch.Tensor, w_sf_r128: torch.Tensor) -> Tuple[int, int]:
    if w.dim() != 2 or w.dtype != torch.float8_e4m3fn or not w.is_contiguous():
        raise ValueError("w must be a contiguous 2D float8_e4m3fn [N, K] tensor")
    n, k = w.shape
    if n % N_ALIGN or k % CTA_K:
        raise ValueError(f"N={n} must be a multiple of {N_ALIGN} and K={k} of {CTA_K}")
    if w.data_ptr() % 16:
        raise ValueError("w must be 16-byte aligned")
    expected_sf = _ceil_div(n, MMA_M) * (k // CTA_K) * 512
    if (
        w_sf_r128.dtype != torch.uint8
        or not w_sf_r128.is_contiguous()
        or w_sf_r128.numel() != expected_sf
        or w_sf_r128.data_ptr() % 16
    ):
        raise ValueError(f"w_sf_r128 must be contiguous 16B-aligned uint8 with {expected_sf} bytes")
    return n, k


#: (N, K) of the weights the low-M checks saw while recording (ops/common/jit_prewarm), else None.
_RECORDED_LOWM: Optional[set] = None
_RECORDED_PREQ: Optional[set] = None
_RECORDED_PANELS: set[tuple[int, int]] | None = None


def recorded_panel_shapes() -> set[tuple[int, int]]:
    """Return the weight layouts packed during load for JIT prewarm."""
    return set(_RECORDED_PANELS or ())


def record_lowm_shapes(on: bool) -> None:
    """Start (keeping what is recorded) or stop recording the (N, K) the low-M checks see."""
    global _RECORDED_LOWM, _RECORDED_PREQ, _RECORDED_PANELS
    if on:
        _RECORDED_PANELS = set() if _RECORDED_PANELS is None else _RECORDED_PANELS
        _RECORDED_LOWM = set() if _RECORDED_LOWM is None else _RECORDED_LOWM
        _RECORDED_PREQ = set() if _RECORDED_PREQ is None else _RECORDED_PREQ
    else:
        _RECORDED_LOWM = _RECORDED_PREQ = _RECORDED_PANELS = None


def recorded_lowm_shapes() -> Tuple[set, set]:
    """The recorded ``(N, K)`` of :func:`can_run_mxfp8_lowm` and of :func:`can_run_mxfp8_preq` that fit the
    native stack's alignment (``N % N_ALIGN == 0``, ``K % CTA_K == 0``)."""

    def fits(shapes):
        return {(n, k) for n, k in shapes or () if n % N_ALIGN == 0 and k % CTA_K == 0 and n > 0}

    return fits(_RECORDED_LOWM), fits(_RECORDED_PREQ)


def can_run_mxfp8_lowm(x: torch.Tensor, w: torch.Tensor, w_sf_r128: torch.Tensor) -> bool:
    """Return True if :func:`run_mxfp8_lowm_gemm` serves ``(x, w, w_sf_r128)`` on SM103."""
    if (
        _RECORDED_LOWM is not None
        and w.dim() == 2
        and x.dim() == 2
        and w.shape[1] == x.shape[1]
        and w.dtype == torch.float8_e4m3fn
        and x.dtype == torch.bfloat16
    ):
        _RECORDED_LOWM.add((int(w.shape[0]), int(w.shape[1])))
    if not mxfp8_lowm_enabled():
        return False
    if x.dim() != 2 or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        return False
    if x.data_ptr() % 16 or not _is_supported_device(x.device.index):
        return False
    m, k = x.shape
    if not 1 <= m <= MAX_M or w.dim() != 2 or w.shape[1] != k:
        return False
    n = w.shape[0]
    if n % N_ALIGN or k % CTA_K:
        return False
    if w.dtype != torch.float8_e4m3fn or not w.is_contiguous() or w.data_ptr() % 16:
        return False
    expected_sf = _ceil_div(n, MMA_M) * (k // CTA_K) * 512
    return (
        w_sf_r128.dtype == torch.uint8
        and w_sf_r128.is_contiguous()
        and w_sf_r128.numel() == expected_sf
        and w_sf_r128.data_ptr() % 16 == 0
    )


def can_run_mxfp8_preq(
    xq: torch.Tensor, xs_r128: torch.Tensor, w: torch.Tensor, w_sf_r128: torch.Tensor
) -> bool:
    """Return True if :func:`run_mxfp8_lowm_prequantized` serves these inputs on SM103."""
    if (
        _RECORDED_PREQ is not None
        and w.dim() == 2
        and xq.dim() == 2
        and w.shape[1] == xq.shape[1]
        and w.dtype == torch.float8_e4m3fn
        and xq.dtype == torch.float8_e4m3fn
    ):
        _RECORDED_PREQ.add((int(w.shape[0]), int(w.shape[1])))
    if not mxfp8_lowm_enabled():
        return False
    if xq.dim() != 2 or not xq.is_cuda or xq.dtype != torch.float8_e4m3fn or not xq.is_contiguous():
        return False
    if xq.data_ptr() % 16 or not _is_supported_device(xq.device.index):
        return False
    m, k = xq.shape
    if not 1 <= m <= MAX_M or w.dim() != 2 or w.shape[1] != k:
        return False
    n = w.shape[0]
    if n % N_ALIGN or k % CTA_K:
        return False
    if w.dtype != torch.float8_e4m3fn or not w.is_contiguous() or w.data_ptr() % 16:
        return False
    expected_wsf = _ceil_div(n, MMA_M) * (k // CTA_K) * 512
    expected_xsf = _ceil_div(m, MMA_M) * (k // CTA_K) * 512
    return (
        w_sf_r128.dtype == torch.uint8
        and w_sf_r128.is_contiguous()
        and w_sf_r128.numel() == expected_wsf
        and w_sf_r128.data_ptr() % 16 == 0
        and xs_r128.dtype == torch.uint8
        and xs_r128.is_contiguous()
        and xs_r128.numel() >= expected_xsf
        and xs_r128.data_ptr() % 16 == 0
    )


def can_mxfp8_ar_push(x: torch.Tensor, w: torch.Tensor, w_sf_r128: torch.Tensor) -> bool:
    """Return True if :func:`run_mxfp8_lowm_ar_push` serves ``(x, w, w_sf_r128)`` on SM103."""
    if not can_run_mxfp8_lowm(x, w, w_sf_r128):
        return False
    return select_ar_push_tactic(x.shape[0], w.shape[0], w.shape[1]) is not None


def _launch_mid_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    w_sf_r128: torch.Tensor,
    out: torch.Tensor,
    tactic: Mxfp8MidMTactic,
    pdl: bool,
    stream: cuda.CUstream,
    rows_per_owner: int = 0,
) -> None:
    m, k = x.shape
    n = w.shape[0]
    sf_total = _sf_blocks(tactic.mma_n) * tactic.m_tiles
    xq = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    xs = torch.empty((k // CTA_K) * sf_total * 512, dtype=torch.uint8, device=x.device)
    _compiled_mid_quant(k, sf_total, pdl)(
        _gmem_ptr(cutlass.BFloat16, x),
        _gmem_ptr(cutlass.Float8E4M3FN, xq),
        _gmem_ptr(cutlass.Uint8, xs),
        Int32(m),
        stream,
    )
    compiled = (
        _compiled_mid_kernel(n, k, tactic, pdl, False, rows_per_owner)
        if rows_per_owner
        else _compiled_mid_kernel(n, k, tactic, pdl, False)
    )
    compiled(
        _gmem_ptr(cutlass.Float8E4M3FN, w),
        _gmem_ptr(cutlass.Float8E4M3FN, xq),
        _gmem_ptr(cutlass.Uint8, xs),
        _gmem_ptr(cutlass.Uint8, w_sf_r128),
        _gmem_ptr(Int64 if rows_per_owner else cutlass.BFloat16, out),
        Int32(m),
        stream,
    )


def project_qkvg_to_row_owners(
    x: torch.Tensor, w: torch.Tensor, w_sf_r128: torch.Tensor, owner_ptrs: torch.Tensor
) -> None:
    """Write a complete Q, K, V or gate projection to each peer's local token rows."""
    m, k = x.shape
    n, _ = _check_weight_and_scale(w, w_sf_r128)
    if (
        (n, k) != (12288, 7168)
        or w.shape[1] != k
        or m % 24
        or not 72 <= m <= 240
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.data_ptr() % 16
        or owner_ptrs.dtype != torch.int64
        or owner_ptrs.shape != (4,)
        or not owner_ptrs.is_contiguous()
        or owner_ptrs.device != x.device
        or owner_ptrs.data_ptr() % 16
    ):
        raise ValueError("invalid four-peer QKVG projection operands")
    tactic = select_lowm_tactic(m, n, k, device_index=x.get_device())
    if is_weight_panels(w):
        tactic = panel_tactic(tactic, n, k)
    assert isinstance(tactic, Mxfp8MidMTactic) and tactic.split_k == 1
    assert not tactic.paired_ctas and not tactic.packed_output
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    _launch_mid_gemm(x, w, w_sf_r128, owner_ptrs, tactic, True, stream, m // 4)


def run_mxfp8_lowm_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    w_sf_r128: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    tactic: Optional[Union[Mxfp8LowMTactic, Mxfp8MidMTactic]] = None,
    use_pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Compute BF16 ``out = x @ dequant(w, w_sf_r128)^T`` on native SM103 MXFP8 low-M/mid-M."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("x must be a contiguous 16B-aligned BF16 [M, K] tensor")
    n, k = _check_weight_and_scale(w, w_sf_r128)
    m = x.shape[0]
    if x.shape[1] != k or not 1 <= m <= MAX_M:
        raise ValueError(f"invalid x shape {tuple(x.shape)} for weight ({n}, {k})")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    elif out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n) or not out.is_contiguous():
        raise ValueError(f"out must be contiguous BF16 ({m}, {n})")
    if tactic is None:
        tactic = select_lowm_tactic(m, n, k, device_index=x.get_device())
    elif isinstance(tactic, Mxfp8MidMTactic) and tactic.paired_ctas:
        # Explicit single-CTA stage or split choices retain their requested pipeline.
        if tactic != select_lowm_tactic(m, n, k, device_index=x.get_device()):
            tactic = dataclasses.replace(tactic, paired_ctas=False)
    if is_weight_panels(w):
        tactic = panel_tactic(tactic, n, k)
    pdl = get_env_enable_pdl() if use_pdl is None else use_pdl
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    if isinstance(tactic, Mxfp8MidMTactic):
        if m > tactic.mma_n * tactic.m_tiles:
            raise ValueError(f"M={m} exceeds {tactic.mma_n} * {tactic.m_tiles}")
        if tactic.m_tiles > 1 and m <= (tactic.m_tiles - 1) * tactic.mma_n:
            raise ValueError(f"M={m} too small for m_tiles={tactic.m_tiles}, mma_n={tactic.mma_n}")
        _launch_mid_gemm(x, w, w_sf_r128, out, tactic, pdl, stream)
        return out
    if m > tactic.mma_n:
        raise ValueError(f"M={m} exceeds tactic.mma_n={tactic.mma_n}")
    _compiled_low_kernel(n, k, tactic, pdl, False)(
        _gmem_ptr(cutlass.Float8E4M3FN, w),
        _gmem_ptr(cutlass.BFloat16, x),
        _gmem_ptr(cutlass.Uint8, w_sf_r128),
        _gmem_ptr(cutlass.Uint8, w_sf_r128),
        _gmem_ptr(cutlass.BFloat16, out),
        Int32(m),
        stream,
    )
    return out


def run_mxfp8_lowm_prequantized(
    xq: torch.Tensor,
    xs_r128: torch.Tensor,
    w: torch.Tensor,
    w_sf_r128: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    tactic: Optional[Union[Mxfp8LowMTactic, Mxfp8MidMTactic]] = None,
    use_pdl: Optional[bool] = None,
) -> torch.Tensor:
    """Compute BF16 ``out = dequant(xq, xs_r128) @ dequant(w, w_sf_r128)^T`` (prequantized R128c4)."""
    if (
        xq.dim() != 2
        or xq.dtype != torch.float8_e4m3fn
        or not xq.is_contiguous()
        or xq.data_ptr() % 16
    ):
        raise ValueError("xq must be a contiguous 16B-aligned float8_e4m3fn [M, K] tensor")
    n, k = _check_weight_and_scale(w, w_sf_r128)
    if _RECORDED_PREQ is not None:
        _RECORDED_PREQ.add((int(n), int(k)))
    m = xq.shape[0]
    if xq.shape[1] != k or not 1 <= m <= MAX_M:
        raise ValueError(f"invalid xq shape {tuple(xq.shape)} for weight ({n}, {k})")
    expected_xsf = _ceil_div(m, MMA_M) * (k // CTA_K) * 512
    if (
        xs_r128.dtype != torch.uint8
        or not xs_r128.is_contiguous()
        or xs_r128.numel() < expected_xsf
        or xs_r128.data_ptr() % 16
    ):
        raise ValueError(f"xs_r128 must be contiguous 16B-aligned uint8 >= {expected_xsf} bytes")
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    elif out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n) or not out.is_contiguous():
        raise ValueError(f"out must be contiguous BF16 ({m}, {n})")
    if tactic is None:
        tactic = select_preq_tactic(m, n, k)
    if is_weight_panels(w):
        tactic = panel_tactic(tactic, n, k)
    pdl = get_env_enable_pdl() if use_pdl is None else use_pdl
    stream = cuda.CUstream(torch.cuda.current_stream(xq.device).cuda_stream)
    if isinstance(tactic, Mxfp8MidMTactic):
        if m > tactic.mma_n * tactic.m_tiles:
            raise ValueError(f"M={m} exceeds {tactic.mma_n} * {tactic.m_tiles}")
        if tactic.m_tiles > 1 and m <= (tactic.m_tiles - 1) * tactic.mma_n:
            raise ValueError(f"M={m} too small for m_tiles={tactic.m_tiles}, mma_n={tactic.mma_n}")
        _compiled_mid_kernel(n, k, tactic, pdl, True)(
            _gmem_ptr(cutlass.Float8E4M3FN, w),
            _gmem_ptr(cutlass.Float8E4M3FN, xq),
            _gmem_ptr(cutlass.Uint8, xs_r128),
            _gmem_ptr(cutlass.Uint8, w_sf_r128),
            _gmem_ptr(cutlass.BFloat16, out),
            Int32(m),
            stream,
        )
        return out
    if m > tactic.mma_n:
        raise ValueError(f"M={m} exceeds tactic.mma_n={tactic.mma_n}")
    _compiled_low_kernel(n, k, tactic, pdl, True)(
        _gmem_ptr(cutlass.Float8E4M3FN, w),
        _gmem_ptr(cutlass.Float8E4M3FN, xq),
        _gmem_ptr(cutlass.Uint8, xs_r128),
        _gmem_ptr(cutlass.Uint8, w_sf_r128),
        _gmem_ptr(cutlass.BFloat16, out),
        Int32(m),
        stream,
    )
    return out


def run_mxfp8_lowm_ar_push(
    x: torch.Tensor,
    w: torch.Tensor,
    w_sf_r128: torch.Tensor,
    ws: "_lam.LamportWorkspace",
    one_shot: bool,
    *,
    tactic: Optional[Union[Mxfp8LowMTactic, Mxfp8MidMTactic]] = None,
    use_pdl: Optional[bool] = None,
) -> None:
    """Compute ``x @ dequant(w, w_sf_r128)^T`` and push BF16 partials into ``ws`` Lamport slots."""
    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("x must be a contiguous 16B-aligned BF16 [M, K] tensor")
    n, k = _check_weight_and_scale(w, w_sf_r128)
    m = x.shape[0]
    if x.shape[1] != k or not 1 <= m <= AR_PUSH_MAX_M:
        raise ValueError(f"invalid x shape {tuple(x.shape)} for push weight ({n}, {k})")
    if tactic is None:
        tactic = select_ar_push_tactic(m, n, k)
        if tactic is None:
            raise ValueError(f"no MXFP8 ar_push tactic for M={m}, N={n}, K={k}")
    need = _lam.required_bytes(m, n, ws.world, one_shot)
    if need > ws.bytes_per_buffer:
        raise ValueError(f"Lamport buffer of {ws.bytes_per_buffer} B < {need} B")
    mode = AR_PUSH_ONE_SHOT if one_shot else AR_PUSH_TWO_SHOT
    pdl = get_env_enable_pdl() if use_pdl is None else use_pdl
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    if isinstance(tactic, Mxfp8MidMTactic):
        if m > tactic.mma_n or tactic.m_tiles != 1:
            raise ValueError(f"invalid mid-M push tactic {tactic} for M={m}")
        sf_blocks = _sf_blocks(tactic.mma_n)
        xq = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
        xs = torch.empty((k // CTA_K) * sf_blocks * 512, dtype=torch.uint8, device=x.device)
        _compiled_mid_quant(k, sf_blocks, pdl)(
            _gmem_ptr(cutlass.BFloat16, x),
            _gmem_ptr(cutlass.Float8E4M3FN, xq),
            _gmem_ptr(cutlass.Uint8, xs),
            Int32(m),
            stream,
        )
        _compiled_mid_ar_push_kernel(n, k, tactic, pdl, mode, ws.world)(
            _gmem_ptr(cutlass.Float8E4M3FN, w),
            _gmem_ptr(cutlass.Float8E4M3FN, xq),
            _gmem_ptr(cutlass.Uint8, xs),
            _gmem_ptr(cutlass.Uint8, w_sf_r128),
            Int32(m),
            Int64(ws.peer_ptrs.data_ptr()),
            Int64(ws.mc_base),
            Int64(ws.flags.data_ptr()),
            Int32(ws.rank),
            stream,
        )
        return
    if m > tactic.mma_n:
        raise ValueError(f"M={m} exceeds tactic.mma_n={tactic.mma_n}")
    _compiled_low_ar_push_kernel(n, k, tactic, pdl, mode, ws.world)(
        _gmem_ptr(cutlass.Float8E4M3FN, w),
        _gmem_ptr(cutlass.BFloat16, x),
        _gmem_ptr(cutlass.Uint8, w_sf_r128),
        Int32(m),
        Int64(ws.peer_ptrs.data_ptr()),
        Int64(ws.mc_base),
        Int64(ws.flags.data_ptr()),
        Int32(ws.rank),
        stream,
    )


__all__ = [
    "AR_PUSH_MAX_M",
    "AR_PUSH_ONE_SHOT",
    "AR_PUSH_TWO_SHOT",
    "CTA_K",
    "ENV_MXFP8_LOWM",
    "LOW_M_MAX",
    "MAX_M",
    "MMA_M",
    "Mxfp8LowMGemmKernel",
    "Mxfp8LowMTactic",
    "Mxfp8MidMGemmKernel",
    "Mxfp8MidMTactic",
    "Mxfp8MidQuantKernel",
    "N_ALIGN",
    "SF_VEC",
    "can_mxfp8_ar_push",
    "can_run_mxfp8_lowm",
    "can_run_mxfp8_preq",
    "max_a_stages",
    "max_mid_a_stages",
    "mid_mma_n_for",
    "mid_smem_bytes",
    "mma_n_for",
    "mxfp8_lowm_enabled",
    "run_mxfp8_lowm_ar_push",
    "run_mxfp8_lowm_gemm",
    "run_mxfp8_lowm_prequantized",
    "select_ar_push_tactic",
    "select_lowm_tactic",
    "select_preq_tactic",
    "smem_bytes",
    "validate_mid_tactic",
    "validate_tactic",
]
