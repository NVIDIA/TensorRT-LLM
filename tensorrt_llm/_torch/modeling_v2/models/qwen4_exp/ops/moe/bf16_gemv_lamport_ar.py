# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused decode BF16 GEMV + 1-shot symmetric-memory Lamport AllReduce in one CuTeDSL launch.

Targets the 51 attention `o_proj` / GDN `out_proj` / MTP draft `o_proj` sites per step at
TEP4 (`world=4, K=1536`) and TEP8 (`world=8, K=768`) for decode row counts `M in 1..4` and
hidden dimension `N = 2560`:

    y_local = bf16( x @ W )                      # [M, K] x [K, 2560], FP32 accum, exact bf16_gemv_pdl order
    y_out   = bf16( sum_{r=0}^{world-1} y_local_r )  # FP32 rank-order sum, -0.0 -> +0.0 sentinel-safe

Replaces two back-to-back launches (`bf16_gemv_pdl` + `TepTpSum`) and eliminates:
  1. The `[M, 2560]` BF16 intermediate HBM/L2 write and reload between GEMV and AllReduce.
  2. The full-grid drain barrier of `bf16_gemv_pdl` (1280 CTAs) before NVLink scatter starts.
  3. The second kernel launch and PDL stall of `TepTpSum`.

Design invariants:
  - Strictly `<= sms - 4` CTAs (`<= 148` on 152-SM GB300), guaranteeing <= 1 CTA/SM simultaneous
    co-residency across every rank of the collective (zero deadlock).
  - Static weights `W` stream into registers (`ld.global.cs.v4.b32`) and optional shared memory
    (`cp.async.cg.shared.global`, zero bank conflicts) BEFORE `griddepcontrol.wait` so weight
    reads overlap with the preceding kernel.
  - All `M` rows share the single weight stream (`kt`-outer, `r`-inner loop: each weight pair is
    unpacked once and reused across all `M` rows, with pure `side=False` arithmetic PTX for full
    ILP and zero spilling).
  - Exact K-reduction topology matching `bf16_gemv_pdl`:
      * K=768  : 1 warp  (32 threads) per column group, 3 x 16B vectors/thread -> `warp_reduction_sum`.
      * K=1536 : 2 warps (64 threads) per column group, 3 x 16B vectors/thread -> `warp_reduction_sum`
                 + 2-warp FP32 sum in SMEM.
    Combined with rank-order FP32 AllReduce accumulation (`0 .. world-1`) and `-0.0 -> +0.0`
    sanitization, the output is bitwise identical to `TepTpSum(bf16_gemv_pdl(x, W))`.
  - Single-warp (`Warp 0`) coalesced multi-row Lamport epilogue with incast-free rotated remote-
    first peer publish order and cache-line-isolated CTA-contiguous symmetric workspace
    `(SLOTS=3, grid_ctas, world, peer_stride_elems)` so every CTA's `M` rows travel in 1-2
    contiguous 128B cache lines with zero cross-CTA or cross-peer false sharing.
  - ABA-safe 3-slot Lamport ring buffer (`SLOTS = 3`) indexed by per-CTA device slot counters
    (`counters[bidx]`), self-cleaning the current slot's active `M` rows back to `-0.0` (`0x80008000`)
    before advancing `counters[bidx] = (cur_slot + 1) % 3`. Safe across arbitrary mixed `M in 1..4`,
    eager calls, and CUDA-graph replays of any launch count (including non-multiples of 3).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_gemv_pdl import (
    bf16_gemv_pdl as _bf16_gemv_pdl,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _ld_shared_v4_b32 as _tc_ld_shared_v4_b32,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _ld_shared_v4_f32 as _tc_ld_shared_v4_f32,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _ld_v8_ca as _tc_ld_v8_ca,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _ld_v8_evict as _tc_ld_v8_evict,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _ld_v8_evict_pinned as _tc_ld_v8_evict_pinned,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _mma_bf16_m16n8k16 as _tc_mma_m16n8k16,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _smem_addr as _tc_smem_addr,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _st_shared_bf16_from_f32 as _tc_st_shared_bf16_from_f32,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _st_shared_v4_f32 as _tc_st_shared_v4_f32,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.bf16_inproj_v8_pdl import (
    _warp_sync as _tc_warp_sync,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.tep_finalize_allreduce import (
    _NEG_ZERO_BF16_I16,
    _SENTINEL_WORD,
    _SPIN_LIMIT,
    _alloc_symmetric,
    tp_sum_reference,
)

HIDDEN = 2560
MAX_ROWS = 4
EXTENDED_MAX_ROWS = 8
SLOTS = 3
SUPPORTED_K = (768, 1536)
SUPPORTED_WORLDS = (4, 8)
#: Opt-in max rows switch (default 4 = legacy M=1..4 byte-identical; set =8 to unlock b=2 M=5..8).
TEP_GEMV_AR_MAX_ROWS_ENV = "TRTLLM_QWEN4_EXP_TEP_GEMV_AR_MAX_ROWS"
#: Opt-in SM103 Tensor Core (`ld.v8.b32` + `m16n8k16` + 16B `v4.b32` Lamport AR) switch:
#:   "0" (default) = scalar SIMT kernel only
#:   "1" / "m8"    = keep scalar W4-C2 for M=1..4, use Tensor Core kernel for M=5..8 (auto max_rows=8)
#:   "all"         = use Tensor Core kernel for M=1..8 (auto max_rows=8)
TEP_GEMV_AR_TC_ENV = "TRTLLM_QWEN4_EXP_TEP_GEMV_AR_TC"
#: Default-off split-K override (`sk >= 2`, `K % (64 * sk) == 0`) for SM103 TC fused GEMV+Lamport AR.
TEP_GEMV_AR_TC_SK_ENV = "TRTLLM_QWEN4_EXP_TEP_GEMV_AR_TC_SK"
#: Default-off CTA column-tile override for fused GEMV+Lamport AR (`cols_per_cta`).
TEP_GEMV_AR_COLS_ENV = "TRTLLM_QWEN4_EXP_TEP_GEMV_AR_COLS"
TC_COLS_PER_CTA = 32
TC_GRID_CTAS = HIDDEN // TC_COLS_PER_CTA  # 80 CTAs (uniform, zero tail, <= 148)
DEFAULT_TC_SPLIT_K = {768: 4, 1536: 8}
DEFAULT_TC_PRELOAD = {768: 2, 1536: 2}
#: Supported columns per CTA (all strictly <= 148 CTAs on 152-SM GB300):
#:   20 -> 128 CTAs (uniform, v2.b32 8B Lamport, 5 vecs/CTA/row)
#:   24 -> 107 CTAs (1 tail CTA of 16 cols, v4.b32 16B Lamport, 3 vecs/CTA/row)
#:   32 ->  80 CTAs (uniform, v4.b32 16B Lamport, 4 vecs/CTA/row)
#:   40 ->  64 CTAs (uniform, v4.b32 16B Lamport, 5 vecs/CTA/row)
#:   48 ->  54 CTAs (1 tail CTA of 16 cols, v4.b32 16B Lamport, 6 vecs/CTA/row)
#:   56 ->  46 CTAs (1 tail CTA of 40 cols, v4.b32 16B Lamport, 7 vecs/CTA/row)
#:   64 ->  40 CTAs (uniform, v4.b32 16B Lamport, 8 vecs/CTA/row)
SUPPORTED_COLS_PER_CTA = (20, 24, 32, 40, 48, 56, 64)
DEFAULT_COLS_PER_CTA = {768: 20, 1536: 20}
DEFAULT_COLS_PER_GROUP = {
    (768, 20): 2,  # 128 CTAs x 320 threads (10 warps), 1 reg + 1 smem col
    (768, 24): 2,
    (768, 32): 2,
    (768, 40): 2,
    (768, 48): 6,  # 54 CTAs x 256 threads (8 warps)
    (768, 56): 7,  # 46 CTAs x 256 threads (8 warps)
    (768, 64): 8,  # 40 CTAs x 256 threads (8 warps)
    (1536, 20): 4,  # 128 CTAs x 320 threads (10 warps), 2 reg + 2 smem cols
    (1536, 24): 3,
    (1536, 32): 4,
    (1536, 40): 4,
    (1536, 48): 6,  # 54 CTAs x 512 threads (16 warps)
    (1536, 56): 7,  # 46 CTAs x 512 threads (16 warps)
    (1536, 64): 8,  # 40 CTAs x 512 threads (16 warps)
}
DEFAULT_SMEM_COLS = {
    (768, 20): 1,  # 15 KB SMEM/CTA -> 30 KB at 2 CTAs/SM
    (768, 24): 0,
    (768, 32): 0,
    (768, 40): 0,
    (768, 48): 0,
    (768, 56): 0,
    (768, 64): 0,
    (1536, 20): 2,  # 30 KB SMEM/CTA -> 60 KB at 2 CTAs/SM
    (1536, 24): 0,
    (1536, 32): 2,
    (1536, 40): 2,
    (1536, 48): 0,
    (1536, 56): 0,
    (1536, 64): 0,
}
DEFAULT_EARLY = {768: False, 1536: True}
DEFAULT_MIN_BLOCKS = {768: 2, 1536: 2}
#: Default-off opt-in switch for fused BF16 GEMV + 1-shot Lamport AllReduce (`modeling.py`).
TEP_GEMV_AR_ENV = "TRTLLM_QWEN4_EXP_TEP_GEMV_AR"
#: Default-off Wave-4 Track W4-C2 fast geometry switch (`=1` opts into low-SM-footprint zero-SMEM
#: 4-warp/8-warp geometry so W2-A First2ClusterV8 co-schedules directly alongside polling CTAs).
TEP_GEMV_AR_FAST_ENV = "TRTLLM_QWEN4_EXP_TEP_GEMV_AR_FAST"
#: Silicon-tuned W4-C2 fast profiles per K:
#:   `(cols_per_cta, cols_per_group, smem_cols, early, min_blocks, m1_early)`
#:   - K=768  (TEP8): C=20 (128 CTAs), cpg=5 (4 warps=128 thr), sm=0, post-scatter (M>=2) / early (M=1), mb=1
#:   - K=1536 (TEP4): C=20 (128 CTAs), cpg=5 (8 warps=256 thr), sm=0, post-scatter (M>=2) / early (M=1), mb=1
#: Preserves full 128-CTA HBM bandwidth (no isolated GEMV starvation) while cutting per-CTA SM
#: footprint from 10 warps + 15-30 KB SMEM + mb=2 down to 4-8 warps + 0 KB weight SMEM + mb=1.
FAST_PROFILES = {
    768: (20, 5, 0, False, 1, True),
    1536: (20, 5, 0, False, 1, True),
}


def tep_gemv_ar_fast_enabled() -> bool:
    """Whether `TRTLLM_QWEN4_EXP_TEP_GEMV_AR_FAST=1` is opted in (default OFF)."""
    return os.environ.get(TEP_GEMV_AR_FAST_ENV, "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def resolve_gemv_ar_tc_mode(tc_mode: str | None = None) -> str:
    """Resolve Tensor Core mode: `'off'`, `'m8'` (`M=5..8`), or `'all'` (`M=1..8`)."""
    raw = os.environ.get(TEP_GEMV_AR_TC_ENV, "0") if tc_mode is None else str(tc_mode)
    val = raw.strip().lower()
    if val in ("", "0", "false", "no", "off"):
        return "off"
    if val in ("1", "true", "yes", "on", "m8"):
        return "m8"
    if val == "all":
        return "all"
    raise ValueError(f"unsupported {TEP_GEMV_AR_TC_ENV}={raw!r}; expected 0, 1/m8, or all")


def resolve_gemv_ar_tc_split_k(k: int, split_k: int | None = None) -> int:
    if split_k is None:
        raw = os.environ.get(TEP_GEMV_AR_TC_SK_ENV, "").strip()
        sk = int(raw) if raw else DEFAULT_TC_SPLIT_K[k]
    else:
        sk = int(split_k)
    assert sk >= 2 and k % (64 * sk) == 0, f"invalid tc split_k={sk} for K={k}"
    return sk


def resolve_gemv_ar_max_rows(max_rows: int | None = None, tc_mode: str | None = None) -> int:
    """Resolve max supported rows (`4` default, or `8` when `MAX_ROWS=8` or `TC` mode is active)."""
    tc = resolve_gemv_ar_tc_mode(tc_mode)
    if max_rows is None:
        raw = os.environ.get(TEP_GEMV_AR_MAX_ROWS_ENV, "").strip()
        if raw:
            val = int(raw)
        else:
            val = EXTENDED_MAX_ROWS if tc != "off" else MAX_ROWS
    else:
        val = int(max_rows)
    assert 1 <= val <= EXTENDED_MAX_ROWS, (
        f"{TEP_GEMV_AR_MAX_ROWS_ENV}={val} outside 1..{EXTENDED_MAX_ROWS}"
    )
    return val


def resolve_gemv_ar_config(
    k: int,
    *,
    use_pdl: bool,
    early: bool | None = None,
    cols_per_cta: int | None = None,
    cols_per_group: int | None = None,
    smem_cols: int | None = None,
    min_blocks: int | None = None,
    fast: bool | None = None,
) -> tuple[int, int, int, bool, int, bool]:
    """Resolve `(cols_per_cta, cols_per_group, smem_cols, early, min_blocks, m1_early)`.

    When `TRTLLM_QWEN4_EXP_TEP_GEMV_AR_FAST` is unset/0 (`fast=False`), preserves the exact legacy
    defaults byte-for-byte. When `fast=True` and `cols_per_cta` is not explicitly overridden, uses
    `FAST_PROFILES[k]` while still honoring any explicit kwarg overrides.
    """
    use_fast = tep_gemv_ar_fast_enabled() if fast is None else bool(fast)
    env_c = os.environ.get(TEP_GEMV_AR_COLS_ENV, "").strip()
    if use_fast and cols_per_cta is None and not env_c:
        f_cols, f_cpg, f_sm, f_early, f_mb, f_m1_early = FAST_PROFILES[k]
        res_cols = f_cols
        res_cpg = f_cpg if cols_per_group is None else int(cols_per_group)
        res_sm = f_sm if smem_cols is None else int(smem_cols)
        res_early = use_pdl and (f_early if early is None else bool(early))
        res_mb = max(1, f_mb if min_blocks is None else int(min_blocks))
        res_m1_early = use_pdl and (f_m1_early if early is None else bool(early))
        return res_cols, res_cpg, res_sm, res_early, res_mb, res_m1_early

    res_early = use_pdl and (DEFAULT_EARLY[k] if early is None else bool(early))
    if cols_per_cta is None:
        res_cols = int(env_c) if env_c else DEFAULT_COLS_PER_CTA[k]
    else:
        res_cols = int(cols_per_cta)
    assert res_cols in SUPPORTED_COLS_PER_CTA, (
        f"unsupported cols_per_cta={res_cols}, expected {SUPPORTED_COLS_PER_CTA}"
    )
    res_cpg = (
        DEFAULT_COLS_PER_GROUP[(k, res_cols)] if cols_per_group is None else int(cols_per_group)
    )
    res_sm = DEFAULT_SMEM_COLS[(k, res_cols)] if smem_cols is None else int(smem_cols)
    if min_blocks is None:
        res_mb = DEFAULT_MIN_BLOCKS[k] if res_cols == DEFAULT_COLS_PER_CTA[k] else 1
    else:
        res_mb = int(min_blocks)
    res_mb = max(1, res_mb)
    return res_cols, res_cpg, res_sm, res_early, res_mb, res_early


def _lamport_vec_for_cols(cols_per_cta: int) -> int:
    """BF16 elements per Lamport vector: 8 (`v4.b32` 16B) when cols_per_cta % 8 == 0, else 4 (`v2.b32` 8B)."""
    if cols_per_cta % 8 == 0:
        return 8
    assert cols_per_cta % 4 == 0, cols_per_cta
    return 4


def _grid_ctas_for_cols(cols_per_cta: int) -> int:
    return (HIDDEN + cols_per_cta - 1) // cols_per_cta


def _peer_stride_bytes(cols_per_cta: int, max_rows: int = MAX_ROWS) -> int:
    """Bytes reserved per `(slot, cta, src_rank)` entry, rounded up to 128B cache-line boundary."""
    raw = int(max_rows) * cols_per_cta * 2
    return ((raw + 127) // 128) * 128


def _g_threads_for_k(k: int) -> int:
    """Threads per K-reduction group matching `bf16_gemv_pdl` (`32` for K=768, `64` for K=1536)."""
    if k == 768:
        return 32
    if k == 1536:
        return 64
    raise ValueError(f"bf16_gemv_lamport_ar: unsupported K={k}, expected one of {SUPPORTED_K}")


def _rotated_peers(rank: int, world: int) -> list[int]:
    """Incast-free peer publish order: rotated 1-to-1 bijection across ranks, remote-node peers
    first on 2-node 8-GPU MNNVL so longer-flight cross-node packets launch first."""
    if world == 8:
        node = rank // 4
        local = rank % 4
        remote_node = node ^ 1
        remote = [remote_node * 4 + ((local + d) % 4) for d in range(4)]
        intra = [node * 4 + ((local + 1 + d) % 4) for d in range(3)]
        return remote + intra
    return [(rank + 1 + d) % world for d in range(world - 1)]


# ---------------------------------------------------------------------------- inline PTX ---
def _asm(res, operands, text, constraints, loc, ip, *, side: bool = True):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


# ---- Pure arithmetic helpers (`side=False` for full LLVM/ptxas ILP, CSE, and register reuse) ----
@dsl_user_op
def _min_i32(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(a, loc, ip), _v(b, loc, ip)],
            "min.s32 $0, $1, $2;",
            "=r,r,r",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _unpack_bf16x2(word: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(2, T.f32()),
        [_v(word, loc, ip)],
        "{\n.reg .b32 t;\nshl.b32 t, $2, 16;\nmov.b32 $0, t;\n"
        "and.b32 t, $2, 0xFFFF0000;\nmov.b32 $1, t;\n}\n",
        "=f,=f,r",
        loc,
        ip,
        side=False,
    )
    return _unpack(res, 2, Float32, T.f32(), loc, ip)


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(lo, loc, ip), _v(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _sanitize(word: Int32, *, loc=None, ip=None) -> Int32:
    """Replace any bf16 -0.0 lane (`0x8000`) with +0.0 (`0x0000`)."""
    return Int32(
        _asm(
            T.i32(),
            [_v(word, loc, ip)],
            "{\n.reg .b32 t;\n.reg .pred p, q;\n"
            "and.b32 t, $1, 0xFFFF;\nsetp.eq.u32 p, t, 0x8000;\n"
            "and.b32 t, $1, 0xFFFF0000;\nsetp.eq.u32 q, t, 0x80000000;\n"
            "mov.b32 $0, $1;\n@p and.b32 $0, $0, 0xFFFF0000;\n@q and.b32 $0, $0, 0xFFFF;\n}\n",
            "=r,r",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _fma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip)],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _add(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(a, loc, ip), _v(b, loc, ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            loc,
            ip,
            side=False,
        )
    )


# ---- Memory & synchronization helpers (`side=True` to preserve PDL / volatile ordering) ----
@dsl_user_op
def _ld_nc_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_v(addr, loc, ip)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _ld_b32_volatile(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_v(addr, loc, ip)], "ld.volatile.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def _bar_sync_64(*, loc=None, ip=None) -> None:
    """Synchronize Warps 0..1 (`tidx < 64`) on PTX named barrier 1 before advancing the ABA slot."""
    _asm(None, [], "bar.sync 1, 64;", "", loc, ip)


@dsl_user_op
def _st_next_slot(addr: Int64, slot: Int32, tidx: Int32, *, loc=None, ip=None) -> None:
    """Thread 0 stores `(slot + 1) mod SLOTS` at `addr` (this CTA's slot counter)."""
    _asm(
        None,
        [_v(addr, loc, ip), _v(slot, loc, ip), _v(tidx, loc, ip)],
        "{\n.reg .pred p, q;\n.reg .b32 n;\n"
        f"add.s32 n, $1, 1;\nsetp.ge.s32 q, n, {SLOTS};\n@q mov.b32 n, 0;\n"
        "setp.eq.s32 p, $2, 0;\n@p st.volatile.global.b32 [$0], n;\n}\n",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _ld_cs_v4(addr: Int64, *, loc=None, ip=None):
    """Streaming 16B global load (weights, issued before griddepcontrol.wait)."""
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_ca_v4(addr: Int64, *, loc=None, ip=None):
    """L1-cached 16B global load (activations, issued after griddepcontrol.wait)."""
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.ca.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _cp16(saddr: Int32, gaddr: Int64, *, loc=None, ip=None) -> None:
    _asm(
        T.i32(),
        [_v(saddr, loc, ip), _v(gaddr, loc, ip)],
        "{ cp.async.cg.shared.global [$1], [$2], 16; mov.u32 $0, 0; }",
        "=r,r,l",
        loc,
        ip,
    )


@dsl_user_op
def _cp_commit(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.commit_group;", "", loc, ip)


@dsl_user_op
def _cp_wait0(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.wait_group 0;", "", loc, ip)


@dsl_user_op
def _lds_v4(saddr: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(saddr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _st_v2(addr: Int64, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v2_volatile(addr: Int64, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip)],
        "st.volatile.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip)] + [_v(x, loc, ip) for x in (a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_v4_volatile(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [_v(addr, loc, ip)] + [_v(x, loc, ip) for x in (a, b, c, d)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _poll3_v2(a0: Int64, a1: Int64, a2: Int64, *, loc=None, ip=None):
    """Spin until 3 peers' 8B (`v2.b32`) vectors have no -0.0 sentinel in any high bf16 lane."""
    loads = "".join(
        f"ld.volatile.global.v2.b32 {{${2 * i}, ${2 * i + 1}}}, [${6 + i}];\n" for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 2 * g
        checks.append(
            f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n"
            f"and.b32 t, ${w0 + 1}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
        )
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        "GEMVAR_POLL3_V2:\n" + loads + "".join(checks) + "@!p0 bra GEMVAR_POLL3_V2_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        "bra GEMVAR_POLL3_V2;\nGEMVAR_POLL3_V2_DONE:\n}\n"
    )
    res = _asm(
        _struct(6, T.i32()),
        [_v(a0, loc, ip), _v(a1, loc, ip), _v(a2, loc, ip)],
        text,
        ",".join(["=r"] * 6 + ["l"] * 3),
        loc,
        ip,
    )
    return _unpack(res, 6, Int32, T.i32(), loc, ip)


@dsl_user_op
def _poll7_v2(
    a0: Int64,
    a1: Int64,
    a2: Int64,
    a3: Int64,
    a4: Int64,
    a5: Int64,
    a6: Int64,
    *,
    loc=None,
    ip=None,
):
    """Spin until 7 peers' 8B (`v2.b32`) vectors have no -0.0 sentinel in any high bf16 lane."""
    loads = "".join(
        f"ld.volatile.global.v2.b32 {{${2 * i}, ${2 * i + 1}}}, [${14 + i}];\n" for i in range(7)
    )
    groups = ((0, 4), (4, 8), (8, 11), (11, 14))
    checks = []
    for g, (lo, hi) in enumerate(groups):
        checks.append(f"and.b32 t, ${lo}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for w in range(lo + 1, hi):
            checks.append(
                f"and.b32 t, ${w}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p2, p2, p3;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, p3, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        "GEMVAR_POLL7_V2:\n" + loads + "".join(checks) + "@!p0 bra GEMVAR_POLL7_V2_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        "bra GEMVAR_POLL7_V2;\nGEMVAR_POLL7_V2_DONE:\n}\n"
    )
    res = _asm(
        _struct(14, T.i32()),
        [_v(a, loc, ip) for a in (a0, a1, a2, a3, a4, a5, a6)],
        text,
        ",".join(["=r"] * 14 + ["l"] * 7),
        loc,
        ip,
    )
    return _unpack(res, 14, Int32, T.i32(), loc, ip)


@dsl_user_op
def _poll3_v4(a0: Int64, a1: Int64, a2: Int64, *, loc=None, ip=None):
    """Spin until 3 peers' 16B (`v4.b32`) vectors have no -0.0 sentinel in any high bf16 lane."""
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
        f"[${12 + i}];\n"
        for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 4 * g
        checks.append(f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for off in range(1, 4):
            checks.append(
                f"and.b32 t, ${w0 + off}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        "GEMVAR_POLL3_V4:\n" + loads + "".join(checks) + "@!p0 bra GEMVAR_POLL3_V4_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        "bra GEMVAR_POLL3_V4;\nGEMVAR_POLL3_V4_DONE:\n}\n"
    )
    res = _asm(
        _struct(12, T.i32()),
        [_v(a0, loc, ip), _v(a1, loc, ip), _v(a2, loc, ip)],
        text,
        ",".join(["=r"] * 12 + ["l"] * 3),
        loc,
        ip,
    )
    return _unpack(res, 12, Int32, T.i32(), loc, ip)


@dsl_user_op
def _poll7_v4(
    a0: Int64,
    a1: Int64,
    a2: Int64,
    a3: Int64,
    a4: Int64,
    a5: Int64,
    a6: Int64,
    *,
    loc=None,
    ip=None,
):
    """Spin until 7 peers' 16B (`v4.b32`) vectors have no -0.0 sentinel in any high bf16 lane."""
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
        f"[${28 + i}];\n"
        for i in range(7)
    )
    checks = []
    for g in range(4):
        w0 = 7 * g
        checks.append(f"and.b32 t, ${w0}, 0xFFFF0000;\nsetp.eq.u32 p{g}, t, 0x80000000;\n")
        for off in range(1, 7):
            checks.append(
                f"and.b32 t, ${w0 + off}, 0xFFFF0000;\nsetp.eq.or.u32 p{g}, t, 0x80000000, p{g};\n"
            )
    checks.append("or.pred p0, p0, p1;\nor.pred p2, p2, p3;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, p3, pt;\n.reg .b32 t;\n.reg .u32 sp;\n"
        "mov.u32 sp, 0;\n"
        "GEMVAR_POLL7_V4:\n" + loads + "".join(checks) + "@!p0 bra GEMVAR_POLL7_V4_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        "bra GEMVAR_POLL7_V4;\nGEMVAR_POLL7_V4_DONE:\n}\n"
    )
    res = _asm(
        _struct(28, T.i32()),
        [_v(a, loc, ip) for a in (a0, a1, a2, a3, a4, a5, a6)],
        text,
        ",".join(["=r"] * 28 + ["l"] * 7),
        loc,
        ip,
    )
    return _unpack(res, 28, Int32, T.i32(), loc, ip)


# ---------------------------------------------------------------------------- trace-time helpers ---
def _prefetch_weights(k, w_ptr, grp_col, gtid, tidx, s_w_base):
    """Stream static weights BEFORE `griddepcontrol.wait`: `smem_cols` via `cp.async` into SMEM,
    `reg_cols` via `ld.global.cs.v4.b32` into registers."""
    if k.smem_cols > 0:
        for sj in range(k.smem_cols):
            c_idx = grp_col + Int32(k.reg_cols + sj)
            if k.has_tail:
                c_idx = _min_i32(c_idx, Int32(HIDDEN - 1))
            row_ptr = w_ptr + Int64(c_idx) * Int64(k.k * 2)
            for kt in range(k.k_tiles):
                g_addr = row_ptr + Int64((Int32(kt * k.g_threads) + gtid) * Int32(16))
                s_slot = Int32((sj * k.k_tiles + kt) * k.threads) + tidx
                _cp16(s_w_base + s_slot * Int32(16), g_addr)
        _cp_commit()

    w_words = []
    for j in range(k.reg_cols):
        c_idx = grp_col + Int32(j)
        if k.has_tail:
            c_idx = _min_i32(c_idx, Int32(HIDDEN - 1))
        row_ptr = w_ptr + Int64(c_idx) * Int64(k.k * 2)
        kt_list = []
        for kt in range(k.k_tiles):
            addr = row_ptr + Int64((Int32(kt * k.g_threads) + gtid) * Int32(16))
            kt_list.append(_ld_cs_v4(addr))
        w_words.append(kt_list)
    return w_words


def _gemv_and_warp_reduce(k, a_ptr, a_row_bytes, w_words, gtid, tidx, s_w_base):
    """`kt`-outer, `r`-inner FP32 GEMV matching `bf16_gemv_pdl`'s exact `(kt, v)` accumulation order.
    Issues all `M` rows' activation loads per `kt` concurrently, unpacks each weight pair once
    across all `M` rows, and overlaps trailing `cp.async` with `kt=0` register FMAs."""
    acc = [[Float32(0.0) for _ in range(k.cols_per_group)] for _ in range(k.rows)]
    for kt in range(k.k_tiles):
        k_off = Int64((Int32(kt * k.g_threads) + gtid) * Int32(16))
        a_rows = [_ld_ca_v4(a_ptr + Int64(r) * a_row_bytes + k_off) for r in range(k.rows)]
        for j in range(k.reg_cols):
            w4 = w_words[j][kt]
            for q in range(4):
                w_lo, w_hi = _unpack_bf16x2(w4[q])
                for r in range(k.rows):
                    a_lo, a_hi = _unpack_bf16x2(a_rows[r][q])
                    acc[r][j] = _fma(a_lo, w_lo, acc[r][j])
                    acc[r][j] = _fma(a_hi, w_hi, acc[r][j])
        if k.smem_cols > 0:
            if kt == 0:
                _cp_wait0()
            for sj in range(k.smem_cols):
                s_slot = Int32((sj * k.k_tiles + kt) * k.threads) + tidx
                w4 = _lds_v4(s_w_base + s_slot * Int32(16))
                jj = k.reg_cols + sj
                for q in range(4):
                    w_lo, w_hi = _unpack_bf16x2(w4[q])
                    for r in range(k.rows):
                        a_lo, a_hi = _unpack_bf16x2(a_rows[r][q])
                        acc[r][jj] = _fma(a_lo, w_lo, acc[r][jj])
                        acc[r][jj] = _fma(a_hi, w_hi, acc[r][jj])

    for r in range(k.rows):
        for j in range(k.cols_per_group):
            acc[r][j] = cute.arch.warp_reduction_sum(acc[r][j])
    return acc


def _store_smem_part(k, sm_part, acc, group, w_in_grp):
    """Lane 0 of each warp writes its `[rows, cols_per_group]` FP32 partial sums to SMEM."""
    for r in range(k.rows):
        for j in range(k.cols_per_group):
            c_local = group * Int32(k.cols_per_group) + Int32(j)
            idx = (Int32(r * k.cols_per_cta) + c_local) * Int32(k.warps_per_group) + w_in_grp
            sm_part[idx] = acc[r][j]


def _scatter_poll_reduce_clean(
    k, sm_part, out_ptr, peers_ptr, cur_slot, bidx, r_idx, c_local, col_global
):
    """Pack sanitized BF16 vector from SMEM, scatter in rotated remote-first order into
    CTA-contiguous 128B-isolated symmetric slots, poll, FP32 rank-order sum, store output,
    and self-clean current slot back to -0.0."""
    vals = []
    for e in range(k.lamport_vec):
        base = (r_idx * Int32(k.cols_per_cta) + c_local + Int32(e)) * Int32(k.warps_per_group)
        if k.warps_per_group == 1:
            vals.append(sm_part[base])
        else:
            vals.append(_add(sm_part[base], sm_part[base + Int32(1)]))
    local = [_sanitize(_pack_bf16x2(vals[2 * q], vals[2 * q + 1])) for q in range(k.n_words)]

    bufs = [_ld_nc_i64(peers_ptr + Int64(p * 8)) for p in range(k.world)]
    peers = _rotated_peers(k.rank, k.world)

    elem_off = Int64(r_idx * Int32(k.cols_per_cta) + c_local) * Int64(2)
    slot_cta_base = (Int64(cur_slot) * Int64(k.grid_ctas) + Int64(bidx)) * Int64(
        k.world * k.peer_stride_bytes
    )
    pub_off = slot_cta_base + Int64(k.rank * k.peer_stride_bytes) + elem_off

    for p in peers:
        if k.lamport_vec == 4:
            _st_v2_volatile(bufs[p] + pub_off, local[0], local[1])
        else:
            _st_v4_volatile(bufs[p] + pub_off, local[0], local[1], local[2], local[3])

    if k.use_pdl and not k.early:
        cute.arch.griddepcontrol_launch_dependents()

    own_base = bufs[k.rank] + slot_cta_base + elem_off
    addrs = [own_base + Int64(p * k.peer_stride_bytes) for p in peers]
    if k.lamport_vec == 4:
        got = _poll3_v2(*addrs) if k.world == 4 else _poll7_v2(*addrs)
    else:
        got = _poll3_v4(*addrs) if k.world == 4 else _poll7_v4(*addrs)

    words = {k.rank: local}
    for i, p in enumerate(peers):
        words[p] = [got[k.n_words * i + q] for q in range(k.n_words)]

    red = [Float32(0.0)] * k.lamport_vec
    for r_rk in range(k.world):
        for q in range(k.n_words):
            v_lo, v_hi = _unpack_bf16x2(words[r_rk][q])
            red[2 * q] = _add(red[2 * q], v_lo)
            red[2 * q + 1] = _add(red[2 * q + 1], v_hi)

    o = [_pack_bf16x2(red[2 * q], red[2 * q + 1]) for q in range(k.n_words)]
    out_addr = out_ptr + Int64(r_idx) * Int64(HIDDEN * 2) + Int64(col_global) * Int64(2)
    if k.lamport_vec == 4:
        _st_v2(out_addr, o[0], o[1])
    else:
        _st_v4(out_addr, o[0], o[1], o[2], o[3])

    s = Int32(_SENTINEL_WORD)
    for a in addrs:
        if k.lamport_vec == 4:
            _st_v2_volatile(a, s, s)
        else:
            _st_v4_volatile(a, s, s, s, s)


def _tc_scatter_poll_reduce_clean(
    k, out_smem, out_ptr, peers_ptr, cur_slot, bidx, row0, sub_idx, m_row, col_off
):
    """Trace-time helper for `_GemvTcLamportArKernel` Phase 3: read 16B BF16 vector from SMEM,
    sanitize, scatter via `v4.b32` in rotated remote-first order, poll, rank-order FP32 reduce,
    store output, and self-clean back to -0.0."""
    c_local = sub_idx * Int32(16) + col_off
    col_global = row0 + c_local
    v0, v1, v2, v3 = _tc_ld_shared_v4_b32(
        out_smem + Int32((m_row * Int32(16) + col_off) * Int32(2))
    )
    local = (_sanitize(v0), _sanitize(v1), _sanitize(v2), _sanitize(v3))
    bufs = [_ld_nc_i64(peers_ptr + Int64(p * 8)) for p in range(k.world)]
    peers = _rotated_peers(k.rank, k.world)
    elem_off = Int64(m_row * Int32(TC_COLS_PER_CTA) + c_local) * Int64(2)
    slot_cta_base = (Int64(cur_slot) * Int64(k.grid_ctas) + Int64(bidx)) * Int64(
        k.world * k.peer_stride_bytes
    )
    pub_off = slot_cta_base + Int64(k.rank * k.peer_stride_bytes) + elem_off
    for p in peers:
        _st_v4_volatile(bufs[p] + pub_off, local[0], local[1], local[2], local[3])
    if k.use_pdl and not k.early:
        cute.arch.griddepcontrol_launch_dependents()
    own_base = bufs[k.rank] + slot_cta_base + elem_off
    addrs = [own_base + Int64(p * k.peer_stride_bytes) for p in peers]
    got = _poll3_v4(*addrs) if k.world == 4 else _poll7_v4(*addrs)
    words = {k.rank: local}
    for i, p in enumerate(peers):
        words[p] = [got[4 * i + qq] for qq in range(4)]
    red = [Float32(0.0)] * 8
    for r_rk in range(k.world):
        for qq in range(4):
            v_lo, v_hi = _unpack_bf16x2(words[r_rk][qq])
            red[2 * qq] = _add(red[2 * qq], v_lo)
            red[2 * qq + 1] = _add(red[2 * qq + 1], v_hi)
    o = [_pack_bf16x2(red[2 * qq], red[2 * qq + 1]) for qq in range(4)]
    out_addr = out_ptr + Int64(m_row) * Int64(HIDDEN * 2) + Int64(col_global) * Int64(2)
    _st_v4(out_addr, o[0], o[1], o[2], o[3])
    s = Int32(_SENTINEL_WORD)
    for a in addrs:
        _st_v4_volatile(a, s, s, s, s)


# ---------------------------------------------------------------------------- kernel ---
class _GemvLamportArKernel:
    """Compile-time specialized fused BF16 GEMV + 1-shot symmetric-memory Lamport AllReduce."""

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        rows: int,
        k: int,
        cols_per_cta: int,
        cols_per_group: int,
        smem_cols: int,
        use_pdl: bool,
        early: bool,
        min_blocks: int = 1,
        max_rows: int = MAX_ROWS,
    ):
        assert world in SUPPORTED_WORLDS, world
        assert 0 <= rank < world, (rank, world)
        assert 1 <= max_rows <= EXTENDED_MAX_ROWS, max_rows
        assert 1 <= rows <= max_rows, (rows, max_rows)
        assert k in SUPPORTED_K, k
        assert cols_per_cta in SUPPORTED_COLS_PER_CTA, cols_per_cta
        assert cols_per_cta % cols_per_group == 0, (cols_per_cta, cols_per_group)
        assert 0 <= smem_cols <= cols_per_group, (smem_cols, cols_per_group)
        g_threads = _g_threads_for_k(k)
        assert k % (g_threads * 8) == 0
        lamport_vec = _lamport_vec_for_cols(cols_per_cta)
        vecs_per_row = cols_per_cta // lamport_vec
        n_scatter = rows * vecs_per_row
        assert n_scatter <= 64, (rows, vecs_per_row)
        n_groups = cols_per_cta // cols_per_group
        threads = n_groups * g_threads
        epilogue_threads = 64 if n_scatter > 32 else 32
        assert epilogue_threads <= threads <= 1024, (epilogue_threads, threads)

        self.rank = int(rank)
        self.world = int(world)
        self.rows = int(rows)
        self.max_rows = int(max_rows)
        self.k = int(k)
        self.cols_per_cta = int(cols_per_cta)
        self.cols_per_group = int(cols_per_group)
        self.smem_cols = int(smem_cols)
        self.reg_cols = int(cols_per_group - smem_cols)
        self.g_threads = int(g_threads)
        self.warps_per_group = int(g_threads // 32)
        self.k_tiles = int(k // (g_threads * 8))
        self.n_groups = int(n_groups)
        self.threads = int(threads)
        self.grid_ctas = _grid_ctas_for_cols(cols_per_cta)
        self.has_tail = (HIDDEN % cols_per_cta) != 0
        self.lamport_vec = int(lamport_vec)
        self.n_words = int(lamport_vec // 2)
        self.vecs_per_row = int(vecs_per_row)
        self.n_scatter = int(n_scatter)
        self.epilogue_threads = int(epilogue_threads)
        self.peer_stride_bytes = _peer_stride_bytes(cols_per_cta, max_rows)
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)
        self.min_blocks = max(1, int(min_blocks))

    def smem_w_bytes(self) -> int:
        return self.smem_cols * self.k_tiles * self.threads * 16

    def smem_bytes(self) -> int:
        w = self.smem_w_bytes()
        part = self.rows * self.cols_per_cta * self.warps_per_group * 4
        if w == 0:
            return ((part + 127) // 128) * 128 + 128
        return ((w + 127) // 128) * 128 + ((part + 127) // 128) * 128 + 256

    @cute.jit
    def __call__(
        self,
        a_ptr: Int64,
        a_row_bytes: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        peers_ptr: Int64,
        counters: Int64,
        state: cute.Tensor,
        stream: CUstream,
    ):
        self.kernel(
            a_ptr,
            a_row_bytes,
            w_ptr,
            out_ptr,
            peers_ptr,
            counters,
            state,
        ).launch(
            grid=[self.grid_ctas, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=self.min_blocks,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: Int64,
        a_row_bytes: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        peers_ptr: Int64,
        counters: Int64,
        state_tensor: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()

        group = tidx // Int32(self.g_threads)
        gtid = tidx % Int32(self.g_threads)
        w_in_grp = gtid // Int32(32)
        col0 = bidx * Int32(self.cols_per_cta)
        grp_col = col0 + group * Int32(self.cols_per_group)

        smem = cutlass.utils.SmemAllocator()
        s_w_base = Int32(0)
        if cutlass.const_expr(self.smem_cols > 0):
            s_w_buf = smem.allocate_tensor(
                cutlass.Int8,
                cute.make_layout((self.smem_w_bytes(),), stride=(1,)),
                byte_alignment=128,
            )
            s_w_base = Int32(s_w_buf.iterator.toint())

        # ---- Phase 1: Static weight streaming into regs + SMEM BEFORE griddepcontrol.wait ----
        w_words = _prefetch_weights(self, w_ptr, grp_col, gtid, tidx, s_w_base)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()

        # ---- Phase 2: Activation load + FP32 GEMV (exact bf16_gemv_pdl K-reduction order) ----
        acc = _gemv_and_warp_reduce(self, a_ptr, a_row_bytes, w_words, gtid, tidx, s_w_base)

        sm_part = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.rows * self.cols_per_cta * self.warps_per_group,), stride=(1,)),
            byte_alignment=128,
        )
        if (tidx & Int32(31)) == Int32(0):
            _store_smem_part(self, sm_part, acc, group, w_in_grp)
        cute.arch.sync_threads()

        # ---- Phase 3: Coalesced scatter, poll, rank-order reduce, store, clean ----
        # Uses Warp 0 (`tidx < 32`) when `n_scatter <= 32`, or Warps 0..1 (`tidx < 64` + named
        # `bar.sync 1, 64`) when `33 <= n_scatter <= 64` (e.g. C=20 at M=7..8). Idle warps exit
        # immediately after sync_threads() so SM slots open early for PDL co-scheduled kernels.
        if tidx < Int32(self.epilogue_threads):
            counter = counters + Int64(bidx) * Int64(4)
            cur_slot = _ld_b32_volatile(counter)
            if tidx < Int32(self.n_scatter):
                r_idx = tidx // Int32(self.vecs_per_row)
                v_idx = tidx % Int32(self.vecs_per_row)
                c_local = v_idx * Int32(self.lamport_vec)
                col_global = col0 + c_local
                if cutlass.const_expr(self.has_tail):
                    if col_global < Int32(HIDDEN):
                        _scatter_poll_reduce_clean(
                            self,
                            sm_part,
                            out_ptr,
                            peers_ptr,
                            cur_slot,
                            bidx,
                            r_idx,
                            c_local,
                            col_global,
                        )
                else:
                    _scatter_poll_reduce_clean(
                        self,
                        sm_part,
                        out_ptr,
                        peers_ptr,
                        cur_slot,
                        bidx,
                        r_idx,
                        c_local,
                        col_global,
                    )
            if cutlass.const_expr(self.epilogue_threads == 32):
                cute.arch.sync_warp()
            else:
                _bar_sync_64()
            _st_next_slot(counter, cur_slot, tidx)


_COMPILED: dict = {}
_COMPILED_TC: dict = {}


class _GemvTcLamportArKernel:
    """SM103 256-bit `ld.v8.b32` + Tensor Core `mma.sync.aligned.m16n8k16` fused with 1-shot 16B
    (`v4.b32`) symmetric-memory Lamport AllReduce (`N=2560`, `NT=32`, `80` uniform CTAs, `M=1..8`)."""

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        rows: int,
        k: int,
        split_k: int,
        preload_chunks: int,
        use_pdl: bool,
        early: bool,
        max_rows: int = EXTENDED_MAX_ROWS,
    ):
        assert world in SUPPORTED_WORLDS, world
        assert 0 <= rank < world, (rank, world)
        assert 1 <= rows <= max_rows <= EXTENDED_MAX_ROWS, (rows, max_rows)
        assert k in SUPPORTED_K, k
        assert split_k >= 2 and k % (64 * split_k) == 0, (k, split_k)
        self.rank = int(rank)
        self.world = int(world)
        self.rows = int(rows)
        self.max_rows = int(max_rows)
        self.k = int(k)
        self.split_k = int(split_k)
        self.threads = int(split_k * 32)
        self.chunks_per_warp = int((k // 64) // split_k)
        self.preload_chunks = min(int(preload_chunks), self.chunks_per_warp)
        self.grid_ctas = TC_GRID_CTAS
        self.peer_stride_bytes = _peer_stride_bytes(TC_COLS_PER_CTA, max_rows)
        self.use_pdl = bool(use_pdl)
        self.early = bool(use_pdl) and bool(early)

    def smem_bytes(self) -> int:
        sk_bytes = 2 * self.split_k * 32 * 4 * 4
        out_bytes = 2 * 8 * 16 * 2
        return ((sk_bytes + 127) // 128) * 128 + ((out_bytes + 127) // 128) * 128 + 128

    @cute.jit
    def __call__(
        self,
        a_ptr: Int64,
        a_row_bytes: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        peers_ptr: Int64,
        counters: Int64,
        state: cute.Tensor,
        stream: CUstream,
    ):
        self.kernel(
            a_ptr,
            a_row_bytes,
            w_ptr,
            out_ptr,
            peers_ptr,
            counters,
            state,
        ).launch(
            grid=[self.grid_ctas, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        a_ptr: Int64,
        a_row_bytes: Int64,
        w_ptr: Int64,
        out_ptr: Int64,
        peers_ptr: Int64,
        counters: Int64,
        state_tensor: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // Int32(32)
        lane = tidx % Int32(32)
        r = lane // Int32(4)
        q = lane % Int32(4)

        M: cutlass.Constexpr = self.rows
        K: cutlass.Constexpr = self.k
        SK: cutlass.Constexpr = self.split_k
        CH_W: cutlass.Constexpr = self.chunks_per_warp
        PRE: cutlass.Constexpr = self.preload_chunks
        W_ROW_BYTES: cutlass.Constexpr = K * 2
        c_start = warp * Int32(CH_W)

        smem = cutlass.utils.SmemAllocator()
        s_sk = smem.allocate_tensor(
            Float32, cute.make_layout((2 * SK * 32 * 4,)), byte_alignment=128
        )
        ssk_base = _tc_smem_addr(s_sk.iterator)
        s_out = smem.allocate_tensor(Int32, cute.make_layout((2 * 64,)), byte_alignment=128)
        sout_base = _tc_smem_addr(s_out.iterator)

        m_clamp = _min_i32(r, Int32(M - 1))
        x_lane_base = (
            a_ptr + Int64(m_clamp) * a_row_bytes + Int64(c_start * Int32(128) + q * Int32(32))
        )

        row0 = bidx * Int32(TC_COLS_PER_CTA)
        w_off = Int64(c_start * Int32(128) + q * Int32(32))
        p_lo0 = w_ptr + Int64(row0 + r) * Int64(W_ROW_BYTES) + w_off
        p_hi0 = w_ptr + Int64(row0 + r + Int32(8)) * Int64(W_ROW_BYTES) + w_off
        p_lo1 = w_ptr + Int64(row0 + r + Int32(16)) * Int64(W_ROW_BYTES) + w_off
        p_hi1 = w_ptr + Int64(row0 + r + Int32(24)) * Int64(W_ROW_BYTES) + w_off

        # ---- Phase 1: 256-bit static weight preload strictly BEFORE griddepcontrol.wait ----
        pre_lo0, pre_hi0, pre_lo1, pre_hi1 = [], [], [], []
        if cutlass.const_expr(PRE > 0):
            for ci in cutlass.range_constexpr(PRE):
                off: cutlass.Constexpr = ci * 128
                pre_lo0.append(_tc_ld_v8_evict_pinned(p_lo0 + Int64(off)))
                pre_hi0.append(_tc_ld_v8_evict_pinned(p_hi0 + Int64(off)))
                pre_lo1.append(_tc_ld_v8_evict_pinned(p_lo1 + Int64(off)))
                pre_hi1.append(_tc_ld_v8_evict_pinned(p_hi1 + Int64(off)))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()

        # ---- Phase 2: Register-direct Tensor Core m16n8k16 over 2 sub-tiles (32 cols x M rows) ----
        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        d0 = Float32(0.0)
        d1 = Float32(0.0)
        d2 = Float32(0.0)
        d3 = Float32(0.0)

        if cutlass.const_expr(PRE == CH_W):
            for ci in cutlass.range_constexpr(CH_W):
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = pre_lo0[ci]
                wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = pre_hi0[ci]
                ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = pre_lo1[ci]
                qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = pre_hi1[ci]
                x0, x1, x2, x3, x4, x5, x6, x7 = _tc_ld_v8_ca(x_lane_base + Int64(ci * 128))
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql0, qh0, ql1, qh1, x0, x1, d0, d1, d2, d3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql2, qh2, ql3, qh3, x2, x3, d0, d1, d2, d3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql4, qh4, ql5, qh5, x4, x5, d0, d1, d2, d3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql6, qh6, ql7, qh7, x6, x7, d0, d1, d2, d3)
        else:
            if cutlass.const_expr(PRE > 0):
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = pre_lo0[0]
                wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = pre_hi0[0]
                ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = pre_lo1[0]
                qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = pre_hi1[0]
            else:
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = _tc_ld_v8_evict(p_lo0)
                wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = _tc_ld_v8_evict(p_hi0)
                ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = _tc_ld_v8_evict(p_lo1)
                qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = _tc_ld_v8_evict(p_hi1)

            for ci in cutlass.range_constexpr(CH_W):
                if cutlass.const_expr(ci + 1 < CH_W):
                    if cutlass.const_expr(ci + 1 < PRE):
                        nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7 = pre_lo0[ci + 1]
                        nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7 = pre_hi0[ci + 1]
                        nql0, nql1, nql2, nql3, nql4, nql5, nql6, nql7 = pre_lo1[ci + 1]
                        nqh0, nqh1, nqh2, nqh3, nqh4, nqh5, nqh6, nqh7 = pre_hi1[ci + 1]
                    else:
                        off_n: cutlass.Constexpr = (ci + 1) * 128
                        nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7 = _tc_ld_v8_evict(
                            p_lo0 + Int64(off_n)
                        )
                        nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7 = _tc_ld_v8_evict(
                            p_hi0 + Int64(off_n)
                        )
                        nql0, nql1, nql2, nql3, nql4, nql5, nql6, nql7 = _tc_ld_v8_evict(
                            p_lo1 + Int64(off_n)
                        )
                        nqh0, nqh1, nqh2, nqh3, nqh4, nqh5, nqh6, nqh7 = _tc_ld_v8_evict(
                            p_hi1 + Int64(off_n)
                        )
                x0, x1, x2, x3, x4, x5, x6, x7 = _tc_ld_v8_ca(x_lane_base + Int64(ci * 128))
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
                c0, c1, c2, c3 = _tc_mma_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql0, qh0, ql1, qh1, x0, x1, d0, d1, d2, d3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql2, qh2, ql3, qh3, x2, x3, d0, d1, d2, d3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql4, qh4, ql5, qh5, x4, x5, d0, d1, d2, d3)
                d0, d1, d2, d3 = _tc_mma_m16n8k16(ql6, qh6, ql7, qh7, x6, x7, d0, d1, d2, d3)
                if cutlass.const_expr(ci + 1 < CH_W):
                    wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7
                    wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7
                    ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7 = (
                        nql0,
                        nql1,
                        nql2,
                        nql3,
                        nql4,
                        nql5,
                        nql6,
                        nql7,
                    )
                    qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7 = (
                        nqh0,
                        nqh1,
                        nqh2,
                        nqh3,
                        nqh4,
                        nqh5,
                        nqh6,
                        nqh7,
                    )

        _tc_st_shared_v4_f32(
            ssk_base + Int32((warp * Int32(32) + lane) * Int32(16)), c0, c1, c2, c3
        )
        _tc_st_shared_v4_f32(
            ssk_base + Int32(((Int32(SK) + warp) * Int32(32) + lane) * Int32(16)), d0, d1, d2, d3
        )
        cute.arch.sync_threads()

        # ---- Phase 3: Warps 0..1 reduce split-K -> [M, 16] SMEM -> 16B v4.b32 Lamport AllReduce ----
        # Warps 2..SK-1 exit immediately so SM slots open early for PDL co-scheduled kernels.
        if warp < Int32(2):
            sub_idx = warp
            sk_off = sub_idx * Int32(SK * 32 * 16)
            out_smem = sout_base + sub_idx * Int32(256)
            s0, s1, s2, s3 = _tc_ld_shared_v4_f32(ssk_base + sk_off + Int32(lane * Int32(16)))
            for k_i in cutlass.range_constexpr(SK - 1):
                u0, u1, u2, u3 = _tc_ld_shared_v4_f32(
                    ssk_base + sk_off + Int32(((k_i + 1) * 32 + lane) * 16)
                )
                s0 = _add(s0, u0)
                s1 = _add(s1, u1)
                s2 = _add(s2, u2)
                s3 = _add(s3, u3)

            if (Int32(2) * q) < Int32(M):
                _tc_st_shared_bf16_from_f32(
                    out_smem + Int32(((Int32(2) * q) * Int32(16) + r) * Int32(2)), s0
                )
                _tc_st_shared_bf16_from_f32(
                    out_smem + Int32(((Int32(2) * q) * Int32(16) + r + Int32(8)) * Int32(2)), s2
                )
            if (Int32(2) * q + Int32(1)) < Int32(M):
                _tc_st_shared_bf16_from_f32(
                    out_smem + Int32(((Int32(2) * q + Int32(1)) * Int32(16) + r) * Int32(2)), s1
                )
                _tc_st_shared_bf16_from_f32(
                    out_smem
                    + Int32(((Int32(2) * q + Int32(1)) * Int32(16) + r + Int32(8)) * Int32(2)),
                    s3,
                )
            _tc_warp_sync()

            counter = counters + Int64(bidx) * Int64(4)
            cur_slot = _ld_b32_volatile(counter)
            if lane < Int32(2 * M):
                m_row = lane // Int32(2)
                col_off = (lane % Int32(2)) * Int32(8)
                _tc_scatter_poll_reduce_clean(
                    self,
                    out_smem,
                    out_ptr,
                    peers_ptr,
                    cur_slot,
                    bidx,
                    row0,
                    sub_idx,
                    m_row,
                    col_off,
                )
            _bar_sync_64()
            _st_next_slot(counter, cur_slot, tidx)


def _compile_tc(
    *,
    rank: int,
    world: int,
    rows: int,
    k: int,
    split_k: int,
    preload_chunks: int,
    use_pdl: bool,
    early: bool,
    max_rows: int = EXTENDED_MAX_ROWS,
):
    key = (
        torch.cuda.current_device(),
        int(rank),
        int(world),
        int(rows),
        int(k),
        int(split_k),
        int(preload_chunks),
        bool(use_pdl),
        bool(use_pdl) and bool(early),
        int(max_rows),
    )
    fn = _COMPILED_TC.get(key)
    if fn is None:
        from cutlass.cute import runtime as cute_runtime

        kern = _GemvTcLamportArKernel(
            rank=rank,
            world=world,
            rows=rows,
            k=k,
            split_k=split_k,
            preload_chunks=preload_chunks,
            use_pdl=use_pdl,
            early=early,
            max_rows=max_rows,
        )
        z64 = Int64(0)
        state_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (4,), stride_order=(0,), assumed_align=16
        )
        fn = cute.compile(
            kern,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            state_fake,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED_TC[key] = fn
    return fn


def _compile(
    *,
    rank: int,
    world: int,
    rows: int,
    k: int,
    cols_per_cta: int,
    cols_per_group: int,
    smem_cols: int,
    use_pdl: bool,
    early: bool,
    min_blocks: int = 1,
    max_rows: int = MAX_ROWS,
):
    key = (
        torch.cuda.current_device(),
        int(rank),
        int(world),
        int(rows),
        int(k),
        int(cols_per_cta),
        int(cols_per_group),
        int(smem_cols),
        bool(use_pdl),
        bool(use_pdl) and bool(early),
        int(min_blocks),
        int(max_rows),
    )
    fn = _COMPILED.get(key)
    if fn is None:
        from cutlass.cute import runtime as cute_runtime

        kern = _GemvLamportArKernel(
            rank=rank,
            world=world,
            rows=rows,
            k=k,
            cols_per_cta=cols_per_cta,
            cols_per_group=cols_per_group,
            smem_cols=smem_cols,
            use_pdl=use_pdl,
            early=early,
            min_blocks=min_blocks,
            max_rows=max_rows,
        )
        z64 = Int64(0)
        state_fake = cute_runtime.make_fake_compact_tensor(
            Int32, (4,), stride_order=(0,), assumed_align=16
        )
        fn = cute.compile(
            kern,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            state_fake,
            stream=cute_runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
        _COMPILED[key] = fn
    return fn


@dataclass
class TepGemvLamportAr:
    """One rank's symmetric workspace, device slot counters, and compiled launches for `M = 1..4`."""

    rank: int
    world: int
    k: int
    cols_per_cta: int
    cols_per_group: int
    smem_cols: int
    use_pdl: bool
    early: bool
    min_blocks: int
    buffer: torch.Tensor
    peer_buffers: list
    peers: tuple
    peers_dev: torch.Tensor
    counters: torch.Tensor
    state: torch.Tensor
    fns: dict
    mnnvl_mem: object = None
    m1_early: bool = False
    max_rows: int = MAX_ROWS
    tc_mode: str = "off"
    tc_split_k: int = 0
    tc_buffer: torch.Tensor | None = None
    tc_peer_buffers: list | None = None
    tc_peers: tuple | None = None
    tc_peers_dev: torch.Tensor | None = None
    tc_counters: torch.Tensor | None = None
    tc_fns: dict | None = None
    tc_mnnvl_mem: object = None

    def uses_tc(self, rows: int) -> bool:
        return bool(self.tc_fns and int(rows) in self.tc_fns)

    @property
    def grid_ctas(self) -> int:
        return _grid_ctas_for_cols(self.cols_per_cta)

    @property
    def workspace_bytes(self) -> int:
        base = self.buffer.numel() * self.buffer.element_size() if self.buffer is not None else 0
        tc = (
            self.tc_buffer.numel() * self.tc_buffer.element_size()
            if self.tc_buffer is not None
            else 0
        )
        return base + tc

    def takes(self, mat_a: torch.Tensor, mat_b: torch.Tensor) -> bool:
        """Whether this fused launch accepts `(mat_a, mat_b)` (`[M, K]` x `[K, 2560]` col-major)."""
        rows = int(mat_a.shape[0]) if mat_a.dim() == 2 else 0
        align = 32 if self.uses_tc(rows) else 16
        return (
            mat_a.dtype == torch.bfloat16
            and mat_b.dtype == torch.bfloat16
            and mat_a.dim() == 2
            and mat_b.dim() == 2
            and 1 <= rows <= self.max_rows
            and mat_a.shape[1] == self.k
            and mat_b.shape[0] == self.k
            and mat_b.shape[1] == HIDDEN
            and mat_a.stride(1) == 1
            and (mat_a.stride(0) * 2) % align == 0
            and mat_a.data_ptr() % align == 0
            and mat_b.stride(0) == 1
            and mat_b.stride(1) == self.k
            and mat_b.data_ptr() % align == 0
        )

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.takes(mat_a, mat_b):
            rows_err = int(mat_a.shape[0]) if mat_a.dim() == 2 else 0
            align_err = 32 if self.uses_tc(rows_err) else 16
            raise RuntimeError(
                f"bf16_gemv_lamport_ar: invalid operands: mat_a {mat_a.dtype} "
                f"{tuple(mat_a.shape)} strides {tuple(mat_a.stride())} "
                f"ptr%{align_err}={mat_a.data_ptr() % align_err}, "
                f"mat_b {mat_b.dtype} {tuple(mat_b.shape)} strides {tuple(mat_b.stride())} "
                f"ptr%{align_err}={mat_b.data_ptr() % align_err} "
                f"(expected K={self.k}, N={HIDDEN}, M in 1..{self.max_rows})"
            )
        rows = int(mat_a.shape[0])
        if out is None:
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=mat_a.device)
        elif not (
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (rows, HIDDEN)
            and out.is_contiguous()
            and out.device == mat_a.device
            and out.data_ptr() % 16 == 0
        ):
            raise RuntimeError(
                f"bf16_gemv_lamport_ar: invalid out {out.dtype} {tuple(out.shape)} "
                f"contiguous={out.is_contiguous()} device={out.device} ptr%16={out.data_ptr() % 16}"
            )
        tc_fn = self.tc_fns.get(rows) if self.tc_fns else None
        if tc_fn is not None:
            tc_fn(
                mat_a.data_ptr(),
                mat_a.stride(0) * 2,
                mat_b.data_ptr(),
                out.data_ptr(),
                self.tc_peers_dev.data_ptr(),
                self.tc_counters.data_ptr(),
                self.state,
            )
            return out
        self.fns[rows](
            mat_a.data_ptr(),
            mat_a.stride(0) * 2,
            mat_b.data_ptr(),
            out.data_ptr(),
            self.peers_dev.data_ptr(),
            self.counters.data_ptr(),
            self.state,
        )
        return out


def build(
    rank: int,
    k: int,
    use_pdl: bool = True,
    early: bool | None = None,
    world: int = 4,
    cols_per_cta: int | None = None,
    cols_per_group: int | None = None,
    smem_cols: int | None = None,
    min_blocks: int | None = None,
    mapping=None,
    max_rows: int | None = None,
    tc_mode: str | None = None,
    tc_split_k: int | None = None,
) -> TepGemvLamportAr:
    """Allocate 3-slot cache-line-isolated CTA-contiguous symmetric Lamport workspace (IPC on
    1-node, TpMnnvlMemory on multi-node / world>4) and precompile `M = 1..max_rows` kernels.
    When `tc_mode` is `'m8'` or `'all'` (`TRTLLM_QWEN4_EXP_TEP_GEMV_AR_TC=1|all`), compiles
    SM103 256-bit `ld.v8` + `m16n8k16` Tensor Core + 16B `v4.b32` Lamport kernels on a dedicated
    80-CTA 3-slot ring so `M=1..4` scalar W4-C2 stays 100% unchanged. Collective."""
    import torch.distributed as dist

    assert dist.is_initialized(), "torch.distributed must be initialized before build()"
    pg_world = dist.get_world_size()
    pg_rank = dist.get_rank()

    dev = torch.device("cuda", torch.cuda.current_device())
    local_cfg = None
    local_err = ""
    tc = "off"
    tc_sk = tc_pre = grid_ctas = sms = 0
    m1_early = False
    try:
        k = int(k)
        world = int(world)
        if k not in SUPPORTED_K:
            raise ValueError(f"unsupported K={k}, expected {SUPPORTED_K}")
        if world not in SUPPORTED_WORLDS:
            raise ValueError(f"unsupported world={world}, expected {SUPPORTED_WORLDS}")
        if pg_world != world or pg_rank != rank:
            raise RuntimeError(
                f"bf16_gemv_lamport_ar: process group (rank={pg_rank}, world={pg_world}) "
                f"!= requested (rank={rank}, world={world})"
            )
        tc = resolve_gemv_ar_tc_mode(tc_mode)
        max_rows = resolve_gemv_ar_max_rows(max_rows, tc)
        use_pdl = bool(use_pdl) and get_env_enable_pdl()
        cols_per_cta, cols_per_group, smem_cols, early, min_blocks, m1_early = (
            resolve_gemv_ar_config(
                k,
                use_pdl=use_pdl,
                early=early,
                cols_per_cta=cols_per_cta,
                cols_per_group=cols_per_group,
                smem_cols=smem_cols,
                min_blocks=min_blocks,
            )
        )
        tc_sk = resolve_gemv_ar_tc_split_k(k, tc_split_k) if tc != "off" else 0
        tc_pre = DEFAULT_TC_PRELOAD[k] if tc != "off" else 0

        sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        safe_ctas = sms - 4
        grid_ctas = _grid_ctas_for_cols(cols_per_cta)
        if grid_ctas > safe_ctas:
            raise RuntimeError(
                f"bf16_gemv_lamport_ar: grid_ctas={grid_ctas} exceeds deadlock-safe limit "
                f"sms-4={safe_ctas} on {sms}-SM GPU (cols_per_cta={cols_per_cta})"
            )
        if tc != "off" and TC_GRID_CTAS > safe_ctas:
            raise RuntimeError(
                f"bf16_gemv_lamport_ar: TC_GRID_CTAS={TC_GRID_CTAS} exceeds sms-4={safe_ctas}"
            )
        local_cfg = (
            k,
            world,
            cols_per_cta,
            cols_per_group,
            smem_cols,
            use_pdl,
            early,
            m1_early,
            min_blocks,
            max_rows,
            tc,
            tc_sk,
            sms,
        )
    except Exception as exc:  # noqa: BLE001 - exchange errors collectively before raising
        local_err = f"{type(exc).__name__}: {exc}"

    gathered = [None] * pg_world
    dist.all_gather_object(gathered, (local_cfg, local_err), group=dist.group.WORLD)
    errs = [err for _, err in gathered if err]
    if errs:
        raise RuntimeError(errs[0])
    cfgs = [cfg for cfg, _ in gathered]
    if len(set(cfgs)) != 1:
        raise RuntimeError(f"bf16_gemv_lamport_ar: rank config mismatch: {cfgs}")

    scalar_max_rows = min(max_rows, MAX_ROWS) if tc == "m8" else (0 if tc == "all" else max_rows)
    tc_rows = (
        range(1, max_rows + 1)
        if tc == "all"
        else (range(MAX_ROWS + 1, max_rows + 1) if tc == "m8" else range(0))
    )

    if scalar_max_rows > 0:
        stride_elems = _peer_stride_bytes(cols_per_cta, scalar_max_rows) // 2
        shape = (SLOTS, grid_ctas, world, stride_elems)
        buffer, peer_buffers, peers, mnnvl_mem = _alloc_symmetric(shape, world, rank, dev, mapping)
    else:
        buffer, peer_buffers, peers, mnnvl_mem = None, [], (), None

    if len(tc_rows) > 0:
        tc_stride_elems = _peer_stride_bytes(TC_COLS_PER_CTA, max_rows) // 2
        tc_shape = (SLOTS, TC_GRID_CTAS, world, tc_stride_elems)
        tc_buffer, tc_peer_buffers, tc_peers, tc_mnnvl_mem = _alloc_symmetric(
            tc_shape, world, rank, dev, mapping
        )
    else:
        tc_buffer, tc_peer_buffers, tc_peers, tc_mnnvl_mem = None, None, None, None

    group = dist.group.WORLD
    ok = torch.ones(1, dtype=torch.int32, device=dev)
    err = None
    peers_dev = None
    counters = None
    tc_peers_dev = None
    tc_counters = None
    state = None
    fns = {}
    tc_fns = {}
    try:
        state = torch.zeros((4,), dtype=torch.int32, device=dev)
        if scalar_max_rows > 0:
            peers_dev = torch.tensor(list(peers), dtype=torch.int64, device=dev)
            counters = torch.zeros((grid_ctas,), dtype=torch.int32, device=dev)
            for m in range(1, scalar_max_rows + 1):
                fns[m] = _compile(
                    rank=rank,
                    world=world,
                    rows=m,
                    k=k,
                    cols_per_cta=cols_per_cta,
                    cols_per_group=cols_per_group,
                    smem_cols=smem_cols,
                    use_pdl=use_pdl,
                    early=m1_early if m == 1 else early,
                    min_blocks=1 if m > MAX_ROWS else min_blocks,
                    max_rows=scalar_max_rows,
                )
        if len(tc_rows) > 0:
            tc_peers_dev = torch.tensor(list(tc_peers), dtype=torch.int64, device=dev)
            tc_counters = torch.zeros((TC_GRID_CTAS,), dtype=torch.int32, device=dev)
            for m in tc_rows:
                tc_fns[m] = _compile_tc(
                    rank=rank,
                    world=world,
                    rows=m,
                    k=k,
                    split_k=tc_sk,
                    preload_chunks=tc_pre,
                    use_pdl=use_pdl,
                    early=m1_early if m == 1 else early,
                    max_rows=max_rows,
                )
        torch.cuda.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - agree across TP group before raising
        err = exc
        ok.zero_()
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
    torch.cuda.synchronize(dev)
    if err is not None:
        raise err
    if not int(ok.item()):
        raise RuntimeError("bf16_gemv_lamport_ar.build failed on a peer rank")
    assert state is not None
    return TepGemvLamportAr(
        rank=rank,
        world=world,
        k=k,
        cols_per_cta=cols_per_cta,
        cols_per_group=cols_per_group,
        smem_cols=smem_cols,
        use_pdl=use_pdl,
        early=early,
        min_blocks=min_blocks,
        buffer=buffer,
        peer_buffers=peer_buffers,
        peers=peers,
        peers_dev=peers_dev,
        counters=counters,
        state=state,
        fns=fns,
        mnnvl_mem=mnnvl_mem,
        m1_early=m1_early,
        max_rows=max_rows,
        tc_mode=tc,
        tc_split_k=tc_sk,
        tc_buffer=tc_buffer,
        tc_peer_buffers=tc_peer_buffers,
        tc_peers=tc_peers,
        tc_peers_dev=tc_peers_dev,
        tc_counters=tc_counters,
        tc_fns=tc_fns if tc_fns else None,
        tc_mnnvl_mem=tc_mnnvl_mem,
    )


def _bf16_gemv_pdl_chunked(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Bitwise `bf16_gemv_pdl` over arbitrary `M` (chunks at `MAX_ROWS=4` since rows are independent)."""
    if a.shape[0] <= MAX_ROWS:
        return _bf16_gemv_pdl(a, b, pdl=False)
    return torch.cat(
        [_bf16_gemv_pdl(a[i : i + MAX_ROWS], b, pdl=False) for i in range(0, a.shape[0], MAX_ROWS)],
        dim=0,
    )


def gemv_lamport_ar_reference(mat_a_in_rank_order, mat_b_in_rank_order) -> torch.Tensor:
    """Bitwise reference matching `TepTpSum(bf16_gemv_pdl(mat_a, mat_b))` across ranks."""
    partials = [
        _bf16_gemv_pdl_chunked(a, b) for a, b in zip(mat_a_in_rank_order, mat_b_in_rank_order)
    ]
    return tp_sum_reference(partials)


def true_fp32_gemv_ar_reference(mat_a_in_rank_order, mat_b_in_rank_order) -> torch.Tensor:
    """Pure FP32 matmul -> BF16 partial -> rank-order FP32 sum -> BF16 reference (CPU/GPU safe)."""
    partials = []
    with true_fp32_matmul():
        for a, b in zip(mat_a_in_rank_order, mat_b_in_rank_order):
            p = (a.float() @ b.float()).to(torch.bfloat16)
            p = torch.where(p.view(torch.int16) == _NEG_ZERO_BF16_I16, torch.zeros_like(p), p)
            partials.append(p)
    return tp_sum_reference(partials)


class Bf16GemvLamportAr(OpWrapper):
    """`bf16_gemv_lamport_ar(mat_a, mat_b, op)`: fused `bf16_gemv_pdl` + 1-shot Lamport AllReduce
    over `op` (`build`) for TEP4 (`K=1536`) and TEP8 (`K=768`), `M in 1..8`, `N = 2560`."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="TEP4 K=1536 M=1 (decode / draft o_proj)", spec=dict(world=4, k=1536, n=HIDDEN, m=1)
        ),
        Cell(why="TEP4 K=1536 M=2", spec=dict(world=4, k=1536, n=HIDDEN, m=2)),
        Cell(why="TEP4 K=1536 M=4 (MTP-3 verify b=1)", spec=dict(world=4, k=1536, n=HIDDEN, m=4)),
        Cell(
            why="TEP4 K=1536 M=8 (MTP-3 verify b=2, TC path)",
            spec=dict(world=4, k=1536, n=HIDDEN, m=8),
        ),
        Cell(
            why="TEP8 K=768 M=1 (decode / draft o_proj)", spec=dict(world=8, k=768, n=HIDDEN, m=1)
        ),
        Cell(why="TEP8 K=768 M=2", spec=dict(world=8, k=768, n=HIDDEN, m=2)),
        Cell(why="TEP8 K=768 M=4 (MTP-3 verify b=1)", spec=dict(world=8, k=768, n=HIDDEN, m=4)),
        Cell(
            why="TEP8 K=768 M=8 (MTP-3 verify b=2, TC path)",
            spec=dict(world=8, k=768, n=HIDDEN, m=8),
        ),
    )

    note = """
    Single-launch CuTeDSL kernel fusing decode BF16 GEMV (`[M, K] x [K, 2560]`, K in {768, 1536},
    M in 1..8, scalar or SM103 Tensor Core m16n8k16) with 1-shot symmetric-memory Lamport
    AllReduce (IPC for 1-node world=4, TpMnnvlMemory for 2-node world=8). Strictly <= sms - 4
    CTAs (<= 148 on 152-SM GB300).
    """

    def __call__(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        op: TepGemvLamportAr,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return op(mat_a, mat_b, out=out)

    def reference(self, mat_a_in_rank_order, mat_b_in_rank_order) -> torch.Tensor:
        return true_fp32_gemv_ar_reference(mat_a_in_rank_order, mat_b_in_rank_order)

    def is_valid(
        self,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        op: TepGemvLamportAr,
        out: torch.Tensor | None = None,
    ) -> None:
        assert op.takes(mat_a, mat_b)
        if out is not None:
            assert (
                out.dtype == torch.bfloat16
                and tuple(out.shape) == (int(mat_a.shape[0]), HIDDEN)
                and out.is_contiguous()
                and out.device == mat_a.device
                and out.data_ptr() % 16 == 0
            )


bf16_gemv_lamport_ar = Bf16GemvLamportAr()
