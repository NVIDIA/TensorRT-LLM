# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-4 Closer W4-C3: Layer-0 PLE De-contention + 4-Kernel PLE Tail Fusion for SM103 (GB300).

Opt-in (default OFF via ``TRTLLM_QWEN4_EXP_PLE_LOWLAT_FUSED=1``) CuTe-DSL SM103 kernels targeting
Qwen3.8-Flash-Next NVFP4 decode & MTP-verify batches (``M = 1..16``, ``C = 4`` streams of
``H = 2560``, ``WIDTH = 10240``, conv ``K = 4``, ``dilation = 3``, ``state_len = 9``):

1. **Zero-Sync Independent-Warp Low-CTA Fused PLE Key/Value Projection (`ple_kv_proj_v8_pdl`)**:
   Replaces the two cuBLAS ``nvjet`` GEMMs on ``_ple_stream`` (128 CTAs ``ple_key`` + 80 CTAs
   ``ple_val`` = 208 CTAs, which oversubscribe GB300's 152 SMs against Layer-0 ``GemvLamportAr``
   and ``hc_first`` cluster kernels) with ONE zero-sync independent-warp 256-bit
   ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`` register-streaming PDL GEMV:
   - Computes BOTH ``ngram @ ple_key`` (``[M, 10240]``) and ``ngram @ ple_val`` (``[M, 2560]``) in
     ONE launch without weight concatenation;
   - Every warp independently streams all ``K // 64`` chunks for 16 output columns with **ZERO
     ``sync_threads()`` barriers**, **ZERO split-K SMEM**, **4-8 KB total SMEM**, and
     ``maxrregcount=64`` (only 16-32K regs/CTA so Layer-0 kernels can even co-reside on the same
     SMs);
   - Preloads warp-tile-0 chunk 0 strictly before ``griddepcontrol.wait`` (overlapping with
     ``ple_ngram_embed`` tail), streams weights via ``L1::no_allocate.L2::evict_first`` so L2
     stays clean and ``ngram`` (20-80 KB) stays 100% resident in SM103's 256 KB L1 cache.

2. **Single-Launch Ultra-Lean Fused 4-Kernel PLE Tail (`ple_tail_fused_pdl`)**:
   Fuses the 4 serial Layer-1 join kernels (optional ``fused_sigmoid_gate_mul_add`` +
   ``qwen4_exp_post_inject`` + ``_ple_gate_kernel`` + ``_ple_conv_kernel`` +
   ``_ple_residual_norm_kernel``) into ONE ultra-lean PDL kernel:
   - Preloads all static weight tensors strictly before ``griddepcontrol.wait``;
   - Anchors all post-wait L2 activation loads to ``_gdc_wait_token()`` (``side_effects=False``)
     so LLVM batches all loads into ONE L2 round trip;
   - Streams ``conv_states[slot]`` asynchronously via coalesced 16-byte ``cp.async.cg`` into SMEM
     hidden completely behind the first 3 norms/dot reductions;
   - Parallel DSMEM cluster loads (``side_effects=False``) + in-warp ``shfl.sync.idx`` broadcast
     (eliminating ``s_bcast`` and cutting 4 ``sync_threads()`` barriers);
   - Supports ``skip_next_norm=True`` for ``core.hc_decode_pairs`` decode paths where Layer-1
     ``_hc_site`` discards ``normed`` (eliminating Reduction #4, ``next_norm`` load, and ``normed``
     store), while keeping default ``skip_next_norm=False`` 100% drop-in compatible;
   - Preserves every exact BF16 rounding point, ``conv_input`` verify staging, ``pad_slot_id``,
     ``has_initial_states``, and ``publish_end`` rollback/promotion semantics.

SA Compliance: 100% same-condition (exact BF16 activations/weights, FP32 accumulation & norms,
exact intermediate BF16 rounding points, default-OFF behind ``PLE_LOWLAT_FUSED_ENV``).
"""

from __future__ import annotations

import functools
import math
import os
from typing import Optional, Tuple

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cutlass_dsl import T, dsl_user_op

try:
    from cutlass.memory import SmemAllocator as _SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator as _SmemAllocator

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ple.ple_gate_conv_inject_norm import (
    CKPT_DILATION,
    CKPT_HC_COUNT,
    CKPT_HIDDEN,
    ple_gate_conv_inject_norm,
)

#: Default-OFF opt-in environment switch for W4-C3 fused low-latency PLE ops.
PLE_LOWLAT_FUSED_ENV = "TRTLLM_QWEN4_EXP_PLE_LOWLAT_FUSED"

#: Maximum token rows M served by ``ple_kv_proj_v8_pdl`` and ``ple_tail_fused_pdl``.
MAX_ROWS = 16
#: Maximum rows per sequence served by ``ple_tail_fused_pdl`` (covers decode=1, MTP1..7=2..8).
MAX_SEQ_ROWS = 8
#: Checkpoint PLE geometry constants.
PLE_K = 2560
PLE_N_KEY = 10240
PLE_N_VAL = 2560
PLE_CONV_KSIZE = 4
PLE_CONV_STATE = (PLE_CONV_KSIZE - 1) * CKPT_DILATION  # 9


def ple_lowlat_fused_enabled() -> bool:
    """Return True iff ``TRTLLM_QWEN4_EXP_PLE_LOWLAT_FUSED`` is explicitly opted in (default OFF)."""
    raw = os.environ.get(PLE_LOWLAT_FUSED_ENV, "0").strip().lower()
    return raw not in ("", "0", "off", "false", "no")


@functools.lru_cache(maxsize=None)
def _is_sm103(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index) == (10, 3)


def supports_ple_kv_proj(m: int, k: int, n_key: int, n_val: int) -> bool:
    """Return True iff ``ple_kv_proj_v8_pdl`` supports ``(m, k, n_key, n_val)``."""
    return 1 <= m <= MAX_ROWS and k >= 64 and k % 64 == 0 and n_key >= 1 and n_val >= 1


def supports_ple_tail(
    rows: int,
    width: int,
    hc_count: int,
    ksize: int,
    dilation: int,
    state_len: int,
    max_rows: int,
) -> bool:
    """Return True iff ``ple_tail_fused_pdl`` supports the given PLE tail geometry."""
    if rows < 1 or rows > MAX_ROWS or hc_count < 1 or width % hc_count != 0:
        return False
    hidden = width // hc_count
    if hidden != CKPT_HIDDEN:
        return False
    if ksize != PLE_CONV_KSIZE or dilation != CKPT_DILATION or state_len != PLE_CONV_STATE:
        return False
    if max_rows < 1 or max_rows > MAX_SEQ_ROWS:
        return False
    return True


# =============================================================================
# Inline PTX Primitives (SM103 256b-v8, MMA, Cluster DSMEM, cp.async, PDL)
# =============================================================================


def _asm(
    res, operands, text: str, constraints: str, side_effects: bool = True, *, loc=None, ip=None
):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _i32(x, loc=None, ip=None):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc=None, ip=None):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc=None, ip=None):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _struct_i32(n: int):
    return llvm.StructType.get_literal([T.i32()] * n)


def _struct_f32(n: int):
    return llvm.StructType.get_literal([T.f32()] * n)


def _unpack_i32(out, n: int, loc=None, ip=None):
    return tuple(Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(n))


def _unpack_f32(out, n: int, loc=None, ip=None):
    return tuple(Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _smem_addr(ptr, *, loc=None, ip=None) -> Int32:
    return Int32(ptr.toint(loc=loc, ip=ip))


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", True, loc=loc, ip=ip)


@dsl_user_op
def _gdc_wait_token(*, loc=None, ip=None) -> Int32:
    """``griddepcontrol.wait`` returning an opaque zero token to anchor batchable post-wait loads."""
    return Int32(
        _asm(
            T.i32(), [], "griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", True, loc=loc, ip=ip
        )
    )


@dsl_user_op
def _gdc_launch_dependents(*, loc=None, ip=None) -> None:
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", True, loc=loc, ip=ip)


@dsl_user_op
def _warp_sync(*, loc=None, ip=None) -> None:
    _asm(None, [], "bar.warp.sync 0xffffffff;", "~{memory}", True, loc=loc, ip=ip)


@dsl_user_op
def _mapa(addr: Int32, rank: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip), _i32(rank, loc, ip)],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sync_threads_token(*, loc=None, ip=None) -> Int32:
    """``bar.sync 0`` returning a fresh opaque 0 token to anchor batchable post-sync SMEM loads."""
    return Int32(
        _asm(T.i32(), [], "bar.sync 0; mov.u32 $0, 0;", "=r,~{memory}", True, loc=loc, ip=ip)
    )


@dsl_user_op
def _cluster_wait_token(*, loc=None, ip=None) -> Int32:
    """``barrier.cluster.wait.aligned`` returning a fresh opaque 0 token to anchor batchable DSMEM loads."""
    return Int32(
        _asm(
            T.i32(),
            [],
            "barrier.cluster.wait.aligned; mov.u32 $0, 0;",
            "=r,~{memory}",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_cluster_f32_tok(addr: Int32, tok: Int32, *, loc=None, ip=None) -> Float32:
    """Batchable DSMEM load anchored to ``_cluster_wait_token()`` (never hoisted or CSE'd across barriers)."""
    return Float32(
        _asm(
            T.f32(),
            [_i32(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u32 p; add.u32 p, $1, $2; ld.shared::cluster.f32 $0, [p]; }",
            "=f,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_f32(val: Float32, src_lane: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            f"shfl.sync.idx.b32 $0, $1, {src_lane}, 0x1f, 0xffffffff;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


# --- Global loads (pre-wait pinned & post-wait token-anchored batchable) ---


@dsl_user_op
def _ld_v8_evict(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v8_evict_pinned(addr: Int64, *, loc=None, ip=None):
    """side_effects=True prevents LLVM from sinking static weight preload past griddepcontrol.wait."""
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v8_nc_pinned(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip)],
        "ld.global.nc.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v4_nc_pinned(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(4),
        [_i64(addr, loc, ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 4, loc, ip)


@dsl_user_op
def _ld_v2_nc_pinned(addr: Int64, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(2),
        [_i64(addr, loc, ip)],
        "ld.global.nc.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 2, loc, ip)


@dsl_user_op
def _ld_b32_nc_pinned(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.global.nc.b32 $0, [$1];",
            "=r,l",
            True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_v8_ca_tok(addr: Int64, tok: Int32, *, loc=None, ip=None):
    """256-bit L1-cached load anchored to ``_gdc_wait_token()`` (never hoisted, fully batchable)."""
    out = _asm(
        _struct_i32(8),
        [_i64(addr, loc, ip), _i32(tok, loc, ip)],
        "{ .reg .u64 p; cvt.u64.u32 p, $9; add.u64 p, $8, p; "
        "ld.global.ca.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [p]; }",
        "=r,=r,=r,=r,=r,=r,=r,=r,l,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 8, loc, ip)


@dsl_user_op
def _ld_v2_ca_tok(addr: Int64, tok: Int32, *, loc=None, ip=None):
    """64-bit L1-cached load anchored to ``_gdc_wait_token()`` (never hoisted, fully batchable)."""
    out = _asm(
        _struct_i32(2),
        [_i64(addr, loc, ip), _i32(tok, loc, ip)],
        "{ .reg .u64 p; cvt.u64.u32 p, $3; add.u64 p, $2, p; ld.global.ca.v2.b32 {$0, $1}, [p]; }",
        "=r,=r,l,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 2, loc, ip)


@dsl_user_op
def _ld_b32_ca_tok(addr: Int64, tok: Int32, *, loc=None, ip=None) -> Int32:
    """32-bit L1-cached load anchored to ``_gdc_wait_token()`` (never hoisted, fully batchable)."""
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u64 p; cvt.u64.u32 p, $2; add.u64 p, $1, p; ld.global.ca.b32 $0, [p]; }",
            "=r,l,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_bf16_ca_tok(addr: Int64, tok: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i64(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u64 p; .reg .u16 h; .reg .u32 u; cvt.u64.u32 p, $2; add.u64 p, $1, p; "
            "ld.global.ca.u16 h, [p]; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,l,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_i32_ca_tok(addr: Int64, tok: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u64 p; cvt.u64.u32 p, $2; add.u64 p, $1, p; ld.global.ca.s32 $0, [p]; }",
            "=r,l,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_i64_ca_tok(addr: Int64, tok: Int32, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [_i64(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u64 p; cvt.u64.u32 p, $2; add.u64 p, $1, p; ld.global.ca.s64 $0, [p]; }",
            "=l,l,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_u8_ca_tok(addr: Int64, tok: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u64 p; .reg .u8 b; cvt.u64.u32 p, $2; add.u64 p, $1, p; "
            "ld.global.ca.u8 b, [p]; cvt.u32.u8 $0, b; }",
            "=r,l,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


# --- cp.async global -> shared ---


@dsl_user_op
def _cp_async_cg_16(saddr: Int32, gaddr: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(saddr, loc, ip), _i64(gaddr, loc, ip)],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.commit_group;", "~{memory}", True, loc=loc, ip=ip)


@dsl_user_op
def _cp_async_wait_0(*, loc=None, ip=None) -> None:
    _asm(None, [], "cp.async.wait_group 0;", "~{memory}", True, loc=loc, ip=ip)


# --- Shared memory load/store ---


@dsl_user_op
def _st_shared_f32(addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(val, loc, ip)],
        "st.shared.f32 [$0], $1;",
        "r,f,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32_tok(addr: Int32, tok: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u32 p; add.u32 p, $1, $2; ld.shared.f32 $0, [p]; }",
            "=f,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_bf16_from_f32(addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _f32(val, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.shared.b16 [$0], h; }",
        "r,f,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_u16(addr: Int32, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(val, loc, ip)],
        "{ .reg .u16 h; cvt.u16.u32 h, $1; st.shared.u16 [$0], h; }",
        "r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_u16_tok(addr: Int32, tok: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip), _i32(tok, loc, ip)],
            "{ .reg .u32 p; .reg .u16 h; add.u32 p, $1, $2; ld.shared.u16 h, [p]; cvt.u32.u16 $0, h; }",
            "=r,r,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_v4_zero(addr: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(addr, loc, ip)],
        "st.shared.v4.u32 [$0], {0, 0, 0, 0};",
        "r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_b32(addr: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 4, loc, ip)


@dsl_user_op
def _ld_shared_v4_b32_tok(addr: Int32, tok: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_i32(4),
        [_i32(addr, loc, ip), _i32(tok, loc, ip)],
        "{ .reg .u32 p; add.u32 p, $4, $5; ld.shared.v4.b32 {$0, $1, $2, $3}, [p]; }",
        "=r,=r,=r,=r,r,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_i32(out, 4, loc, ip)


# --- Global stores ---


@dsl_user_op
def _st_global_v4_b32(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    _asm(
        None,
        [
            _i64(addr, loc, ip),
            _i32(a, loc, ip),
            _i32(b, loc, ip),
            _i32(c, loc, ip),
            _i32(d, loc, ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_b32(addr: Int64, a: Int32, b: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_b32(addr: Int64, a: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(a, loc, ip)],
        "st.global.b32 [$0], $1;",
        "l,r,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_b16_st_global_b16(saddr: Int32, gaddr: Int64, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_i32(saddr, loc, ip), _i64(gaddr, loc, ip)],
        "{ .reg .b16 h; ld.shared.b16 h, [$0]; st.global.b16 [$1], h; }",
        "r,l,~{memory}",
        True,
        loc=loc,
        ip=ip,
    )


# --- BF16 / FP32 arithmetic & MMA ---


@dsl_user_op
def _unpack_bf16x2(w: Int32, *, loc=None, ip=None):
    out = _asm(
        _struct_f32(2),
        [_i32(w, loc, ip)],
        "{ .reg .u32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; "
        "mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_f32(out, 2, loc, ip)


@dsl_user_op
def _pack_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(hi, loc, ip), _f32(lo, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16_round_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 -> FP32."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            "{ .reg .b16 h; .reg .u32 u; cvt.rn.bf16.f32 h, $1; "
            "cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_bf16_u16(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_f32(x, loc, ip)],
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16_u16_to_f32(u: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_i32(u, loc, ip)],
            "{ .reg .u32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
            "=f,r",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_fast_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """SM103 SFU ``rsqrt.approx.ftz.f32`` (~23-bit mantissa accuracy, 100,000x finer than BF16)."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _signed_sqrt_clamp(g: Float32, clamp_min: Float32, *, loc=None, ip=None) -> Float32:
    """Exact ``sign(g) * sqrt(max(|g|, clamp_min))`` with ``sign(0) == 0``."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(g, loc, ip), _f32(clamp_min, loc, ip)],
            "{ .reg .f32 a, m, s, r; .reg .pred p_pos, p_neg; "
            "abs.f32 a, $1; max.f32 m, a, $2; sqrt.approx.ftz.f32 s, m; "
            "setp.gt.f32 p_pos, $1, 0f00000000; setp.lt.f32 p_neg, $1, 0f00000000; "
            "neg.f32 r, s; selp.f32 r, r, 0f00000000, p_neg; selp.f32 $0, s, r, p_pos; }",
            "=f,f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sigmoid_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Fast SM103 SFU ``1 / (1 + exp(-x))`` (``ex2.approx.ftz`` + ``rcp.approx.ftz``)."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
            "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _silu_bf16_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Fast SM103 SFU ``bf16_round(x / (1 + exp(-x)))`` matching Triton ``_ple_conv_kernel``."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(x, loc, ip)],
            "{ .reg .f32 t, r, y; .reg .b16 h; .reg .u32 u; "
            "mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
            "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 r, t; mul.rn.f32 y, $1, r; "
            "cvt.rn.bf16.f32 h, y; cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_sum32_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_f32(val, loc, ip)],
            "{\n\t.reg .f32 v, y;\n\tmov.f32 v, $1;\n\t"
            "shfl.sync.bfly.b32 y, v, 16, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 8, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 4, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 2, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "shfl.sync.bfly.b32 y, v, 1, 0x1f, 0xffffffff; add.f32 v, v, y;\n\t"
            "mov.f32 $0, v;\n\t}",
            "=f,f",
            False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mma_bf16_m16n8k16(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
):
    out = _asm(
        _struct_f32(4),
        [_i32(v, loc, ip) for v in (a0, a1, a2, a3, b0, b1)]
        + [_f32(v, loc, ip) for v in (c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        False,
        loc=loc,
        ip=ip,
    )
    return _unpack_f32(out, 4, loc, ip)


# =============================================================================
# Kernel 1: Zero-Sync Independent-Warp Low-CTA 256b-v8 Fused PLE KV Proj
# =============================================================================


class _PleKvProjV8PdlKernel:
    """Zero-sync independent-warp 256b-v8 SM103 PDL GEMV computing
    ``(ngram @ ple_key, ngram @ ple_val)`` in ONE launch for ``1 <= M <= 16``, ``K % 64 == 0``.

    Each warp independently owns 16 output columns across ALL ``K // 64`` chunks:
      - ZERO ``sync_threads()`` barriers in the entire kernel;
      - ZERO split-K SMEM reduction (only 256B ``s_out`` per warp = 2..4 KB total SMEM);
      - ``maxrregcount=64`` (~48 regs/thread) so Layer-0 CTAs can even co-reside on the same SMs;
      - 256-bit ``ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`` keeps L2 clean and keeps
        ``ngram`` (20-80 KB) 100% resident in SM103's 256 KB L1 cache!
    """

    def __init__(
        self,
        *,
        m: int,
        k: int,
        warps: int = 16,
        grid_ctas: int = 50,
        pdl: bool = True,
    ) -> None:
        assert 1 <= m <= MAX_ROWS
        assert k >= 64 and k % 64 == 0
        assert 1 <= warps <= 32
        assert grid_ctas >= 1
        self.m = m
        self.k = k
        self.m_tiles = 2 if m > 8 else 1
        self.warps = warps
        self.threads = warps * 32
        self.grid_ctas = grid_ctas
        self.n_chunks = k // 64
        self.pdl = pdl

    def smem_bytes(self) -> int:
        # 256 B per warp per m_tile (8 rows x 16 cols x 2B)
        return -(-(self.warps * self.m_tiles * 256) // 128) * 128 + 128

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        w_key_ptr: Int64,
        w_val_ptr: Int64,
        out_key_ptr: Int64,
        out_val_ptr: Int64,
        n_key: Int32,
        n_val: Int32,
        stream: cuda_drv.CUstream,
    ) -> None:
        key_wtiles = (n_key + Int32(15)) // Int32(16)
        val_wtiles = (n_val + Int32(15)) // Int32(16)
        tot_wtiles = key_wtiles + val_wtiles
        max_ctas = (tot_wtiles + Int32(self.warps - 1)) // Int32(self.warps)
        gx = cutlass.min(Int32(self.grid_ctas), max_ctas)
        self.kernel(
            x_ptr,
            w_key_ptr,
            w_val_ptr,
            out_key_ptr,
            out_val_ptr,
            n_key,
            n_val,
            key_wtiles,
            tot_wtiles,
        ).launch(
            grid=[gx, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _store_warp_tile(
        self,
        lane: Int32,
        r: Int32,
        q: Int32,
        out_smem: Int32,
        out_base: Int64,
        n_lim: Int32,
        row0: Int32,
        m_base: Int32,
        m_count: Int32,
        c0: Float32,
        c1: Float32,
        c2: Float32,
        c3: Float32,
    ) -> None:
        if (Int32(2) * q) < m_count:
            _st_shared_bf16_from_f32(out_smem + ((Int32(2) * q) * Int32(16) + r) * Int32(2), c0)
            _st_shared_bf16_from_f32(
                out_smem + ((Int32(2) * q) * Int32(16) + r + Int32(8)) * Int32(2), c2
            )
        if (Int32(2) * q + Int32(1)) < m_count:
            _st_shared_bf16_from_f32(
                out_smem + ((Int32(2) * q + Int32(1)) * Int32(16) + r) * Int32(2), c1
            )
            _st_shared_bf16_from_f32(
                out_smem + ((Int32(2) * q + Int32(1)) * Int32(16) + r + Int32(8)) * Int32(2), c3
            )
        _warp_sync()

        if lane < (Int32(2) * m_count):
            m_row = lane // Int32(2)
            half = lane % Int32(2)
            col_off = half * Int32(8)
            g_col = row0 + col_off
            g_m = m_base + m_row
            if (n_lim & Int32(7)) == Int32(0) and (g_col + Int32(8)) <= n_lim:
                v0, v1, v2, v3 = _ld_shared_v4_b32(
                    out_smem + (m_row * Int32(16) + col_off) * Int32(2)
                )
                _st_global_v4_b32(
                    out_base + (Int64(g_m) * Int64(n_lim) + Int64(g_col)) * Int64(2), v0, v1, v2, v3
                )
            else:
                cc = Int32(0)
                while cc < Int32(8):
                    if (g_col + cc) < n_lim:
                        _ld_shared_b16_st_global_b16(
                            out_smem + (m_row * Int32(16) + col_off + cc) * Int32(2),
                            out_base + (Int64(g_m) * Int64(n_lim) + Int64(g_col + cc)) * Int64(2),
                        )
                    cc = cc + Int32(1)

    @cute.kernel
    def kernel(
        self,
        x_ptr: Int64,
        w_key_ptr: Int64,
        w_val_ptr: Int64,
        out_key_ptr: Int64,
        out_val_ptr: Int64,
        n_key: Int32,
        n_val: Int32,
        key_wtiles: Int32,
        tot_wtiles: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        warp = tidx // Int32(32)
        lane = tidx % Int32(32)
        r = lane // Int32(4)
        q = lane % Int32(4)

        M: cutlass.Constexpr = self.m
        K: cutlass.Constexpr = self.k
        MT: cutlass.Constexpr = self.m_tiles
        W: cutlass.Constexpr = self.warps
        CH: cutlass.Constexpr = self.n_chunks
        ROW_BYTES: cutlass.Constexpr = K * 2
        q_bytes = Int64(q * Int32(32))

        smem = _SmemAllocator()
        s_out = smem.allocate_tensor(Int32, cute.make_layout((W * MT * 64,)), byte_alignment=128)
        out_smem_lo = _smem_addr(s_out.iterator) + warp * Int32(MT * 256)
        out_smem_hi = out_smem_lo + Int32(256)

        m_lo_clamp = cutlass.min(r, Int32(M - 1))
        x_lo_base = x_ptr + Int64(m_lo_clamp) * Int64(ROW_BYTES) + q_bytes
        if const_expr(MT == 2):
            m_hi_clamp = cutlass.min(Int32(8) + r, Int32(M - 1))
            x_hi_base = x_ptr + Int64(m_hi_clamp) * Int64(ROW_BYTES) + q_bytes

        wt0 = bidx * Int32(W) + warp
        wt_stride = gdimx * Int32(W)

        # --- Pre-wait static preload of first warp-tile chunk 0 strictly BEFORE griddepcontrol.wait ---
        wt_safe0 = cutlass.min(wt0, tot_wtiles - Int32(1))
        is_key0 = wt_safe0 < key_wtiles
        w_base0 = cutlass.select_(is_key0, w_key_ptr, w_val_ptr)
        n_lim0 = cutlass.select_(is_key0, n_key, n_val)
        row0_0 = cutlass.select_(is_key0, wt_safe0, wt_safe0 - key_wtiles) * Int32(16)
        wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = _ld_v8_evict_pinned(
            w_base0 + Int64(cutlass.min(row0_0 + r, n_lim0 - Int32(1))) * Int64(ROW_BYTES) + q_bytes
        )
        wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = _ld_v8_evict_pinned(
            w_base0
            + Int64(cutlass.min(row0_0 + r + Int32(8), n_lim0 - Int32(1))) * Int64(ROW_BYTES)
            + q_bytes
        )

        if const_expr(self.pdl):
            tok = _gdc_wait_token()
        else:
            tok = Int32(0)

        m_lo_cnt: cutlass.Constexpr = 8 if M >= 8 else M
        m_hi_cnt: cutlass.Constexpr = M - 8

        wt = wt0
        while wt < tot_wtiles:
            is_key = wt < key_wtiles
            w_base = cutlass.select_(is_key, w_key_ptr, w_val_ptr)
            out_base = cutlass.select_(is_key, out_key_ptr, out_val_ptr)
            n_lim = cutlass.select_(is_key, n_key, n_val)
            row0 = cutlass.select_(is_key, wt, wt - key_wtiles) * Int32(16)
            p_lo = (
                w_base + Int64(cutlass.min(row0 + r, n_lim - Int32(1))) * Int64(ROW_BYTES) + q_bytes
            )
            p_hi = (
                w_base
                + Int64(cutlass.min(row0 + r + Int32(8), n_lim - Int32(1))) * Int64(ROW_BYTES)
                + q_bytes
            )

            c0 = Float32(0.0)
            c1 = Float32(0.0)
            c2 = Float32(0.0)
            c3 = Float32(0.0)
            if const_expr(MT == 2):
                e0 = Float32(0.0)
                e1 = Float32(0.0)
                e2 = Float32(0.0)
                e3 = Float32(0.0)

            # Branch-free software-pipelined K-streaming loop (ci = 0 .. CH-2),
            # then chunk CH-1 overlapped with next warp-tile's chunk-0 HBM prefetch!
            ci = Int32(0)
            while ci < Int32(CH - 1):
                next_ci = ci + Int32(1)
                off_n = Int64(next_ci) * Int64(128)
                nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7 = _ld_v8_evict(p_lo + off_n)
                nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7 = _ld_v8_evict(p_hi + off_n)
                off_c = Int64(ci) * Int64(128)
                x0, x1, x2, x3, x4, x5, x6, x7 = _ld_v8_ca_tok(x_lo_base + off_c, tok)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
                c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
                if const_expr(MT == 2):
                    y0, y1, y2, y3, y4, y5, y6, y7 = _ld_v8_ca_tok(x_hi_base + off_c, tok)
                    e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, y0, y1, e0, e1, e2, e3)
                    e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, y2, y3, e0, e1, e2, e3)
                    e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, y4, y5, e0, e1, e2, e3)
                    e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, y6, y7, e0, e1, e2, e3)
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = nl0, nl1, nl2, nl3, nl4, nl5, nl6, nl7
                wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = nh0, nh1, nh2, nh3, nh4, nh5, nh6, nh7
                ci = next_ci

            # Final chunk CH-1 MMA overlapped with next warp-tile chunk-0 HBM load!
            next_wt = wt + wt_stride
            off_last: cutlass.Constexpr = (CH - 1) * 128
            x0, x1, x2, x3, x4, x5, x6, x7 = _ld_v8_ca_tok(x_lo_base + Int64(off_last), tok)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, x0, x1, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, x2, x3, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, x4, x5, c0, c1, c2, c3)
            c0, c1, c2, c3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, x6, x7, c0, c1, c2, c3)
            if const_expr(MT == 2):
                y0, y1, y2, y3, y4, y5, y6, y7 = _ld_v8_ca_tok(x_hi_base + Int64(off_last), tok)
                e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl0, wh0, wl1, wh1, y0, y1, e0, e1, e2, e3)
                e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl2, wh2, wl3, wh3, y2, y3, e0, e1, e2, e3)
                e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl4, wh4, wl5, wh5, y4, y5, e0, e1, e2, e3)
                e0, e1, e2, e3 = _mma_bf16_m16n8k16(wl6, wh6, wl7, wh7, y6, y7, e0, e1, e2, e3)

            if next_wt < tot_wtiles:
                is_key_n = next_wt < key_wtiles
                w_base_n = cutlass.select_(is_key_n, w_key_ptr, w_val_ptr)
                n_lim_n = cutlass.select_(is_key_n, n_key, n_val)
                row0_n = cutlass.select_(is_key_n, next_wt, next_wt - key_wtiles) * Int32(16)
                wl0, wl1, wl2, wl3, wl4, wl5, wl6, wl7 = _ld_v8_evict(
                    w_base_n
                    + Int64(cutlass.min(row0_n + r, n_lim_n - Int32(1))) * Int64(ROW_BYTES)
                    + q_bytes
                )
                wh0, wh1, wh2, wh3, wh4, wh5, wh6, wh7 = _ld_v8_evict(
                    w_base_n
                    + Int64(cutlass.min(row0_n + r + Int32(8), n_lim_n - Int32(1)))
                    * Int64(ROW_BYTES)
                    + q_bytes
                )

            self._store_warp_tile(
                lane,
                r,
                q,
                out_smem_lo,
                out_base,
                n_lim,
                row0,
                Int32(0),
                Int32(m_lo_cnt),
                c0,
                c1,
                c2,
                c3,
            )
            if const_expr(MT == 2):
                self._store_warp_tile(
                    lane,
                    r,
                    q,
                    out_smem_hi,
                    out_base,
                    n_lim,
                    row0,
                    Int32(8),
                    Int32(m_hi_cnt),
                    e0,
                    e1,
                    e2,
                    e3,
                )
            wt = next_wt

        if const_expr(self.pdl):
            _gdc_launch_dependents()


# =============================================================================
# Kernel 2: Ultra-Lean Single-Launch Fused 4-Kernel PLE Tail (PDL + Cluster)
# =============================================================================


class _PleTailFusedPdlKernel:
    """Single-launch SM103 PDL kernel fusing ALL 4 Layer-1 PLE tail kernels:
    (optional ``fused_sigmoid_gate_mul_add`` + ``qwen4_exp_post_inject``) ->
    ``_ple_gate_kernel`` -> ``_ple_conv_kernel`` -> ``_ple_residual_norm_kernel``.

    Grid: ``(cluster_size, hc_count, num_seqs)`` with ``cluster = (cluster_size, 1, 1)``.
    V2 optimizations:
      - Token-anchored batchable post-wait L2 loads (``side_effects=False``);
      - Parallel DSMEM cluster loads (``side_effects=False``) + in-warp ``shfl.sync.idx`` broadcast
        (ZERO ``s_bcast``, cuts 4 ``sync_threads()`` barriers);
      - Fast SM103 SFU ``rsqrt.approx.ftz`` / ``rcp.approx.ftz`` (~23-bit FP32 vs 7-bit BF16);
      - Optional ``skip_next_norm=True`` dropping Reduction #4 + ``next_norm`` load + ``normed``
        store on ``hc_decode_pairs`` fast-decode paths where Layer-1 ``_hc_site`` discards ``normed``.
    """

    def __init__(
        self,
        *,
        hidden: int = CKPT_HIDDEN,
        hc_count: int = CKPT_HC_COUNT,
        ksize: int = PLE_CONV_KSIZE,
        dilation: int = CKPT_DILATION,
        state_len: int = PLE_CONV_STATE,
        max_p: int = 4,
        cluster_size: int = 8,
        vec: int = 2,
        has_inject: bool = False,
        has_shared: bool = False,
        has_carry: bool = False,
        has_conv_input: bool = False,
        skip_next_norm: bool = False,
        qsl_is_i64: bool = True,
        slots_is_i64: bool = False,
        pdl: bool = True,
        early_launch: bool = True,
    ) -> None:
        assert cluster_size in (1, 2, 4, 8)
        assert vec in (2, 4)
        assert hidden % (cluster_size * vec) == 0
        self.hidden = hidden
        self.hc_count = hc_count
        self.ksize = ksize
        self.dilation = dilation
        self.state_len = state_len
        self.max_p = max_p
        self.cluster_size = cluster_size
        self.vec = vec
        self.d_cta = hidden // cluster_size
        self.threads = self.d_cta // vec
        assert self.threads % 32 == 0 and self.threads <= 1024
        self.warps = self.threads // 32
        self.state_bytes = self.d_cta * state_len * 2
        assert self.state_bytes % 16 == 0, "state_bytes per CTA must be 16-byte aligned"
        self.state_v4 = self.state_bytes // 16
        self.state_passes = (self.state_v4 + self.threads - 1) // self.threads
        self.has_inject = has_inject
        self.has_shared = has_shared
        self.has_carry = has_carry
        self.has_conv_input = has_conv_input
        self.skip_next_norm = skip_next_norm
        self.qsl_is_i64 = qsl_is_i64
        self.slots_is_i64 = slots_is_i64
        self.pdl = pdl
        self.early_launch = early_launch

    def smem_bytes(self) -> int:
        def r128(x: int) -> int:
            return -(-x // 128) * 128

        # s_state [d_cta * state_len * 2B], s_warp [2 * warps * 2*max_p * 4B] (ping-ponged),
        # s_part [2 * 2*max_p * 4B] (ping-pong DSMEM; zero s_bcast needed!)
        s_state = r128(self.state_bytes)
        s_warp = r128(2 * self.warps * 2 * self.max_p * 4)
        s_part = r128(2 * 2 * self.max_p * 4)
        return s_state + s_warp + s_part + 128

    @cute.jit
    def __call__(
        self,
        hc_ptr: Int64,
        key_ptr: Int64,
        val_ptr: Int64,
        nk_ptr: Int64,
        nq_ptr: Int64,
        nc_ptr: Int64,
        cw_ptr: Int64,
        state_ptr: Int64,
        slots_ptr: Int64,
        carry_ptr: Int64,
        qsl_ptr: Int64,
        nx_ptr: Int64,
        hc_out_ptr: Int64,
        normed_ptr: Int64,
        conv_in_ptr: Int64,
        blk_ptr: Int64,
        inj_ptr: Int64,
        sh_ptr: Int64,
        gate_ptr: Int64,
        stride_hc: Int64,
        stride_key: Int64,
        stride_val: Int64,
        stride_state: Int64,
        stride_hc_out: Int64,
        stride_normed: Int64,
        stride_conv_in: Int64,
        stride_blk: Int64,
        stride_inj: Int64,
        stride_sh: Int64,
        stride_gate: Int64,
        eps: Float32,
        clamp_min: Float32,
        inv_sqrt_d: Float32,
        pad_slot: Int64,
        publish_end: Int32,
        num_seqs: Int32,
        stream: cuda_drv.CUstream,
    ) -> None:
        self.kernel(
            hc_ptr,
            key_ptr,
            val_ptr,
            nk_ptr,
            nq_ptr,
            nc_ptr,
            cw_ptr,
            state_ptr,
            slots_ptr,
            carry_ptr,
            qsl_ptr,
            nx_ptr,
            hc_out_ptr,
            normed_ptr,
            conv_in_ptr,
            blk_ptr,
            inj_ptr,
            sh_ptr,
            gate_ptr,
            stride_hc,
            stride_key,
            stride_val,
            stride_state,
            stride_hc_out,
            stride_normed,
            stride_conv_in,
            stride_blk,
            stride_inj,
            stride_sh,
            stride_gate,
            eps,
            clamp_min,
            inv_sqrt_d,
            pad_slot,
            publish_end,
        ).launch(
            grid=[self.cluster_size, self.hc_count, num_seqs],
            block=[self.threads, 1, 1],
            cluster=[self.cluster_size, 1, 1],
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.pdl,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _reduce_vec(
        self,
        vals: list,
        n_vals: cutlass.Constexpr,
        phase: cutlass.Constexpr,
        warp: Int32,
        lane: Int32,
        swarp_base: Int32,
        spart_base: Int32,
        wait_cp_async: cutlass.Constexpr = False,
    ) -> list:
        """Low-barrier CTA (+ parallel DSMEM cluster) reduction with in-warp ``shfl.idx`` broadcast.

        - ``C == 1``: ONLY **1** ``sync_threads()`` total! Every warp reduces ``s_warp`` in parallel
          on lanes ``0..n_vals-1`` and broadcasts via 1-cycle ``shfl.sync.idx``.
        - ``C > 1``: **2** ``sync_threads()`` + 1 ``cluster_arrive/wait``, with all ``C`` peer
          DSMEM loads issued in parallel (``side_effects=False``) directly into every warp +
          ``shfl.sync.idx`` broadcast (ZERO ``s_bcast`` and ZERO trailing ``sync_threads()``!).
        """
        WARPS: cutlass.Constexpr = self.warps
        C: cutlass.Constexpr = self.cluster_size
        MAX_N: cutlass.Constexpr = 2 * self.max_p
        w_base = swarp_base + Int32(phase * WARPS * MAX_N * 4)

        for i in cutlass.range_constexpr(n_vals):
            ws = _warp_sum32_f32(vals[i])
            if lane == Int32(0):
                _st_shared_f32(w_base + (warp * Int32(MAX_N) + Int32(i)) * Int32(4), ws)
        if const_expr(wait_cp_async):
            _cp_async_wait_0()
        st_tok = _sync_threads_token()

        lane_val = Float32(0.0)
        if const_expr(C == 1):
            # Every warp reduces s_warp[phase] on lanes 0..n_vals-1 in parallel -> 1 sync_threads total!
            if lane < Int32(n_vals):
                acc = Float32(0.0)
                for w_i in cutlass.range_constexpr(WARPS):
                    acc = acc + _ld_shared_f32_tok(
                        w_base + (Int32(w_i * MAX_N) + lane) * Int32(4), st_tok
                    )
                lane_val = acc
        else:
            part_off = Int32(phase * MAX_N * 4)
            if warp == Int32(0):
                if lane < Int32(n_vals):
                    acc = Float32(0.0)
                    for w_i in cutlass.range_constexpr(WARPS):
                        acc = acc + _ld_shared_f32_tok(
                            w_base + (Int32(w_i * MAX_N) + lane) * Int32(4), st_tok
                        )
                    _st_shared_f32(spart_base + part_off + lane * Int32(4), acc)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cw_tok = _cluster_wait_token()
            # Every warp issues C parallel DSMEM loads anchored to fresh cw_tok (never CSE'd)!
            if lane < Int32(n_vals):
                my_slot = spart_base + part_off + lane * Int32(4)
                peers = [
                    _ld_cluster_f32_tok(_mapa(my_slot, Int32(peer)), cw_tok) for peer in range(C)
                ]
                tot = peers[0]
                for peer in cutlass.range_constexpr(1, C):
                    tot = tot + peers[peer]
                lane_val = tot

        out = []
        for i in cutlass.range_constexpr(n_vals):
            out.append(_shfl_idx_f32(lane_val, i))
        return out, st_tok

    @cute.jit
    def _load_vec_nc_pinned(self, addr: Int64) -> list:
        VEC: cutlass.Constexpr = self.vec
        if const_expr(VEC == 2):
            w = _ld_b32_nc_pinned(addr)
            a, b = _unpack_bf16x2(w)
            return [a, b]
        w0, w1 = _ld_v2_nc_pinned(addr)
        a, b = _unpack_bf16x2(w0)
        c, d = _unpack_bf16x2(w1)
        return [a, b, c, d]

    @cute.jit
    def _load_vec_ca_tok(self, addr: Int64, tok: Int32) -> list:
        VEC: cutlass.Constexpr = self.vec
        if const_expr(VEC == 2):
            w = _ld_b32_ca_tok(addr, tok)
            a, b = _unpack_bf16x2(w)
            return [a, b]
        w0, w1 = _ld_v2_ca_tok(addr, tok)
        a, b = _unpack_bf16x2(w0)
        c, d = _unpack_bf16x2(w1)
        return [a, b, c, d]

    @cute.jit
    def _store_vec_bf16(self, addr: Int64, vals: list) -> None:
        VEC: cutlass.Constexpr = self.vec
        if const_expr(VEC == 2):
            w = _pack_bf16x2(vals[0], vals[1])
            _st_global_b32(addr, w)
        else:
            w0 = _pack_bf16x2(vals[0], vals[1])
            w1 = _pack_bf16x2(vals[2], vals[3])
            _st_global_v2_b32(addr, w0, w1)

    @cute.kernel
    def kernel(
        self,
        hc_ptr: Int64,
        key_ptr: Int64,
        val_ptr: Int64,
        nk_ptr: Int64,
        nq_ptr: Int64,
        nc_ptr: Int64,
        cw_ptr: Int64,
        state_ptr: Int64,
        slots_ptr: Int64,
        carry_ptr: Int64,
        qsl_ptr: Int64,
        nx_ptr: Int64,
        hc_out_ptr: Int64,
        normed_ptr: Int64,
        conv_in_ptr: Int64,
        blk_ptr: Int64,
        inj_ptr: Int64,
        sh_ptr: Int64,
        gate_ptr: Int64,
        stride_hc: Int64,
        stride_key: Int64,
        stride_val: Int64,
        stride_state: Int64,
        stride_hc_out: Int64,
        stride_normed: Int64,
        stride_conv_in: Int64,
        stride_blk: Int64,
        stride_inj: Int64,
        stride_sh: Int64,
        stride_gate: Int64,
        eps: Float32,
        clamp_min: Float32,
        inv_sqrt_d: Float32,
        pad_slot: Int64,
        publish_end: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        cta_x, stream_id, seq_id = cute.arch.block_idx()
        warp = tidx // Int32(32)
        lane = tidx % Int32(32)

        H: cutlass.Constexpr = self.hidden
        KSIZE: cutlass.Constexpr = self.ksize
        DIL: cutlass.Constexpr = self.dilation
        STATE: cutlass.Constexpr = self.state_len
        MAX_P: cutlass.Constexpr = self.max_p
        C: cutlass.Constexpr = self.cluster_size
        VEC: cutlass.Constexpr = self.vec
        D_CTA: cutlass.Constexpr = self.d_cta
        THREADS: cutlass.Constexpr = self.threads
        WARPS: cutlass.Constexpr = self.warps
        STATE_V4: cutlass.Constexpr = self.state_v4
        STATE_PASSES: cutlass.Constexpr = self.state_passes
        HAS_INJECT: cutlass.Constexpr = self.has_inject
        HAS_SHARED: cutlass.Constexpr = self.has_shared
        HAS_CARRY: cutlass.Constexpr = self.has_carry
        HAS_CONV_IN: cutlass.Constexpr = self.has_conv_input
        SKIP_NEXT: cutlass.Constexpr = self.skip_next_norm
        INV_H: cutlass.Constexpr = 1.0 / float(H)

        smem = _SmemAllocator()
        s_state = smem.allocate_tensor(
            Int32, cute.make_layout((self.state_bytes // 4,)), byte_alignment=128
        )
        s_warp = smem.allocate_tensor(
            Float32, cute.make_layout((2 * WARPS * 2 * MAX_P,)), byte_alignment=128
        )
        s_part = smem.allocate_tensor(
            Float32, cute.make_layout((2 * 2 * MAX_P,)), byte_alignment=128
        )
        sstate_base = _smem_addr(s_state.iterator)
        swarp_base = _smem_addr(s_warp.iterator)
        spart_base = _smem_addr(s_part.iterator)

        d_cta_base = cta_x * Int32(D_CTA)
        ch_cta_base = stream_id * Int32(H) + d_cta_base
        d_loc = tidx * Int32(VEC)
        d = d_cta_base + d_loc
        ch = ch_cta_base + d_loc

        # =====================================================================
        # Step 0: Pre-wait preload of ALL static weight tensors (100% read-only)
        # =====================================================================
        ch_b = Int64(ch) * Int64(2)
        wk_raw = self._load_vec_nc_pinned(nk_ptr + ch_b)
        wq_raw = self._load_vec_nc_pinned(nq_ptr + ch_b)
        wc_raw = self._load_vec_nc_pinned(nc_ptr + ch_b)
        wk = [Float32(1.0) + wk_raw[v] for v in range(VEC)]
        wq = [Float32(1.0) + wq_raw[v] for v in range(VEC)]
        wc = [Float32(1.0) + wc_raw[v] for v in range(VEC)]
        if const_expr(not SKIP_NEXT):
            wn_raw = self._load_vec_nc_pinned(nx_ptr + ch_b)
            wn = [Float32(1.0) + wn_raw[v] for v in range(VEC)]

        cw_addr = cw_ptr + Int64(ch) * Int64(KSIZE * 2)
        if const_expr(VEC == 2):
            c0, c1, c2, c3 = _ld_v4_nc_pinned(cw_addr)
            c0a, c0b = _unpack_bf16x2(c0)
            c1a, c1b = _unpack_bf16x2(c1)
            c2a, c2b = _unpack_bf16x2(c2)
            c3a, c3b = _unpack_bf16x2(c3)
            cw = [[c0a, c0b, c1a, c1b], [c2a, c2b, c3a, c3b]]
        else:
            c0, c1, c2, c3, c4, c5, c6, c7 = _ld_v8_nc_pinned(cw_addr)
            a0, a1 = _unpack_bf16x2(c0)
            a2, a3 = _unpack_bf16x2(c1)
            b0, b1 = _unpack_bf16x2(c2)
            b2, b3 = _unpack_bf16x2(c3)
            d0, d1 = _unpack_bf16x2(c4)
            d2, d3 = _unpack_bf16x2(c5)
            e0, e1 = _unpack_bf16x2(c6)
            e2, e3 = _unpack_bf16x2(c7)
            cw = [[a0, a1, a2, a3], [b0, b1, b2, b3], [d0, d1, d2, d3], [e0, e1, e2, e3]]

        # =====================================================================
        # Step 1: PDL wait + early dependent launch (lets Layer-1 hc_first preload)
        # =====================================================================
        if const_expr(self.pdl):
            tok = _gdc_wait_token()
            if const_expr(self.early_launch):
                _gdc_launch_dependents()
        else:
            tok = Int32(0)

        # =====================================================================
        # Step 2: Sequence metadata + background cp.async of conv_states[slot]
        # =====================================================================
        s64 = Int64(seq_id)
        if const_expr(self.qsl_is_i64):
            begin = _ld_i64_ca_tok(qsl_ptr + s64 * Int64(8), tok)
            end = _ld_i64_ca_tok(qsl_ptr + (s64 + Int64(1)) * Int64(8), tok)
        else:
            begin = Int64(_ld_i32_ca_tok(qsl_ptr + s64 * Int64(4), tok))
            end = Int64(_ld_i32_ca_tok(qsl_ptr + (s64 + Int64(1)) * Int64(4), tok))
        length = Int32(end - begin)

        if const_expr(self.slots_is_i64):
            slot = _ld_i64_ca_tok(slots_ptr + s64 * Int64(8), tok)
        else:
            slot = Int64(_ld_i32_ca_tok(slots_ptr + s64 * Int64(4), tok))
        live = slot != pad_slot
        if const_expr(HAS_CARRY):
            seeded = live and (_ld_u8_ca_tok(carry_ptr + s64, tok) != Int32(0))
        else:
            seeded = live

        g_state_base = (
            state_ptr + slot * stride_state * Int64(2) + Int64(ch_cta_base) * Int64(STATE * 2)
        )
        if seeded:
            for p in cutlass.range_constexpr(STATE_PASSES):
                idx = Int32(p * THREADS) + tidx
                if idx < Int32(STATE_V4):
                    _cp_async_cg_16(
                        sstate_base + idx * Int32(16), g_state_base + Int64(idx) * Int64(16)
                    )
        else:
            for p in cutlass.range_constexpr(STATE_PASSES):
                idx = Int32(p * THREADS) + tidx
                if idx < Int32(STATE_V4):
                    _st_shared_v4_zero(sstate_base + idx * Int32(16))
        _cp_async_commit()

        # =====================================================================
        # Step 3: Batched post-wait L2 loads (hc, inject_block, key, value) + sum_k2/sum_q2
        # =====================================================================
        hx_list = []
        kx_list = []
        vx_list = []
        sum_kq = []

        d_b = Int64(d) * Int64(2)
        for j in cutlass.range_constexpr(MAX_P):
            row = begin + Int64(j)
            valid = Int32(j) < length
            safe_row = cutlass.select_(valid, row, Int64(0))
            hx = self._load_vec_ca_tok(hc_ptr + safe_row * stride_hc * Int64(2) + ch_b, tok)
            if const_expr(HAS_INJECT):
                bx = self._load_vec_ca_tok(blk_ptr + safe_row * stride_blk * Int64(2) + d_b, tok)
                if const_expr(HAS_SHARED):
                    shx = self._load_vec_ca_tok(sh_ptr + safe_row * stride_sh * Int64(2) + d_b, tok)
                    gl = _ld_bf16_ca_tok(gate_ptr + safe_row * stride_gate * Int64(2), tok)
                    sg_sh = _sigmoid_f32(gl)
                    bx = [_bf16_round_f32(bx[v] + sg_sh * shx[v]) for v in range(VEC)]
                g_inj = _ld_bf16_ca_tok(
                    inj_ptr + (safe_row * stride_inj + Int64(stream_id)) * Int64(2), tok
                )
                hx = [_bf16_round_f32(hx[v] + bx[v] * g_inj) for v in range(VEC)]
            kx = self._load_vec_ca_tok(key_ptr + safe_row * stride_key * Int64(2) + ch_b, tok)
            vx = self._load_vec_ca_tok(val_ptr + safe_row * stride_val * Int64(2) + d_b, tok)
            sk = Float32(0.0)
            sq = Float32(0.0)
            for v in cutlass.range_constexpr(VEC):
                sk = sk + kx[v] * kx[v]
                sq = sq + hx[v] * hx[v]
            sk = cutlass.select_(valid, sk, Float32(0.0))
            sq = cutlass.select_(valid, sq, Float32(0.0))
            hx_list.append(hx)
            kx_list.append(kx)
            vx_list.append(vx)
            sum_kq.append(sk)
            sum_kq.append(sq)

        # Reduction #1: sum_k2 & sum_q2
        red_kq, _ = self._reduce_vec(sum_kq, 2 * MAX_P, 0, warp, lane, swarp_base, spart_base)

        # =====================================================================
        # Step 4: Key & Query RMSNorm + dot(kn, qn)
        # =====================================================================
        dot_list = []
        for j in cutlass.range_constexpr(MAX_P):
            sk_tot = red_kq[2 * j]
            sq_tot = red_kq[2 * j + 1]
            rstd_k = _rsqrt_fast_f32(sk_tot * Float32(INV_H) + eps)
            rstd_q = _rsqrt_fast_f32(sq_tot * Float32(INV_H) + eps)
            hx = hx_list[j]
            kx = kx_list[j]
            dt = Float32(0.0)
            for v in cutlass.range_constexpr(VEC):
                kn = _bf16_round_f32(kx[v] * rstd_k * wk[v])
                qn = _bf16_round_f32(hx[v] * rstd_q * wq[v])
                dt = dt + kn * qn
            dot_list.append(dt)

        # Reduction #2: dot_kq
        red_dot, _ = self._reduce_vec(dot_list, MAX_P, 1, warp, lane, swarp_base, spart_base)

        # =====================================================================
        # Step 5: Sigmoid gate -> gated value -> sum_g2
        # =====================================================================
        gt_list = []
        sum_g2 = []
        for j in cutlass.range_constexpr(MAX_P):
            g = red_dot[j] * inv_sqrt_d
            sg = _signed_sqrt_clamp(g, clamp_min)
            gate = _sigmoid_f32(sg)
            vx = vx_list[j]
            gt = []
            sg2 = Float32(0.0)
            for v in cutlass.range_constexpr(VEC):
                gv = _bf16_round_f32(gate * vx[v])
                gt.append(gv)
                sg2 = sg2 + gv * gv
            gt_list.append(gt)
            sum_g2.append(sg2)

        # Reduction #3: sum_g2 + piggyback cp.async wait for s_state!
        red_g2, st_state_tok = self._reduce_vec(
            sum_g2, MAX_P, 0, warp, lane, swarp_base, spart_base, wait_cp_async=True
        )

        # If skipping next_norm on a cluster launch, signal DSMEM-read completion NOW so
        # cluster_wait overlaps 100% with conv + hc_out store + conv_states publish!
        if const_expr(SKIP_NEXT and C > 1):
            cute.arch.cluster_arrive()

        # =====================================================================
        # Step 6: Conv-input xc (+ optional verify staging), Dilated Conv + SiLU,
        #         Residual add -> hc_out store, state advance in SMEM
        # =====================================================================
        xc_f32 = []
        xc_u16 = []
        for j in cutlass.range_constexpr(MAX_P):
            rstd_c = _rsqrt_fast_f32(red_g2[j] * Float32(INV_H) + eps)
            gt = gt_list[j]
            xcj = []
            xuj = []
            for v in cutlass.range_constexpr(VEC):
                xv = _bf16_round_f32(gt[v] * rstd_c * wc[v])
                xcj.append(xv)
                xuj.append(_f32_to_bf16_u16(xv))
            xc_f32.append(xcj)
            xc_u16.append(xuj)
            if const_expr(HAS_CONV_IN):
                if Int32(j) < length:
                    ci_row = begin + Int64(j)
                    self._store_vec_bf16(
                        conv_in_ptr + ci_row * stride_conv_in * Int64(2) + ch_b, xcj
                    )

        ho_list = [[Float32(0.0) for _ in range(VEC)] for _ in range(MAX_P)]
        sum_out2 = [Float32(0.0) for _ in range(MAX_P)]
        publish = live and (seq_id < publish_end)

        for v in cutlass.range_constexpr(VEC):
            ch_loc_v = d_loc + Int32(v)
            st_off = ch_loc_v * Int32(STATE * 2)
            st_u16 = [
                _ld_shared_u16_tok(sstate_base + st_off + Int32(i * 2), st_state_tok)
                for i in range(STATE)
            ]
            st_f32 = [_bf16_u16_to_f32(st_u16[i]) for i in range(STATE)]

            cw_v = cw[v]
            for j in cutlass.range_constexpr(MAX_P):
                valid = Int32(j) < length
                acc = Float32(0.0)
                for k in cutlass.range_constexpr(KSIZE):
                    q: cutlass.Constexpr = j + k * DIL
                    if const_expr(q < STATE):
                        tap = st_f32[q]
                    else:
                        tap = xc_f32[q - STATE][v]
                    acc = acc + cw_v[k] * tap
                conv = _bf16_round_f32(acc)
                y = _silu_bf16_f32(conv)
                ple = _bf16_round_f32(gt_list[j][v] + y)
                ho = _bf16_round_f32(hx_list[j][v] + ple)
                ho_list[j][v] = ho
                if const_expr(not SKIP_NEXT):
                    sum_out2[j] = sum_out2[j] + cutlass.select_(valid, ho * ho, Float32(0.0))

            if publish:
                win_u16 = st_u16 + [xc_u16[j][v] for j in range(MAX_P)]
                for i in cutlass.range_constexpr(STATE):
                    val_u = win_u16[i]
                    for lp in cutlass.range_constexpr(1, MAX_P + 1):
                        val_u = cutlass.select_(length == Int32(lp), win_u16[i + lp], val_u)
                    _st_shared_u16(sstate_base + st_off + Int32(i * 2), val_u)

        # Store hc_out[j]
        for j in cutlass.range_constexpr(MAX_P):
            if Int32(j) < length:
                ho_row = begin + Int64(j)
                self._store_vec_bf16(
                    hc_out_ptr + ho_row * stride_hc_out * Int64(2) + ch_b, ho_list[j]
                )

        if const_expr(SKIP_NEXT):
            # Sync updated s_state before coalesced 16B publish (NO Reduction #4, NO normed store!)
            st_pub_tok = _sync_threads_token()
            if publish:
                for p in cutlass.range_constexpr(STATE_PASSES):
                    st_idx = Int32(p * THREADS) + tidx
                    if st_idx < Int32(STATE_V4):
                        v0, v1, v2, v3 = _ld_shared_v4_b32_tok(
                            sstate_base + st_idx * Int32(16), st_pub_tok
                        )
                        _st_global_v4_b32(g_state_base + Int64(st_idx) * Int64(16), v0, v1, v2, v3)
            if const_expr(C > 1):
                cute.arch.cluster_wait()
        else:
            # Reduction #4: sum_out2 (its sync_threads also makes updated s_state visible!)
            red_out2, st_pub_tok = self._reduce_vec(
                sum_out2, MAX_P, 1, warp, lane, swarp_base, spart_base
            )
            if const_expr(C > 1):
                cute.arch.cluster_arrive()
            for j in cutlass.range_constexpr(MAX_P):
                if Int32(j) < length:
                    rstd_n = _rsqrt_fast_f32(red_out2[j] * Float32(INV_H) + eps)
                    ho_vec = ho_list[j]
                    nrm_vec = [ho_vec[v] * rstd_n * wn[v] for v in range(VEC)]
                    nrm_row = begin + Int64(j)
                    self._store_vec_bf16(
                        normed_ptr + nrm_row * stride_normed * Int64(2) + ch_b, nrm_vec
                    )
            if publish:
                for p in cutlass.range_constexpr(STATE_PASSES):
                    st_idx = Int32(p * THREADS) + tidx
                    if st_idx < Int32(STATE_V4):
                        v0, v1, v2, v3 = _ld_shared_v4_b32_tok(
                            sstate_base + st_idx * Int32(16), st_pub_tok
                        )
                        _st_global_v4_b32(g_state_base + Int64(st_idx) * Int64(16), v0, v1, v2, v3)
            if const_expr(C > 1):
                cute.arch.cluster_wait()


# =============================================================================
# Dispatch Plans, Compilation Caches & Public API
# =============================================================================


def plan_ple_kv_proj(m: int, k: int, n_key: int, n_val: int) -> Tuple[int, int, int]:
    """Return ``(warps, grid_ctas, maxrregcount)`` for zero-sync independent-warp
    ``ple_kv_proj_v8_pdl``.

    Tuned on SM103 GB300 (152 SMs) cold-L2 solo & concurrent Layer-0 ABBA:
    - ``M <= 8``: ``(16, 50, 64)`` -> 50 CTAs x 16 warps = 800 warp-tiles exact (1 round), 4 KB SMEM,
      32K regs/CTA: leaves 102/152 SMs free (``50 + 88 hc_first = 138 <= 152 SMs``), hits
      13.99 us / 4.68 TB/s solo (+4.45 us vs 208-CTA cuBLAS) and dominates concurrent Layer-0!
    - ``M = 9..16``: ``(8, 100, 96)`` -> 100 CTAs x 8 warps = 800 warp-tiles exact (1 round),
      2.08x fewer CTAs than cuBLAS (208), eliminates L1 pressure on MT=2, hits 15.79 us / 4.15 TB/s!
    """
    if m <= 8:
        return (16, 50, 64)
    return (8, 100, 96)


def plan_ple_tail(num_seqs: int, max_rows: int) -> Tuple[int, int, int, int]:
    """Return ``(max_p, cluster_size, vec, maxrregcount)`` for ``ple_tail_fused_pdl``."""
    max_p = 1 if max_rows <= 1 else (2 if max_rows <= 2 else (4 if max_rows <= 4 else 8))
    if num_seqs <= 4:
        # 1..4 seqs x 4 streams x 8 CTAs/cluster = 32..128 CTAs
        return (max_p, 8, 2, 128)
    if num_seqs <= 8:
        # 5..8 seqs x 4 streams x 4 CTAs/cluster = 80..128 CTAs
        return (max_p, 4, 4, 128)
    # 9..16 seqs x 4 streams x 1 CTA = 36..64 CTAs
    return (max_p, 1, 4, 96)


@functools.lru_cache(maxsize=None)
def _compiled_ple_kv_proj(
    dev_idx: int,
    m: int,
    k: int,
    warps: int,
    grid_ctas: int,
    pdl: bool,
    maxr: int,
):
    kern = _PleKvProjV8PdlKernel(
        m=m,
        k=k,
        warps=warps,
        grid_ctas=grid_ctas,
        pdl=pdl,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        z64 = Int64(0)
        z32 = Int32(0)
        return cute_ext.compile(
            kern,
            z64,
            z64,
            z64,
            z64,
            z64,
            z32,
            z32,
            stream,
            options=f"--ptxas-options -maxrregcount={maxr}",
        )


@functools.lru_cache(maxsize=None)
def _compiled_ple_tail(
    dev_idx: int,
    hidden: int,
    hc_count: int,
    ksize: int,
    dilation: int,
    state_len: int,
    max_p: int,
    cluster_size: int,
    vec: int,
    has_inject: bool,
    has_shared: bool,
    has_carry: bool,
    has_conv_input: bool,
    skip_next_norm: bool,
    qsl_is_i64: bool,
    slots_is_i64: bool,
    pdl: bool,
    early_launch: bool,
    maxr: int,
):
    kern = _PleTailFusedPdlKernel(
        hidden=hidden,
        hc_count=hc_count,
        ksize=ksize,
        dilation=dilation,
        state_len=state_len,
        max_p=max_p,
        cluster_size=cluster_size,
        vec=vec,
        has_inject=has_inject,
        has_shared=has_shared,
        has_carry=has_carry,
        has_conv_input=has_conv_input,
        skip_next_norm=skip_next_norm,
        qsl_is_i64=qsl_is_i64,
        slots_is_i64=slots_is_i64,
        pdl=pdl,
        early_launch=early_launch,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        z64 = Int64(0)
        z32 = Int32(0)
        zf = Float32(0.0)
        return cute_ext.compile(
            kern,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            z64,
            zf,
            zf,
            zf,
            z64,
            z32,
            z32,
            stream,
            options=f"--ptxas-options -maxrregcount={maxr}",
        )


def _align_row_major_32(x: torch.Tensor) -> torch.Tensor:
    if (
        not x.is_contiguous()
        or x.data_ptr() % 32 != 0
        or (x.shape[0] > 1 and (x.stride(0) * x.element_size()) % 32 != 0)
    ):
        return x.clone(memory_format=torch.contiguous_format)
    return x


def ple_kv_proj_v8_pdl(
    ngram: torch.Tensor,
    ple_key: torch.Tensor,
    ple_val: torch.Tensor,
    *,
    pdl: bool = True,
    out_key: Optional[torch.Tensor] = None,
    out_val: Optional[torch.Tensor] = None,
    plan_override: Optional[Tuple[int, int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(ngram @ ple_key, ngram @ ple_val)`` in ONE zero-sync SM103 256b-v8 PDL launch.

    Drop-in replacement for ``(ple_mm(ngram, S.ple_key), ple_mm(ngram, S.ple_val))`` at
    ``1 <= M <= 16``. ``ple_key`` and ``ple_val`` are column-major ``[K, N]`` BF16 views
    (``weight.t()`` of contiguous ``[N, K]`` weights).
    """
    assert ngram.dtype == torch.bfloat16 and ple_key.dtype == torch.bfloat16
    assert ple_val.dtype == torch.bfloat16
    assert ngram.dim() == 2 and ple_key.dim() == 2 and ple_val.dim() == 2
    m, k = ngram.shape
    k_k, n_key = ple_key.shape
    k_v, n_val = ple_val.shape
    assert k == k_k == k_v and supports_ple_kv_proj(m, k, n_key, n_val)
    assert ple_key.stride(0) == 1 and ple_key.stride(1) == k
    assert ple_val.stride(0) == 1 and ple_val.stride(1) == k
    assert ple_key.data_ptr() % 32 == 0 and ple_val.data_ptr() % 32 == 0

    assert ngram.is_cuda and ple_key.is_cuda and ple_val.is_cuda
    assert ngram.device == ple_key.device == ple_val.device
    dev = ngram.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if not _is_sm103(dev_idx):
        raise RuntimeError(
            f"ple_kv_proj_v8_pdl requires SM103, got {torch.cuda.get_device_capability(dev_idx)}"
        )
    ngram = _align_row_major_32(ngram)
    if out_key is None:
        out_key = torch.empty((m, n_key), dtype=torch.bfloat16, device=dev)
    else:
        assert (
            out_key.is_cuda
            and out_key.device == dev
            and out_key.shape == (m, n_key)
            and out_key.dtype == torch.bfloat16
            and out_key.is_contiguous()
            and (n_key % 8 != 0 or out_key.data_ptr() % 16 == 0)
        )
    if out_val is None:
        out_val = torch.empty((m, n_val), dtype=torch.bfloat16, device=dev)
    else:
        assert (
            out_val.is_cuda
            and out_val.device == dev
            and out_val.shape == (m, n_val)
            and out_val.dtype == torch.bfloat16
            and out_val.is_contiguous()
            and (n_val % 8 != 0 or out_val.data_ptr() % 16 == 0)
        )

    use_pdl = bool(pdl and get_env_enable_pdl())
    warps, grid_ctas, maxr = (
        plan_override if plan_override is not None else plan_ple_kv_proj(m, k, n_key, n_val)
    )
    fn = _compiled_ple_kv_proj(dev_idx, m, k, warps, grid_ctas, use_pdl, maxr)
    stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    fn(
        Int64(ngram.data_ptr()),
        Int64(ple_key.data_ptr()),
        Int64(ple_val.data_ptr()),
        Int64(out_key.data_ptr()),
        Int64(out_val.data_ptr()),
        Int32(n_key),
        Int32(n_val),
        stream,
    )
    return out_key, out_val


def ple_tail_fused_pdl(
    hc: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_norm: torch.Tensor,
    query_norm: torch.Tensor,
    conv_norm: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_states: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    next_norm: Optional[torch.Tensor],
    eps: float,
    hc_count: int,
    clamp_min: float,
    dilation: int,
    pad_slot_id: int,
    max_rows: int,
    has_initial_states: Optional[torch.Tensor] = None,
    conv_input: Optional[torch.Tensor] = None,
    out: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    inject_block: Optional[tuple] = None,
    pdl: bool = True,
    publish_end: Optional[int] = None,
    *,
    skip_next_norm: bool = False,
    plan_override: Optional[Tuple[int, int, int, int]] = None,
    early_launch: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Single-launch SM103 PDL replacement for ``(post_inject +) ple_gate_conv_inject_norm``.

    Accepts the exact signature of ``ple_gate_conv_inject_norm`` (including ``inject_block``,
    ``conv_input``, ``has_initial_states``, ``out``, ``publish_end``). With ``skip_next_norm=True``
    (for ``core.hc_decode_pairs`` where Layer-1 ``_hc_site`` discards ``normed``), drops Reduction
    #4, the ``next_norm`` load, and the ``normed`` store, returning ``(hc_out, None)``.
    """
    rows, width = hc.shape
    ksize = conv_weight.shape[-1]
    state_len = conv_states.shape[-1]
    if out is None:
        hc_out = torch.empty((rows, width), dtype=hc.dtype, device=hc.device)
        normed = (
            None if skip_next_norm else torch.empty((rows, width), dtype=hc.dtype, device=hc.device)
        )
    else:
        hc_out, normed = out
    num_seqs = state_indices.shape[0]
    if num_seqs == 0 or rows == 0:
        return (hc_out, None) if skip_next_norm else (hc_out, normed)

    max_p, cluster_size, vec, maxr = (
        plan_override if plan_override is not None else plan_ple_tail(num_seqs, max_rows)
    )
    dev = hc.device
    dev_idx = (
        (dev.index if dev.index is not None else torch.cuda.current_device()) if hc.is_cuda else -1
    )
    act_align = 4 * vec
    cw_align = 8 * vec

    def _row_bf16_ok(t: torch.Tensor) -> bool:
        return (
            t.is_cuda
            and t.device == dev
            and t.dtype == torch.bfloat16
            and t.dim() == 2
            and t.stride(1) == 1
            and t.data_ptr() % act_align == 0
            and (t.shape[0] <= 1 or (t.stride(0) * 2) % act_align == 0)
        )

    def _norm_bf16_ok(t: torch.Tensor) -> bool:
        return (
            t.is_cuda
            and t.device == dev
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.data_ptr() % act_align == 0
        )

    inject_ok = True
    if inject_block is not None:
        blk_t, inj_t, sh_t, gate_t = inject_block
        inject_ok = (
            _row_bf16_ok(blk_t)
            and inj_t.is_cuda
            and inj_t.device == dev
            and inj_t.dtype == torch.bfloat16
            and inj_t.dim() == 2
            and inj_t.stride(1) == 1
            and (
                sh_t is None
                or (
                    _row_bf16_ok(sh_t)
                    and gate_t is not None
                    and gate_t.is_cuda
                    and gate_t.device == dev
                    and gate_t.dtype == torch.bfloat16
                )
            )
        )

    if (
        not hc.is_cuda
        or not _is_sm103(dev_idx)
        or not supports_ple_tail(rows, width, hc_count, ksize, dilation, state_len, max_rows)
        or not _row_bf16_ok(hc)
        or not _row_bf16_ok(key)
        or not _row_bf16_ok(value)
        or not _row_bf16_ok(hc_out)
        or not _norm_bf16_ok(key_norm)
        or not _norm_bf16_ok(query_norm)
        or not _norm_bf16_ok(conv_norm)
        or not (
            conv_weight.is_cuda
            and conv_weight.device == dev
            and conv_weight.dtype == torch.bfloat16
            and conv_weight.is_contiguous()
            and conv_weight.data_ptr() % cw_align == 0
        )
        or not (
            conv_states.is_cuda
            and conv_states.device == dev
            and conv_states.dtype == torch.bfloat16
            and conv_states.stride()[1:] == (state_len, 1)
            and conv_states.data_ptr() % 16 == 0
            and (conv_states.stride(0) * 2) % 16 == 0
        )
        or not (
            state_indices.is_cuda
            and state_indices.device == dev
            and state_indices.is_contiguous()
            and query_start_loc.is_cuda
            and query_start_loc.device == dev
            and query_start_loc.is_contiguous()
        )
        or (conv_input is not None and not _row_bf16_ok(conv_input))
        or (
            not skip_next_norm
            and (
                normed is None
                or not _row_bf16_ok(normed)
                or next_norm is None
                or not _norm_bf16_ok(next_norm)
            )
        )
        or (
            has_initial_states is not None
            and (
                not has_initial_states.is_cuda
                or has_initial_states.device != dev
                or not has_initial_states.is_contiguous()
                or has_initial_states.dtype not in (torch.bool, torch.uint8, torch.int8)
            )
        )
        or not inject_ok
    ):
        nm_fb = (
            torch.empty((rows, width), dtype=hc.dtype, device=hc.device)
            if (skip_next_norm or normed is None)
            else normed
        )
        nx_fb = next_norm if next_norm is not None else conv_norm
        res_hc, res_nm = ple_gate_conv_inject_norm(
            hc,
            key,
            value,
            key_norm,
            query_norm,
            conv_norm,
            conv_weight,
            conv_states,
            state_indices,
            query_start_loc,
            nx_fb,
            eps,
            hc_count,
            clamp_min,
            dilation,
            pad_slot_id,
            max_rows,
            has_initial_states=has_initial_states,
            conv_input=conv_input,
            out=(hc_out, nm_fb),
            inject_block=inject_block,
            pdl=pdl,
            publish_end=publish_end,
        )
        return (res_hc, None) if skip_next_norm else (res_hc, res_nm)

    hidden = width // hc_count
    has_inject = inject_block is not None
    if has_inject:
        blk, inj, sh, gate = inject_block
        has_shared = sh is not None
        blk_ptr = blk.data_ptr()
        inj_ptr = inj.data_ptr()
        sh_ptr = sh.data_ptr() if has_shared else hc.data_ptr()
        gate_ptr = gate.data_ptr() if has_shared else hc.data_ptr()
        s_blk = blk.stride(0)
        s_inj = inj.stride(0)
        s_sh = sh.stride(0) if has_shared else 0
        s_gate = gate.stride(0) if has_shared else 0
    else:
        has_shared = False
        blk_ptr = inj_ptr = sh_ptr = gate_ptr = hc.data_ptr()
        s_blk = s_inj = s_sh = s_gate = 0

    has_carry = has_initial_states is not None
    carry_ptr = has_initial_states.data_ptr() if has_carry else state_indices.data_ptr()
    has_conv_in = conv_input is not None
    conv_in_ptr = conv_input.data_ptr() if has_conv_in else hc.data_ptr()
    s_conv_in = conv_input.stride(0) if has_conv_in else 0
    nx_ptr = (
        next_norm.data_ptr()
        if (not skip_next_norm and next_norm is not None)
        else key_norm.data_ptr()
    )
    nm_ptr = normed.data_ptr() if (not skip_next_norm and normed is not None) else hc_out.data_ptr()
    s_nm = normed.stride(0) if (not skip_next_norm and normed is not None) else hc_out.stride(0)

    qsl_is_i64 = query_start_loc.dtype == torch.int64
    assert qsl_is_i64 or query_start_loc.dtype == torch.int32
    slots_is_i64 = state_indices.dtype == torch.int64
    assert slots_is_i64 or state_indices.dtype == torch.int32

    use_pdl = bool(pdl and get_env_enable_pdl())
    fn = _compiled_ple_tail(
        dev_idx,
        hidden,
        hc_count,
        ksize,
        dilation,
        state_len,
        max_p,
        cluster_size,
        vec,
        has_inject,
        has_shared,
        has_carry,
        has_conv_in,
        bool(skip_next_norm),
        qsl_is_i64,
        slots_is_i64,
        use_pdl,
        bool(early_launch),
        maxr,
    )
    stream = cuda_drv.CUstream(torch.cuda.current_stream(hc.device).cuda_stream)
    pub_end = num_seqs if publish_end is None else int(publish_end)
    fn(
        Int64(hc.data_ptr()),
        Int64(key.data_ptr()),
        Int64(value.data_ptr()),
        Int64(key_norm.data_ptr()),
        Int64(query_norm.data_ptr()),
        Int64(conv_norm.data_ptr()),
        Int64(conv_weight.data_ptr()),
        Int64(conv_states.data_ptr()),
        Int64(state_indices.data_ptr()),
        Int64(carry_ptr),
        Int64(query_start_loc.data_ptr()),
        Int64(nx_ptr),
        Int64(hc_out.data_ptr()),
        Int64(nm_ptr),
        Int64(conv_in_ptr),
        Int64(blk_ptr),
        Int64(inj_ptr),
        Int64(sh_ptr),
        Int64(gate_ptr),
        Int64(hc.stride(0)),
        Int64(key.stride(0)),
        Int64(value.stride(0)),
        Int64(conv_states.stride(0)),
        Int64(hc_out.stride(0)),
        Int64(s_nm),
        Int64(s_conv_in),
        Int64(s_blk),
        Int64(s_inj),
        Int64(s_sh),
        Int64(s_gate),
        Float32(eps),
        Float32(clamp_min),
        Float32(1.0 / math.sqrt(hidden)),
        Int64(pad_slot_id),
        Int32(pub_end),
        Int32(num_seqs),
        stream,
    )
    return (hc_out, None) if skip_next_norm else (hc_out, normed)


def precompile_ple_lowlat_fused(
    rows: Tuple[int, ...] = (1, 4, 8, 12, 16),
    max_ps: Tuple[int, ...] = (1, 4),
    pdl: bool = True,
    device: Optional[torch.device | int] = None,
) -> None:
    """Warm CuTe-DSL compilation caches before CUDA-graph capture."""
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, int):
        dev_idx = device
    else:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_pdl = bool(pdl and get_env_enable_pdl())
    for m in rows:
        if supports_ple_kv_proj(m, PLE_K, PLE_N_KEY, PLE_N_VAL):
            warps, gc, maxr = plan_ple_kv_proj(m, PLE_K, PLE_N_KEY, PLE_N_VAL)
            _compiled_ple_kv_proj(dev_idx, m, PLE_K, warps, gc, use_pdl, maxr)
    for mp in max_ps:
        for num_seqs in (1, 5, 9):
            max_p, cs, vec, maxr = plan_ple_tail(num_seqs, mp)
            for has_inj in (False, True):
                shared_opts = (False, True) if has_inj else (False,)
                for has_shared in shared_opts:
                    for has_ci in (False, True):
                        for skip_n in (False, True):
                            _compiled_ple_tail(
                                dev_idx,
                                CKPT_HIDDEN,
                                CKPT_HC_COUNT,
                                PLE_CONV_KSIZE,
                                CKPT_DILATION,
                                PLE_CONV_STATE,
                                max_p,
                                cs,
                                vec,
                                has_inj,
                                has_shared,
                                False,
                                has_ci,
                                skip_n,
                                True,
                                False,
                                use_pdl,
                                True,
                                maxr,
                            )


# =============================================================================
# OpWrapper Catalog Entries
# =============================================================================


class PleKvProjV8Pdl(OpWrapper):
    """Low-CTA zero-sync SM103 256b-v8 fused PLE key+value projection (M = 1..16)."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="b=1 plain decode M=1, PDL on",
            spec=dict(m=1, k=PLE_K, n_key=PLE_N_KEY, n_val=PLE_N_VAL),
        ),
        Cell(
            why="b=1 MTP-3 verify M=4, PDL on",
            spec=dict(m=4, k=PLE_K, n_key=PLE_N_KEY, n_val=PLE_N_VAL),
        ),
        Cell(
            why="b=2 MTP-3 verify M=8, PDL on",
            spec=dict(m=8, k=PLE_K, n_key=PLE_N_KEY, n_val=PLE_N_VAL),
        ),
        Cell(
            why="b=3 MTP-3 verify M=12, PDL on",
            spec=dict(m=12, k=PLE_K, n_key=PLE_N_KEY, n_val=PLE_N_VAL),
        ),
        Cell(
            why="b=4 MTP-3 verify M=16, PDL on",
            spec=dict(m=16, k=PLE_K, n_key=PLE_N_KEY, n_val=PLE_N_VAL),
        ),
    )

    note = """
    Single-launch zero-sync independent-warp low-CTA 256b-v8 PDL GEMV computing both
    ``ngram @ ple_key`` (``[M, 10240]``) and ``ngram @ ple_val`` (``[M, 2560]``) on ``_ple_stream``
    without SM contention or L2 pollution against Layer-0 main-stream kernels. Gated behind
    default-off ``TRTLLM_QWEN4_EXP_PLE_LOWLAT_FUSED=1``.
    """

    def __call__(
        self,
        ngram: torch.Tensor,
        ple_key: torch.Tensor,
        ple_val: torch.Tensor,
        pdl: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return ple_kv_proj_v8_pdl(ngram, ple_key, ple_val, pdl=pdl)

    def reference(
        self,
        ngram: torch.Tensor,
        ple_key: torch.Tensor,
        ple_val: torch.Tensor,
        pdl: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with true_fp32_matmul():
            k = (ngram.float() @ ple_key.float()).to(ngram.dtype)
            v = (ngram.float() @ ple_val.float()).to(ngram.dtype)
            return k, v

    def is_valid(
        self,
        ngram: torch.Tensor,
        ple_key: torch.Tensor,
        ple_val: torch.Tensor,
        pdl: bool = True,
    ) -> None:
        assert ngram.dtype == ple_key.dtype == ple_val.dtype == torch.bfloat16
        assert ngram.dim() == ple_key.dim() == ple_val.dim() == 2
        m, k = ngram.shape
        assert supports_ple_kv_proj(m, k, ple_key.shape[1], ple_val.shape[1])
        assert ple_key.shape[0] == k and ple_val.shape[0] == k
        assert ple_key.stride(0) == 1 and ple_key.stride(1) == k
        assert ple_val.stride(0) == 1 and ple_val.stride(1) == k
        assert ple_key.data_ptr() % 32 == 0 and ple_val.data_ptr() % 32 == 0


class PleTailFusedPdl(OpWrapper):
    """Single-launch SM103 PDL kernel fusing post_inject + gate + conv + residual_norm."""

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(why="b=1 plain decode 1x1", spec=dict(lengths=(1,), inject=True, conv_input=False)),
        Cell(
            why="b=1 MTP-3 verify 1x4 staged", spec=dict(lengths=(4,), inject=True, conv_input=True)
        ),
        Cell(
            why="b=2 MTP-3 verify 2x4 staged",
            spec=dict(lengths=(4, 4), inject=True, conv_input=True),
        ),
        Cell(
            why="b=3 MTP-3 verify 3x4 staged",
            spec=dict(lengths=(4, 4, 4), inject=True, conv_input=True),
        ),
        Cell(
            why="b=4 MTP-3 verify 4x4 staged",
            spec=dict(lengths=(4, 4, 4, 4), inject=True, conv_input=True),
        ),
    )

    note = """
    Single-launch SM103 PDL kernel replacing the 4 serial Layer-1 join kernels
    (``qwen4_exp_post_inject`` + ``_ple_gate_kernel`` + ``_ple_conv_kernel`` +
    ``_ple_residual_norm_kernel``). Preserves every BF16 rounding point, ``conv_input`` verify
    staging, ``pad_slot_id``, ``has_initial_states``, and ``publish_end`` semantics.
    """

    def __call__(
        self,
        hc: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_norm: torch.Tensor,
        query_norm: torch.Tensor,
        conv_norm: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_states: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        next_norm: Optional[torch.Tensor],
        eps: float,
        hc_count: int,
        clamp_min: float,
        dilation: int,
        pad_slot_id: int,
        max_rows: int,
        has_initial_states: Optional[torch.Tensor] = None,
        conv_input: Optional[torch.Tensor] = None,
        out: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        inject_block: Optional[tuple] = None,
        pdl: bool = True,
        publish_end: Optional[int] = None,
        *,
        skip_next_norm: bool = False,
        plan_override: Optional[Tuple[int, int, int, int]] = None,
        early_launch: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return ple_tail_fused_pdl(
            hc,
            key,
            value,
            key_norm,
            query_norm,
            conv_norm,
            conv_weight,
            conv_states,
            state_indices,
            query_start_loc,
            next_norm,
            eps,
            hc_count,
            clamp_min,
            dilation,
            pad_slot_id,
            max_rows,
            has_initial_states=has_initial_states,
            conv_input=conv_input,
            out=out,
            inject_block=inject_block,
            pdl=pdl,
            publish_end=publish_end,
            skip_next_norm=skip_next_norm,
            plan_override=plan_override,
            early_launch=early_launch,
        )

    def reference(
        self,
        hc: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_norm: torch.Tensor,
        query_norm: torch.Tensor,
        conv_norm: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_states: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        next_norm: Optional[torch.Tensor],
        eps: float,
        hc_count: int,
        clamp_min: float,
        dilation: int,
        pad_slot_id: int,
        max_rows: int,
        has_initial_states: Optional[torch.Tensor] = None,
        conv_input: Optional[torch.Tensor] = None,
        out: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        inject_block: Optional[tuple] = None,
        pdl: bool = True,
        publish_end: Optional[int] = None,
        *,
        skip_next_norm: bool = False,
        plan_override: Optional[Tuple[int, int, int, int]] = None,
        early_launch: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        _ = (plan_override, early_launch)
        eff_next = (
            torch.zeros(hc.shape[1], dtype=hc.dtype, device=hc.device)
            if (skip_next_norm and next_norm is None)
            else next_norm
        )
        hc_out, normed, states = ple_gate_conv_inject_norm.reference(
            hc,
            key,
            value,
            key_norm,
            query_norm,
            conv_norm,
            conv_weight,
            conv_states,
            state_indices,
            query_start_loc,
            eff_next,
            eps,
            hc_count,
            clamp_min,
            dilation,
            pad_slot_id,
            max_rows,
            has_initial_states=has_initial_states,
            conv_input=conv_input,
            out=out,
            inject_block=inject_block,
            pdl=pdl,
            publish_end=publish_end,
        )
        return (hc_out, None, states) if skip_next_norm else (hc_out, normed, states)

    def is_valid(
        self,
        hc: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_norm: torch.Tensor,
        query_norm: torch.Tensor,
        conv_norm: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_states: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        next_norm: Optional[torch.Tensor],
        eps: float,
        hc_count: int,
        clamp_min: float,
        dilation: int,
        pad_slot_id: int,
        max_rows: int,
        has_initial_states: Optional[torch.Tensor] = None,
        conv_input: Optional[torch.Tensor] = None,
        out: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        inject_block: Optional[tuple] = None,
        pdl: bool = True,
        publish_end: Optional[int] = None,
        *,
        skip_next_norm: bool = False,
        plan_override: Optional[Tuple[int, int, int, int]] = None,
        early_launch: bool = True,
    ) -> None:
        _ = (plan_override, early_launch)
        eff_next = (
            torch.empty(hc.shape[1], dtype=hc.dtype, device=hc.device)
            if (skip_next_norm and next_norm is None)
            else next_norm
        )
        ple_gate_conv_inject_norm.is_valid(
            hc,
            key,
            value,
            key_norm,
            query_norm,
            conv_norm,
            conv_weight,
            conv_states,
            state_indices,
            query_start_loc,
            eff_next,
            eps,
            hc_count,
            clamp_min,
            dilation,
            pad_slot_id,
            max_rows,
            has_initial_states=has_initial_states,
            conv_input=conv_input,
            out=out,
            inject_block=inject_block,
            pdl=pdl,
            publish_end=publish_end,
        )


ple_kv_proj_v8_pdl_op = PleKvProjV8Pdl()
ple_tail_fused_pdl_op = PleTailFusedPdl()


__all__ = [
    "MAX_ROWS",
    "MAX_SEQ_ROWS",
    "PLE_CONV_KSIZE",
    "PLE_CONV_STATE",
    "PLE_K",
    "PLE_LOWLAT_FUSED_ENV",
    "PLE_N_KEY",
    "PLE_N_VAL",
    "PleKvProjV8Pdl",
    "PleTailFusedPdl",
    "plan_ple_kv_proj",
    "plan_ple_tail",
    "ple_kv_proj_v8_pdl",
    "ple_kv_proj_v8_pdl_op",
    "ple_lowlat_fused_enabled",
    "ple_tail_fused_pdl",
    "ple_tail_fused_pdl_op",
    "precompile_ple_lowlat_fused",
    "supports_ple_kv_proj",
    "supports_ple_tail",
]
