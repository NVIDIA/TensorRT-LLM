# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rubin (SM107) 1-hop CuTe DSL self-clean DEP2/DEP4 Lamport collectives.

Replaces the Triton 3-slot clear-then-poll DEP Lamport kernels on SM107 with
4-slot self-cleaning CuTe DSL kernels that:
  1. Push 128-bit (`v4.b32`) vectors over unicast NVLink 6 P2P directly from
     registers / SMEM (1 CTA per row for m <= 128, matching receiver CTA order).
  2. Poll 128-bit (`ld.volatile.global.v4.b32`) vectors per thread with zero
     block-wide reduction in the spin loop and immediately self-clean each
     received vector back to its sentinel (`-0.0f` for FP32 RS; `0x7FC17FC1`
     for packed NVFP4 AG) right after loading — eliminating the previous-slot
     clearing pass and mid-kernel atomic barrier.
  3. Fuse deterministic rank-order FP32 ReduceScatter + BF16-rounded RMSNorm +
     inline FP8/NVFP4 quantization (with coalesced 32-bit `act_quant.zero_scale_pad`),
     and inline NVFP4 quantization + AllGather `(x_q, x_sf, ids, weights)`.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int8, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm.logger import logger

from ..dense import act_quant
from ..dense.aten_reduce import VECTOR, mean_factor, vectorized_row_block
from ..dense.ptx_math import add_rn, mul_rn, rsqrt_approx
from ..dense.rms_norm import accumulate_squares, aten_block_sum, combine_lanes, normalize_into

NUM_SLOTS = 4
NEG0_F32 = 0x80000000
AG_SENTINEL = 0x7FC17FC1
# Lossless ragged AG sentinel (-qNaN in FP32/E4M3x4, -0.0 nibble 3 in E2M1x8, negative int32 ID).
AG_FP4_SENTINEL = 0xFFC08000
MAX_RS_CTAS = 128
# Diagnostic A/B switches (set identically across all TP ranks before import):
# - TLLM_SHORTCUT_RUBIN_DEP_SC_RS=0 disables fused uniform self-clean RS+RMSNorm (defaults on).
# - TLLM_SHORTCUT_SM107_RAGGED_RS_V2=0 forces ragged BF16 RS V1 instead of V2 (defaults on).
_SM107_RAGGED_RS_V2 = os.environ.get("TLLM_SHORTCUT_SM107_RAGGED_RS_V2", "1") != "0"
MAX_AG_CTAS = 128
ENABLE_PDL = get_env_enable_pdl()
USE_RUBIN_DEP_SC_RS = os.environ.get("TLLM_SHORTCUT_RUBIN_DEP_SC_RS", "1") == "1"


def _asm(result_types, args, text, constraints, loc, ip):
    return llvm.inline_asm(
        result_types,
        args,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _lv(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _iv(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


@dsl_user_op
def _st_release_gpu_u32(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
        "st.release.gpu.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_acq_rel_u32(addr, val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


def _fv(v, *, loc=None, ip=None):
    return Float32(v).ir_value(loc=loc, ip=ip)


def _unpack(res, ty, cls, n, *, loc=None, ip=None):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _ld_volatile_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_lv(addr, loc=loc, ip=ip)],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.i32(), Int32, 4, loc=loc, ip=ip)


@dsl_user_op
def _st_volatile_v4_neg0_f32(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc=loc, ip=ip)],
        "st.volatile.global.v4.b32 [$0], {0x80000000, 0x80000000, 0x80000000, 0x80000000};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_gpu_u32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc=loc, ip=ip)],
            "ld.acquire.gpu.global.u32 $0, [$1];",
            "=r,l,~{memory}",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.wait;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _gdc_launch(*, loc=None, ip=None):
    _asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _sanitize_f32(w, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0x80000000;\nselp.b32 $0, 0, $1, p;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean4_f32(w0, w1, w2, w3, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x80000000;\nsetp.ne.and.b32 p, $2, 0x80000000, p;\n"
            "setp.ne.and.b32 p, $3, 0x80000000, p;\nsetp.ne.and.b32 p, $4, 0x80000000, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _i32_to_f32_bits(w, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_iv(w, loc=loc, ip=ip)], "mov.b32 $0, $1;", "=f,r", loc=loc, ip=ip)
    )


@dsl_user_op
def _unpack_bf16x2(word, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 2),
        [_iv(word, loc=loc, ip=ip)],
        "{\n.reg .b32 l, h;\n"
        "shl.b32 l, $2, 16;\nand.b32 h, $2, 0xffff0000;\n"
        "mov.b32 $0, l;\nmov.b32 $1, h;\n}",
        "=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return _unpack(res, T.f32(), Float32, 2, loc=loc, ip=ip)


@dsl_user_op
def _round_f32_bf16_f32(v, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_fv(v, loc=loc, ip=ip)],
            "{\n.reg .b16 h;\n.reg .b32 b;\ncvt.rn.bf16.f32 h, $1;\ncvt.u32.u16 b, h;\n"
            "shl.b32 b, b, 16;\nmov.b32 $0, b;\n}",
            "=f,f",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _advance_ring_step(
    ring_state: Int64,
    total_ctas: Int32,
    step: Int32,
    launch_pdl: cutlass.Constexpr[bool] = False,
):
    old = _atom_add_acq_rel_u32(ring_state + Int64(4), Int32(1))
    if old == total_ctas - 1:
        _st_release_gpu_u32(ring_state + Int64(4), Int32(0))
        _st_release_gpu_u32(ring_state, step + Int32(1))
        if cutlass.const_expr(launch_pdl):
            _gdc_launch()


def _align_tensor(t: torch.Tensor, align: int = 16) -> torch.Tensor:
    c = t.contiguous()
    if c.numel() > 0 and c.data_ptr() % align != 0:
        c = c.clone(memory_format=torch.contiguous_format)
    return c


def _prep_quant_args(
    quant_kind: str,
    scale: torch.Tensor | None,
    rows: int,
    width: int,
    fallback: torch.Tensor,
    unused_f32: torch.Tensor,
):
    dev = fallback.device
    if quant_kind == "fp8":
        assert scale is not None
        out_q = act_quant.alloc_fp8(rows, width, dev)
        return (
            act_quant.FP8,
            (out_q, None),
            _align_tensor(scale.reshape(1), 4),
            out_q.view(torch.int32),
            fallback.view(torch.int8).reshape(-1),
        )
    if quant_kind == "nvfp4":
        assert scale is not None
        out_q, out_sf = act_quant.alloc_nvfp4(rows, width, dev)
        return (
            act_quant.NVFP4,
            (out_q, out_sf),
            _align_tensor(scale.reshape(1), 4),
            out_q.view(torch.int16),
            out_sf.view(torch.int8).reshape(-1),
        )
    return (
        act_quant.NONE,
        None,
        unused_f32,
        fallback.view(torch.int16),
        fallback.view(torch.int8).reshape(-1),
    )


def _nvls_row_block(width: int) -> int:
    b = vectorized_row_block(1, width)
    if b is not None:
        return b
    dim0 = width // VECTOR
    return max(32, min(1 << (dim0.bit_length() - 1), 512))


def _nvls_poll_block(width: int, vec: int = VECTOR) -> int:
    """Smallest power-of-2 CTA width (<= 1024) covering a row in one NVLink poll iteration."""
    vecs = max(1, (width + vec - 1) // vec)
    p2 = 1 << (vecs - 1).bit_length()
    return max(32, min(p2, 1024))


@dsl_user_op
def _st_v4_volatile(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)] + [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_v4_global(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)] + [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_u32_global(addr, val, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip), _iv(val, loc, ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_u32_global(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_lv(addr, loc, ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_volatile_v4_sentinel(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)],
        "st.volatile.global.v4.b32 [$0], {0x7fc17fc1, 0x7fc17fc1, 0x7fc17fc1, 0x7fc17fc1};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_volatile_v4_ag_sentinel(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)],
        "st.volatile.global.v4.b32 [$0], {0xffc08000, 0xffc08000, 0xffc08000, 0xffc08000};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _clean4_ag_sentinel(w0, w1, w2, w3, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0xffc08000;\nsetp.ne.and.b32 p, $2, 0xffc08000, p;\n"
            "setp.ne.and.b32 p, $3, 0xffc08000, p;\nsetp.ne.and.b32 p, $4, 0xffc08000, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sanitize_u32_fp4(w, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0xffc08000;\nselp.b32 $0, 0xffc00000, $1, p;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sanitize_u32_f32(w, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0xffc08000;\nselp.b32 $0, 0x7fc08000, $1, p;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sanitize_u32_id(w, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip)],
            "{\n.reg .pred p;\nsetp.eq.b32 p, $1, 0xffc08000;\nselp.b32 $0, 0xffffffff, $1, p;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clean4_sentinel(w0, w1, w2, w3, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x7fc17fc1;\nsetp.ne.and.b32 p, $2, 0x7fc17fc1, p;\n"
            "setp.ne.and.b32 p, $3, 0x7fc17fc1, p;\nsetp.ne.and.b32 p, $4, 0x7fc17fc1, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_f32x2_bf16_sanitized(w_lo, w_hi, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w_lo, loc, ip), _iv(w_hi, loc, ip)],
            "{\n.reg .f32 f0, f1;\n.reg .b32 p;\n.reg .pred q;\n"
            "mov.b32 f0, $1;\nmov.b32 f1, $2;\n"
            "cvt.rn.bf16x2.f32 p, f1, f0;\n"
            "setp.eq.b32 q, p, 0x7fc17fc1;\n"
            "selp.b32 $0, 0x7fc07fc0, p, q;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_v2_volatile(addr, w0, w1, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip), _iv(w0, loc, ip), _iv(w1, loc, ip)],
        "st.volatile.global.v2.b32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_volatile_v2_sentinel(addr, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)],
        "st.volatile.global.v2.b32 [$0], {0x7fc17fc1, 0x7fc17fc1};",
        "l,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_volatile_v2(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [_lv(addr, loc, ip)],
        "ld.volatile.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l,~{memory}",
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _clean2_sentinel(w0, w1, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(w0, loc, ip), _iv(w1, loc, ip)],
            "{\n.reg .pred p;\n"
            "setp.ne.b32 p, $1, 0x7fc17fc1;\n"
            "setp.ne.and.b32 p, $2, 0x7fc17fc1, p;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _multimem_st_v4_b32(addr, w0, w1, w2, w3, *, loc=None, ip=None):
    _asm(
        None,
        [_lv(addr, loc, ip)] + [_iv(w, loc, ip) for w in (w0, w1, w2, w3)],
        "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dataclass
class RubinDepScRing:
    """4-slot self-clean unicast/NVLS-multicast IPC ring for DEP2/DEP4 collectives."""

    rank: int
    world: int
    max_rows: int
    buf_bytes: int
    buffers: Any
    local_ptr: int
    peer_ptrs: tuple[int, int, int, int]
    ring_state: torch.Tensor
    ring_state_ptr: int
    sentinel: int
    mc_ptr: int = 0
    _keepalive: Any = None

    @property
    def state(self) -> torch.Tensor:
        return self.ring_state

    def _release(self) -> None:
        self.buffers = None
        self._keepalive = None


@dataclass(frozen=True)
class RubinDepScRings:
    """Pair of 4-slot self-clean IPC rings (RS + optional AG) for Rubin DEP2/DEP4."""

    rs: RubinDepScRing | None
    ag: RubinDepScRing | None


def _ag_row_layout(width: int, topk: int) -> tuple[int, int, int, int, int, int]:
    """Return `(fp4_bytes, sf_bytes, sf_words, kw_bytes, n_vecs, row_ipc_bytes)`."""
    fp4_bytes = width // 2
    sf_bytes = width // 16
    sf_words = sf_bytes // 4
    kw_bytes = topk * 4
    fp4_vecs = fp4_bytes // 16
    sf_vecs = (sf_words + 3) // 4
    kw_vecs = (topk + 3) // 4
    n_vecs = fp4_vecs + sf_vecs + 2 * kw_vecs
    return fp4_bytes, sf_bytes, sf_words, kw_bytes, n_vecs, n_vecs * 16


# ---------------------------------------------------------------------------
# Kernel 1: 1-hop self-clean DEP ReduceScatter + BF16-rounded RMSNorm + quant
# ---------------------------------------------------------------------------


class RubinDepSelfCleanRsRmsNormKernel:
    """1-hop 4-slot self-clean P2P FP32 ReduceScatter + RMSNorm (+ FP8/NVFP4 quant)."""

    def __init__(
        self,
        width: int,
        world: int,
        block: int,
        max_ctas: int = MAX_RS_CTAS,
        quant: int = act_quant.NONE,
        early_pdl: bool = False,
        skip_bf16: bool = False,
        phase: int = 0,
    ):
        self.width = width
        self.world = world
        self.block = block
        self.phase = int(phase)
        self.max_ctas = max_ctas
        self.quant = quant
        self.early_pdl = early_pdl
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.vectors = width // VECTOR
        self.iters = (self.vectors + block - 1) // block
        self.row_bytes = width * 4
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        m: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream,
    ):
        grid_x = m if m < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            src_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            m,
            rank,
            factor,
            eps,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        m: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        partial = smem.allocate_tensor(Float32, cute.make_layout((self.block,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=16)

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()

        w_vecs = cute.zipped_divide(weight, (VECTOR,))
        w_frags = []
        for it in cutlass.range_constexpr(self.iters):
            j = tid + it * self.block
            wf = cute.make_rmem_tensor((VECTOR,), BFloat16)
            if j < self.vectors:
                cute.autovec_copy(w_vecs[(None, j)], wf)
            w_frags.append(wf)
        qc = (
            act_quant.QuantConstants(self.quant, q_scale)
            if cutlass.const_expr(self.quant != act_quant.NONE)
            else None
        )
        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
            if cutlass.const_expr(ENABLE_PDL and self.early_pdl):
                if bidx == 0:
                    _gdc_launch()
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        peers = (p0, p1, p2, p3)
        slot_off = Int64(slot) * Int64(buf_bytes)
        share_bytes = Int64(m) * Int64(self.row_bytes)
        own_slot_off = Int64(rank) * share_bytes

        # Phase 1: push each peer q's slice src[q * m : (q + 1) * m] in row-strided 128-bit stores.
        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            row_off = Int64(row) * Int64(self.row_bytes)
            for q in cutlass.range_constexpr(self.world):
                if q != rank:
                    src_row = src_ptr + Int64(q) * share_bytes + row_off
                    dst_row = peers[q] + slot_off + own_slot_off + row_off
                    for it in cutlass.range_constexpr(self.iters):
                        j = tid + it * self.block
                        if j < self.vectors:
                            off = Int64(j) * 16
                            w = _ld_v4(src_row + off)
                            _st_v4_volatile(
                                dst_row + off,
                                _sanitize_f32(w[0]),
                                _sanitize_f32(w[1]),
                                _sanitize_f32(w[2]),
                                _sanitize_f32(w[3]),
                            )

        # Phase 2: self-clean 128-bit poll + deterministic rank-order FP32 sum + RMSNorm (+ quant).
        local_slot = local_ptr + slot_off
        own_src_base = src_ptr + own_slot_off
        for row in cutlass.range(bidx, m, grid_x, unroll=1):
            row_off = Int64(row) * Int64(self.row_bytes)
            own_row = own_src_base + row_off
            acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
            acc_sq.fill(0.0)
            kept = []
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                vals = cute.make_rmem_tensor((VECTOR,), Float32)
                vals.fill(0.0)
                if j < self.vectors:
                    off = Int64(j) * 16
                    own_w = _ld_v4(own_row + off)
                    words = cute.make_rmem_tensor((self.world * 4,), Int32)
                    arrived = cute.make_rmem_tensor((self.world,), Int32)
                    for r in cutlass.range_constexpr(self.world):
                        if r == rank:
                            words[r * 4 + 0] = own_w[0]
                            words[r * 4 + 1] = own_w[1]
                            words[r * 4 + 2] = own_w[2]
                            words[r * 4 + 3] = own_w[3]
                            arrived[r] = Int32(1)
                        else:
                            arrived[r] = Int32(0)
                    done = Int32(0)
                    while done == 0:
                        done = Int32(1)
                        for r in cutlass.range_constexpr(self.world):
                            if arrived[r] == 0:
                                paddr = local_slot + Int64(r) * share_bytes + row_off + off
                                pw = _ld_volatile_v4(paddr)
                                if _clean4_f32(pw[0], pw[1], pw[2], pw[3]) != 0:
                                    words[r * 4 + 0] = pw[0]
                                    words[r * 4 + 1] = pw[1]
                                    words[r * 4 + 2] = pw[2]
                                    words[r * 4 + 3] = pw[3]
                                    _st_volatile_v4_neg0_f32(paddr)
                                    arrived[r] = Int32(1)
                                else:
                                    done = Int32(0)
                    for e in cutlass.range_constexpr(4):
                        s = Float32(0.0)
                        for r_acc in cutlass.range_constexpr(self.world):
                            s = add_rn(s, _i32_to_f32_bits(words[r_acc * 4 + e]))
                        vals[e] = _round_f32_bf16_f32(s)
                    accumulate_squares(acc_sq, vals)
                kept.append(vals)

            row_sum = aten_block_sum(combine_lanes(acc_sq), partial, tid, self.block, self.block)
            if tid == 0:
                scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
            cute.arch.sync_threads()
            inv = scale_s[0]

            o_vecs = cute.zipped_divide(out[row, None], (VECTOR,))
            for it in cutlass.range_constexpr(self.iters):
                j = tid + it * self.block
                res = cute.make_rmem_tensor((VECTOR,), BFloat16)
                res.fill(0.0)
                if j < self.vectors:
                    normalize_into(res, kept[it].load(), inv, w_vecs, j, w_frags[it])
                    if cutlass.const_expr(not self.skip_bf16):
                        cute.autovec_copy(res, o_vecs[(None, j)])
                if cutlass.const_expr(self.quant != act_quant.NONE):
                    qf = cute.make_rmem_tensor((VECTOR,), Float32)
                    qf.store(res.load().to(Float32))
                    code, byte = act_quant.quantize_vector(qc, qf)
                    if j < self.vectors:
                        act_quant.store_codes(self.quant, q_data, row, j, code)
                        if cutlass.const_expr(self.quant == act_quant.NVFP4):
                            if j % 4 == 0:
                                act_quant.store_scale(q_sf, row, j, self.padded_cols, byte)
            cute.arch.sync_threads()

        if cutlass.const_expr(self.quant == act_quant.NVFP4):
            act_quant.zero_scale_pad(
                q_sf, m, self.padded_cols, bidx * self.block + tid, grid_x * self.block
            )
            cute.arch.sync_threads()
        if tid == 0:
            _advance_ring_step(
                ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL and not self.early_pdl)
            )


RubinDepSelfCleanRsRmsNormKernel.kernel.set_name_prefix(
    RubinDepSelfCleanRsRmsNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_sc_rs_rmsnorm(
    width: int,
    world: int,
    block: int,
    max_ctas: int,
    quant: int,
    early_pdl: bool,
    skip_bf16: bool = False,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=VECTOR)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepSelfCleanRsRmsNormKernel(
        width, world, block, max_ctas, quant, early_pdl, skip_bf16=skip_bf16
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        cute.runtime.make_fake_compact_tensor(BFloat16, (w,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16, (rows, w), stride=(cute.sym_int64(divisibility=VECTOR), 1), assumed_align=8
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def _balanced_rs_max_ctas(rows: int) -> int:
    """Wave-balanced 212-SM CTA bucket for SC_RS (only 3 cached compilations: 128, 192, 212)."""
    if 212 < rows <= 256:
        return 128
    if rows <= 192 or 256 < rows <= 384:
        return 192
    return 212


def rubin_dep_reducescatter_rmsnorm(
    mixed: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    ring: RubinDepScRing,
    *,
    quant_kind: str = "none",
    scale: torch.Tensor | None = None,
    early_pdl: bool = False,
    max_ctas: int | None = None,
) -> torch.Tensor:
    """1-hop CuTe DSL self-clean DEP ReduceScatter + RMSNorm (+ inline FP8/NVFP4 quant)."""
    total_rows, width = mixed.shape
    rows = total_rows // ring.world
    xc = _align_tensor(mixed, 16)
    norm_weight = _align_tensor(norm_weight, 16)
    out = torch.empty((rows, width), dtype=norm_weight.dtype, device=mixed.device)
    unused_f32 = ring.ring_state.view(torch.float32)[:1]
    qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(
        quant_kind, scale, rows, width, out, unused_f32
    )
    block = _nvls_poll_block(width, VECTOR)
    ctas_cap = _balanced_rs_max_ctas(rows) if max_ctas is None else int(max_ctas)
    with torch.cuda.device(mixed.device):
        fn = _compile_dep_sc_rs_rmsnorm(width, ring.world, block, ctas_cap, qkind, early_pdl)
    p0, p1, p2, p3 = ring.peer_ptrs
    fn(
        int(xc.data_ptr()),
        ring.local_ptr,
        p0,
        p1,
        p2,
        p3,
        ring.ring_state_ptr,
        ring.buf_bytes,
        norm_weight,
        out,
        q_scale,
        q_data,
        q_sf,
        rows,
        ring.rank,
        mean_factor(rows, width),
        float(eps),
    )
    if quant_kind == "nvfp4":
        if out.shape[0] == 0:
            return (
                out,
                torch.empty((0, width // 2), dtype=torch.uint8, device=out.device),
                torch.empty((0,), dtype=torch.uint8, device=out.device),
            )
        return out, qbuf[0], qbuf[1]
    if quant_kind == "fp8":
        if out.shape[0] == 0:
            return out, torch.empty((0, width), dtype=torch.float8_e4m3fn, device=out.device)
        return out, qbuf[0]
    return out


# ---------------------------------------------------------------------------
# Kernel 2: 1-hop self-clean DEP inline NVFP4 quant + AllGather
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Workspace builder
# ---------------------------------------------------------------------------


def _build_sc_ring(
    mapping, max_rows: int, buf_bytes: int, sentinel: int, device: torch.device
) -> RubinDepScRing | None:
    from tensorrt_llm._ipc_utils import can_access_peer, cuda
    from tensorrt_llm._torch.distributed.peer_buffers import PeerBuffers, PeerTransport

    rank, world = mapping.tp_rank, mapping.tp_size
    dist = Distributed.get(mapping)
    p2p_ok = False
    try:
        p2p_ok = bool(can_access_peer(mapping))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Rubin DEP self-clean P2P check failed on rank {rank}: {exc}")
    if not all(dist.tp_allgather(p2p_ok)):
        return None
    total_bytes = NUM_SLOTS * buf_bytes
    buffers = PeerBuffers.create(mapping, total_bytes, transport=PeerTransport.IPC)
    if buffers is None:
        return None
    fill_ok = False
    ring_state: torch.Tensor | None = None
    try:
        (err,) = cuda.cuMemsetD32(buffers.local_ptr, sentinel, total_bytes // 4)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 of Rubin DEP self-clean ring failed: {err!r}")
        ring_state = torch.zeros(2, dtype=torch.int32, device=device)
        torch.cuda.synchronize()
        fill_ok = True
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Rubin DEP self-clean ring init failed on rank {rank}: {exc}")
    if not all(dist.tp_allgather(fill_ok)) or ring_state is None:
        return None
    dist.tp_barrier()
    ptrs = [int(p) for p in buffers.peer_ptrs] + [0] * (4 - world)
    return RubinDepScRing(
        rank=rank,
        world=world,
        max_rows=max_rows,
        buf_bytes=buf_bytes,
        buffers=buffers,
        local_ptr=int(buffers.local_ptr),
        peer_ptrs=(ptrs[0], ptrs[1], ptrs[2], ptrs[3]),
        ring_state=ring_state,
        ring_state_ptr=int(ring_state.data_ptr()),
        sentinel=sentinel,
    )


def build_rubin_dep_sc_rings(
    mapping, latent: int, topk: int, max_rows: int, device: torch.device
) -> RubinDepScRings | None:
    """All TP ranks agree on the optional ring before its first peer-access collective."""
    from ..rubin_tcgen05 import is_sm107

    rank, world = mapping.tp_rank, mapping.tp_size
    eligible = (
        USE_RUBIN_DEP_SC_RS
        and is_sm107(device)
        and world in (2, 4)
        and latent % 64 == 0
        and max_rows > 0
        and 0 < topk <= 32
    )
    if not all(Distributed.get(mapping).tp_allgather(eligible)):
        return None
    try:
        rs_buf_bytes = world * max_rows * latent * 4
        rs = _build_sc_ring(mapping, max_rows, rs_buf_bytes, NEG0_F32, device)
        rs_mib = rs_buf_bytes * NUM_SLOTS / 1048576
        ag = None
        ag_mib = 0.0
        if rs is None:
            return None
        logger.info(
            f"Rubin SM107 1-hop self-clean DEP{world} rings active "
            f"(rank {rank}, max_rows={max_rows}, rs={rs_mib:.1f} MiB, ag={ag_mib:.1f} MiB)"
        )
        return RubinDepScRings(rs=rs, ag=ag)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 self-clean DEP rings disabled ({type(error).__name__}: {error})"
        )
        return None


# ---------------------------------------------------------------------------
# Kernel 3: 1-hop self-clean RAGGED DEP ReduceScatter + RMSNorm (+ inline quant)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Kernel 3B: 1-hop self-clean RAGGED DEP WIRE_BF16 ReduceScatter + RMSNorm (+ quant)
# ---------------------------------------------------------------------------


class RubinDepRaggedScRsBf16RmsNormKernel:
    """1-hop 4-slot self-clean ragged DEP2/DEP4 BF16-wire ReduceScatter + RMSNorm (+ quant).

    Halves NVLink6 traffic vs FP32 wire (`width * 2` bytes/row via coalesced 64-bit
    `st/ld.volatile.global.v2.b32`), eliminates Triton's Phase-2 sentinel-clear pass and
    GPU-wide atomic barrier, and matches Triton `WIRE_BF16=True` bit-for-bit.
    """

    def __init__(
        self,
        width: int,
        world: int,
        block: int,
        max_ctas: int = 424,
        quant: int = act_quant.NONE,
        early_pdl: bool = False,
        skip_bf16: bool = False,
        phase: int = 0,
    ):
        self.width = width
        self.world = world
        self.block = block
        self.phase = int(phase)
        self.max_ctas = max_ctas
        self.quant = quant
        self.early_pdl = early_pdl
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.vectors = width // VECTOR
        self.iters = (self.vectors + block - 1) // block
        self.src_row_bytes = width * 4
        self.wire_row_bytes = width * 2
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream,
    ):
        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        if cutlass.const_expr(self.phase == 2):
            own01 = s1 if rank == Int32(1) else s0
            own23 = s3 if rank == Int32(3) else s2
            own_r = own23 if rank >= Int32(2) else own01
            mx = own_r if own_r >= Int32(1) else Int32(1)
        else:
            mx = mx01 if mx01 >= mx23 else mx23
            if mx < Int32(1):
                mx = Int32(1)
        grid_x = mx if mx < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            src_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            max_rank_rows,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            s0,
            s1,
            s2,
            s3,
            rank,
            factor,
            eps,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        partial = smem.allocate_tensor(Float32, cute.make_layout((self.block,)), byte_alignment=16)
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=16)

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()

        w_vecs = cute.zipped_divide(weight, (VECTOR,))
        w_frags = []
        for it in cutlass.range_constexpr(self.iters):
            j = tid + it * self.block
            wf = cute.make_rmem_tensor((VECTOR,), BFloat16)
            if j < self.vectors:
                cute.autovec_copy(w_vecs[(None, j)], wf)
            w_frags.append(wf)
        qc = (
            act_quant.QuantConstants(self.quant, q_scale)
            if cutlass.const_expr(self.quant != act_quant.NONE)
            else None
        )
        if tid == 0:
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        peers = (p0, p1, p2, p3)
        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        slot_off = Int64(slot) * Int64(buf_bytes)
        peer_stride_bytes = Int64(max_rank_rows) * Int64(self.wire_row_bytes)
        own_peer_off = Int64(rank) * peer_stride_bytes

        # Phase 1: push each peer q's exact slice as packed BF16x2 in coalesced 64-bit stores.
        if cutlass.const_expr(self.phase != 2):
            for q in cutlass.range_constexpr(self.world):
                if q != rank:
                    sq = sizes[q]
                    src_q_base = src_ptr + Int64(offs[q]) * Int64(self.src_row_bytes)
                    dst_q_base = peers[q] + slot_off + own_peer_off
                    if sq == Int32(0):
                        if bidx == Int32(0):
                            if tid == Int32(0):
                                _st_v2_volatile(dst_q_base, Int32(0), Int32(0))
                    else:
                        for row in cutlass.range(bidx, sq, grid_x, unroll=1):
                            src_row = src_q_base + Int64(row) * Int64(self.src_row_bytes)
                            dst_row = dst_q_base + Int64(row) * Int64(self.wire_row_bytes)
                            for it in cutlass.range_constexpr(self.iters):
                                j = tid + it * self.block
                                if j < self.vectors:
                                    w = _ld_v4(src_row + Int64(j) * 16)
                                    bp0 = _pack_f32x2_bf16_sanitized(w[0], w[1])
                                    bp1 = _pack_f32x2_bf16_sanitized(w[2], w[3])
                                    _st_v2_volatile(dst_row + Int64(j) * 8, bp0, bp1)
        if cutlass.const_expr(self.phase == 1):
            if cutlass.const_expr(ENABLE_PDL):
                if tid == Int32(0):
                    _gdc_launch()
        else:
            own_rows = Int32(0)
            own_off = Int32(0)
            for q in cutlass.range_constexpr(self.world):
                if q == rank:
                    own_rows = sizes[q]
                    own_off = offs[q]

            local_slot = local_ptr + slot_off
            if own_rows == Int32(0):
                if bidx == Int32(0):
                    if tid == Int32(0):
                        for r in cutlass.range_constexpr(self.world):
                            if r != rank:
                                paddr = local_slot + Int64(r) * peer_stride_bytes
                                pw0, pw1 = _ld_volatile_v2(paddr)
                                while _clean2_sentinel(pw0, pw1) == 0:
                                    pw0, pw1 = _ld_volatile_v2(paddr)
                                _st_volatile_v2_sentinel(paddr)
            own_src_base = src_ptr + Int64(own_off) * Int64(self.src_row_bytes)
            for row in cutlass.range(bidx, own_rows, grid_x, unroll=1):
                src_row_off = Int64(row) * Int64(self.src_row_bytes)
                wire_row_off = Int64(row) * Int64(self.wire_row_bytes)
                own_row = own_src_base + src_row_off
                acc_sq = cute.make_rmem_tensor((VECTOR,), Float32)
                acc_sq.fill(0.0)
                kept = []
                for it in cutlass.range_constexpr(self.iters):
                    j = tid + it * self.block
                    vals = cute.make_rmem_tensor((VECTOR,), Float32)
                    vals.fill(0.0)
                    if j < self.vectors:
                        own_w = _ld_v4(own_row + Int64(j) * 16)
                        f_arr = cute.make_rmem_tensor((self.world * 4,), Float32)
                        arrived = cute.make_rmem_tensor((self.world,), Int32)
                        for r in cutlass.range_constexpr(self.world):
                            if r == rank:
                                f_arr[r * 4 + 0] = _i32_to_f32_bits(own_w[0])
                                f_arr[r * 4 + 1] = _i32_to_f32_bits(own_w[1])
                                f_arr[r * 4 + 2] = _i32_to_f32_bits(own_w[2])
                                f_arr[r * 4 + 3] = _i32_to_f32_bits(own_w[3])
                                arrived[r] = Int32(1)
                            else:
                                arrived[r] = Int32(0)
                        done = Int32(0)
                        j_wire_off = Int64(j) * 8
                        while done == 0:
                            done = Int32(1)
                            for r in cutlass.range_constexpr(self.world):
                                if arrived[r] == 0:
                                    paddr = (
                                        local_slot
                                        + Int64(r) * peer_stride_bytes
                                        + wire_row_off
                                        + j_wire_off
                                    )
                                    pw0, pw1 = _ld_volatile_v2(paddr)
                                    if _clean2_sentinel(pw0, pw1) != 0:
                                        u0, u1 = _unpack_bf16x2(pw0)
                                        u2, u3 = _unpack_bf16x2(pw1)
                                        f_arr[r * 4 + 0] = u0
                                        f_arr[r * 4 + 1] = u1
                                        f_arr[r * 4 + 2] = u2
                                        f_arr[r * 4 + 3] = u3
                                        _st_volatile_v2_sentinel(paddr)
                                        arrived[r] = Int32(1)
                                    else:
                                        done = Int32(0)
                        for e in cutlass.range_constexpr(4):
                            s = Float32(0.0)
                            for r_acc in cutlass.range_constexpr(self.world):
                                s = add_rn(s, f_arr[r_acc * 4 + e])
                            vals[e] = _round_f32_bf16_f32(s)
                        accumulate_squares(acc_sq, vals)
                    kept.append(vals)

                row_sum = aten_block_sum(
                    combine_lanes(acc_sq), partial, tid, self.block, self.block
                )
                if tid == 0:
                    scale_s[0] = rsqrt_approx(add_rn(mul_rn(row_sum, factor), eps))
                cute.arch.sync_threads()
                inv = scale_s[0]

                o_vecs = cute.zipped_divide(out[row, None], (VECTOR,))
                for it in cutlass.range_constexpr(self.iters):
                    j = tid + it * self.block
                    res = cute.make_rmem_tensor((VECTOR,), BFloat16)
                    res.fill(0.0)
                    if j < self.vectors:
                        normalize_into(res, kept[it].load(), inv, w_vecs, j, w_frags[it])
                        if cutlass.const_expr(not self.skip_bf16):
                            cute.autovec_copy(res, o_vecs[(None, j)])
                    if cutlass.const_expr(self.quant != act_quant.NONE):
                        qf = cute.make_rmem_tensor((VECTOR,), Float32)
                        qf.store(res.load().to(Float32))
                        code, byte = act_quant.quantize_vector(qc, qf)
                        if j < self.vectors:
                            act_quant.store_codes(self.quant, q_data, row, j, code)
                            if cutlass.const_expr(self.quant == act_quant.NVFP4):
                                if j % 4 == 0:
                                    act_quant.store_scale(q_sf, row, j, self.padded_cols, byte)
                cute.arch.sync_threads()

            if cutlass.const_expr(self.quant == act_quant.NVFP4):
                if own_rows > Int32(0):
                    act_quant.zero_scale_pad(
                        q_sf,
                        own_rows,
                        self.padded_cols,
                        bidx * self.block + tid,
                        grid_x * self.block,
                    )
                    cute.arch.sync_threads()
            if tid == 0:
                _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL))


RubinDepRaggedScRsBf16RmsNormKernel.kernel.set_name_prefix(
    RubinDepRaggedScRsBf16RmsNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_sc_rs_bf16_rmsnorm(
    width: int,
    world: int,
    block: int,
    max_ctas: int,
    quant: int,
    skip_bf16: bool = False,
    phase: int = 0,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=VECTOR)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepRaggedScRsBf16RmsNormKernel(
        width, world, block, max_ctas, quant, skip_bf16=skip_bf16, phase=phase
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        cute.runtime.make_fake_compact_tensor(BFloat16, (w,), assumed_align=8),
        cute.runtime.make_fake_tensor(
            BFloat16, (rows, w), stride=(cute.sym_int64(divisibility=VECTOR), 1), assumed_align=8
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


class RubinDepRaggedScRsBf16V2Kernel:
    """128-bit v4.b32, zero-idle-thread, ring-rotated, L2-chunked Ragged DEP4 RS+RMSNorm."""

    def __init__(
        self,
        width: int,
        world: int,
        max_ctas: int = 848,
        quant: int = act_quant.NONE,
        chunk_waves: int = 0,
        ring_rotate: bool = True,
        skip_bf16: bool = False,
        phase: int = 0,
    ):
        assert width % 256 == 0 and world == 4
        self.width = width
        self.phase = int(phase)
        self.world = world
        self.block = width // 8
        assert self.block % 32 == 0 and self.block <= 512
        self.n_warps = self.block // 32
        self.max_ctas = max_ctas
        self.quant = quant
        self.skip_bf16 = bool(skip_bf16 and quant != act_quant.NONE)
        self.chunk_waves = int(chunk_waves)
        self.ring_rotate = bool(ring_rotate)
        self.src_row_bytes = width * 4
        self.wire_row_bytes = width * 2
        self.padded_cols = act_quant.padded_scale_cols(width)

    @cute.jit
    def __call__(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
        stream,
    ):
        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        if cutlass.const_expr(self.phase == 2):
            own01 = s1 if rank == Int32(1) else s0
            own23 = s3 if rank == Int32(3) else s2
            own_r = own23 if rank >= Int32(2) else own01
            mx = own_r if own_r >= Int32(1) else Int32(1)
        else:
            mx = mx01 if mx01 >= mx23 else mx23
            if mx < Int32(1):
                mx = Int32(1)
        grid_x = mx if mx < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            src_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            max_rank_rows,
            weight,
            out,
            q_scale,
            q_data,
            q_sf,
            s0,
            s1,
            s2,
            s3,
            rank,
            factor,
            eps,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        src_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        max_rank_rows: Int32,
        weight: cute.Tensor,
        out: cute.Tensor,
        q_scale: cute.Tensor,
        q_data: cute.Tensor,
        q_sf: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        factor: Float32,
        eps: Float32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        warp_id = tid >> Int32(5)
        lane_id = tid & Int32(31)

        smem = cutlass.memory.SmemAllocator()
        warp_sums = smem.allocate_tensor(
            Float32, cute.make_layout((self.n_warps,)), byte_alignment=16
        )
        meta = smem.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=16)
        scale_s = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=16)

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()

        w_vecs = cute.zipped_divide(weight, (8,))
        wf = cute.make_rmem_tensor((8,), BFloat16)
        cute.autovec_copy(w_vecs[(None, tid)], wf)
        wf_f32 = cute.make_rmem_tensor((8,), Float32)
        for e in cutlass.range_constexpr(8):
            wf_f32[e] = Float32(wf[e])

        qc = (
            act_quant.QuantConstants(self.quant, q_scale)
            if cutlass.const_expr(self.quant != act_quant.NONE)
            else None
        )
        if tid == Int32(0):
            gstep = _ld_acquire_gpu_u32(ring_state)
            meta[0] = gstep
            meta[1] = gstep & Int32(NUM_SLOTS - 1)
        cute.arch.sync_threads()
        gstep = meta[0]
        slot = meta[1]

        peers = (p0, p1, p2, p3)
        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        slot_off = Int64(slot) * Int64(buf_bytes)
        peer_stride_bytes = Int64(max_rank_rows) * Int64(self.wire_row_bytes)
        own_peer_off = Int64(rank) * peer_stride_bytes
        local_slot = local_ptr + slot_off

        own_rows = Int32(0)
        own_off = Int32(0)
        for q in cutlass.range_constexpr(4):
            if q == rank:
                own_rows = sizes[q]
                own_off = offs[q]
        own_src_base = src_ptr + Int64(own_off) * Int64(self.src_row_bytes)

        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        max_s = mx01 if mx01 >= mx23 else mx23

        if cutlass.const_expr(self.phase != 2):
            if bidx == Int32(0):
                if tid == Int32(0):
                    for q in cutlass.range_constexpr(4):
                        if q != rank:
                            if sizes[q] == Int32(0):
                                _st_v2_volatile(
                                    peers[q] + slot_off + own_peer_off,
                                    Int32(0),
                                    Int32(0),
                                )

        tid_src_off = Int64(tid) * Int64(32)
        tid_wire_off = Int64(tid) * Int64(16)
        j0 = tid * Int32(2)
        j1 = j0 + Int32(1)

        if cutlass.const_expr(self.chunk_waves > 0):
            c_step = Int32(self.chunk_waves) * grid_x
        else:
            c_step = max_s if max_s > Int32(0) else Int32(1)

        c_start = Int32(0)
        while c_start < max_s:
            c_end = c_start + c_step

            if cutlass.const_expr(self.phase != 2):
                for d in cutlass.range_constexpr(1, 4):
                    if cutlass.const_expr(self.ring_rotate):
                        q_target = (rank + Int32(d)) & Int32(3)
                    else:
                        q_target = Int32(d) if Int32(d) != rank else Int32(0)
                    for q in cutlass.range_constexpr(4):
                        if q == q_target:
                            sq = sizes[q]
                            q_end = sq if sq < c_end else c_end
                            if c_start < q_end:
                                src_q_base = src_ptr + Int64(offs[q]) * Int64(self.src_row_bytes)
                                dst_q_base = peers[q] + slot_off + own_peer_off
                                for row in cutlass.range(c_start + bidx, q_end, grid_x, unroll=1):
                                    srow = (
                                        src_q_base
                                        + Int64(row) * Int64(self.src_row_bytes)
                                        + tid_src_off
                                    )
                                    drow = (
                                        dst_q_base
                                        + Int64(row) * Int64(self.wire_row_bytes)
                                        + tid_wire_off
                                    )
                                    wa = _ld_v4(srow)
                                    wb = _ld_v4(srow + Int64(16))
                                    bp0 = _pack_f32x2_bf16_sanitized(wa[0], wa[1])
                                    bp1 = _pack_f32x2_bf16_sanitized(wa[2], wa[3])
                                    bp2 = _pack_f32x2_bf16_sanitized(wb[0], wb[1])
                                    bp3 = _pack_f32x2_bf16_sanitized(wb[2], wb[3])
                                    _st_v4_volatile(drow, bp0, bp1, bp2, bp3)

            o_end = (
                Int32(0)
                if cutlass.const_expr(self.phase == 1)
                else (own_rows if own_rows < c_end else c_end)
            )
            for row in cutlass.range(c_start + bidx, o_end, grid_x, unroll=1):
                src_row_off = Int64(row) * Int64(self.src_row_bytes)
                wire_row_off = Int64(row) * Int64(self.wire_row_bytes)
                own_row = own_src_base + src_row_off + tid_src_off
                owa = _ld_v4(own_row)
                owb = _ld_v4(own_row + Int64(16))

                f_arr = cute.make_rmem_tensor((32,), Float32)
                arrived = cute.make_rmem_tensor((4,), Int32)
                for r in cutlass.range_constexpr(4):
                    if r == rank:
                        f_arr[r * 8 + 0] = _i32_to_f32_bits(owa[0])
                        f_arr[r * 8 + 1] = _i32_to_f32_bits(owa[1])
                        f_arr[r * 8 + 2] = _i32_to_f32_bits(owa[2])
                        f_arr[r * 8 + 3] = _i32_to_f32_bits(owa[3])
                        f_arr[r * 8 + 4] = _i32_to_f32_bits(owb[0])
                        f_arr[r * 8 + 5] = _i32_to_f32_bits(owb[1])
                        f_arr[r * 8 + 6] = _i32_to_f32_bits(owb[2])
                        f_arr[r * 8 + 7] = _i32_to_f32_bits(owb[3])
                        arrived[r] = Int32(1)
                    else:
                        arrived[r] = Int32(0)

                done = Int32(0)
                while done == Int32(0):
                    done = Int32(1)
                    for r in cutlass.range_constexpr(4):
                        if arrived[r] == Int32(0):
                            paddr = (
                                local_slot
                                + Int64(r) * peer_stride_bytes
                                + wire_row_off
                                + tid_wire_off
                            )
                            pw0, pw1, pw2, pw3 = _ld_volatile_v4(paddr)
                            if _clean4_sentinel(pw0, pw1, pw2, pw3) != Int32(0):
                                u0, u1 = _unpack_bf16x2(pw0)
                                u2, u3 = _unpack_bf16x2(pw1)
                                u4, u5 = _unpack_bf16x2(pw2)
                                u6, u7 = _unpack_bf16x2(pw3)
                                f_arr[r * 8 + 0] = u0
                                f_arr[r * 8 + 1] = u1
                                f_arr[r * 8 + 2] = u2
                                f_arr[r * 8 + 3] = u3
                                f_arr[r * 8 + 4] = u4
                                f_arr[r * 8 + 5] = u5
                                f_arr[r * 8 + 6] = u6
                                f_arr[r * 8 + 7] = u7
                                _st_volatile_v4_sentinel(paddr)
                                arrived[r] = Int32(1)
                            else:
                                done = Int32(0)

                vals = cute.make_rmem_tensor((8,), Float32)
                sq = Float32(0.0)
                for e in cutlass.range_constexpr(8):
                    s = Float32(0.0)
                    for r_acc in cutlass.range_constexpr(4):
                        s = add_rn(s, f_arr[r_acc * 8 + e])
                    v = _round_f32_bf16_f32(s)
                    vals[e] = v
                    sq = add_rn(sq, mul_rn(v, v))

                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=16))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=8))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=4))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=2))
                sq = add_rn(sq, cute.arch.shuffle_sync_bfly(sq, offset=1))
                if lane_id == Int32(0):
                    warp_sums[warp_id] = sq
                cute.arch.sync_threads()
                if tid == Int32(0):
                    rs = warp_sums[0]
                    for wi in cutlass.range_constexpr(1, self.n_warps):
                        rs = add_rn(rs, warp_sums[wi])
                    scale_s[0] = rsqrt_approx(add_rn(mul_rn(rs, factor), eps))
                cute.arch.sync_threads()
                inv = scale_s[0]

                res = cute.make_rmem_tensor((8,), BFloat16)
                for e in cutlass.range_constexpr(8):
                    res[e] = BFloat16(mul_rn(_round_f32_bf16_f32(mul_rn(vals[e], inv)), wf_f32[e]))
                if cutlass.const_expr(not self.skip_bf16):
                    o_vecs = cute.zipped_divide(out[row, None], (8,))
                    cute.autovec_copy(res, o_vecs[(None, tid)])

                if cutlass.const_expr(self.quant != act_quant.NONE):
                    q0 = Float32(res[0])
                    q1 = Float32(res[1])
                    q2 = Float32(res[2])
                    q3 = Float32(res[3])
                    q4 = Float32(res[4])
                    q5 = Float32(res[5])
                    q6 = Float32(res[6])
                    q7 = Float32(res[7])
                    if cutlass.const_expr(self.quant == act_quant.FP8):
                        c0 = act_quant.e4m3x4(q0, q1, q2, q3, qc.factor)
                        c1 = act_quant.e4m3x4(q4, q5, q6, q7, qc.factor)
                        q_data[row, j0] = c0
                        q_data[row, j1] = c1
                    else:
                        m0 = act_quant.abs_max4(q0, q1, q2, q3)
                        m1 = act_quant.abs_max4(q4, q5, q6, q7)
                        m8 = act_quant.max_f32(m0, m1)
                        vmax = act_quant.max_f32(m8, cute.arch.shuffle_sync_bfly(m8, offset=1))
                        byte, os_f = act_quant.nvfp4_block_scale(
                            vmax, qc.sf_scale, qc.rcp_sf_scale, qc.rcp_six
                        )
                        c0 = act_quant.e2m1x4(q0, q1, q2, q3, os_f)
                        c1 = act_quant.e2m1x4(q4, q5, q6, q7, os_f)
                        q_data[row, j0] = Int16(c0)
                        q_data[row, j1] = Int16(c1)
                        if (tid & Int32(1)) == Int32(0):
                            act_quant.store_scale(q_sf, row, j0, self.padded_cols, byte)
                cute.arch.sync_threads()

            c_start = c_end

        if cutlass.const_expr(self.phase == 1):
            if cutlass.const_expr(ENABLE_PDL):
                if tid == Int32(0):
                    _gdc_launch()
        else:
            if own_rows == Int32(0):
                if bidx == Int32(0):
                    if tid == Int32(0):
                        for r in cutlass.range_constexpr(4):
                            if r != rank:
                                paddr = local_slot + Int64(r) * peer_stride_bytes
                                pw0, pw1 = _ld_volatile_v2(paddr)
                                while _clean2_sentinel(pw0, pw1) == Int32(0):
                                    pw0, pw1 = _ld_volatile_v2(paddr)
                                _st_volatile_v2_sentinel(paddr)

            if cutlass.const_expr(self.quant == act_quant.NVFP4):
                if own_rows > Int32(0):
                    act_quant.zero_scale_pad(
                        q_sf,
                        own_rows,
                        self.padded_cols,
                        bidx * self.block + tid,
                        grid_x * self.block,
                    )
                    cute.arch.sync_threads()
            if tid == Int32(0):
                _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL))


RubinDepRaggedScRsBf16V2Kernel.kernel.set_name_prefix(
    RubinDepRaggedScRsBf16V2Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_sc_rs_bf16_v2(
    width: int,
    max_ctas: int,
    quant: int,
    chunk_waves: int,
    ring_rotate: bool = True,
    skip_bf16: bool = False,
    phase: int = 0,
):
    rows, w = cute.sym_int(), cute.sym_int(divisibility=8)
    q_code = Int32 if quant == act_quant.FP8 else Int16
    kern = RubinDepRaggedScRsBf16V2Kernel(
        width,
        4,
        max_ctas=max_ctas,
        quant=quant,
        chunk_waves=chunk_waves,
        ring_rotate=ring_rotate,
        skip_bf16=skip_bf16,
        phase=phase,
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        cute.runtime.make_fake_compact_tensor(BFloat16, (w,), assumed_align=16),
        cute.runtime.make_fake_tensor(
            BFloat16, (rows, w), stride=(cute.sym_int64(divisibility=8), 1), assumed_align=16
        ),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        cute.runtime.make_fake_tensor(
            q_code, (rows, cute.sym_int()), stride=(cute.sym_int64(), 1), assumed_align=4
        ),
        cute.runtime.make_fake_compact_tensor(Int8, (cute.sym_int(),), assumed_align=4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        Float32(1.0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def build_rubin_dep_ragged_sc_rs_bf16(
    mapping, latent: int, max_rank_rows: int, device: torch.device, *, use_v2: bool | None = None
) -> RubinDepScRing | None:
    """Build 4-slot self-clean IPC ring for BF16-wire ragged DEP2/DEP4 RS+RMSNorm."""
    from ..rubin_tcgen05 import is_sm107

    world = mapping.tp_size
    if world not in (2, 4) or latent % 64 != 0 or max_rank_rows <= 0 or not is_sm107(device):
        return None
    try:
        cap = min(max_rank_rows, 16384)
        buf_bytes = world * cap * latent * 2
        if NUM_SLOTS * buf_bytes > (1 << 62):
            return None
        ring = _build_sc_ring(mapping, cap, buf_bytes, AG_SENTINEL, device)
        if ring is None:
            return None
        v2_ok = (
            (_SM107_RAGGED_RS_V2 if use_v2 is None else bool(use_v2))
            and world == 4
            and latent % 256 == 0
            and 256 <= latent <= 4096
        )
        with torch.cuda.device(device):
            block = _nvls_poll_block(latent, VECTOR)
            for ctas in (424, 848):
                _compile_dep_ragged_sc_rs_bf16_rmsnorm(
                    latent, world, block, ctas, act_quant.NONE, False, 1
                )
                for qk in (act_quant.NONE, act_quant.FP8, act_quant.NVFP4):
                    _compile_dep_ragged_sc_rs_bf16_rmsnorm(latent, world, block, ctas, qk, False, 2)
            if v2_ok:
                _compile_dep_ragged_sc_rs_bf16_v2(latent, 848, act_quant.NONE, 0, True, False, 1)
                for qk in (act_quant.NONE, act_quant.FP8, act_quant.NVFP4):
                    _compile_dep_ragged_sc_rs_bf16_v2(latent, 848, qk, 0, True, False, 2)
        ring._use_v2 = v2_ok  # type: ignore[attr-defined]
        return ring
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 ragged self-clean BF16 DEP RS disabled ({type(error).__name__}: {error})"
        )
        return None


def rubin_dep_reducescatter_ragged_bf16_rmsnorm(
    mixed: torch.Tensor,
    sizes: list[int],
    norm_weight: torch.Tensor,
    eps: float,
    ring: RubinDepScRing,
    *,
    quant_kind: str = "none",
    scale: torch.Tensor | None = None,
    max_ctas: int = 424,
) -> torch.Tensor:
    """Two-phase non-blocking 1-hop CuTe DSL self-clean BF16-wire ragged DEP ReduceScatter + RMSNorm."""
    total_rows, width = mixed.shape
    assert mixed.dtype == torch.float32 and total_rows == sum(sizes)
    assert max(sizes) <= ring.max_rows
    s0 = int(sizes[0])
    s1 = int(sizes[1])
    s2 = int(sizes[2]) if ring.world > 2 else 0
    s3 = int(sizes[3]) if ring.world > 3 else 0
    own_rows = int(sizes[ring.rank])
    xc = _align_tensor(mixed, 16)
    norm_weight = _align_tensor(norm_weight, 16)
    out = torch.empty((own_rows, width), dtype=norm_weight.dtype, device=mixed.device)
    unused_f32 = ring.ring_state.view(torch.float32)[:1]
    if own_rows > 0:
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(
            quant_kind, scale, own_rows, width, out, unused_f32
        )
        out_arg = out
    else:
        out_arg = norm_weight.view(1, width)
        qkind, qbuf, q_scale, q_data, q_sf = _prep_quant_args(
            "none", None, 1, width, out_arg, unused_f32
        )
    max_r = max(s0, s1, s2, s3)
    min_r = min(s0, s1, s2, s3)
    skewed_1p3d = (max_r - min_r) > 2048 and min_r > 0
    use_v2 = bool(getattr(ring, "_use_v2", _SM107_RAGGED_RS_V2))
    with torch.cuda.device(mixed.device):
        if (
            use_v2
            and not skewed_1p3d
            and ring.world == 4
            and width % 256 == 0
            and 256 <= width <= 4096
        ):
            fn_pub = _compile_dep_ragged_sc_rs_bf16_v2(
                width, 848, act_quant.NONE, 0, True, False, 1
            )
            fn_con = _compile_dep_ragged_sc_rs_bf16_v2(width, 848, qkind, 0, True, False, 2)
        else:
            block = _nvls_poll_block(width, VECTOR)
            fn_pub = _compile_dep_ragged_sc_rs_bf16_rmsnorm(
                width, ring.world, block, int(max_ctas), act_quant.NONE, False, 1
            )
            fn_con = _compile_dep_ragged_sc_rs_bf16_rmsnorm(
                width, ring.world, block, int(max_ctas), qkind, False, 2
            )
        p0, p1, p2, p3 = ring.peer_ptrs
        pub_args = (
            int(xc.data_ptr()),
            ring.local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring.ring_state_ptr,
            ring.buf_bytes,
            ring.max_rows,
            norm_weight,
            out_arg,
            q_scale,
            q_data.view(torch.int16),
            q_sf,
            s0,
            s1,
            s2,
            s3,
            ring.rank,
            mean_factor(max(own_rows, 1), width),
            float(eps),
        )
        con_args = (*pub_args[:12], q_data, *pub_args[13:])
        fn_pub(*pub_args)
        fn_con(*con_args)
    if quant_kind == "nvfp4":
        if out.shape[0] == 0:
            return (
                out,
                torch.empty((0, width // 2), dtype=torch.uint8, device=out.device),
                torch.empty((0,), dtype=torch.uint8, device=out.device),
            )
        return out, qbuf[0], qbuf[1]
    if quant_kind == "fp8":
        if out.shape[0] == 0:
            return out, torch.empty((0, width), dtype=torch.float8_e4m3fn, device=out.device)
        return out, qbuf[0]
    return out


# ---------------------------------------------------------------------------
# Kernel 4: V2 Zero-SMEM Register-Direct Multi-CTA DEP AllGather (Uniform + Ragged)
# ---------------------------------------------------------------------------


@cute.jit
def _quant_block16(
    lat_row: Int64, blk: Int32, sf_scale: Float32, rcp_sf_scale: Float32, rcp_six: Float32
):
    b_addr = lat_row + Int64(blk) * 32
    raw0 = _ld_v4(b_addr)
    raw1 = _ld_v4(b_addr + 16)
    v0, v1 = _unpack_bf16x2(raw0[0])
    v2, v3 = _unpack_bf16x2(raw0[1])
    v4, v5 = _unpack_bf16x2(raw0[2])
    v6, v7 = _unpack_bf16x2(raw0[3])
    v8, v9 = _unpack_bf16x2(raw1[0])
    v10, v11 = _unpack_bf16x2(raw1[1])
    v12, v13 = _unpack_bf16x2(raw1[2])
    v14, v15 = _unpack_bf16x2(raw1[3])
    m0 = act_quant.abs_max4(v0, v1, v2, v3)
    m1 = act_quant.abs_max4(v4, v5, v6, v7)
    m2 = act_quant.abs_max4(v8, v9, v10, v11)
    m3 = act_quant.abs_max4(v12, v13, v14, v15)
    vmax = act_quant.max_f32(act_quant.max_f32(m0, m1), act_quant.max_f32(m2, m3))
    sfb, osc = act_quant.nvfp4_block_scale(vmax, sf_scale, rcp_sf_scale, rcp_six)
    c0 = act_quant.e2m1x4(v0, v1, v2, v3, osc)
    c1 = act_quant.e2m1x4(v4, v5, v6, v7, osc)
    c2 = act_quant.e2m1x4(v8, v9, v10, v11, osc)
    c3 = act_quant.e2m1x4(v12, v13, v14, v15, osc)
    return c0 | (c1 << Int32(16)), c2 | (c3 << Int32(16)), sfb


def _ag_v2_split_and_block(
    width: int, topk: int, rows: int, max_ctas: int = 212
) -> tuple[int, int]:
    sf_vecs = width // 256
    kw_vecs = (topk + 3) // 4
    row_split = 1
    for cand in (4, 3, 2, 1):
        if sf_vecs % cand == 0:
            if rows * cand <= max_ctas or rows <= 32:
                row_split = cand
                break
    sf_per = sf_vecs // row_split
    fp4_per = sf_per * 8
    need = max(fp4_per + sf_per + 2 * kw_vecs, fp4_per)
    p2 = 1 << max(0, need - 1).bit_length()
    block = max(32, min(p2, 128))
    return row_split, block


class RubinDepRaggedScAgNvfp4Kernel:
    """Zero-SMEM register-direct multi-CTA 1-hop self-clean RAGGED DEP inline NVFP4 quant + AG.

    Supports both cyclic P2P unicast and hardware NVLS multicast (`use_nvls=True`).
    Lockstep-safe for TB4.1 1M ragged mixed prefill+decode steps (including `own_rows == 0`).
    """

    def __init__(
        self,
        width: int,
        topk: int,
        world: int,
        row_split: int,
        block: int,
        max_ctas: int = 212,
        use_nvls: bool = False,
        phase: int = 0,
    ):
        self.phase = int(phase)
        assert width % 256 == 0 and (width // 256) % row_split == 0 and block % 32 == 0
        self.width = width
        self.topk = topk
        self.world = world
        self.row_split = row_split
        self.block = block
        self.max_ctas = max_ctas
        self.use_nvls = use_nvls
        (
            self.fp4_bytes,
            self.sf_bytes,
            self.sf_words,
            self.kw_bytes,
            self.n_vecs,
            self.row_ipc_bytes,
        ) = _ag_row_layout(width, topk)
        self.fp4_vecs = self.fp4_bytes // 16
        self.sf_vecs = width // 256
        self.kw_vecs = (topk + 3) // 4
        self.v_sf0 = self.fp4_vecs
        self.v_id0 = self.v_sf0 + self.sf_vecs
        self.v_w0 = self.v_id0 + self.kw_vecs
        self.sf_per_slice = self.sf_vecs // row_split
        self.fp4_per_slice = self.sf_per_slice * 8
        self.fp4_iters = (self.fp4_per_slice + block - 1) // block
        self.poll_max_0 = self.fp4_per_slice + self.sf_per_slice + 2 * self.kw_vecs
        self.poll_iters = (self.poll_max_0 + block - 1) // block

    @cute.jit
    def __call__(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        max_rank_rows: Int32,
        inv_scale: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
        stream,
    ):
        mx01 = s0 if s0 >= s1 else s1
        mx23 = s2 if s2 >= s3 else s3
        mx = mx01 if mx01 >= mx23 else mx23
        if mx < Int32(1):
            mx = Int32(1)
        total_tasks = mx * Int32(self.row_split)
        grid_x = total_tasks if total_tasks < Int32(self.max_ctas) else Int32(self.max_ctas)
        self.kernel(
            lat_ptr,
            ids_ptr,
            w_ptr,
            out_fp4_ptr,
            out_sf_ptr,
            out_ids_ptr,
            out_w_ptr,
            local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring_state,
            buf_bytes,
            max_rank_rows,
            inv_scale,
            s0,
            s1,
            s2,
            s3,
            rank,
        ).launch(grid=(grid_x, 1, 1), block=(self.block, 1, 1), stream=stream, use_pdl=ENABLE_PDL)

    @cute.kernel
    def kernel(
        self,
        lat_ptr: Int64,
        ids_ptr: Int64,
        w_ptr: Int64,
        out_fp4_ptr: Int64,
        out_sf_ptr: Int64,
        out_ids_ptr: Int64,
        out_w_ptr: Int64,
        local_ptr: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        ring_state: Int64,
        buf_bytes: Int64,
        max_rank_rows: Int32,
        inv_scale: cute.Tensor,
        s0: Int32,
        s1: Int32,
        s2: Int32,
        s3: Int32,
        rank: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        if cutlass.const_expr(ENABLE_PDL):
            _gdc_wait()

        sf_scale = Float32(inv_scale[0])
        rcp_sf_scale = act_quant.rcp_approx_ftz(sf_scale)
        rcp_six = act_quant.rcp_approx_ftz(Float32(6.0))
        gstep = _ld_acquire_gpu_u32(ring_state)
        slot = gstep & Int32(NUM_SLOTS - 1)

        peers = (p0, p1, p2, p3)
        sizes = (s0, s1, s2, s3)
        offs = (Int32(0), s0, s0 + s1, s0 + s1 + s2)
        own_rows = Int32(0)
        own_off = Int32(0)
        for q in cutlass.range_constexpr(self.world):
            if q == rank:
                own_rows = sizes[q]
                own_off = offs[q]

        slot_off = Int64(slot) * Int64(buf_bytes)
        peer_stride_bytes = Int64(max_rank_rows) * Int64(self.row_ipc_bytes)
        own_peer_off = Int64(rank) * peer_stride_bytes
        row_lat_bytes = Int64(self.width * 2)
        mc_own_base = p0 + slot_off + own_peer_off

        # Phase 1: quantize & push own `own_rows` to local output and all peers.
        # If own_rows == 0, write a 16-byte ack so all peers still advance in lockstep.
        if cutlass.const_expr(self.phase != 2):
            if own_rows == Int32(0) and bidx == Int32(0) and tid == Int32(0):
                if cutlass.const_expr(self.use_nvls):
                    _multimem_st_v4_b32(mc_own_base, Int32(0), Int32(0), Int32(0), Int32(0))
                else:
                    for d in cutlass.range_constexpr(1, self.world):
                        q = (rank + d) % self.world
                        for qi in cutlass.range_constexpr(self.world):
                            if qi == q:
                                _st_v4_volatile(
                                    peers[qi] + slot_off + own_peer_off,
                                    Int32(0),
                                    Int32(0),
                                    Int32(0),
                                    Int32(0),
                                )
        own_tasks = (
            Int32(0) if cutlass.const_expr(self.phase == 2) else (own_rows * Int32(self.row_split))
        )
        for task in cutlass.range(bidx, own_tasks, grid_x, unroll=1):
            row = task // Int32(self.row_split)
            s = task % Int32(self.row_split)
            v0 = s * Int32(self.fp4_per_slice)
            sv0 = s * Int32(self.sf_per_slice)
            own_dst_row = Int64(own_off + row)
            lat_row = lat_ptr + Int64(row) * row_lat_bytes
            fp4_dst = out_fp4_ptr + own_dst_row * Int64(self.fp4_bytes)
            sf_dst = out_sf_ptr + own_dst_row * Int64(self.sf_bytes)
            row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)

            for it in cutlass.range_constexpr(self.fp4_iters):
                lv = tid + it * self.block
                v = v0 + lv
                p16 = Int32(0)
                if lv < self.fp4_per_slice:
                    w0, w1, sfb0 = _quant_block16(lat_row, v * 2, sf_scale, rcp_sf_scale, rcp_six)
                    w2, w3, sfb1 = _quant_block16(
                        lat_row, v * 2 + 1, sf_scale, rcp_sf_scale, rcp_six
                    )
                    sw0 = _sanitize_u32_fp4(w0)
                    sw1 = _sanitize_u32_fp4(w1)
                    sw2 = _sanitize_u32_fp4(w2)
                    sw3 = _sanitize_u32_fp4(w3)
                    _st_v4_global(fp4_dst + Int64(v) * 16, sw0, sw1, sw2, sw3)
                    v_off = row_ipc_off + Int64(v) * 16
                    if cutlass.const_expr(self.use_nvls):
                        _multimem_st_v4_b32(mc_own_base + v_off, sw0, sw1, sw2, sw3)
                    else:
                        for d in cutlass.range_constexpr(1, self.world):
                            q = (rank + d) % self.world
                            for qi in cutlass.range_constexpr(self.world):
                                if qi == q:
                                    _st_v4_volatile(
                                        peers[qi] + slot_off + own_peer_off + v_off,
                                        sw0,
                                        sw1,
                                        sw2,
                                        sw3,
                                    )
                    p16 = (sfb0 & Int32(0xFF)) | ((sfb1 & Int32(0xFF)) << Int32(8))
                p16_hi = cute.arch.shuffle_sync_down(p16, 1)
                sf32 = p16 | (p16_hi << Int32(16))
                sf_w1 = cute.arch.shuffle_sync_down(sf32, 2)
                sf_w2 = cute.arch.shuffle_sync_down(sf32, 4)
                sf_w3 = cute.arch.shuffle_sync_down(sf32, 6)
                if lv < self.fp4_per_slice:
                    if (lv & Int32(7)) == Int32(0):
                        sv = sv0 + (lv >> Int32(3))
                        ssf0 = _sanitize_u32_f32(sf32)
                        ssf1 = _sanitize_u32_f32(sf_w1)
                        ssf2 = _sanitize_u32_f32(sf_w2)
                        ssf3 = _sanitize_u32_f32(sf_w3)
                        _st_v4_global(sf_dst + Int64(sv) * 16, ssf0, ssf1, ssf2, ssf3)
                        sv_off = row_ipc_off + Int64(self.v_sf0 + sv) * 16
                        if cutlass.const_expr(self.use_nvls):
                            _multimem_st_v4_b32(mc_own_base + sv_off, ssf0, ssf1, ssf2, ssf3)
                        else:
                            for d in cutlass.range_constexpr(1, self.world):
                                q = (rank + d) % self.world
                                for qi in cutlass.range_constexpr(self.world):
                                    if qi == q:
                                        _st_v4_volatile(
                                            peers[qi] + slot_off + own_peer_off + sv_off,
                                            ssf0,
                                            ssf1,
                                            ssf2,
                                            ssf3,
                                        )

            if s == Int32(0):
                if cutlass.const_expr(self.topk % 4 == 0):
                    if tid < self.kw_vecs:
                        src_kw = Int64(row) * Int64(self.kw_bytes) + Int64(tid) * 16
                        dst_kw = own_dst_row * Int64(self.kw_bytes) + Int64(tid) * 16
                        id_raw = _ld_v4(ids_ptr + src_kw)
                        idv = (
                            _sanitize_u32_id(id_raw[0]),
                            _sanitize_u32_id(id_raw[1]),
                            _sanitize_u32_id(id_raw[2]),
                            _sanitize_u32_id(id_raw[3]),
                        )
                        wv = _ld_v4(w_ptr + src_kw)
                        ws0 = _sanitize_u32_f32(wv[0])
                        ws1 = _sanitize_u32_f32(wv[1])
                        ws2 = _sanitize_u32_f32(wv[2])
                        ws3 = _sanitize_u32_f32(wv[3])
                        _st_v4_global(out_ids_ptr + dst_kw, idv[0], idv[1], idv[2], idv[3])
                        _st_v4_global(out_w_ptr + dst_kw, ws0, ws1, ws2, ws3)
                        id_off = row_ipc_off + Int64(self.v_id0 + tid) * 16
                        w_off = row_ipc_off + Int64(self.v_w0 + tid) * 16
                        if cutlass.const_expr(self.use_nvls):
                            _multimem_st_v4_b32(
                                mc_own_base + id_off, idv[0], idv[1], idv[2], idv[3]
                            )
                            _multimem_st_v4_b32(mc_own_base + w_off, ws0, ws1, ws2, ws3)
                        else:
                            for d in cutlass.range_constexpr(1, self.world):
                                q = (rank + d) % self.world
                                for qi in cutlass.range_constexpr(self.world):
                                    if qi == q:
                                        _st_v4_volatile(
                                            peers[qi] + slot_off + own_peer_off + id_off,
                                            idv[0],
                                            idv[1],
                                            idv[2],
                                            idv[3],
                                        )
                                        _st_v4_volatile(
                                            peers[qi] + slot_off + own_peer_off + w_off,
                                            ws0,
                                            ws1,
                                            ws2,
                                            ws3,
                                        )
                else:
                    if tid < 32:
                        id_val = Int32(0)
                        ws = Int32(0)
                        if tid < self.topk:
                            src_kw = Int64(row) * Int64(self.kw_bytes) + Int64(tid) * 4
                            dst_kw = own_dst_row * Int64(self.kw_bytes) + Int64(tid) * 4
                            id_val = _sanitize_u32_id(_ld_u32_global(ids_ptr + src_kw))
                            ws = _sanitize_u32_f32(_ld_u32_global(w_ptr + src_kw))
                            _st_u32_global(out_ids_ptr + dst_kw, id_val)
                            _st_u32_global(out_w_ptr + dst_kw, ws)
                        id1 = cute.arch.shuffle_sync_down(id_val, 1)
                        id2 = cute.arch.shuffle_sync_down(id_val, 2)
                        id3 = cute.arch.shuffle_sync_down(id_val, 3)
                        ws1 = cute.arch.shuffle_sync_down(ws, 1)
                        ws2 = cute.arch.shuffle_sync_down(ws, 2)
                        ws3 = cute.arch.shuffle_sync_down(ws, 3)
                        if (tid & Int32(3)) == Int32(0):
                            kv = tid >> Int32(2)
                            if kv < self.kw_vecs:
                                id_off = row_ipc_off + Int64(self.v_id0 + kv) * 16
                                w_off = row_ipc_off + Int64(self.v_w0 + kv) * 16
                                if cutlass.const_expr(self.use_nvls):
                                    _multimem_st_v4_b32(mc_own_base + id_off, id_val, id1, id2, id3)
                                    _multimem_st_v4_b32(mc_own_base + w_off, ws, ws1, ws2, ws3)
                                else:
                                    for d in cutlass.range_constexpr(1, self.world):
                                        q = (rank + d) % self.world
                                        for qi in cutlass.range_constexpr(self.world):
                                            if qi == q:
                                                _st_v4_volatile(
                                                    peers[qi] + slot_off + own_peer_off + id_off,
                                                    id_val,
                                                    id1,
                                                    id2,
                                                    id3,
                                                )
                                                _st_v4_volatile(
                                                    peers[qi] + slot_off + own_peer_off + w_off,
                                                    ws,
                                                    ws1,
                                                    ws2,
                                                    ws3,
                                                )

        if cutlass.const_expr(self.phase == 1):
            if cutlass.const_expr(ENABLE_PDL):
                if tid == Int32(0):
                    _gdc_launch()
        else:
            # Phase 2: cyclic self-clean 128-bit poll & direct unpack for each peer rank's `sizes[r]` rows.
            local_slot = local_ptr + slot_off
            for d in cutlass.range_constexpr(1, self.world):
                r = (rank + self.world - d) % self.world
                sr = Int32(0)
                off_r = Int32(0)
                for ri in cutlass.range_constexpr(self.world):
                    if ri == r:
                        sr = sizes[ri]
                        off_r = offs[ri]
                r_tasks = sr * Int32(self.row_split)
                r_base = local_slot + Int64(r) * peer_stride_bytes
                if sr == Int32(0):
                    if bidx == Int32(0) and tid == Int32(0):
                        pw = _ld_volatile_v4(r_base)
                        while _clean4_ag_sentinel(pw[0], pw[1], pw[2], pw[3]) == 0:
                            pw = _ld_volatile_v4(r_base)
                        _st_volatile_v4_ag_sentinel(r_base)
                for task in cutlass.range(bidx, r_tasks, grid_x, unroll=1):
                    row = task // Int32(self.row_split)
                    s = task % Int32(self.row_split)
                    v0 = s * Int32(self.fp4_per_slice)
                    sv0 = s * Int32(self.sf_per_slice)
                    n_poll = (
                        Int32(self.poll_max_0)
                        if s == Int32(0)
                        else Int32(self.fp4_per_slice + self.sf_per_slice)
                    )
                    row_ipc_off = Int64(row) * Int64(self.row_ipc_bytes)
                    dst_row = Int64(off_r + row)
                    for it in cutlass.range_constexpr(self.poll_iters):
                        p = tid + it * self.block
                        if p < n_poll:
                            kind = Int32(0)
                            v_ipc = Int32(0)
                            sub_idx = Int32(0)
                            if p < self.fp4_per_slice:
                                kind = Int32(0)
                                v_ipc = v0 + p
                                sub_idx = v_ipc
                            elif p < self.fp4_per_slice + self.sf_per_slice:
                                kind = Int32(1)
                                sub_idx = sv0 + (p - self.fp4_per_slice)
                                v_ipc = self.v_sf0 + sub_idx
                            elif p < self.fp4_per_slice + self.sf_per_slice + self.kw_vecs:
                                kind = Int32(2)
                                sub_idx = p - (self.fp4_per_slice + self.sf_per_slice)
                                v_ipc = self.v_id0 + sub_idx
                            else:
                                kind = Int32(3)
                                sub_idx = p - (
                                    self.fp4_per_slice + self.sf_per_slice + self.kw_vecs
                                )
                                v_ipc = self.v_w0 + sub_idx

                            paddr = r_base + row_ipc_off + Int64(v_ipc) * 16
                            pw = _ld_volatile_v4(paddr)
                            while _clean4_ag_sentinel(pw[0], pw[1], pw[2], pw[3]) == 0:
                                pw = _ld_volatile_v4(paddr)
                            _st_volatile_v4_ag_sentinel(paddr)
                            if kind == Int32(0):
                                _st_v4_global(
                                    out_fp4_ptr
                                    + dst_row * Int64(self.fp4_bytes)
                                    + Int64(sub_idx) * 16,
                                    pw[0],
                                    pw[1],
                                    pw[2],
                                    pw[3],
                                )
                            elif kind == Int32(1):
                                _st_v4_global(
                                    out_sf_ptr
                                    + dst_row * Int64(self.sf_bytes)
                                    + Int64(sub_idx) * 16,
                                    pw[0],
                                    pw[1],
                                    pw[2],
                                    pw[3],
                                )
                            elif kind == Int32(2):
                                id_base = out_ids_ptr + dst_row * Int64(self.kw_bytes)
                                if cutlass.const_expr(self.topk % 4 == 0):
                                    _st_v4_global(
                                        id_base + Int64(sub_idx) * 16,
                                        pw[0],
                                        pw[1],
                                        pw[2],
                                        pw[3],
                                    )
                                else:
                                    for e in cutlass.range_constexpr(4):
                                        wi = sub_idx * 4 + e
                                        if wi < self.topk:
                                            _st_u32_global(id_base + Int64(wi) * 4, pw[e])
                            else:
                                w_base = out_w_ptr + dst_row * Int64(self.kw_bytes)
                                if cutlass.const_expr(self.topk % 4 == 0):
                                    _st_v4_global(
                                        w_base + Int64(sub_idx) * 16,
                                        pw[0],
                                        pw[1],
                                        pw[2],
                                        pw[3],
                                    )
                                else:
                                    for e in cutlass.range_constexpr(4):
                                        wi = sub_idx * 4 + e
                                        if wi < self.topk:
                                            _st_u32_global(w_base + Int64(wi) * 4, pw[e])

            cute.arch.sync_threads()
            if tid == 0:
                _advance_ring_step(ring_state, grid_x, gstep, launch_pdl=bool(ENABLE_PDL))


RubinDepRaggedScAgNvfp4Kernel.kernel.set_name_prefix(
    RubinDepRaggedScAgNvfp4Kernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


@functools.cache
def _compile_dep_ragged_sc_ag_nvfp4(
    width: int,
    topk: int,
    world: int,
    row_split: int,
    block: int,
    max_ctas: int,
    use_nvls: bool = False,
    phase: int = 0,
):
    del use_nvls
    kern = RubinDepRaggedScAgNvfp4Kernel(
        width, topk, world, row_split, block, max_ctas, use_nvls=False, phase=phase
    )
    return cute.compile(
        kern,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(1),
        cute.runtime.make_fake_compact_tensor(Float32, (1,), assumed_align=4),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def build_rubin_dep_ragged_sc_ag(
    mapping, latent: int, topk: int, max_rank_rows: int, device: torch.device
) -> RubinDepScRing | None:
    """Build 4-slot self-clean P2P IPC ring (`PeerBuffers`) for ragged DEP inline NVFP4 AG."""
    from ..rubin_tcgen05 import is_sm107

    world = mapping.tp_size
    if (
        world not in (2, 4)
        or latent % 256 != 0
        or topk <= 0
        or topk > 32
        or max_rank_rows <= 0
        or not is_sm107(device)
    ):
        return None
    cap = min(max_rank_rows, 16384)
    _, _, _, _, _, row_ipc_bytes = _ag_row_layout(latent, topk)
    buf_bytes = world * cap * row_ipc_bytes
    if NUM_SLOTS * buf_bytes > (1 << 62):
        return None
    try:
        return _build_sc_ring(mapping, cap, buf_bytes, AG_FP4_SENTINEL, device)
    except Exception as error:  # noqa: BLE001
        logger.warning(
            f"Rubin SM107 ragged self-clean DEP AG disabled ({type(error).__name__}: {error})"
        )
        return None


def rubin_dep_allgather_ragged_nvfp4(
    latent: torch.Tensor,
    inv_input_scale: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    sizes: list[int],
    ring: RubinDepScRing,
    *,
    max_ctas: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-phase non-blocking 1-hop self-clean P2P ragged DEP inline NVFP4 quant + AllGather."""
    own_rows, width = latent.shape
    topk = ids.shape[1]
    assert width % 256 == 0 and own_rows == sizes[ring.rank] and max(sizes) <= ring.max_rows
    total_rows = sum(sizes)
    s0 = int(sizes[0])
    s1 = int(sizes[1])
    s2 = int(sizes[2]) if ring.world > 2 else 0
    s3 = int(sizes[3]) if ring.world > 3 else 0
    dev = latent.device
    kw_align = 16 if topk % 4 == 0 else 4
    lat_c = _align_tensor(latent, 16)
    ids_c = _align_tensor(ids, kw_align)
    w_c = _align_tensor(weights, kw_align)
    inv_s = _align_tensor(inv_input_scale.reshape(1), 4)
    out_fp4 = torch.empty((total_rows, width // 2), dtype=torch.uint8, device=dev)
    out_sf = torch.empty((total_rows * (width // 16),), dtype=torch.uint8, device=dev)
    out_ids = torch.empty((total_rows, topk), dtype=torch.int32, device=dev)
    out_w = torch.empty((total_rows, topk), dtype=torch.float32, device=dev)
    eff_ctas = 424 if max_ctas is None else int(max_ctas)
    row_split, block = _ag_v2_split_and_block(width, topk, max(sizes), max_ctas=eff_ctas)
    with torch.cuda.device(dev):
        fn_pub = _compile_dep_ragged_sc_ag_nvfp4(
            width, topk, ring.world, row_split, block, eff_ctas, phase=1
        )
        fn_con = _compile_dep_ragged_sc_ag_nvfp4(
            width, topk, ring.world, row_split, block, eff_ctas, phase=2
        )
        p0, p1, p2, p3 = ring.peer_ptrs
        common_args = (
            int(lat_c.data_ptr()),
            int(ids_c.data_ptr()),
            int(w_c.data_ptr()),
            int(out_fp4.data_ptr()),
            int(out_sf.data_ptr()),
            int(out_ids.data_ptr()),
            int(out_w.data_ptr()),
            ring.local_ptr,
            p0,
            p1,
            p2,
            p3,
            ring.ring_state_ptr,
            ring.buf_bytes,
            ring.max_rows,
            inv_s,
            s0,
            s1,
            s2,
            s3,
            ring.rank,
        )
        fn_pub(*common_args)
        fn_con(*common_args)
    return out_fp4, out_sf, out_ids, out_w
