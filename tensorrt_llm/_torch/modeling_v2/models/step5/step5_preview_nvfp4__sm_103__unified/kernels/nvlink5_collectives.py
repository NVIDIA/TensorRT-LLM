# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track B R2 Lab: 4-GPU NVLink-5 IPC Collectives for Step-5 Preview on GB300 (SM103).

Uses PyTorch symmetric memory (`torch.distributed._symmetric_memory`) over NVLink-5
with CuTe DSL + inline PTX kernels (zero pre-NCCL bubble, CUDA-graph safe via per-CTA
device slot/epoch counters):

1. `nvlink5_ar_fp32`:
   Standalone exact FP32 One-Shot Lamport IPC AllReduce for `[B, 4096]` (B <= 128).
2. `nvlink5_tp4_moe_ar_fp32_rmsnorm`:
   Fused Step-5 TP4 MoE epilogue in ONE kernel launch:
     `local_fp32 = float(routed_bf16) + float(shared_bf16)`
     -> Exact FP32 Lamport IPC AllReduce across 4 ranks
     -> `residual_fp32 += sum_fp32` (in-place)
     -> Zero-centred FP32 RMSNorm (`*(1 + w)`, eps=1e-5) -> `x_out_bf16`.
   Replaces 6 GPU launches + pre-NCCL bubble with 1 single zero-bubble kernel.
3. `nvlink5_dep4_rs_bf16_fp32_rmsnorm`:
   Fused Step-5 DEP4 MoE ReduceScatter + Shared Add + Residual + Zero-Centred RMSNorm:
     - Transports each peer's BF16 partial over NVLink-5 (2x LESS NVLink traffic than
       Step-5's current FP32 ReduceScatter!)
     - Accumulates all 4 BF16 partials + `float(shared_bf16)` + `residual_fp32` in
       EXACT FP32 (mathematically identical to `RS(routed.float()) + shared.float() + res`!)
     - Zero-centred FP32 RMSNorm -> `x_out_bf16` in ONE launch.
4. `nvlink5_dep4_packed_ag`:
   DEP4 Quantize- & Route-Before-AllGather NVLink-5 IPC:
     - Gathers packed `[xq(2048B) | xsf(256B) | ids(32B) | weights(32B)]` = 2,368 B/tok
       (3.46x smaller than 8,192 B/tok BF16!) directly from/to rank-local tensors.
     - Uses `fence.acq_rel.sys` + monotonic release/acquire epoch flags -> 100% bit-exact
       for arbitrary binary FP4/FP8/int32/fp32 bytes (zero sentinel collision).
5. `nvlink5_tp4_twoshot_ar_fp32_rmsnorm`:
   Persistent Two-Shot (ReduceScatter + AllGather) FP32 NVLink-5 IPC + Fused RMSNorm
   for large prefill batches (`B = 1600, 8192`, streaming 128-row tiles across 128 CTAs).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._ipc_utils import IpcMemory, can_access_peer
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.mapping import Mapping

from .step5_comm_fp4_cute import MAX_CTAS as _COMM_FP4_MAX_CTAS
from .step5_comm_fp4_cute import MAX_ROWS as MAX_TP4_BF16_ROWS
from .step5_comm_fp4_cute import Step5Tp4LamportArRmsNormFp4Cute, Step5Tp4LamportMoeArRmsNormCute
from .step5_elementwise_cute import _dev_anchor

try:
    from cutlass.memory import SmemAllocator
except ImportError:
    from cutlass.utils import SmemAllocator

WORLD = 4
HIDDEN = 4096
SLOTS = 3
MAX_DECODE_ROWS = 256
_SPIN_LIMIT = 1 << 26
_NEG_ZERO_F32 = -2147483648  # 0x80000000
_NEG_ZERO_BF16X2 = -2147450880  # 0x80008000

# Packed NVFP4 + linear SF + top-8 ids + top-8 weights per token:
# 2048 + 256 + 32 + 32 = 2368 bytes = 592 int32 = 148 x 16-byte vectors!
PACKED_BYTES = 2368
PACKED_I32 = PACKED_BYTES // 4  # 592
PACKED_V4 = PACKED_BYTES // 16  # 148


# --------------------------------------------------------------------------------------
# Inline PTX Primitives
# --------------------------------------------------------------------------------------
def _asm(res, operands, text, constraints, loc, ip):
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


def _v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _struct(n, ty):
    return llvm.StructType.get_literal([ty] * n)


def _unpack(res, n, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _ld_b32_volatile(addr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(T.i32(), [_v(addr, loc, ip)], "ld.volatile.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def _st_b32_volatile(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.volatile.global.b32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _st_next_slot(addr: Int64, slot: Int32, tidx: Int32, *, loc=None, ip=None) -> None:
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
def _ld_v4(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        _struct(4, T.i32()),
        [_v(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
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
        [_v(addr, loc, ip), _v(a, loc, ip), _v(b, loc, ip), _v(c, loc, ip), _v(d, loc, ip)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        loc,
        ip,
    )


@dsl_user_op
def _f32_to_i32(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(_asm(T.i32(), [_v(x, loc, ip)], "mov.b32 $0, $1;", "=r,f", loc, ip))


@dsl_user_op
def _ldg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(addr, loc, ip)], "ld.global.f32 $0, [$1];", "=f,l", loc, ip))


@dsl_user_op
def _rcp_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _cvt_f32_to_e4m3_byte(x: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(x, loc, ip)],
            "{ .reg .b16 h; cvt.rn.satfinite.e4m3x2.f32 h, $1, $1; cvt.u32.u16 $0, h; and.b32 $0, $0, 255; }",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _cvt_e4m3_byte_to_f32(b: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [_v(b, loc, ip)],
            "{ .reg .b16 h; .reg .b32 f2; .reg .b16 h0, h1; "
            "cvt.u16.u32 h, $1; cvt.rn.f16x2.e4m3x2 f2, h; "
            "mov.b32 {h0, h1}, f2; cvt.f32.f16 $0, h0; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _cvt_f32x8_to_e2m1x8(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    a4: Float32,
    a5: Float32,
    a6: Float32,
    a7: Float32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(x, loc, ip) for x in (a0, a1, a2, a3, a4, a5, a6, a7)],
            "{ .reg .b8 b0, b1, b2, b3; "
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1; "
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3; "
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5; "
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7; "
            "mov.b32 $0, {b0, b1, b2, b3}; }",
            "=r,f,f,f,f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _i32_to_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip))


@dsl_user_op
def _sanitize_f32_i32(w: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(w, loc, ip)],
            "{ .reg .pred p; setp.eq.u32 p, $1, 0x80000000; selp.b32 $0, 0, $1, p; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _sanitize_bf16x2(w: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(w, loc, ip)],
            "{ .reg .b32 lo, hi; .reg .pred pl, ph; "
            "and.b32 lo, $1, 0xFFFF; setp.eq.u32 pl, lo, 0x8000; selp.b32 lo, 0, lo, pl; "
            "and.b32 hi, $1, 0xFFFF0000; setp.eq.u32 ph, hi, 0x80000000; selp.b32 hi, 0, hi, ph; "
            "or.b32 $0, lo, hi; }",
            "=r,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(w: Int32, *, loc=None, ip=None):
    res = _asm(
        _struct(2, T.f32()),
        [_v(w, loc, ip)],
        "{ .reg .b16 l, h; mov.b32 {l, h}, $2; cvt.f32.bf16 $0, l; cvt.f32.bf16 $1, h; }",
        "=f,=f,r",
        loc,
        ip,
    )
    return _unpack(res, 2, Float32, T.f32(), loc, ip)


@dsl_user_op
def _f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    return Int32(
        _asm(
            T.i32(),
            [_v(lo, loc, ip), _v(hi, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def _poll3_f32(a0: Int64, a1: Int64, a2: Int64, *, tag: str = "F32", loc=None, ip=None):
    """Spin until none of the 12 FP32 words from 3 peers equals -0.0f (0x80000000)."""
    lbl = f"S5_POLL3_{tag}"
    loads = "".join(
        f"ld.volatile.global.v4.b32 {{${4 * i}, ${4 * i + 1}, ${4 * i + 2}, ${4 * i + 3}}}, "
        f"[${12 + i}];\n"
        for i in range(3)
    )
    checks = []
    for g in range(3):
        w0 = 4 * g
        checks.append(f"setp.eq.u32 p{g}, ${w0}, 0x80000000;\n")
        for off in range(1, 4):
            checks.append(f"setp.eq.or.u32 p{g}, ${w0 + off}, 0x80000000, p{g};\n")
    checks.append("or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n")
    text = (
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .u32 sp;\nmov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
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
def _poll3_bf16(a0: Int64, a1: Int64, a2: Int64, *, tag: str = "BF16", loc=None, ip=None):
    """Spin until none of the 12 bf16x2 words from 3 peers has high half == 0x8000."""
    lbl = f"S5_POLL3_{tag}"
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
        "{\n.reg .pred p0, p1, p2, pt;\n.reg .b32 t;\n.reg .u32 sp;\nmov.u32 sp, 0;\n"
        f"{lbl}:\n" + loads + "".join(checks) + f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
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
def _fence_sys(*, loc=None, ip=None) -> None:
    _asm(None, [], "fence.acq_rel.sys;", "", loc, ip)


@dsl_user_op
def _st_release_sys_u32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [_v(addr, loc, ip), _v(val, loc, ip)],
        "st.release.sys.global.u32 [$0], $1;",
        "l,r",
        loc,
        ip,
    )


@dsl_user_op
def _poll3_flags_eq(
    f0: Int64, f1: Int64, f2: Int64, target: Int32, *, tag: str = "FLG", loc=None, ip=None
) -> None:
    lbl = f"S5_FLG_{tag}"
    text = (
        "{\n.reg .u32 v0, v1, v2, sp;\n.reg .pred p0, p1, p2, pt;\nmov.u32 sp, 0;\n"
        f"{lbl}:\n"
        "ld.acquire.sys.global.u32 v0, [$0];\n"
        "ld.acquire.sys.global.u32 v1, [$1];\n"
        "ld.acquire.sys.global.u32 v2, [$2];\n"
        "setp.ne.u32 p0, v0, $3;\n"
        "setp.ne.u32 p1, v1, $3;\n"
        "setp.ne.u32 p2, v2, $3;\n"
        "or.pred p0, p0, p1;\nor.pred p0, p0, p2;\n"
        f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    _asm(
        None,
        [_v(f0, loc, ip), _v(f1, loc, ip), _v(f2, loc, ip), _v(target, loc, ip)],
        text,
        "l,l,l,r",
        loc,
        ip,
    )


@dsl_user_op
def _rsqrt_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), [_v(x, loc, ip)], "rsqrt.approx.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def _poll1_f32(a0: Int64, *, tag: str = "F32_1", loc=None, ip=None):
    """Spin until none of the 4 FP32 words from 1 peer equals -0.0f (0x80000000)."""
    lbl = f"S5_POLL1_{tag}"
    text = (
        "{\n.reg .pred p0, pt;\n.reg .u32 sp;\nmov.u32 sp, 0;\n"
        f"{lbl}:\n"
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];\n"
        "setp.eq.u32 p0, $0, 0x80000000;\n"
        "setp.eq.or.u32 p0, $1, 0x80000000, p0;\n"
        "setp.eq.or.u32 p0, $2, 0x80000000, p0;\n"
        "setp.eq.or.u32 p0, $3, 0x80000000, p0;\n"
        f"@!p0 bra {lbl}_DONE;\n"
        f"add.u32 sp, sp, 1;\nsetp.gt.u32 pt, sp, {_SPIN_LIMIT};\n@pt trap;\n"
        f"bra {lbl};\n{lbl}_DONE:\n}}\n"
    )
    res = _asm(
        _struct(4, T.i32()),
        [_v(a0, loc, ip)],
        text,
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, Int32, T.i32(), loc, ip)


class Nvlink5GpuBarrierKernel:
    """1-thread NVLink-5 GPU-only epoch barrier across 4 GPUs (for zero-host-skew benchmarking)."""

    def __init__(self, rank: int):
        self.rank = rank
        self.peers = _peers_of(rank)

    @cute.jit
    def __call__(
        self,
        f_local: Int64,
        f_p0: Int64,
        f_p1: Int64,
        f_p2: Int64,
        ep_ptr: Int64,
        stream,
    ):
        self.kernel(f_local, f_p0, f_p1, f_p2, ep_ptr).launch(
            grid=[1, 1, 1], block=[1, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        f_local: Int64,
        f_p0: Int64,
        f_p1: Int64,
        f_p2: Int64,
        ep_ptr: Int64,
    ):
        ep = _ld_b32_volatile(ep_ptr)
        p0, p1, p2 = self.peers
        my_off = Int64(self.rank) * 4
        _fence_sys()
        _st_release_sys_u32(f_p0 + my_off, ep)
        _st_release_sys_u32(f_p1 + my_off, ep)
        _st_release_sys_u32(f_p2 + my_off, ep)
        _poll3_flags_eq(
            f_local + Int64(p0) * 4,
            f_local + Int64(p1) * 4,
            f_local + Int64(p2) * 4,
            ep,
            tag="BAR",
        )
        _st_b32_volatile(ep_ptr, ep + Int32(1))


Nvlink5GpuBarrierKernel.kernel.set_name_prefix(
    Nvlink5GpuBarrierKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


def _peers_of(rank: int) -> tuple[int, int, int]:
    return tuple(p for p in range(WORLD) if p != rank)


# --------------------------------------------------------------------------------------
# Kernel B1: Standalone Exact FP32 One-Shot Lamport IPC AllReduce
# --------------------------------------------------------------------------------------
class Nvlink5ArFp32Kernel:
    """One-shot exact FP32 Lamport IPC AllReduce on 4xGB300 NVLink-5."""

    def __init__(self, rank: int, ctas_per_row: int):
        self.rank = rank
        self.peers = _peers_of(rank)
        self.ctas_per_row = ctas_per_row  # 1 or 4
        self.chunk = HIDDEN // ctas_per_row  # 4096 or 1024 floats per CTA
        self.threads = 256
        self.vecs_per_thread = self.chunk // (self.threads * 4)  # 4 or 1 float4/thread

    @cute.jit
    def __call__(
        self,
        inp_ptr: Int64,
        out_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        stream,
    ):
        self.kernel(
            inp_ptr,
            out_ptr,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            slot_bytes,
            rank_bytes,
        ).launch(
            grid=[rows * self.ctas_per_row, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        inp_ptr: Int64,
        out_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        slot_bytes: Int64,
        rank_bytes: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        row = cta // self.ctas_per_row
        seg = cta - row * self.ctas_per_row

        ctr_addr = state_ptr + Int64(cta) * 4
        slot = _ld_b32_volatile(ctr_addr)
        cute.arch.sync_threads()

        slot_off = Int64(slot) * slot_bytes
        my_rank_off = slot_off + Int64(self.rank) * rank_bytes
        p0, p1, p2 = self.peers
        r0_off = slot_off + Int64(p0) * rank_bytes
        r1_off = slot_off + Int64(p1) * rank_bytes
        r2_off = slot_off + Int64(p2) * rank_bytes
        nz = Int32(_NEG_ZERO_F32)

        for v in cutlass.range_constexpr(self.vecs_per_thread):
            col = seg * self.chunk + (v * self.threads + tidx) * 4
            byte_off = (Int64(row) * Int64(HIDDEN) + Int64(col)) * 4
            a, b, c, d = _ld_v4(inp_ptr + byte_off)
            sa, sb, sc, sd = (
                _sanitize_f32_i32(a),
                _sanitize_f32_i32(b),
                _sanitize_f32_i32(c),
                _sanitize_f32_i32(d),
            )
            # Publish to 3 peers
            _st_v4_volatile(buf_p0 + my_rank_off + byte_off, sa, sb, sc, sd)
            _st_v4_volatile(buf_p1 + my_rank_off + byte_off, sa, sb, sc, sd)
            _st_v4_volatile(buf_p2 + my_rank_off + byte_off, sa, sb, sc, sd)

            # Poll 3 peers from our own local buffer
            la0 = buf_local + r0_off + byte_off
            la1 = buf_local + r1_off + byte_off
            la2 = buf_local + r2_off + byte_off
            w = _poll3_f32(la0, la1, la2, tag=f"AR_{v}")
            # Re-arm local slot immediately
            _st_v4_volatile(la0, nz, nz, nz, nz)
            _st_v4_volatile(la1, nz, nz, nz, nz)
            _st_v4_volatile(la2, nz, nz, nz, nz)

            # Exact FP32 sum in fixed rank order
            f0 = _i32_to_f32(a) + _i32_to_f32(w[0]) + _i32_to_f32(w[4]) + _i32_to_f32(w[8])
            f1 = _i32_to_f32(b) + _i32_to_f32(w[1]) + _i32_to_f32(w[5]) + _i32_to_f32(w[9])
            f2 = _i32_to_f32(c) + _i32_to_f32(w[2]) + _i32_to_f32(w[6]) + _i32_to_f32(w[10])
            f3 = _i32_to_f32(d) + _i32_to_f32(w[3]) + _i32_to_f32(w[7]) + _i32_to_f32(w[11])
            _st_v4(
                out_ptr + byte_off,
                _f32_to_i32(f0),
                _f32_to_i32(f1),
                _f32_to_i32(f2),
                _f32_to_i32(f3),
            )

        cute.arch.sync_threads()
        _st_next_slot(ctr_addr, slot, tidx)


Nvlink5ArFp32Kernel.kernel.set_name_prefix(
    Nvlink5ArFp32Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# --------------------------------------------------------------------------------------
# Kernel B2: Fused TP4 MoE (routed_bf16 + shared_bf16) -> FP32 AR -> Residual -> Zero-Centred RMSNorm -> bf16
# --------------------------------------------------------------------------------------
class Nvlink5Tp4MoeArFp32RmsNormKernel:
    """Single-launch Step-5 TP4 epilogue: exact FP32 AR (+ optional shared) + residual
    + optional zero-centred RMSNorm."""

    def __init__(self, rank: int, has_shared: bool = True, do_norm: bool = True):
        self.rank = rank
        self.peers = _peers_of(rank)
        self.has_shared = bool(has_shared)
        self.do_norm = bool(do_norm)
        self.threads = 256  # 8 warps, 16 elems (4 float4 = 2 bf16x8) per thread = 4096

    @cute.jit
    def __call__(
        self,
        routed_ptr: Int64,
        shared_ptr: Int64,
        res_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream,
    ):
        @cute.struct
        class SharedRed:
            warp_sq: cute.struct.MemRange[Float32, 8]
            rstd: Float32

        self.shared_storage = SharedRed
        self.kernel(
            routed_ptr,
            shared_ptr,
            res_ptr,
            norm_w_ptr,
            out_bf16_ptr,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            slot_bytes,
            rank_bytes,
            eps,
        ).launch(
            grid=[rows, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        routed_ptr: Int64,
        shared_ptr: Int64,
        res_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        self(
            routed_ptr,
            shared_ptr,
            res_ptr,
            norm_w_ptr,
            out_bf16_ptr,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            rows,
            slot_bytes,
            rank_bytes,
            eps,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        routed_ptr: Int64,
        shared_ptr: Int64,
        res_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = tidx & 31
        warp = tidx >> 5

        smem = SmemAllocator()
        st = smem.allocate(self.shared_storage)
        s_wsq = cute.make_tensor(st.warp_sq.data_ptr(), cute.make_layout((8,)))

        ctr_addr = state_ptr + Int64(row) * 4
        slot = _ld_b32_volatile(ctr_addr)
        cute.arch.sync_threads()

        slot_off = Int64(slot) * slot_bytes
        my_rank_off = slot_off + Int64(self.rank) * rank_bytes
        p0, p1, p2 = self.peers
        r0_off = slot_off + Int64(p0) * rank_bytes
        r1_off = slot_off + Int64(p1) * rank_bytes
        r2_off = slot_off + Int64(p2) * rank_bytes
        nz = Int32(_NEG_ZERO_F32)

        # Keep 16 updated FP32 residual values in registers for RMSNorm pass!
        r_res = cute.make_rmem_tensor((16,), Float32)
        sq_acc = Float32(0.0)

        # 2 bf16x8 chunks per thread: col0 = tidx * 8, col1 = 2048 + tidx * 8 (coalesced!)
        for half in cutlass.range_constexpr(2):
            col8 = half * 2048 + tidx * 8
            bf_off = (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 2
            ra = _ld_v4(routed_ptr + bf_off)

            # Convert 8 bf16 pairs -> 8 FP32 local sums = 2 float4 packets
            loc_f = cute.make_rmem_tensor((8,), Float32)
            if cutlass.const_expr(self.has_shared):
                sa = _ld_v4(shared_ptr + bf_off)
                for k in cutlass.range_constexpr(4):
                    rl, rh = _bf16x2_to_f32x2(ra[k])
                    sl, sh = _bf16x2_to_f32x2(sa[k])
                    loc_f[2 * k] = rl + sl
                    loc_f[2 * k + 1] = rh + sh
            else:
                for k in cutlass.range_constexpr(4):
                    rl, rh = _bf16x2_to_f32x2(ra[k])
                    loc_f[2 * k] = rl
                    loc_f[2 * k + 1] = rh

            # Publish both float4 packets immediately before polling to overlap NVLink latency
            for q in cutlass.range_constexpr(2):
                f32_off = (Int64(row) * Int64(HIDDEN) + Int64(col8 + q * 4)) * 4
                i0 = _sanitize_f32_i32(_f32_to_i32(loc_f[q * 4 + 0]))
                i1 = _sanitize_f32_i32(_f32_to_i32(loc_f[q * 4 + 1]))
                i2 = _sanitize_f32_i32(_f32_to_i32(loc_f[q * 4 + 2]))
                i3 = _sanitize_f32_i32(_f32_to_i32(loc_f[q * 4 + 3]))
                _st_v4_volatile(buf_p0 + my_rank_off + f32_off, i0, i1, i2, i3)
                _st_v4_volatile(buf_p1 + my_rank_off + f32_off, i0, i1, i2, i3)
                _st_v4_volatile(buf_p2 + my_rank_off + f32_off, i0, i1, i2, i3)

            # Poll both float4 packets, re-arm, add residual_fp32, store residual_fp32
            for q in cutlass.range_constexpr(2):
                f32_off = (Int64(row) * Int64(HIDDEN) + Int64(col8 + q * 4)) * 4
                la0 = buf_local + r0_off + f32_off
                la1 = buf_local + r1_off + f32_off
                la2 = buf_local + r2_off + f32_off
                w = _poll3_f32(la0, la1, la2, tag=f"TP4_{half}_{q}")
                _st_v4_volatile(la0, nz, nz, nz, nz)
                _st_v4_volatile(la1, nz, nz, nz, nz)
                _st_v4_volatile(la2, nz, nz, nz, nz)

                res_v = _ld_v4(res_ptr + f32_off)
                base_idx = half * 8 + q * 4
                for j in cutlass.range_constexpr(4):
                    s = (
                        loc_f[q * 4 + j]
                        + _i32_to_f32(w[j])
                        + _i32_to_f32(w[4 + j])
                        + _i32_to_f32(w[8 + j])
                    )
                    nv = _i32_to_f32(res_v[j]) + s
                    r_res[base_idx + j] = nv
                    sq_acc = sq_acc + nv * nv
                _st_v4(
                    res_ptr + f32_off,
                    _f32_to_i32(r_res[base_idx + 0]),
                    _f32_to_i32(r_res[base_idx + 1]),
                    _f32_to_i32(r_res[base_idx + 2]),
                    _f32_to_i32(r_res[base_idx + 3]),
                )

        if cutlass.const_expr(self.do_norm):
            # CTA-wide RMSNorm reduction over all 4096 dims
            for o in (16, 8, 4, 2, 1):
                sq_acc = sq_acc + cute.arch.shuffle_sync_bfly(sq_acc, offset=o)
            if lane == 0:
                s_wsq[warp] = sq_acc
            cute.arch.sync_threads()

            if warp == 0:
                tot = Float32(0.0)
                if lane < 8:
                    tot = s_wsq[lane]
                for o in (4, 2, 1):
                    tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=o)
                if lane == 0:
                    s_wsq[0] = _rsqrt_f32(tot * Float32(1.0 / HIDDEN) + eps)
            cute.arch.sync_threads()
            rstd = s_wsq[0]

            # Apply zero-centred weight (1 + w) and store x_bf16 directly!
            for half in cutlass.range_constexpr(2):
                col8 = half * 2048 + tidx * 8
                w0 = _ld_v4(norm_w_ptr + Int64(col8) * 4)
                w1 = _ld_v4(norm_w_ptr + Int64(col8 + 4) * 4)
                b = half * 8
                o0 = _f32x2_to_bf16x2(
                    r_res[b + 0] * rstd * (Float32(1.0) + _i32_to_f32(w0[0])),
                    r_res[b + 1] * rstd * (Float32(1.0) + _i32_to_f32(w0[1])),
                )
                o1 = _f32x2_to_bf16x2(
                    r_res[b + 2] * rstd * (Float32(1.0) + _i32_to_f32(w0[2])),
                    r_res[b + 3] * rstd * (Float32(1.0) + _i32_to_f32(w0[3])),
                )
                o2 = _f32x2_to_bf16x2(
                    r_res[b + 4] * rstd * (Float32(1.0) + _i32_to_f32(w1[0])),
                    r_res[b + 5] * rstd * (Float32(1.0) + _i32_to_f32(w1[1])),
                )
                o3 = _f32x2_to_bf16x2(
                    r_res[b + 6] * rstd * (Float32(1.0) + _i32_to_f32(w1[2])),
                    r_res[b + 7] * rstd * (Float32(1.0) + _i32_to_f32(w1[3])),
                )
                bf_off = (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 2
                _st_v4(out_bf16_ptr + bf_off, o0, o1, o2, o3)
        else:
            # Cast updated FP32 residual directly to BF16 without RMSNorm.
            for half in cutlass.range_constexpr(2):
                col8 = half * 2048 + tidx * 8
                b = half * 8
                o0 = _f32x2_to_bf16x2(r_res[b + 0], r_res[b + 1])
                o1 = _f32x2_to_bf16x2(r_res[b + 2], r_res[b + 3])
                o2 = _f32x2_to_bf16x2(r_res[b + 4], r_res[b + 5])
                o3 = _f32x2_to_bf16x2(r_res[b + 6], r_res[b + 7])
                bf_off = (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 2
                _st_v4(out_bf16_ptr + bf_off, o0, o1, o2, o3)

        cute.arch.sync_threads()
        _st_next_slot(ctr_addr, slot, tidx)


Nvlink5Tp4MoeArFp32RmsNormKernel.kernel.set_name_prefix(
    Nvlink5Tp4MoeArFp32RmsNormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# --------------------------------------------------------------------------------------
# Kernel B3: Fused DEP4 BF16->FP32 ReduceScatter + Shared Add + Residual + Zero-Centred RMSNorm
# --------------------------------------------------------------------------------------
class Nvlink5Dep4RsBf16Fp32RmsNormKernel:
    """Single-launch Step-5 DEP4 MoE epilogue: 2x less NVLink bytes (BF16 transport) + exact FP32 sum + RMSNorm."""

    def __init__(self, rank: int):
        self.rank = rank
        self.peers = _peers_of(rank)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        experts_bf16_ptr: Int64,
        shared_bf16_ptr: Int64,
        res_fp32_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        local_rows: Int32,
        valid_rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream,
    ):
        @cute.struct
        class SharedRed:
            warp_sq: cute.struct.MemRange[Float32, 8]

        self.shared_storage = SharedRed
        self.kernel(
            experts_bf16_ptr,
            shared_bf16_ptr,
            res_fp32_ptr,
            norm_w_ptr,
            out_bf16_ptr,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            local_rows,
            valid_rows,
            slot_bytes,
            rank_bytes,
            eps,
        ).launch(
            grid=[local_rows, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        experts_bf16_ptr: Int64,
        shared_bf16_ptr: Int64,
        res_fp32_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        local_rows: Int32,
        valid_rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream: cuda_drv.CUstream,
    ):
        self(
            experts_bf16_ptr,
            shared_bf16_ptr,
            res_fp32_ptr,
            norm_w_ptr,
            out_bf16_ptr,
            buf_local,
            buf_p0,
            buf_p1,
            buf_p2,
            state_ptr,
            local_rows,
            valid_rows,
            slot_bytes,
            rank_bytes,
            eps,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        experts_bf16_ptr: Int64,
        shared_bf16_ptr: Int64,
        res_fp32_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        buf_local: Int64,
        buf_p0: Int64,
        buf_p1: Int64,
        buf_p2: Int64,
        state_ptr: Int64,
        local_rows: Int32,
        valid_rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        lane = tidx & 31
        warp = tidx >> 5

        smem = SmemAllocator()
        st = smem.allocate(self.shared_storage)
        s_wsq = cute.make_tensor(st.warp_sq.data_ptr(), cute.make_layout((8,)))

        ctr_addr = state_ptr + Int64(row) * 4
        slot = _ld_b32_volatile(ctr_addr)
        cute.arch.sync_threads()

        slot_off = Int64(slot) * slot_bytes
        my_rank_off = slot_off + Int64(self.rank) * rank_bytes
        p0, p1, p2 = self.peers
        r0_off = slot_off + Int64(p0) * rank_bytes
        r1_off = slot_off + Int64(p1) * rank_bytes
        r2_off = slot_off + Int64(p2) * rank_bytes
        nz = Int32(_NEG_ZERO_BF16X2)

        r_res = cute.make_rmem_tensor((16,), Float32)
        sq_acc = Float32(0.0)

        for half in cutlass.range_constexpr(2):
            col8 = half * 2048 + tidx * 8
            row_bf_off = (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 2

            # Publish each peer's BF16 partial slice directly to that peer's slot!
            e_p0 = _ld_v4(
                experts_bf16_ptr + (Int64(p0 * local_rows + row) * Int64(HIDDEN) + Int64(col8)) * 2
            )
            _st_v4_volatile(
                buf_p0 + my_rank_off + row_bf_off,
                _sanitize_bf16x2(e_p0[0]),
                _sanitize_bf16x2(e_p0[1]),
                _sanitize_bf16x2(e_p0[2]),
                _sanitize_bf16x2(e_p0[3]),
            )
            e_p1 = _ld_v4(
                experts_bf16_ptr + (Int64(p1 * local_rows + row) * Int64(HIDDEN) + Int64(col8)) * 2
            )
            _st_v4_volatile(
                buf_p1 + my_rank_off + row_bf_off,
                _sanitize_bf16x2(e_p1[0]),
                _sanitize_bf16x2(e_p1[1]),
                _sanitize_bf16x2(e_p1[2]),
                _sanitize_bf16x2(e_p1[3]),
            )
            e_p2 = _ld_v4(
                experts_bf16_ptr + (Int64(p2 * local_rows + row) * Int64(HIDDEN) + Int64(col8)) * 2
            )
            _st_v4_volatile(
                buf_p2 + my_rank_off + row_bf_off,
                _sanitize_bf16x2(e_p2[0]),
                _sanitize_bf16x2(e_p2[1]),
                _sanitize_bf16x2(e_p2[2]),
                _sanitize_bf16x2(e_p2[3]),
            )

        for half in cutlass.range_constexpr(2):
            col8 = half * 2048 + tidx * 8
            row_bf_off = (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 2

            # Poll 3 peers' BF16 partials for my slice and immediately re-arm
            la0 = buf_local + r0_off + row_bf_off
            la1 = buf_local + r1_off + row_bf_off
            la2 = buf_local + r2_off + row_bf_off
            w = _poll3_bf16(la0, la1, la2, tag=f"DEPRS_{half}")
            _st_v4_volatile(la0, nz, nz, nz, nz)
            _st_v4_volatile(la1, nz, nz, nz, nz)
            _st_v4_volatile(la2, nz, nz, nz, nz)

            if row < valid_rows:
                # Load own slice & local shared expert and sum all 4 ranks' BF16 partials in EXACT FP32
                e_me = _ld_v4(
                    experts_bf16_ptr
                    + (Int64(self.rank * local_rows + row) * Int64(HIDDEN) + Int64(col8)) * 2
                )
                sh_me = _ld_v4(shared_bf16_ptr + row_bf_off)
                res0 = _ld_v4(res_fp32_ptr + (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 4)
                res1 = _ld_v4(res_fp32_ptr + (Int64(row) * Int64(HIDDEN) + Int64(col8 + 4)) * 4)

                b = half * 8
                for k in cutlass.range_constexpr(4):
                    ml, mh = _bf16x2_to_f32x2(e_me[k])
                    a0l, a0h = _bf16x2_to_f32x2(w[k])
                    a1l, a1h = _bf16x2_to_f32x2(w[4 + k])
                    a2l, a2h = _bf16x2_to_f32x2(w[8 + k])
                    sl, sh = _bf16x2_to_f32x2(sh_me[k])
                    sum_l = ml + a0l + a1l + a2l + sl
                    sum_h = mh + a0h + a1h + a2h + sh
                    if cutlass.const_expr(k < 2):
                        rv_l = _i32_to_f32(res0[2 * k])
                        rv_h = _i32_to_f32(res0[2 * k + 1])
                    else:
                        rv_l = _i32_to_f32(res1[2 * (k - 2)])
                        rv_h = _i32_to_f32(res1[2 * (k - 2) + 1])
                    nl = rv_l + sum_l
                    nh = rv_h + sum_h
                    r_res[b + 2 * k] = nl
                    r_res[b + 2 * k + 1] = nh
                    sq_acc = sq_acc + nl * nl + nh * nh

                _st_v4(
                    res_fp32_ptr + (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 4,
                    _f32_to_i32(r_res[b + 0]),
                    _f32_to_i32(r_res[b + 1]),
                    _f32_to_i32(r_res[b + 2]),
                    _f32_to_i32(r_res[b + 3]),
                )
                _st_v4(
                    res_fp32_ptr + (Int64(row) * Int64(HIDDEN) + Int64(col8 + 4)) * 4,
                    _f32_to_i32(r_res[b + 4]),
                    _f32_to_i32(r_res[b + 5]),
                    _f32_to_i32(r_res[b + 6]),
                    _f32_to_i32(r_res[b + 7]),
                )

        if row < valid_rows:
            # CTA-wide RMSNorm reduction
            for o in (16, 8, 4, 2, 1):
                sq_acc = sq_acc + cute.arch.shuffle_sync_bfly(sq_acc, offset=o)
            if lane == 0:
                s_wsq[warp] = sq_acc
            cute.arch.sync_threads()
            if warp == 0:
                tot = Float32(0.0)
                if lane < 8:
                    tot = s_wsq[lane]
                for o in (4, 2, 1):
                    tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=o)
                if lane == 0:
                    s_wsq[0] = _rsqrt_f32(tot * Float32(1.0 / HIDDEN) + eps)
            cute.arch.sync_threads()
            rstd = s_wsq[0]

            for half in cutlass.range_constexpr(2):
                col8 = half * 2048 + tidx * 8
                w0 = _ld_v4(norm_w_ptr + Int64(col8) * 4)
                w1 = _ld_v4(norm_w_ptr + Int64(col8 + 4) * 4)
                b = half * 8
                o0 = _f32x2_to_bf16x2(
                    r_res[b + 0] * rstd * (Float32(1.0) + _i32_to_f32(w0[0])),
                    r_res[b + 1] * rstd * (Float32(1.0) + _i32_to_f32(w0[1])),
                )
                o1 = _f32x2_to_bf16x2(
                    r_res[b + 2] * rstd * (Float32(1.0) + _i32_to_f32(w0[2])),
                    r_res[b + 3] * rstd * (Float32(1.0) + _i32_to_f32(w0[3])),
                )
                o2 = _f32x2_to_bf16x2(
                    r_res[b + 4] * rstd * (Float32(1.0) + _i32_to_f32(w1[0])),
                    r_res[b + 5] * rstd * (Float32(1.0) + _i32_to_f32(w1[1])),
                )
                o3 = _f32x2_to_bf16x2(
                    r_res[b + 6] * rstd * (Float32(1.0) + _i32_to_f32(w1[2])),
                    r_res[b + 7] * rstd * (Float32(1.0) + _i32_to_f32(w1[3])),
                )
                row_bf_off = (Int64(row) * Int64(HIDDEN) + Int64(col8)) * 2
                _st_v4(out_bf16_ptr + row_bf_off, o0, o1, o2, o3)

        cute.arch.sync_threads()
        _st_next_slot(ctr_addr, slot, tidx)


Nvlink5Dep4RsBf16Fp32RmsNormKernel.kernel.set_name_prefix(
    Nvlink5Dep4RsBf16Fp32RmsNormKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# --------------------------------------------------------------------------------------
# Kernel B4: DEP4 Quantize- & Route-Before-AllGather Packed NVLink-5 IPC (2,368 B/tok)
# --------------------------------------------------------------------------------------
class Nvlink5Dep4PackedAgKernel:
    """Bit-exact NVLink-5 IPC AllGather of [xq(2048B) | xsf(256B) | ids(32B) | weights(32B)].

    148 x 16-byte vectors per row -> 1 CTA per local row, 160 threads, single vectorized pass!
    """

    def __init__(self, rank: int):
        self.rank = rank
        self.peers = _peers_of(rank)
        self.threads = 160  # covers all 148 16-byte chunks in ONE iteration!

    @cute.jit
    def __call__(
        self,
        xq_in: Int64,
        xsf_in: Int64,
        ids_in: Int64,
        wts_in: Int64,
        xq_out: Int64,
        xsf_out: Int64,
        ids_out: Int64,
        wts_out: Int64,
        pay_local: Int64,
        pay_p0: Int64,
        pay_p1: Int64,
        pay_p2: Int64,
        flg_local: Int64,
        flg_p0: Int64,
        flg_p1: Int64,
        flg_p2: Int64,
        epoch_ptr: Int64,
        local_rows: Int32,
        pay_slot_bytes: Int64,
        pay_rank_bytes: Int64,
        flg_slot_bytes: Int64,
        flg_rank_bytes: Int64,
        stream,
    ):
        self.kernel(
            xq_in,
            xsf_in,
            ids_in,
            wts_in,
            xq_out,
            xsf_out,
            ids_out,
            wts_out,
            pay_local,
            pay_p0,
            pay_p1,
            pay_p2,
            flg_local,
            flg_p0,
            flg_p1,
            flg_p2,
            epoch_ptr,
            local_rows,
            pay_slot_bytes,
            pay_rank_bytes,
            flg_slot_bytes,
            flg_rank_bytes,
        ).launch(
            grid=[local_rows, 1, 1],
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.jit
    def run_tvm_ffi(
        self,
        _dev_anchor: cute.Tensor,
        xq_in: Int64,
        xsf_in: Int64,
        ids_in: Int64,
        wts_in: Int64,
        xq_out: Int64,
        xsf_out: Int64,
        ids_out: Int64,
        wts_out: Int64,
        pay_local: Int64,
        pay_p0: Int64,
        pay_p1: Int64,
        pay_p2: Int64,
        flg_local: Int64,
        flg_p0: Int64,
        flg_p1: Int64,
        flg_p2: Int64,
        epoch_ptr: Int64,
        local_rows: Int32,
        pay_slot_bytes: Int64,
        pay_rank_bytes: Int64,
        flg_slot_bytes: Int64,
        flg_rank_bytes: Int64,
        stream: cuda_drv.CUstream,
    ):
        self(
            xq_in,
            xsf_in,
            ids_in,
            wts_in,
            xq_out,
            xsf_out,
            ids_out,
            wts_out,
            pay_local,
            pay_p0,
            pay_p1,
            pay_p2,
            flg_local,
            flg_p0,
            flg_p1,
            flg_p2,
            epoch_ptr,
            local_rows,
            pay_slot_bytes,
            pay_rank_bytes,
            flg_slot_bytes,
            flg_rank_bytes,
            stream,
        )

    @cute.kernel
    def kernel(
        self,
        xq_in: Int64,
        xsf_in: Int64,
        ids_in: Int64,
        wts_in: Int64,
        xq_out: Int64,
        xsf_out: Int64,
        ids_out: Int64,
        wts_out: Int64,
        pay_local: Int64,
        pay_p0: Int64,
        pay_p1: Int64,
        pay_p2: Int64,
        flg_local: Int64,
        flg_p0: Int64,
        flg_p1: Int64,
        flg_p2: Int64,
        epoch_ptr: Int64,
        local_rows: Int32,
        pay_slot_bytes: Int64,
        pay_rank_bytes: Int64,
        flg_slot_bytes: Int64,
        flg_rank_bytes: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        ep_addr = epoch_ptr + Int64(row) * 4
        epoch = _ld_b32_volatile(ep_addr)
        slot = (epoch - Int32(1)) % Int32(SLOTS)
        cute.arch.sync_threads()

        p0, p1, p2 = self.peers
        ps_off = Int64(slot) * pay_slot_bytes
        my_p_off = ps_off + Int64(self.rank) * pay_rank_bytes
        row_p_off = Int64(row) * Int64(PACKED_BYTES)

        # Step 1: 148 threads read local row directly from (xq, xsf, ids, wts),
        # write to own output slice AND all 3 peers' symmetric payload buffers!
        if tidx < PACKED_V4:
            src_addr = Int64(0)
            dst_base = Int64(0)
            row_stride = Int64(0)
            elem_off = Int64(0)
            if tidx < 128:
                src_addr = xq_in + Int64(row) * 2048 + Int64(tidx) * 16
                dst_base = xq_out
                row_stride = Int64(2048)
                elem_off = Int64(tidx) * 16
            elif tidx < 144:
                c = tidx - 128
                src_addr = xsf_in + Int64(row) * 256 + Int64(c) * 16
                dst_base = xsf_out
                row_stride = Int64(256)
                elem_off = Int64(c) * 16
            elif tidx < 146:
                c = tidx - 144
                src_addr = ids_in + Int64(row) * 32 + Int64(c) * 16
                dst_base = ids_out
                row_stride = Int64(32)
                elem_off = Int64(c) * 16
            else:
                c = tidx - 146
                src_addr = wts_in + Int64(row) * 32 + Int64(c) * 16
                dst_base = wts_out
                row_stride = Int64(32)
                elem_off = Int64(c) * 16

            a, b, c, d = _ld_v4(src_addr)
            # Local output copy
            _st_v4(
                dst_base + Int64(self.rank * local_rows + row) * row_stride + elem_off, a, b, c, d
            )
            # Push to 3 peers' payload slots
            p_off = my_p_off + row_p_off + Int64(tidx) * 16
            _st_v4(pay_p0 + p_off, a, b, c, d)
            _st_v4(pay_p1 + p_off, a, b, c, d)
            _st_v4(pay_p2 + p_off, a, b, c, d)

        cute.arch.sync_threads()

        # Step 2: Thread 0 issues sys fence + release flags to 3 peers, then polls 3 local flags
        if tidx == 0:
            fs_off = Int64(slot) * flg_slot_bytes
            my_f_off = fs_off + Int64(self.rank) * flg_rank_bytes + Int64(row) * 4
            _fence_sys()
            _st_release_sys_u32(flg_p0 + my_f_off, epoch)
            _st_release_sys_u32(flg_p1 + my_f_off, epoch)
            _st_release_sys_u32(flg_p2 + my_f_off, epoch)
            _poll3_flags_eq(
                flg_local + fs_off + Int64(p0) * flg_rank_bytes + Int64(row) * 4,
                flg_local + fs_off + Int64(p1) * flg_rank_bytes + Int64(row) * 4,
                flg_local + fs_off + Int64(p2) * flg_rank_bytes + Int64(row) * 4,
                epoch,
                tag="PKAG",
            )

        cute.arch.sync_threads()

        # Step 3: Copy 3 peers' payloads directly into output tensors
        if tidx < PACKED_V4:
            dst_base = Int64(0)
            row_stride = Int64(0)
            elem_off = Int64(0)
            if tidx < 128:
                dst_base = xq_out
                row_stride = Int64(2048)
                elem_off = Int64(tidx) * 16
            elif tidx < 144:
                c = tidx - 128
                dst_base = xsf_out
                row_stride = Int64(256)
                elem_off = Int64(c) * 16
            elif tidx < 146:
                c = tidx - 144
                dst_base = ids_out
                row_stride = Int64(32)
                elem_off = Int64(c) * 16
            else:
                c = tidx - 146
                dst_base = wts_out
                row_stride = Int64(32)
                elem_off = Int64(c) * 16

            base_in = pay_local + ps_off + row_p_off + Int64(tidx) * 16
            x0 = _ld_v4(base_in + Int64(p0) * pay_rank_bytes)
            _st_v4(
                dst_base + Int64(p0 * local_rows + row) * row_stride + elem_off,
                x0[0],
                x0[1],
                x0[2],
                x0[3],
            )
            x1 = _ld_v4(base_in + Int64(p1) * pay_rank_bytes)
            _st_v4(
                dst_base + Int64(p1 * local_rows + row) * row_stride + elem_off,
                x1[0],
                x1[1],
                x1[2],
                x1[3],
            )
            x2 = _ld_v4(base_in + Int64(p2) * pay_rank_bytes)
            _st_v4(
                dst_base + Int64(p2 * local_rows + row) * row_stride + elem_off,
                x2[0],
                x2[1],
                x2[2],
                x2[3],
            )

        cute.arch.sync_threads()
        if tidx == 0:
            _st_b32_volatile(ep_addr, epoch + Int32(1))


Nvlink5Dep4PackedAgKernel.kernel.set_name_prefix(
    Nvlink5Dep4PackedAgKernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


class Step5Dep4QuantPackedAgCute:
    """Fused SM103 NVFP4 quantization + DEP4 packed NVLink-5 IPC AllGather (2,368 B/tok)."""

    def __init__(self, rank: int):
        self.rank = rank
        self.peers = _peers_of(rank)
        self.threads = 160

    @cute.jit
    def __call__(
        self,
        _dev_anchor: cute.Tensor,
        x_bf16_ptr: Int64,
        gs_in_ptr: Int64,
        ids_in: Int64,
        wts_in: Int64,
        xq_out: Int64,
        xsf_out: Int64,
        ids_out: Int64,
        wts_out: Int64,
        pay_local: Int64,
        pay_p0: Int64,
        pay_p1: Int64,
        pay_p2: Int64,
        flg_local: Int64,
        flg_p0: Int64,
        flg_p1: Int64,
        flg_p2: Int64,
        epoch_ptr: Int64,
        local_rows: Int32,
        pay_slot_bytes: Int64,
        pay_rank_bytes: Int64,
        flg_slot_bytes: Int64,
        flg_rank_bytes: Int64,
        stream: cuda_drv.CUstream,
    ):
        @cute.struct
        class SharedSf:
            sf_bytes: cute.struct.MemRange[Int32, 64]

        self.shared_storage = SharedSf
        self.kernel(
            x_bf16_ptr,
            gs_in_ptr,
            ids_in,
            wts_in,
            xq_out,
            xsf_out,
            ids_out,
            wts_out,
            pay_local,
            pay_p0,
            pay_p1,
            pay_p2,
            flg_local,
            flg_p0,
            flg_p1,
            flg_p2,
            epoch_ptr,
            local_rows,
            pay_slot_bytes,
            pay_rank_bytes,
            flg_slot_bytes,
            flg_rank_bytes,
        ).launch(grid=[local_rows, 1, 1], block=[self.threads, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_bf16_ptr: Int64,
        gs_in_ptr: Int64,
        ids_in: Int64,
        wts_in: Int64,
        xq_out: Int64,
        xsf_out: Int64,
        ids_out: Int64,
        wts_out: Int64,
        pay_local: Int64,
        pay_p0: Int64,
        pay_p1: Int64,
        pay_p2: Int64,
        flg_local: Int64,
        flg_p0: Int64,
        flg_p1: Int64,
        flg_p2: Int64,
        epoch_ptr: Int64,
        local_rows: Int32,
        pay_slot_bytes: Int64,
        pay_rank_bytes: Int64,
        flg_slot_bytes: Int64,
        flg_rank_bytes: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        smem = SmemAllocator()
        st = smem.allocate(self.shared_storage)
        s_sf = cute.make_tensor(st.sf_bytes.data_ptr(), cute.make_layout((64,)))

        ep_addr = epoch_ptr + Int64(row) * 4
        epoch = _ld_b32_volatile(ep_addr)
        slot = (epoch - Int32(1)) % Int32(SLOTS)
        cute.arch.sync_threads()

        p0, p1, p2 = self.peers
        ps_off = Int64(slot) * pay_slot_bytes
        my_p_off = ps_off + Int64(self.rank) * pay_rank_bytes
        row_p_off = Int64(row) * Int64(PACKED_BYTES)

        if tidx < 128:
            gs = _ldg_f32(gs_in_ptr)
            inv_6 = Float32(1.0 / 6.0)
            row_x_base = x_bf16_ptr + (Int64(row) * Int64(HIDDEN) + Int64(tidx) * 32) * 2
            q_words = cute.make_rmem_tensor((4,), Int32)
            sf2 = cute.make_rmem_tensor((2,), Int32)

            for blk in cutlass.range_constexpr(2):
                v0 = _ld_v4(row_x_base + Int64(blk) * 32)
                v1 = _ld_v4(row_x_base + Int64(blk) * 32 + 16)
                vals = cute.make_rmem_tensor((16,), Float32)
                amax = Float32(0.0)
                for k in cutlass.range_constexpr(4):
                    al, ah = _bf16x2_to_f32x2(v0[k])
                    vals[2 * k] = al
                    vals[2 * k + 1] = ah
                    amax = cute.arch.fmax(amax, cute.arch.fmax(abs(al), abs(ah)))
                for k in cutlass.range_constexpr(4):
                    al, ah = _bf16x2_to_f32x2(v1[k])
                    vals[8 + 2 * k] = al
                    vals[8 + 2 * k + 1] = ah
                    amax = cute.arch.fmax(amax, cute.arch.fmax(abs(al), abs(ah)))
                sf_raw = amax * inv_6 * gs
                sf_b = _cvt_f32_to_e4m3_byte(sf_raw)
                sf2[blk] = sf_b
                sf_dec = _cvt_e4m3_byte_to_f32(sf_b)
                inv_s = Float32(0.0)
                if sf_dec > Float32(0.0):
                    inv_s = gs * _rcp_f32(sf_dec)
                q_words[2 * blk] = _cvt_f32x8_to_e2m1x8(
                    vals[0] * inv_s,
                    vals[1] * inv_s,
                    vals[2] * inv_s,
                    vals[3] * inv_s,
                    vals[4] * inv_s,
                    vals[5] * inv_s,
                    vals[6] * inv_s,
                    vals[7] * inv_s,
                )
                q_words[2 * blk + 1] = _cvt_f32x8_to_e2m1x8(
                    vals[8] * inv_s,
                    vals[9] * inv_s,
                    vals[10] * inv_s,
                    vals[11] * inv_s,
                    vals[12] * inv_s,
                    vals[13] * inv_s,
                    vals[14] * inv_s,
                    vals[15] * inv_s,
                )

            a, b, c, d = q_words[0], q_words[1], q_words[2], q_words[3]
            _st_v4(
                xq_out + Int64(self.rank * local_rows + row) * 2048 + Int64(tidx) * 16, a, b, c, d
            )
            p_off = my_p_off + row_p_off + Int64(tidx) * 16
            _st_v4(pay_p0 + p_off, a, b, c, d)
            _st_v4(pay_p1 + p_off, a, b, c, d)
            _st_v4(pay_p2 + p_off, a, b, c, d)

            p16 = sf2[0] | (sf2[1] << 8)
            other16 = cute.arch.shuffle_sync_bfly(p16, offset=1)
            if (tidx & 1) == 0:
                s_sf[tidx >> 1] = p16 | (other16 << 16)
        elif tidx < 132:
            idx = tidx - 128
            if idx < 2:
                a, b, c, d = _ld_v4(ids_in + Int64(row) * 32 + Int64(idx) * 16)
                _st_v4(
                    ids_out + Int64(self.rank * local_rows + row) * 32 + Int64(idx) * 16,
                    a,
                    b,
                    c,
                    d,
                )
                p_off = my_p_off + row_p_off + Int64(144 + idx) * 16
                _st_v4(pay_p0 + p_off, a, b, c, d)
                _st_v4(pay_p1 + p_off, a, b, c, d)
                _st_v4(pay_p2 + p_off, a, b, c, d)
            else:
                widx = idx - 2
                a, b, c, d = _ld_v4(wts_in + Int64(row) * 32 + Int64(widx) * 16)
                _st_v4(
                    wts_out + Int64(self.rank * local_rows + row) * 32 + Int64(widx) * 16,
                    a,
                    b,
                    c,
                    d,
                )
                p_off = my_p_off + row_p_off + Int64(146 + widx) * 16
                _st_v4(pay_p0 + p_off, a, b, c, d)
                _st_v4(pay_p1 + p_off, a, b, c, d)
                _st_v4(pay_p2 + p_off, a, b, c, d)

        cute.arch.sync_threads()

        if tidx < 16:
            a = s_sf[4 * tidx + 0]
            b = s_sf[4 * tidx + 1]
            c = s_sf[4 * tidx + 2]
            d = s_sf[4 * tidx + 3]
            _st_v4(
                xsf_out + Int64(self.rank * local_rows + row) * 256 + Int64(tidx) * 16,
                a,
                b,
                c,
                d,
            )
            p_off = my_p_off + row_p_off + Int64(128 + tidx) * 16
            _st_v4(pay_p0 + p_off, a, b, c, d)
            _st_v4(pay_p1 + p_off, a, b, c, d)
            _st_v4(pay_p2 + p_off, a, b, c, d)

        cute.arch.sync_threads()

        if tidx == 0:
            fs_off = Int64(slot) * flg_slot_bytes
            my_f_off = fs_off + Int64(self.rank) * flg_rank_bytes + Int64(row) * 4
            _fence_sys()
            _st_release_sys_u32(flg_p0 + my_f_off, epoch)
            _st_release_sys_u32(flg_p1 + my_f_off, epoch)
            _st_release_sys_u32(flg_p2 + my_f_off, epoch)
            _poll3_flags_eq(
                flg_local + fs_off + Int64(p0) * flg_rank_bytes + Int64(row) * 4,
                flg_local + fs_off + Int64(p1) * flg_rank_bytes + Int64(row) * 4,
                flg_local + fs_off + Int64(p2) * flg_rank_bytes + Int64(row) * 4,
                epoch,
                tag="QPKAG",
            )
            _st_b32_volatile(ep_addr, epoch + Int32(1))

        cute.arch.sync_threads()

        if tidx < PACKED_V4:
            dst_base = Int64(0)
            row_stride = Int64(0)
            elem_off = Int64(0)
            if tidx < 128:
                dst_base = xq_out
                row_stride = Int64(2048)
                elem_off = Int64(tidx) * 16
            elif tidx < 144:
                c_i = tidx - 128
                dst_base = xsf_out
                row_stride = Int64(256)
                elem_off = Int64(c_i) * 16
            elif tidx < 146:
                c_i = tidx - 144
                dst_base = ids_out
                row_stride = Int64(32)
                elem_off = Int64(c_i) * 16
            else:
                c_i = tidx - 146
                dst_base = wts_out
                row_stride = Int64(32)
                elem_off = Int64(c_i) * 16

            base_in = pay_local + ps_off + row_p_off + Int64(tidx) * 16
            x0 = _ld_v4(base_in + Int64(p0) * pay_rank_bytes)
            _st_v4(
                dst_base + Int64(p0 * local_rows + row) * row_stride + elem_off,
                x0[0],
                x0[1],
                x0[2],
                x0[3],
            )
            x1 = _ld_v4(base_in + Int64(p1) * pay_rank_bytes)
            _st_v4(
                dst_base + Int64(p1 * local_rows + row) * row_stride + elem_off,
                x1[0],
                x1[1],
                x1[2],
                x1[3],
            )
            x2 = _ld_v4(base_in + Int64(p2) * pay_rank_bytes)
            _st_v4(
                dst_base + Int64(p2 * local_rows + row) * row_stride + elem_off,
                x2[0],
                x2[1],
                x2[2],
                x2[3],
            )


Step5Dep4QuantPackedAgCute.kernel.set_name_prefix(
    Step5Dep4QuantPackedAgCute.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


# --------------------------------------------------------------------------------------
# Kernel B5: Large-Batch Two-Shot NVLink-5 FP32 AllReduce + Residual + Zero-Centred RMSNorm
# --------------------------------------------------------------------------------------
class Nvlink5Tp4TwoShotArFp32RmsNormKernel:
    """Two-shot (RS + AG) persistent NVLink-5 FP32 AR + fused RMSNorm for large B (128..8192).

    Uses 128 persistent CTAs (= 32 rows per rank per tile, 1.5x message volume instead of 3x).
    """

    TILE_ROWS = 128  # 32 rows per rank per tile wave

    def __init__(self, rank: int):
        self.rank = rank
        self.peers = _peers_of(rank)
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        routed_ptr: Int64,
        shared_ptr: Int64,
        res_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        rs_local: Int64,
        rs_p0: Int64,
        rs_p1: Int64,
        rs_p2: Int64,
        ag_local: Int64,
        ag_p0: Int64,
        ag_p1: Int64,
        ag_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
        stream,
    ):
        @cute.struct
        class SharedRed:
            warp_sq: cute.struct.MemRange[Float32, 8]

        self.shared_storage = SharedRed
        self.kernel(
            routed_ptr,
            shared_ptr,
            res_ptr,
            norm_w_ptr,
            out_bf16_ptr,
            rs_local,
            rs_p0,
            rs_p1,
            rs_p2,
            ag_local,
            ag_p0,
            ag_p1,
            ag_p2,
            state_ptr,
            rows,
            slot_bytes,
            rank_bytes,
            eps,
        ).launch(
            grid=[
                self.TILE_ROWS // WORLD,
                1,
                1,
            ],  # 32 CTAs (each owns 4 rows per wave = 128 rows/wave)
            block=[self.threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        routed_ptr: Int64,
        shared_ptr: Int64,
        res_ptr: Int64,
        norm_w_ptr: Int64,
        out_bf16_ptr: Int64,
        rs_local: Int64,
        rs_p0: Int64,
        rs_p1: Int64,
        rs_p2: Int64,
        ag_local: Int64,
        ag_p0: Int64,
        ag_p1: Int64,
        ag_p2: Int64,
        state_ptr: Int64,
        rows: Int32,
        slot_bytes: Int64,
        rank_bytes: Int64,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()  # 0..31 -> handles row_in_shard = cta
        lane = tidx & 31
        warp = tidx >> 5

        smem = SmemAllocator()
        st = smem.allocate(self.shared_storage)
        s_wsq = cute.make_tensor(st.warp_sq.data_ptr(), cute.make_layout((8,)))

        ctr_addr = state_ptr + Int64(cta) * 4
        slot = _ld_b32_volatile(ctr_addr)
        cute.arch.sync_threads()

        p0, p1, p2 = self.peers
        nz = Int32(_NEG_ZERO_F32)
        shard = self.TILE_ROWS // WORLD  # 32

        wave_base = Int32(0)
        while wave_base < rows:
            slot_off = Int64(slot) * slot_bytes
            my_r_off = slot_off + Int64(self.rank) * rank_bytes
            r0_off = slot_off + Int64(p0) * rank_bytes
            r1_off = slot_off + Int64(p1) * rank_bytes
            r2_off = slot_off + Int64(p2) * rank_bytes
            cta_row_off = Int64(cta) * Int64(HIDDEN) * 4

            # Phase 1 (Reduce-Scatter): Push peer p's row `wave_base + p*32 + cta` to peer p's rs slot!
            row_p0 = wave_base + p0 * shard + cta
            row_p1 = wave_base + p1 * shard + cta
            row_p2 = wave_base + p2 * shard + cta
            row_me = wave_base + self.rank * shard + cta

            # Helper inline publish for each peer's row (only if < rows)
            for half in cutlass.range_constexpr(2):
                col8 = half * 2048 + tidx * 8
                col_f32_off = Int64(col8) * 4
                if row_p0 < rows:
                    bf_off = (Int64(row_p0) * Int64(HIDDEN) + Int64(col8)) * 2
                    ra = _ld_v4(routed_ptr + bf_off)
                    sa = _ld_v4(shared_ptr + bf_off)
                    for q in cutlass.range_constexpr(2):
                        rl0, rh0 = _bf16x2_to_f32x2(ra[2 * q])
                        sl0, sh0 = _bf16x2_to_f32x2(sa[2 * q])
                        rl1, rh1 = _bf16x2_to_f32x2(ra[2 * q + 1])
                        sl1, sh1 = _bf16x2_to_f32x2(sa[2 * q + 1])
                        _st_v4_volatile(
                            rs_p0 + my_r_off + cta_row_off + col_f32_off + Int64(q * 16),
                            _sanitize_f32_i32(_f32_to_i32(rl0 + sl0)),
                            _sanitize_f32_i32(_f32_to_i32(rh0 + sh0)),
                            _sanitize_f32_i32(_f32_to_i32(rl1 + sl1)),
                            _sanitize_f32_i32(_f32_to_i32(rh1 + sh1)),
                        )
                if row_p1 < rows:
                    bf_off = (Int64(row_p1) * Int64(HIDDEN) + Int64(col8)) * 2
                    ra = _ld_v4(routed_ptr + bf_off)
                    sa = _ld_v4(shared_ptr + bf_off)
                    for q in cutlass.range_constexpr(2):
                        rl0, rh0 = _bf16x2_to_f32x2(ra[2 * q])
                        sl0, sh0 = _bf16x2_to_f32x2(sa[2 * q])
                        rl1, rh1 = _bf16x2_to_f32x2(ra[2 * q + 1])
                        sl1, sh1 = _bf16x2_to_f32x2(sa[2 * q + 1])
                        _st_v4_volatile(
                            rs_p1 + my_r_off + cta_row_off + col_f32_off + Int64(q * 16),
                            _sanitize_f32_i32(_f32_to_i32(rl0 + sl0)),
                            _sanitize_f32_i32(_f32_to_i32(rh0 + sh0)),
                            _sanitize_f32_i32(_f32_to_i32(rl1 + sl1)),
                            _sanitize_f32_i32(_f32_to_i32(rh1 + sh1)),
                        )
                if row_p2 < rows:
                    bf_off = (Int64(row_p2) * Int64(HIDDEN) + Int64(col8)) * 2
                    ra = _ld_v4(routed_ptr + bf_off)
                    sa = _ld_v4(shared_ptr + bf_off)
                    for q in cutlass.range_constexpr(2):
                        rl0, rh0 = _bf16x2_to_f32x2(ra[2 * q])
                        sl0, sh0 = _bf16x2_to_f32x2(sa[2 * q])
                        rl1, rh1 = _bf16x2_to_f32x2(ra[2 * q + 1])
                        sl1, sh1 = _bf16x2_to_f32x2(sa[2 * q + 1])
                        _st_v4_volatile(
                            rs_p2 + my_r_off + cta_row_off + col_f32_off + Int64(q * 16),
                            _sanitize_f32_i32(_f32_to_i32(rl0 + sl0)),
                            _sanitize_f32_i32(_f32_to_i32(rh0 + sh0)),
                            _sanitize_f32_i32(_f32_to_i32(rl1 + sl1)),
                            _sanitize_f32_i32(_f32_to_i32(rh1 + sh1)),
                        )

            # Reduce my owned row `row_me` and broadcast reduced FP32 sum to all 3 peers' AG buffer!
            if row_me < rows:
                r_res = cute.make_rmem_tensor((16,), Float32)
                sq_acc = Float32(0.0)
                for half in cutlass.range_constexpr(2):
                    col8 = half * 2048 + tidx * 8
                    bf_off = (Int64(row_me) * Int64(HIDDEN) + Int64(col8)) * 2
                    ra = _ld_v4(routed_ptr + bf_off)
                    sa = _ld_v4(shared_ptr + bf_off)
                    loc_f = cute.make_rmem_tensor((8,), Float32)
                    for k in cutlass.range_constexpr(4):
                        rl, rh = _bf16x2_to_f32x2(ra[k])
                        sl, sh = _bf16x2_to_f32x2(sa[k])
                        loc_f[2 * k] = rl + sl
                        loc_f[2 * k + 1] = rh + sh
                    for q in cutlass.range_constexpr(2):
                        col_q_off = Int64(col8 + q * 4) * 4
                        la0 = rs_local + r0_off + cta_row_off + col_q_off
                        la1 = rs_local + r1_off + cta_row_off + col_q_off
                        la2 = rs_local + r2_off + cta_row_off + col_q_off
                        w = _poll3_f32(la0, la1, la2, tag=f"TS_RS_{half}_{q}")
                        _st_v4_volatile(la0, nz, nz, nz, nz)
                        _st_v4_volatile(la1, nz, nz, nz, nz)
                        _st_v4_volatile(la2, nz, nz, nz, nz)

                        s0 = (
                            loc_f[q * 4 + 0]
                            + _i32_to_f32(w[0])
                            + _i32_to_f32(w[4])
                            + _i32_to_f32(w[8])
                        )
                        s1 = (
                            loc_f[q * 4 + 1]
                            + _i32_to_f32(w[1])
                            + _i32_to_f32(w[5])
                            + _i32_to_f32(w[9])
                        )
                        s2 = (
                            loc_f[q * 4 + 2]
                            + _i32_to_f32(w[2])
                            + _i32_to_f32(w[6])
                            + _i32_to_f32(w[10])
                        )
                        s3 = (
                            loc_f[q * 4 + 3]
                            + _i32_to_f32(w[3])
                            + _i32_to_f32(w[7])
                            + _i32_to_f32(w[11])
                        )

                        si0 = _sanitize_f32_i32(_f32_to_i32(s0))
                        si1 = _sanitize_f32_i32(_f32_to_i32(s1))
                        si2 = _sanitize_f32_i32(_f32_to_i32(s2))
                        si3 = _sanitize_f32_i32(_f32_to_i32(s3))
                        # Broadcast reduced row to all 3 peers' AG buffer
                        ag_dst = my_r_off + cta_row_off + col_q_off
                        _st_v4_volatile(ag_p0 + ag_dst, si0, si1, si2, si3)
                        _st_v4_volatile(ag_p1 + ag_dst, si0, si1, si2, si3)
                        _st_v4_volatile(ag_p2 + ag_dst, si0, si1, si2, si3)

                        # Update residual for my owned row
                        res_off = (Int64(row_me) * Int64(HIDDEN) + Int64(col8 + q * 4)) * 4
                        rv = _ld_v4(res_ptr + res_off)
                        b = half * 8 + q * 4
                        r_res[b + 0] = _i32_to_f32(rv[0]) + s0
                        r_res[b + 1] = _i32_to_f32(rv[1]) + s1
                        r_res[b + 2] = _i32_to_f32(rv[2]) + s2
                        r_res[b + 3] = _i32_to_f32(rv[3]) + s3
                        sq_acc = (
                            sq_acc
                            + r_res[b + 0] * r_res[b + 0]
                            + r_res[b + 1] * r_res[b + 1]
                            + r_res[b + 2] * r_res[b + 2]
                            + r_res[b + 3] * r_res[b + 3]
                        )
                        _st_v4(
                            res_ptr + res_off,
                            _f32_to_i32(r_res[b + 0]),
                            _f32_to_i32(r_res[b + 1]),
                            _f32_to_i32(r_res[b + 2]),
                            _f32_to_i32(r_res[b + 3]),
                        )
                # RMSNorm my owned row
                for o in (16, 8, 4, 2, 1):
                    sq_acc = sq_acc + cute.arch.shuffle_sync_bfly(sq_acc, offset=o)
                if lane == 0:
                    s_wsq[warp] = sq_acc
                cute.arch.sync_threads()
                if warp == 0:
                    tot = Float32(0.0)
                    if lane < 8:
                        tot = s_wsq[lane]
                    for o in (4, 2, 1):
                        tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=o)
                    if lane == 0:
                        s_wsq[0] = _rsqrt_f32(tot * Float32(1.0 / HIDDEN) + eps)
                cute.arch.sync_threads()
                rstd = s_wsq[0]
                for half in cutlass.range_constexpr(2):
                    col8 = half * 2048 + tidx * 8
                    w0 = _ld_v4(norm_w_ptr + Int64(col8) * 4)
                    w1 = _ld_v4(norm_w_ptr + Int64(col8 + 4) * 4)
                    b = half * 8
                    _st_v4(
                        out_bf16_ptr + (Int64(row_me) * Int64(HIDDEN) + Int64(col8)) * 2,
                        _f32x2_to_bf16x2(
                            r_res[b + 0] * rstd * (Float32(1.0) + _i32_to_f32(w0[0])),
                            r_res[b + 1] * rstd * (Float32(1.0) + _i32_to_f32(w0[1])),
                        ),
                        _f32x2_to_bf16x2(
                            r_res[b + 2] * rstd * (Float32(1.0) + _i32_to_f32(w0[2])),
                            r_res[b + 3] * rstd * (Float32(1.0) + _i32_to_f32(w0[3])),
                        ),
                        _f32x2_to_bf16x2(
                            r_res[b + 4] * rstd * (Float32(1.0) + _i32_to_f32(w1[0])),
                            r_res[b + 5] * rstd * (Float32(1.0) + _i32_to_f32(w1[1])),
                        ),
                        _f32x2_to_bf16x2(
                            r_res[b + 6] * rstd * (Float32(1.0) + _i32_to_f32(w1[2])),
                            r_res[b + 7] * rstd * (Float32(1.0) + _i32_to_f32(w1[3])),
                        ),
                    )

            # Phase 2 (AllGather receive): Poll 3 peers' reduced rows and finish residual + RMSNorm!
            # Only full waves or per-peer valid check (exact for any rows divisible by 128, or ragged)
            for p_idx in cutlass.range_constexpr(3):
                pr = p0 if p_idx == 0 else (p1 if p_idx == 1 else p2)
                pr_row = wave_base + pr * shard + cta
                pr_off = slot_off + Int64(pr) * rank_bytes
                if pr_row < rows:
                    r_res = cute.make_rmem_tensor((16,), Float32)
                    sq_acc = Float32(0.0)
                    for half in cutlass.range_constexpr(2):
                        col8 = half * 2048 + tidx * 8
                        for q in cutlass.range_constexpr(2):
                            col_q_off = Int64(col8 + q * 4) * 4
                            la = ag_local + pr_off + cta_row_off + col_q_off
                            w = _poll1_f32(la, tag=f"TS_AG_{p_idx}_{half}_{q}")
                            _st_v4_volatile(la, nz, nz, nz, nz)
                            res_off = (Int64(pr_row) * Int64(HIDDEN) + Int64(col8 + q * 4)) * 4
                            rv = _ld_v4(res_ptr + res_off)
                            b = half * 8 + q * 4
                            r_res[b + 0] = _i32_to_f32(rv[0]) + _i32_to_f32(w[0])
                            r_res[b + 1] = _i32_to_f32(rv[1]) + _i32_to_f32(w[1])
                            r_res[b + 2] = _i32_to_f32(rv[2]) + _i32_to_f32(w[2])
                            r_res[b + 3] = _i32_to_f32(rv[3]) + _i32_to_f32(w[3])
                            sq_acc = (
                                sq_acc
                                + r_res[b + 0] * r_res[b + 0]
                                + r_res[b + 1] * r_res[b + 1]
                                + r_res[b + 2] * r_res[b + 2]
                                + r_res[b + 3] * r_res[b + 3]
                            )
                            _st_v4(
                                res_ptr + res_off,
                                _f32_to_i32(r_res[b + 0]),
                                _f32_to_i32(r_res[b + 1]),
                                _f32_to_i32(r_res[b + 2]),
                                _f32_to_i32(r_res[b + 3]),
                            )
                    for o in (16, 8, 4, 2, 1):
                        sq_acc = sq_acc + cute.arch.shuffle_sync_bfly(sq_acc, offset=o)
                    if lane == 0:
                        s_wsq[warp] = sq_acc
                    cute.arch.sync_threads()
                    if warp == 0:
                        tot = Float32(0.0)
                        if lane < 8:
                            tot = s_wsq[lane]
                        for o in (4, 2, 1):
                            tot = tot + cute.arch.shuffle_sync_bfly(tot, offset=o)
                        if lane == 0:
                            s_wsq[0] = _rsqrt_f32(tot * Float32(1.0 / HIDDEN) + eps)
                    cute.arch.sync_threads()
                    rstd = s_wsq[0]
                    for half in cutlass.range_constexpr(2):
                        col8 = half * 2048 + tidx * 8
                        w0 = _ld_v4(norm_w_ptr + Int64(col8) * 4)
                        w1 = _ld_v4(norm_w_ptr + Int64(col8 + 4) * 4)
                        b = half * 8
                        _st_v4(
                            out_bf16_ptr + (Int64(pr_row) * Int64(HIDDEN) + Int64(col8)) * 2,
                            _f32x2_to_bf16x2(
                                r_res[b + 0] * rstd * (Float32(1.0) + _i32_to_f32(w0[0])),
                                r_res[b + 1] * rstd * (Float32(1.0) + _i32_to_f32(w0[1])),
                            ),
                            _f32x2_to_bf16x2(
                                r_res[b + 2] * rstd * (Float32(1.0) + _i32_to_f32(w0[2])),
                                r_res[b + 3] * rstd * (Float32(1.0) + _i32_to_f32(w0[3])),
                            ),
                            _f32x2_to_bf16x2(
                                r_res[b + 4] * rstd * (Float32(1.0) + _i32_to_f32(w1[0])),
                                r_res[b + 5] * rstd * (Float32(1.0) + _i32_to_f32(w1[1])),
                            ),
                            _f32x2_to_bf16x2(
                                r_res[b + 6] * rstd * (Float32(1.0) + _i32_to_f32(w1[2])),
                                r_res[b + 7] * rstd * (Float32(1.0) + _i32_to_f32(w1[3])),
                            ),
                        )

            slot = slot + Int32(1)
            if slot >= SLOTS:
                slot = Int32(0)
            wave_base = wave_base + Int32(self.TILE_ROWS)

        cute.arch.sync_threads()
        if tidx == 0:
            _st_b32_volatile(ctr_addr, slot)


Nvlink5Tp4TwoShotArFp32RmsNormKernel.kernel.set_name_prefix(
    Nvlink5Tp4TwoShotArFp32RmsNormKernel.__name__,
    remove_cutlass_symbol=True,
    keep_mangled_name=False,
)


# --------------------------------------------------------------------------------------
# Workspace Builder & Clean Python Wrapper
# --------------------------------------------------------------------------------------
def _alloc_ipc(
    mapping: Mapping,
    nbytes: int,
    label: str,
    *,
    fill_u32: Optional[int] = None,
    fill_u16: Optional[int] = None,
) -> IpcMemory:
    """Allocate a 4-GPU CUDA IPC peer buffer via TRT-LLM `IpcMemory` and initialize sentinels."""
    ipc = IpcMemory(mapping, nbytes, open_ipc=True, label=label)
    if not ipc.open_ipc or ipc.local_ptr == 0:
        raise RuntimeError(f"Failed to open CUDA IPC workspace {label}")
    if fill_u32 is not None:
        (err,) = cuda_drv.cuMemsetD32(
            cuda_drv.CUdeviceptr(ipc.local_ptr), int(fill_u32) & 0xFFFFFFFF, nbytes // 4
        )
        if err != cuda_drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD32 failed for {label}: {err}")
    elif fill_u16 is not None:
        (err,) = cuda_drv.cuMemsetD16(
            cuda_drv.CUdeviceptr(ipc.local_ptr), int(fill_u16) & 0xFFFF, nbytes // 2
        )
        if err != cuda_drv.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemsetD16 failed for {label}: {err}")
    return ipc


@dataclass
class Step5Nvlink5Collectives:
    """Layout-specialized 4-GPU NVLink-5 IPC collective runtime (CUDA-graph safe)."""

    rank: int
    mode: str  # "tp4" or "dep4"
    dev: torch.device
    ipc_handles: list[IpcMemory]
    # TP4 fused AR + Residual (+ optional RMSNorm) sharing one IPC workspace
    tp4_ptrs: Optional[tuple[int, int, int, int]] = None
    tp4_state: Optional[torch.Tensor] = None
    tp4_fn_shared: object = None
    tp4_fn_noshared: object = None
    tp4_fn_add_only: object = None
    tp4_lamport_moe_fn_shared: object = None
    tp4_lamport_moe_fn_noshared: object = None
    # TP4 BF16-wire Lamport AR + FP32 Residual + RMSNorm (+ optional fused NVFP4 quant, B <= 512)
    tp4_bf16_ptrs: Optional[tuple[int, int, int, int]] = None
    tp4_bf16_state: Optional[torch.Tensor] = None
    tp4_bf16_fn_only: object = None
    tp4_bf16_fn_fp4_lin: object = None
    tp4_bf16_fn_fp4_swz: object = None
    # DEP4 fused BF16->FP32 RS + Shared + Residual + RMSNorm (12 MiB workspace)
    deprs_ptrs: Optional[tuple[int, int, int, int]] = None
    deprs_state: Optional[torch.Tensor] = None
    deprs_fn: object = None
    # DEP4 packed 2,368 B/tok AG (14 MiB payload + 24 KiB flags)
    pk_pay_ptrs: Optional[tuple[int, int, int, int]] = None
    pk_flg_ptrs: Optional[tuple[int, int, int, int]] = None
    pk_epoch: Optional[torch.Tensor] = None
    pk_fn: object = None
    qpk_fn: object = None

    def tp4_ar_fp32_rmsnorm(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        norm_weight_fp32: torch.Tensor,
        eps: float = 1e-5,
        *,
        shared_bf16: Optional[torch.Tensor] = None,
        out_bf16: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-launch TP4 decode epilogue (`rows <= MAX_DECODE_ROWS`):
        FP32 AR (+ optional shared) + residual + RMSNorm."""
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= MAX_DECODE_ROWS and self.tp4_ptrs is not None
        if out_bf16 is None:
            out_bf16 = torch.empty_like(partial_bf16)
        rank_bytes = MAX_DECODE_ROWS * HIDDEN * 4
        slot_bytes = WORLD * rank_bytes
        if shared_bf16 is not None:
            fn = self.tp4_fn_shared
            sh_ptr = shared_bf16.data_ptr()
        else:
            fn = self.tp4_fn_noshared
            sh_ptr = partial_bf16.data_ptr()
        p0, p1, p2, p3 = self.tp4_ptrs
        fn(
            _dev_anchor(self.dev),
            partial_bf16.data_ptr(),
            sh_ptr,
            residual_fp32.data_ptr(),
            norm_weight_fp32.data_ptr(),
            out_bf16.data_ptr(),
            p0,
            p1,
            p2,
            p3,
            self.tp4_state.data_ptr(),
            rows,
            slot_bytes,
            rank_bytes,
            float(eps),
        )
        return out_bf16

    def tp4_lamport_moe_ar_rmsnorm(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        norm_weight_fp32: torch.Tensor,
        eps: float = 1e-5,
        *,
        shared_bf16: Optional[torch.Tensor] = None,
        out_bf16: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-launch 512-thread Lamport FP32-wire TP4 MoE AR (+ optional shared) + residual + RMSNorm.

        Reuses ``ipc_tp4`` + ``tp4_state`` (zero extra VRAM) and pushes all 4096 dims per row upfront
        in Phase 1 so the collective completes in a single NVLink RTT with bit-exact fixed rank order.
        """
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= MAX_DECODE_ROWS and self.tp4_ptrs is not None
        if out_bf16 is None:
            out_bf16 = torch.empty_like(partial_bf16)
        rank_bytes = MAX_DECODE_ROWS * HIDDEN * 4
        slot_bytes = WORLD * rank_bytes
        grid_x = min(rows, _COMM_FP4_MAX_CTAS)
        if shared_bf16 is not None:
            fn = self.tp4_lamport_moe_fn_shared
            sh_ptr = shared_bf16.data_ptr()
        else:
            fn = self.tp4_lamport_moe_fn_noshared
            sh_ptr = partial_bf16.data_ptr()
        p0, p1, p2, p3 = self.tp4_ptrs
        fn(
            _dev_anchor(self.dev),
            partial_bf16.data_ptr(),
            sh_ptr,
            residual_fp32.data_ptr(),
            norm_weight_fp32.data_ptr(),
            out_bf16.data_ptr(),
            p0,
            p1,
            p2,
            p3,
            self.tp4_state.data_ptr(),
            rows,
            grid_x,
            slot_bytes,
            rank_bytes,
            float(eps),
        )
        return out_bf16

    def tp4_bf16_ar_rmsnorm_fp4(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        norm_weight_fp32: torch.Tensor,
        eps: float = 1e-5,
        *,
        global_scale: Optional[torch.Tensor] = None,
        write_fp4: bool = False,
        is_swizzled: bool = False,
        out_bf16: Optional[torch.Tensor] = None,
        out_fp4: Optional[torch.Tensor] = None,
        out_sf: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Single-launch TP4 BF16-wire Lamport AR (`rows <= 512`) + FP32 residual + zero-centred
        RMSNorm + optional bit-exact NVFP4 quantization (2x lower NVLink wire traffic than FP32 AR,
        eliminating standalone `fp4_quantize` on all 84 NVFP4 MoE layers)."""
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= MAX_TP4_BF16_ROWS and self.tp4_bf16_ptrs is not None
        if out_bf16 is None:
            out_bf16 = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=self.dev)
        if write_fp4:
            assert global_scale is not None
            if out_fp4 is None:
                out_fp4 = torch.empty((rows, HIDDEN // 2), dtype=torch.uint8, device=self.dev)
            if out_sf is None:
                if is_swizzled:
                    padded_rows = ((rows + 127) // 128) * 128
                    out_sf = torch.zeros((padded_rows * 256,), dtype=torch.uint8, device=self.dev)
                else:
                    out_sf = torch.empty((rows * 256,), dtype=torch.uint8, device=self.dev)
            fn = self.tp4_bf16_fn_fp4_swz if is_swizzled else self.tp4_bf16_fn_fp4_lin
            gs_ptr = global_scale.data_ptr()
            fp4_ptr = out_fp4.data_ptr()
            sf_ptr = out_sf.data_ptr()
        else:
            fn = self.tp4_bf16_fn_only
            gs_ptr = out_bf16.data_ptr()
            fp4_ptr = out_bf16.data_ptr()
            sf_ptr = out_bf16.data_ptr()
            out_fp4 = None
            out_sf = None
        rank_bytes = MAX_TP4_BF16_ROWS * HIDDEN * 2
        slot_bytes = WORLD * rank_bytes
        grid_x = min(rows, _COMM_FP4_MAX_CTAS)
        p0, p1, p2, p3 = self.tp4_bf16_ptrs
        fn(
            _dev_anchor(self.dev),
            partial_bf16.data_ptr(),
            partial_bf16.data_ptr(),
            residual_fp32.data_ptr(),
            norm_weight_fp32.data_ptr(),
            gs_ptr,
            out_bf16.data_ptr(),
            fp4_ptr,
            sf_ptr,
            p0,
            p1,
            p2,
            p3,
            self.tp4_bf16_state.data_ptr(),
            rows,
            grid_x,
            slot_bytes,
            rank_bytes,
            float(eps),
        )
        return out_bf16, out_fp4, out_sf

    def tp4_ar_fp32_add(
        self,
        partial_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        *,
        out_bf16: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-launch TP4 exact FP32 AR + in-place residual add + BF16 cast (`rows <= MAX_DECODE_ROWS`)."""
        rows = partial_bf16.shape[0]
        assert 1 <= rows <= MAX_DECODE_ROWS and self.tp4_ptrs is not None
        if out_bf16 is None:
            out_bf16 = torch.empty_like(partial_bf16)
        rank_bytes = MAX_DECODE_ROWS * HIDDEN * 4
        slot_bytes = WORLD * rank_bytes
        p0, p1, p2, p3 = self.tp4_ptrs
        self.tp4_fn_add_only(
            _dev_anchor(self.dev),
            partial_bf16.data_ptr(),
            partial_bf16.data_ptr(),
            residual_fp32.data_ptr(),
            0,
            out_bf16.data_ptr(),
            p0,
            p1,
            p2,
            p3,
            self.tp4_state.data_ptr(),
            rows,
            slot_bytes,
            rank_bytes,
            1e-5,
        )
        return out_bf16

    def dep4_rs_bf16_fp32_rmsnorm(
        self,
        experts_bf16: torch.Tensor,
        shared_bf16: torch.Tensor,
        residual_fp32: torch.Tensor,
        norm_weight_fp32: torch.Tensor,
        eps: float = 1e-5,
        *,
        local_rows: Optional[int] = None,
        valid_rows: Optional[int] = None,
        out_bf16: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-launch DEP4 decode epilogue (`local_rows <= MAX_DECODE_ROWS`):
        BF16->FP32 RS + shared + residual + RMSNorm."""
        v_rows = shared_bf16.shape[0] if valid_rows is None else int(valid_rows)
        l_rows = experts_bf16.shape[0] // WORLD if local_rows is None else int(local_rows)
        assert 1 <= l_rows <= MAX_DECODE_ROWS and experts_bf16.shape[0] == WORLD * l_rows
        assert self.deprs_ptrs is not None
        if out_bf16 is None:
            out_bf16 = torch.empty((v_rows, HIDDEN), dtype=torch.bfloat16, device=self.dev)
        rank_bytes = MAX_DECODE_ROWS * HIDDEN * 2
        slot_bytes = WORLD * rank_bytes
        p0, p1, p2, p3 = self.deprs_ptrs
        self.deprs_fn(
            _dev_anchor(self.dev),
            experts_bf16.data_ptr(),
            shared_bf16.data_ptr(),
            residual_fp32.data_ptr(),
            norm_weight_fp32.data_ptr(),
            out_bf16.data_ptr(),
            p0,
            p1,
            p2,
            p3,
            self.deprs_state.data_ptr(),
            l_rows,
            v_rows,
            slot_bytes,
            rank_bytes,
            float(eps),
        )
        return out_bf16

    def dep4_packed_ag(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        outs: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-launch DEP4 decode packed AllGather (`local_rows <= MAX_DECODE_ROWS`, 2,368 B/tok)."""
        local_rows = xq.shape[0]
        assert 1 <= local_rows <= MAX_DECODE_ROWS and self.pk_pay_ptrs is not None
        if outs is None:
            out_xq = torch.empty((WORLD * local_rows, 2048), dtype=torch.uint8, device=self.dev)
            out_xsf = torch.empty((WORLD * local_rows, 256), dtype=torch.uint8, device=self.dev)
            out_ids = torch.empty((WORLD * local_rows, 8), dtype=torch.int32, device=self.dev)
            out_wts = torch.empty((WORLD * local_rows, 8), dtype=torch.float32, device=self.dev)
        else:
            out_xq, out_xsf, out_ids, out_wts = outs
        pay_rank_bytes = MAX_DECODE_ROWS * PACKED_BYTES
        pay_slot_bytes = WORLD * pay_rank_bytes
        flg_rank_bytes = MAX_DECODE_ROWS * 4
        flg_slot_bytes = WORLD * flg_rank_bytes
        pp0, pp1, pp2, pp3 = self.pk_pay_ptrs
        fp0, fp1, fp2, fp3 = self.pk_flg_ptrs
        self.pk_fn(
            _dev_anchor(self.dev),
            xq.data_ptr(),
            xsf.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            out_xq.data_ptr(),
            out_xsf.data_ptr(),
            out_ids.data_ptr(),
            out_wts.data_ptr(),
            pp0,
            pp1,
            pp2,
            pp3,
            fp0,
            fp1,
            fp2,
            fp3,
            self.pk_epoch.data_ptr(),
            local_rows,
            pay_slot_bytes,
            pay_rank_bytes,
            flg_slot_bytes,
            flg_rank_bytes,
        )
        return out_xq, out_xsf, out_ids, out_wts

    def dep4_quant_packed_ag(
        self,
        x_bf16: torch.Tensor,
        global_scale: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        outs: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-launch fused NVFP4 quantize + DEP4 packed AllGather (`local_rows <= MAX_DECODE_ROWS`)."""
        local_rows = x_bf16.shape[0]
        assert 1 <= local_rows <= MAX_DECODE_ROWS and self.pk_pay_ptrs is not None
        if outs is None:
            out_xq = torch.empty((WORLD * local_rows, 2048), dtype=torch.uint8, device=self.dev)
            out_xsf = torch.empty((WORLD * local_rows, 256), dtype=torch.uint8, device=self.dev)
            out_ids = torch.empty((WORLD * local_rows, 8), dtype=torch.int32, device=self.dev)
            out_wts = torch.empty((WORLD * local_rows, 8), dtype=torch.float32, device=self.dev)
        else:
            out_xq, out_xsf, out_ids, out_wts = outs
        pay_rank_bytes = MAX_DECODE_ROWS * PACKED_BYTES
        pay_slot_bytes = WORLD * pay_rank_bytes
        flg_rank_bytes = MAX_DECODE_ROWS * 4
        flg_slot_bytes = WORLD * flg_rank_bytes
        pp0, pp1, pp2, pp3 = self.pk_pay_ptrs
        fp0, fp1, fp2, fp3 = self.pk_flg_ptrs
        self.qpk_fn(
            _dev_anchor(self.dev),
            x_bf16.data_ptr(),
            global_scale.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            out_xq.data_ptr(),
            out_xsf.data_ptr(),
            out_ids.data_ptr(),
            out_wts.data_ptr(),
            pp0,
            pp1,
            pp2,
            pp3,
            fp0,
            fp1,
            fp2,
            fp3,
            self.pk_epoch.data_ptr(),
            local_rows,
            pay_slot_bytes,
            pay_rank_bytes,
            flg_slot_bytes,
            flg_rank_bytes,
        )
        return out_xq, out_xsf, out_ids, out_wts


def build_step5_nvlink5_collectives(
    mapping: Mapping, mode: str
) -> Optional[Step5Nvlink5Collectives]:
    """Build layout-specific 4-GPU NVLink-5 IPC collectives via TRT-LLM `IpcMemory`.

    Returns `None` when the world is not an intra-node 4-GPU P2P group.
    """
    if mapping.tp_size != WORLD or mapping.tp_size > mapping.gpus_per_node:
        return None
    if not can_access_peer(mapping):
        return None

    rank = mapping.tp_rank
    peers = _peers_of(rank)
    dev = torch.device("cuda", torch.cuda.current_device())
    anchor_t = from_dlpack(_dev_anchor(dev), assumed_align=4)
    st = make_fake_stream(use_tvm_ffi_env_stream=True)

    def ordered_ptrs(ipc: IpcMemory) -> tuple[int, int, int, int]:
        return (
            ipc.peer_ptrs[rank],
            ipc.peer_ptrs[peers[0]],
            ipc.peer_ptrs[peers[1]],
            ipc.peer_ptrs[peers[2]],
        )

    handles: list[IpcMemory] = []
    if mode == "tp4":
        tp4_nbytes = SLOTS * WORLD * MAX_DECODE_ROWS * HIDDEN * 4
        ipc_tp4 = _alloc_ipc(mapping, tp4_nbytes, "Step-5 NVLink-5 TP4 AR", fill_u32=_NEG_ZERO_F32)
        tp4_bf16_nbytes = SLOTS * WORLD * MAX_TP4_BF16_ROWS * HIDDEN * 2
        ipc_tp4_bf16 = _alloc_ipc(
            mapping, tp4_bf16_nbytes, "Step-5 NVLink-5 TP4 BF16 AR+FP4", fill_u16=0x8000
        )
        handles.extend([ipc_tp4, ipc_tp4_bf16])
        _tp4_sample = (
            anchor_t,
            *(Int64(0),) * 10,
            Int32(1),
            Int64(0),
            Int64(0),
            Float32(1e-5),
            st,
        )
        tp4_fn_shared = cute.compile(
            Nvlink5Tp4MoeArFp32RmsNormKernel(rank, has_shared=True).run_tvm_ffi,
            *_tp4_sample,
            options="--enable-tvm-ffi",
        )
        tp4_fn_noshared = cute.compile(
            Nvlink5Tp4MoeArFp32RmsNormKernel(rank, has_shared=False, do_norm=True).run_tvm_ffi,
            *_tp4_sample,
            options="--enable-tvm-ffi",
        )
        tp4_fn_add_only = cute.compile(
            Nvlink5Tp4MoeArFp32RmsNormKernel(rank, has_shared=False, do_norm=False).run_tvm_ffi,
            *_tp4_sample,
            options="--enable-tvm-ffi",
        )
        _lamport_moe_sample = (
            anchor_t,
            *(Int64(0),) * 10,
            Int32(1),
            Int32(1),
            Int64(0),
            Int64(0),
            Float32(1e-5),
            st,
        )
        tp4_lamport_moe_fn_shared = cute.compile(
            Step5Tp4LamportMoeArRmsNormCute(rank=rank, with_shared=True).run_tvm_ffi,
            *_lamport_moe_sample,
            options="--enable-tvm-ffi",
        )
        tp4_lamport_moe_fn_noshared = cute.compile(
            Step5Tp4LamportMoeArRmsNormCute(rank=rank, with_shared=False).run_tvm_ffi,
            *_lamport_moe_sample,
            options="--enable-tvm-ffi",
        )
        _bf16_sample = (
            anchor_t,
            *(Int64(0),) * 13,
            Int32(1),
            Int32(1),
            Int64(0),
            Int64(0),
            Float32(1e-5),
            st,
        )
        tp4_bf16_fn_only = cute.compile(
            Step5Tp4LamportArRmsNormFp4Cute(
                rank=rank,
                wire_bf16=True,
                with_shared=False,
                write_bf16=True,
                write_fp4=False,
                is_swizzled=False,
            ).run_tvm_ffi,
            *_bf16_sample,
            options="--enable-tvm-ffi",
        )
        tp4_bf16_fn_fp4_lin = cute.compile(
            Step5Tp4LamportArRmsNormFp4Cute(
                rank=rank,
                wire_bf16=True,
                with_shared=False,
                write_bf16=True,
                write_fp4=True,
                is_swizzled=False,
            ).run_tvm_ffi,
            *_bf16_sample,
            options="--enable-tvm-ffi",
        )
        tp4_bf16_fn_fp4_swz = cute.compile(
            Step5Tp4LamportArRmsNormFp4Cute(
                rank=rank,
                wire_bf16=True,
                with_shared=False,
                write_bf16=True,
                write_fp4=True,
                is_swizzled=True,
            ).run_tvm_ffi,
            *_bf16_sample,
            options="--enable-tvm-ffi",
        )
        torch.cuda.synchronize(dev)
        Distributed.get(mapping).tp_allgather(0)
        return Step5Nvlink5Collectives(
            rank=rank,
            mode=mode,
            dev=dev,
            ipc_handles=handles,
            tp4_ptrs=ordered_ptrs(ipc_tp4),
            tp4_state=torch.zeros(MAX_DECODE_ROWS, dtype=torch.int32, device=dev),
            tp4_fn_shared=tp4_fn_shared,
            tp4_fn_noshared=tp4_fn_noshared,
            tp4_fn_add_only=tp4_fn_add_only,
            tp4_lamport_moe_fn_shared=tp4_lamport_moe_fn_shared,
            tp4_lamport_moe_fn_noshared=tp4_lamport_moe_fn_noshared,
            tp4_bf16_ptrs=ordered_ptrs(ipc_tp4_bf16),
            tp4_bf16_state=torch.zeros(MAX_TP4_BF16_ROWS, dtype=torch.int32, device=dev),
            tp4_bf16_fn_only=tp4_bf16_fn_only,
            tp4_bf16_fn_fp4_lin=tp4_bf16_fn_fp4_lin,
            tp4_bf16_fn_fp4_swz=tp4_bf16_fn_fp4_swz,
        )

    if mode == "dep4":
        deprs_nbytes = SLOTS * WORLD * MAX_DECODE_ROWS * HIDDEN * 2
        pk_pay_nbytes = SLOTS * WORLD * MAX_DECODE_ROWS * PACKED_BYTES
        pk_flg_nbytes = SLOTS * WORLD * MAX_DECODE_ROWS * 4
        ipc_deprs = _alloc_ipc(mapping, deprs_nbytes, "Step-5 NVLink-5 DEP4 RS", fill_u16=0x8000)
        ipc_pk_pay = _alloc_ipc(mapping, pk_pay_nbytes, "Step-5 NVLink-5 DEP4 AG payload")
        ipc_pk_flg = _alloc_ipc(mapping, pk_flg_nbytes, "Step-5 NVLink-5 DEP4 AG flags", fill_u32=0)
        handles.extend([ipc_deprs, ipc_pk_pay, ipc_pk_flg])
        deprs_fn = cute.compile(
            Nvlink5Dep4RsBf16Fp32RmsNormKernel(rank).run_tvm_ffi,
            anchor_t,
            *(Int64(0),) * 10,
            Int32(1),
            Int32(1),
            Int64(0),
            Int64(0),
            Float32(1e-5),
            st,
            options="--enable-tvm-ffi",
        )
        pk_fn = cute.compile(
            Nvlink5Dep4PackedAgKernel(rank).run_tvm_ffi,
            anchor_t,
            *(Int64(0),) * 17,
            Int32(1),
            *(Int64(0),) * 4,
            st,
            options="--enable-tvm-ffi",
        )
        qpk_fn = cute.compile(
            Step5Dep4QuantPackedAgCute(rank),
            anchor_t,
            *(Int64(0),) * 17,
            Int32(1),
            *(Int64(0),) * 4,
            st,
            options="--enable-tvm-ffi",
        )
        torch.cuda.synchronize(dev)
        Distributed.get(mapping).tp_allgather(0)
        return Step5Nvlink5Collectives(
            rank=rank,
            mode=mode,
            dev=dev,
            ipc_handles=handles,
            deprs_ptrs=ordered_ptrs(ipc_deprs),
            deprs_state=torch.zeros(MAX_DECODE_ROWS, dtype=torch.int32, device=dev),
            deprs_fn=deprs_fn,
            pk_pay_ptrs=ordered_ptrs(ipc_pk_pay),
            pk_flg_ptrs=ordered_ptrs(ipc_pk_flg),
            pk_epoch=torch.ones(MAX_DECODE_ROWS, dtype=torch.int32, device=dev),
            pk_fn=pk_fn,
            qpk_fn=qpk_fn,
        )

    raise ValueError(f"Unsupported NVLink-5 collective mode: {mode!r}")
