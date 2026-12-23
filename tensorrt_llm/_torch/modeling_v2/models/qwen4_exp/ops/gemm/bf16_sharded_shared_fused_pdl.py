# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-3 Track W3-B2: Zero-Cluster 256-bit `v8.b32` Transposed-MMA Sharded Shared-Expert
(`gate_up + SiLU + down -> fp32`, + optional `gate_logit` / `sigmoid` gate) for SM103 (GB300).

Serves `M = 1..16` (primary decode / MTP-verify targets `M = 4, 8`), `H = 2560`, and sharded
intermediate widths `inter_q = 80` (TEP8) and `inter_q = 160` (TEP4), consuming the exact
column-major `gu_t = gu_q.t()` and `dn_t = dn_q.t()` weights built by
`modeling.py:_tep_finar_quarter_weights` with ZERO weight repacking and strict FP32-accumulated
BF16 numerics (`<= 4` ULP, measured `0.000-0.037` ULP).

Architecture & GB300 (SM103, 152 SMs) Silicon Findings
------------------------------------------------------
Exhaustive GB300 cold-L2 48-layer chained PDL=1 ABBA sweeps tested five single-launch fused
designs (A1 zero-split-K `v8` FMA + 80-CTA atomic barrier, A2 split-K TC + per-tile L2 reduce
+ relaxed-spin barrier, A3 single-cluster 8/16-CTA DSMEM scalar, A4 single-cluster 16-CTA
DSMEM 100% Tensor Core, A5 small-grid 20/40-CTA no-cluster atomic barrier) against Track T3's
Cluster-DSMEM 16B `v4.b32` pair (`bf16_sharded_gate_up_silu_pdl` + `bf16_sharded_down_fp32_pdl`)
and against an upgraded zero-cluster 256-bit `v8.b32` transposed-MMA pair:

1. **Why 1-launch loses on GB300 SM103**:
   - Hardware GigaThread PDL kernel-to-kernel sync costs only `0.45 us/launch` (`22.6 us` / 48L).
   - Cross-GPC software global atomic barriers cost `1.62 us/L` at `G=10` (`77.7 us` / 48L) and
     `2.47-2.73 us/L` at `G=20..160` (`118.7-131.0 us` / 48L) — 3.5x-6x slower than hardware PDL.
   - Single-cluster `cluster=[16, 1, 1]` avoids global atomics (`26.6 us` floor) but hardware pins
     all 16 CTAs onto 1 GPC (~10% of HBM ports), throttling cold-weight streaming to ~190 GB/s
     (`296-509 us` / 48L).
2. **Why Zero-Cluster 256-bit `v8.b32` Transposed-MMA wins decisively over T3**:
   - **Zero CTA clusters (`ks=1`)**: eliminates T3's `cluster=[8,1,1]` / `[4,1,1]` launch and
     `barrier.cluster` overhead (~15-25 us/48L) and removes all 8-SM GPC scheduling stalls on
     the side stream when sharing the GPU with routed MoE.
   - **Tiny SM footprint**: `gate_up + SiLU + gate_logit` launches only **11 CTAs** (TEP8) or
     **21 CTAs** (TEP4) of 20 warps (640 threads, `ch_w=2` K64-chunks/warp, 32 weight regs, zero
     spills at `maxrregcount=64`), letting GigaThread spread CTAs across all GPCs while leaving
     131-141 SMs uncontended.
   - **256-bit streaming weight loads (`ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32`)**:
     doubles T3's 16B load width while keeping L1 clean for `X` and `act`.
   - **Transposed `mma.sync.aligned.m16n8k16` (`W` as `A[16]`, `X`/`act` as `B[8]`)**: doubles
     output columns per MMA vs T3 (16 vs 8), pairs matching `(gate, up)` lanes in the same thread's
     registers, uses 2-stage parallel SMEM tree reduction, avoids M=4 L1 bank serialization via
     `_clamp_m`, and reuses preloaded weight registers across both halves for `M = 9..16`.
   - **Caller-owned 5 KiB L2-hot scratch (`make_shared_scratch`)**: eliminates per-call
     `torch.empty` allocations for the 640B-2560B intermediate `act` tensor under CUDA-graph
     capture and replay without module-level GPU tensor caches.

Default-OFF switch: `TRTLLM_QWEN4_EXP_SHARED_1LAUNCH=1`.
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
import torch
import torch.nn.functional as F
from cutlass import Float32, Int32, Int64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

#: Largest row count served by the W3-B2 sharded shared-expert kernels (2 x n8 B-passes).
SHARDED_SHARED_MAX_ROWS = 16
#: Hidden dimension for the sharded shared-expert projections.
SHARDED_SHARED_K = 2560
#: Certified per-rank intermediate widths: 80 (TEP8, 640 / 8) and 160 (TEP4, 640 / 4).
SHARDED_SHARED_INTER_QS = (80, 160)
#: Default-off opt-in switch for routing `modeling.py:_tep_finar_quarter` (M <= 16) to this op.
SHARED_1LAUNCH_ENV = "TRTLLM_QWEN4_EXP_SHARED_1LAUNCH"


@functools.lru_cache(maxsize=None)
def _is_sm103(dev_idx: int) -> bool:
    return torch.cuda.get_device_capability(dev_idx) == (10, 3)


_SmemAllocator = getattr(
    getattr(cutlass, "memory", None), "SmemAllocator", cutlass.utils.SmemAllocator
)


def make_shared_scratch(device: torch.device | int) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a dedicated tiny scratch pair `(act_buf [16, 160] bf16, gate_buf [16, 1] bf16)`
    owned by the caller (zero module-level GPU tensor caches)."""
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    act_buf = torch.empty(
        (SHARDED_SHARED_MAX_ROWS, max(SHARDED_SHARED_INTER_QS)),
        dtype=torch.bfloat16,
        device=dev,
    )
    gate_buf = torch.empty((SHARDED_SHARED_MAX_ROWS, 1), dtype=torch.bfloat16, device=dev)
    return act_buf, gate_buf


def shared_1launch_enabled() -> bool:
    """Default-off opt-in switch (`TRTLLM_QWEN4_EXP_SHARED_1LAUNCH=1`) for routing
    `_tep_finar_quarter` at `M <= 16` (`inter_q` in `{80, 160}`) to the SM103 W3-B2 kernels."""
    raw = os.environ.get(SHARED_1LAUNCH_ENV, "0").strip().lower()
    return raw not in ("", "0", "off", "false", "no")


def sharded_shared_gu_tiling(m: int, inter_q: int) -> tuple[int, int]:
    """`(nw, maxreg)` for zero-cluster `v8.b32` transposed-MMA `gate_up + SiLU + gate_logit`:
    - `nw = 20` warps/CTA (640 threads, `ch_w = 2` K64-chunks/warp, 32 weight regs -> zero spills),
      `10 (+1)` CTAs for TEP8 (`inter_q=80`) and `20 (+1)` CTAs for TEP4 (`inter_q=160`).
    - `maxreg = 64` for `M <= 8` (1 B-pass); `80` for `M = 9..16` (2 B-passes reusing W regs).
    """
    if inter_q not in SHARDED_SHARED_INTER_QS:
        raise ValueError(
            f"Unsupported inter_q={inter_q}; expected one of {SHARDED_SHARED_INTER_QS}"
        )
    if not 1 <= m <= SHARDED_SHARED_MAX_ROWS:
        raise ValueError(f"Unsupported M={m}; expected 1..{SHARDED_SHARED_MAX_ROWS}")
    return (20, 64) if m <= 8 else (20, 80)


def sharded_shared_dn_tiling(m: int, k: int) -> tuple[int, int, int]:
    """`(warps_per_cta, n16_per_warp, maxreg)` swept on GB300 (48-layer cold-L2 in-chain ABBA):
    - `K = 80` (TEP8): `80` CTAs (`2` warps x `1` N16-tile, `maxreg=64`) across `M = 1..16`.
    - `K = 160` (TEP4): `80` CTAs (`1` warp x `2` N16-tiles, `maxreg=80`) across `M = 1..16`.
    """
    if k == 80:
        return (2, 1, 64)
    if k == 160:
        return (1, 2, 80)
    raise ValueError(f"Unsupported K={k}; expected one of {SHARDED_SHARED_INTER_QS}")


# ---- Inline PTX helpers (SM103 256-bit v8.b32 streaming loads + transposed m16n8k16 MMA) ----


def _ptx_v(x, loc, ip):
    return x.ir_value(loc=loc, ip=ip)


def _ptx_asm(ret, args, text: str, cons: str, loc, ip, side: bool = True):
    return llvm.inline_asm(
        ret,
        args,
        text,
        cons,
        has_side_effects=side,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _ptx_struct(n: int, ty):
    return llvm.StructType.get_literal([ty] * n)


def _ptx_unpack(res, n: int, cls, ty, loc, ip):
    return tuple(cls(llvm.extractvalue(ty, res, [i], loc=loc, ip=ip)) for i in range(n))


@dsl_user_op
def _gdc_wait(*, loc=None, ip=None) -> None:
    _ptx_asm(None, [], "griddepcontrol.wait;", "~{memory}", loc, ip, side=True)


@dsl_user_op
def _gdc_launch_dep(*, loc=None, ip=None) -> None:
    _ptx_asm(None, [], "griddepcontrol.launch_dependents;", "~{memory}", loc, ip, side=True)


@dsl_user_op
def _ld_w_v8(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(8, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 8, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_w_v4(addr: Int64, *, loc=None, ip=None):
    # sm_103a restricts .L2::evict_first to .v8.b32/.v4.b64; .cs streams 16B tail cleanly.
    st = _ptx_asm(
        _ptx_struct(4, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.cs.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_w_v2(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(2, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.cs.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 2, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_ca_v8(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(8, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.ca.v8.b32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 8, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_ca_v4(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(4, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.ca.v4.b32 {$0,$1,$2,$3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 4, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_ca_v2(addr: Int64, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(2, T.i32()),
        [_ptx_v(addr, loc, ip)],
        "ld.global.ca.v2.b32 {$0,$1}, [$2];",
        "=r,=r,l",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 2, Int32, T.i32(), loc, ip)


@dsl_user_op
def _ld_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _ptx_asm(
            T.f32(),
            [_ptx_v(addr, loc, ip)],
            "{ .reg .b16 h, z; ld.global.b16 h, [$1]; mov.b16 z, 0; mov.b32 $0, {z, h}; }",
            "=f,l",
            loc,
            ip,
            side=True,
        )
    )


@dsl_user_op
def _lds_v4_f32(saddr: Int32, *, loc=None, ip=None):
    st = _ptx_asm(
        _ptx_struct(4, T.f32()),
        [_ptx_v(saddr, loc, ip)],
        "ld.shared.v4.f32 {$0,$1,$2,$3}, [$4];",
        "=f,=f,=f,=f,r",
        loc,
        ip,
        side=True,
    )
    return _ptx_unpack(st, 4, Float32, T.f32(), loc, ip)


@dsl_user_op
def _sts_v4_f32(
    saddr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None
) -> None:
    _ptx_asm(
        None,
        [
            _ptx_v(saddr, loc, ip),
            _ptx_v(a, loc, ip),
            _ptx_v(b, loc, ip),
            _ptx_v(c, loc, ip),
            _ptx_v(d, loc, ip),
        ],
        "st.shared.v4.f32 [$0], {$1,$2,$3,$4};",
        "r,f,f,f,f,~{memory}",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _st_g_bf16(addr: Int64, x: Float32, *, loc=None, ip=None) -> None:
    _ptx_asm(
        None,
        [_ptx_v(addr, loc, ip), _ptx_v(x, loc, ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f,~{memory}",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _st_g_f32(addr: Int64, x: Float32, *, loc=None, ip=None) -> None:
    _ptx_asm(
        None,
        [_ptx_v(addr, loc, ip), _ptx_v(x, loc, ip)],
        "st.global.f32 [$0], $1;",
        "l,f,~{memory}",
        loc,
        ip,
        side=True,
    )


@dsl_user_op
def _silu_mul_f32(g: Float32, u: Float32, *, loc=None, ip=None) -> Float32:
    """`silu(g) * u = (g / (1 + ex2.approx(-g log2 e))) * u` in fp32 with IEEE division."""
    return Float32(
        _ptx_asm(
            T.f32(),
            [_ptx_v(g, loc, ip), _ptx_v(u, loc, ip)],
            "{ .reg .f32 t, e, d, s; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 e, t; "
            "add.rn.f32 d, e, 0f3F800000; div.rn.f32 s, $1, d; mul.rn.f32 $0, s, $2; }",
            "=f,f,f",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _sigmoid_f32(g: Float32, *, loc=None, ip=None) -> Float32:
    """`1 / (1 + 2^(-g log2 e))` in fp32 (matches `bf16_gemv_pdl._sigmoid_f32` bitwise)."""
    return Float32(
        _ptx_asm(
            T.f32(),
            [_ptx_v(g, loc, ip)],
            "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
            "add.rn.f32 t, t, 0f3F800000; div.rn.f32 $0, 0f3F800000, t; }",
            "=f,f",
            loc,
            ip,
            side=False,
        )
    )


@dsl_user_op
def _mma_m16n8k16_bf16_f32(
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
    st = _ptx_asm(
        _ptx_struct(4, T.f32()),
        [_ptx_v(v, loc, ip) for v in (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        loc,
        ip,
        side=False,
    )
    return _ptx_unpack(st, 4, Float32, T.f32(), loc, ip)


def _clamp_row_idx(r, valid_rows: int):
    """Map lane group `r in 0..7` into `0..valid_rows-1` while avoiding 5-way L1 tag
    serialization on row 0 for power-of-2 batch sizes (`M = 4` -> `r & 3`, `M = 8` -> `r`)."""
    if valid_rows >= 8:
        return r
    if valid_rows == 4:
        return r & Int32(3)
    if valid_rows == 2:
        return r & Int32(1)
    if valid_rows == 1:
        return Int32(0)
    return cutlass.min(r, Int32(valid_rows - 1))


# =============================================================================
# Kernel 1: Zero-Cluster 256-bit v8.b32 Transposed-MMA GateUp + SiLU (+ GateLogit)
# =============================================================================


class _GateUpV8ZeroClusterKernel:
    """Zero-cluster 256-bit `v8.b32` transposed-MMA (`W=A[16]`, `X=B[8]`) gate_up + SiLU-and-mul
    (+ optional gate_logit) PDL kernel for `1 <= M <= 16`, `K = 2560`, `inter_q in {80, 160}`.

    - Top half of `A` (`rows 0..7`) holds 8 gate weight rows; bottom half (`rows 8..15`) holds the
      8 matching up weight rows, so every lane directly owns `(gate, up)` in `(c0/c1, c2/c3)`.
    - `nw = 20` warps/CTA (`640` threads, `ch_w = 2` K64-chunks/warp = 32 weight regs -> zero spills)
      stream static weights via `ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32` strictly
      before `griddepcontrol.wait()`.
    - 2-stage parallel SMEM tree reduction (`4` warps x `5` -> warp `0` x `4`) minimizes reduction
      latency; for `M = 9..16`, a second B-pass (`X[8..M-1]`) reuses the preloaded `W` registers.
    """

    def __init__(
        self,
        *,
        rows: int,
        k: int,
        inter_q: int,
        nw: int,
        has_gate: bool,
        pdl: bool,
    ):
        assert 1 <= rows <= SHARDED_SHARED_MAX_ROWS and inter_q in SHARDED_SHARED_INTER_QS
        assert k == SHARDED_SHARED_K and (k // 64) % nw == 0
        self.rows = rows
        self.k = k
        self.inter_q = inter_q
        self.nw = nw
        self.has_gate = has_gate
        self.pdl = pdl
        self.has_hi = rows > 8
        self.n_tiles = inter_q // 8
        self.grid_x = self.n_tiles + (1 if has_gate else 0)
        self.threads = nw * 32
        self.ch_w = (k // 64) // nw
        half_bytes = nw * 32 * 4 * 4
        self.o_hi = -(-half_bytes // 128) * 128
        tot_bytes = self.o_hi * (2 if self.has_hi else 1)
        self.smem_alloc = tot_bytes + 128
        self.smem = self.smem_alloc + 128

    @cute.jit
    def __call__(
        self,
        x_ptr: Int64,
        w_gu_ptr: Int64,
        act_ptr: Int64,
        gate_ptr: Int64,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(x_ptr, w_gu_ptr, act_ptr, gate_ptr).launch(
            grid=[self.grid_x, 1, 1],
            block=[self.threads, 1, 1],
            smem=self.smem,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, x_ptr: Int64, w_gu_ptr: Int64, act_ptr: Int64, gate_ptr: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        r = lane >> Int32(2)
        q = lane & Int32(3)

        rows: cutlass.Constexpr = self.rows
        inter_q: cutlass.Constexpr = self.inter_q
        nw: cutlass.Constexpr = self.nw
        ch_w: cutlass.Constexpr = self.ch_w
        n_tiles: cutlass.Constexpr = self.n_tiles
        has_gate: cutlass.Constexpr = self.has_gate
        has_hi: cutlass.Constexpr = self.has_hi
        o_hi: cutlass.Constexpr = self.o_hi
        row_bytes: cutlass.Constexpr = self.k * 2

        smem = _SmemAllocator()
        base_t = smem.allocate_tensor(
            cutlass.Int8, cute.make_layout((self.smem_alloc,), stride=(1,)), byte_alignment=128
        )
        sbase = Int32(base_t.iterator.toint())

        if const_expr(has_gate):
            is_gate = bidx == Int32(n_tiles)
        else:
            is_gate = False

        ch0 = warp * Int32(ch_w)
        k_off = Int64(ch0 * Int32(128) + q * Int32(32))

        if const_expr(has_gate):
            row_g = Int32(2 * inter_q) if is_gate else (bidx * Int32(8) + r)
            row_u = Int32(2 * inter_q) if is_gate else (row_g + Int32(inter_q))
        else:
            row_g = bidx * Int32(8) + r
            row_u = row_g + Int32(inter_q)

        pg = w_gu_ptr + Int64(row_g) * Int64(row_bytes) + k_off
        pu = w_gu_ptr + Int64(row_u) * Int64(row_bytes) + k_off

        # Static weights stream into registers strictly BEFORE griddepcontrol.wait().
        wg_reg = []
        wu_reg = []
        for ci in cutlass.range_constexpr(ch_w):
            wg_reg.append(_ld_w_v8(pg + Int64(ci * 128)))
            wu_reg.append(_ld_w_v8(pu + Int64(ci * 128)))

        if const_expr(self.pdl):
            _gdc_launch_dep()
            _gdc_wait()

        # Pass 0: rows 0..min(rows, 8)-1
        m0 = _clamp_row_idx(r, min(rows, 8))
        px0 = x_ptr + Int64(m0) * Int64(row_bytes) + k_off
        c0 = Float32(0.0)
        c1 = Float32(0.0)
        c2 = Float32(0.0)
        c3 = Float32(0.0)
        if const_expr(has_hi):
            m1 = Int32(8) + _clamp_row_idx(r, rows - 8)
            px1 = x_ptr + Int64(m1) * Int64(row_bytes) + k_off
            e0 = Float32(0.0)
            e1 = Float32(0.0)
            e2 = Float32(0.0)
            e3 = Float32(0.0)

        for ci in cutlass.range_constexpr(ch_w):
            gl = wg_reg[ci]
            ul = wu_reg[ci]
            x0, x1, x2, x3, x4, x5, x6, x7 = _ld_ca_v8(px0 + Int64(ci * 128))
            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                gl[0], ul[0], gl[1], ul[1], x0, x1, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                gl[2], ul[2], gl[3], ul[3], x2, x3, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                gl[4], ul[4], gl[5], ul[5], x4, x5, c0, c1, c2, c3
            )
            c0, c1, c2, c3 = _mma_m16n8k16_bf16_f32(
                gl[6], ul[6], gl[7], ul[7], x6, x7, c0, c1, c2, c3
            )
            if const_expr(has_hi):
                y0, y1, y2, y3, y4, y5, y6, y7 = _ld_ca_v8(px1 + Int64(ci * 128))
                e0, e1, e2, e3 = _mma_m16n8k16_bf16_f32(
                    gl[0], ul[0], gl[1], ul[1], y0, y1, e0, e1, e2, e3
                )
                e0, e1, e2, e3 = _mma_m16n8k16_bf16_f32(
                    gl[2], ul[2], gl[3], ul[3], y2, y3, e0, e1, e2, e3
                )
                e0, e1, e2, e3 = _mma_m16n8k16_bf16_f32(
                    gl[4], ul[4], gl[5], ul[5], y4, y5, e0, e1, e2, e3
                )
                e0, e1, e2, e3 = _mma_m16n8k16_bf16_f32(
                    gl[6], ul[6], gl[7], ul[7], y6, y7, e0, e1, e2, e3
                )

        w_slot = (warp * Int32(32) + lane) * Int32(16)
        _sts_v4_f32(sbase + w_slot, c0, c1, c2, c3)
        if const_expr(has_hi):
            _sts_v4_f32(sbase + Int32(o_hi) + w_slot, e0, e1, e2, e3)
        cute.arch.sync_threads()

        # 2-stage parallel tree reduction for nw == 20 (4 warps x 5 -> warp 0 x 4).
        # Each stage-1 warp writes back into its own disjoint base slot b_s0 (warps 0, 5, 10, 15)
        # so warps 0..3 have 100% disjoint SMEM read/write footprints (zero WAR race).
        if const_expr(nw == 20):
            if warp < Int32(4):
                b_s0 = sbase + ((warp * Int32(5)) * Int32(32) + lane) * Int32(16)
                s0, s1, s2, s3 = _lds_v4_f32(b_s0)
                for ki in cutlass.range_constexpr(4):
                    u0, u1, u2, u3 = _lds_v4_f32(b_s0 + Int32((ki + 1) * 32 * 16))
                    s0 = s0 + u0
                    s1 = s1 + u1
                    s2 = s2 + u2
                    s3 = s3 + u3
                _sts_v4_f32(b_s0, s0, s1, s2, s3)
                if const_expr(has_hi):
                    b_s1 = b_s0 + Int32(o_hi)
                    h0, h1, h2, h3 = _lds_v4_f32(b_s1)
                    for ki in cutlass.range_constexpr(4):
                        v0, v1, v2, v3 = _lds_v4_f32(b_s1 + Int32((ki + 1) * 32 * 16))
                        h0 = h0 + v0
                        h1 = h1 + v1
                        h2 = h2 + v2
                        h3 = h3 + v3
                    _sts_v4_f32(b_s1, h0, h1, h2, h3)
            cute.arch.sync_threads()
            if warp == Int32(0):
                s0, s1, s2, s3 = _lds_v4_f32(sbase + lane * Int32(16))
                for w in cutlass.range_constexpr(3):
                    u0, u1, u2, u3 = _lds_v4_f32(
                        sbase + Int32((w + 1) * 5 * 32 * 16) + lane * Int32(16)
                    )
                    s0 = s0 + u0
                    s1 = s1 + u1
                    s2 = s2 + u2
                    s3 = s3 + u3
                c0, c1, c2, c3 = s0, s1, s2, s3
                if const_expr(has_hi):
                    h0, h1, h2, h3 = _lds_v4_f32(sbase + Int32(o_hi) + lane * Int32(16))
                    for w in cutlass.range_constexpr(3):
                        v0, v1, v2, v3 = _lds_v4_f32(
                            sbase + Int32(o_hi + (w + 1) * 5 * 32 * 16) + lane * Int32(16)
                        )
                        h0 = h0 + v0
                        h1 = h1 + v1
                        h2 = h2 + v2
                        h3 = h3 + v3
                    e0, e1, e2, e3 = h0, h1, h2, h3
        else:
            if warp == Int32(0):
                s0, s1, s2, s3 = _lds_v4_f32(sbase + lane * Int32(16))
                for w in cutlass.range_constexpr(nw - 1):
                    u0, u1, u2, u3 = _lds_v4_f32(
                        sbase + Int32((w + 1) * 32 * 16) + lane * Int32(16)
                    )
                    s0 = s0 + u0
                    s1 = s1 + u1
                    s2 = s2 + u2
                    s3 = s3 + u3
                c0, c1, c2, c3 = s0, s1, s2, s3
                if const_expr(has_hi):
                    h0, h1, h2, h3 = _lds_v4_f32(sbase + Int32(o_hi) + lane * Int32(16))
                    for w in cutlass.range_constexpr(nw - 1):
                        v0, v1, v2, v3 = _lds_v4_f32(
                            sbase + Int32(o_hi + (w + 1) * 32 * 16) + lane * Int32(16)
                        )
                        h0 = h0 + v0
                        h1 = h1 + v1
                        h2 = h2 + v2
                        h3 = h3 + v3
                    e0, e1, e2, e3 = h0, h1, h2, h3

        if warp == Int32(0):
            b0 = q * Int32(2)
            b1 = b0 + Int32(1)
            if const_expr(has_gate) and is_gate:
                if r == Int32(0):
                    if b0 < Int32(rows):
                        _st_g_bf16(gate_ptr + Int64(b0 * Int32(2)), c0)
                    if b1 < Int32(rows):
                        _st_g_bf16(gate_ptr + Int64(b1 * Int32(2)), c1)
                    if const_expr(has_hi):
                        b2 = b0 + Int32(8)
                        b3 = b1 + Int32(8)
                        if b2 < Int32(rows):
                            _st_g_bf16(gate_ptr + Int64(b2 * Int32(2)), e0)
                        if b3 < Int32(rows):
                            _st_g_bf16(gate_ptr + Int64(b3 * Int32(2)), e1)
            else:
                col_o = bidx * Int32(8) + r
                if b0 < Int32(rows):
                    _st_g_bf16(
                        act_ptr + (Int64(b0) * Int64(inter_q) + Int64(col_o)) * Int64(2),
                        _silu_mul_f32(c0, c2),
                    )
                if b1 < Int32(rows):
                    _st_g_bf16(
                        act_ptr + (Int64(b1) * Int64(inter_q) + Int64(col_o)) * Int64(2),
                        _silu_mul_f32(c1, c3),
                    )
                if const_expr(has_hi):
                    b2 = b0 + Int32(8)
                    b3 = b1 + Int32(8)
                    if b2 < Int32(rows):
                        _st_g_bf16(
                            act_ptr + (Int64(b2) * Int64(inter_q) + Int64(col_o)) * Int64(2),
                            _silu_mul_f32(e0, e2),
                        )
                    if b3 < Int32(rows):
                        _st_g_bf16(
                            act_ptr + (Int64(b3) * Int64(inter_q) + Int64(col_o)) * Int64(2),
                            _silu_mul_f32(e1, e3),
                        )


# =============================================================================
# Kernel 2: Zero-SMEM, Zero-Sync 256-bit v8.b32 Transposed-MMA Down -> FP32
# =============================================================================


class _DownV8TransposedMmaFp32Kernel:
    """Zero-SMEM, zero-sync 256-bit `v8.b32` transposed-MMA (`W_dn=A[16]`, `act=B[8]`) down
    projection `[M, K] x [K, N] -> [M, N]` fp32 (+ optional `sigmoid(gate_logit)` row scaling)
    for `1 <= M <= 16`, `K in {80, 160}`, `N = 2560`.

    - `K = 80` (TEP8): `1 x v8.b32 + 1 x v2.b32` per 8 weight cols -> 5 `m16n8k16` steps / N16 tile.
    - `K = 160` (TEP4): `2 x v8.b32 + 1 x v4.b32` per 8 weight cols -> 10 `m16n8k16` steps / N16 tile.
    - Static weights stream before `griddepcontrol.wait()` and are reused across Pass 0 (`0..7`)
      and Pass 1 (`8..M-1`) when `M > 8` with zero extra accumulator register pressure.
    """

    def __init__(
        self,
        *,
        rows: int,
        n: int,
        k: int,
        warps_per_cta: int,
        n16_per_warp: int,
        apply_gate: bool,
        pdl: bool,
    ):
        assert 1 <= rows <= SHARDED_SHARED_MAX_ROWS and k in SHARDED_SHARED_INTER_QS
        assert n > 0 and n % (warps_per_cta * n16_per_warp * 16) == 0
        self.rows = rows
        self.n = n
        self.k = k
        self.warps = warps_per_cta
        self.n16_w = n16_per_warp
        self.outs_per_cta = warps_per_cta * n16_per_warp * 16
        self.grid_x = n // self.outs_per_cta
        self.threads = warps_per_cta * 32
        self.apply_gate = apply_gate
        self.pdl = pdl
        self.has_hi = rows > 8

    @cute.jit
    def __call__(
        self,
        act_ptr: Int64,
        w_dn_ptr: Int64,
        out_ptr: Int64,
        gate_ptr: Int64,
        stream: cuda_drv.CUstream,
    ):
        self.kernel(act_ptr, w_dn_ptr, out_ptr, gate_ptr).launch(
            grid=[self.grid_x, 1, 1],
            block=[self.threads, 1, 1],
            smem=0,
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(self, act_ptr: Int64, w_dn_ptr: Int64, out_ptr: Int64, gate_ptr: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx >> Int32(5)
        lane = tidx & Int32(31)
        r = lane >> Int32(2)
        q = lane & Int32(3)

        rows: cutlass.Constexpr = self.rows
        n: cutlass.Constexpr = self.n
        k: cutlass.Constexpr = self.k
        n16_w: cutlass.Constexpr = self.n16_w
        apply_gate: cutlass.Constexpr = self.apply_gate
        has_hi: cutlass.Constexpr = self.has_hi
        row_bytes: cutlass.Constexpr = k * 2

        n16_base = bidx * Int32(self.warps * n16_w) + warp * Int32(n16_w)

        # Static weights stream into registers strictly BEFORE griddepcontrol.wait().
        wl_list = []
        wh_list = []
        tl_list = []
        th_list = []
        for t in cutlass.range_constexpr(n16_w):
            r_lo = (n16_base + Int32(t)) * Int32(16) + r
            r_hi = r_lo + Int32(8)
            p_lo = w_dn_ptr + Int64(r_lo) * Int64(row_bytes)
            p_hi = w_dn_ptr + Int64(r_hi) * Int64(row_bytes)
            if const_expr(k == 80):
                wl_list.append(_ld_w_v8(p_lo + Int64(q * Int32(32))))
                wh_list.append(_ld_w_v8(p_hi + Int64(q * Int32(32))))
                tl_list.append(_ld_w_v2(p_lo + Int64(128) + Int64(q * Int32(8))))
                th_list.append(_ld_w_v2(p_hi + Int64(128) + Int64(q * Int32(8))))
            else:
                wl_list.append(
                    (
                        _ld_w_v8(p_lo + Int64(q * Int32(32))),
                        _ld_w_v8(p_lo + Int64(128) + Int64(q * Int32(32))),
                    )
                )
                wh_list.append(
                    (
                        _ld_w_v8(p_hi + Int64(q * Int32(32))),
                        _ld_w_v8(p_hi + Int64(128) + Int64(q * Int32(32))),
                    )
                )
                tl_list.append(_ld_w_v4(p_lo + Int64(256) + Int64(q * Int32(16))))
                th_list.append(_ld_w_v4(p_hi + Int64(256) + Int64(q * Int32(16))))

        if const_expr(self.pdl):
            _gdc_launch_dep()
            _gdc_wait()

        # Pass 0: rows 0..min(rows, 8)-1
        m0 = _clamp_row_idx(r, min(rows, 8))
        act_row0 = act_ptr + Int64(m0) * Int64(row_bytes)
        if const_expr(k == 80):
            a0, a1, a2, a3, a4, a5, a6, a7 = _ld_ca_v8(act_row0 + Int64(q * Int32(32)))
            at0, at1 = _ld_ca_v2(act_row0 + Int64(128) + Int64(q * Int32(8)))
        else:
            a0, a1, a2, a3, a4, a5, a6, a7 = _ld_ca_v8(act_row0 + Int64(q * Int32(32)))
            b0_, b1_, b2_, b3_, b4_, b5_, b6_, b7_ = _ld_ca_v8(
                act_row0 + Int64(128) + Int64(q * Int32(32))
            )
            at0, at1, at2, at3 = _ld_ca_v4(act_row0 + Int64(256) + Int64(q * Int32(16)))

        rr0 = q * Int32(2)
        rr1 = rr0 + Int32(1)
        if const_expr(apply_gate):
            rr0_s = rr0 if rr0 < Int32(rows) else Int32(0)
            rr1_s = rr1 if rr1 < Int32(rows) else Int32(0)
            sig0 = _sigmoid_f32(_ld_bf16_f32(gate_ptr + Int64(rr0_s * Int32(2))))
            sig1 = _sigmoid_f32(_ld_bf16_f32(gate_ptr + Int64(rr1_s * Int32(2))))

        for t in cutlass.range_constexpr(n16_w):
            d0 = Float32(0.0)
            d1 = Float32(0.0)
            d2 = Float32(0.0)
            d3 = Float32(0.0)
            if const_expr(k == 80):
                wl = wl_list[t]
                wh = wh_list[t]
                tl = tl_list[t]
                th = th_list[t]
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl[0], wh[0], wl[1], wh[1], a0, a1, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl[2], wh[2], wl[3], wh[3], a2, a3, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl[4], wh[4], wl[5], wh[5], a4, a5, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl[6], wh[6], wl[7], wh[7], a6, a7, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    tl[0], th[0], tl[1], th[1], at0, at1, d0, d1, d2, d3
                )
            else:
                wl0, wl1 = wl_list[t]
                wh0, wh1 = wh_list[t]
                tl = tl_list[t]
                th = th_list[t]
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl0[0], wh0[0], wl0[1], wh0[1], a0, a1, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl0[2], wh0[2], wl0[3], wh0[3], a2, a3, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl0[4], wh0[4], wl0[5], wh0[5], a4, a5, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl0[6], wh0[6], wl0[7], wh0[7], a6, a7, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl1[0], wh1[0], wl1[1], wh1[1], b0_, b1_, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl1[2], wh1[2], wl1[3], wh1[3], b2_, b3_, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl1[4], wh1[4], wl1[5], wh1[5], b4_, b5_, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    wl1[6], wh1[6], wl1[7], wh1[7], b6_, b7_, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    tl[0], th[0], tl[1], th[1], at0, at1, d0, d1, d2, d3
                )
                d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                    tl[2], th[2], tl[3], th[3], at2, at3, d0, d1, d2, d3
                )
            if const_expr(apply_gate):
                d0 = d0 * sig0
                d2 = d2 * sig0
                d1 = d1 * sig1
                d3 = d3 * sig1
            col_lo = (n16_base + Int32(t)) * Int32(16) + r
            col_hi = col_lo + Int32(8)
            if rr0 < Int32(rows):
                _st_g_f32(out_ptr + (Int64(rr0) * Int64(n) + Int64(col_lo)) * Int64(4), d0)
                _st_g_f32(out_ptr + (Int64(rr0) * Int64(n) + Int64(col_hi)) * Int64(4), d2)
            if rr1 < Int32(rows):
                _st_g_f32(out_ptr + (Int64(rr1) * Int64(n) + Int64(col_lo)) * Int64(4), d1)
                _st_g_f32(out_ptr + (Int64(rr1) * Int64(n) + Int64(col_hi)) * Int64(4), d3)

        # Pass 1 (M = 9..16): reuse preloaded W_dn registers with zero extra accumulator pressure.
        if const_expr(has_hi):
            m1 = Int32(8) + _clamp_row_idx(r, rows - 8)
            act_row1 = act_ptr + Int64(m1) * Int64(row_bytes)
            if const_expr(k == 80):
                a0, a1, a2, a3, a4, a5, a6, a7 = _ld_ca_v8(act_row1 + Int64(q * Int32(32)))
                at0, at1 = _ld_ca_v2(act_row1 + Int64(128) + Int64(q * Int32(8)))
            else:
                a0, a1, a2, a3, a4, a5, a6, a7 = _ld_ca_v8(act_row1 + Int64(q * Int32(32)))
                b0_, b1_, b2_, b3_, b4_, b5_, b6_, b7_ = _ld_ca_v8(
                    act_row1 + Int64(128) + Int64(q * Int32(32))
                )
                at0, at1, at2, at3 = _ld_ca_v4(act_row1 + Int64(256) + Int64(q * Int32(16)))

            rr2 = rr0 + Int32(8)
            rr3 = rr1 + Int32(8)
            if const_expr(apply_gate):
                rr2_s = rr2 if rr2 < Int32(rows) else Int32(0)
                rr3_s = rr3 if rr3 < Int32(rows) else Int32(0)
                sig2 = _sigmoid_f32(_ld_bf16_f32(gate_ptr + Int64(rr2_s * Int32(2))))
                sig3 = _sigmoid_f32(_ld_bf16_f32(gate_ptr + Int64(rr3_s * Int32(2))))

            for t in cutlass.range_constexpr(n16_w):
                d0 = Float32(0.0)
                d1 = Float32(0.0)
                d2 = Float32(0.0)
                d3 = Float32(0.0)
                if const_expr(k == 80):
                    wl = wl_list[t]
                    wh = wh_list[t]
                    tl = tl_list[t]
                    th = th_list[t]
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl[0], wh[0], wl[1], wh[1], a0, a1, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl[2], wh[2], wl[3], wh[3], a2, a3, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl[4], wh[4], wl[5], wh[5], a4, a5, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl[6], wh[6], wl[7], wh[7], a6, a7, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        tl[0], th[0], tl[1], th[1], at0, at1, d0, d1, d2, d3
                    )
                else:
                    wl0, wl1 = wl_list[t]
                    wh0, wh1 = wh_list[t]
                    tl = tl_list[t]
                    th = th_list[t]
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl0[0], wh0[0], wl0[1], wh0[1], a0, a1, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl0[2], wh0[2], wl0[3], wh0[3], a2, a3, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl0[4], wh0[4], wl0[5], wh0[5], a4, a5, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl0[6], wh0[6], wl0[7], wh0[7], a6, a7, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl1[0], wh1[0], wl1[1], wh1[1], b0_, b1_, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl1[2], wh1[2], wl1[3], wh1[3], b2_, b3_, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl1[4], wh1[4], wl1[5], wh1[5], b4_, b5_, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        wl1[6], wh1[6], wl1[7], wh1[7], b6_, b7_, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        tl[0], th[0], tl[1], th[1], at0, at1, d0, d1, d2, d3
                    )
                    d0, d1, d2, d3 = _mma_m16n8k16_bf16_f32(
                        tl[2], th[2], tl[3], th[3], at2, at3, d0, d1, d2, d3
                    )
                if const_expr(apply_gate):
                    d0 = d0 * sig2
                    d2 = d2 * sig2
                    d1 = d1 * sig3
                    d3 = d3 * sig3
                col_lo = (n16_base + Int32(t)) * Int32(16) + r
                col_hi = col_lo + Int32(8)
                if rr2 < Int32(rows):
                    _st_g_f32(out_ptr + (Int64(rr2) * Int64(n) + Int64(col_lo)) * Int64(4), d0)
                    _st_g_f32(out_ptr + (Int64(rr2) * Int64(n) + Int64(col_hi)) * Int64(4), d2)
                if rr3 < Int32(rows):
                    _st_g_f32(out_ptr + (Int64(rr3) * Int64(n) + Int64(col_lo)) * Int64(4), d1)
                    _st_g_f32(out_ptr + (Int64(rr3) * Int64(n) + Int64(col_hi)) * Int64(4), d3)


@functools.lru_cache(maxsize=None)
def _compiled_gu_zero_cluster(
    dev_idx: int, rows: int, k: int, inter_q: int, has_gate: bool, pdl: bool
):
    nw, maxreg = sharded_shared_gu_tiling(rows, inter_q)
    kern = _GateUpV8ZeroClusterKernel(
        rows=rows, k=k, inter_q=inter_q, nw=nw, has_gate=has_gate, pdl=pdl
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            stream,
            options=f"--enable-tvm-ffi --ptxas-options -maxrregcount={maxreg}",
        )


@functools.lru_cache(maxsize=None)
def _compiled_dn_v8_fp32(dev_idx: int, rows: int, n: int, k: int, apply_gate: bool, pdl: bool):
    warps, n16_w, maxreg = sharded_shared_dn_tiling(rows, k)
    kern = _DownV8TransposedMmaFp32Kernel(
        rows=rows,
        n=n,
        k=k,
        warps_per_cta=warps,
        n16_per_warp=n16_w,
        apply_gate=apply_gate,
        pdl=pdl,
    )
    with torch.cuda.device(dev_idx):
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream)
        return cute.compile(
            kern,
            Int64(0),
            Int64(0),
            Int64(0),
            Int64(0),
            stream,
            options=f"--enable-tvm-ffi --ptxas-options -maxrregcount={maxreg}",
        )


def launch_sharded_shared_fused(
    mat_a: torch.Tensor,
    gu_t: torch.Tensor,
    dn_t: torch.Tensor,
    inter_q: int,
    return_gate_logit: bool = True,
    apply_gate_sigmoid: bool = False,
    pdl: bool = True,
    scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the SM103 W3-B2 zero-cluster `v8.b32` transposed-MMA sharded shared-expert path
    (`gate_up + SiLU + down -> fp32`, + optional `gate_logit` / `sigmoid` scaling)."""
    assert mat_a.dim() == 2 and gu_t.dim() == 2 and dn_t.dim() == 2
    assert (
        mat_a.is_cuda
        and gu_t.is_cuda
        and dn_t.is_cuda
        and mat_a.device == gu_t.device == dn_t.device
    )
    assert (
        mat_a.dtype == torch.bfloat16
        and gu_t.dtype == torch.bfloat16
        and dn_t.dtype == torch.bfloat16
    )
    m, k = mat_a.shape
    n = dn_t.shape[1]
    need_gate = bool(return_gate_logit or apply_gate_sigmoid)
    need_gu_n = 2 * inter_q + (1 if need_gate else 0)
    assert gu_t.shape[0] == k and gu_t.shape[1] >= need_gu_n
    assert dn_t.shape[0] == inter_q
    assert mat_a.is_contiguous()
    assert gu_t.stride(0) == 1 and gu_t.stride(1) == k
    assert dn_t.stride(0) == 1 and dn_t.stride(1) == inter_q
    dev = mat_a.device
    if mat_a.data_ptr() % 32 or gu_t.t().data_ptr() % 32 or dn_t.t().data_ptr() % 32:
        raise ValueError("bf16_sharded_shared_fused_pdl requires 32-byte aligned operands")
    pdl_eff = bool(pdl and get_env_enable_pdl())
    out = torch.empty((m, n), dtype=torch.float32, device=dev)
    gate = torch.empty((m, 1), dtype=mat_a.dtype, device=dev) if return_gate_logit else None
    if m > 0:
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        if not _is_sm103(dev_idx):
            raise RuntimeError(
                f"launch_sharded_shared_fused requires SM103, got "
                f"{torch.cuda.get_device_capability(dev_idx)}"
            )
        if scratch is None:
            act_scratch, gate_scratch = make_shared_scratch(dev)
        else:
            act_scratch, gate_scratch = scratch
            assert (
                act_scratch.is_cuda
                and gate_scratch.is_cuda
                and act_scratch.device == dev
                and gate_scratch.device == dev
                and act_scratch.dtype == torch.bfloat16
                and gate_scratch.dtype == torch.bfloat16
                and act_scratch.is_contiguous()
                and gate_scratch.is_contiguous()
                and act_scratch.numel() >= m * inter_q
                and gate_scratch.numel() >= m
                and act_scratch.data_ptr() % 32 == 0
            )
        gate_ptr = (
            gate.data_ptr()
            if gate is not None
            else (gate_scratch.data_ptr() if apply_gate_sigmoid else 0)
        )
        fn_gu = _compiled_gu_zero_cluster(dev_idx, m, k, inter_q, need_gate, pdl_eff)
        fn_dn = _compiled_dn_v8_fp32(dev_idx, m, n, inter_q, bool(apply_gate_sigmoid), pdl_eff)
        stream = cuda_drv.CUstream(torch.cuda.current_stream(dev).cuda_stream)
        fn_gu(mat_a.data_ptr(), gu_t.t().data_ptr(), act_scratch.data_ptr(), gate_ptr, stream)
        fn_dn(act_scratch.data_ptr(), dn_t.t().data_ptr(), out.data_ptr(), gate_ptr, stream)
    return (out, gate) if return_gate_logit else out


def precompile_sharded_shared_fused(
    rows_list,
    inter_q: int,
    hidden: int = SHARDED_SHARED_K,
    pdl: bool = True,
    return_gate_logit: bool = True,
    apply_gate_sigmoid: bool = False,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eagerly compile the W3-B2 sharded shared-expert kernels and return a dedicated caller-owned
    5 KiB scratch buffer pair so CUDA-graph capture never misses the CuTe-DSL JIT cache."""
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    pdl_eff = bool(pdl and get_env_enable_pdl())
    need_gate = bool(return_gate_logit or apply_gate_sigmoid)
    for r in rows_list:
        r_int = int(r)
        if 1 <= r_int <= SHARDED_SHARED_MAX_ROWS:
            _compiled_gu_zero_cluster(dev_idx, r_int, hidden, int(inter_q), need_gate, pdl_eff)
            _compiled_dn_v8_fp32(
                dev_idx, r_int, hidden, int(inter_q), bool(apply_gate_sigmoid), pdl_eff
            )
    return make_shared_scratch(dev)


class Bf16ShardedSharedFusedPdl(OpWrapper):
    """Sharded shared-expert `((silu(x @ W_gate^T) * (x @ W_up^T)).bf16 @ W_dn^T)` in fp32
    (+ optional `gate_logit = (x @ W_logit^T).bf16` and optional `sigmoid(gate_logit)` scaling),
    powered by SM103 zero-cluster 256-bit `v8.b32` transposed-MMA PDL kernels.

    Direct drop-in upgrade for the Track T3 pair (`bf16_sharded_gate_up_silu_pdl` +
    `bf16_sharded_down_fp32_pdl`) in `modeling.py:_tep_finar_quarter` for `1 <= M <= 16` and
    `inter_q in {80 (TEP8), 160 (TEP4)}`, gated behind `TRTLLM_QWEN4_EXP_SHARED_1LAUNCH=1`.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            "tep8 sharded shared M=4 (b=1), gate_logit, PDL on",
            dict(m=4, inter_q=80, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep8 sharded shared M=8 (b=2), gate_logit, PDL on",
            dict(m=8, inter_q=80, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep8 sharded shared M=12 (b=3), gate_logit, PDL on",
            dict(m=12, inter_q=80, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep8 sharded shared M=16 (b=4), gate_logit, PDL on",
            dict(m=16, inter_q=80, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep8 sharded shared M=4, apply_sigmoid, PDL on",
            dict(m=4, inter_q=80, ret_gate=True, apply_sig=True, pdl=True),
        ),
        Cell(
            "tep8 sharded shared M=4, no-gate, PDL off",
            dict(m=4, inter_q=80, ret_gate=False, apply_sig=False, pdl=False),
        ),
        Cell(
            "tep4 sharded shared M=4 (b=1), gate_logit, PDL on",
            dict(m=4, inter_q=160, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep4 sharded shared M=8 (b=2), gate_logit, PDL on",
            dict(m=8, inter_q=160, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep4 sharded shared M=12 (b=3), gate_logit, PDL on",
            dict(m=12, inter_q=160, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep4 sharded shared M=16 (b=4), gate_logit, PDL on",
            dict(m=16, inter_q=160, ret_gate=True, apply_sig=False, pdl=True),
        ),
        Cell(
            "tep4 sharded shared M=8, apply_sigmoid, no-ret, PDL on",
            dict(m=8, inter_q=160, ret_gate=False, apply_sig=True, pdl=True),
        ),
        Cell(
            "tep4 sharded shared M=1, gate_logit, PDL on",
            dict(m=1, inter_q=160, ret_gate=True, apply_sig=False, pdl=True),
        ),
    )

    note = """
    Zero-cluster 256-bit `v8.b32` transposed-MMA (`mma.sync.aligned.m16n8k16`, fp32 accumulation)
    sharded shared-expert op for `1 <= M <= 16`, `H = 2560`, `inter_q in {80, 160}`.
    Uses caller-owned 5 KiB L2-hot intermediate scratch (`make_shared_scratch(device)`) strictly
    after `griddepcontrol.wait()`, eliminating per-call allocations and T3's cluster launch overhead.
    """

    def __call__(
        self,
        mat_a: torch.Tensor,
        gu_t: torch.Tensor,
        dn_t: torch.Tensor,
        inter_q: int,
        return_gate_logit: bool = True,
        apply_gate_sigmoid: bool = False,
        pdl: bool = True,
        scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return launch_sharded_shared_fused(
            mat_a,
            gu_t,
            dn_t,
            inter_q,
            return_gate_logit,
            apply_gate_sigmoid,
            pdl,
            scratch=scratch,
        )

    def reference(
        self,
        mat_a: torch.Tensor,
        gu_t: torch.Tensor,
        dn_t: torch.Tensor,
        inter_q: int,
        return_gate_logit: bool = True,
        apply_gate_sigmoid: bool = False,
        pdl: bool = True,
        scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """fp32-accumulated (TF32 off) gate_up + fp32 SiLU*up -> bf16 -> fp32 down (+ optional
        gate_logit / sigmoid scaling), matching T3's exact numerical specification."""
        with true_fp32_matmul():
            a_f = mat_a.float()
            gu_f = gu_t.float()
            gate = a_f @ gu_f[:, :inter_q]
            up = a_f @ gu_f[:, inter_q : 2 * inter_q]
            act = (F.silu(gate) * up).to(mat_a.dtype)
            out = act.float() @ dn_t.float()
            need_gate = bool(return_gate_logit or apply_gate_sigmoid)
            logit = (
                (a_f @ gu_f[:, 2 * inter_q : 2 * inter_q + 1]).to(mat_a.dtype)
                if need_gate
                else None
            )
            if apply_gate_sigmoid:
                out = out * torch.sigmoid(logit.float())
            return (out, logit) if return_gate_logit else out

    def is_valid(
        self,
        mat_a: torch.Tensor,
        gu_t: torch.Tensor,
        dn_t: torch.Tensor,
        inter_q: int,
        return_gate_logit: bool = True,
        apply_gate_sigmoid: bool = False,
        pdl: bool = True,
        scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        assert (
            mat_a.dtype == torch.bfloat16
            and gu_t.dtype == torch.bfloat16
            and dn_t.dtype == torch.bfloat16
        ), "bf16 operands only"
        assert mat_a.dim() == 2 and mat_a.is_contiguous(), "mat_a must be dense row-major [M, K]"
        assert 1 <= mat_a.shape[0] <= SHARDED_SHARED_MAX_ROWS, (
            f"M={mat_a.shape[0]} outside 1..{SHARDED_SHARED_MAX_ROWS}"
        )
        assert mat_a.shape[1] == SHARDED_SHARED_K, f"K={mat_a.shape[1]} != {SHARDED_SHARED_K}"
        assert inter_q in SHARDED_SHARED_INTER_QS, (
            f"inter_q={inter_q} not in {SHARDED_SHARED_INTER_QS}"
        )
        assert gu_t.dim() == 2 and gu_t.shape[0] == SHARDED_SHARED_K, "gu_t inner dim != 2560"
        assert gu_t.stride(0) == 1 and gu_t.stride(1) == gu_t.shape[0], (
            "gu_t must be dense column-major [2560, width] (e.g. gu_q.t())"
        )
        need_cols = 2 * inter_q + (1 if (return_gate_logit or apply_gate_sigmoid) else 0)
        assert gu_t.shape[1] >= need_cols, f"gu_t.shape[1]={gu_t.shape[1]} < {need_cols}"
        assert dn_t.dim() == 2 and dn_t.shape[0] == inter_q, (
            f"dn_t.shape[0]={dn_t.shape[0]} != inter_q={inter_q}"
        )
        assert dn_t.stride(0) == 1 and dn_t.stride(1) == dn_t.shape[0], (
            "dn_t must be dense column-major [inter_q, 2560] (e.g. dn_q.t())"
        )
        assert dn_t.shape[1] == SHARDED_SHARED_K, f"dn_t.shape[1]={dn_t.shape[1]} != 2560"
        assert (
            mat_a.data_ptr() % 32 == 0
            and gu_t.t().data_ptr() % 32 == 0
            and dn_t.t().data_ptr() % 32 == 0
        ), "32-byte aligned operands required for v8.b32 loads"


bf16_sharded_shared_fused_pdl = Bf16ShardedSharedFusedPdl()
