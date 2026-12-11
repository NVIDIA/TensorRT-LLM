# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MXFP8 gate_up GEMM with the SwiGLU-OAI activation and its MXFP8 quantize in the epilogue (SM107).

The mainloop is the TRT-LLM CuTe DSL ``Sm107BlockScaledPersistentDenseGemmKernel`` (its BF16 output is bit for bit the
pinned cuBLASLt nvjet GEMM's at the prefill shapes). The epilogue replaces the BF16 store: each epilogue thread owns one
output row of a 32-column accumulator subtile, so with the weight rows interleaved in 32-row gate / up blocks
(``interleave_gate_up``) a thread holds the 32 gate and the 32 up BF16 values of one 32-column MX group. It computes

    h = swiglu_oai(gate, up)        (swigluOaiBf16x2's PTX, limit 7, alpha 1.702, beta 1)
    q, sf = mxfp8(h)                (cvt_warp_fp16_to_mxfp8<bf16, 32>: amax, UE8M0 round-up scale, E4M3 rn satfinite)

and stores the 32 E4M3 bytes and the UE8M0 byte (swizzled 128x4 layout, zero for the rows that pad M to 128): the bytes
``minimax_m31_swiglu_oai_mxfp8(gate_up_out)`` writes, without the BF16 [M, 2d] round trip and the separate pass.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.gemm.sm100 as _sm100
import torch
from cutlass._mlir.dialects import llvm as _llvm
from cutlass._mlir.extras import types as _T
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.kernels.rubin.dense_blockscaled_gemm_persistent import (
    Sm107BlockScaledPersistentDenseGemmKernel,
)

GROUP = 32  # one MX K32 group of h = 32 gate + 32 up GEMM columns
SF_VEC = 32

# swigluOaiBf16x2 (csrc/m31/swigluOaiBf16x2.cuh) in packed f32x2 form: bits equal swigluOaiBf16x2's.
_SWIGLU_PTX = (
    "{\n\t.reg .b32 g, glim, gl, gh, ul, uh, lim, e0, e1, s0, s1;\n\t.reg .b16 hl, hh;\n\t"
    ".reg .b64 G, U, ONE2, C1, C2, T, E, S, R;\n\t"
    "mov.b32 glim, 0x40E040E0;\n\tmin.bf16x2 g, $1, glim;\n\t"
    "mov.b32 {hl, hh}, g;\n\tcvt.f32.bf16 gl, hl;\n\tcvt.f32.bf16 gh, hh;\n\t"
    "mov.b32 {hl, hh}, $2;\n\tcvt.f32.bf16 ul, hl;\n\tcvt.f32.bf16 uh, hh;\n\t"
    "mov.b32 lim, 0f40E00000;\n\tmin.xorsign.abs.f32 ul, ul, lim;\n\tmin.xorsign.abs.f32 uh, uh, lim;\n\t"
    "mov.b64 G, {gl, gh};\n\tmov.b64 U, {ul, uh};\n\t"
    "mov.b64 ONE2, {0f3F800000, 0f3F800000};\n\tmov.b64 C1, {0fBFD9DB23, 0fBFD9DB23};\n\t"
    "mov.b64 C2, {0f3FB8AA3B, 0f3FB8AA3B};\n\t"
    "add.rn.f32x2 U, U, ONE2;\n\t"
    "mul.rn.f32x2 T, G, C1;\n\tmul.rn.f32x2 T, T, C2;\n\t"
    "mov.b64 {e0, e1}, T;\n\tex2.approx.f32 e0, e0;\n\tex2.approx.f32 e1, e1;\n\t"
    "mov.b64 E, {e0, e1};\n\tadd.rn.f32x2 E, E, ONE2;\n\tmov.b64 {e0, e1}, E;\n\t"
    "div.full.f32 s0, 0f3F800000, e0;\n\tdiv.full.f32 s1, 0f3F800000, e1;\n\t"
    "mov.b64 S, {s0, s1};\n\tmul.rn.f32x2 R, S, G;\n\tmul.rn.f32x2 R, U, R;\n\t"
    "mov.b64 {s0, s1}, R;\n\tcvt.rn.bf16x2.f32 $0, s1, s0;\n\t}"
)


def _asm(ret, args, text, cons, side, loc, ip):
    return _llvm.inline_asm(
        ret, [a.ir_value(loc=loc, ip=ip) for a in args], text, cons, has_side_effects=side,
        is_align_stack=False, asm_dialect=_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip


@dsl_user_op
def _swiglu_pair(gate, up, *, loc=None, ip=None):
    """One packed BF16 pair of gate and up values -> the pair of BF16 activations."""
    return cutlass.Uint32(_asm(_T.i32(), [gate, up], _SWIGLU_PTX, "=r,r,r", False, loc, ip))


@dsl_user_op
def _rcp_approx_ftz(x, *, loc=None, ip=None):
    """rcp.approx.ftz.f32 (reciprocal_approximate_ftz)."""
    return cutlass.Float32(
        _asm(_T.f32(), [x], "rcp.approx.ftz.f32 $0, $1;", "=f,f", False, loc, ip)
    )


@dsl_user_op
def _e4m3x2(lo, hi, *, loc=None, ip=None):
    """cvt.rn.satfinite.e4m3x2.f32 of (lo, hi): lo in bits 0-7, hi in bits 8-15."""
    return cutlass.Uint32(
        _asm(_T.i32(), [lo, hi],
             "{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, $2, $1;\n\tcvt.u32.u16 $0, t;\n\t}",
             "=r,f,f", False, loc, ip)
    )  # fmt: skip


@dsl_user_op
def _st_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [addr, a, b, c, d],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


@dsl_user_op
def _st_u8(addr, v, *, loc=None, ip=None):
    _asm(None, [addr, v], "{\n\t.reg .b16 t;\n\tcvt.u16.u32 t, $1;\n\tst.global.b8 [$0], t;\n\t}", "l,r", True,
         loc, ip)  # fmt: skip


def _f32(bits):
    return cutlass.Float32(
        _llvm.bitcast(cutlass.Float32.mlir_type, cutlass.Uint32(bits).ir_value())
    )


def _u32(x):
    return cutlass.Uint32(_llvm.bitcast(cutlass.Uint32.mlir_type, cutlass.Float32(x).ir_value()))


@cute.jit
def _swiglu_group(
    gw: cute.Tensor,
    uw: cute.Tensor,
    row: cutlass.Int32,
    hcol: cutlass.Int32,
    rows: cutlass.Int32,
    d: cutlass.Int32,
    h_addr: cutlass.Int64,
    sf_addr: cutlass.Int64,
):
    """gw / uw: this thread's 16 packed BF16 gate / up pairs (columns 2i, 2i + 1 of the group). Writes the group's 32
    E4M3 bytes at q[row, hcol:hcol + 32] and its scale byte."""
    hw = cute.make_rmem_tensor(16, cutlass.Uint32)
    vmax = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(16):
        h = _swiglu_pair(gw[i], uw[i])
        hw[i] = h
        lo = _f32((h & cutlass.Uint32(0x7FFF)) << cutlass.Uint32(16))
        hi = _f32(h & cutlass.Uint32(0x7FFF0000))
        vmax = cute.arch.fmax(vmax, cute.arch.fmax(lo, hi))
    bits = _u32(vmax * _rcp_approx_ftz(cutlass.Float32(448.0)))
    exponent = (bits >> cutlass.Uint32(23)) & cutlass.Uint32(255)
    if bits & cutlass.Uint32(0x7FFFFF) != cutlass.Uint32(0):
        exponent = exponent + cutlass.Uint32(1)
    if exponent > cutlass.Uint32(254):
        exponent = cutlass.Uint32(254)
    scale = cutlass.Float32(0.0)
    if (vmax != cutlass.Float32(0.0)) & (exponent != cutlass.Uint32(0)):
        scale = _rcp_approx_ftz(_f32(exponent << cutlass.Uint32(23)))
    qw = cute.make_rmem_tensor(8, cutlass.Uint32)
    for j in cutlass.range_constexpr(8):
        w0 = hw[2 * j]
        w1 = hw[2 * j + 1]
        q0 = _e4m3x2(
            _f32(w0 << cutlass.Uint32(16)) * scale, _f32(w0 & cutlass.Uint32(0xFFFF0000)) * scale
        )
        q1 = _e4m3x2(
            _f32(w1 << cutlass.Uint32(16)) * scale, _f32(w1 & cutlass.Uint32(0xFFFF0000)) * scale
        )
        qw[j] = q0 | (q1 << cutlass.Uint32(16))
    if row < rows:
        addr = h_addr + cutlass.Int64(row) * cutlass.Int64(d) + cutlass.Int64(hcol)
        _st_v4(addr, qw[0], qw[1], qw[2], qw[3])
        _st_v4(addr + cutlass.Int64(16), qw[4], qw[5], qw[6], qw[7])
    if row < (rows + 127) // 128 * 128:
        blocks = d // 32
        b = hcol // 32
        off = (
            (row // 128) * blocks * 128
            + (b // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + b % 4
        )
        val = exponent
        if row >= rows:
            val = cutlass.Uint32(0)
        _st_u8(sf_addr + cutlass.Int64(off), val)


@cute.jit
def _swiglu_epilogue(
    gemm_kernel,
    epi_tidx,
    warp_idx,
    tma_atom_c,
    tCtAcc_base,
    sC,
    tCgC_base,
    epi_tile,
    num_tiles_executed,
    epilogue_op,
    mma_tile_coord_mnl,
    acc_consumer_state,
    acc_pipeline,
    c_pipeline,
):
    """epilogue_tma_store's slot: TMEM -> BF16 (the stock epilogue's rounding) -> SwiGLU + MXFP8 -> global."""
    h_addr, sf_addr, rows, d = gemm_kernel._swiglu_args
    tCgC = _sm100.transform_partitioned_tensor_layout(tCgC_base)
    tCtAcc = _sm100.transform_partitioned_tensor_layout(tCtAcc_base)
    tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = _sm100.epilogue_tmem_copy_and_partition(
        gemm_kernel, epi_tidx, tCtAcc, tCgC, epi_tile, gemm_kernel.use_2cta_instrs
    )
    thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
    # TMA C tensors are coordinate tensors in TMA dimension order: (column, row) of this thread's subtile values.
    tTR_cC = thr_copy_t2r.partition_D(cute.flat_divide(tCgC, epi_tile))
    tTR_cC = tTR_cC[(None, None, None, None, None, *mma_tile_coord_mnl)]
    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_consumer_state.index)]
    acc_pipeline.consumer_wait(acc_consumer_state)

    nval = cute.size(tTR_rAcc)
    epi_m = cute.size(tTR_tAcc.shape, mode=[3])
    epi_n = cute.size(tTR_tAcc.shape, mode=[4])
    rg = cute.make_rmem_tensor(tTR_rAcc.shape, cutlass.BFloat16)
    ru = cute.make_rmem_tensor(tTR_rAcc.shape, cutlass.BFloat16)
    if cutlass.const_expr(nval != GROUP):
        raise ValueError(
            f"the SwiGLU epilogue needs 32 accumulator values per thread and subtile, got {nval}"
        )
    # 32-column subtiles: subtile 2j = gate block j, 2j + 1 = up block j of the interleaved weight rows
    for em in cutlass.range_constexpr(epi_m):
        for j in cutlass.range_constexpr(epi_n // 2):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, em, 2 * j)], tTR_rAcc)
            rg.store(epilogue_op(tTR_rAcc.load().to(cutlass.BFloat16)))
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, em, 2 * j + 1)], tTR_rAcc)
            ru.store(epilogue_op(tTR_rAcc.load().to(cutlass.BFloat16)))
            crd = tTR_cC[(None, None, None, em, 2 * j)][0]
            _swiglu_group(
                cute.recast_tensor(
                    cute.make_tensor(rg.iterator, cute.make_layout(GROUP)), cutlass.Uint32
                ),
                cute.recast_tensor(
                    cute.make_tensor(ru.iterator, cute.make_layout(GROUP)), cutlass.Uint32
                ),
                cutlass.Int32(crd[1]),
                cutlass.Int32(crd[0]) // 2,
                rows,
                d,
                h_addr,
                sf_addr,
            )
    cute.arch.fence_view_async_tmem_load()
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)
    acc_consumer_state.advance()
    return acc_consumer_state


_STOCK_EPILOGUE = _sm100.epilogue_tma_store


def _epilogue_dispatch(gemm_kernel, *args):
    """epilogue_tma_store for every GEMM kernel: the SwiGLU epilogue for Sm107GateUpSwigluMxfp8Kernel, else stock."""
    if getattr(gemm_kernel, "_swiglu_args", None) is not None:
        return _swiglu_epilogue(gemm_kernel, *args)
    return _STOCK_EPILOGUE(gemm_kernel, *args)


# MV2-EXCEPTION(kernel): the persistent dense GEMM calls the module-level utils.gemm.sm100.epilogue_tma_store, which a
# subclass cannot override, so importing this module (dep2ctx only, on the first shared-expert call that takes the
# fused epilogue) routes that function through _epilogue_dispatch; every kernel without _swiglu_args keeps the stock
# epilogue.
if getattr(_sm100.epilogue_tma_store, "__name__", "") != "_epilogue_dispatch":
    _sm100.epilogue_tma_store = _epilogue_dispatch


class Sm107GateUpSwigluMxfp8Kernel(Sm107BlockScaledPersistentDenseGemmKernel):
    """The SM107 dense MXFP8 GEMM whose epilogue writes mxfp8(swiglu_oai(gate, up)) instead of BF16 C."""

    _swiglu_args = None

    @cute.jit
    def swiglu_wrapper(
        self,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Constexpr,  # noqa: E741
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        q_ptr: cute.Pointer,
        sf_ptr: cute.Pointer,
        max_active_clusters: cutlass.Constexpr,
        current_stream: cuda.CUstream,
    ):
        self._swiglu_host = (q_ptr.toint(), sf_ptr.toint(), cutlass.Int32(m), cutlass.Int32(n) // 2)
        layouts = (OperandMajorMode.K, OperandMajorMode.K, utils.LayoutEnum.ROW_MAJOR)
        problem_mnkl = (cutlass.Int32(m), cutlass.Int32(n), cutlass.Int32(k), l)
        self(
            a_ptr,
            b_ptr,
            a_sf_ptr,
            b_sf_ptr,
            c_ptr,
            alpha_tensor,
            layouts,
            problem_mnkl,
            max_active_clusters,
            current_stream,
            lambda x: x,
            cutlass.Int64(0),
        )

    def kernel(self, *args):
        q_addr, sf_addr, rows, d = self._swiglu_host
        return self._swiglu_kernel(*args, q_addr, sf_addr, rows, d)

    @cute.kernel
    def _swiglu_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_bkeep: Optional[cute.TiledMma],
        tiled_mma_breuse: Optional[cute.TiledMma],
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        c_smem_layout_staged,
        epi_tile: cute.Tile,
        tile_sched_params,
        epilogue_op: cutlass.Constexpr,
        alpha: cute.Tensor,
        q_addr: cutlass.Int64,
        sf_addr: cutlass.Int64,
        rows: cutlass.Int32,
        d: cutlass.Int32,
    ):
        self._swiglu_args = (q_addr, sf_addr, rows, d)
        self.kernel_impl(
            tiled_mma, tiled_mma_bkeep, tiled_mma_breuse, tiled_mma_sfb, tma_atom_a, mA_mkl, tma_atom_b, mB_nkl,
            tma_atom_sfa, mSFA_mkl, tma_atom_sfb, mSFB_nkl, tma_atom_c, mC_mnl, cluster_layout_vmnk,
            cluster_layout_sfb_vmnk, a_smem_layout_staged, b_smem_layout_staged, sfa_smem_layout_staged,
            sfb_smem_layout_staged, tCtSFA_layout, tCtSFB_layout, c_smem_layout_staged, epi_tile, tile_sched_params,
            epilogue_op, self.cluster_shape_mn, self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1, self.is_a_mcast,
            self.is_b_mcast, alpha,
        )  # fmt: skip


# (mma_tiler_mnk, mma_inst_shape, cluster_shape_mn, scheduler, raster, swizzle, use_prefetch)
TACTICS = {
    "b512_c21_clc_n": ((512, 256, 128), (256, 256, 64), (2, 1), "clc_dynamic", "n", 1, False),
    "b512_c22_clc_n": ((512, 256, 128), (256, 256, 64), (2, 2), "clc_dynamic", "n", 1, False),
    "t256_c21_clc_n": ((256, 256, 128), (256, 256, 64), (2, 1), "clc_dynamic", "n", 1, False),
    "t256_c22_clc_n": ((256, 256, 128), (256, 256, 64), (2, 2), "clc_dynamic", "n", 1, False),
}
DEFAULT_TACTIC = "b512_c21_clc_n"


def _max_active_clusters(cluster_size: int) -> int:
    from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops

    return cute_dsl_custom_ops.get_max_activate_clusters(cluster_size)


class GateUpSwigluMxfp8:
    """Compiled-once launcher: ``run(act, act_sf, w_il, w_sf_il, alpha, q, sf)``. The weight (and its swizzled scales)
    must be in the ``interleave_gate_up`` row order; q is E4M3 [M, d], sf uint8 [pad128(M) * d / 32]."""

    _compiled: Dict[Tuple, object] = {}
    _dummy: Dict[int, torch.Tensor] = {}

    def __init__(self, tactic: str = DEFAULT_TACTIC):
        self.tactic = tactic

    def _compile(self, act, act_sf, w, w_sf, alpha, q, sf):
        tiler, inst, cluster, sched, raster, swizzle, prefetch = TACTICS[self.tactic]
        mac = _max_active_clusters(cluster[0] * cluster[1])
        key = (self.tactic, mac, act.device.index)
        fn = self._compiled.get(key)
        if fn is None:
            scheduler = {
                "static": utils.StaticPersistentTileScheduler,
                "clc_dynamic": utils.ClcDynamicPersistentTileScheduler,
            }[sched]
            gemm = Sm107GateUpSwigluMxfp8Kernel(
                SF_VEC,
                inst,
                tiler,
                cluster,
                None if prefetch else 0,
                swizzle_size=swizzle,
                raster_order=raster,
                scheduler_type=scheduler,
            )
            fp8, e8 = cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU
            args = [
                act.shape[0], w.shape[0], act.shape[1], 1,
                make_ptr(fp8, act.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(fp8, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(e8, act_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(e8, w_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.BFloat16, self._dummy_buf(act.device).data_ptr(), cute.AddressSpace.gmem,
                         assumed_align=16),
                cute.runtime.from_dlpack(alpha),
                make_ptr(fp8, q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint8, sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
                mac,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            ]  # fmt: skip
            fn = cute.compile(gemm.swiglu_wrapper, *args, options="--opt-level 2 --enable-tvm-ffi")
            self._compiled[key] = fn
        return fn

    def _dummy_buf(self, device):
        buf = self._dummy.get(device.index)
        if buf is None:
            buf = self._dummy[device.index] = torch.zeros(64, dtype=torch.bfloat16, device=device)
        return buf

    def run(self, act, act_sf, w, w_sf, alpha, q, sf):
        fn = self._compile(act, act_sf, w, w_sf, alpha, q, sf)
        fn(
            act.shape[0],
            w.shape[0],
            act.shape[1],
            act.data_ptr(),
            w.data_ptr(),
            act_sf.data_ptr(),
            w_sf.data_ptr(),
            self._dummy_buf(act.device).data_ptr(),
            alpha,
            q.data_ptr(),
            sf.data_ptr(),
        )


def _sf_offsets(rows: int, kblocks: int, device) -> torch.Tensor:
    """[rows, kblocks] byte offsets of the swizzled 128x4 UE8M0 layout (kblocks padded to 4 in the row stride)."""
    sf_k = (kblocks + 3) // 4 * 4
    r = torch.arange(rows, device=device).view(-1, 1)
    b = torch.arange(kblocks, device=device).view(1, -1)
    return (r // 128) * sf_k * 128 + (b // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + b % 4


def gate_up_permutation(n: int, device=None) -> torch.Tensor:
    """new row r <- old row perm[r]: 32-row gate / up blocks alternate ([g0:32, u0:32, g32:64, u32:64, ...])."""
    d = n // 2
    return torch.arange(n, device=device).view(2, d // GROUP, GROUP).permute(1, 0, 2).reshape(n)


def interleave_gate_up(w: torch.Tensor, w_sf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """The [gate; up] MXFP8 weight [2d, K] and its swizzled scales in the interleaved row order."""
    n, k = w.shape
    if n % 256 or k % SF_VEC:
        raise ValueError(f"interleave_gate_up: N={n} must be a multiple of 256 and K={k} of 32")
    perm = gate_up_permutation(n, w.device)
    off = _sf_offsets(n, k // SF_VEC, w.device)
    flat = w_sf.reshape(-1).view(torch.uint8)
    lin = flat[off]
    out = torch.zeros_like(flat)
    out[off] = lin[perm]
    return w[perm].contiguous(), out.view(w_sf.dtype).reshape(w_sf.shape)
