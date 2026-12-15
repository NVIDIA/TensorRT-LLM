# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local V4.1 draft boundaries on SM103."""

import functools
from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, const_expr
from cutlass.utils import SmemAllocator

from tensorrt_llm._torch.cute_dsl_utils import gmem_ptr
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_boundary import (
    bf16x2_hi,
    bf16x2_lo,
    ldg_cg_v4_f32,
    ldg_v4_u32,
    pack_bf16x2,
    stg_v4_u32,
)
from tensorrt_llm._torch.kernels.blackwell.mhc.mhc_split_boundary import (
    _add,
    _fma,
    _ldg_v4_u32_ordered,
    _mul,
)
from tensorrt_llm._torch.kernels.blackwell.moe_router_gemm import MoeRouterGemmKernel
from tensorrt_llm._torch.kernels.blackwell.utils import (
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
)

HC = 4
VEC = 8
_router_cache = {}


def dspark_mid_router_gemm_fp32(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    """Reduce the split-K partials in FP32, or defer to the standard router."""
    if (
        x.ndim != 2
        # Smaller batches can select a different small-M reduction. Larger
        # batches run faster on the standard two-way split.
        or not 65 <= x.shape[0] <= 192
        or x.shape[1] != 5120
        or weight.shape != (128, 5120)
        or not x.is_cuda
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16
        or weight.data_ptr() % 16
        or torch.cuda.get_device_capability(x.device) != (10, 3)
    ):
        return None
    m, k = x.shape
    pdl = get_env_enable_pdl()
    key = (x.device, m, pdl)
    px, pw = gmem_ptr(x, BFloat16, 16), gmem_ptr(weight, BFloat16, 16)
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    fn = _router_cache.get(key)
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        # cuBLASLt partitions K by the number of 64-row tiles on GB300.
        # Keep its contiguous ranges and sum them in ascending order.
        splits = 4 if m <= 128 else 3
        kernel = MoeRouterGemmKernel(
            num_rows=m,
            k_extent=k,
            num_experts=128,
            a_stride=k,
            token_tile=16,
            use_pdl=pdl,
            fp32_split_k=splits,
        )
        fn = cute.compile(kernel, px, pw, Int64(0), stream)
        _router_cache[key] = fn
    out = x.new_empty((m, 128), dtype=torch.float32)
    fn(px, pw, Int64(out.data_ptr()), stream)
    return out


class DSparkHeadClose64Kernel:
    """Fuse the last post update, collapse and RMSNorm without storing the four residual streams."""

    def __init__(self, hidden: int, threads_per_row: int, has_addend: bool, use_pdl: bool):
        if hidden % (VEC * threads_per_row) != 0:
            raise ValueError(
                f"DSparkHeadClose64Kernel requires hidden ({hidden}) divisible by "
                f"{VEC * threads_per_row}"
            )
        self.H = hidden
        self.tpr = threads_per_row
        self.wpr = max(threads_per_row // 32, 1)
        self.nvb = hidden // (VEC * threads_per_row)
        self.has_addend = has_addend
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mAddend: Optional[cute.Tensor],
        mRes: cute.Tensor,
        mPost: cute.Tensor,
        mComb: cute.Tensor,
        mPre: cute.Tensor,
        mW: cute.Tensor,
        mOut: cute.Tensor,
        M: Int64,
        eps: Float32,
        stream,
    ):
        self.kernel(mX, mAddend, mRes, mPost, mComb, mPre, mW, mOut, M, eps).launch(
            grid=[Int32(M), 1, 1],
            block=[self.tpr, 1, 1],
            smem=(self.wpr + 4) * 4,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mAddend: Optional[cute.Tensor],
        mRes: cute.Tensor,
        mPost: cute.Tensor,
        mComb: cute.Tensor,
        mPre: cute.Tensor,
        mW: cute.Tensor,
        mOut: cute.Tensor,
        M: Int64,
        eps: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tok, _, _ = cute.arch.block_idx()

        H: cutlass.Constexpr = self.H
        TPR: cutlass.Constexpr = self.tpr
        WPR: cutlass.Constexpr = self.wpr
        NVB: cutlass.Constexpr = self.nvb

        w_all = []
        for b in cutlass.range_constexpr(NVB):
            col_bytes = Int64(b * TPR + tidx) * (VEC * 2)
            w_all.append(ldg_v4_u32(mW.iterator.toint() + col_bytes))

        if const_expr(self.use_pdl):
            griddepcontrol_wait()

        tok64 = Int64(tok)
        post = ldg_cg_v4_f32(mPost.iterator.toint() + tok64 * 16)
        comb = [ldg_cg_v4_f32(mComb.iterator.toint() + tok64 * 64 + k * 16) for k in range(HC)]
        pre = ldg_cg_v4_f32(mPre.iterator.toint() + tok64 * 16)

        frag = cute.make_rmem_tensor(cute.make_layout((VEC, NVB), stride=(1, VEC)), BFloat16)
        res_row = mRes.iterator.toint() + tok64 * (HC * H) * 2
        x_row = mX.iterator.toint() + tok64 * H * 2
        add_row = (
            mAddend.iterator.toint() + tok64 * H * 2 if const_expr(self.has_addend) else Int64(0)
        )

        for b in cutlass.range_constexpr(NVB):
            col_bytes = Int64(b * TPR + tidx) * (VEC * 2)
            r_k = [_ldg_v4_u32_ordered(res_row + k * H * 2 + col_bytes) for k in range(HC)]
            x_w = _ldg_v4_u32_ordered(x_row + col_bytes)
            if const_expr(self.has_addend):
                a_w = _ldg_v4_u32_ordered(add_row + col_bytes)
                xw_sum = []
                for p in cutlass.range_constexpr(VEC // 2):
                    xw_sum.append(
                        pack_bf16x2(
                            _add(bf16x2_lo(a_w[p]), bf16x2_lo(x_w[p])),
                            _add(bf16x2_hi(a_w[p]), bf16x2_hi(x_w[p])),
                        )
                    )
                x_w = xw_sum

            rf = [[bf16x2_lo(r_k[k][p]) for p in range(VEC // 2)] for k in range(HC)]
            rh = [[bf16x2_hi(r_k[k][p]) for p in range(VEC // 2)] for k in range(HC)]
            acc_lo = [Float32(0.0)] * (VEC // 2)
            acc_hi = [Float32(0.0)] * (VEC // 2)
            for j in cutlass.range_constexpr(HC):
                for p in cutlass.range_constexpr(VEC // 2):
                    a_lo = _mul(post[j], bf16x2_lo(x_w[p]))
                    a_hi = _mul(post[j], bf16x2_hi(x_w[p]))
                    for k in cutlass.range_constexpr(HC):
                        a_lo = _fma(comb[k][j], rf[k][p], a_lo)
                        a_hi = _fma(comb[k][j], rh[k][p], a_hi)
                    w_j = pack_bf16x2(a_lo, a_hi)
                    t_lo = _mul(bf16x2_lo(w_j), pre[j])
                    t_hi = _mul(bf16x2_hi(w_j), pre[j])
                    if const_expr(j == 0):
                        acc_lo[p] = t_lo
                        acc_hi[p] = t_hi
                    else:
                        acc_lo[p] = _add(acc_lo[p], t_lo)
                        acc_hi[p] = _add(acc_hi[p], t_hi)
            for p in cutlass.range_constexpr(VEC // 2):
                cw = pack_bf16x2(acc_lo[p], acc_hi[p])
                frag[2 * p, b] = bf16x2_lo(cw).to(BFloat16)
                frag[2 * p + 1, b] = bf16x2_hi(cw).to(BFloat16)

        xf = frag.load().to(Float32)
        lane_sq = (xf * xf).reduce(cute.ReductionOp.ADD, Float32(0.0), 0)
        for step in cutlass.range_constexpr(5):
            lane_sq = lane_sq + cute.arch.shuffle_sync_bfly(lane_sq, offset=1 << step)

        smem = SmemAllocator()
        warp_buf = smem.allocate_tensor(Float32, cute.make_layout((WPR,)), byte_alignment=16)
        if tidx % 32 == 0:
            warp_buf[tidx // 32] = lane_sq
        cute.arch.sync_threads()

        total_sq = Float32(0.0)
        for w in cutlass.range_constexpr(WPR):
            total_sq = total_sq + warp_buf[w]
        rstd = cute.math.rsqrt(total_sq / Float32(H) + eps, fastmath=True)

        out_row = mOut.iterator.toint() + tok64 * H * 2
        for b in cutlass.range_constexpr(NVB):
            col_bytes = Int64(b * TPR + tidx) * (VEC * 2)
            out_words = []
            for p in cutlass.range_constexpr(VEC // 2):
                y_lo = Float32(frag[2 * p, b]) * rstd * bf16x2_lo(w_all[b][p])
                y_hi = Float32(frag[2 * p + 1, b]) * rstd * bf16x2_hi(w_all[b][p])
                out_words.append(pack_bf16x2(y_lo, y_hi))
            stg_v4_u32(out_row + col_bytes, out_words)

        if const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()


DSparkHeadClose64Kernel.kernel.set_name_prefix(
    DSparkHeadClose64Kernel.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)


@functools.cache
def _compile_head_close(hidden: int, has_addend: bool, use_pdl: bool):
    m_sym = cute.sym_int()
    k = DSparkHeadClose64Kernel(hidden, 64, has_addend, use_pdl)

    def matrix(dtype, cols):
        return cute.runtime.make_fake_compact_tensor(
            dtype, (m_sym, cols), stride_order=(1, 0), assumed_align=16
        )

    return cute.compile(
        k,
        matrix(BFloat16, hidden),
        matrix(BFloat16, hidden) if has_addend else None,
        matrix(BFloat16, HC * hidden),
        matrix(Float32, HC),
        matrix(Float32, HC * HC),
        matrix(Float32, HC),
        cute.runtime.make_fake_compact_tensor(
            BFloat16, (1, hidden), stride_order=(1, 0), assumed_align=16
        ),
        matrix(BFloat16, hidden),
        Int64(0),
        Float32(1e-6),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--opt-level 2 --enable-tvm-ffi",
    )


def dspark_head_close(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    *,
    addend: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Preserve BF16 rounding at the shared add, post update and collapse boundaries."""
    m, mult, hidden = residual.shape
    assert mult == HC and residual.dtype == x.dtype == norm_weight.dtype == torch.bfloat16
    assert addend is None or addend.dtype == torch.bfloat16
    out = torch.empty_like(x.reshape(m, hidden), memory_format=torch.contiguous_format)
    if m == 0:
        return out
    fn = _compile_head_close(hidden, addend is not None, get_env_enable_pdl())
    fn(
        x.reshape(m, hidden).contiguous(),
        None if addend is None else addend.reshape(m, hidden).contiguous(),
        residual.reshape(m, HC * hidden).contiguous(),
        post_mix.reshape(m, HC).to(torch.float32).contiguous(),
        comb_mix.reshape(m, HC * HC).to(torch.float32).contiguous(),
        pre_mix.reshape(m, HC).to(torch.float32).contiguous(),
        norm_weight.contiguous().view(1, hidden),
        out,
        Int64(m),
        Float32(norm_eps),
    )
    return out
