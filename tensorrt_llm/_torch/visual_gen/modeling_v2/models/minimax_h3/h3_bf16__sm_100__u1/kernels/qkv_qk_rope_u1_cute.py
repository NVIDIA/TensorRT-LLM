# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused QKV GEMM + QK-RMSNorm + Partial RoPE kernel.

SM100 Blackwell persistent warp-specialized 2-CTA CuTe-DSL QKV+QK-Norm+RoPE
tcgen05 GEMM with fused per-head Q/K RMSNorm and split-half partial RoPE epilogue
(outputting contiguous ``(q_out, k_out, v_out)`` directly via TMA stores) in opaque
``torch.library.custom_op`` wrappers safe for ``torch.compile(fullgraph=True)``.

Uses the certified single-kernel schedule ``c2x1_gm16_clc3_noround_notail``:
  - 2x1 2-CTA cluster (7 warps, 6 AB stages, 2 acc stages, 4 C stages, 3 CLC stages),
    M-grouped rasterization ``group_m=16`` with L2 hints ``a=last``, ``b=first``, ``c=first``.
  - Packed f32x2 2-pass epilogue with factored RoPE, early TMEM release, no redundant
    FP32->BF16 pre-rounding, and OOB CTA epilogue skipping on partial tail clusters.
  - Optional fused per-head ``max_t ||q[t, h]||_2^2`` / ``max_t ||k[t, h]||_2^2``
    epilogue reduction (``qkv_qk_rope_with_norm_cute``) with zero extra HBM reads.

Tensor contracts:
    - ``x``: ``[S, 5376]`` BF16 contiguous CUDA (symbolic ``S``, zero cold-shape recompiles)
    - ``weight``: ``[21504, 5376]`` BF16 contiguous CUDA stacked ``[Q; K; V]``
    - ``weight_q``, ``weight_k``: ``[128]`` BF16 contiguous CUDA (``eps = 1e-5``)
    - ``cos``, ``sin``: ``[S, 96]`` FP32 contiguous CUDA where
      ``cos = cat([cos_half, cos_half], dim=-1)``
    - Returns ``(q_out, k_out, v_out)``, each contiguous ``[S, 7168]`` BF16 CUDA
      (zero-copy viewable as ``[1, S, 56, 128]``), plus optional ``head_norm_max`` ``[2, 56]`` FP32.
"""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version

from ...kernels.fused_rope import apply_minimax_h3_qk_norm_rope_bf16

# Problem constants (fixed by the MiniMax-H3 attention geometry).
K_DIM = 5376
NUM_HEADS = 56
HEAD_DIM = 128
HD = NUM_HEADS * HEAD_DIM  # 7168
N_QKV = 3 * HD  # 21504
ROT = 96
HALF_ROT = ROT // 2
EPS = 1e-5
DEBUG = False
AB_STAGES = 6
C_STAGES = 4  # output staging ring of (128, 32) subtiles

TILE_M = 256  # 2-CTA MMA tile M (each CTA owns 128 rows)
TILE_N = 256  # two heads per 256-col MMA tile
N_TILES_PER_REGION = HD // TILE_N  # 28 tiles of 256 cols in each of Q / K / V
NUM_N_TILES = N_QKV // TILE_N  # 84 total 256-col tiles

CLUSTER_M = 2
GROUP_M = 16

# Exact dyadic FP32 conservative scale converting sum(y_f32^2) -> upper bound on sum(bf16(y)^2).
# Supremum of (bf16(y)/y)^2 over all normal BF16 values is (258/257)^2 = 1.00779724...,
# plus <= 128 * 2^-24 FP32 reduction rounding = 1.00780493 < 1033/1024 = 1.0087890625.
# Every BF16 subnormal (|y| < 2^-126) has bf16(y)^2 == 0.0 in FP32 (since 2^-126 << 2^-75).
NORM_BF16_SAFETY_SCALE = 1033.0 / 1024.0  # 1.0087890625 (+0.88%, exact in FP32)

# L2 eviction-priority cache hints for TMA loads/stores (createpolicy encodings, fraction 1.0).
L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

# Certified SM100 QKV+QK-Norm+RoPE schedule identifier.
DEFAULT_VARIANT = "c2x1_gm16_clc3_noround_notail"


def _validate_out_head_norm_max(
    out_head_norm_max: torch.Tensor, expected_device: torch.device
) -> None:
    if out_head_norm_max.ndim != 2 or tuple(out_head_norm_max.shape) != (2, NUM_HEADS):
        raise ValueError(
            f"Expected out_head_norm_max shape (2, {NUM_HEADS}), got {tuple(out_head_norm_max.shape)}."
        )
    if out_head_norm_max.dtype != torch.float32:
        raise ValueError(
            f"Expected out_head_norm_max dtype torch.float32, got {out_head_norm_max.dtype}."
        )
    if not out_head_norm_max.is_contiguous():
        raise ValueError("out_head_norm_max must be contiguous.")
    if out_head_norm_max.device != expected_device:
        raise ValueError(
            f"out_head_norm_max device {out_head_norm_max.device} != input device {expected_device}."
        )


_CUTE_DSL_AVAILABLE = False
cute = None
cutlass = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import cutlass.utils.blackwell_helpers as sm100_utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE and cute is not None and cutlass is not None and dsl_user_op is not None:
    BF16 = cutlass.BFloat16
    F32 = cutlass.Float32

    _AB_STAGES_2X1 = AB_STAGES
    _C_STAGES_2X1 = C_STAGES

    # Partner (x16) TMEM column tiles for the rotary output subtiles s = 0, 1, 2:
    # output col j pairs with j + 48 (j < 48) or j - 48 (j >= 48).
    _PARTNER_TILES = ((3, 4), (5, 0), (1, 2))

    def _round_bf16(frag):
        frag.store(frag.load().to(BF16).to(F32))

    def _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, frag, sub):
        tRS_rC.store(tiled_copy_r2s.retile(frag).load().to(BF16))
        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, sub)])

    def _tile_coord_2x1(tile, num_m_clusters, group_m):
        tiles_per_group = group_m * NUM_N_TILES
        g = tile // tiles_per_group
        first_m = g * group_m
        gm = cutlass.min(num_m_clusters - first_m, group_m)
        r = tile - g * tiles_per_group
        m_c = first_m + r % gm
        n_t = r // gm
        return m_c, n_t

    def _clc_resp_ptr_2x1(base_ptr, stage_idx):
        return (base_ptr + stage_idx * 4).align(16)

    def _clc_next_2x1(clc_response_ptr, cluster_m):
        # CLC response: ctaid of the first CTA of the canceled cluster; tile id = x / cluster_m.
        x_idx, _, _, vld = cute.arch.clc_response(clc_response_ptr)
        cute.arch.fence_proxy("async.shared", space="cta")
        return x_idx // cluster_m, vld != 0

    @cute.jit
    def _stage_and_store_2x1(
        epi_barrier,
        is_store_warp,
        region,
        slot: cutlass.Constexpr,
        m_blk,
        n_sub,
        policy: cutlass.Constexpr,
        atom_q,
        s_q,
        g_q,
        atom_k,
        s_k,
        g_k,
        atom_v,
        s_v,
        g_v,
    ):
        cute.arch.fence_proxy("async.shared", space="cta")
        if is_store_warp:
            cute.arch.cp_async_bulk_wait_group(_C_STAGES_2X1 - 2, read=True)
        epi_barrier.arrive_and_wait()
        if is_store_warp:
            if region == 0:
                cute.copy(
                    atom_q,
                    s_q[(None, slot)],
                    g_q[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            elif region == 1:
                cute.copy(
                    atom_k,
                    s_k[(None, slot)],
                    g_k[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            else:
                cute.copy(
                    atom_v,
                    s_v[(None, slot)],
                    g_v[(None, m_blk, n_sub)],
                    cache_policy=cutlass.Int64(policy),
                )
            cute.arch.cp_async_bulk_commit_group()

    @dsl_user_op
    def _sanitize_norm_sq_f32(val, *, loc=None, ip=None):
        """Branchless PTX sanitizer: finite >=0 -> [+0.0, FLT_MAX]; NaN/+-Inf/<0 -> +Inf (0x7f800000)."""
        res = llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "{\n"
            ".reg .pred p_lo, p_hi, p_ok;\n"
            ".reg .f32 t;\n"
            "setp.ge.f32 p_lo, $1, 0f00000000;\n"
            "setp.lt.f32 p_hi, $1, 0f7F800000;\n"
            "and.pred p_ok, p_lo, p_hi;\n"
            "add.rn.f32 t, $1, 0f00000000;\n"
            "selp.f32 $0, t, 0f7F800000, p_ok;\n"
            "}",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return cutlass.Float32(res)

    @dsl_user_op
    def _red_global_max_f32_nonneg(addr, val, *, loc=None, ip=None):
        """Fire-and-forget global u32 max reduction for sanitized FP32 in [+0.0, +Inf]."""
        llvm.inline_asm(
            None,
            [
                cutlass.Int64(addr).ir_value(loc=loc, ip=ip),
                cutlass.Float32(val).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .u32 bits;\n"
            "mov.b32 bits, $1;\n"
            "and.b32 bits, bits, 0x7fffffff;\n"
            "red.global.max.u32 [$0], bits;\n"
            "}",
            "l,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def _flush_cta_head_norm_max(sNorm, mNormMax, tidx, region, nl):
        b = tidx * 4
        m01 = cute.arch.fmax(sNorm[b + 0], sNorm[b + 1])
        m23 = cute.arch.fmax(sNorm[b + 2], sNorm[b + 3])
        cta_max = cute.arch.fmax(m01, m23)
        scaled = _sanitize_norm_sq_f32(cta_max * F32(NORM_BF16_SAFETY_SCALE))
        if scaled > F32(0.0):
            _red_global_max_f32_nonneg(
                mNormMax.iterator.toint()
                + cutlass.Int64(region * NUM_HEADS + (nl * 2 + tidx)) * cutlass.Int64(4),
                scaled,
            )

    class FusedQKVNormRope2x1:
        """2x1 nsub=1 7-warp kernel (c2x1_gm16_clc3_noround_notail) with optional norm-max epilogue."""

        def __init__(
            self,
            emit_head_norm_max: bool = False,
            round_pre_norm_bf16: bool = True,
        ):
            self.acc_dtype = F32
            self.cluster_m = CLUSTER_M
            self.cluster_shape_mn = (CLUSTER_M, 1)
            self.cluster_tile_m = 128 * self.cluster_m
            self.mma_tiler = (TILE_M, TILE_N, 64)
            self.num_ab_stage = _AB_STAGES_2X1
            self.num_c_stage = _C_STAGES_2X1
            self.num_acc_stage = 2
            self.num_clc_stage = 3
            self.group_m = GROUP_M
            self.a_policy = L2_HINTS["last"]
            self.b_policy = L2_HINTS["first"]
            self.c_policy = L2_HINTS["first"]
            self.emit_head_norm_max = bool(emit_head_norm_max)
            self.round_pre_norm_bf16 = bool(round_pre_norm_bf16)
            self.epi_tile = (128, 32)
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7
            self.epilog_sync_bar_id = 1
            self.tmem_alloc_sync_bar_id = 2
            self.num_tmem_alloc_cols = 512

        @cute.jit
        def _prepare_tma_and_layouts(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            q_out: cute.Tensor,
            k_out: cute.Tensor,
            v_out: cute.Tensor,
        ):
            a_major = utils.LayoutEnum.from_tensor(x).mma_major_mode()
            b_major = utils.LayoutEnum.from_tensor(weight).mma_major_mode()
            tiled_mma = sm100_utils.make_trivial_tiled_mma(
                BF16,
                BF16,
                a_major,
                b_major,
                self.acc_dtype,
                tcgen05.CtaGroup.TWO,
                self.mma_tiler[:2],
            )
            cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
            )

            a_smem_layout_staged = sm100_utils.make_smem_layout_a(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            b_smem_layout_staged = sm100_utils.make_smem_layout_b(
                tiled_mma, self.mma_tiler, BF16, self.num_ab_stage
            )
            c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                BF16, utils.LayoutEnum.ROW_MAJOR, self.epi_tile, self.num_c_stage
            )

            a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, x, a_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, weight, b_smem_layout, self.mma_tiler, tiled_mma, cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(BF16, a_smem_layout)
            b_copy_size = cute.size_in_bytes(BF16, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * 2

            epi_smem_layout = cute.select(c_smem_layout_staged, mode=[0, 1])
            tma_atom_q, tma_tensor_q = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), q_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), k_out, epi_smem_layout, self.epi_tile
            )
            tma_atom_v, tma_tensor_v = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), v_out, epi_smem_layout, self.epi_tile
            )
            return (
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
            )

        @cute.jit
        def launch_base(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            q_out: cute.Tensor,
            k_out: cute.Tensor,
            v_out: cute.Tensor,
            stream,
        ):
            (
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
            ) = self._prepare_tma_and_layouts(x, weight, q_out, k_out, v_out)

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_cute_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                wq,
                wk,
                cos,
                sin,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
                seq_len,
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.jit
        def __call__(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            q_out: cute.Tensor,
            k_out: cute.Tensor,
            v_out: cute.Tensor,
            stream,
        ):
            self.launch_base(x, weight, wq, wk, cos, sin, q_out, k_out, v_out, stream)

        @cute.jit
        def launch_with_norm(
            self,
            x: cute.Tensor,
            weight: cute.Tensor,
            wq: cute.Tensor,
            wk: cute.Tensor,
            cos: cute.Tensor,
            sin: cute.Tensor,
            q_out: cute.Tensor,
            k_out: cute.Tensor,
            v_out: cute.Tensor,
            head_norm_max: cute.Tensor,
            stream,
        ):
            (
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
            ) = self._prepare_tma_and_layouts(x, weight, q_out, k_out, v_out)

            seq_len = x.shape[0]
            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            total_tiles = num_m_clusters * NUM_N_TILES

            self.qkv_qk_rope_norm_cute_kernel(
                tiled_mma,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_q,
                tma_tensor_q,
                tma_atom_k,
                tma_tensor_k,
                tma_atom_v,
                tma_tensor_v,
                wq,
                wk,
                cos,
                sin,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
                seq_len,
                head_norm_max,
            ).launch(
                grid=(self.cluster_m * total_tiles, 1, 1),
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def qkv_qk_rope_cute_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_atom_q: cute.CopyAtom,
            mQ: cute.Tensor,
            tma_atom_k: cute.CopyAtom,
            mK: cute.Tensor,
            tma_atom_v: cute.CopyAtom,
            mV: cute.Tensor,
            mWq: cute.Tensor,
            mWk: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            seq_len: cutlass.Int32,
        ):
            self._kernel_body(
                tiled_mma,
                tma_atom_a,
                mA,
                tma_atom_b,
                mB,
                tma_atom_q,
                mQ,
                tma_atom_k,
                mK,
                tma_atom_v,
                mV,
                mWq,
                mWk,
                mCos,
                mSin,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
                seq_len,
                None,
            )

        @cute.kernel
        def qkv_qk_rope_norm_cute_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_atom_q: cute.CopyAtom,
            mQ: cute.Tensor,
            tma_atom_k: cute.CopyAtom,
            mK: cute.Tensor,
            tma_atom_v: cute.CopyAtom,
            mV: cute.Tensor,
            mWq: cute.Tensor,
            mWk: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            seq_len: cutlass.Int32,
            mNormMax: cute.Tensor,
        ):
            self._kernel_body(
                tiled_mma,
                tma_atom_a,
                mA,
                tma_atom_b,
                mB,
                tma_atom_q,
                mQ,
                tma_atom_k,
                mK,
                tma_atom_v,
                mV,
                mWq,
                mWk,
                mCos,
                mSin,
                cluster_layout_vmnk,
                a_smem_layout_staged,
                b_smem_layout_staged,
                c_smem_layout_staged,
                seq_len,
                mNormMax,
            )

        @cute.jit
        def _kernel_body(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB: cute.Tensor,
            tma_atom_q: cute.CopyAtom,
            mQ: cute.Tensor,
            tma_atom_k: cute.CopyAtom,
            mK: cute.Tensor,
            tma_atom_v: cute.CopyAtom,
            mV: cute.Tensor,
            mWq: cute.Tensor,
            mWk: cute.Tensor,
            mCos: cute.Tensor,
            mSin: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            seq_len: cutlass.Int32,
            mNormMax,
        ):
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_q)
                cpasync.prefetch_descriptor(tma_atom_k)
                cpasync.prefetch_descriptor(tma_atom_v)

            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % 2
            is_leader_cta = mma_tile_coord_v == 0
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            tidx, _, _ = cute.arch.thread_idx()

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_clc_stage * 2]
                clc_response: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int32, 4 * self.num_clc_stage], 16
                ]

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                enable_multicast_signaling=True,
                defer_sync=True,
            ).make_participants()

            acc_pipeline = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=self.num_clc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    32 * (1 + self.cluster_m * (2 + len(self.epilogue_warp_id))),
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=self.threads_per_cta,
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=BF16,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sB = smem.allocate_tensor(
                element_type=BF16,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            sC = smem.allocate_tensor(
                element_type=BF16,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )
            sW = smem.allocate_tensor(
                element_type=F32, layout=cute.make_layout(2 * HEAD_DIM), byte_alignment=16
            )
            sNorm = None
            if cutlass.const_expr(self.emit_head_norm_max):
                sNorm = smem.allocate_tensor(
                    element_type=F32, layout=cute.make_layout(8), byte_alignment=16
                )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            # (bM, bK, RestM, RestK)
            gA = cute.local_tile(mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            # (bN, bK, RestN, RestK)
            gB = cute.local_tile(mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None))
            k_tile_cnt = cute.size(gA, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA)
            tCgB = thr_mma.partition_B(gB)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

            # Per-head norm weights staged once in SMEM as fp32: [wq | wk]
            if warp_idx < self.mma_warp_id:
                sW[tidx] = mWq[tidx].to(F32)  # pyrefly: ignore[missing-attribute]
                sW[tidx + HEAD_DIM] = mWk[tidx].to(F32)  # pyrefly: ignore[missing-attribute]

            # TMEM allocation by warp 0; every thread of the CTA syncs at this same barrier.
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            num_m_clusters = (seq_len + self.cluster_tile_m - 1) // self.cluster_tile_m
            pair_in_cluster = block_in_cluster_coord_vmnk[1]
            clc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_clc_stage
            )

            #
            # TMA producer warp
            #
            if warp_idx == self.tma_warp_id:
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_2x1(tile, num_m_clusters, self.group_m)
                    tAgA_slice = tAgA[(None, m_c * (self.cluster_m // 2) + pair_in_cluster, None)]
                    tBgB_slice = tBgB[(None, n_t, None)]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, handle.count)],
                            tAsA[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=cutlass.Int64(self.a_policy),
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, handle.count)],
                            tBsB[(None, handle.index)],
                            tma_bar_ptr=handle.barrier,
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=cutlass.Int64(self.b_policy),
                        )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    resp_r = _clc_resp_ptr_2x1(clc_response_ptr, clc_consumer_state.index)
                    tile, tile_valid = _clc_next_2x1(resp_r, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                ab_producer.tail()

            #
            # Scheduler warp: steal the next pending cluster's tile with CLC try_cancel
            #
            if warp_idx == self.sched_warp_id and cta_rank_in_cluster == 0:
                clc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.ProducerConsumer, self.num_clc_stage
                )
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    clc_pipeline.producer_acquire(clc_producer_state)
                    mbar = clc_pipeline.producer_get_barrier(clc_producer_state)
                    resp_w = _clc_resp_ptr_2x1(clc_response_ptr, clc_producer_state.index)
                    with cute.arch.elect_one():
                        cute.arch.issue_clc_query(mbar, resp_w)
                    clc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    resp_r = _clc_resp_ptr_2x1(clc_response_ptr, clc_consumer_state.index)
                    tile, tile_valid = _clc_next_2x1(resp_r, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                clc_pipeline.producer_tail(clc_producer_state)

            #
            # MMA warp
            #
            if warp_idx == self.mma_warp_id:
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if is_leader_cta:
                        peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state)
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        if is_leader_cta:
                            handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                            tile_crd = (None, None, None, handle.index)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                            handle.release()
                            peek_ab_full_status = cutlass.Boolean(1)
                            if handle.count + 1 < k_tile_cnt:
                                peek_ab_full_status = ab_consumer.try_wait()
                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    resp_r = _clc_resp_ptr_2x1(clc_response_ptr, clc_consumer_state.index)
                    tile, tile_valid = _clc_next_2x1(resp_r, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()
                acc_pipeline.producer_tail(acc_producer_state)

            #
            # Epilogue warps: TMEM -> RMEM -> (RMSNorm + RoPE) -> SMEM -> TMA store
            #
            if warp_idx < self.mma_warp_id:
                tAcc = transform_partitioned_tensor_layout(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, self.epi_tile)
                tAcc_e16 = cute.flat_divide(tAcc, (128, 16))

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
                tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
                tTR_cEpi = thr_copy_t2r.partition_D(cute.make_identity_tensor(self.epi_tile))

                copy_atom_t2r16 = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x16), self.acc_dtype
                )
                tiled_copy_t2r16 = tcgen05.make_tmem_copy(
                    copy_atom_t2r16, tAcc_e16[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r16 = tiled_copy_t2r16.get_slice(tidx)
                tTR16_tAcc = thr_copy_t2r16.partition_S(tAcc_e16)
                tTR16_c = thr_copy_t2r16.partition_D(cute.make_identity_tensor((128, 16)))

                rOwn = cute.make_rmem_tensor(tTR_cEpi.shape, F32)
                rPlo = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rPhi = cute.make_rmem_tensor(tTR16_c.shape, F32)
                rCos = cute.make_rmem_tensor((32,), F32)
                rSin = cute.make_rmem_tensor((32,), F32)

                copy_atom_r2s = sm100_utils.get_smem_store_op(
                    utils.LayoutEnum.ROW_MAJOR, BF16, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tTR_rC = cute.make_rmem_tensor(tTR_cEpi.shape, BF16)
                tRS_rC = tiled_copy_r2s.retile(tTR_rC)

                gQ = cute.local_tile(mQ, self.epi_tile, (None, None))
                gK = cute.local_tile(mK, self.epi_tile, (None, None))
                gV = cute.local_tile(mV, self.epi_tile, (None, None))
                bSG_sQ, bSG_gQ = cpasync.tma_partition(
                    tma_atom_q,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gQ, 0, 2),
                )
                bSG_sK, bSG_gK = cpasync.tma_partition(
                    tma_atom_k,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gK, 0, 2),
                )
                bSG_sV, bSG_gV = cpasync.tma_partition(
                    tma_atom_v,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gV, 0, 2),
                )

                epi_barrier = pipeline.NamedBarrier(
                    barrier_id=self.epilog_sync_bar_id, num_threads=32 * len(self.epilogue_warp_id)
                )
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                is_store_warp = warp_idx == self.epilogue_warp_id[0]

                tile = bidx // self.cluster_m
                tile_valid = cutlass.Boolean(True)
                while tile_valid:
                    m_c, n_t = _tile_coord_2x1(tile, num_m_clusters, self.group_m)
                    region = n_t // N_TILES_PER_REGION
                    nl = n_t - region * N_TILES_PER_REGION
                    cta_m_blk = (
                        m_c * (self.cluster_m // 2) + pair_in_cluster
                    ) * 2 + mma_tile_coord_v
                    row_idx = cta_m_blk * 128 + tidx
                    row_ld = cutlass.min(row_idx, seq_len - 1)
                    acc_stage = acc_consumer_state.index

                    acc_pipeline.consumer_wait(acc_consumer_state)
                    epi_region = region
                    if cta_m_blk * 128 >= seq_len:
                        epi_region = cutlass.Int32(3)
                    if epi_region < 2:
                        wbase = region * HEAD_DIM
                        cos_v = cute.logical_divide(mCos[(row_ld, None)], cute.make_layout(32))
                        sin_v = cute.logical_divide(mSin[(row_ld, None)], cute.make_layout(32))

                        # pass 1: per-head 1/rms of the projection (optional stock BF16 pre-rounding)
                        rstd = []
                        for h in cutlass.range_constexpr(2):
                            ss0 = F32(0.0)
                            ss1 = F32(0.0)
                            for c in cutlass.range_constexpr(4):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + c, acc_stage)],
                                    rOwn,
                                )
                                if cutlass.const_expr(self.round_pre_norm_bf16):
                                    _round_bf16(rOwn)
                                for i in cutlass.range_constexpr(16):
                                    v0 = rOwn[2 * i]
                                    v1 = rOwn[2 * i + 1]
                                    ss0, ss1 = cute.arch.fma_packed_f32x2(
                                        (v0, v1), (v0, v1), (ss0, ss1)
                                    )
                            rstd.append(
                                cute.math.rsqrt(
                                    (ss0 + ss1) * F32(1.0 / HEAD_DIM) + F32(EPS), fastmath=True
                                )
                            )

                        # Only 2 scalar FP32 accumulators live across Pass 2 + Pass-through
                        if cutlass.const_expr(self.emit_head_norm_max):
                            nsq_h0 = F32(0.0)
                            nsq_h1 = F32(0.0)

                        # pass 2: rotary subtiles (cols 0..95), cos/sin shared by both heads
                        for s in cutlass.range_constexpr(3):
                            cute.autovec_copy(cos_v[(None, s)], rCos)
                            cute.autovec_copy(sin_v[(None, s)], rSin)
                            if cutlass.const_expr(s < 2):
                                # Pre-negate rSin for dims j < HALF_ROT (48) once across both heads:
                                # s == 0 -> all 32 dims (16 pairs); s == 1 -> first 16 dims (8 pairs).
                                neg_one_s = F32(-1.0)
                                neg_pairs = 16 if s == 0 else 8
                                for i in cutlass.range_constexpr(neg_pairs):
                                    k = 2 * i
                                    rSin[k], rSin[k + 1] = cute.arch.mul_packed_f32x2(
                                        (rSin[k], rSin[k + 1]), (neg_one_s, neg_one_s)
                                    )
                            for h in cutlass.range_constexpr(2):
                                cute.copy(
                                    tiled_copy_t2r,
                                    tTR_tAcc[(None, None, None, 0, h * 4 + s, acc_stage)],
                                    rOwn,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][0],
                                            acc_stage,
                                        )
                                    ],
                                    rPlo,
                                )
                                cute.copy(
                                    tiled_copy_t2r16,
                                    tTR16_tAcc[
                                        (
                                            None,
                                            None,
                                            None,
                                            0,
                                            h * 8 + _PARTNER_TILES[s][1],
                                            acc_stage,
                                        )
                                    ],
                                    rPhi,
                                )
                                if cutlass.const_expr(self.round_pre_norm_bf16):
                                    _round_bf16(rOwn)
                                    _round_bf16(rPlo)
                                    _round_bf16(rPhi)
                                r = rstd[h]
                                if cutlass.const_expr(self.emit_head_norm_max):
                                    sub0 = F32(0.0)
                                    sub1 = F32(0.0)
                                r_pair = (r, r)
                                # Factored RoPE with pre-signed rSin:
                                # ((x*w)*cos + (xp*wp)*(+/-sin)) * r
                                for i in cutlass.range_constexpr(16):
                                    k = 2 * i
                                    j0 = 32 * s + k
                                    pj0 = j0 + HALF_ROT if j0 < HALF_ROT else j0 - HALF_ROT
                                    xp0 = rPlo[k] if k < 16 else rPhi[k - 16]
                                    xp1 = rPlo[k + 1] if k < 16 else rPhi[k - 15]
                                    a0, a1 = cute.arch.mul_packed_f32x2(
                                        (rOwn[k], rOwn[k + 1]),
                                        (sW[wbase + j0], sW[wbase + j0 + 1]),
                                    )
                                    b0, b1 = cute.arch.mul_packed_f32x2(
                                        (xp0, xp1),
                                        (sW[wbase + pj0], sW[wbase + pj0 + 1]),
                                    )
                                    bs0, bs1 = cute.arch.mul_packed_f32x2(
                                        (b0, b1), (rSin[k], rSin[k + 1])
                                    )
                                    t0, t1 = cute.arch.fma_packed_f32x2(
                                        (a0, a1), (rCos[k], rCos[k + 1]), (bs0, bs1)
                                    )
                                    o0, o1 = cute.arch.mul_packed_f32x2((t0, t1), r_pair)
                                    rOwn[k], rOwn[k + 1] = o0, o1
                                    if cutlass.const_expr(self.emit_head_norm_max):
                                        sub0, sub1 = cute.arch.fma_packed_f32x2(
                                            (o0, o1), (o0, o1), (sub0, sub1)
                                        )
                                if cutlass.const_expr(self.emit_head_norm_max):
                                    sub_sum = sub0 + sub1
                                    if cutlass.const_expr(h == 0):
                                        nsq_h0 = nsq_h0 + sub_sum
                                    else:
                                        nsq_h1 = nsq_h1 + sub_sum
                                _store_sub(
                                    tiled_copy_r2s,
                                    tRS_rC,
                                    tRS_sC,
                                    rOwn,
                                    (2 * s + h) % _C_STAGES_2X1,
                                )
                                _stage_and_store_2x1(
                                    epi_barrier,
                                    is_store_warp,
                                    region,
                                    (2 * s + h) % _C_STAGES_2X1,
                                    cta_m_blk,
                                    nl * 8 + h * 4 + s,
                                    self.c_policy,
                                    tma_atom_q,
                                    bSG_sQ,
                                    bSG_gQ,
                                    tma_atom_k,
                                    bSG_sK,
                                    bSG_gK,
                                    tma_atom_v,
                                    bSG_sV,
                                    bSG_gV,
                                )

                        # pass-through dims [96, 128)
                        for h in cutlass.range_constexpr(2):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, h * 4 + 3, acc_stage)],
                                rOwn,
                            )
                            if cutlass.const_expr(h == 1):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)
                            if cutlass.const_expr(self.round_pre_norm_bf16):
                                _round_bf16(rOwn)
                            r = rstd[h]
                            if cutlass.const_expr(self.emit_head_norm_max):
                                sub0 = F32(0.0)
                                sub1 = F32(0.0)
                            r_pair = (r, r)
                            for i in cutlass.range_constexpr(16):
                                k = 2 * i
                                y0, y1 = cute.arch.mul_packed_f32x2((rOwn[k], rOwn[k + 1]), r_pair)
                                o0, o1 = cute.arch.mul_packed_f32x2(
                                    (y0, y1), (sW[wbase + 96 + k], sW[wbase + 97 + k])
                                )
                                rOwn[k], rOwn[k + 1] = o0, o1
                                if cutlass.const_expr(self.emit_head_norm_max):
                                    sub0, sub1 = cute.arch.fma_packed_f32x2(
                                        (o0, o1), (o0, o1), (sub0, sub1)
                                    )
                            _store_sub(
                                tiled_copy_r2s,
                                tRS_rC,
                                tRS_sC,
                                rOwn,
                                (6 + h) % _C_STAGES_2X1,
                            )
                            # Piggyback warp-max SMEM publish right BEFORE _stage_and_store_2x1's
                            # existing epi_barrier.arrive_and_wait() -> zero extra barriers.
                            if cutlass.const_expr(self.emit_head_norm_max):
                                if cutlass.const_expr(h == 0):
                                    row_nsq = nsq_h0 + (sub0 + sub1)
                                else:
                                    row_nsq = nsq_h1 + (sub0 + sub1)
                                row_safe = F32(0.0)
                                if row_idx < seq_len:
                                    row_safe = _sanitize_norm_sq_f32(row_nsq)
                                wmax = cute.arch.warp_reduction(row_safe, cute.arch.fmax)
                                if tidx % 32 == 0:
                                    sNorm[h * 4 + warp_idx] = wmax
                            _stage_and_store_2x1(
                                epi_barrier,
                                is_store_warp,
                                region,
                                (6 + h) % _C_STAGES_2X1,
                                cta_m_blk,
                                nl * 8 + h * 4 + 3,
                                self.c_policy,
                                tma_atom_q,
                                bSG_sQ,
                                bSG_gQ,
                                tma_atom_k,
                                bSG_sK,
                                bSG_gK,
                                tma_atom_v,
                                bSG_sV,
                                bSG_gV,
                            )

                        # Both h=0 (sNorm[0..3]) and h=1 (sNorm[4..7]) are now barrier-visible across
                        # all 4 epilogue warps. Issue at most 2 fire-and-forget red.global.max.u32
                        # instructions from warp 0 (tidx == 0 -> head 2*nl, tidx == 1 -> head 2*nl+1).
                        if cutlass.const_expr(self.emit_head_norm_max):
                            if tidx < 2:
                                _flush_cta_head_norm_max(sNorm, mNormMax, tidx, region, nl)
                    elif epi_region == 2:
                        for sub in cutlass.range_constexpr(8):
                            cute.copy(
                                tiled_copy_t2r,
                                tTR_tAcc[(None, None, None, 0, sub, acc_stage)],
                                rOwn,
                            )
                            if cutlass.const_expr(sub == 7):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipeline.consumer_release(acc_consumer_state)
                            _store_sub(tiled_copy_r2s, tRS_rC, tRS_sC, rOwn, sub % _C_STAGES_2X1)
                            _stage_and_store_2x1(
                                epi_barrier,
                                is_store_warp,
                                region,
                                sub % _C_STAGES_2X1,
                                cta_m_blk,
                                nl * 8 + sub,
                                self.c_policy,
                                tma_atom_q,
                                bSG_sQ,
                                bSG_gQ,
                                tma_atom_k,
                                bSG_sK,
                                bSG_gK,
                                tma_atom_v,
                                bSG_sV,
                                bSG_gV,
                            )
                    else:
                        # Out-of-bounds CTA 1 on partial tail cluster: skip all TMEM loads,
                        # RMSNorm/RoPE, R2S, and TMA stores; release TMEM immediately.
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_consumer_state)

                    acc_consumer_state.advance()
                    clc_pipeline.consumer_wait(clc_consumer_state)
                    resp_r = _clc_resp_ptr_2x1(clc_response_ptr, clc_consumer_state.index)
                    tile, tile_valid = _clc_next_2x1(resp_r, self.cluster_m)
                    clc_pipeline.consumer_release(clc_consumer_state)
                    clc_consumer_state.advance()

                if warp_idx == self.epilogue_warp_id[0]:
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                epi_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    FusedQKVNormRope2x1.qkv_qk_rope_cute_kernel.set_name_prefix(
        FusedQKVNormRope2x1.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    FusedQKVNormRope2x1.qkv_qk_rope_norm_cute_kernel.set_name_prefix(
        FusedQKVNormRope2x1.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


_cache = {}
_compile_count = 0


def get_compile_count() -> int:
    """Return total CuTe-DSL kernel compilations performed in this process."""
    return _compile_count


def qkv_qk_rope_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL fused QKV+QK-Norm+RoPE kernel can run."""
    return _CUTE_DSL_AVAILABLE and torch.cuda.is_available() and get_sm_version() >= 100


def _ensure_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 15) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled(
    device: torch.device,
    *,
    emit_head_norm_max: bool = False,
    round_pre_norm_bf16: bool = True,
):
    global _compile_count
    emit_flag = bool(emit_head_norm_max)
    round_flag = bool(round_pre_norm_bf16)
    key = (device.index, emit_flag, round_flag)
    fn = _cache.get(key)
    if fn is None:
        with torch.cuda.device(device):
            s_sym = cute.sym_int()
            x_f = make_fake_compact_tensor(
                BF16, (s_sym, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            w_f = make_fake_compact_tensor(
                BF16, (N_QKV, K_DIM), stride_order=(1, 0), assumed_align=16
            )
            wq_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            wk_f = make_fake_compact_tensor(BF16, (HEAD_DIM,), assumed_align=16)
            cos_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            sin_f = make_fake_compact_tensor(
                F32, (s_sym, ROT), stride_order=(1, 0), assumed_align=16
            )
            q_f = make_fake_compact_tensor(BF16, (s_sym, HD), stride_order=(1, 0), assumed_align=16)
            k_f = make_fake_compact_tensor(BF16, (s_sym, HD), stride_order=(1, 0), assumed_align=16)
            v_f = make_fake_compact_tensor(BF16, (s_sym, HD), stride_order=(1, 0), assumed_align=16)
            stream = make_fake_stream(use_tvm_ffi_env_stream=True)
            if emit_flag:
                op = FusedQKVNormRope2x1(emit_head_norm_max=True, round_pre_norm_bf16=round_flag)
                norm_f = make_fake_compact_tensor(
                    F32, (2, NUM_HEADS), stride_order=(1, 0), assumed_align=4
                )
                fn = cute.compile(
                    op.launch_with_norm,
                    x_f,
                    w_f,
                    wq_f,
                    wk_f,
                    cos_f,
                    sin_f,
                    q_f,
                    k_f,
                    v_f,
                    norm_f,
                    stream,
                    options="--enable-tvm-ffi",
                )
            else:
                op = FusedQKVNormRope2x1(emit_head_norm_max=False, round_pre_norm_bf16=round_flag)
                fn = cute.compile(
                    op.launch_base,
                    x_f,
                    w_f,
                    wq_f,
                    wk_f,
                    cos_f,
                    sin_f,
                    q_f,
                    k_f,
                    v_f,
                    stream,
                    options="--enable-tvm-ffi",
                )
            _cache[key] = fn
            _compile_count += 1
    return fn


def _compute_ref_head_norm_max(
    q_out: torch.Tensor, k_out: torch.Tensor, out_head_norm_max: torch.Tensor
) -> None:
    """Exact NaN/Inf-safe per-head max ||q||_2^2 / ||k||_2^2 into ``out_head_norm_max`` ``(2, 56)``."""
    seq_len = q_out.shape[0]
    if seq_len == 0:
        out_head_norm_max.zero_()
        return
    q_sq = q_out.view(seq_len, NUM_HEADS, HEAD_DIM).float().square().sum(dim=-1)
    k_sq = k_out.view(seq_len, NUM_HEADS, HEAD_DIM).float().square().sum(dim=-1)
    q_sq = torch.where(torch.isfinite(q_sq), q_sq, torch.full_like(q_sq, float("inf")))
    k_sq = torch.where(torch.isfinite(k_sq), k_sq, torch.full_like(k_sq, float("inf")))
    out_head_norm_max[0].copy_(q_sq.amax(dim=0))
    out_head_norm_max[1].copy_(k_sq.amax(dim=0))


@torch.no_grad()
def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    *,
    out_head_norm_max: torch.Tensor | None = None,
    zero_out_head_norm_max: bool = True,
    round_pre_norm_bf16: bool = True,
) -> None:
    """Execute the compiled CuTe-DSL fused QKV+QK-Norm+RoPE kernel into preallocated outputs.

    When ``out_head_norm_max`` (shape ``(2, 56)``, contiguous ``float32`` CUDA) is provided,
    also writes conservative per-head ``max_t ||q[t, h]||_2^2`` (row 0) and
    ``max_t ||k[t, h]||_2^2`` (row 1) directly from epilogue registers with zero extra HBM reads.
    ``round_pre_norm_bf16=True`` (default) matches stock BF16 projection rounding;
    ``round_pre_norm_bf16=False`` is opt-in for the SM100 BF16 u1 target.
    """
    want_fused_norm = out_head_norm_max is not None
    if want_fused_norm:
        _validate_out_head_norm_max(out_head_norm_max, x.device)
        if zero_out_head_norm_max:
            out_head_norm_max.zero_()

    with torch.cuda.device(x.device):
        fn = _get_compiled(
            x.device,
            emit_head_norm_max=want_fused_norm,
            round_pre_norm_bf16=round_pre_norm_bf16,
        )
        if want_fused_norm:
            fn(x, weight, weight_q, weight_k, cos, sin, q_out, k_out, v_out, out_head_norm_max)
        else:
            fn(x, weight, weight_q, weight_k, cos, sin, q_out, k_out, v_out)


def _fallback_qkv_qk_epilogue(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qkv = F.linear(x, weight).contiguous()
    seq_len = x.shape[0]
    qkv_3d = qkv.view(1, seq_len, N_QKV)
    v_out = qkv[:, 2 * HD :].contiguous()
    q_3d, k_3d = apply_minimax_h3_qk_norm_rope_bf16(
        qkv_3d,
        weight_q.contiguous(),
        weight_k.contiguous(),
        cos,
        sin,
        EPS,
        NUM_HEADS,
        HEAD_DIM,
    )
    return q_3d.view(seq_len, HD), k_3d.view(seq_len, HD), v_out


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_qkv_qk_rope_with_norm_cute_u1",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def qkv_qk_rope_with_norm_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stateless ``torch.compile(fullgraph=True)``-safe custom op returning ``(q, k, v, head_norm_max)``.

    ``head_norm_max`` has shape ``(2, 56)``, dtype ``torch.float32``, contiguous on ``x.device``:
      - ``head_norm_max[0, h]``: conservative upper bound on ``max_{0 <= t < S} ||q[t, h]||_2^2``
      - ``head_norm_max[1, h]``: conservative upper bound on ``max_{0 <= t < S} ||k[t, h]||_2^2``
    """
    if x.ndim != 2 or x.shape[1] != K_DIM:
        raise ValueError(f"Expected x [S, {K_DIM}], got {tuple(x.shape)}.")
    if weight.shape != (N_QKV, K_DIM):
        raise ValueError(f"Expected weight [{N_QKV}, {K_DIM}], got {tuple(weight.shape)}.")
    seq_len = x.shape[0]
    head_norm_max = torch.zeros((2, NUM_HEADS), dtype=torch.float32, device=x.device)
    if seq_len == 0:
        return (
            torch.empty((0, HD), dtype=x.dtype, device=x.device),
            torch.empty((0, HD), dtype=x.dtype, device=x.device),
            torch.empty((0, HD), dtype=x.dtype, device=x.device),
            head_norm_max,
        )
    if (
        _CUTE_DSL_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and weight_q.is_cuda
        and weight_k.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and weight.device == x.device
        and weight_q.device == x.device
        and weight_k.device == x.device
        and cos.device == x.device
        and sin.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight_q.dtype == torch.bfloat16
        and weight_k.dtype == torch.bfloat16
        and weight_q.shape == (HEAD_DIM,)
        and weight_k.shape == (HEAD_DIM,)
        and cos.shape == (seq_len, ROT)
        and sin.shape == (seq_len, ROT)
        and torch.cuda.get_device_capability(x.device)[0] >= 10
    ):
        x_c = _ensure_aligned_contiguous(x)
        w_c = _ensure_aligned_contiguous(weight)
        wq_c = _ensure_aligned_contiguous(weight_q)
        wk_c = _ensure_aligned_contiguous(weight_k)
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        cos_c = _ensure_aligned_contiguous(cos_f32)
        sin_c = _ensure_aligned_contiguous(sin_f32)
        q_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
        k_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
        v_out = torch.empty((seq_len, HD), dtype=torch.bfloat16, device=x_c.device)
        run(
            x_c,
            w_c,
            wq_c,
            wk_c,
            cos_c,
            sin_c,
            q_out,
            k_out,
            v_out,
            out_head_norm_max=head_norm_max,
            zero_out_head_norm_max=False,
            round_pre_norm_bf16=False,
        )
        return q_out, k_out, v_out, head_norm_max
    q_out, k_out, v_out = _fallback_qkv_qk_epilogue(x, weight, weight_q, weight_k, cos, sin)
    _compute_ref_head_norm_max(q_out, k_out, head_norm_max)
    return q_out, k_out, v_out, head_norm_max


@qkv_qk_rope_with_norm_cute.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = x.shape[0]
    return (
        x.new_empty((seq_len, HD)),
        x.new_empty((seq_len, HD)),
        x.new_empty((seq_len, HD)),
        x.new_empty((2, NUM_HEADS), dtype=torch.float32),
    )


__all__ = [
    "AB_STAGES",
    "CLUSTER_M",
    "C_STAGES",
    "DEBUG",
    "DEFAULT_VARIANT",
    "EPS",
    "GROUP_M",
    "HALF_ROT",
    "HD",
    "HEAD_DIM",
    "K_DIM",
    "L2_HINTS",
    "NORM_BF16_SAFETY_SCALE",
    "NUM_HEADS",
    "NUM_N_TILES",
    "N_QKV",
    "N_TILES_PER_REGION",
    "ROT",
    "TILE_M",
    "TILE_N",
    "get_compile_count",
    "qkv_qk_rope_cute_available",
    "qkv_qk_rope_with_norm_cute",
    "run",
]
