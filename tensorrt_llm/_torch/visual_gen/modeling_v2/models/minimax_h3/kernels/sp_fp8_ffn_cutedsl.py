# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused static-FP8 FFN Gate+Up+SwiGLU+FP8-Quant kernel.

Computes static-FP8 FFN ``gate_up_proj + SwiGLU + static FP8 quant`` on the 42 FP8
transformer blocks:
  [M, 5376] FP8 E4M3FN x [28672, 5376]^T FP8 E4M3FN -> SwiGLU -> [M, 14336] FP8 E4M3FN
with per-tensor FP32 ``scale_a`` (``gate_up_proj.input_scale``), ``scale_b``
(``gate_up_proj.weight_scale``), and ``down_scale`` (``down_proj.input_scale``).

Architecture (v1 — 2-CTA ``tcgen05`` FP8 MMA + preferred 4x1 cluster TMA B-multicast
                  + ``nsub=2`` A-collector reuse + 4 epilogue warp groups):
  - Weight ``[28672, 5376]`` (stacked ``[gate; up]``) is viewed through a hierarchical N
    mode ``((128, 2, 112), 5376, 1)`` so every 256-wide MMA N tile computes 128 ``gate``
    columns in TMEM ``[0, 128)`` and the matching 128 ``up`` columns in TMEM ``[128, 256)``.
  - 2-CTA Blackwell ``tcgen05.mma.cta_group::2.kind::f8f6f4`` with ``TILE=(256, 256, 128)``
    (``K_DIM=5376 = 42 * 128`` exact K-tiles), preferred ``cluster=(4, 1, 1)`` (fallback
    ``(2, 1, 1)``) giving 37 exact 4-CTA clusters on 148-SM GB200 (100% SM utilization) and
    ``74 * 56 / 37 = 112.000`` exact waves at ``M=37757`` with 2x TMA multicast on weights
    and 2x SMEM + tensor-core collector reuse on activations across ``nsub=2`` N-tiles.
  - 4 epilogue warp groups (16 warps) apply combined FP32 ``alpha = scale_a * scale_b``,
    packed ``cvt.rn.bf16x2.f32`` pre-activation BF16 rounding (matching stock cuBLAS BF16
    pre-activation parity), FP32 ``silu(gate) * up`` via MUFU ``ex2`` + 3 Newton reciprocal
    steps, multiply by ``inv_down_scale = 1.0 / down_scale``, pack via hardware
    ``cvt.rn.satfinite.e4m3x2.f32`` (saturating to ``[-448, 448]``), and TMA-store
    ``[M, 14336]`` FP8 directly — eliminating the 2.165 GB BF16 intermediate.
  - Wrapped in opaque ``torch.library.custom_op("trtllm::minimax_h3_sp_fp8_ffn_cutedsl")``
    safe for ``torch.compile``, accepting both pre-quantized ``float8_e4m3fn`` and
    ``bfloat16`` inputs.
"""

import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

from ....catalog.quantization.fp8_quantize import native_static_fp8_per_tensor_quantize

# Problem constants (fixed by the MiniMax-H3 FFN geometry).
K_DIM = 5376
I_DIM = 14336
N_DIM = 2 * I_DIM
# Keep gridDim.z = ceil(rows / 512) * 56 <= 65535 (CUDA uint16 gridDim.z cap).
_MAX_ROWS_PER_LAUNCH = 1170 * 512  # 599,040 rows -> gridDim.z <= 65,520

LOG2E = 1.4426950408889634

# L2 eviction-priority cache hints for TMA loads/stores (createpolicy encodings).
L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

# Tuning knobs for H3 FP8 FFN (M=37757, K=5376, I=14336 on 148-SM GB200):
#   - preferred_cluster_mn=(4, 1) with fallback (2, 1): 37 exact 4-CTA clusters, 2x B multicast
#   - nsub=2 + a_collector=True: 2x A SMEM & collector reuse -> effective 512x512 cluster tile
#   - group_n=14: 4 groups of 14 N-tiles (38.5 MB W panel pinned in L2 with b_hint="last")
#   - a_hint="first": stream X tiles without evicting resident weight panel
#   - epi_groups=4, epi_n=32: 4-way epilogue parallelism (128x32 FP8 TMA store tiles)
CONFIG = dict(
    cluster_shape_mn=(2, 1),
    preferred_cluster_mn=(4, 1),
    nsub=2,
    epi_groups=4,
    a_collector=True,
    group_n=14,
    a_hint="first",
    b_hint="last",
    epi_n=32,
    mma_inst_tile_k=4,
)

_CUTE_DSL_AVAILABLE = False
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.experimental import primitives as prims
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.blackwell_helpers import get_smem_store_op, get_tmem_load_op

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE:
    FP8 = cutlass.Float8E4M3FN
    FP32 = cutlass.Float32
    U8 = cutlass.Uint8

    @dsl_user_op
    def _round_bf16x2(a, b, *, loc=None, ip=None):
        """Round two fp32 values to bf16 (RNE, one packed cvt); return them widened to fp32."""
        packed = llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        lo = llvm.inline_asm(
            T.f32(),
            [packed],
            "{\n.reg .b32 t;\nshl.b32 t, $1, 16;\nmov.b32 $0, t;\n}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        hi = llvm.inline_asm(
            T.f32(),
            [packed],
            "{\n.reg .b32 t;\nand.b32 t, $1, 0xffff0000;\nmov.b32 $0, t;\n}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return cutlass.Float32(lo), cutlass.Float32(hi)

    @dsl_user_op
    def _cvt_f32x4_to_e4m3x4(a0, a1, a2, a3, *, loc=None, ip=None):
        """Convert 4 fp32 values to 4 packed satfinite fp8 e4m3fn bytes in a little-endian i32."""
        packed = llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
                cutlass.Float32(a2).ir_value(loc=loc, ip=ip),
                cutlass.Float32(a3).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b16 lo, hi;\n"
            "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n"
            "mov.b32 $0, {lo, hi};\n"
            "}",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
        return cutlass.Int32(packed)

    def _regroup_mma_modes(tensor):
        """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    class Fp8GateUpSwiGLU:
        """Persistent warp-specialized 2-CTA tcgen05 FP8 GEMM + SwiGLU + static FP8 quant."""

        def __init__(
            self,
            cluster_shape_mn=(2, 1),
            preferred_cluster_mn=None,
            nsub=1,
            epi_groups=1,
            hold=0,
            a_collector=False,
            group_n=14,
            group_m=0,
            a_hint=None,
            b_hint=None,
            epi_n=32,
            mma_inst_tile_k=4,
        ):
            self.acc_dtype = FP32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, 256)
            self.half_n = self.mma_tiler_mn[1] // 2  # 128 output columns per MMA tile
            self.cluster_shape_mn = cluster_shape_mn
            self.preferred_cluster_mn = preferred_cluster_mn
            self.slot_m = (preferred_cluster_mn or cluster_shape_mn)[0]
            self.nsub = nsub
            self.hold = hold
            self.a_collector = a_collector
            assert self.slot_m % cluster_shape_mn[0] == 0 and cluster_shape_mn[1] == 1
            self.group_n = group_n
            self.group_m = group_m
            self.a_hint = a_hint
            self.b_hint = b_hint
            self.epi_n = epi_n
            self.mma_inst_tile_k = mma_inst_tile_k
            self.arch = "sm_100"

            self.occupancy = 1
            self.epi_groups = epi_groups
            assert epi_groups in (1, 2, 4)
            self.epilogue_warp_id = (0, 1, 2, 3) + tuple(range(6, 6 + 4 * (epi_groups - 1)))
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6 + 4 * (epi_groups - 1)
            self.threads_per_cta = 32 * (3 + len(self.epilogue_warp_id))
            self.epilog_sync_bar_id = (1, 3, 4, 5)
            self.tmem_alloc_sync_bar_id = 2
            self.smem_capacity = 232448

        def _setup_attributes(self):
            self.tiled_mma = utils.sm100.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_mn,
            )
            tiled_mma = self.tiled_mma
            mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])  # 32 for FP8
            self.mma_tiler = (
                self.mma_tiler_mn[0],
                self.mma_tiler_mn[1],
                mma_inst_shape_k * self.mma_inst_tile_k,  # 128 for FP8
            )
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            # Output tile per CTA: (128 rows, 128 FP8 cols)
            self.out_cta_tile = (self.cta_tile_shape_mnk[0], self.half_n)

            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.pref_cluster_layout_vmnk = None
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                self.pref_cluster_layout_vmnk = cute.tiled_divide(
                    cute.make_layout((*self.preferred_cluster_mn, 1)),
                    (tiled_mma.thr_id.shape,),
                )

            # Epilogue subtile over the accumulator / FP8 output: (128, epi_n)
            self.epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )

            # Stage counts: TMEM holds num_acc_stage * nsub accumulators of 256 fp32 columns.
            self.num_acc_stage = 2 if self.nsub == 1 else 1
            assert self.num_acc_stage * self.nsub * self.mma_tiler_mn[1] <= 512
            a_smem_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
            b_smem_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
            ab_bytes = cute.size_in_bytes(
                self.a_dtype, a_smem_one
            ) + self.nsub * cute.size_in_bytes(self.b_dtype, b_smem_one)
            c_smem_one = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, 1
            )
            c_bytes = cute.size_in_bytes(self.c_dtype, c_smem_one)
            reserved = 1024
            num_c_stage = 2
            self.num_ab_stage = (self.smem_capacity - reserved - num_c_stage * c_bytes) // ab_bytes
            num_c_stage += (
                self.smem_capacity - reserved - num_c_stage * c_bytes - self.num_ab_stage * ab_bytes
            ) // c_bytes
            self.num_c_stage = num_c_stage - num_c_stage % self.epi_groups

            self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(
                tiled_mma, self.mma_tiler, self.a_dtype, self.num_ab_stage
            )
            self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(
                tiled_mma, self.mma_tiler, self.b_dtype, self.num_ab_stage
            )
            self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
            )

            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage * self.nsub)
            )
            self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch=self.arch)

        @cute.jit
        def __call__(
            self,
            mX_bytes: cute.Tensor,  # (S, K) Uint8 view of FP8 E4M3FN
            mW_bytes: cute.Tensor,  # (2I, K) Uint8 view of FP8 E4M3FN
            mScaleA: cute.Tensor,  # (1,) FP32
            mScaleB: cute.Tensor,  # (1,) FP32
            mDownScale: cute.Tensor,  # (1,) FP32
            mOut_bytes: cute.Tensor,  # (S, I) Uint8 view of FP8 E4M3FN
            stream,
        ):
            S = mX_bytes.shape[0]
            K = K_DIM
            inter_dim = I_DIM
            H = self.half_n
            # (M, K, L) FP8 E4M3FN
            a = cute.make_tensor(
                cute.recast_ptr(mX_bytes.iterator, dtype=FP8),
                cute.make_layout((S, K, 1), stride=(K, 1, 0)),
            )
            # ((H, 2, inter_dim/H), K, L) FP8 E4M3FN: 128 gate rows + matching 128 up rows
            b = cute.make_tensor(
                cute.recast_ptr(mW_bytes.iterator, dtype=FP8),
                cute.make_layout(
                    ((H, 2, inter_dim // H), K, 1),
                    stride=((K, inter_dim * K, H * K), 1, 0),
                ),
            )
            # (M, inter_dim, L) Uint8 raw FP8 E4M3FN bytes
            c = cute.make_tensor(
                mOut_bytes.iterator,
                cute.make_layout((S, inter_dim, 1), stride=(inter_dim, 1, 0)),
            )

            self.a_dtype = FP8
            self.b_dtype = FP8
            self.c_dtype = U8
            self.a_major_mode = tcgen05.OperandMajorMode.K
            self.b_major_mode = tcgen05.OperandMajorMode.K
            self.c_layout = utils.LayoutEnum.ROW_MAJOR

            self._setup_attributes()
            tiled_mma = self.tiled_mma
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)

            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            def make_ab_atoms(cluster_mn, cluster_layout_vmnk):
                a_op = utils.sm100.cluster_shape_to_tma_atom_A(cluster_mn, tiled_mma.thr_id)
                atom_a, tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                    a_op,
                    a,
                    a_smem_layout,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                b_op = utils.sm100.cluster_shape_to_tma_atom_B(cluster_mn, tiled_mma.thr_id)
                atom_b, tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                    b_op,
                    b,
                    b_smem_layout,
                    self.mma_tiler,
                    tiled_mma,
                    cluster_layout_vmnk.shape,
                )
                return atom_a, tensor_a, atom_b, tensor_b

            tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = make_ab_atoms(
                self.cluster_shape_mn, self.cluster_layout_vmnk
            )
            tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = (
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
            )
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = make_ab_atoms(
                    self.preferred_cluster_mn, self.pref_cluster_layout_vmnk
                )
            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + self.nsub * b_copy_size) * atom_thr_size

            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
            )

            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            num_n_tiles = inter_dim // H // self.nsub
            assert num_n_tiles * H * self.nsub == inter_dim and num_n_tiles % self.group_n == 0
            num_slot_tiles = num_m_clusters * num_n_tiles
            grid = (self.slot_m, 1, num_slot_tiles)

            kernel_obj = self.h3_sp_fp8_ffn_cutedsl_gemm(
                tiled_mma,
                tma_atom_a_p,
                tma_tensor_a_p,
                tma_atom_b_p,
                tma_tensor_b_p,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_c,
                tma_tensor_c,
                mScaleA,
                mScaleB,
                mDownScale,
                self.pref_cluster_layout_vmnk
                if self.preferred_cluster_mn is not None
                else self.cluster_layout_vmnk,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                num_m_clusters,
            )
            if cutlass.const_expr(self.preferred_cluster_mn is not None):
                kernel_obj.launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.preferred_cluster_mn, 1),
                    fallback_cluster=(*self.cluster_shape_mn, 1),
                    stream=stream,
                    smem_merge_branch_allocs=True,
                )
            else:
                kernel_obj.launch(
                    grid=grid,
                    block=[self.threads_per_cta, 1, 1],
                    cluster=(*self.cluster_shape_mn, 1),
                    stream=stream,
                )

        @cute.jit
        def _clc_next(self, clc_pipeline, clc_state, clc_response_ptr, rank):
            clc_pipeline.consumer_wait(clc_state)
            rx, _, rz, vld = cute.arch.clc_response(clc_response_ptr)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + rank, rz, vld != 0, clc_state

        def _tile_mn(self, tile_idx, num_m_clusters):
            num_n_tiles = I_DIM // self.half_n // self.nsub
            if cutlass.const_expr(self.group_m > 0):
                gsz = self.group_m * num_n_tiles
                grp = tile_idx // gsz
                r = tile_idx - grp * gsz
                gm = cutlass.min(self.group_m, num_m_clusters - grp * self.group_m)
                n_t = r // gm
                m_cl = grp * self.group_m + (r - n_t * gm)
            else:
                gsz = num_m_clusters * self.group_n
                grp = tile_idx // gsz
                r = tile_idx - grp * gsz
                m_cl = r // self.group_n
                n_t = grp * self.group_n + (r - m_cl * self.group_n)
            return m_cl, n_t

        @cute.kernel
        def h3_sp_fp8_ffn_cutedsl_gemm(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a_p: cute.CopyAtom,
            mA_mkl_p: cute.Tensor,
            tma_atom_b_p: cute.CopyAtom,
            mB_nkl_p: cute.Tensor,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            mScaleA: cute.Tensor,
            mScaleB: cute.Tensor,
            mDownScale: cute.Tensor,
            pref_cluster_layout_vmnk: cute.Layout,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
        ):
            if cutlass.const_expr(self.preferred_cluster_mn is None):
                self._body(
                    tiled_mma,
                    tma_atom_a,
                    mA_mkl,
                    tma_atom_b,
                    mB_nkl,
                    tma_atom_c,
                    mC_mnl,
                    mScaleA,
                    mScaleB,
                    mDownScale,
                    cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    num_m_clusters,
                    self.cluster_shape_mn,
                )
            else:
                cbdim_x, cbdim_y, cbdim_z = cute.arch.block_in_cluster_dim()
                if cbdim_x == self.preferred_cluster_mn[0]:
                    self._body(
                        tiled_mma,
                        tma_atom_a_p,
                        mA_mkl_p,
                        tma_atom_b_p,
                        mB_nkl_p,
                        tma_atom_c,
                        mC_mnl,
                        mScaleA,
                        mScaleB,
                        mDownScale,
                        pref_cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        num_m_clusters,
                        self.preferred_cluster_mn,
                    )
                else:
                    self._body(
                        tiled_mma,
                        tma_atom_a,
                        mA_mkl,
                        tma_atom_b,
                        mB_nkl,
                        tma_atom_c,
                        mC_mnl,
                        mScaleA,
                        mScaleB,
                        mDownScale,
                        cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        num_m_clusters,
                        self.cluster_shape_mn,
                    )

        @cute.jit
        def _body(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            mScaleA: cute.Tensor,
            mScaleB: cute.Tensor,
            mDownScale: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
            cluster_shape_mn: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_c)

            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

            bidx, _, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
            is_leader_cta = mma_tile_coord_v == 0
            pairs_per_slot = self.slot_m // cute.size(tiled_mma.thr_id.shape)
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, max(self.num_acc_stage, self.nsub) * 2
                ]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

            smem = utils.SmemAllocator()
            storage = smem.allocate(SharedStorage)

            ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Warp)
            ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=ab_pipeline_producer_group,
                consumer_group=ab_pipeline_consumer_group,
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
                enable_multicast_signaling=True,
                defer_sync=True,
            ).make_participants()

            acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
            num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
            acc_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_acc_consumer_threads
            )
            acc_pipes = []
            for j in cutlass.range_constexpr(1 if self.nsub == 1 else self.nsub):
                acc_pipes.append(
                    pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.acc_full_mbar_ptr.data_ptr() + 2 * j,
                        num_stages=self.num_acc_stage,
                        producer_group=acc_pipeline_producer_group,
                        consumer_group=acc_pipeline_consumer_group,
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                )

            cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
            num_role_warps = 2 + len(self.epilogue_warp_id)
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=1,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * (1 + cluster_size * num_role_warps)
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
            )
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buf.ptr,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.epilogue_warp_id[0],
                is_two_cta=use_2cta_instrs,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )

            pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

            sA = smem.allocate_tensor(
                element_type=self.a_dtype,
                layout=a_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=a_smem_layout_staged.inner,
            )
            sBs = [
                smem.allocate_tensor(
                    element_type=self.b_dtype,
                    layout=b_smem_layout_staged.outer,
                    byte_alignment=128,
                    swizzle=b_smem_layout_staged.inner,
                )
                for _ in range(self.nsub)
            ]
            sC = smem.allocate_tensor(
                element_type=self.c_dtype,
                layout=c_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=c_smem_layout_staged.inner,
            )

            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )

            gA_mkl = cute.local_tile(
                mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB_nkl = cute.local_tile(
                mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            k_tile_cnt = cute.size(gA_mkl, mode=[3])

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA_mkl)
            tCgB = thr_mma.partition_B(gB_nkl)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
            tBsBs = []
            tBgB = None
            for j in cutlass.range_constexpr(self.nsub):
                tBsB_j, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sBs[j], 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
                tBsBs.append(tBsB_j)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrBs = [tiled_mma.make_fragment_B(sBs[j]) for j in range(self.nsub)]
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage * self.nsub)
            )

            pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)

            tmem.allocate(self.num_tmem_alloc_cols)
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            # ------------------------------------------------------------------
            # CLC scheduler warp
            # ------------------------------------------------------------------
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, 1
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar_addr = clc_pipeline.producer_get_barrier(clc_prod_state)
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar_addr, clc_response_ptr)
                        clc_prod_state.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            # ------------------------------------------------------------------
            # TMA load warp
            # ------------------------------------------------------------------
            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                    mma_tile_coord_mnl = (m_cl * pairs_per_slot + pair_in_slot, n_t, 0)
                    tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                    tBgB_slices = [
                        tBgB[(None, n_t * self.nsub + j, None, mma_tile_coord_mnl[2])]
                        for j in range(self.nsub)
                    ]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()

                    for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        if cutlass.const_expr(self.a_hint is None):
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, handle.count)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, handle.count)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                                cache_policy=cutlass.Int64(L2_HINTS[self.a_hint]),
                            )
                        for j in cutlass.range_constexpr(self.nsub):
                            if cutlass.const_expr(self.b_hint is None):
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, handle.count)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, handle.count)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                    cache_policy=cutlass.Int64(L2_HINTS[self.b_hint]),
                                )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()

                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )

                ab_producer.tail()

            # ------------------------------------------------------------------
            # MMA warp (2-CTA tcgen05 FP8 F8F6F4 MMA + A-collector reuse)
            # ------------------------------------------------------------------
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                if cutlass.const_expr(self.nsub == 1):
                    acc_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        tCtAcc0 = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                        ab_consumer.reset()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if is_leader_cta:
                            peek_ab_full_status = ab_consumer.try_wait()
                            acc_pipes[0].producer_acquire(acc_producer_state)

                        for k_tile in range(k_tile_cnt):
                            if is_leader_cta:
                                handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                tile_crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc0,
                                    tCrA[tile_crd],
                                    tCrBs[0][tile_crd],
                                    tCtAcc0,
                                )
                                handle.release()
                                peek_ab_full_status = cutlass.Boolean(1)
                                if handle.count + 1 < k_tile_cnt:
                                    peek_ab_full_status = ab_consumer.try_wait()

                        if is_leader_cta:
                            acc_pipes[0].producer_commit(acc_producer_state)
                        acc_producer_state.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    acc_pipes[0].producer_tail(acc_producer_state)

                if cutlass.const_expr(self.nsub == 2):
                    P = self.hold if self.hold > 0 else self.num_ab_stage
                    assert P <= self.num_ab_stage and k_tile_cnt >= 2 * P
                    accs = [tCtAcc_base[(None, None, None, j)] for j in range(2)]
                    if cutlass.const_expr(self.a_collector):
                        stage_bytes_a = cute.size_in_bytes(
                            self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                        )
                        stage_bytes_b = cute.size_in_bytes(
                            self.b_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0))
                        )
                        kphase_bytes = cute.size(tiled_mma.shape_mnk, mode=[2]) * (
                            self.a_dtype.width // 8
                        )
                        num_kphase = cute.size(tCrA, mode=[2])
                        idesc = prims.Tcgen05InstrDesc.build(
                            c_dtype=self.acc_dtype,
                            a_dtype=self.a_dtype,
                            b_dtype=self.b_dtype,
                            a_major=0,
                            b_major=0,
                            m_dim=self.mma_tiler[0],
                            n_dim=self.mma_tiler[1],
                        )
                        acc_tmem = [
                            prims.make_tmem_ptr(accs[j].iterator.toint(), self.acc_dtype)
                            for j in range(2)
                        ]
                        desc_a_root = prims.Tcgen05SmemDesc.build(
                            start_address=sA.iterator.toint(),
                            leading_byte_offset=16,
                            stride_byte_offset=1024,
                            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                        )
                        desc_b_roots = [
                            prims.Tcgen05SmemDesc.build(
                                start_address=sBs[j].iterator.toint(),
                                leading_byte_offset=16,
                                stride_byte_offset=1024,
                                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
                            )
                            for j in range(2)
                        ]
                    acc_s0 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    acc_s1 = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                    valid = cutlass.Boolean(True)
                    while valid:
                        if is_leader_cta:
                            ab_consumer.reset()
                            # Tile start: first P k-blocks into acc0 while acc1 drains.
                            acc_pipes[0].producer_acquire(acc_s0)
                            held = []
                            for kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                                held.append(h)
                            acc_pipes[1].producer_acquire(acc_s1)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                                held[kk].release()
                            # Steady state: both accumulators per k-block with A-collector reuse.
                            for _k_tile in cutlass.range(P, k_tile_cnt - P, 1, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                if cutlass.const_expr(self.a_collector):
                                    soff_a = cutlass.Int32(h.index) * stage_bytes_a
                                    soff_b = cutlass.Int32(h.index) * stage_bytes_b
                                    da = desc_a_root.advance_start_address(soff_a)
                                    db0 = desc_b_roots[0].advance_start_address(soff_b)
                                    db1 = desc_b_roots[1].advance_start_address(soff_b)
                                    if prims.elect_sync():
                                        for kp in cutlass.range_constexpr(num_kphase):
                                            koff = kp * kphase_bytes
                                            dak = da.advance_start_address(koff)
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F8F6F4,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem[0],
                                                dak,
                                                db0.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                            )
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F8F6F4,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem[1],
                                                dak,
                                                db1.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                            )
                                else:
                                    crd = (None, None, None, h.index)
                                    for j in cutlass.range_constexpr(2):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        cute.gemm(
                                            tiled_mma, accs[j], tCrA[crd], tCrBs[j][crd], accs[j]
                                        )
                                h.release()
                            # Tile end: finish acc0 first so epilogue starts early.
                            held2 = []
                            for _kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, accs[0], tCrA[crd], tCrBs[0][crd], accs[0])
                                held2.append(h)
                            acc_pipes[0].producer_commit(acc_s0)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held2[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, accs[1], tCrA[crd], tCrBs[1][crd], accs[1])
                                held2[kk].release()
                            acc_pipes[1].producer_commit(acc_s1)
                        acc_s0.advance()
                        acc_s1.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    acc_pipes[0].producer_tail(acc_s0)
                    acc_pipes[1].producer_tail(acc_s1)

            # ------------------------------------------------------------------
            # Epilogue warps: TMEM -> alpha -> bf16 round -> SwiGLU -> FP8 quant -> TMA store
            # ------------------------------------------------------------------
            if warp_idx < self.mma_warp_id or (
                warp_idx > self.tma_warp_id and warp_idx < self.sched_warp_id
            ):
                epi_group = cutlass.Int32(0)
                if warp_idx > self.tma_warp_id:
                    epi_group = (warp_idx - 2) // 4
                epi_tidx = (warp_idx % 4) * 32 + cute.arch.lane_idx()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                tAcc = _regroup_mma_modes(tCtAcc_base)
                tAcc_epi = cute.flat_divide(tAcc, epi_tile)

                copy_atom_t2r = get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.c_layout,
                    self.c_dtype,
                    self.acc_dtype,
                    epi_tile,
                    use_2cta_instrs,
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

                gC_mnl = cute.local_tile(mC_mnl, self.out_cta_tile, (None, None, None))
                gC_epi = cute.flat_divide(gC_mnl, epi_tile)
                tTR_gC = thr_copy_t2r.partition_D(gC_epi)
                tTR_rG = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                tTR_rU = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                tTR_rC = cute.make_rmem_tensor(tTR_rG.shape, self.c_dtype)
                tTR_rC_flat = cute.make_tensor(tTR_rC.iterator, cute.make_layout(cute.size(tTR_rC)))
                tTR_rC_i32 = cute.recast_tensor(tTR_rC_flat, cutlass.Int32)
                tTR_rD = cute.make_rmem_tensor(tTR_rG.shape, self.acc_dtype)
                tTR_rR = cute.make_rmem_tensor(tTR_rG.shape, self.acc_dtype)
                tTR_rDi = cute.recast_tensor(tTR_rD, cutlass.Int32)
                tTR_rRi = cute.recast_tensor(tTR_rR, cutlass.Int32)

                copy_atom_r2s = get_smem_store_op(
                    self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
                )
                tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
                thr_copy_r2s = tiled_copy_r2s.get_slice(epi_tidx)
                tRS_sC = thr_copy_r2s.partition_D(sC)
                tRS_rC = tiled_copy_r2s.retile(tTR_rC)

                bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
                    tma_atom_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(gC_epi, 0, 2),
                )

                epilog_bar_id = cutlass.Int32(self.epilog_sync_bar_id[0])
                if epi_group > 0:
                    epilog_bar_id = epi_group + 2
                epilog_sync_barrier = pipeline.NamedBarrier(
                    barrier_id=epilog_bar_id, num_threads=128
                )
                is_store_warp = warp_idx == self.epilogue_warp_id[0]
                if epi_group > 0:
                    is_store_warp = warp_idx == epi_group * 4 + 2
                c_stage_per_group = self.num_c_stage // self.epi_groups
                c_buf_base = epi_group * c_stage_per_group

                acc_cs0 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                acc_cs1 = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=c_stage_per_group, producer_group=c_producer_group
                )

                # Load per-tensor FP32 scales once before persistent loop.
                alpha = mScaleA[0] * mScaleB[0]
                inv_down_scale = cutlass.Float32(1.0) / mDownScale[0]

                num_sub = self.half_n // self.epi_n

                tile_idx = bidz
                x_cta = bidx
                num_tiles_executed = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    cta_m = m_cl * self.slot_m + x_cta

                    n_local = (num_sub * self.nsub) // self.epi_groups
                    num_prev_subtiles = num_tiles_executed * n_local
                    for local in cutlass.range_constexpr(n_local):
                        j = (local * self.epi_groups) // num_sub
                        sub = (local * self.epi_groups) % num_sub + epi_group
                        first_of_j = (local * self.epi_groups) % num_sub == 0
                        last_of_j = ((local + 1) * self.epi_groups) % num_sub == 0
                        pj = 0 if self.nsub == 1 else j
                        if cutlass.const_expr(first_of_j):
                            if cutlass.const_expr(pj == 0):
                                acc_pipes[0].consumer_wait(acc_cs0)
                            else:
                                acc_pipes[1].consumer_wait(acc_cs1)
                        acc_buf = j
                        if cutlass.const_expr(self.nsub == 1):
                            acc_buf = acc_cs0.index
                        bSG_gC = bSG_gC_partitioned[
                            (None, None, None, cta_m, n_t * self.nsub + j, 0)
                        ]
                        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_buf)]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rG)
                        cute.copy(
                            tiled_copy_t2r,
                            tTR_tAcc[(None, None, None, sub + num_sub)],
                            tTR_rU,
                        )
                        if cutlass.const_expr(last_of_j):
                            cute.arch.fence_view_async_tmem_load()
                            if cutlass.const_expr(pj == 0):
                                with cute.arch.elect_one():
                                    acc_pipes[0].consumer_release(acc_cs0)
                                acc_cs0.advance()
                            else:
                                with cute.arch.elect_one():
                                    acc_pipes[1].consumer_release(acc_cs1)
                                acc_cs1.advance()

                        # Combined FP32 dequant alpha, then pre-activation BF16 rounding
                        # matching stock cuBLAS BF16 output -> .float() SwiGLU reference.
                        tTR_rG.store(tTR_rG.load() * alpha)
                        tTR_rU.store(tTR_rU.load() * alpha)
                        for i in cutlass.range_constexpr(cute.size(tTR_rG) // 2):
                            tTR_rG[2 * i], tTR_rG[2 * i + 1] = _round_bf16x2(
                                tTR_rG[2 * i], tTR_rG[2 * i + 1]
                            )
                            tTR_rU[2 * i], tTR_rU[2 * i + 1] = _round_bf16x2(
                                tTR_rU[2 * i], tTR_rU[2 * i + 1]
                            )
                        g = tTR_rG.load()
                        u = tTR_rU.load()
                        # sigmoid(g) = 1 / (1 + 2^(-g * log2e)) via MUFU ex2 + 3 Newton steps.
                        e_arg = g * (-LOG2E)
                        e_arg = cute.where(e_arg > 100.0, cute.full_like(e_arg, 100.0), e_arg)
                        d = cute.exp2(e_arg, fastmath=True) + 1.0
                        tTR_rD.store(d)
                        d_bits = tTR_rDi.load()
                        tTR_rRi.store(cute.full_like(d_bits, 0x7EF311C7) - d_bits)
                        r = tTR_rR.load()
                        for _ in cutlass.range_constexpr(3):
                            r = r + r * (1.0 - d * r)
                        q = ((g * r) * u) * inv_down_scale
                        tTR_rD.store(q)
                        # Hardware satfinite FP32 -> FP8 E4M3FN conversion (4 elements / i32).
                        for i in cutlass.range_constexpr(cute.size(tTR_rG) // 4):
                            tTR_rC_i32[i] = _cvt_f32x4_to_e4m3x4(
                                tTR_rD[4 * i],
                                tTR_rD[4 * i + 1],
                                tTR_rD[4 * i + 2],
                                tTR_rD[4 * i + 3],
                            )

                        c_buffer = c_buf_base + (num_prev_subtiles + local) % c_stage_per_group
                        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epilog_sync_barrier.arrive_and_wait()

                        if is_store_warp:
                            cute.copy(
                                tma_atom_c,
                                bSG_sC[(None, c_buffer)],
                                bSG_gC[(None, sub)],
                                cache_policy=cutlass.Int64(L2_HINTS["first"]),
                            )
                            c_pipeline.producer_commit()
                            c_pipeline.producer_acquire()
                        epilog_sync_barrier.arrive_and_wait()

                    num_tiles_executed += 1
                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )

                c_pipeline.producer_tail()
                pipeline.NamedBarrier(
                    barrier_id=6, num_threads=128 * self.epi_groups
                ).arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    Fp8GateUpSwiGLU.h3_sp_fp8_ffn_cutedsl_gemm.set_name_prefix(
        Fp8GateUpSwiGLU.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


# ----------------------------------------------------------------------------
# Host compilation cache & torch.library custom_op wrapper
# ----------------------------------------------------------------------------
_compiled: dict[int, object] = {}


def sp_fp8_ffn_cutedsl_available(device: torch.device | None = None) -> bool:
    """Return True when the Blackwell SM100 CuTe-DSL fused FP8 FFN kernel is usable."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    return torch.cuda.get_device_capability(device) == (10, 0)


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 16) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & (align - 1)) != 0:
        tensor = tensor.clone()
    return tensor


def _ensure_scale_1d_fp32(scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if scale.numel() != 1:
        raise ValueError(f"Expected 1-element scale tensor, got shape={tuple(scale.shape)}")
    if scale.device != device or scale.dtype != torch.float32:
        scale = scale.to(device=device, dtype=torch.float32)
    scale = scale.reshape(1)
    if not scale.is_contiguous():
        scale = scale.contiguous()
    if (scale.data_ptr() & 3) != 0:
        scale = scale.clone()
    return scale


def _fake(dtype, shape, stride, align: int = 16):
    return cute.runtime.make_fake_tensor(dtype, shape, stride=stride, assumed_align=align)


def _get_compiled(device: torch.device):
    device_idx = device.index if device.index is not None else torch.cuda.current_device()
    fn = _compiled.get(device_idx)
    if fn is None:
        with torch.cuda.device(device):
            gemm = Fp8GateUpSwiGLU(**CONFIG)
            s_sym = cute.sym_int()
            x_f = _fake(cutlass.Uint8, (s_sym, K_DIM), (K_DIM, 1), align=16)
            w_f = _fake(cutlass.Uint8, (N_DIM, K_DIM), (K_DIM, 1), align=16)
            sa_f = _fake(cutlass.Float32, (1,), (1,), align=4)
            sb_f = _fake(cutlass.Float32, (1,), (1,), align=4)
            ds_f = _fake(cutlass.Float32, (1,), (1,), align=4)
            o_f = _fake(cutlass.Uint8, (s_sym, I_DIM), (I_DIM, 1), align=16)
            fn = cute.compile(
                gemm,
                x_f,
                w_f,
                sa_f,
                sb_f,
                ds_f,
                o_f,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled[device_idx] = fn
    return fn


@torch.no_grad()
def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    down_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Execute the compiled SM100 CuTe-DSL fused FP8 Gate+Up+SwiGLU+Quant kernel into ``out``."""
    dev = x.device
    x_u8 = _ensure_aligned_contiguous(x, align=16).view(torch.uint8)
    w_u8 = _ensure_aligned_contiguous(weight, align=16).view(torch.uint8)
    sa_c = _ensure_scale_1d_fp32(scale_a, dev)
    sb_c = _ensure_scale_1d_fp32(scale_b, dev)
    ds_c = _ensure_scale_1d_fp32(down_scale, dev)
    if not out.is_contiguous() or (out.data_ptr() & 15) != 0:
        raise ValueError("Output tensor `out` must be contiguous and 16-byte aligned")
    out_u8 = out.view(torch.uint8)
    with torch.cuda.device(dev):
        fn = _get_compiled(dev)
        rows = x_u8.shape[0]
        if rows <= _MAX_ROWS_PER_LAUNCH:
            fn(x_u8, w_u8, sa_c, sb_c, ds_c, out_u8)
        else:
            for start in range(0, rows, _MAX_ROWS_PER_LAUNCH):
                end = min(start + _MAX_ROWS_PER_LAUNCH, rows)
                fn(x_u8[start:end], w_u8, sa_c, sb_c, ds_c, out_u8[start:end])


@torch.library.custom_op(
    "trtllm::minimax_h3_sp_fp8_ffn_cutedsl",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def sp_fp8_ffn_cutedsl(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    down_scale: torch.Tensor,
) -> torch.Tensor:
    """Opaque custom op for H3 SM100 CuTe-DSL fused FP8 Gate+Up+SwiGLU+Quant (torch.compile-safe)."""
    if not _CUTE_DSL_AVAILABLE:
        raise RuntimeError("CuTe-DSL (nvidia-cutlass-dsl) is not available")
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"Expected 2D x and weight, got x={tuple(x.shape)} weight={tuple(weight.shape)}"
        )
    if x.shape[1] != K_DIM or weight.shape != (N_DIM, K_DIM):
        raise ValueError(
            f"Expected x [M, {K_DIM}] and weight [{N_DIM}, {K_DIM}], "
            f"got x={tuple(x.shape)} weight={tuple(weight.shape)}"
        )
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected FP8 E4M3 weight, got weight={weight.dtype}")
    if x.dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        raise ValueError(f"Expected FP8 E4M3 or BF16 x, got x={x.dtype}")
    if not x.is_cuda or weight.device != x.device:
        raise ValueError("x and weight must reside on the same CUDA device")
    m = x.shape[0]
    if m == 0:
        return torch.empty((0, I_DIM), dtype=torch.float8_e4m3fn, device=x.device)
    if x.dtype != torch.float8_e4m3fn:
        sa_scalar = _ensure_scale_1d_fp32(scale_a, x.device).reshape(())
        x = native_static_fp8_per_tensor_quantize(x.contiguous(), sa_scalar)
    out = torch.empty((m, I_DIM), dtype=torch.float8_e4m3fn, device=x.device)
    run(x, weight, scale_a, scale_b, down_scale, out)
    return out


@sp_fp8_ffn_cutedsl.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    down_scale: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], I_DIM), dtype=torch.float8_e4m3fn)


_REGISTERED_OP = torch.ops.trtllm.minimax_h3_sp_fp8_ffn_cutedsl
