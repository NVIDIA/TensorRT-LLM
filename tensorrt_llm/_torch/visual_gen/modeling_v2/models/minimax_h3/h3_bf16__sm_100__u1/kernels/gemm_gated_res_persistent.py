# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for single-GPU (Ulysses=1) SM100 BF16 CTA layout and fusions.

"""Blackwell SM100 CuTe-DSL BF16 GEMM + Fused Gated-Residual kernel (``to_out``).

Uses the certified 7-warp 256x256x64 preferred 4x1 cluster, ``group_n=11``, 3-stage CLC,
and zero-sC direct 256-bit streaming store schedule (``w5_256_c4_gn11_direct``).
"""

import logging
from types import MappingProxyType
from typing import Any

import torch

try:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.logger import logger
except ImportError:
    IS_CUTLASS_DSL_AVAILABLE = False
    logger = logging.getLogger(__name__)

    def get_sm_version() -> int:
        if not torch.cuda.is_available():
            return 0
        major, minor = torch.cuda.get_device_capability()
        return major * 10 + minor


N_DIM = 5376
TO_OUT_K_DIM = 7168
DOWN_PROJ_K_DIM = 14336
SUPPORTED_K_DIMS = (TO_OUT_K_DIM, DOWN_PROJ_K_DIM)
TILE_M = 256
TILE_N = 256
EPI_N = 32
NUM_N_TILES = N_DIM // TILE_N  # 21 exact
ROW_BYTES = N_DIM * 2  # 10752 B

L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

# Certified SM100 schedule (w5_256_c4_gn11_direct).
_ACTIVE_PERSISTENT_CONFIG = MappingProxyType(
    {
        "cluster_shape_mn": (2, 1),
        "preferred_cluster_mn": (4, 1),
        "group_n": 11,
        "snake": False,
        "a_hint": "first",
        "b_hint": "last",
        "c_hint": "first",
        "clc_stages": 3,
        "fast_c_ring": False,
        "pipe_res_loads": True,
        "direct_store": True,
        "packed_epi_store": False,
    }
)


def gemm_gated_res_persistent_available(device: torch.device | None = None) -> bool:
    """Return True when Blackwell SM100+ and CuTe-DSL are available."""
    if not _CUTE_DSL_AVAILABLE or not torch.cuda.is_available():
        return False
    if device is not None:
        if device.type != "cuda":
            return False
        return tuple(torch.cuda.get_device_capability(device)) in ((10, 0), (10, 3))
    return get_sm_version() in (100, 103)


_CUTE_DSL_AVAILABLE = False
cute = None
dsl_user_op = None
if IS_CUTLASS_DSL_AVAILABLE:
    try:
        import cutlass
        import cutlass.cute as cute
        import cutlass.pipeline as pipeline
        import cutlass.utils as utils
        import tvm_ffi  # noqa: F401
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.nvgpu import cpasync, tcgen05
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op
        from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
        from cutlass.utils.blackwell_helpers import get_smem_store_op, get_tmem_load_op

        _CUTE_DSL_AVAILABLE = True
    except ImportError:
        _CUTE_DSL_AVAILABLE = False


if _CUTE_DSL_AVAILABLE and cute is not None and dsl_user_op is not None:

    @dsl_user_op
    def _ld_stream_v8(addr_i64, *, loc=None, ip=None):
        """256-bit streaming global load (L1 no-allocate, L2 evict-first) -> 8 u32 bf16x2 words."""
        a = cutlass.Int64(addr_i64).ir_value(loc=loc, ip=ip)
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [a],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return tuple(
            cutlass.Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @dsl_user_op
    def _ld_stream_v8_eager(addr_i64, *, loc=None, ip=None):
        """Side-effecting 256-bit streaming load pinned above barriers for HBM prefetch overlap."""
        a = cutlass.Int64(addr_i64).ir_value(loc=loc, ip=ip)
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [a],
            "ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32 "
            "{$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return tuple(
            cutlass.Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @dsl_user_op
    def _ld_keep_v8(addr_i64, *, loc=None, ip=None):
        """256-bit L1/L2-cached global load for small gate rows -> 8 u32 bf16x2 words."""
        a = cutlass.Int64(addr_i64).ir_value(loc=loc, ip=ip)
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.i32()] * 8),
            [a],
            "ld.global.nc.L2::evict_last.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
            "=r,=r,=r,=r,=r,=r,=r,=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return tuple(
            cutlass.Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
        )

    @dsl_user_op
    def _st_stream_v8(addr_i64, words, *, loc=None, ip=None):
        """256-bit streaming global store (L1 no-allocate, L2 evict-first)."""
        a = cutlass.Int64(addr_i64).ir_value(loc=loc, ip=ip)
        ws = [cutlass.Uint32(w).ir_value(loc=loc, ip=ip) for w in words]
        llvm.inline_asm(
            T.i32(),
            [a, *ws],
            "st.global.L1::no_allocate.L2::evict_first.v8.u32 "
            "[$1], {$2, $3, $4, $5, $6, $7, $8, $9}; mov.u32 $0, 0;",
            "=r,l,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def _st_normal_v8(addr_i64, words, *, loc=None, ip=None):
        """256-bit L2-retaining global store (L1 no-allocate, default L2 policy)."""
        a = cutlass.Int64(addr_i64).ir_value(loc=loc, ip=ip)
        ws = [cutlass.Uint32(w).ir_value(loc=loc, ip=ip) for w in words]
        llvm.inline_asm(
            T.i32(),
            [a, *ws],
            "st.global.L1::no_allocate.v8.u32 "
            "[$1], {$2, $3, $4, $5, $6, $7, $8, $9}; mov.u32 $0, 0;",
            "=r,l,r,r,r,r,r,r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

    @dsl_user_op
    def _pack_bf16x2(a_f32, b_f32, *, loc=None, ip=None):
        """Round two FP32 scalars to packed bf16x2 (RNE, a in lo16, b in hi16)."""
        r = llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(a_f32).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b_f32).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return cutlass.Uint32(r)

    @dsl_user_op
    def _fma_bf16x2(g_b2, a_b2, x_b2, *, loc=None, ip=None):
        """Hardware bf16x2 FMA: ``fma.rn.bf16x2(g, a, x)`` matching ``c12`` bit-for-bit."""
        r = llvm.inline_asm(
            T.i32(),
            [
                cutlass.Uint32(g_b2).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(a_b2).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(x_b2).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.bf16x2 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return cutlass.Uint32(r)

    @dsl_user_op
    def _unpack_bf16x2(b2, *, loc=None, ip=None):
        """Exact lossless unpack of packed bf16x2 u32 into two FP32 values (lo, hi)."""
        v = cutlass.Uint32(b2).ir_value(loc=loc, ip=ip)
        res = llvm.inline_asm(
            llvm.StructType.get_literal([T.f32(), T.f32()]),
            [v],
            "{ .reg .u32 t0, t1; shl.b32 t0, $2, 16; mov.b32 $0, t0; "
            "and.b32 t1, $2, 0xffff0000; mov.b32 $1, t1; }",
            "=f,=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        lo = cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip))
        hi = cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip))
        return lo, hi

    def _regroup_mma_modes(tensor):
        """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    def _clc_resp_ptr(base_ptr, stage_idx, num_stages):
        if cutlass.const_expr(num_stages == 1):
            return base_ptr
        return (base_ptr + stage_idx * 4).align(16)

    class GemmGatedResPersistent:
        """7-warp 2-CTA SM100 256x256x64 ``nsub=1`` BF16 GEMM + fused gated-residual."""

        def __init__(
            self,
            *,
            k_dim: int,
            cluster_shape_mn: tuple[int, int] = (2, 1),
            preferred_cluster_mn: tuple[int, int] | None = None,
            group_n: int = 7,
            snake: bool = False,
            a_hint: str | None = "first",
            b_hint: str | None = "last",
            c_hint: str = "first",
            clc_stages: int = 3,
            fast_c_ring: bool = True,
            pipe_res_loads: bool = True,
            direct_store: bool = False,
            packed_epi_store: bool = False,
        ):
            assert k_dim % 64 == 0, f"k_dim={k_dim} must be divisible by 64"
            assert N_DIM % TILE_N == 0
            assert clc_stages >= 1
            assert c_hint in L2_HINTS
            if preferred_cluster_mn is not None:
                assert preferred_cluster_mn[0] % cluster_shape_mn[0] == 0
                assert preferred_cluster_mn[1] == cluster_shape_mn[1] == 1

            self.k_dim = int(k_dim)
            self.n_dim = N_DIM
            self.tile_n = TILE_N
            self.epi_n = EPI_N
            self.num_n_tiles = NUM_N_TILES
            self.cluster_shape_mn = tuple(cluster_shape_mn)
            self.preferred_cluster_mn = (
                tuple(preferred_cluster_mn) if preferred_cluster_mn is not None else None
            )
            self.slot_m = (
                self.preferred_cluster_mn[0]
                if self.preferred_cluster_mn is not None
                else self.cluster_shape_mn[0]
            )
            self.group_n = int(group_n)
            self.snake = bool(snake)
            self.a_hint = a_hint
            self.b_hint = b_hint
            self.c_hint = c_hint
            self.clc_stages = int(clc_stages)
            self.direct_store = bool(direct_store)
            self.fast_c_ring = bool(fast_c_ring) and not self.direct_store
            self.pipe_res_loads = bool(pipe_res_loads)
            self.packed_epi_store = bool(packed_epi_store) and not self.direct_store

            self.acc_dtype = cutlass.Float32
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (TILE_M, TILE_N)
            self.mma_inst_tile_k = 4
            self.arch = "sm_100"
            self.epilogue_warp_id = (0, 1, 2, 3)
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6
            self.threads_per_cta = 32 * 7  # 224 threads (matches qkv_qk_rope 1,757 TF/s core)
            self.epilog_sync_bar_id = 1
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
            mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_tiler = (
                self.mma_tiler_mn[0],
                self.mma_tiler_mn[1],
                mma_inst_shape_k * self.mma_inst_tile_k,
            )
            self.cta_tile_shape_mnk = (
                self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
                self.mma_tiler[1],
                self.mma_tiler[2],
            )
            self.out_cta_tile = (self.cta_tile_shape_mnk[0], self.tile_n)
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.pref_cluster_layout_vmnk = None
            if self.preferred_cluster_mn is not None:
                self.pref_cluster_layout_vmnk = cute.tiled_divide(
                    cute.make_layout((*self.preferred_cluster_mn, 1)),
                    (tiled_mma.thr_id.shape,),
                )

            self.epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )
            # Double-buffered TMEM: 2 * 256 = 512 cols exact.
            self.num_acc_stage = 2

            a_smem_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
            b_smem_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
            ab_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one) + cute.size_in_bytes(
                self.b_dtype, b_smem_one
            )
            c_smem_one = utils.sm100.make_smem_layout_epi(
                self.c_dtype, self.c_layout, self.epi_tile, 1
            )
            c_bytes = cute.size_in_bytes(self.c_dtype, c_smem_one)
            reserved = 1024
            if self.direct_store:
                self.num_ab_stage = (self.smem_capacity - reserved) // ab_bytes
                self.num_c_stage = 1
            else:
                min_c_stage = 4 if self.fast_c_ring else 2
                self.num_ab_stage = (
                    self.smem_capacity - reserved - min_c_stage * c_bytes
                ) // ab_bytes
                if self.fast_c_ring:
                    # Keep num_c_stage=4 so num_sub=8 is an exact multiple across tile boundaries.
                    self.num_c_stage = 4
                else:
                    num_c_stage = (
                        min_c_stage
                        + (
                            self.smem_capacity
                            - reserved
                            - min_c_stage * c_bytes
                            - self.num_ab_stage * ab_bytes
                        )
                        // c_bytes
                    )
                    self.num_c_stage = num_c_stage
            assert self.num_ab_stage >= 2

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
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
            self.num_tmem_alloc_cols = utils.get_num_tmem_alloc_cols(tCtAcc_fake, arch=self.arch)
            assert (
                32 <= self.num_tmem_alloc_cols <= 512
                and (self.num_tmem_alloc_cols & (self.num_tmem_alloc_cols - 1)) == 0
            ), f"Invalid num_tmem_alloc_cols={self.num_tmem_alloc_cols}"

        def _make_tma_and_grid(self, mX: cute.Tensor, mW: cute.Tensor, mOut: cute.Tensor):
            S = mX.shape[0]
            K = self.k_dim
            N = self.n_dim
            a = cute.make_tensor(mX.iterator, cute.make_layout((S, K, 1), stride=(K, 1, 0)))
            b = cute.make_tensor(mW.iterator, cute.make_layout((N, K, 1), stride=(K, 1, 0)))
            c = cute.make_tensor(mOut.iterator, cute.make_layout((S, N, 1), stride=(N, 1, 0)))

            self.a_dtype = a.element_type
            self.b_dtype = b.element_type
            self.c_dtype = c.element_type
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
            if self.preferred_cluster_mn is not None:
                tma_atom_a_p, tma_tensor_a_p, tma_atom_b_p, tma_tensor_b_p = make_ab_atoms(
                    self.preferred_cluster_mn, self.pref_cluster_layout_vmnk
                )

            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size

            c_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c, c_smem_layout, self.epi_tile
            )

            slot_rows = self.slot_m * 128
            num_m_clusters = (S + slot_rows - 1) // slot_rows
            grid = (self.slot_m, 1, num_m_clusters * self.num_n_tiles)

            return (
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
                S,
                num_m_clusters,
                grid,
            )

        @cute.jit
        def __call__(
            self,
            mX: cute.Tensor,
            mW: cute.Tensor,
            mRes: cute.Tensor,
            mGate: cute.Tensor,
            mIdx: cute.Tensor,
            mOut: cute.Tensor,
            stream,
        ):
            (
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
                S,
                num_m_clusters,
                grid,
            ) = self._make_tma_and_grid(mX, mW, mOut)

            kernel_obj = self.kernel(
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
                mOut,
                mRes,
                mGate,
                mIdx,
                (
                    self.pref_cluster_layout_vmnk
                    if self.preferred_cluster_mn is not None
                    else self.cluster_layout_vmnk
                ),
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                S,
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
            resp = _clc_resp_ptr(clc_response_ptr, clc_state.index, self.clc_stages)
            rx, _, rz, vld = cute.arch.clc_response(resp)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + rank, rz, vld != 0, clc_state

        def _tile_mn(self, tile_idx, num_m_clusters):
            gsz = num_m_clusters * self.group_n
            grp = tile_idx // gsz
            r = tile_idx - grp * gsz
            if cutlass.const_expr(self.num_n_tiles % self.group_n == 0):
                m_raw = r // self.group_n
                n_in_grp = r - m_raw * self.group_n
            else:
                gn = cutlass.min(self.group_n, self.num_n_tiles - grp * self.group_n)
                m_raw = r // gn
                n_in_grp = r - m_raw * gn
            m_cl = m_raw
            if cutlass.const_expr(self.snake):
                odd = grp & cutlass.Int32(1)
                m_cl = m_raw + odd * (
                    (num_m_clusters - cutlass.Int32(1)) - cutlass.Int32(2) * m_raw
                )
            n_t = grp * self.group_n + n_in_grp
            return m_cl, n_t

        @cute.kernel
        def kernel(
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
            mOut: cute.Tensor,
            mRes: cute.Tensor,
            mGate: cute.Tensor,
            mIdx: cute.Tensor,
            pref_cluster_layout_vmnk: cute.Layout,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            seq_len: cutlass.Int32,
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
                    mOut,
                    mRes,
                    mGate,
                    mIdx,
                    cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    seq_len,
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
                        mOut,
                        mRes,
                        mGate,
                        mIdx,
                        pref_cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        seq_len,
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
                        mOut,
                        mRes,
                        mGate,
                        mIdx,
                        cluster_layout_vmnk,
                        a_smem_layout_staged,
                        b_smem_layout_staged,
                        c_smem_layout_staged,
                        epi_tile,
                        seq_len,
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
            mOut: cute.Tensor,
            mRes: cute.Tensor,
            mGate: cute.Tensor,
            mIdx: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            seq_len: cutlass.Int32,
            num_m_clusters: cutlass.Int32,
            cluster_shape_mn: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                if cutlass.const_expr(not self.direct_store):
                    cpasync.prefetch_descriptor(tma_atom_c)

            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
            is_leader_cta = mma_tile_coord_v == 0
            pairs_per_slot = self.slot_m // cute.size(tiled_mma.thr_id.shape)
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
                acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.clc_stages * 2]
                clc_response: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int32, 4 * self.clc_stages], 16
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

            acc_pipe = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, len(self.epilogue_warp_id) * 2
                ),
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

            cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
            num_role_warps = 2 + len(self.epilogue_warp_id)  # tma + mma + 4 epilogue = 6
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                num_stages=self.clc_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, 32 * (1 + cluster_size * num_role_warps)
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )
            clc_response_ptr = storage.clc_response.data_ptr()
            clc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.clc_stages
            )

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
            sB = smem.allocate_tensor(
                element_type=self.b_dtype,
                layout=b_smem_layout_staged.outer,
                byte_alignment=128,
                swizzle=b_smem_layout_staged.inner,
            )
            sC = None
            if cutlass.const_expr(not self.direct_store):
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

            pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)

            tmem.allocate(self.num_tmem_alloc_cols)
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            # ---- CLC scheduler warp (rank 0 in cluster) ----
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, self.clc_stages
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar_addr = clc_pipeline.producer_get_barrier(clc_prod_state)
                        resp_w = _clc_resp_ptr(
                            clc_response_ptr, clc_prod_state.index, self.clc_stages
                        )
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar_addr, resp_w)
                        clc_prod_state.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            # ---- TMA producer warp ----
            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                    mma_tile_m = m_cl * pairs_per_slot + pair_in_slot
                    tAgA_slice = tAgA[(None, mma_tile_m, None, 0)]
                    tBgB_slice = tBgB[(None, n_t, None, 0)]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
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
                        if cutlass.const_expr(self.b_hint is None):
                            cute.copy(
                                tma_atom_b,
                                tBgB_slice[(None, handle.count)],
                                tBsB[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=b_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_b,
                                tBgB_slice[(None, handle.count)],
                                tBsB[(None, handle.index)],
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

            # ---- MMA warp (double-buffered TMEM, 256x256x64 2-CTA tcgen05) ----
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                acc_prod_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, _ = self._tile_mn(tile_idx, num_m_clusters)
                    pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                    mma_tile_m = m_cl * pairs_per_slot + pair_in_slot
                    pair_valid = (mma_tile_m * 256) < seq_len

                    tCtAcc = tCtAcc_base[(None, None, None, acc_prod_state.index)]
                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if is_leader_cta:
                        peek_ab_full_status = ab_consumer.try_wait()
                        acc_pipe.producer_acquire(acc_prod_state)

                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        if is_leader_cta:
                            handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                            if pair_valid:
                                tile_crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrA[tile_crd],
                                    tCrB[tile_crd],
                                    tCtAcc,
                                )
                            handle.release()
                            peek_ab_full_status = cutlass.Boolean(1)
                            if handle.count + 1 < k_tile_cnt:
                                peek_ab_full_status = ab_consumer.try_wait()

                    if is_leader_cta:
                        acc_pipe.producer_commit(acc_prod_state)
                    acc_prod_state.advance()
                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )
                acc_pipe.producer_tail(acc_prod_state)

            # ---- Epilogue warps (warps 0..3): TMEM -> RMEM -> fma_bf16x2 -> SMEM/TMA or direct ----
            if warp_idx < self.mma_warp_id:
                epi_tidx = warp_idx * 32 + cute.arch.lane_idx()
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
                frag_shape = tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape
                tTR_rAcc = cute.make_rmem_tensor(frag_shape, self.acc_dtype)

                epilog_sync_barrier = pipeline.NamedBarrier(
                    barrier_id=self.epilog_sync_bar_id, num_threads=128
                )
                if cutlass.const_expr(not self.direct_store):
                    tTR_rC = cute.make_rmem_tensor(frag_shape, self.c_dtype)
                    if cutlass.const_expr(self.packed_epi_store):
                        tTR_rCu = cute.recast_tensor(tTR_rC, cutlass.Uint32)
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
                    is_store_warp = warp_idx == self.epilogue_warp_id[0]
                    if cutlass.const_expr(not self.fast_c_ring):
                        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 128)
                        c_pipeline = pipeline.PipelineTmaStore.create(
                            num_stages=self.num_c_stage, producer_group=c_producer_group
                        )

                acc_cs = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                gate_row_stride_bytes = cutlass.Int64(mGate.stride[0]) * cutlass.Int64(2)
                num_sub = self.tile_n // self.epi_n  # 8 (exact multiple of num_c_stage=4)

                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    cta_m = m_cl * self.slot_m + x_cta
                    cta_active = (cta_m * 128) < seq_len

                    row = cta_m * 128 + epi_tidx
                    row_ld = cutlass.min(row, seq_len - 1)
                    # pyrefly: ignore[missing-attribute]
                    res_row_p = cutlass.Int64(mRes.iterator.toint()) + cutlass.Int64(
                        row_ld
                    ) * cutlass.Int64(ROW_BYTES)
                    out_row_p = cutlass.Int64(0)
                    if cutlass.const_expr(self.direct_store):
                        # pyrefly: ignore[missing-attribute]
                        out_row_p = cutlass.Int64(mOut.iterator.toint()) + cutlass.Int64(
                            row_ld
                        ) * cutlass.Int64(ROW_BYTES)

                    # Pre-issue sub=0 residual streaming load ahead of MMA consumer_wait.
                    tile_col_base = n_t * self.tile_n
                    if cutlass.const_expr(self.pipe_res_loads):
                        res_p0 = res_row_p + cutlass.Int64(tile_col_base * 2)
                        r0_pre = _ld_stream_v8_eager(res_p0)
                        r1_pre = _ld_stream_v8_eager(res_p0 + cutlass.Int64(32))

                    acc_pipe.consumer_wait(acc_cs)
                    tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_cs.index)]
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    if cta_active:
                        k64 = cutlass.Int64(mIdx[row_ld])
                        gate_row_p = (
                            # pyrefly: ignore[missing-attribute]
                            cutlass.Int64(mGate.iterator.toint()) + k64 * gate_row_stride_bytes
                        )
                        if cutlass.const_expr(not self.direct_store):
                            bSG_gC = bSG_gC_partitioned[(None, None, None, cta_m, n_t, 0)]
                            bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                        if cutlass.const_expr(self.pipe_res_loads):
                            r0_cur = r0_pre
                            r1_cur = r1_pre

                        for sub in cutlass.range_constexpr(num_sub):
                            is_last_sub = sub == num_sub - 1
                            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
                            if cutlass.const_expr(is_last_sub):
                                cute.arch.fence_view_async_tmem_load()
                                with cute.arch.elect_one():
                                    acc_pipe.consumer_release(acc_cs)

                            col_bytes = cutlass.Int64((tile_col_base + sub * self.epi_n) * 2)
                            if cutlass.const_expr(self.pipe_res_loads):
                                r0 = r0_cur
                                r1 = r1_cur
                                if cutlass.const_expr(sub + 1 < num_sub):
                                    res_pn = res_row_p + cutlass.Int64(
                                        (tile_col_base + (sub + 1) * self.epi_n) * 2
                                    )
                                    r0_cur = _ld_stream_v8_eager(res_pn)
                                    r1_cur = _ld_stream_v8_eager(res_pn + cutlass.Int64(32))
                            else:
                                res_p = res_row_p + col_bytes
                                r0 = _ld_stream_v8(res_p)
                                r1 = _ld_stream_v8(res_p + cutlass.Int64(32))

                            gate_p = gate_row_p + col_bytes
                            g0 = _ld_keep_v8(gate_p)
                            g1 = _ld_keep_v8(gate_p + cutlass.Int64(32))

                            if cutlass.const_expr(self.direct_store):
                                x1_0 = []
                                x1_1 = []
                                for w in cutlass.range_constexpr(8):
                                    a_b2 = _pack_bf16x2(tTR_rAcc[2 * w], tTR_rAcc[2 * w + 1])
                                    x1_0.append(_fma_bf16x2(g0[w], a_b2, r0[w]))
                                for w in cutlass.range_constexpr(8):
                                    idx0 = 16 + 2 * w
                                    a_b2 = _pack_bf16x2(tTR_rAcc[idx0], tTR_rAcc[idx0 + 1])
                                    x1_1.append(_fma_bf16x2(g1[w], a_b2, r1[w]))
                                if row < seq_len:
                                    out_p = out_row_p + col_bytes
                                    if cutlass.const_expr(self.c_hint == "normal"):
                                        _st_normal_v8(out_p, x1_0)
                                        _st_normal_v8(out_p + cutlass.Int64(32), x1_1)
                                    else:
                                        _st_stream_v8(out_p, x1_0)
                                        _st_stream_v8(out_p + cutlass.Int64(32), x1_1)
                            else:
                                if cutlass.const_expr(self.packed_epi_store):
                                    for w in cutlass.range_constexpr(8):
                                        a_b2 = _pack_bf16x2(tTR_rAcc[2 * w], tTR_rAcc[2 * w + 1])
                                        tTR_rCu[w] = _fma_bf16x2(g0[w], a_b2, r0[w])
                                    for w in cutlass.range_constexpr(8):
                                        idx0 = 16 + 2 * w
                                        a_b2 = _pack_bf16x2(tTR_rAcc[idx0], tTR_rAcc[idx0 + 1])
                                        tTR_rCu[8 + w] = _fma_bf16x2(g1[w], a_b2, r1[w])
                                else:
                                    for w in cutlass.range_constexpr(8):
                                        a_b2 = _pack_bf16x2(tTR_rAcc[2 * w], tTR_rAcc[2 * w + 1])
                                        x1_b2 = _fma_bf16x2(g0[w], a_b2, r0[w])
                                        lo_f, hi_f = _unpack_bf16x2(x1_b2)
                                        tTR_rAcc[2 * w] = lo_f
                                        tTR_rAcc[2 * w + 1] = hi_f
                                    for w in cutlass.range_constexpr(8):
                                        idx0 = 16 + 2 * w
                                        a_b2 = _pack_bf16x2(tTR_rAcc[idx0], tTR_rAcc[idx0 + 1])
                                        x1_b2 = _fma_bf16x2(g1[w], a_b2, r1[w])
                                        lo_f, hi_f = _unpack_bf16x2(x1_b2)
                                        tTR_rAcc[idx0] = lo_f
                                        tTR_rAcc[idx0 + 1] = hi_f
                                    tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))

                                c_buffer = sub % self.num_c_stage
                                cute.copy(
                                    tiled_copy_r2s,
                                    tRS_rC,
                                    tRS_sC[(None, None, None, c_buffer)],
                                )
                                cute.arch.fence_proxy("async.shared", space="cta")
                                if cutlass.const_expr(self.fast_c_ring):
                                    if is_store_warp:
                                        cute.arch.cp_async_bulk_wait_group(
                                            self.num_c_stage - 2, read=True
                                        )
                                    epilog_sync_barrier.arrive_and_wait()
                                    if is_store_warp:
                                        cute.copy(
                                            tma_atom_c,
                                            bSG_sC[(None, c_buffer)],
                                            bSG_gC[(None, sub)],
                                            cache_policy=cutlass.Int64(L2_HINTS[self.c_hint]),
                                        )
                                        cute.arch.cp_async_bulk_commit_group()
                                else:
                                    epilog_sync_barrier.arrive_and_wait()
                                    if is_store_warp:
                                        cute.copy(
                                            tma_atom_c,
                                            bSG_sC[(None, c_buffer)],
                                            bSG_gC[(None, sub)],
                                            cache_policy=cutlass.Int64(L2_HINTS[self.c_hint]),
                                        )
                                        c_pipeline.producer_commit()
                                        c_pipeline.producer_acquire()
                                    epilog_sync_barrier.arrive_and_wait()
                    else:
                        with cute.arch.elect_one():
                            acc_pipe.consumer_release(acc_cs)

                    acc_cs.advance()

                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )

                if cutlass.const_expr(not self.direct_store):
                    if cutlass.const_expr(self.fast_c_ring):
                        if is_store_warp:
                            cute.arch.cp_async_bulk_wait_group(0, read=False)
                    else:
                        c_pipeline.producer_tail()
                epilog_sync_barrier.arrive_and_wait()
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    GemmGatedResPersistent.kernel.set_name_prefix(
        GemmGatedResPersistent.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


_COMPILED_PERSISTENT: dict[tuple[int, int], Any] = {}


def _get_compiled_persistent(device_idx: int, k_dim: int):
    key = (device_idx, k_dim)
    compiled = _COMPILED_PERSISTENT.get(key)
    if compiled is not None:
        return compiled
    if not _CUTE_DSL_AVAILABLE:
        raise RuntimeError(
            "CuTe-DSL (nvidia-cutlass-dsl) is required for gemm_gated_res_persistent."
        )
    op = GemmGatedResPersistent(k_dim=k_dim, **_ACTIVE_PERSISTENT_CONFIG)
    sym_s = cute.sym_int()
    sym_g_rows = cute.sym_int()
    sym_g_stride0 = cute.sym_int(divisibility=16)
    fake_x = make_fake_compact_tensor(
        cutlass.BFloat16, (sym_s, k_dim), stride_order=(1, 0), assumed_align=16
    )
    fake_w = make_fake_compact_tensor(
        cutlass.BFloat16, (N_DIM, k_dim), stride_order=(1, 0), assumed_align=16
    )
    fake_res = make_fake_compact_tensor(
        cutlass.BFloat16, (sym_s, N_DIM), stride_order=(1, 0), assumed_align=16
    )
    fake_gate = cute.runtime.make_fake_tensor(
        cutlass.BFloat16,
        (sym_g_rows, N_DIM),
        stride=(sym_g_stride0, 1),
        assumed_align=16,
    )
    fake_idx = make_fake_compact_tensor(cutlass.Int32, (sym_s,), stride_order=(0,), assumed_align=4)
    fake_out = make_fake_compact_tensor(
        cutlass.BFloat16, (sym_s, N_DIM), stride_order=(1, 0), assumed_align=16
    )
    fake_stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(
        op,
        fake_x,
        fake_w,
        fake_res,
        fake_gate,
        fake_idx,
        fake_out,
        fake_stream,
        options="--enable-tvm-ffi",
    )
    _COMPILED_PERSISTENT[key] = compiled
    return compiled


def h3_gemm_gated_res_persistent(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    idx: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Blackwell SM100 CuTe-DSL ``residual_new = fma_bf16x2(gate[idx], bf16(x @ W.T), residual)``.

    Args:
        x: ``[S, K]`` or ``[1, S, K]`` CUDA BF16 input (``K in {7168, 14336}``).
        weight: ``[5376, K]`` CUDA BF16 weight.
        residual: ``[S, 5376]`` or ``[1, S, 5376]`` CUDA BF16 residual (may alias ``out``).
        gate: ``[G, 5376]`` CUDA BF16 gate slice (row stride multiple of 16 elements).
        idx: ``[S]`` CUDA int32/int64 modality index into ``gate``.
        out: optional ``[S, 5376]`` / ``[1, S, 5376]`` CUDA BF16 output buffer.
    """
    is_3d = x.ndim == 3
    if is_3d:
        if x.shape[0] != 1:
            raise ValueError(f"Expected batch==1 for 3D x, got {tuple(x.shape)}")
        x2 = x.reshape(-1, x.shape[-1])
        res2 = residual.reshape(-1, residual.shape[-1])
    else:
        x2 = x
        res2 = residual
    if not x2.is_contiguous() or (x2.data_ptr() % 16) != 0:
        x2 = x2.contiguous().clone()
    if not weight.is_contiguous() or (weight.data_ptr() % 16) != 0:
        weight = weight.contiguous().clone()
    if not res2.is_contiguous() or (res2.data_ptr() % 32) != 0:
        res2 = res2.contiguous().clone()
    if gate.stride(-1) != 1 or (gate.stride(0) % 16) != 0 or (gate.data_ptr() % 32) != 0:
        gate = gate.contiguous().clone()
    idx_i32 = (
        idx.to(torch.int32).contiguous()
        if idx.dtype != torch.int32 or not idx.is_contiguous()
        else idx
    )

    S, K = x2.shape
    if K not in SUPPORTED_K_DIMS or weight.shape != (N_DIM, K):
        raise ValueError(f"Unsupported shapes x={tuple(x2.shape)}, weight={tuple(weight.shape)}")
    if out is None:
        out2 = torch.empty((S, N_DIM), dtype=torch.bfloat16, device=x2.device)
    else:
        out2 = out.reshape(-1, N_DIM)
        if not out2.is_contiguous() or (out2.data_ptr() % 32) != 0:
            raise ValueError("out must be contiguous and 32-byte aligned")

    if S == 0:
        return out2.view(residual.shape)

    dev_idx = x2.device.index if x2.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(x2.device):
        _get_compiled_persistent(dev_idx, K)(x2, weight, res2, gate, idx_i32, out2)
    return out2.view(residual.shape) if out is None else out


__all__ = [
    "DOWN_PROJ_K_DIM",
    "N_DIM",
    "SUPPORTED_K_DIMS",
    "TO_OUT_K_DIM",
    "gemm_gated_res_persistent_available",
    "h3_gemm_gated_res_persistent",
]
