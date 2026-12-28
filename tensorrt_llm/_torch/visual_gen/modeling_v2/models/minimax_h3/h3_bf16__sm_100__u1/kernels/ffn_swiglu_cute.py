# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused FFN Gate+Up+SwiGLU kernel.

SM100 Blackwell persistent warp-specialized 2-CTA CuTe-DSL FFN SwiGLU
tcgen05 GEMM + fused SwiGLU epilogue in an opaque
``torch.library.custom_op("trtllm::minimax_h3_v2_ffn_swiglu_cute_u1")`` safe for
``torch.compile(fullgraph=True)``.

Uses the certified single-kernel schedule ``w5_packed_tail_clc3``:
  - Preferred ``(4, 1)`` cluster with ``(2, 1)`` hardware fallback, ``nsub=2``,
    ``a_collector=True``, ``group_n=8``, ``clc_stages=3``.
  - Overlapped TMA C-store (``overlap_c=True``).
  - Default ``ffn_swiglu_cute`` preserves stock BF16 pre-activation rounding and
    3-iteration Newton-Raphson reciprocal (``round_preact_bf16=True, newton_iters=3``).
  - Opt-in ``ffn_swiglu_cute_fast`` (used only by the SM100 BF16 u1 target) skips
    redundant BF16 pre-rounding and uses 1 Newton-Raphson iteration
    (``round_preact_bf16=False, newton_iters=1``).
  - In-kernel packed dual-N L2-hot tail when ``0 < M % 512 <= 256`` (zero extra
    tail kernel launches, zero cold weight re-reads).

Weight layout contract:
    ``weight`` has shape ``[28672, 5376]`` (``[2 * I_DIM, K_DIM]``), row-major stacked
    ``[gate; up]`` where ``gate = weight[:14336]`` and ``up = weight[14336:]`` — identical
    to ``GatedMLP.gate_up_proj.weight`` in ``components/mlp.py``.
"""

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

try:
    from .....catalog.gemm.gate_up_swiglu_quack import (
        gate_up_swiglu_quack_available,
        gate_up_swiglu_quack_bf16,
        gate_up_swiglu_quack_shape_ok,
    )
except ImportError:
    from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.gemm.gate_up_swiglu_quack import (
        gate_up_swiglu_quack_available,
        gate_up_swiglu_quack_bf16,
        gate_up_swiglu_quack_shape_ok,
    )

# Problem constants (fixed by the MiniMax-H3 FFN geometry).
K_DIM = 5376
I_DIM = 14336
N_DIM = 2 * I_DIM

LOG2E = 1.4426950408889634

# L2 eviction-priority cache hints for TMA loads/stores (createpolicy encodings).
L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

# Certified SM100 FFN schedule identifier.
DEFAULT_VARIANT = "w5_packed_tail_clc3"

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
        )
        lo = llvm.inline_asm(
            T.f32(),
            [packed],
            "{\n.reg .b32 t;\nshl.b32 t, $1, 16;\nmov.b32 $0, t;\n}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        hi = llvm.inline_asm(
            T.f32(),
            [packed],
            "{\n.reg .b32 t;\nand.b32 t, $1, 0xffff0000;\nmov.b32 $0, t;\n}",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
        return cutlass.Float32(lo), cutlass.Float32(hi)

    def _regroup_mma_modes(tensor):
        """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    class GateUpSwiGLU:
        """Persistent warp-specialized 2-CTA tcgen05 GEMM with fused SwiGLU epilogue.

        The weight [2I, K] is viewed through a hierarchical N mode ((H, 2, I/H), K) so that every
        256-wide MMA N tile holds H=128 gate rows followed by the matching 128 up rows. The pair's
        accumulator therefore has gate in TMEM columns [0, 128) and up in [128, 256) for the same
        128 output columns, and the epilogue writes silu(gate) * up directly.
        """

        def __init__(
            self,
            cluster_shape_mn=(2, 1),
            preferred_cluster_mn=(4, 1),
            nsub=2,
            epi_groups=4,
            hold=0,
            a_collector=True,
            group_n=8,
            a_hint="first",
            b_hint=None,
            c_hint="first",
            epi_n=32,
            mma_inst_tile_k=4,
            clc_stages=3,
            round_preact_bf16=True,
            newton_iters=3,
        ):
            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, 256)
            self.half_n = self.mma_tiler_mn[1] // 2
            self.cluster_shape_mn = cluster_shape_mn
            self.preferred_cluster_mn = preferred_cluster_mn
            slot_mn = preferred_cluster_mn
            self.slot_m = slot_mn[0]
            self.slot_n = slot_mn[1]
            self.nsub = nsub
            self.hold = hold
            self.a_collector = a_collector
            assert self.slot_m == 4 and self.slot_n == 1
            assert self.nsub == 2
            assert group_n % 2 == 0
            self.group_n = group_n
            self.a_hint = a_hint
            self.b_hint = b_hint
            self.c_hint = c_hint
            self.epi_n = epi_n
            self.mma_inst_tile_k = mma_inst_tile_k
            self.clc_stages = int(clc_stages)
            assert self.clc_stages >= 1
            self.round_preact_bf16 = bool(round_preact_bf16)
            self.newton_iters = int(newton_iters)
            assert self.newton_iters >= 1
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
            self.out_cta_tile = (self.cta_tile_shape_mnk[0], self.half_n)

            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.pref_cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.preferred_cluster_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )

            self.epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )

            self.num_acc_stage = 1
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
            mX: cute.Tensor,
            mW: cute.Tensor,
            mOut: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream,
        ):
            S = mX.shape[0]
            K = K_DIM
            inter_dim = I_DIM
            H = self.half_n
            a = cute.make_tensor(mX.iterator, cute.make_layout((S, K, 1), stride=(K, 1, 0)))
            b = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((H, 2, inter_dim // H), K, 1),
                    stride=((K, inter_dim * K, H * K), 1, 0),
                ),
            )
            c = cute.make_tensor(
                mOut.iterator, cute.make_layout((S, inter_dim, 1), stride=(inter_dim, 1, 0))
            )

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
            num_n_clusters = inter_dim // H // self.nsub // self.slot_n
            assert num_n_clusters * H * self.nsub * self.slot_n == inter_dim
            assert num_n_clusters % self.group_n == 0

            pair_tile_m = self.mma_tiler_mn[0]
            num_m_full = S // slot_tile_m
            rem = S - num_m_full * slot_tile_m
            use_packed = cutlass.Int32((rem > 0) & (rem <= pair_tile_m))
            num_m_ceil = (S + (slot_tile_m - 1)) // slot_tile_m
            num_m_clusters = num_m_ceil + use_packed * (num_m_full - num_m_ceil)
            tail_slots_per_grp = use_packed * (self.group_n // 2)
            slots_per_grp = num_m_clusters * self.group_n + tail_slots_per_grp
            num_slot_tiles = (num_n_clusters // self.group_n) * slots_per_grp
            grid = (self.slot_m, self.slot_n, num_slot_tiles)

            kernel_obj = self.ffn_swiglu_cute_kernel(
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
                self.pref_cluster_layout_vmnk,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                num_m_clusters,
                tail_slots_per_grp,
            )
            kernel_obj.launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.preferred_cluster_mn, 1),
                fallback_cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
                smem_merge_branch_allocs=True,
            )

        @cute.jit
        def _clc_next(self, clc_pipeline, clc_state, clc_response_ptr, rank):
            clc_pipeline.consumer_wait(clc_state)
            resp_ptr = clc_response_ptr
            if cutlass.const_expr(self.clc_stages > 1):
                resp_ptr = (clc_response_ptr + clc_state.index * 4).align(16)
            rx, _, rz, vld = cute.arch.clc_response(resp_ptr)
            cute.arch.fence_proxy("async.shared", space="cta")
            clc_pipeline.consumer_release(clc_state)
            clc_state.advance()
            return rx + rank, rz, vld != 0, clc_state

        def _tile_mn_packed(self, tile_idx, num_m_main, tail_slots_per_grp, x_cta):
            """Decode slot ``tile_idx`` -> ``(m_pair, cta_m, n_t, is_tail)`` for packed dual-N tail."""
            main_in_grp = num_m_main * self.group_n
            slots_per_grp = main_in_grp + tail_slots_per_grp
            grp = tile_idx // slots_per_grp
            r = tile_idx - grp * slots_per_grp
            pair_in_slot = x_cta // 2
            is_tail = r >= main_in_grp
            t = cutlass.Int32(is_tail)

            m_cl = r // self.group_n
            n_main = grp * self.group_n + (r - m_cl * self.group_n)
            m_pair_main = m_cl * 2 + pair_in_slot
            cta_m_main = m_cl * 4 + x_cta

            ts = r - main_in_grp
            m_pair_tail = num_m_main * 2
            cta_m_tail = num_m_main * 4 + (x_cta & 1)
            n_tail = grp * self.group_n + ts * 2 + pair_in_slot

            m_pair = m_pair_main + t * (m_pair_tail - m_pair_main)
            cta_m = cta_m_main + t * (cta_m_tail - cta_m_main)
            n_t = n_main + t * (n_tail - n_main)
            return m_pair, cta_m, n_t, is_tail

        @cute.kernel
        def ffn_swiglu_cute_kernel(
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
            pref_cluster_layout_vmnk: cute.Layout,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
            tail_slots_per_grp: cutlass.Int32,
        ):
            cbdim_x, _, _ = cute.arch.block_in_cluster_dim()
            if cbdim_x == self.preferred_cluster_mn[0]:
                self._body(
                    tiled_mma,
                    tma_atom_a_p,
                    mA_mkl_p,
                    tma_atom_b_p,
                    mB_nkl_p,
                    tma_atom_b,
                    mB_nkl,
                    tma_atom_c,
                    mC_mnl,
                    pref_cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    num_m_clusters,
                    tail_slots_per_grp,
                    self.preferred_cluster_mn,
                )
            else:
                self._body(
                    tiled_mma,
                    tma_atom_a,
                    mA_mkl,
                    tma_atom_b,
                    mB_nkl,
                    tma_atom_b,
                    mB_nkl,
                    tma_atom_c,
                    mC_mnl,
                    cluster_layout_vmnk,
                    a_smem_layout_staged,
                    b_smem_layout_staged,
                    c_smem_layout_staged,
                    epi_tile,
                    num_m_clusters,
                    tail_slots_per_grp,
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
            tma_atom_b_u: cute.CopyAtom,
            mB_nkl_u: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
            tail_slots_per_grp: cutlass.Int32,
            cluster_shape_mn: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_b_u)
                cpasync.prefetch_descriptor(tma_atom_c)

            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

            bidx, _, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
            is_leader_cta = mma_tile_coord_v == 0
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
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.clc_stages * 2]
                clc_response: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Int32, self.clc_stages * 4], 16
                ]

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
            for j in cutlass.range_constexpr(self.nsub):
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

            gB_nkl_u = cute.local_tile(
                mB_nkl_u, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tCgB_u = thr_mma.partition_B(gB_nkl_u)
            b_cta_layout_u = cute.make_layout((1,))
            tBsBs_u = []
            tBgB_u = None
            for j in cutlass.range_constexpr(self.nsub):
                tBsB_uj, tBgB_u = cpasync.tma_partition(
                    tma_atom_b_u,
                    0,
                    b_cta_layout_u,
                    cute.group_modes(sBs[j], 0, 3),
                    cute.group_modes(tCgB_u, 0, 3),
                )
                tBsBs_u.append(tBsB_uj)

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

            # Scheduler warp (CTA 0 only)
            if warp_idx == self.sched_warp_id:
                if cta_rank_in_cluster == 0:
                    clc_prod_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.ProducerConsumer, self.clc_stages
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        clc_pipeline.producer_acquire(clc_prod_state)
                        mbar_addr = clc_pipeline.producer_get_barrier(clc_prod_state)
                        resp_ptr = clc_response_ptr
                        if cutlass.const_expr(self.clc_stages > 1):
                            resp_ptr = (clc_response_ptr + clc_prod_state.index * 4).align(16)
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar_addr, resp_ptr)
                        clc_prod_state.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    clc_pipeline.producer_tail(clc_prod_state)

            # TMA load warp
            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_pair, _, n_t, is_tail = self._tile_mn_packed(
                        tile_idx, num_m_clusters, tail_slots_per_grp, x_cta
                    )
                    tAgA_slice = tAgA[(None, m_pair, None, 0)]
                    tBgB_slices = [
                        tBgB[(None, n_t * self.nsub + j, None, 0)] for j in range(self.nsub)
                    ]
                    tBgB_u_slices = [
                        tBgB_u[(None, n_t * self.nsub + j, None, 0)] for j in range(self.nsub)
                    ]
                    ab_producer.reset()

                    if is_tail:
                        peek_ab_empty_status = ab_producer.try_acquire()
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                            cute.copy(
                                tma_atom_a,
                                tAgA_slice[(None, handle.count)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                                cache_policy=cutlass.Int64(L2_HINTS["last"]),
                            )
                            for j in cutlass.range_constexpr(self.nsub):
                                cute.copy(
                                    tma_atom_b_u,
                                    tBgB_u_slices[j][(None, handle.count)],
                                    tBsBs_u[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=a_full_mcast_mask,
                                    cache_policy=cutlass.Int64(L2_HINTS["first"]),
                                )
                            peek_ab_empty_status = cutlass.Boolean(1)
                            if handle.count + 1 < k_tile_cnt:
                                peek_ab_empty_status = ab_producer.try_acquire()
                    else:
                        peek_ab_empty_status = ab_producer.try_acquire()
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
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

            # MMA warp (nsub == 2 with A-collector steady state)
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
                P = self.hold if self.hold > 0 else self.num_ab_stage
                assert P <= self.num_ab_stage and k_tile_cnt >= 2 * P
                accs = [tCtAcc_base[(None, None, None, j)] for j in range(2)]
                stage_bytes = cute.size_in_bytes(
                    self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                )
                kphase_bytes = cute.size(tiled_mma.shape_mnk, mode=[2]) * (self.a_dtype.width // 8)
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
                    prims.make_tmem_ptr(accs[j].iterator.toint(), self.acc_dtype) for j in range(2)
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
                        for k_tile in cutlass.range(P, k_tile_cnt - P, 1, unroll=1):
                            h = ab_consumer.wait_and_advance()
                            soff = cutlass.Int32(h.index) * stage_bytes
                            da = desc_a_root.advance_start_address(soff)
                            db0 = desc_b_roots[0].advance_start_address(soff)
                            db1 = desc_b_roots[1].advance_start_address(soff)
                            if prims.elect_sync():
                                for kp in cutlass.range_constexpr(num_kphase):
                                    koff = kp * kphase_bytes
                                    dak = da.advance_start_address(koff)
                                    prims.tcgen05_mma(
                                        prims.Tcgen05MMAKind.F16,
                                        prims.CTAGroup.CTA_2,
                                        acc_tmem[0],
                                        dak,
                                        db0.advance_start_address(koff),
                                        idesc,
                                        True,
                                        collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                    )
                                    prims.tcgen05_mma(
                                        prims.Tcgen05MMAKind.F16,
                                        prims.CTAGroup.CTA_2,
                                        acc_tmem[1],
                                        dak,
                                        db1.advance_start_address(koff),
                                        idesc,
                                        True,
                                        collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                    )
                            h.release()
                        held2 = []
                        for kk in cutlass.range_constexpr(P):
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

            # Epilogue warps: TMEM -> RMEM -> silu(gate)*up (1-iter Newton) -> SMEM -> overlapped TMA store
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

                num_sub = self.half_n // self.epi_n
                tile_idx = bidz
                x_cta = bidx
                num_tiles_executed = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                while valid:
                    _, cta_m, n_t, _ = self._tile_mn_packed(
                        tile_idx, num_m_clusters, tail_slots_per_grp, x_cta
                    )
                    n_local = (num_sub * self.nsub) // self.epi_groups
                    num_prev_subtiles = num_tiles_executed * n_local

                    for local in cutlass.range_constexpr(n_local):
                        j = (local * self.epi_groups) // num_sub
                        sub = (local * self.epi_groups) % num_sub + epi_group
                        first_of_j = (local * self.epi_groups) % num_sub == 0
                        last_of_j = ((local + 1) * self.epi_groups) % num_sub == 0
                        if cutlass.const_expr(first_of_j):
                            if cutlass.const_expr(j == 0):
                                acc_pipes[0].consumer_wait(acc_cs0)
                            else:
                                acc_pipes[1].consumer_wait(acc_cs1)

                        bSG_gC = bSG_gC_partitioned[
                            (None, None, None, cta_m, n_t * self.nsub + j, 0)
                        ]
                        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, j)]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rG)
                        cute.copy(
                            tiled_copy_t2r, tTR_tAcc[(None, None, None, sub + num_sub)], tTR_rU
                        )

                        if cutlass.const_expr(last_of_j):
                            cute.arch.fence_view_async_tmem_load()
                            if cutlass.const_expr(j == 0):
                                with cute.arch.elect_one():
                                    acc_pipes[0].consumer_release(acc_cs0)
                                acc_cs0.advance()
                            else:
                                with cute.arch.elect_one():
                                    acc_pipes[1].consumer_release(acc_cs1)
                                acc_cs1.advance()

                        if cutlass.const_expr(self.round_preact_bf16):
                            for i in cutlass.range_constexpr(cute.size(tTR_rG) // 2):
                                tTR_rG[2 * i], tTR_rG[2 * i + 1] = _round_bf16x2(
                                    tTR_rG[2 * i], tTR_rG[2 * i + 1]
                                )
                                tTR_rU[2 * i], tTR_rU[2 * i + 1] = _round_bf16x2(
                                    tTR_rU[2 * i], tTR_rU[2 * i + 1]
                                )
                        g = tTR_rG.load()
                        u = tTR_rU.load()
                        e_arg = g * (-LOG2E)
                        e_arg = cute.where(e_arg > 100.0, cute.full_like(e_arg, 100.0), e_arg)
                        d = cute.exp2(e_arg, fastmath=True) + 1.0
                        tTR_rD.store(d)
                        d_bits = tTR_rDi.load()
                        tTR_rRi.store(cute.full_like(d_bits, 0x7EF311C7) - d_bits)
                        r = tTR_rR.load()
                        for _ in cutlass.range_constexpr(self.newton_iters):
                            r = r + r * (1.0 - d * r)
                        y = (g * r) * u
                        tTR_rC.store(y.to(self.c_dtype))

                        c_buffer = c_buf_base + (num_prev_subtiles + local) % c_stage_per_group
                        if is_store_warp:
                            cute.arch.cp_async_bulk_wait_group(c_stage_per_group - 1, read=True)
                        epilog_sync_barrier.arrive_and_wait()
                        cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                        cute.arch.fence_proxy("async.shared", space="cta")
                        epilog_sync_barrier.arrive_and_wait()
                        if is_store_warp:
                            cute.copy(
                                tma_atom_c,
                                bSG_sC[(None, c_buffer)],
                                bSG_gC[(None, sub)],
                                cache_policy=cutlass.Int64(L2_HINTS[self.c_hint]),
                            )
                            cute.arch.cp_async_bulk_commit_group()

                    num_tiles_executed += 1
                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )

                if is_store_warp:
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)


CONFIG = dict(
    cluster_shape_mn=(2, 1),
    preferred_cluster_mn=(4, 1),
    nsub=2,
    epi_groups=4,
    hold=0,
    a_collector=True,
    group_n=8,
    a_hint="first",
    b_hint=None,
    c_hint="first",
    epi_n=32,
    mma_inst_tile_k=4,
    clc_stages=3,
)

_compiled = {}
_ffn_swiglu_cute_failed = False


def ffn_swiglu_cute_available() -> bool:
    """Return True when the SM100+ CuTe-DSL FFN Gate+Up+SwiGLU kernel can run."""
    return (
        not _ffn_swiglu_cute_failed
        and _CUTE_DSL_AVAILABLE
        and torch.cuda.is_available()
        and get_sm_version() >= 100
    )


def ffn_swiglu_cute_shape_ok(weight_shape: tuple[int, ...], in_features: int) -> bool:
    """Return True when projection dimensions match the compiled H3 FFN shape."""
    return tuple(weight_shape) == (N_DIM, K_DIM) and in_features == K_DIM


def _ensure_aligned_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 15) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    round_preact_bf16: bool = True,
    newton_iters: int = 3,
):
    round_flag = bool(round_preact_bf16)
    iters = int(newton_iters)
    key = (x.device.index, round_flag, iters)
    fn = _compiled.get(key)
    if fn is None:
        with torch.cuda.device(x.device):
            gemm = GateUpSwiGLU(
                **CONFIG,
                round_preact_bf16=round_flag,
                newton_iters=iters,
            )
            hw = utils.HardwareInfo()
            max_active_clusters = hw.get_max_active_clusters(
                gemm.cluster_shape_mn[0] * gemm.cluster_shape_mn[1]
            )
            s_sym = cute.sym_int()
            x_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, K_DIM), stride=(K_DIM, 1), assumed_align=16
            )
            w_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (N_DIM, K_DIM), stride=(K_DIM, 1), assumed_align=16
            )
            o_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, I_DIM), stride=(I_DIM, 1), assumed_align=16
            )
            fn = cute.compile(
                gemm,
                x_fake,
                w_fake,
                o_fake,
                max_active_clusters,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled[key] = fn
    return fn


@torch.no_grad()
def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    round_preact_bf16: bool = True,
    newton_iters: int = 3,
) -> None:
    """Execute the compiled CuTe-DSL FFN Gate+Up+SwiGLU kernel into preallocated ``out``."""
    fn = _get_compiled(
        x,
        weight,
        out,
        round_preact_bf16=round_preact_bf16,
        newton_iters=newton_iters,
    )
    fn(x, weight, out)


def _fallback_gate_up_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if (
        gate_up_swiglu_quack_available()
        and x.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and gate_up_swiglu_quack_shape_ok(x.shape[1], weight.shape[0] // 2)
    ):
        try:
            return gate_up_swiglu_quack_bf16(x, weight)
        except Exception as exc:
            logger.warning(f"QuACK gemm_act fallback failed. Using unfused BF16 SwiGLU: {exc}")
    gate, up = F.linear(x, weight).chunk(2, dim=-1)
    return F.silu(gate) * up


def _run_ffn_swiglu_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    round_preact_bf16: bool,
    newton_iters: int,
) -> torch.Tensor:
    global _ffn_swiglu_cute_failed
    if x.ndim != 2 or weight.ndim != 2 or weight.shape[1] != x.shape[1] or weight.shape[0] % 2:
        raise ValueError(
            "Expected 2D x [M, K] and weight [2I, K], got "
            f"x={tuple(x.shape)} weight={tuple(weight.shape)}."
        )
    if x.shape[0] == 0:
        return torch.empty((0, weight.shape[0] // 2), dtype=x.dtype, device=x.device)
    cache_key = (x.device.index, bool(round_preact_bf16), int(newton_iters))
    if (
        not _ffn_swiglu_cute_failed
        and _CUTE_DSL_AVAILABLE
        and x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and weight.shape == (N_DIM, K_DIM)
        and x.shape[1] == K_DIM
        and torch.cuda.get_device_capability(x.device)[0] >= 10
        and (cache_key in _compiled or not torch.cuda.is_current_stream_capturing())
    ):
        try:
            x_c = _ensure_aligned_contiguous(x)
            w_c = _ensure_aligned_contiguous(weight)
            out = torch.empty((x_c.shape[0], I_DIM), dtype=x_c.dtype, device=x_c.device)
            run(
                x_c,
                w_c,
                out,
                round_preact_bf16=round_preact_bf16,
                newton_iters=newton_iters,
            )
            return out
        except Exception as exc:
            _ffn_swiglu_cute_failed = True
            logger.warning(
                f"CuTe-DSL FFN Gate+Up+SwiGLU failed; falling back to QuACK/unfused BF16 SwiGLU: {exc}"
            )
    return _fallback_gate_up_swiglu(x, weight)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ffn_swiglu_cute_u1",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def ffn_swiglu_cute(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Opaque custom op for H3 BF16 FFN Gate+Up+SwiGLU with stock epilogue arithmetic."""
    return _run_ffn_swiglu_cute(x, weight, round_preact_bf16=True, newton_iters=3)


@ffn_swiglu_cute.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0] // 2), dtype=x.dtype, device=x.device)


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ffn_swiglu_cute_fast_u1",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def ffn_swiglu_cute_fast(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Opt-in SM100 u1 FFN Gate+Up+SwiGLU custom op (no BF16 pre-round, 1 Newton iter)."""
    return _run_ffn_swiglu_cute(x, weight, round_preact_bf16=False, newton_iters=1)


@ffn_swiglu_cute_fast.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0] // 2), dtype=x.dtype, device=x.device)


__all__ = [
    "CONFIG",
    "DEFAULT_VARIANT",
    "I_DIM",
    "K_DIM",
    "N_DIM",
    "ffn_swiglu_cute",
    "ffn_swiglu_cute_available",
    "ffn_swiglu_cute_fast",
    "ffn_swiglu_cute_shape_ok",
    "run",
]
