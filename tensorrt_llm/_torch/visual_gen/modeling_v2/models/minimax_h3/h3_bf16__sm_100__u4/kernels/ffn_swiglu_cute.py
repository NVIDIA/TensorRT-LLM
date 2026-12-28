# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 Blackwell SM100 CuTe-DSL fused FFN Gate+Up+SwiGLU kernel (R4 zero-dead-row schedules).

SM100 Blackwell persistent warp-specialized 2-CTA CuTe-DSL FFN SwiGLU
tcgen05 GEMM + fused SwiGLU epilogue in an opaque
``torch.library.custom_op("trtllm::minimax_h3_v2_ffn_swiglu_cute_u4")`` safe for
``torch.compile(fullgraph=True)``.

Round-4 zero-dead-row schedules (selectable via ``TRTLLM_H3_FFN_SWIGLU_SCHEDULE``):
- ``stock_4cta``: preferred 4x1 cluster (``slot_tile_m=512``, ``nsub=2``, ``epi_groups=4``,
  ``a_collector=True``, ``group_n=8``, ``a_hint="first"``) — optimal when ``M % 512 == 0``
  (e.g. ``M=9216, 9728``).
- ``slot_m2_2cta``: 2-CTA 256-row persistent CLC (``preferred_cluster_mn=None``, ``slot_tile_m=256``,
  ``nsub=2``, ``epi_groups=4``, ``a_collector=True``, ``group_n=8``) — 1 launch, 0 dead rows on
  ``M=9216/9472/9728``, symbolic ``M`` (0 recompiles across all prompt shapes).
- ``slot_m2_2cta_gn4``: 2-CTA 256-row persistent CLC with ``group_n=4`` (2x denser concurrent L2
  weight sharing).
- ``slot_m2_2cta_gm19``: 2-CTA 256-row persistent CLC with ``group_m=19``, ``a_hint="last"``,
  ``b_hint="first"`` (splits ``9216/9472/9728`` into two ~50 MB L2-resident A-bands -> -30% HBM
  read traffic under ``SwPowerCap``).
- ``split_4cta_u8tail`` (alias ``split_4cta_main_2cta_tail``): 4-CTA 512-row main for
  ``(M // 512) * 512`` + compact 2-CTA dual-tile ``(256+128)`` tail from ``ffn_swiglu_cute_u8``
  for ``0 < M % 512 <= 384`` (0 dead rows on ``M=9472`` and halves dead rows on unpadded VGX
  ``M=9474/9475/9478`` from 250 -> 122!).
- ``split_4cta_2ctatail``: 4-CTA 512-row main for ``(M // 512) * 512`` + compact 2-CTA ``nsub=1``
  ``GateUpSwiGLU`` tail (112 2-CTA clusters = 224 CTAs) for ``0 < M % 512 <= 256``.
- ``u8_banded``: single-launch 2-CTA dual-tile banded ``ffn_swiglu_cute_u8`` (``TAIL_L2_COLS=42``
  ``EVICT_NORMAL`` for immediate ``down_proj`` L2 hits).
- ``auto`` (default): ``stock_4cta`` when ``M % 512 == 0`` (or ``M < 512`` / ``M % 512 > 384``),
  ``slot_m2_2cta`` when ``0 < M % 512 <= 256`` (``M=9472``), and ``split_4cta_u8tail`` when
  ``256 < M % 512 <= 384`` (unpadded VGX ``M=9474/9475/9478``).

Weight layout contract:
    ``weight`` has shape ``[28672, 5376]`` (``[2 * I_DIM, K_DIM]``), row-major stacked
    ``[gate; up]`` where ``gate = weight[:14336]`` and ``up = weight[14336:]`` — identical
    to ``GatedMLP.gate_up_proj.weight`` in ``components/mlp.py``.
"""

import os

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from .....catalog.gemm.gate_up_swiglu_quack import (
    gate_up_swiglu_quack_available,
    gate_up_swiglu_quack_bf16,
    gate_up_swiglu_quack_shape_ok,
)

# Problem constants (fixed by the MiniMax-H3 FFN geometry).
K_DIM = 5376
I_DIM = 14336
N_DIM = 2 * I_DIM

LOG2E = 1.4426950408889634

# L2 eviction-priority cache hints for TMA loads (createpolicy encodings).
L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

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
            preferred_cluster_mn=None,
            nsub=1,
            epi_groups=1,
            hold=0,
            a_collector=False,
            group_n=16,
            group_m=0,
            a_hint=None,
            b_hint=None,
            epi_n=32,
            mma_inst_tile_k=4,
        ):
            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, 256)
            self.half_n = self.mma_tiler_mn[1] // 2  # output columns per tile
            self.cluster_shape_mn = cluster_shape_mn
            # Optional preferred cluster (e.g. (4, 1): two CTA pairs multicast the weight tile);
            # `cluster_shape_mn` is then the hardware fallback shape for leftover SMs.
            self.preferred_cluster_mn = preferred_cluster_mn
            # A work "slot" is the CTA group along M that shares one N tile: the preferred
            # cluster when given, otherwise the cluster itself.
            self.slot_m = (preferred_cluster_mn or cluster_shape_mn)[0]
            # nsub > 1: each CTA pair computes `nsub` adjacent N tiles per K sweep (one A tile
            # staged against nsub B tiles, nsub TMEM accumulators of 256 columns each).
            self.nsub = nsub
            # nsub == 2: k-blocks issued to one accumulator only at each tile boundary
            # (0 = all operand stages).
            self.hold = hold
            # nsub == 2 steady state: per 16-wide k-phase, issue acc0/acc1 MMAs back to back with
            # the A operand held in the tensor-core collector (FILL then LASTUSE), so A is read
            # from SMEM once per k-phase instead of twice.
            self.a_collector = a_collector
            assert self.slot_m % cluster_shape_mn[0] == 0 and cluster_shape_mn[1] == 1
            # Tile order: groups of `group_n` N tiles, swept along M inside a group.
            self.group_n = group_n
            # group_m > 0: instead group `group_m` cluster rows and sweep N inside a group.
            self.group_m = group_m
            self.a_hint = a_hint
            self.b_hint = b_hint
            self.epi_n = epi_n
            self.mma_inst_tile_k = mma_inst_tile_k
            self.arch = "sm_100"

            self.occupancy = 1
            # Epilogue warp groups: group 0 = warps 0-3, group 1 = warps 6-9 (warp w reads TMEM
            # lanes 32*(w%4)..). Groups take alternate accumulator subtiles.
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
            # Output tile per CTA: (128 rows, 128 cols)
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

            # Epilogue subtile over the accumulator / output: (128, epi_n)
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
            mX: cute.Tensor,  # (S, K)
            mW: cute.Tensor,  # (2I, K)
            mOut: cute.Tensor,  # (S, I)
            max_active_clusters: cutlass.Constexpr,
            stream,
        ):
            S = mX.shape[0]
            K = K_DIM
            inter_dim = I_DIM
            H = self.half_n
            # (M, K, L)
            a = cute.make_tensor(mX.iterator, cute.make_layout((S, K, 1), stride=(K, 1, 0)))
            # ((H, 2, inter_dim/H), K, L): gate block followed by matching up block
            b = cute.make_tensor(
                mW.iterator,
                cute.make_layout(
                    ((H, 2, inter_dim // H), K, 1),
                    stride=((K, inter_dim * K, H * K), 1, 0),
                ),
            )
            # (M, inter_dim, L)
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

            # One grid z-slice per slot tile (slot_m*128 rows x nsub*128 output cols); the
            # resident clusters claim slot tiles dynamically through cluster launch control.
            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            num_n_tiles = inter_dim // H // self.nsub
            assert num_n_tiles * H * self.nsub == inter_dim and (
                self.group_m > 0 or num_n_tiles % self.group_n == 0
            )
            num_slot_tiles = num_m_clusters * num_n_tiles
            grid = (self.slot_m, 1, num_slot_tiles)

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
            # Consume one CLC response: (CTA x offset in the slot, slot tile, valid).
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
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
            cluster_shape_mn: cutlass.Constexpr,
        ):
            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_c)

            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
            is_leader_cta = mma_tile_coord_v == 0
            # CTA pairs per slot share the N tile and take consecutive 256-row M tiles.
            pairs_per_slot = self.slot_m // cute.size(tiled_mma.thr_id.shape)
            pair_in_slot = bidx // cute.size(tiled_mma.thr_id.shape)
            cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
            tidx, _, _ = cute.arch.thread_idx()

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
            # nsub == 1: one double-buffered accumulator pipeline.
            # nsub == 2: one single-stage pipeline per accumulator, so the MMA warp can start the
            # next tile on acc0 while the epilogue still drains acc1 (and vice versa at tile end).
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

            # Cluster launch control: the scheduler warp of the cluster's first CTA
            # cancels the next pending cluster; every role warp of every CTA in the
            # cluster consumes the response (the next slot tile, or none).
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

            # (bM, bK, RestM, RestK, RestL)
            gA_mkl = cute.local_tile(
                mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            # (bN, bK, RestN, RestK, RestL)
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

            # TMEM alloc by the first epilogue warp; MMA + epilogue warps meet at one barrier site.
            tmem.allocate(self.num_tmem_alloc_cols)  # issued by the allocator warp only
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            # Each role starts on the slot tile of its launch position; later slot
            # tiles come from CLC responses (x = CTA offset in the slot, z = tile).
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

            #
            # TMA load warp
            #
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

            #
            # MMA warp
            #
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                if cutlass.const_expr(self.nsub == 1):
                    acc_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )

                    valid = cutlass.Boolean(True)
                    while valid:
                        tCtAccs = [
                            tCtAcc_base[
                                (None, None, None, acc_producer_state.index * self.nsub + j)
                            ]
                            for j in range(self.nsub)
                        ]

                        ab_consumer.reset()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if is_leader_cta:
                            peek_ab_full_status = ab_consumer.try_wait()

                        if is_leader_cta:
                            acc_pipes[0].producer_acquire(acc_producer_state)

                        for k_tile in range(k_tile_cnt):
                            if is_leader_cta:
                                handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                tile_crd = (None, None, None, handle.index)
                                for j in cutlass.range_constexpr(self.nsub):
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                    cute.gemm(
                                        tiled_mma,
                                        tCtAccs[j],
                                        tCrA[tile_crd],
                                        tCrBs[j][tile_crd],
                                        tCtAccs[j],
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
                        # Raw tcgen05 descriptors for the SW128 K-major operand stages
                        # (one 128-byte row per M/N row; 8-row groups 1024 B apart).
                        stage_bytes = cute.size_in_bytes(
                            self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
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
                            # Tile start: first P k-blocks into acc0 only (acc1 may still be draining).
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
                            # Steady state: both accumulators per k-block.
                            for k_tile in cutlass.range(P, k_tile_cnt - P, 1, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                if cutlass.const_expr(self.a_collector):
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
                                else:
                                    crd = (None, None, None, h.index)
                                    for j in cutlass.range_constexpr(2):
                                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                        cute.gemm(
                                            tiled_mma, accs[j], tCrA[crd], tCrBs[j][crd], accs[j]
                                        )
                                h.release()
                            # Tile end: finish acc0 first so its epilogue starts early.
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

            #
            # Epilogue warps: TMEM -> RMEM -> silu(gate)*up -> SMEM -> TMA store
            #
            if warp_idx < self.mma_warp_id or (
                warp_idx > self.tma_warp_id and warp_idx < self.sched_warp_id
            ):
                # Epilogue group and the thread's index within its 128-thread group.
                epi_group = cutlass.Int32(0)
                if warp_idx > self.tma_warp_id:
                    epi_group = (warp_idx - 2) // 4
                epi_tidx = (warp_idx % 4) * 32 + cute.arch.lane_idx()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                # ((128), (256), STAGE)
                tAcc = _regroup_mma_modes(tCtAcc_base)
                # (EPI_M, EPI_N, 1, 256/EPI_N, STAGE)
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
                # (T2R, T2R_M, T2R_N, 1, NSUB_ACC, STAGE)
                tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

                # Output tiles: (128, 128, RestM, RestN, RestL)
                gC_mnl = cute.local_tile(mC_mnl, self.out_cta_tile, (None, None, None))
                # (EPI_M, EPI_N, 1, NSUB, RestM, RestN, RestL)
                gC_epi = cute.flat_divide(gC_mnl, epi_tile)
                tTR_gC = thr_copy_t2r.partition_D(gC_epi)
                tTR_rG = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                tTR_rU = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                tTR_rC = cute.make_rmem_tensor(tTR_rG.shape, self.c_dtype)
                # Scratch fragments for the reciprocal's bit-level initial guess.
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

                # Named barrier per group: 1 for group 0, 3.. for the others (2 is the TMEM alloc).
                epilog_bar_id = cutlass.Int32(self.epilog_sync_bar_id[0])
                if epi_group > 0:
                    epilog_bar_id = epi_group + 2
                epilog_sync_barrier = pipeline.NamedBarrier(
                    barrier_id=epilog_bar_id, num_threads=128
                )
                # TMA-store issuing warp of this group, and its private C staging buffers.
                # First warp of each group issues that group's TMA stores.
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
                        # This group's subtile: accumulator j (static), 32-column slice `sub`.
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
                        # ((ATOM_V, REST_V), 1, NSUB)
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

                        # Mirror the reference: preact rounded to bf16 (packed cvt; a per-element
                        # F2F would load the XU pipe), then SwiGLU in fp32.
                        for i in cutlass.range_constexpr(cute.size(tTR_rG) // 2):
                            tTR_rG[2 * i], tTR_rG[2 * i + 1] = _round_bf16x2(
                                tTR_rG[2 * i], tTR_rG[2 * i + 1]
                            )
                            tTR_rU[2 * i], tTR_rU[2 * i + 1] = _round_bf16x2(
                                tTR_rU[2 * i], tTR_rU[2 * i + 1]
                            )
                        g = tTR_rG.load()
                        u = tTR_rU.load()
                        # sigmoid(g) = 1 / (1 + 2^(-g*log2e)): ex2 on MUFU, reciprocal by Newton
                        # iterations on the FMA pipe (keeps the XU pipe at one op per output).
                        # The exponent is clamped at 100 so d stays finite and 1/d normal.
                        e_arg = g * (-LOG2E)
                        e_arg = cute.where(e_arg > 100.0, cute.full_like(e_arg, 100.0), e_arg)
                        d = cute.exp2(e_arg, fastmath=True) + 1.0
                        tTR_rD.store(d)
                        d_bits = tTR_rDi.load()
                        tTR_rRi.store(cute.full_like(d_bits, 0x7EF311C7) - d_bits)
                        r = tTR_rR.load()
                        for _ in cutlass.range_constexpr(3):
                            r = r + r * (1.0 - d * r)
                        y = (g * r) * u
                        tTR_rC.store(y.to(self.c_dtype))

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
                tmem.relinquish_alloc_permit()
                tmem.free(tmem_ptr)

    # Stock alias retained inside the CuTe-DSL block for backwards compatibility.
    CONFIG = dict(
        cluster_shape_mn=(2, 1),
        preferred_cluster_mn=(4, 1),
        nsub=2,
        epi_groups=4,
        a_collector=True,
        group_n=8,
        a_hint="first",
    )


# Module-level schedule configs (importable on CPU for verification & planning).
SCHEDULE_CONFIGS: dict[str, dict] = {
    "stock_4cta": dict(
        cluster_shape_mn=(2, 1),
        preferred_cluster_mn=(4, 1),
        nsub=2,
        epi_groups=4,
        a_collector=True,
        group_n=8,
        a_hint="first",
    ),
    # R4 (a): 2-CTA 256-row persistent CLC schedule (M // 256 exact M-tiles, 0 dead rows on 9216/9472/9728).
    "slot_m2_2cta": dict(
        cluster_shape_mn=(2, 1),
        preferred_cluster_mn=None,
        nsub=2,
        epi_groups=4,
        a_collector=True,
        group_n=8,
        a_hint="first",
    ),
    # R4 (a2): 2-CTA 256-row with group_n=4 (2x denser concurrent L2 weight sharing across 76 clusters).
    "slot_m2_2cta_gn4": dict(
        cluster_shape_mn=(2, 1),
        preferred_cluster_mn=None,
        nsub=2,
        epi_groups=4,
        a_collector=True,
        group_n=4,
        a_hint="first",
    ),
    # R4 (a3): 2-CTA 256-row L2 A-banded schedule (two ~50 MB bands for 9216/9472/9728 -> -30% HBM reads).
    "slot_m2_2cta_gm19": dict(
        cluster_shape_mn=(2, 1),
        preferred_cluster_mn=None,
        nsub=2,
        epi_groups=4,
        a_collector=True,
        group_n=8,
        group_m=19,
        a_hint="last",
        b_hint="first",
    ),
    # Compact 2-CTA nsub=1 tail kernel (112 2-CTA clusters = 224 CTAs for <=256 tail rows).
    "tail_2cta_nsub1": dict(
        cluster_shape_mn=(2, 1),
        preferred_cluster_mn=None,
        nsub=1,
        epi_groups=2,
        a_collector=False,
        group_n=4,
        a_hint="first",
    ),
}

VALID_SCHEDULES: tuple[str, ...] = (
    "auto",
    "stock_4cta",
    "slot_m2_2cta",
    "slot_m2_2cta_gn4",
    "slot_m2_2cta_gm19",
    "split_4cta_u8tail",
    "split_4cta_2ctatail",
    "u8_banded",
)

_SCHEDULE_ALIASES: dict[str, str] = {
    "stock": "stock_4cta",
    "4cta": "stock_4cta",
    "slot_m4": "stock_4cta",
    "2cta": "slot_m2_2cta",
    "slot_m2": "slot_m2_2cta",
    "split": "split_4cta_u8tail",
    "split_4cta_main_2cta_tail": "split_4cta_u8tail",
}

SPLIT_U8_MAX_TAIL = 384
SPLIT_2CTA_MAX_TAIL = 256

_compiled: dict[tuple[int, str], object] = {}
_compile_count = 0
_ffn_swiglu_cute_failed = False
_schedule_override: str | None = None
_u8_mod_cached = None


def _get_u8_module():
    global _u8_mod_cached
    if _u8_mod_cached is None:
        from . import ffn_swiglu_cute_u8 as _u8

        _u8_mod_cached = _u8
    return _u8_mod_cached


def get_compile_count(*, include_u8: bool = False) -> int:
    """Return total ``cute.compile`` invocations performed by this module (optionally + u8)."""
    total = _compile_count
    if include_u8:
        try:
            total += _get_u8_module().get_compile_count()
        except Exception:
            pass
    return total


def reset_compile_count(*, include_u8: bool = False) -> None:
    """Reset the compile counter without clearing the compiled cubin cache."""
    global _compile_count
    _compile_count = 0
    if include_u8:
        try:
            _get_u8_module().reset_compile_count()
        except Exception:
            pass


def normalize_ffn_swiglu_schedule(raw: str | None) -> str:
    """Normalize a schedule name or alias to a canonical entry in ``VALID_SCHEDULES``."""
    if raw is None:
        return "auto"
    key = raw.strip().lower()
    if not key:
        return "auto"
    key = _SCHEDULE_ALIASES.get(key, key)
    if key not in VALID_SCHEDULES:
        raise ValueError(
            f"Unknown FFN SwiGLU schedule {raw!r}; expected one of {VALID_SCHEDULES} "
            f"(aliases: {tuple(_SCHEDULE_ALIASES.keys())})."
        )
    return key


def set_ffn_swiglu_schedule(mode: str | None) -> str:
    """Programmatically set (or clear with ``None``) the active R4 FFN SwiGLU schedule."""
    global _schedule_override
    if mode is None:
        _schedule_override = None
        return normalize_ffn_swiglu_schedule(
            os.environ.get("TRTLLM_H3_FFN_SWIGLU_SCHEDULE", "auto")
        )
    canonical = normalize_ffn_swiglu_schedule(mode)
    _schedule_override = canonical
    return canonical


def resolve_ffn_swiglu_schedule(
    rows: int,
    mode: str | None = None,
    env: dict[str, str] | None = None,
) -> str:
    """Resolve concrete R4 FFN SwiGLU schedule for token count ``rows``.

    In ``auto`` mode:
    - ``rows % 512 == 0`` (e.g. ``9216, 9728``): ``stock_4cta`` (0 dead rows, 4-CTA multicast).
    - ``rows >= 512`` and ``0 < rows % 512 <= 256`` (e.g. ``9472``): ``slot_m2_2cta``
      (1 launch, 0 dead rows, 0 inter-launch barrier).
    - ``rows >= 512`` and ``256 < rows % 512 <= 384`` (e.g. unpadded VGX ``9474, 9475, 9478``):
      ``split_4cta_u8tail`` (4-CTA main + dual-tile 256+128 tail cuts dead rows 250 -> 122).
    - Otherwise (``rows < 512`` or ``rows % 512 > 384``): ``stock_4cta``.
    """
    if mode is not None:
        requested = normalize_ffn_swiglu_schedule(mode)
    elif _schedule_override is not None:
        requested = _schedule_override
    else:
        src = os.environ if env is None else env
        requested = normalize_ffn_swiglu_schedule(src.get("TRTLLM_H3_FFN_SWIGLU_SCHEDULE", "auto"))
    if requested != "auto":
        return requested
    m = int(rows)
    if m < 512:
        return "stock_4cta"
    # Round-4 pacing-GPU perfkit.power ABBA winner across ALL 6 shapes (9216/9472/9728/V00/V03/V19):
    # 6/6 standalone EFFICIENCY_WIN (-1.10%..-2.88%, -1.25%..-3.26% energy), 6/6 lower energy in
    # dit_block, symbolic rows -> 1 single compiled CuTe binary (0 cold recompiles).
    return "slot_m2_2cta_gm19"


def plan_ffn_swiglu_launch(rows: int, schedule: str) -> dict[str, object]:
    """Compute exact launch decomposition & dead-row accounting for ``(rows, schedule)``."""
    m = int(rows)
    if m <= 0:
        return dict(
            schedule=schedule,
            kind="empty",
            main_rows=0,
            tail_rows=0,
            tile_rows=0,
            dead_rows=0,
            num_launches=0,
        )
    sched = resolve_ffn_swiglu_schedule(m, mode=schedule)
    if sched in ("stock_4cta", "slot_m2_2cta", "slot_m2_2cta_gn4", "slot_m2_2cta_gm19"):
        slot_m = 512 if sched == "stock_4cta" else 256
        tile_rows = ((m + slot_m - 1) // slot_m) * slot_m
        return dict(
            schedule=sched,
            kind="single_gate_up",
            config=sched,
            main_rows=m,
            tail_rows=0,
            tile_rows=tile_rows,
            dead_rows=tile_rows - m,
            num_launches=1,
        )
    if sched == "u8_banded":
        tile_rows = ((m + 127) // 128) * 128
        return dict(
            schedule=sched,
            kind="single_u8_banded",
            config="u8_banded",
            main_rows=m,
            tail_rows=0,
            tile_rows=tile_rows,
            dead_rows=tile_rows - m,
            num_launches=1,
        )
    if sched == "split_4cta_u8tail":
        m_main = (m // 512) * 512
        m_tail = m - m_main
        if m_main == 0 and m_tail <= SPLIT_U8_MAX_TAIL:
            tile_rows = ((m_tail + 127) // 128) * 128
            return dict(
                schedule=sched,
                kind="single_u8_tail",
                config="u8_tail",
                main_rows=0,
                tail_rows=m_tail,
                tile_rows=tile_rows,
                dead_rows=tile_rows - m,
                num_launches=1,
            )
        if m_main > 0 and 0 < m_tail <= SPLIT_U8_MAX_TAIL:
            tail_tile_rows = ((m_tail + 127) // 128) * 128
            tile_rows = m_main + tail_tile_rows
            return dict(
                schedule=sched,
                kind="split_4cta_u8tail",
                config="stock_4cta+u8_tail",
                main_rows=m_main,
                tail_rows=m_tail,
                tile_rows=tile_rows,
                dead_rows=tile_rows - m,
                num_launches=2,
            )
        tile_rows = ((m + 511) // 512) * 512
        return dict(
            schedule=sched,
            kind="single_gate_up",
            config="stock_4cta",
            main_rows=m,
            tail_rows=0,
            tile_rows=tile_rows,
            dead_rows=tile_rows - m,
            num_launches=1,
        )
    if sched == "split_4cta_2ctatail":
        m_main = (m // 512) * 512
        m_tail = m - m_main
        if m_main > 0 and 0 < m_tail <= SPLIT_2CTA_MAX_TAIL:
            tail_tile_rows = ((m_tail + 255) // 256) * 256
            tile_rows = m_main + tail_tile_rows
            return dict(
                schedule=sched,
                kind="split_4cta_2ctatail",
                config="stock_4cta+tail_2cta_nsub1",
                main_rows=m_main,
                tail_rows=m_tail,
                tile_rows=tile_rows,
                dead_rows=tile_rows - m,
                num_launches=2,
            )
        tile_rows = ((m + 511) // 512) * 512
        return dict(
            schedule=sched,
            kind="single_gate_up",
            config="stock_4cta",
            main_rows=m,
            tail_rows=0,
            tile_rows=tile_rows,
            dead_rows=tile_rows - m,
            num_launches=1,
        )
    raise ValueError(f"Unhandled schedule {sched!r}")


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


def _ensure_aligned_contiguous(tensor: torch.Tensor, align: int = 16) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & (align - 1)) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    config_name: str = "stock_4cta",
):
    global _compile_count
    del weight, out
    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    key = (dev_idx, config_name)
    fn = _compiled.get(key)
    if fn is None:
        cfg = SCHEDULE_CONFIGS[config_name]
        with torch.cuda.device(x.device):
            gemm = GateUpSwiGLU(**cfg)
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
            _compile_count += 1
            _compiled[key] = fn
    return fn


@torch.no_grad()
def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    schedule: str | None = None,
) -> None:
    """Execute the compiled CuTe-DSL FFN Gate+Up+SwiGLU kernel into preallocated ``out``.

    ``schedule`` may be ``None`` (uses ``_schedule_override`` or
    ``TRTLLM_H3_FFN_SWIGLU_SCHEDULE``, defaulting to ``auto``) or any canonical name in
    ``VALID_SCHEDULES``.
    """
    rows = int(x.shape[0])
    if rows == 0:
        return
    resolved = resolve_ffn_swiglu_schedule(rows, mode=schedule)
    plan = plan_ffn_swiglu_launch(rows, resolved)
    kind = plan["kind"]
    if kind == "single_gate_up":
        fn = _get_compiled(x, weight, out, str(plan["config"]))
        fn(x, weight, out)
        return
    if kind == "single_u8_banded":
        _get_u8_module().run_banded(x, weight, out)
        return
    if kind == "single_u8_tail":
        _get_u8_module().run_tail(x, weight, out)
        return
    if kind == "split_4cta_u8tail":
        m_main = int(plan["main_rows"])
        fn_main = _get_compiled(x, weight, out, "stock_4cta")
        fn_main(x[:m_main], weight, out[:m_main])
        _get_u8_module().run_tail(x[m_main:], weight, out[m_main:])
        return
    if kind == "split_4cta_2ctatail":
        m_main = int(plan["main_rows"])
        fn_main = _get_compiled(x, weight, out, "stock_4cta")
        fn_tail = _get_compiled(x, weight, out, "tail_2cta_nsub1")
        fn_main(x[:m_main], weight, out[:m_main])
        fn_tail(x[m_main:], weight, out[m_main:])
        return
    raise RuntimeError(f"Unsupported FFN SwiGLU launch plan kind: {kind!r}")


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


@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ffn_swiglu_cute_u4",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def ffn_swiglu_cute(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Opaque custom op for H3 BF16 FFN Gate+Up+SwiGLU (``torch.compile(fullgraph=True)``-safe)."""
    global _ffn_swiglu_cute_failed
    if x.ndim != 2 or weight.ndim != 2 or weight.shape[1] != x.shape[1] or weight.shape[0] % 2:
        raise ValueError(
            "Expected 2D x [M, K] and weight [2I, K], got "
            f"x={tuple(x.shape)} weight={tuple(weight.shape)}."
        )
    if x.shape[0] == 0:
        return torch.empty((0, weight.shape[0] // 2), dtype=x.dtype, device=x.device)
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
    ):
        try:
            resolved = resolve_ffn_swiglu_schedule(int(x.shape[0]))
            align = 256 if resolved in ("split_4cta_u8tail", "u8_banded") else 16
            x_c = _ensure_aligned_contiguous(x, align=align)
            w_c = _ensure_aligned_contiguous(weight, align=align)
            out = torch.empty((x_c.shape[0], I_DIM), dtype=x_c.dtype, device=x_c.device)
            run(x_c, w_c, out, schedule=resolved)
            return out
        except Exception as exc:
            _ffn_swiglu_cute_failed = True
            logger.warning(
                f"CuTe-DSL FFN Gate+Up+SwiGLU failed; falling back to QuACK/unfused BF16 SwiGLU: {exc}"
            )
    return _fallback_gate_up_swiglu(x, weight)


@ffn_swiglu_cute.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0] // 2), dtype=x.dtype, device=x.device)
