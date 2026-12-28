# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target-local kernel: specialized for 2-GPU (Ulysses=2) SM100 BF16 CE/asymmetric-split path.

"""SM100 Blackwell ``cluster=(2, 1)`` CuTe-DSL GEMM kernels for MiniMax-H3 V2.

Provides symbolic-``M`` persistent 2-CTA ``tcgen05`` BF16 GEMM kernels for:
  - ``ffn_down`` Mode 0 (``c21_192x2_g1_gn7_ac``, ``K=14336, N=5376``),
    gated by ``TRTLLM_H3_FFN_DOWN_C21`` (default ``"1"``).
  - Two-source full-K ``to_out`` (``LinearGemmTwoSourceMode0C21Sm100`` and
    local-first 3-slab ``LinearGemmTwoSourceLocalFirstC21Sm100``, ``K=7168, N=5376``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

try:
    from tensorrt_llm._utils import get_sm_version as _get_sm_version
    from tensorrt_llm.logger import logger
except Exception:  # pragma: no cover - standalone import fallback
    import logging

    logger = logging.getLogger(__name__)
    _get_sm_version = None

# Verified MiniMax-H3 V2 dimensions.
H3_HIDDEN_DIM = 5376
H3_FFN_INTER_DIM = 14336
H3_TO_OUT_K_DIMS = (3456, 3584, 3712)  # 27h (Rank-1 asym), 28h (sym), 29h (Rank-0/peer asym)
H3_TO_OUT_FULL_K = 7168
DEFAULT_FULLK_LF3_SLAB_EDGES = (6400, 12800)

L2_HINTS = {
    "normal": 0x1000000000000000,
    "first": 0x12F0000000000000,
    "last": 0x14F0000000000000,
}

_CUTE_DSL_AVAILABLE = False
cute = None
try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import tvm_ffi  # noqa: F401
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.experimental import primitives as prims
    from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
    from cutlass.utils.blackwell_helpers import get_smem_store_op

    _CUTE_DSL_AVAILABLE = True
except ImportError:
    _CUTE_DSL_AVAILABLE = False


@dataclass(frozen=True)
class GemmConfigC21:
    """Compile-time configuration for SM100 ``cluster=(2, 1)`` 2-CTA ``tcgen05`` GEMM."""

    name: str
    mma_n: int = 192
    cluster_shape_mn: tuple[int, int] = (2, 1)
    nsub: int = 2
    epi_groups: int = 1
    hold: int = 0
    a_collector: bool = True
    group_n: int = 7
    group_m: int = 0
    a_hint: str | None = "first"
    b_hint: str | None = None
    epi_n: int = 32
    mma_inst_tile_k: int = 4
    min_c_stage_per_group: int = 2
    allow_double_buf_tmem: bool = True
    prefetch_epilogue: bool = True

    def cache_key(self) -> tuple[Any, ...]:
        return (
            self.mma_n,
            self.cluster_shape_mn,
            self.nsub,
            self.epi_groups,
            self.hold,
            self.a_collector,
            self.group_n,
            self.group_m,
            self.a_hint,
            self.b_hint,
            self.epi_n,
            self.mma_inst_tile_k,
            self.min_c_stage_per_group,
            self.allow_double_buf_tmem,
            self.prefetch_epilogue,
        )


# Verified SM100 GB200 configs (N = 5376 exact factorizations).
C21_CONFIGS: dict[str, GemmConfigC21] = {
    "c21_192x2_g1_gn7_ac": GemmConfigC21(
        name="c21_192x2_g1_gn7_ac",
        mma_n=192,
        cluster_shape_mn=(2, 1),
        nsub=2,
        epi_groups=1,
        a_collector=True,
        group_m=0,
        group_n=7,
        a_hint="first",
        b_hint=None,
        min_c_stage_per_group=2,
    ),
}

DEFAULT_FFN_DOWN_C21_CONFIG = C21_CONFIGS["c21_192x2_g1_gn7_ac"]
DEFAULT_TO_OUT_C21_CONFIG = C21_CONFIGS["c21_192x2_g1_gn7_ac"]


def cute_dsl_available() -> bool:
    """Return True when CuTe-DSL and an SM100/SM103 Blackwell GPU are available."""
    if not (_CUTE_DSL_AVAILABLE and torch.cuda.is_available()):
        return False
    if _get_sm_version is not None:
        return _get_sm_version() in (100, 103)
    return tuple(torch.cuda.get_device_capability()) in ((10, 0), (10, 3))


def ffn_down_c21_enabled() -> bool:
    """Return True when ``TRTLLM_H3_FFN_DOWN_C21`` is enabled (default ``"1"``)."""
    return os.getenv("TRTLLM_H3_FFN_DOWN_C21", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def to_out_c21_enabled() -> bool:
    """Return True when ``TRTLLM_H3_TO_OUT_C21`` is enabled (default ``"1"``)."""
    return os.getenv("TRTLLM_H3_TO_OUT_C21", "1").strip().lower() not in ("0", "false", "no", "off")


def ffn_down_c21_cute_available() -> bool:
    """Return True when ``ffn_down`` ``cluster=(2, 1)`` CuTe-DSL path is usable."""
    return ffn_down_c21_enabled() and cute_dsl_available()


def to_out_c21_cute_available() -> bool:
    """Return True when ``to_out`` ``cluster=(2, 1)`` CuTe-DSL path is usable."""
    return to_out_c21_enabled() and cute_dsl_available()


def to_out_fullk_lf3_enabled() -> bool:
    """Return True when ``TRTLLM_H3_TO_OUT_FULLK_LF3`` is enabled (default ``"1"``)."""
    return os.getenv("TRTLLM_H3_TO_OUT_FULLK_LF3", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def to_out_fullk_lf3_cute_available() -> bool:
    """Return True when unified local-first 3-slab FullK CuTe-DSL path is usable."""
    return to_out_c21_cute_available() and to_out_fullk_lf3_enabled()


def ffn_down_c21_shape_ok(weight_shape: tuple[int, ...], in_features: int) -> bool:
    """Return True for unquantized MiniMax-H3 ``ffn_down`` BF16 shape ``(5376, 14336)``."""
    return (
        len(weight_shape) == 2
        and weight_shape[0] == H3_HIDDEN_DIM
        and weight_shape[1] == H3_FFN_INTER_DIM
        and in_features == H3_FFN_INTER_DIM
    )


def to_out_c21_shape_ok(weight_shape: tuple[int, ...], in_features: int) -> bool:
    """Return True for MiniMax-H3 ``to_out`` c1/c2/full shapes (``K in {3456, 3584, 3712, 7168}``)."""
    return (
        len(weight_shape) == 2
        and weight_shape[0] == H3_HIDDEN_DIM
        and weight_shape[1] == in_features
        and in_features in (*H3_TO_OUT_K_DIMS, H3_TO_OUT_FULL_K)
    )


if _CUTE_DSL_AVAILABLE and cute is not None:
    from .u2_comm_sync_cute import (
        _fence_proxy_async_global,
        _ld_acquire_sys_s32,
        _nanosleep_u32,
        _warp_sync_all,
    )

    def _regroup_mma_modes(tensor):
        """((ATOM_M, ATOM_N), MMA_M, MMA_N, ...) -> ((ATOM_M, MMA_M), (ATOM_N, MMA_N), ...)."""
        layout = tensor.layout
        shape = layout.shape
        stride = layout.stride
        new_shape = ((shape[0][0], shape[1]), (shape[0][1], shape[2]), *shape[3:])
        new_stride = ((stride[0][0], stride[1]), (stride[0][1], stride[2]), *stride[3:])
        return cute.make_tensor(tensor.iterator, cute.make_layout(new_shape, stride=new_stride))

    # ------------------------------------------------------------------
    # SM100 native cluster=(2, 1) 2-CTA persistent tcgen05 GEMM
    # ------------------------------------------------------------------
    class LinearGemmC21Sm100:
        """SM100 native ``cluster=(2, 1)`` 2-CTA ``tcgen05`` BF16 GEMM (Mode 0 pure)."""

        def __init__(self, k_dim: int, n_dim: int, cfg: GemmConfigC21):
            self.K = int(k_dim)
            self.N = int(n_dim)
            self.cfg = cfg

            self.acc_dtype = cutlass.Float32
            self.use_2cta_instrs = True
            self.cta_group = tcgen05.CtaGroup.TWO
            self.mma_tiler_mn = (256, int(cfg.mma_n))
            self.cluster_shape_mn = tuple(cfg.cluster_shape_mn)
            self.slot_m = self.cluster_shape_mn[0]
            self.nsub = int(cfg.nsub)
            self.hold = int(cfg.hold)
            self.a_collector = bool(cfg.a_collector)
            self.group_n = int(cfg.group_n)
            self.group_m = int(cfg.group_m)
            self.a_hint = cfg.a_hint
            self.b_hint = cfg.b_hint
            self.epi_n = int(cfg.epi_n)
            self.mma_inst_tile_k = int(cfg.mma_inst_tile_k)
            self.min_c_stage_per_group = int(cfg.min_c_stage_per_group)
            self.allow_double_buf_tmem = bool(cfg.allow_double_buf_tmem)
            self.prefetch_epilogue = bool(cfg.prefetch_epilogue)
            self.arch = "sm_100"

            assert self.cluster_shape_mn == (2, 1)
            assert self.nsub in (1, 2)
            assert self.epi_n == 32
            assert self.mma_tiler_mn[1] % self.epi_n == 0
            assert self.N % (self.mma_tiler_mn[1] * self.nsub) == 0
            assert self.K % (16 * self.mma_inst_tile_k) == 0
            if self.a_collector:
                assert self.nsub == 2 and self.mma_inst_tile_k == 4
            self.num_n_tiles = self.N // self.mma_tiler_mn[1] // self.nsub
            if self.group_m == 0:
                assert self.num_n_tiles % self.group_n == 0
            self.num_sub = self.mma_tiler_mn[1] // self.epi_n

            self.epi_groups = int(cfg.epi_groups)
            assert self.epi_groups in (1, 2, 4)
            assert self.num_sub % self.epi_groups == 0

            self.occupancy = 1
            self.epilogue_warp_id = (0, 1, 2, 3) + tuple(range(6, 6 + 4 * (self.epi_groups - 1)))
            self.mma_warp_id = 4
            self.tma_warp_id = 5
            self.sched_warp_id = 6 + 4 * (self.epi_groups - 1)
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
            self.out_cta_tile = (self.cta_tile_shape_mnk[0], self.mma_tiler_mn[1])
            self.cluster_layout_vmnk = cute.tiled_divide(
                cute.make_layout((*self.cluster_shape_mn, 1)),
                (tiled_mma.thr_id.shape,),
            )
            self.epi_tile = (
                cute.make_layout(self.cta_tile_shape_mnk[0]),
                cute.make_layout(self.epi_n),
            )
            self.num_acc_stage = (
                2
                if (self.allow_double_buf_tmem and 2 * self.nsub * self.mma_tiler_mn[1] <= 512)
                else 1
            )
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
            min_c_stage = max(2, self.min_c_stage_per_group * self.epi_groups)
            self.num_ab_stage = (self.smem_capacity - reserved - min_c_stage * c_bytes) // ab_bytes
            assert self.num_ab_stage >= 2
            num_c_stage = (self.smem_capacity - reserved - self.num_ab_stage * ab_bytes) // c_bytes
            self.num_c_stage = num_c_stage - (num_c_stage % self.epi_groups)
            assert self.num_c_stage >= self.epi_groups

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

        def _make_tma_descriptors(self, a, b, c):
            tiled_mma = self.tiled_mma
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, b, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + self.nsub * b_copy_size) * atom_thr_size

            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
            )
            return tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b, tma_atom_c, tma_tensor_c

        def _make_tma_descriptors_two_source(self, a0, a1, b, c):
            tiled_mma = self.tiled_mma
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)
            a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

            a_op = utils.sm100.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
            tma_atom_a0, tma_tensor_a0 = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a0, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            tma_atom_a1, tma_tensor_a1 = cute.nvgpu.make_tiled_tma_atom_A(
                a_op, a1, a_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            b_op = utils.sm100.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op, b, b_smem_layout, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
            )
            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            self.num_tma_load_bytes = (a_copy_size + self.nsub * b_copy_size) * atom_thr_size

            epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
            tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem_layout, self.epi_tile
            )
            return (
                tma_atom_a0,
                tma_tensor_a0,
                tma_atom_a1,
                tma_tensor_a1,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_c,
                tma_tensor_c,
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
            num_n_tiles = self.num_n_tiles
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
            S_rows: cutlass.Int32,
            use_two_source_a: cutlass.Constexpr = False,
            tma_atom_a1=None,
            mA1_mkl=None,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                if cutlass.const_expr(use_two_source_a):
                    cpasync.prefetch_descriptor(tma_atom_a1)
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
                    cutlass.Int64, self.nsub * self.num_acc_stage * 2
                ]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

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

            num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
            acc_pipes = []
            for j in cutlass.range_constexpr(self.nsub):
                acc_pipes.append(
                    pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.acc_full_mbar_ptr.data_ptr()
                        + (2 * self.num_acc_stage) * j,
                        num_stages=self.num_acc_stage,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                        consumer_group=pipeline.CooperativeGroup(
                            pipeline.Agent.Thread, num_acc_consumer_threads
                        ),
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                )

            cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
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

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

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
            if cutlass.const_expr(use_two_source_a):
                gA1_mkl = cute.local_tile(
                    mA1_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
                )
                k0_tile_cnt = cute.size(gA_mkl, mode=[3])
                k1_tile_cnt = cute.size(gA1_mkl, mode=[3])
                k_tile_cnt = k0_tile_cnt + k1_tile_cnt
            else:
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
            if cutlass.const_expr(use_two_source_a):
                tCgA1 = thr_mma.partition_A(gA1_mkl)
                _, tAgA1 = cpasync.tma_partition(
                    tma_atom_a1,
                    block_in_cluster_coord_vmnk[2],
                    a_cta_layout,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA1, 0, 3),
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

            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
            tmem.allocate(self.num_tmem_alloc_cols)
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            # Scheduler warp (CLC dynamic persistent scheduling)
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

            # TMA load warp
            if warp_idx == self.tma_warp_id:
                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                    mma_tile_coord_mnl = (m_cl * pairs_per_slot + pair_in_slot, n_t, 0)
                    tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                    if cutlass.const_expr(use_two_source_a):
                        tAgA1_slice = tAgA1[
                            (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
                        ]
                    tBgB_slices = [
                        tBgB[(None, n_t * self.nsub + j, None, mma_tile_coord_mnl[2])]
                        for j in range(self.nsub)
                    ]

                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    if cutlass.const_expr(use_two_source_a):
                        for k_tile in cutlass.range(0, k0_tile_cnt, 1, unroll=1):
                            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                            if cutlass.const_expr(self.a_hint is None):
                                cute.copy(
                                    tma_atom_a,
                                    tAgA_slice[(None, k_tile)],
                                    tAsA[(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=a_full_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_a,
                                    tAgA_slice[(None, k_tile)],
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
                            peek_ab_empty_status = ab_producer.try_acquire()
                        for k_tile in cutlass.range(0, k1_tile_cnt, 1, unroll=1):
                            handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                            if cutlass.const_expr(self.a_hint is None):
                                cute.copy(
                                    tma_atom_a1,
                                    tAgA1_slice[(None, k_tile)],
                                    tAsA[(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=a_full_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_a1,
                                    tAgA1_slice[(None, k_tile)],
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
                    else:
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

            # MMA warp
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                if cutlass.const_expr(self.nsub == 1):
                    acc_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                        ab_consumer.reset()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if is_leader_cta:
                            peek_ab_full_status = ab_consumer.try_wait()
                            acc_pipes[0].producer_acquire(acc_producer_state)
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            if is_leader_cta:
                                handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                tile_crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma, tCtAcc, tCrA[tile_crd], tCrBs[0][tile_crd], tCtAcc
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
                    if cutlass.const_expr(self.a_collector):
                        a_stage_bytes = cute.size_in_bytes(
                            self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                        )
                        b_stage_bytes = cute.size_in_bytes(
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
                    acc_s0 = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    acc_s1 = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        if is_leader_cta:
                            if cutlass.const_expr(self.num_acc_stage == 1):
                                acc0 = tCtAcc_base[(None, None, None, 0)]
                                acc1 = tCtAcc_base[(None, None, None, 1)]
                            else:
                                acc0 = tCtAcc_base[
                                    (None, None, None, acc_s0.index * cutlass.Int32(2))
                                ]
                                acc1 = tCtAcc_base[
                                    (
                                        None,
                                        None,
                                        None,
                                        acc_s1.index * cutlass.Int32(2) + cutlass.Int32(1),
                                    )
                                ]
                            if cutlass.const_expr(self.a_collector):
                                acc_tmem0 = prims.make_tmem_ptr(
                                    acc0.iterator.toint(), self.acc_dtype
                                )
                                acc_tmem1 = prims.make_tmem_ptr(
                                    acc1.iterator.toint(), self.acc_dtype
                                )
                            ab_consumer.reset()
                            acc_pipes[0].producer_acquire(acc_s0)
                            held = []
                            for kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, acc0, tCrA[crd], tCrBs[0][crd], acc0)
                                held.append(h)
                            acc_pipes[1].producer_acquire(acc_s1)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, acc1, tCrA[crd], tCrBs[1][crd], acc1)
                                held[kk].release()

                            for k_tile in cutlass.range(P, k_tile_cnt - P, 1, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                if cutlass.const_expr(self.a_collector):
                                    da = desc_a_root.advance_start_address(
                                        cutlass.Int32(h.index) * a_stage_bytes
                                    )
                                    b_off = cutlass.Int32(h.index) * b_stage_bytes
                                    db0 = desc_b_roots[0].advance_start_address(b_off)
                                    db1 = desc_b_roots[1].advance_start_address(b_off)
                                    if prims.elect_sync():
                                        for kp in cutlass.range_constexpr(num_kphase):
                                            koff = kp * kphase_bytes
                                            dak = da.advance_start_address(koff)
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem0,
                                                dak,
                                                db0.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                            )
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem1,
                                                dak,
                                                db1.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                            )
                                else:
                                    crd = (None, None, None, h.index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, acc0, tCrA[crd], tCrBs[0][crd], acc0)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, acc1, tCrA[crd], tCrBs[1][crd], acc1)
                                h.release()

                            held2 = []
                            for kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, acc0, tCrA[crd], tCrBs[0][crd], acc0)
                                held2.append(h)
                            acc_pipes[0].producer_commit(acc_s0)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held2[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, acc1, tCrA[crd], tCrBs[1][crd], acc1)
                                held2[kk].release()
                            acc_pipes[1].producer_commit(acc_s1)
                        acc_s0.advance()
                        acc_s1.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    acc_pipes[0].producer_tail(acc_s0)
                    acc_pipes[1].producer_tail(acc_s1)

            # Epilogue warps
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

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

                gC_mnl = cute.local_tile(mC_mnl, self.out_cta_tile, (None, None, None))
                gC_epi = cute.flat_divide(gC_mnl, epi_tile)
                tTR_gC = thr_copy_t2r.partition_D(gC_epi)
                tTR_rAcc = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                assert cute.size(tTR_rAcc) == self.epi_n
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)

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
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=c_stage_per_group,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                )

                num_sub = self.num_sub
                n_local = (num_sub * self.nsub) // self.epi_groups

                tile_idx = bidz
                x_cta = bidx
                num_tiles_executed = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    cta_m = m_cl * self.slot_m + x_cta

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

                        if cutlass.const_expr(self.nsub == 1):
                            acc_buf = acc_cs0.index
                        elif cutlass.const_expr(self.num_acc_stage == 1):
                            acc_buf = j
                        else:
                            acc_buf = (
                                acc_cs0.index if cutlass.const_expr(j == 0) else acc_cs1.index
                            ) * cutlass.Int32(2) + cutlass.Int32(j)

                        bSG_gC = bSG_gC_partitioned[
                            (None, None, None, cta_m, n_t * self.nsub + j, 0)
                        ]
                        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_buf)]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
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

                        tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))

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
            a = cute.make_tensor(
                mX.iterator, cute.make_layout((S, self.K, 1), stride=(self.K, 1, 0))
            )
            b = cute.make_tensor(
                mW.iterator, cute.make_layout((self.N, self.K, 1), stride=(self.K, 1, 0))
            )
            c = cute.make_tensor(
                mOut.iterator, cute.make_layout((S, self.N, 1), stride=(self.N, 1, 0))
            )

            self.a_dtype = a.element_type
            self.b_dtype = b.element_type
            self.c_dtype = c.element_type
            self.a_major_mode = tcgen05.OperandMajorMode.K
            self.b_major_mode = tcgen05.OperandMajorMode.K
            self.c_layout = utils.LayoutEnum.ROW_MAJOR

            self._setup_attributes()
            tma = self._make_tma_descriptors(a, b, c)
            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            grid = (self.slot_m, 1, num_m_clusters * self.num_n_tiles)

            self.gemm_mode0_kernel(
                self.tiled_mma,
                *tma,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                num_m_clusters,
                S,
            ).launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def gemm_mode0_kernel(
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
            S_rows: cutlass.Int32,
        ):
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
                S_rows,
            )

    LinearGemmC21Sm100.gemm_mode0_kernel.set_name_prefix(
        LinearGemmC21Sm100.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class LinearGemmTwoSourceMode0C21Sm100(LinearGemmC21Sm100):
        """Two-source full-K Mode 0: ``D = [x0, x1] @ W^T`` via SM100 ``cluster=(2, 1)``."""

        def __init__(self, k0_dim: int, k1_dim: int, n_dim: int, cfg: GemmConfigC21):
            self.K0 = int(k0_dim)
            self.K1 = int(k1_dim)
            assert self.K0 > 0 and self.K1 > 0
            assert self.K0 % (16 * cfg.mma_inst_tile_k) == 0
            assert self.K1 % (16 * cfg.mma_inst_tile_k) == 0
            super().__init__(self.K0 + self.K1, n_dim, cfg)

        @cute.jit
        def __call__(
            self,
            mX0: cute.Tensor,
            mX1: cute.Tensor,
            mW: cute.Tensor,
            mOut: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream,
        ):
            S = mX0.shape[0]
            a0 = cute.make_tensor(
                mX0.iterator, cute.make_layout((S, self.K0, 1), stride=(self.K0, 1, 0))
            )
            a1 = cute.make_tensor(
                mX1.iterator, cute.make_layout((S, self.K1, 1), stride=(self.K1, 1, 0))
            )
            b = cute.make_tensor(
                mW.iterator, cute.make_layout((self.N, self.K, 1), stride=(self.K, 1, 0))
            )
            c = cute.make_tensor(
                mOut.iterator, cute.make_layout((S, self.N, 1), stride=(self.N, 1, 0))
            )

            self.a_dtype = a0.element_type
            self.b_dtype = b.element_type
            self.c_dtype = c.element_type
            self.a_major_mode = tcgen05.OperandMajorMode.K
            self.b_major_mode = tcgen05.OperandMajorMode.K
            self.c_layout = utils.LayoutEnum.ROW_MAJOR

            self._setup_attributes()
            tma = self._make_tma_descriptors_two_source(a0, a1, b, c)
            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            grid = (self.slot_m, 1, num_m_clusters * self.num_n_tiles)

            self.gemm_ts_mode0_kernel(
                self.tiled_mma,
                *tma,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                num_m_clusters,
                S,
            ).launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def gemm_ts_mode0_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a0: cute.CopyAtom,
            mA0_mkl: cute.Tensor,
            tma_atom_a1: cute.CopyAtom,
            mA1_mkl: cute.Tensor,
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
            S_rows: cutlass.Int32,
        ):
            self._body(
                tiled_mma,
                tma_atom_a0,
                mA0_mkl,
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
                S_rows,
                use_two_source_a=True,
                tma_atom_a1=tma_atom_a1,
                mA1_mkl=mA1_mkl,
            )

    LinearGemmTwoSourceMode0C21Sm100.gemm_ts_mode0_kernel.set_name_prefix(
        LinearGemmTwoSourceMode0C21Sm100.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )

    class LinearGemmTwoSourceLocalFirstC21Sm100(LinearGemmC21Sm100):
        """Unified single-launch two-source FullK Mode-0 GEMM with local-first K-loop.

        Always binds ``mXLocal`` as source 0 (``K0 = local_h * 128``) and ``mXPeer`` as
        source 1 (``K1 = peer_h * 128``). Runs all local K-tiles first with zero wait,
        then performs a register-cached ``ld.acquire.sys.global.u32`` + ``nanosleep.u32 64``
        + ``bar.warp.sync`` + ``fence.proxy.async.global`` poll at most once per unseen slab
        (``slab_id in {0, 1, 2}``), then accumulates all peer K-tiles into the same FP32
        TMEM accumulator.
        """

        def __init__(
            self,
            k0_dim: int,
            k1_dim: int,
            n_dim: int,
            cfg: GemmConfigC21,
            *,
            local_is_first: bool = True,
        ):
            self.K0 = int(k0_dim)
            self.K1 = int(k1_dim)
            self.local_is_first = bool(local_is_first)
            mma_tile_k = 16 * int(cfg.mma_inst_tile_k)
            assert self.K0 > 0 and self.K1 > 0
            assert self.K0 % mma_tile_k == 0 and self.K1 % mma_tile_k == 0
            self.k0_tile_cnt_cfg = self.K0 // mma_tile_k
            self.k1_tile_cnt_cfg = self.K1 // mma_tile_k
            if self.local_is_first:
                self.b_k_local_base = 0
                self.b_k_peer_base = self.k0_tile_cnt_cfg
            else:
                self.b_k_local_base = self.k1_tile_cnt_cfg
                self.b_k_peer_base = 0
            super().__init__(self.K0 + self.K1, n_dim, cfg)

        @cute.jit
        def __call__(
            self,
            mXLocal: cute.Tensor,
            mXPeer: cute.Tensor,
            mW: cute.Tensor,
            mOut: cute.Tensor,
            mSlabSig: cute.Tensor,
            target_seq: cutlass.Int32,
            slab0_end: cutlass.Int32,
            slab1_end: cutlass.Int32,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            S = mXLocal.shape[0]
            a0 = cute.make_tensor(
                mXLocal.iterator, cute.make_layout((S, self.K0, 1), stride=(self.K0, 1, 0))
            )
            a1 = cute.make_tensor(
                mXPeer.iterator, cute.make_layout((S, self.K1, 1), stride=(self.K1, 1, 0))
            )
            b = cute.make_tensor(
                mW.iterator, cute.make_layout((self.N, self.K, 1), stride=(self.K, 1, 0))
            )
            c = cute.make_tensor(
                mOut.iterator, cute.make_layout((S, self.N, 1), stride=(self.N, 1, 0))
            )

            self.a_dtype = a0.element_type
            self.b_dtype = b.element_type
            self.c_dtype = c.element_type
            self.a_major_mode = tcgen05.OperandMajorMode.K
            self.b_major_mode = tcgen05.OperandMajorMode.K
            self.c_layout = utils.LayoutEnum.ROW_MAJOR

            self._setup_attributes()
            tma = self._make_tma_descriptors_two_source(a0, a1, b, c)
            slot_tile_m = self.out_cta_tile[0] * self.slot_m
            self.slot_tile_m = slot_tile_m
            num_m_clusters = (S + (slot_tile_m - 1)) // slot_tile_m
            grid = (self.slot_m, 1, num_m_clusters * self.num_n_tiles)

            self.gemm_ts_local_first_kernel(
                self.tiled_mma,
                *tma,
                mSlabSig,
                target_seq,
                slab0_end,
                slab1_end,
                self.cluster_layout_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.c_smem_layout_staged,
                self.epi_tile,
                num_m_clusters,
                S,
            ).launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                stream=stream,
            )

        @cute.kernel
        def gemm_ts_local_first_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tma_atom_a0: cute.CopyAtom,
            mA0_mkl: cute.Tensor,
            tma_atom_a1: cute.CopyAtom,
            mA1_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_c: cute.CopyAtom,
            mC_mnl: cute.Tensor,
            mSlabSig: cute.Tensor,
            target_seq: cutlass.Int32,
            slab0_end: cutlass.Int32,
            slab1_end: cutlass.Int32,
            cluster_layout_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            c_smem_layout_staged: cute.ComposedLayout,
            epi_tile: cute.Tile,
            num_m_clusters: cutlass.Int32,
            S_rows: cutlass.Int32,
        ):
            warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a0)
                cpasync.prefetch_descriptor(tma_atom_a1)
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
                    cutlass.Int64, self.nsub * self.num_acc_stage * 2
                ]
                tmem_dealloc_mbar: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                clc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 2]
                clc_response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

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

            num_acc_consumer_threads = len(self.epilogue_warp_id) * (2 if use_2cta_instrs else 1)
            acc_pipes = []
            for j in cutlass.range_constexpr(self.nsub):
                acc_pipes.append(
                    pipeline.PipelineUmmaAsync.create(
                        barrier_storage=storage.acc_full_mbar_ptr.data_ptr()
                        + (2 * self.num_acc_stage) * j,
                        num_stages=self.num_acc_stage,
                        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                        consumer_group=pipeline.CooperativeGroup(
                            pipeline.Agent.Thread, num_acc_consumer_threads
                        ),
                        cta_layout_vmnk=cluster_layout_vmnk,
                        defer_sync=True,
                    )
                )

            cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1]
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

            pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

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

            gA0_mkl = cute.local_tile(
                mA0_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gA1_mkl = cute.local_tile(
                mA1_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB_nkl = cute.local_tile(
                mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            k0_tile_cnt = cute.size(gA0_mkl, mode=[3])
            k1_tile_cnt = cute.size(gA1_mkl, mode=[3])
            k_tile_cnt = k0_tile_cnt + k1_tile_cnt

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgA0 = thr_mma.partition_A(gA0_mkl)
            tCgA1 = thr_mma.partition_A(gA1_mkl)
            tCgB = thr_mma.partition_B(gB_nkl)

            a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
            tAsA, tAgA0 = cpasync.tma_partition(
                tma_atom_a0,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA0, 0, 3),
            )
            _, tAgA1 = cpasync.tma_partition(
                tma_atom_a1,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA1, 0, 3),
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

            pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
            tmem.allocate(self.num_tmem_alloc_cols)
            if warp_idx != self.tma_warp_id and warp_idx != self.sched_warp_id:
                tmem.wait_for_alloc()

            # CLC scheduler warp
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

            # TMA load warp: Phase 1 (Local K-tiles, zero wait) -> Phase 2 (Register-cached slab poll)
            # -> Phase 3 (Peer K-tiles into same TMEM accumulator).
            if warp_idx == self.tma_warp_id:
                seen0 = cutlass.Int32(0)
                seen1 = cutlass.Int32(0)
                seen2 = cutlass.Int32(0)
                sig_base_addr = mSlabSig.iterator.toint().to(  # pyrefly: ignore[missing-attribute]
                    cutlass.Int64
                )  # pyrefly: ignore[missing-attribute]

                tile_idx = bidz
                x_cta = bidx
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    pair_in_slot = x_cta // cute.size(tiled_mma.thr_id.shape)
                    mma_tile_coord_mnl = (m_cl * pairs_per_slot + pair_in_slot, n_t, 0)
                    tAgA0_slice = tAgA0[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                    tAgA1_slice = tAgA1[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]
                    tBgB_slices = [
                        tBgB[(None, n_t * self.nsub + j, None, mma_tile_coord_mnl[2])]
                        for j in range(self.nsub)
                    ]

                    # Phase 1: issue all K0 local tiles with zero wait
                    ab_producer.reset()
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for k_tile in cutlass.range(0, k0_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        b_k = cutlass.Int32(self.b_k_local_base) + k_tile
                        if cutlass.const_expr(self.a_hint is None):
                            cute.copy(
                                tma_atom_a0,
                                tAgA0_slice[(None, k_tile)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_a0,
                                tAgA0_slice[(None, k_tile)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                                cache_policy=cutlass.Int64(L2_HINTS[self.a_hint]),
                            )
                        for j in cutlass.range_constexpr(self.nsub):
                            if cutlass.const_expr(self.b_hint is None):
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, b_k)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, b_k)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                    cache_policy=cutlass.Int64(L2_HINTS[self.b_hint]),
                                )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if k_tile + cutlass.Int32(1) < k0_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()

                    # Phase 2: register-cached in-kernel slab poll (lane 0 only, once per unseen slab)
                    row_end = cutlass.min(
                        (m_cl + cutlass.Int32(1)) * cutlass.Int32(self.slot_tile_m),
                        S_rows,
                    )
                    slab_id = cutlass.Int32(0)
                    if row_end > slab0_end:
                        slab_id = cutlass.Int32(1)
                    if row_end > slab1_end:
                        slab_id = cutlass.Int32(2)

                    need_poll = cutlass.Int32(0)
                    if slab_id == cutlass.Int32(0):
                        need_poll = cutlass.Int32(1) - seen0
                    elif slab_id == cutlass.Int32(1):
                        need_poll = cutlass.Int32(1) - seen1
                    else:
                        need_poll = cutlass.Int32(1) - seen2

                    if need_poll != cutlass.Int32(0):
                        if cute.arch.lane_idx() == cutlass.Int32(0):
                            sig_addr = sig_base_addr + cutlass.Int64(slab_id) * cutlass.Int64(4)
                            obs = _ld_acquire_sys_s32(sig_addr)
                            while (obs - target_seq) < cutlass.Int32(0):
                                _nanosleep_u32(cutlass.Int32(64))
                                obs = _ld_acquire_sys_s32(sig_addr)
                        _warp_sync_all()
                        _fence_proxy_async_global()
                        seen0 = cutlass.Int32(1)
                        if slab_id >= cutlass.Int32(1):
                            seen1 = cutlass.Int32(1)
                        if slab_id >= cutlass.Int32(2):
                            seen2 = cutlass.Int32(1)

                    # Phase 3: issue all K1 peer tiles into the same TMEM accumulator
                    peek_ab_empty_status = ab_producer.try_acquire()
                    for k_tile in cutlass.range(0, k1_tile_cnt, 1, unroll=1):
                        handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                        b_k = cutlass.Int32(self.b_k_peer_base) + k_tile
                        if cutlass.const_expr(self.a_hint is None):
                            cute.copy(
                                tma_atom_a1,
                                tAgA1_slice[(None, k_tile)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                            )
                        else:
                            cute.copy(
                                tma_atom_a1,
                                tAgA1_slice[(None, k_tile)],
                                tAsA[(None, handle.index)],
                                tma_bar_ptr=handle.barrier,
                                mcast_mask=a_full_mcast_mask,
                                cache_policy=cutlass.Int64(L2_HINTS[self.a_hint]),
                            )
                        for j in cutlass.range_constexpr(self.nsub):
                            if cutlass.const_expr(self.b_hint is None):
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, b_k)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_slices[j][(None, b_k)],
                                    tBsBs[j][(None, handle.index)],
                                    tma_bar_ptr=handle.barrier,
                                    mcast_mask=b_full_mcast_mask,
                                    cache_policy=cutlass.Int64(L2_HINTS[self.b_hint]),
                                )
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if k_tile + cutlass.Int32(1) < k1_tile_cnt:
                            peek_ab_empty_status = ab_producer.try_acquire()

                    x_cta, tile_idx, valid, clc_state = self._clc_next(
                        clc_pipeline, clc_state, clc_response_ptr, cta_rank_in_cluster
                    )
                ab_producer.tail()

            # MMA warp (identical to deployed LinearGemmC21Sm100)
            if warp_idx == self.mma_warp_id:
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

                if cutlass.const_expr(self.nsub == 1):
                    acc_producer_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                        ab_consumer.reset()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if is_leader_cta:
                            peek_ab_full_status = ab_consumer.try_wait()
                            acc_pipes[0].producer_acquire(acc_producer_state)
                        for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            if is_leader_cta:
                                handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                                tile_crd = (None, None, None, handle.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                                cute.gemm(
                                    tiled_mma, tCtAcc, tCrA[tile_crd], tCrBs[0][tile_crd], tCtAcc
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
                    if cutlass.const_expr(self.a_collector):
                        a_stage_bytes = cute.size_in_bytes(
                            self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))
                        )
                        b_stage_bytes = cute.size_in_bytes(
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
                    acc_s0 = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    acc_s1 = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_acc_stage
                    )
                    valid = cutlass.Boolean(True)
                    while valid:
                        if is_leader_cta:
                            if cutlass.const_expr(self.num_acc_stage == 1):
                                acc0 = tCtAcc_base[(None, None, None, 0)]
                                acc1 = tCtAcc_base[(None, None, None, 1)]
                            else:
                                acc0 = tCtAcc_base[
                                    (None, None, None, acc_s0.index * cutlass.Int32(2))
                                ]
                                acc1 = tCtAcc_base[
                                    (
                                        None,
                                        None,
                                        None,
                                        acc_s1.index * cutlass.Int32(2) + cutlass.Int32(1),
                                    )
                                ]
                            if cutlass.const_expr(self.a_collector):
                                acc_tmem0 = prims.make_tmem_ptr(
                                    acc0.iterator.toint(), self.acc_dtype
                                )
                                acc_tmem1 = prims.make_tmem_ptr(
                                    acc1.iterator.toint(), self.acc_dtype
                                )
                            ab_consumer.reset()
                            acc_pipes[0].producer_acquire(acc_s0)
                            held = []
                            for kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, acc0, tCrA[crd], tCrBs[0][crd], acc0)
                                held.append(h)
                            acc_pipes[1].producer_acquire(acc_s1)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, kk != 0)
                                cute.gemm(tiled_mma, acc1, tCrA[crd], tCrBs[1][crd], acc1)
                                held[kk].release()

                            for k_tile in cutlass.range(P, k_tile_cnt - P, 1, unroll=1):
                                h = ab_consumer.wait_and_advance()
                                if cutlass.const_expr(self.a_collector):
                                    da = desc_a_root.advance_start_address(
                                        cutlass.Int32(h.index) * a_stage_bytes
                                    )
                                    b_off = cutlass.Int32(h.index) * b_stage_bytes
                                    db0 = desc_b_roots[0].advance_start_address(b_off)
                                    db1 = desc_b_roots[1].advance_start_address(b_off)
                                    if prims.elect_sync():
                                        for kp in cutlass.range_constexpr(num_kphase):
                                            koff = kp * kphase_bytes
                                            dak = da.advance_start_address(koff)
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem0,
                                                dak,
                                                db0.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                            )
                                            prims.tcgen05_mma(
                                                prims.Tcgen05MMAKind.F16,
                                                prims.CTAGroup.CTA_2,
                                                acc_tmem1,
                                                dak,
                                                db1.advance_start_address(koff),
                                                idesc,
                                                True,
                                                collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                            )
                                else:
                                    crd = (None, None, None, h.index)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, acc0, tCrA[crd], tCrBs[0][crd], acc0)
                                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(tiled_mma, acc1, tCrA[crd], tCrBs[1][crd], acc1)
                                h.release()

                            held2 = []
                            for kk in cutlass.range_constexpr(P):
                                h = ab_consumer.wait_and_advance()
                                crd = (None, None, None, h.index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, acc0, tCrA[crd], tCrBs[0][crd], acc0)
                                held2.append(h)
                            acc_pipes[0].producer_commit(acc_s0)
                            for kk in cutlass.range_constexpr(P):
                                crd = (None, None, None, held2[kk].index)
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(tiled_mma, acc1, tCrA[crd], tCrBs[1][crd], acc1)
                                held2[kk].release()
                            acc_pipes[1].producer_commit(acc_s1)
                        acc_s0.advance()
                        acc_s1.advance()
                        _, _, valid, clc_state = self._clc_next(
                            clc_pipeline, clc_state, clc_response_ptr, 0
                        )
                    acc_pipes[0].producer_tail(acc_s0)
                    acc_pipes[1].producer_tail(acc_s1)

            # Mode-0 Epilogue warps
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

                copy_atom_t2r = cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition.x32), self.acc_dtype
                )
                tiled_copy_t2r = tcgen05.make_tmem_copy(
                    copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
                )
                thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tidx)
                tTR_tAcc_base = thr_copy_t2r.partition_S(tAcc_epi)

                gC_mnl = cute.local_tile(mC_mnl, self.out_cta_tile, (None, None, None))
                gC_epi = cute.flat_divide(gC_mnl, epi_tile)
                tTR_gC = thr_copy_t2r.partition_D(gC_epi)
                tTR_rAcc = cute.make_rmem_tensor(
                    tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
                )
                assert cute.size(tTR_rAcc) == self.epi_n
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)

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
                c_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=c_stage_per_group,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
                )

                num_sub = self.num_sub
                n_local = (num_sub * self.nsub) // self.epi_groups

                tile_idx = bidz
                x_cta = bidx
                num_tiles_executed = cutlass.Int32(0)
                valid = cutlass.Boolean(True)
                while valid:
                    m_cl, n_t = self._tile_mn(tile_idx, num_m_clusters)
                    cta_m = m_cl * self.slot_m + x_cta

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

                        if cutlass.const_expr(self.nsub == 1):
                            acc_buf = acc_cs0.index
                        elif cutlass.const_expr(self.num_acc_stage == 1):
                            acc_buf = j
                        else:
                            acc_buf = (
                                acc_cs0.index if cutlass.const_expr(j == 0) else acc_cs1.index
                            ) * cutlass.Int32(2) + cutlass.Int32(j)

                        bSG_gC = bSG_gC_partitioned[
                            (None, None, None, cta_m, n_t * self.nsub + j, 0)
                        ]
                        bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                        tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_buf)]
                        tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, sub)], tTR_rAcc)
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

                        tTR_rC.store(tTR_rAcc.load().to(self.c_dtype))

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

    LinearGemmTwoSourceLocalFirstC21Sm100.gemm_ts_local_first_kernel.set_name_prefix(
        LinearGemmTwoSourceLocalFirstC21Sm100.__name__,
        remove_cutlass_symbol=True,
        keep_mangled_name=False,
    )


# ----------------------------------------------------------------------
# Strictly M-free compile caches (cache_size == 1 across all M shapes!)
# ----------------------------------------------------------------------
_compiled_mode0: dict[tuple[Any, ...], Any] = {}
_compiled_ts_mode0: dict[tuple[Any, ...], Any] = {}
_compiled_ts_local_first: dict[tuple[Any, ...], Any] = {}
_ts_local_first_dispatch_count: int = 0


def get_ts_local_first_dispatch_count() -> int:
    return int(_ts_local_first_dispatch_count)


def reset_ts_local_first_dispatch_count() -> None:
    global _ts_local_first_dispatch_count
    _ts_local_first_dispatch_count = 0


def cache_sizes() -> dict[str, int]:
    """Return current compile-cache entry counts."""
    return {
        "mode0_pure": len(_compiled_mode0),
        "ts_mode0": len(_compiled_ts_mode0),
        "ts_local_first": len(_compiled_ts_local_first),
    }


def _ensure_aligned_2d(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if (tensor.data_ptr() & 15) != 0:
        tensor = tensor.clone()
    return tensor


def _get_compiled_mode0(device_idx: int, k_dim: int, n_dim: int, cfg: GemmConfigC21):
    key = (int(device_idx), int(k_dim), int(n_dim), cfg.cache_key())
    fn = _compiled_mode0.get(key)
    if fn is None:
        assert _CUTE_DSL_AVAILABLE, "CUTLASS CuTe-DSL is unavailable."
        with torch.cuda.device(device_idx):
            gemm = LinearGemmC21Sm100(k_dim, n_dim, cfg)
            hw = utils.HardwareInfo()
            max_active_clusters = hw.get_max_active_clusters(
                gemm.cluster_shape_mn[0] * gemm.cluster_shape_mn[1]
            )
            s_sym = cute.sym_int()
            x_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, k_dim), stride=(k_dim, 1), assumed_align=16
            )
            w_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (n_dim, k_dim), stride=(k_dim, 1), assumed_align=16
            )
            o_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, n_dim), stride=(n_dim, 1), assumed_align=16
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
            _compiled_mode0[key] = fn
    return fn


# ----------------------------------------------------------------------
# Direct execution helpers + startup precompilation
# ----------------------------------------------------------------------
@torch.no_grad()
def gemm_c21_mode0(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    cfg_name: str = "c21_192x2_g1_gn7_ac",
) -> torch.Tensor:
    """Mode 0: Pure BF16 GEMM ``D = x @ weight^T`` via SM100 ``cluster=(2, 1)`` CuTe-DSL."""
    x_c = _ensure_aligned_2d(x)
    w_c = _ensure_aligned_2d(weight)
    M, K = x_c.shape
    N = w_c.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
    if M == 0:
        return out
    cfg = C21_CONFIGS[cfg_name]
    fn = _get_compiled_mode0(x_c.device.index, K, N, cfg)
    with torch.cuda.device(x_c.device):
        fn(x_c, w_c, out)
    return out


def precompile_w5_c21_kernels(
    device: int | torch.device | None = None,
    *,
    include_ffn_down: bool = True,
    include_to_out: bool = True,
    eps: float = 1e-5,
) -> dict[str, int]:
    """Precompile symbolic-``M`` SM100 ``cluster=(2, 1)`` kernels at startup (zero cold recompile).

    Compiles:
      - ``ffn_down`` Mode 0 (``K=14336, N=5376, c21_192x2_g1_gn7_ac``)
      - Two-source local-first ``to_out`` (``K0=3584, K1=3584, N=5376``) and slab-signal sync kernels
    """
    del eps
    if not cute_dsl_available():
        return cache_sizes()
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_idx = int(device.index if device.index is not None else torch.cuda.current_device())
    else:
        dev_idx = int(device)

    if include_ffn_down and ffn_down_c21_enabled():
        _get_compiled_mode0(dev_idx, H3_FFN_INTER_DIM, H3_HIDDEN_DIM, DEFAULT_FFN_DOWN_C21_CONFIG)
    if include_to_out and to_out_c21_enabled():
        if to_out_fullk_lf3_enabled():
            for local_is_first in (True, False):
                _get_compiled_ts_local_first(
                    dev_idx,
                    3584,
                    3584,
                    H3_HIDDEN_DIM,
                    local_is_first,
                    DEFAULT_TO_OUT_C21_CONFIG,
                )
        try:
            from .u2_comm_sync_cute import precompile_u2_comm_sync_kernels

            precompile_u2_comm_sync_kernels(dev_idx)
        except Exception as exc:
            logger.debug("MiniMaxH3 u2_comm_sync precompile skipped: %s", exc)
    return cache_sizes()


# ----------------------------------------------------------------------
# Opaque torch.compile(fullgraph=True) + CUDA-graph-safe custom ops
# ----------------------------------------------------------------------
@torch.library.custom_op(
    "trtllm::minimax_h3_v2_ffn_down_c21_cute_u2",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.needs_fixed_stride_order,),
)
def ffn_down_c21_cute(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Opaque custom op for H3 BF16 ``ffn_down`` via SM100 ``cluster=(2, 1)`` CuTe-DSL."""
    if x.ndim != 2 or weight.ndim != 2 or weight.shape[1] != x.shape[1]:
        raise ValueError(
            f"Expected 2D x [M, K] and weight [N, K], got x={tuple(x.shape)} weight={tuple(weight.shape)}."
        )
    if x.shape[0] == 0:
        return torch.empty((0, weight.shape[0]), dtype=x.dtype, device=x.device)
    if (
        ffn_down_c21_cute_available()
        and x.is_cuda
        and weight.is_cuda
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and ffn_down_c21_shape_ok(weight.shape, x.shape[1])
    ):
        return gemm_c21_mode0(x, weight, cfg_name=DEFAULT_FFN_DOWN_C21_CONFIG.name)
    return F.linear(x, weight)


@ffn_down_c21_cute.register_fake
def _(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)


def _get_compiled_ts_mode0(
    device_idx: int, k0_dim: int, k1_dim: int, n_dim: int, cfg: GemmConfigC21
):
    key = (int(device_idx), int(k0_dim), int(k1_dim), int(n_dim), cfg.cache_key())
    fn = _compiled_ts_mode0.get(key)
    if fn is None:
        assert _CUTE_DSL_AVAILABLE, "CUTLASS CuTe-DSL is unavailable."
        with torch.cuda.device(device_idx):
            gemm = LinearGemmTwoSourceMode0C21Sm100(k0_dim, k1_dim, n_dim, cfg)
            hw = utils.HardwareInfo()
            max_active_clusters = hw.get_max_active_clusters(
                gemm.cluster_shape_mn[0] * gemm.cluster_shape_mn[1]
            )
            s_sym = cute.sym_int()
            x0_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, k0_dim), stride=(k0_dim, 1), assumed_align=16
            )
            x1_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, k1_dim), stride=(k1_dim, 1), assumed_align=16
            )
            w_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (n_dim, k0_dim + k1_dim),
                stride=(k0_dim + k1_dim, 1),
                assumed_align=16,
            )
            o_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, n_dim), stride=(n_dim, 1), assumed_align=16
            )
            fn = cute.compile(
                gemm,
                x0_fake,
                x1_fake,
                w_fake,
                o_fake,
                max_active_clusters,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_ts_mode0[key] = fn
    return fn


@torch.no_grad()
def gemm_c21_two_source_mode0(
    x0: torch.Tensor,
    x1: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    cfg_name: str = "c21_192x2_g1_gn7_ac",
) -> torch.Tensor:
    """Two-source full-K BF16 GEMM ``[x0, x1] @ weight.T`` on SM100 ``cluster=(2, 1)``."""
    x0_c = _ensure_aligned_2d(x0)
    x1_c = _ensure_aligned_2d(x1)
    w_c = _ensure_aligned_2d(weight)
    m_rows, k0_dim = x0_c.shape
    k1_dim = x1_c.shape[1]
    n_dim = w_c.shape[0]
    if out is None:
        out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=x0_c.device)
    if m_rows == 0:
        return out
    out_c = out if (out.is_contiguous() and (out.data_ptr() & 15) == 0) else torch.empty_like(out)
    cfg = C21_CONFIGS[cfg_name]
    fn = _get_compiled_ts_mode0(x0_c.device.index, k0_dim, k1_dim, n_dim, cfg)
    with torch.cuda.device(x0_c.device):
        fn(x0_c, x1_c, w_c, out_c)
    if out_c is not out:
        out.copy_(out_c)
    return out


def _get_compiled_ts_local_first(
    device_idx: int,
    k0_dim: int,
    k1_dim: int,
    n_dim: int,
    local_is_first: bool,
    cfg: GemmConfigC21,
):
    key = (
        int(device_idx),
        int(k0_dim),
        int(k1_dim),
        int(n_dim),
        bool(local_is_first),
        cfg.cache_key(),
    )
    fn = _compiled_ts_local_first.get(key)
    if fn is None:
        assert _CUTE_DSL_AVAILABLE, "CUTLASS CuTe-DSL is unavailable."
        with torch.cuda.device(device_idx):
            gemm = LinearGemmTwoSourceLocalFirstC21Sm100(
                k0_dim, k1_dim, n_dim, cfg, local_is_first=local_is_first
            )
            hw = utils.HardwareInfo()
            max_active_clusters = hw.get_max_active_clusters(
                gemm.cluster_shape_mn[0] * gemm.cluster_shape_mn[1]
            )
            s_sym = cute.sym_int()
            x0_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, k0_dim), stride=(k0_dim, 1), assumed_align=16
            )
            x1_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, k1_dim), stride=(k1_dim, 1), assumed_align=16
            )
            w_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16,
                (n_dim, k0_dim + k1_dim),
                stride=(k0_dim + k1_dim, 1),
                assumed_align=16,
            )
            o_fake = cute.runtime.make_fake_tensor(
                cutlass.BFloat16, (s_sym, n_dim), stride=(n_dim, 1), assumed_align=16
            )
            sig_fake = cute.runtime.make_fake_tensor(
                cutlass.Int32, (4,), stride=(1,), assumed_align=16
            )
            fn = cute.compile(
                gemm,
                x0_fake,
                x1_fake,
                w_fake,
                o_fake,
                sig_fake,
                cutlass.Int32(1),
                cutlass.Int32(DEFAULT_FULLK_LF3_SLAB_EDGES[0]),
                cutlass.Int32(DEFAULT_FULLK_LF3_SLAB_EDGES[1]),
                max_active_clusters,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            )
            _compiled_ts_local_first[key] = fn
    return fn


@torch.no_grad()
def gemm_c21_two_source_local_first(
    x_local: torch.Tensor,
    x_peer: torch.Tensor,
    weight: torch.Tensor,
    slab_sig: torch.Tensor,
    *,
    target_seq: int,
    local_is_first: bool,
    slab0_end: int = DEFAULT_FULLK_LF3_SLAB_EDGES[0],
    slab1_end: int = DEFAULT_FULLK_LF3_SLAB_EDGES[1],
    out: torch.Tensor | None = None,
    cfg_name: str = "c21_192x2_g1_gn7_ac",
) -> torch.Tensor:
    """Unified single-launch local-first two-source FullK BF16 GEMM on SM100 ``cluster=(2, 1)``."""
    global _ts_local_first_dispatch_count
    x0_c = _ensure_aligned_2d(x_local)
    x1_c = _ensure_aligned_2d(x_peer)
    w_c = _ensure_aligned_2d(weight)
    m_rows, k0_dim = x0_c.shape
    k1_dim = x1_c.shape[1]
    n_dim = w_c.shape[0]
    if out is None:
        out = torch.empty((m_rows, n_dim), dtype=torch.bfloat16, device=x0_c.device)
    if m_rows == 0:
        return out
    out_c = out if (out.is_contiguous() and (out.data_ptr() & 15) == 0) else torch.empty_like(out)
    if slab_sig.dtype != torch.int32 or not slab_sig.is_contiguous() or slab_sig.shape != (4,):
        raise ValueError(
            f"slab_sig must be contiguous int32[4], got {slab_sig.dtype} {tuple(slab_sig.shape)}"
        )
    if (slab_sig.data_ptr() & 15) != 0:
        raise ValueError(f"slab_sig must be 16-byte aligned, got ptr={slab_sig.data_ptr():#x}")
    cfg = C21_CONFIGS[cfg_name]
    fn = _get_compiled_ts_local_first(x0_c.device.index, k0_dim, k1_dim, n_dim, local_is_first, cfg)
    with torch.cuda.device(x0_c.device), torch.inference_mode(False), torch.no_grad():
        fn(x0_c, x1_c, w_c, out_c, slab_sig, int(target_seq), int(slab0_end), int(slab1_end))
    _ts_local_first_dispatch_count += 1
    if out_c is not out:
        out.copy_(out_c)
    return out
