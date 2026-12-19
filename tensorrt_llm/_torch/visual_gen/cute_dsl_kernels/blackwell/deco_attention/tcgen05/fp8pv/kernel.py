# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The attention kernel of the tcgen05 targets (sm_100a, sm_103a, sm_107a), in a ping-pong schedule.

NVFP4 or MXFP8 Q'K' + FP8 P x E4M3 V with BF16 output. Persistent warp-specialized CTAs hold two 128-row Q tiles (one
softmax warpgroup each) that share one physical S tile in TMEM, with independent FP8 P tiles and O accumulators.

Warp roles:
    warps 0-3, 4-7   softmax warpgroups 0 and 1: S_j -> P_j (softmax.py)
    warps 8-11       epilogue warpgroup: the epilogue of both O tiles (epilogue.py)
    warp 12          MMA warp: QK0, PV0, QK1, PV1 per KV tile (../qk.py, mma.py), K(i) and V(i-1) from one ring slot
    warp 13          load warp: the TMA loads of Q', K', V and the v_mean rows
    warp 14          store warp: the TMA stores of O
    warp 15          idle (it hands its registers to the softmax warpgroups); with valid prefix lengths it stores the
                     zero rows of the units no role runs (epilogue.py)
Kernel object (PingPongAttention):
    __init__   configuration
    __call__   host-side setup of a launch: operand layouts, TMA atoms, the CTA's shared memory
    kernel     the CTA body: the setup of the CTA, then one branch per warp role
    _run_*     the operands of the load, MMA and softmax roles; the epilogue's loop over the work tiles is in its branch
Elsewhere: the roles' loops and steps (load.py, mma.py, softmax.py, epilogue.py), the host entry (launch.py), the
per-target schedule constants (tuning.py).
MMAs:
    * QK: the compile target's (../qk.py). PV: issued in K phases of pv_k keys (mma.py), N = 144 against [V | ones].
    * The columns of O_j after V take the sums of P over each KV tile: the row sum of exactly the P that the PV
      multiplies, and the weights of the means of V smoothing (mma.py).
"""

import dataclasses
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import min as dsl_min
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ... import target
from ...common.dsl import Tcgen05Fence, tcgen05_fence
from ...common.mem import load_invariant
from ...common.state import State
from ...constants import HEAD_DIM, Lens, p_prescale_log2
from .. import qk
from ..ptx import ld_global_nc_f32
from ..valid_len import valid_len
from . import tuning
from .epilogue import EpilogueRole
from .load import LoadRole
from .mma import MEANS_A_BYTES, MEANS_TILER, MmaRole
from .sched import (
    KV_BEGIN,
    KV_TILES,
    NPARTS,
    PART,
    SLOT_BASE,
    SPLIT_VALID_LEN,
    VALID_LEN,
    LiveTileScheduler,
    SplitTileSchedParams,
    SplitTileScheduler,
    TileSchedParams,
    TileScheduler,
    thread_group,
)
from .softmax import SoftmaxRole


def _rebase_mbar_array(arr, off):
    """Return the same mbarrier array shifted by off barriers (no re-initialization)."""
    return arr.__new_from_mlir_values__([arr.barrier_storage + off])


def _rebase_pipe(pipe, off):
    """Return a pipeline over the barriers off entries after pipe's (its full and empty arrays shift together)."""
    return dataclasses.replace(
        pipe,
        sync_object_full=_rebase_mbar_array(pipe.sync_object_full, off),
        sync_object_empty=_rebase_mbar_array(pipe.sync_object_empty, off),
    )


class PingPongAttention(LoadRole, MmaRole, SoftmaxRole, EpilogueRole):
    def __init__(
        self,
        sm_count: int,
        qk_channels: int,
        cluster_m: int = 1,
        split: bool = False,
        pdl: bool = True,
        lens: Lens | None = None,
        *,
        rescale_threshold: float,
        qk_dtype: str = "nvfp4",
        lse: bool = False,
    ):
        self.sm_count = sm_count
        # lse: the launch also writes the log2 LSE of every query row (epilogue.py)
        self.lse = lse
        self.is_mxfp8 = qk_dtype == "mxfp8"
        # T of the skip correction and the P pre-scale that goes with it (softmax.py)
        self.rescale_threshold = rescale_threshold
        self.p_prescale_log2 = p_prescale_log2(rescale_threshold)
        # lens: the valid lengths the launch takes (constants.Lens of True), or None: a batch element of n valid keys
        # attends its first n keys, and its query rows that are not valid are zero in O. The roles run the live units
        # (sched.py) over the KV tiles that hold a valid key; the idle warp stores the rows of the other units
        self.lens = lens
        # split: only the tail units after n_full, each split along KV into n_parts pieces merged in the epilogue
        self.split = split
        # pdl: the split launch follows a main launch, so it launches as its programmatic dependent; without a main
        # launch it follows the kernels that wrote its scale and counters (the preparation) and must see their
        # writes, so it launches normally
        self.pdl = pdl
        self.qk_acc_dtype = Float32
        self.pv_acc_dtype = Float32
        self.v_dtype = cutlass.Float8E4M3FN
        self.o_dtype = cutlass.BFloat16
        mma_tiler = (128, 128)
        tune = tuning.tuning()
        # the roles of a main launch with lengths that read the lengths with loads of their own (_role_work)
        self.own_loads = tune.lens_own_loads
        self.qk = qk.for_target(mma_tiler, qk_channels, qk_dtype)
        self.load_sleep_ns = tune.load_sleep_ns
        self.s_probe = tune.s_probe
        self.rescale_loop = tune.rescale_loop
        self.vs_batched = tune.vs_batched
        self.q_scales_early = 0 < tune.q_scales_early_channels <= qk_channels and not self.is_mxfp8
        self.kv_stage, self.epi_stage = tuning.stage_depths(qk_dtype, qk_channels, split)
        # V smoothing (mma.py): a means batch has vs_tiles KV tiles and as many v_mean rows. The sum of P over KV tile
        # t is in column 128 + t % 8 of O_j and becomes K slot t % 8 of the means MMA's A operand (K slot = column)
        self.vs_tiles = 8
        self.vs_shift = self.vs_tiles.bit_length() - 1
        self.head_dim_v = HEAD_DIM
        self.cta_tiler = (2 * mma_tiler[0], mma_tiler[1], self.head_dim_v)
        self.qk_mma_tiler = mma_tiler
        self.pv_mma_tiler = (mma_tiler[0], self.head_dim_v, mma_tiler[1])
        # keys per PV MMA (its K): 32, or 64 where the target has the K = 64 FP8 MMA
        self.pv_k = 64 if target.has_k64_fp8_mma() else 32
        # S loads that also return the row maximum (tcgen05.ld.red)
        self.use_ld_red = target.has_tmem_ld_red()
        # bytes of one K phase of a V stage (pv_k rows of 128 MN-major E4M3 channels), and of the ones block
        self.v_phase_bytes = 128 * self.pv_k
        # Two independent attention CTAs of the same head share K/V (and their scale factors) through TMA multicast
        # in a (2,1) cluster; Q, TMEM and all softmax/MMA handshakes stay local.
        self.cluster_shape_mn = (cluster_m, 1)
        # the TMEM allocation is sized for the compile target ("sm_100", "sm_103", ...)
        self.arch_str = target.arch_name()
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols(self.arch_str)

        self.epilogue_warp_ids = (8, 9, 10, 11)
        self.mma_warp_id = 12
        self.load_warp_id = 13
        self.store_warp_id = 14
        self.idle_warp_id = 15

        self.threads_per_warp = 32
        self.warps_per_wg = 4
        self.threads_per_wg = self.warps_per_wg * self.threads_per_warp
        self.threads_per_cta = self.threads_per_warp * 16
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_warp + 3 * self.threads_per_wg,
        )
        self.split_barrier = pipeline.NamedBarrier(barrier_id=9, num_threads=self.threads_per_wg)
        self.tmem_dealloc_barrier = pipeline.NamedBarrier(
            barrier_id=7, num_threads=self.threads_per_wg
        )
        # Long waits block on named barriers instead of polling mbarriers:
        # softmax WG j -> epilogue WG (final row stats), epilogue WG -> store warp (sO ready)
        self.stats_bar_id = 3  # + stage
        self.stats_bar_threads = 2 * self.threads_per_wg
        self.epi_bar_id = 5  # + stage
        self.epi_bar_threads = self.threads_per_wg + self.threads_per_warp
        # softmax warpgroup j -> MMA warp: its last block sums of a work tile are in the means A operand
        self.vs_bar_id = 10  # + stage
        self.vs_bar_threads = self.threads_per_wg + self.threads_per_warp

        # One physical S tile alternates between the two logical score pipelines: each softmax warpgroup drains it
        # before releasing its logical pipeline, and the MMA warp consumes that next-empty credit before overwriting S.
        self.tmem_s_offset = 0
        self.tmem_o0_offset = 224
        self.tmem_o1_offset = 368
        # Independent FP8 P tiles (32 columns each), followed by the QK component's scale factors (columns 192..223).
        self.tmem_p0_offset = 128
        self.tmem_p1_offset = 160
        # Each O_j accumulator is 144 columns: the PV MMA runs with N = 144 against [V | ones], so the columns from
        # 128 on take sums of P (N must be a multiple of 16; both accumulators are 16-aligned).
        self.pv_n = HEAD_DIM + 16

        self.num_regs_softmax = 192
        # the split epilogue (publish and merge of the KV pieces) takes 16 registers of the other warps
        self.num_regs_epilogue = 88 if split else 72
        self.num_regs_other = 40 if split else 56
        self.buffer_align_bytes = 1024

        # pipeline depths
        self.q_stage = 2
        self.p_mma_stage = 1
        self.softmax_epi_stage = 2
        self.mma_epi_stage = 2
        self.mma_softmax_stage = 1

    def _shared_storage(self, o_smem_layout_staged, qk_fields, vs_layouts):
        """Return the struct of the CTA's shared memory; vs_layouts: the A and B layouts of the means MMA's operands."""
        MemRange, Align = cute.struct.MemRange, cute.struct.Align
        sMA_l, sMB_l = vs_layouts
        fields = dict(
            load_q_mbar_ptr=MemRange[Int64, self.q_stage * 2],
            load_kv_mbar_ptr=MemRange[Int64, self.kv_stage * 2],
            mma_s0_mbar_ptr=MemRange[Int64, self.mma_softmax_stage * 2],
            mma_s1_mbar_ptr=MemRange[Int64, self.mma_softmax_stage * 2],
            p0_mma_mbar_ptr=MemRange[Int64, self.p_mma_stage * 2],
            p1_mma_mbar_ptr=MemRange[Int64, self.p_mma_stage * 2],
            s0_epi_mbar_ptr=MemRange[Int64, self.softmax_epi_stage * 2],
            s1_epi_mbar_ptr=MemRange[Int64, self.softmax_epi_stage * 2],
            epi_store_mbar_ptr=MemRange[Int64, self.epi_stage * 2],
            mma_epi_mbar_ptr=MemRange[Int64, self.mma_epi_stage * 2],
            tmem_holding_buf=Int32,
            # softmax warpgroup j -> MMA warp: the last quarter of P_j is stored
            p_tail_mbar_ptr=MemRange[Int64, 2],
            # the v_mean ring's empty barriers (its TMA completes on the K/V slot loaded with it). They sit in the
            # leading barrier block. After sMB their 1 KiB alignment padding would take the 256-channel NVFP4 split
            # launch past the opt-in shared-memory limit (target.max_smem_optin)
            vm_mbar_ptr=MemRange[Int64, 2],
        )
        if self.split:
            # softmax -> epilogue exchange of the split launch (row, 2 values, stage, warpgroup): the final anchor
            # of a KV piece in value 0
            fields["sVec"] = Align[MemRange[Float32, 128 * 2 * 2 * 2], 16]
            # per O tile: whether this piece arrived last at the tile's counter and merges it (epilogue.py)
            fields["split_last"] = MemRange[Int32, 2]
        fields.update(
            sO=Align[
                MemRange[self.o_dtype, cute.cosize(o_smem_layout_staged)], self.buffer_align_bytes
            ],
            **qk_fields,
            # constant E4M3 ones: the N columns 128..143 of the PV B operand (the 1 KB swizzle atoms one K phase
            # spans: four at K = 32, eight at K = 64)
            sOnes=Align[MemRange[cutlass.Uint8, self.v_phase_bytes], self.buffer_align_bytes],
            # means MMA operands: one K16 operand of BF16 block sums per softmax warpgroup, the v_mean ring
            sMA=Align[MemRange[cutlass.BFloat16, cute.cosize(sMA_l)], self.buffer_align_bytes],
            sMB=Align[MemRange[cutlass.BFloat16, cute.cosize(sMB_l)], self.buffer_align_bytes],
        )
        return cute.struct(type("SharedStorage", (), {"__annotations__": fields}))

    @cute.jit
    def __call__(
        self,
        qk_ptrs: Tuple,
        v_ptr: cute.Pointer,
        v_mean_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        s: Int32,
        sk: Int32,
        h: Int32,
        b: Int32,
        score_scale_addr: Int64,
        v_scale_addr: Int64,
        n_full: Int32,
        n_parts: Int32,
        split_o_addr: Int64,
        split_ml_addr: Int64,
        split_flag_addr: Int64,
        lens,
        lse_addr,
        stream: cuda.CUstream,
    ):
        dv = self.head_dim_v
        h_r = 1
        # Q, K (and their scale factors) as the QK component lays them out
        qk_tensors = self.qk.global_tensors(qk_ptrs, s, sk, h, b)
        # V: [B, SK, H, 128] -> (dv, sk, ((h_r, h), b))
        v_layout = cute.make_layout(
            (dv, sk, ((h_r, h), b)),
            stride=(1, dv * h, ((0, dv), Int64(sk) * h * dv)),
        )
        v = cute.make_tensor(v_ptr, v_layout)
        # O: [B, SQ, H, 128] -> (s, dv, ((h_r, h), b))
        o_layout = cute.make_layout(
            (s, dv, ((h_r, h), b)),
            stride=(dv * h, 1, ((dv, dv), Int64(s) * h * dv)),
        )
        o = cute.make_tensor(o_ptr, o_layout)

        # work units and grid
        o_shape = cute.shape((s, dv, ((h_r, h), b)))
        problem_shape_mhb = (
            cute.ceil_div(cute.size(o_shape[0]), self.cta_tiler[0]),
            cute.size(o_shape[2][0]),
            cute.size(o_shape[2][1]),
        )
        if cutlass.const_expr(self.split):
            # n_full whole units are done by the main kernel; this launch covers the rest, n_parts KV pieces each
            self.tile_sched_params = SplitTileSchedParams(
                problem_shape_mhb, n_full, n_parts, cute.ceil_div(sk, self.qk_mma_tiler[1])
            )
            n_items = n_full + (cute.size(problem_shape_mhb) - n_full) * n_parts
            grid = (dsl_min(self.sm_count, n_items - n_full), 1, 1)
        else:
            self.tile_sched_params = TileSchedParams(problem_shape_mhb, n_full)
            grid = (dsl_min(self.sm_count, n_full), 1, 1)

        self.v_major_mode = OperandMajorMode.MN
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        # MMAs: the QK of the target; the PV with P from TMEM
        cta_group = tcgen05.CtaGroup.ONE
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = OperandMajorMode.K
        qk_tiled_mma = self.qk.make_tiled_mma(cta_group)
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype,
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.pv_acc_dtype,
            cta_group,
            self.pv_mma_tiler[:2],
            p_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.pv_mma_tiler[:2]

        # shared-memory layouts: the Q' stages, the K/V ring, the O staging tiles
        q_smem_layout_staged, k_stage_layout, qk_sf_smem_layouts = self.qk.smem_layouts(
            qk_tiled_mma, self.q_stage, self.kv_stage
        )
        v_smem_layout_staged_origin = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, self.v_dtype, self.kv_stage
        )
        # K(i) and V(i-1) share a ring slot [K(i) | V(i-1)]: V sits kv_k_bytes after K, slots are kv_slot_bytes apart.
        v_stage_layout = cute.select(v_smem_layout_staged_origin, mode=[0, 1, 2])
        k_stage_bytes = cute.size_in_bytes(self.qk.k_smem_dtype, k_stage_layout)
        v_stage_bytes = cute.size_in_bytes(self.v_dtype, v_stage_layout)
        self.kv_k_bytes = k_stage_bytes
        self.kv_slot_bytes = k_stage_bytes + v_stage_bytes
        k_smem_layout_staged = cute.append(
            k_stage_layout,
            cute.make_layout(
                self.kv_stage, stride=self.kv_slot_bytes * 8 // self.qk.k_smem_dtype.width
            ),
        )
        v_smem_layout_staged = cute.append(
            v_stage_layout,
            cute.make_layout(
                self.kv_stage,
                stride=self.kv_slot_bytes * 8 // self.v_dtype.width,
            ),
        )
        sK_cosize = self.kv_stage * self.kv_slot_bytes

        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.o_dtype, self.o_layout, self.epi_tile, self.epi_stage
        )

        # TMA atoms: Q', K' and their scale factors (QK component), V, O
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_kv_load_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, qk_tiled_mma.thr_id
        )
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        qk_atoms, self.tma_copy_q_bytes, self.tma_copy_k_bytes = self.qk.tma_atoms(
            tma_load_op,
            tma_kv_load_op,
            qk_tensors,
            q_smem_layout_staged,
            k_smem_layout_staged,
            qk_sf_smem_layouts,
            qk_tiled_mma,
            self.cluster_shape_mn,
            self.cluster_layout_vmnk,
            s,
            sk,
            h,
            b,
        )
        tma_atom_q, tma_tensor_q, q_sf_tma, tma_atom_k, tma_tensor_k, k_sf_tma = qk_atoms
        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_kv_load_op,
            v,
            v_smem_layout,
            self.pv_mma_tiler,
            pv_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])
        tma_atom_o, tma_tensor_o = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op, o, o_smem_layout, self.epi_tile
        )
        self.tma_copy_v_bytes = cute.size_in_bytes(self.v_dtype, v_smem_layout)

        # means MMA of V smoothing: O_j[:, 0..127] += (K16 BF16 block sums, K-major in SMEM) x (16 v_mean rows,
        # MN-major in SMEM; the batches fill K slots 0..7 of both)
        bf16 = cutlass.BFloat16
        mn_mma = cute.make_tiled_mma(
            tcgen05.MmaF16BF16Op(
                bf16,
                Float32,
                MEANS_TILER,
                cta_group,
                tcgen05.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.MN,
            )
        )
        # A: one stage per softmax warpgroup (32-byte swizzle); B: the v_mean ring
        sMA_l = sm100_utils.make_smem_layout_a(mn_mma, MEANS_TILER, bf16, 2)
        sMB_l = sm100_utils.make_smem_layout_b(mn_mma, MEANS_TILER, bf16, 2)
        # the first vs_tiles rows of the B stages as (channel, row, stage) for the TMA of a batch's v_mean rows
        sMB_tma_l = cute.make_composed_layout(
            sMB_l.inner,
            0,
            cute.make_layout(((64, 2), self.vs_tiles, 2), stride=((1, 1024), 64, 2048)),
        )
        # v_mean [B, H, ceil(SK / 128), 128] -> (128, rows, ((h_r, h), b)): one row per KV tile, loaded vs_tiles rows
        # at a time (the TMA fills the rows of a last batch past the last tile with zeros)
        vm_rows = cute.ceil_div(sk, self.qk_mma_tiler[1])
        mVM = cute.make_tensor(
            v_mean_ptr,
            cute.make_layout(
                (dv, vm_rows, ((h_r, h), b)), stride=(1, dv, ((0, vm_rows * dv), h * vm_rows * dv))
            ),
        )
        tma_atom_vm, tma_tensor_vm = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_load_op,
            mVM,
            cute.select(sMB_tma_l, mode=[0, 1]),
            cute.composition(cute.make_identity_layout(mVM.shape), (dv, self.vs_tiles)),
        )
        self.tma_copy_vm_bytes = dv * self.vs_tiles * 2
        vs_args = (tma_atom_vm, tma_tensor_vm, sMB_tma_l)

        self.shared_storage = self._shared_storage(
            o_smem_layout_staged,
            self.qk.storage_fields(
                q_smem_layout_staged, sK_cosize, qk_sf_smem_layouts, self.buffer_align_bytes
            ),
            (sMA_l, sMB_l),
        )
        smem_bytes = self.shared_storage.size_in_bytes()
        smem_limit = target.max_smem_optin()
        if cutlass.const_expr(smem_bytes > smem_limit):
            raise ValueError(
                f"shared memory of {smem_bytes} B for {type(self.qk).__name__} "
                f"(channels={self.qk.channels}, split={self.split}) exceeds {target.arch_name()} "
                f"opt-in limit {smem_limit} B"
            )
        if cutlass.const_expr(smem_bytes + 1024 > 256 * 1024):
            raise ValueError(
                f"shared memory of {smem_bytes} B for {type(self.qk).__name__} "
                f"(channels={self.qk.channels}, split={self.split}) exceeds the 256 KiB range "
                "addressed by the kernel's 14-bit shared-memory descriptors"
            )
        # shared memory offsets of the means MMA operands and the v_mean ring's empty barriers
        offs = self.shared_storage._offsets
        assert offs["load_q_mbar_ptr"] == 0  # the base the MMA warp offsets from
        self.vs_offs = (offs["sMA"], offs["sMB"], offs["vm_mbar_ptr"])

        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            tma_atom_q,
            tma_tensor_q,
            q_sf_tma,
            tma_atom_k,
            tma_tensor_k,
            k_sf_tma,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_o,
            tma_tensor_o,
            score_scale_addr,
            v_scale_addr,
            q_smem_layout_staged,
            k_smem_layout_staged,
            qk_sf_smem_layouts,
            v_smem_layout_staged,
            o_smem_layout_staged,
            self.tile_sched_params,
            (split_o_addr, split_ml_addr, split_flag_addr)
            + ((lens, Int64(o_ptr.toint())) if self.lens else ())
            # the LSE output: only an LSE build takes it
            + ((lse_addr,) if self.lse else ()),
            vs_args,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
            # the KV-split launch reads only the inputs and writes other O rows than the main launch, so it is
            # launched as its programmatic dependent
            use_pdl=self.split and self.pdl,
        )

    def _make_pipelines(self, storage, cluster_layout_vmnk):
        """Return the pipelines of the CTA on the barrier arrays of the shared storage, one attribute per participant.

            load_q, load_kv     load warp (TMA) -> MMA warp: the Q' stages and the K/V ring
            mma_s0, mma_s1      MMA warp (QK_j) -> softmax warpgroup j: S
            p0_mma, p1_mma      softmax warpgroup j -> MMA warp (PV_j): P_j
            s0_epi, s1_epi      softmax warpgroup j -> epilogue warpgroup: the final row statistics
            mma_epi             MMA warp (last PV_j) -> epilogue warpgroup: O_j
            epi_store           epilogue warpgroup -> store warp: the staged O tiles
        * The three *_pipe attributes are whole pipelines: the softmax role rebases those of warpgroup 0 to its own
          warpgroup. `epilogue` is the tuple of the epilogue warpgroup's participants (the consumers of s0_epi,
          s1_epi and mma_epi, the producer of epi_store).
        * Every pipeline defers the synchronization of its barrier initialization to the kernel
          (pipeline_init_arrive, pipeline_init_wait).
        """
        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=thread_group(1),
            consumer_group=thread_group(1),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        load_kv_producer, load_kv_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=thread_group(1),
            consumer_group=(
                pipeline.CooperativeGroup(pipeline.Agent.Warp)
                if self.cluster_shape_mn[0] > 1
                else thread_group(1)
            ),
            tx_count=self.tma_copy_k_bytes + self.tma_copy_v_bytes,
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            # K, KSF and V are B operands shared along cluster M: with multicast signalling each CTA's empty
            # barrier expects both MMA warps' tcgen05 completion arrivals before a ring slot is refilled.
            mcast_mode_mn=(0, 1),
            enable_multicast_signaling=self.cluster_shape_mn[0] > 1,
            defer_sync=True,
        ).make_participants()
        mma_s0_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_softmax_stage,
            producer_group=thread_group(1),
            consumer_group=thread_group(self.threads_per_wg),
            barrier_storage=storage.mma_s0_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        mma_s0_producer, _ = mma_s0_pipe.make_participants()
        mma_s1_producer, _ = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_softmax_stage,
            producer_group=thread_group(1),
            consumer_group=thread_group(self.threads_per_wg),
            barrier_storage=storage.mma_s1_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        p0_mma_pipe = pipeline.PipelineAsyncUmma.create(
            num_stages=self.p_mma_stage,
            producer_group=thread_group(self.threads_per_wg),
            consumer_group=thread_group(1),
            barrier_storage=storage.p0_mma_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        _, p0_mma_consumer = p0_mma_pipe.make_participants()
        _, p1_mma_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.p_mma_stage,
            producer_group=thread_group(self.threads_per_wg),
            consumer_group=thread_group(1),
            barrier_storage=storage.p1_mma_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        s0_epi_pipe = pipeline.PipelineAsync.create(
            num_stages=self.softmax_epi_stage,
            producer_group=thread_group(self.threads_per_wg),
            consumer_group=thread_group(self.threads_per_wg),
            barrier_storage=storage.s0_epi_mbar_ptr.data_ptr(),
            defer_sync=True,
        )
        _, s0_epi_consumer = s0_epi_pipe.make_participants()
        _, s1_epi_consumer = pipeline.PipelineAsync.create(
            num_stages=self.softmax_epi_stage,
            producer_group=thread_group(self.threads_per_wg),
            consumer_group=thread_group(self.threads_per_wg),
            barrier_storage=storage.s1_epi_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        epi_store_producer, epi_store_consumer = pipeline.PipelineAsync.create(
            num_stages=self.epi_stage,
            producer_group=thread_group(self.threads_per_wg),
            consumer_group=thread_group(self.threads_per_warp),
            barrier_storage=storage.epi_store_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        mma_epi_producer, mma_epi_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_epi_stage,
            producer_group=thread_group(1),
            consumer_group=thread_group(self.threads_per_wg),
            barrier_storage=storage.mma_epi_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        return State(
            load_q_producer=load_q_producer,
            load_q_consumer=load_q_consumer,
            load_kv_producer=load_kv_producer,
            load_kv_consumer=load_kv_consumer,
            mma_s0_pipe=mma_s0_pipe,
            mma_s0_producer=mma_s0_producer,
            mma_s1_producer=mma_s1_producer,
            p0_mma_pipe=p0_mma_pipe,
            p0_mma_consumer=p0_mma_consumer,
            p1_mma_consumer=p1_mma_consumer,
            s0_epi_pipe=s0_epi_pipe,
            epi_store_consumer=epi_store_consumer,
            mma_epi_producer=mma_epi_producer,
            # the participants of the epilogue warpgroup, which its loop over the work tiles carries
            epilogue=(s0_epi_consumer, s1_epi_consumer, mma_epi_consumer, epi_store_producer),
        )

    def _smem_tensors(self, storage, q_layout, k_layout, qk_sf_layouts, v_layout, o_layout):
        """Return the tensors of the shared storage by their staged layouts: sQ, sK, QK scale factors, sV, sO, sVec."""
        sQ, sK, qk_sf_smem = self.qk.smem_tensors(storage, q_layout, k_layout, qk_sf_layouts)
        # sK and sV are the K' and V parts of the K/V ring slots: V sits kv_k_bytes after K in a slot
        sV_ptr = cute.recast_ptr(
            cute.recast_ptr(storage.sK.data_ptr() + self.kv_k_bytes, dtype=self.v_dtype),
            v_layout.inner,
        )
        sV = cute.make_tensor(sV_ptr, v_layout.outer)
        sO = storage.sO.get_tensor(o_layout.outer, swizzle=o_layout.inner)
        sVec = None
        if cutlass.const_expr(self.split):
            # the anchor exchange of the split launch: (row, 2 values, stage, warpgroup)
            sVec = storage.sVec.get_tensor(
                cute.make_layout((128, 2, 2, 2), stride=(2, 1, 256, 512))
            )
        return sQ, sK, qk_sf_smem, sV, sO, sVec

    def _role_storage(self, st):
        """The shared storage as the calling role's own instance: its field pointers are derived in its branch."""
        return self.shared_storage(st.storage.base)

    def _tile_scheduler(self, tile_sched_params, lens=None):
        """Return the tile scheduler of this CTA; lens: None, or (the addresses of the lengths, padded length of k)."""
        if cutlass.const_expr(self.split):
            # the work items of the split launch come after the n_full whole units of the main launch
            return SplitTileScheduler(
                tile_sched_params,
                cute.arch.block_idx()[0] + tile_sched_params.n_full,
                cute.arch.grid_dim(),
                lens,
            )
        if cutlass.const_expr(lens is not None):
            return LiveTileScheduler(
                tile_sched_params,
                cute.arch.block_idx()[0],
                cute.arch.grid_dim(),
                (*lens, self.cluster_shape_mn[0]),
            ).start()
        return TileScheduler(tile_sched_params, cute.arch.block_idx()[0], cute.arch.grid_dim())

    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        q_sf_tma: Tuple,
        tma_atom_k: cute.CopyAtom,
        mK_kdl: cute.Tensor,
        k_sf_tma: Tuple,
        tma_atom_v: cute.CopyAtom,
        mV_dkl: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        mO_qdl: cute.Tensor,
        score_scale_addr: Int64,
        v_scale_addr: Int64,
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        qk_sf_smem_layouts: Tuple,
        v_smem_layout_staged: cute.ComposedLayout,
        o_smem_layout_staged: cute.ComposedLayout,
        tile_sched_params: TileSchedParams,
        split_args: Tuple,
        vs_args: Tuple,
    ):
        """The CTA body: the setup every thread runs (cluster, shared storage, pipelines, barriers, TMEM, shared-memory
        tensors, the tile scheduler), then the role of the thread's warp over the work tiles of the CTA."""
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        split_scratch = split_args[:3]
        lens, o_addr = split_args[3:5] if self.lens else (None, None)
        lse_addr = split_args[-1] if self.lse else None
        if cutlass.const_expr(not self.split):
            # nothing in the dependent KV-split launch reads this launch's output: release it right away
            cute.arch.griddepcontrol_launch_dependents()
        # the layout of self.cluster_layout_vmnk, built again: the host's value belongs to the host function
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk), (qk_tiled_mma.thr_id.shape,)
        )
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank)
        kv_cta_layout = cute.make_layout(self.cluster_shape_mn[0])
        kv_mcast_mask = None
        if cutlass.const_expr(self.cluster_shape_mn[0] > 1):
            kv_mcast_mask = cute.nvgpu.cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, cta_coord_vmnk, mcast_mode=1
            )

        if warp_idx == self.load_warp_id:
            self.qk.prefetch_descriptors(tma_atom_q, q_sf_tma, tma_atom_k, k_sf_tma)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_o)
            cute.nvgpu.cpasync.prefetch_descriptor(vs_args[0])

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        if cutlass.const_expr(self.split):
            split_scratch = (*split_scratch, Int32(storage.split_last.data_ptr().toint()))
        pipes = self._make_pipelines(storage, cluster_layout_vmnk)
        p_tail_ptr = storage.p_tail_mbar_ptr.data_ptr()
        # (computed here, outside the warp-role branches)
        tma_atom_vm, tma_tensor_vm, sMB_tma_l = vs_args
        sMB_tma = storage.sMB.get_tensor(sMB_tma_l.outer, swizzle=sMB_tma_l.inner)
        sMA_addr = Int32(storage.sMA.data_ptr().toint())
        sMB_addr = Int32(storage.sMB.data_ptr().toint())
        vm_empty = storage.vm_mbar_ptr.data_ptr()
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(p_tail_ptr, self.threads_per_wg)
                cute.arch.mbarrier_init(p_tail_ptr + 1, self.threads_per_wg)
                # v_mean ring stage empty: the MMA warp's commit
                for ring_stage in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(vm_empty + ring_stage, 1)
            cute.arch.mbarrier_init_fence()
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_ids[0],
            arch=self.arch_str,
        )
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sQ, sK, qk_sf_smem, sV, sO, sVec = self._smem_tensors(
            storage,
            q_smem_layout_staged,
            k_smem_layout_staged,
            qk_sf_smem_layouts,
            v_smem_layout_staged,
            o_smem_layout_staged,
        )

        qk_thr_mma = qk_tiled_mma.get_slice(0)
        pv_thr_mma = pv_tiled_mma.get_slice(0)
        # TMEM accumulator layouts of S (one physical tile, which both QKs write) and of O_j: each role builds the
        # views it uses from the allocation base
        s_tmem_layout = qk_thr_mma.make_fragment_C(
            qk_thr_mma.partition_shape_C(self.qk_mma_tiler)
        ).layout
        o_tmem_layout = pv_thr_mma.make_fragment_C(
            pv_thr_mma.partition_shape_C(self.pv_mma_tiler[:2])
        ).layout

        if cutlass.const_expr(self.lens):
            tile_sched = self._tile_scheduler(tile_sched_params, (lens, mK_kdl.shape[0]))
        else:
            tile_sched = self._tile_scheduler(tile_sched_params)
        work_tile = tile_sched.get_current_work()
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        # TMEM: the allocator warp allocates, then every warp of the CTA passes one barrier at this common PC
        tmem.allocate(self.num_tmem_alloc_cols)
        tcgen05_fence(Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.barrier()
        tcgen05_fence(Tcgen05Fence.AFTER_THREAD_SYNC)

        seqlen_k = mK_kdl.shape[0]
        n_kv_tiles = cute.ceil_div(seqlen_k, self.qk_mma_tiler[1])

        # what the setup made, as one state object: the _run_* methods assemble the arguments of the load, MMA and
        # softmax roles from it, and the epilogue's steps take it
        st = State(
            warp_idx=warp_idx,
            tidx=tidx,
            # the global operands the roles load: TMA atoms and tensors, the addresses of the device scalars and of
            # the split launch's exchange buffers
            tma_atom_q=tma_atom_q,
            mQ_qdl=mQ_qdl,
            q_sf_tma=q_sf_tma,
            tma_atom_k=tma_atom_k,
            mK_kdl=mK_kdl,
            k_sf_tma=k_sf_tma,
            tma_atom_v=tma_atom_v,
            mV_dkl=mV_dkl,
            tma_atom_vm=tma_atom_vm,
            tma_tensor_vm=tma_tensor_vm,
            score_scale_addr=score_scale_addr,
            v_scale_addr=v_scale_addr,
            split_args=split_scratch,
            # the CTA in its cluster
            cta_coord_vmnk=cta_coord_vmnk,
            kv_cta_layout=kv_cta_layout,
            kv_mcast_mask=kv_mcast_mask,
            # shared memory: the storage (a role reads its fields from its own instance, _role_storage), pipelines,
            # P-tail barriers, operand stages, O staging tiles, anchor exchange, means operands, v_mean barriers
            storage=storage,
            pipes=pipes,
            p_tail_ptr=p_tail_ptr,
            sQ=sQ,
            sK=sK,
            qk_sf_smem=qk_sf_smem,
            qk_sf_smem_layouts=qk_sf_smem_layouts,
            sV=sV,
            sO=sO,
            sVec=sVec,
            sMB_tma=sMB_tma,
            sMA_addr=sMA_addr,
            sMB_addr=sMB_addr,
            vm_empty=vm_empty,
            # the MMAs and tensor memory
            qk_tiled_mma=qk_tiled_mma,
            qk_thr_mma=qk_thr_mma,
            pv_thr_mma=pv_thr_mma,
            tmem=tmem,
            s_tmem_layout=s_tmem_layout,
            o_tmem_layout=o_tmem_layout,
            # the work of the CTA
            tile_sched=tile_sched,
            work_tile=work_tile,
            seqlen_k=seqlen_k,
            seqlen_q=mQ_qdl.shape[0],
            n_kv_tiles=n_kv_tiles,
            lens=lens,
            lse_addr=lse_addr,
        )

        # The four role warps form one warpgroup, which hands its registers to the softmax warpgroups with one
        # setmaxnreg that all its warps execute (the instruction is warpgroup-uniform). The idle warp does nothing
        # else, save the zero rows of a padded call. With an LSE output, the epilogue warpgroup and the other warps
        # take exclusive branches: the values that only one side reads then do not stay live through the code of the
        # other side and its register limit.
        role_args = (
            st,
            warp_idx,
            tile_sched_params,
            lens,
            o_addr,
            lse_addr,
            mQ_qdl,
            mO_qdl,
            tma_atom_o,
            split_scratch,
        )
        if cutlass.const_expr(self.lse):
            if warp_idx >= self.epilogue_warp_ids[0] and warp_idx < self.mma_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_epilogue)
                self._run_epilogue(st)
            else:
                self._other_roles(*role_args)
        else:
            self._other_roles(*role_args)
            self._epilogue_branch(st, warp_idx)
        if cutlass.const_expr(self.cluster_shape_mn[0] > 1):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        return

    @cute.jit
    def _other_roles(
        self,
        st,
        warp_idx,
        tile_sched_params,
        lens,
        o_addr,
        lse_addr,
        mQ_qdl,
        mO_qdl,
        tma_atom_o,
        split_scratch,
    ):
        """The roles of the warps outside the epilogue warpgroup: idle, load, MMA, store and softmax."""
        if warp_idx >= self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
        if warp_idx == self.idle_warp_id:
            # with seq lengths, q has the padded length of k
            if cutlass.const_expr(self.lens):
                self.zero_rows(
                    tile_sched_params,
                    lens,
                    o_addr,
                    lse_addr,
                    st.seqlen_k if self.lens.seq else mQ_qdl.shape[0],
                    st.seqlen_k,
                    st.tidx,
                )
        if warp_idx == self.load_warp_id:
            self._run_load_warp(st)
        if warp_idx == self.mma_warp_id:
            self._run_mma_warp(st)
        if warp_idx == self.store_warp_id:
            self.store_warp(
                mO_qdl,
                tma_atom_o,
                st.sO,
                st.pipes.epi_store_consumer,
                self._role_work("store", st.tile_sched, st.work_tile),
                split_scratch[3] if cutlass.const_expr(self.split) else None,
            )
        if warp_idx < self.epilogue_warp_ids[0]:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            self._run_softmax(st)

    @cute.jit
    def _epilogue_branch(self, st, warp_idx):
        """The epilogue warpgroup: both O tiles of every work tile, then the release of tensor memory."""
        if warp_idx >= self.epilogue_warp_ids[0] and warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_epilogue)
            self._run_epilogue(st)

    @cute.jit
    def _run_epilogue(self, st):
        """Run the epilogue warpgroup's loop over its work tiles, then release tensor memory."""
        pipes, tmem = st.pipes, st.tmem
        epi_sched, epi_work = self._role_work("epilogue", st.tile_sched, st.work_tile)
        if cutlass.const_expr(self.split):
            # The split epilogue keeps no participant state and no tensor memory address across work tiles: it
            # derives the participants from the scheduler's count of work items done (each advances the anchor
            # consumers by 1 and the O consumer and staging producer by 2) and reads the address in each tile.
            while epi_work.is_valid_tile:
                n_done = epi_sched.tiles_done()
                tile_pipes = tuple(
                    self._participant_after(p, n_done * per_tile)
                    for p, per_tile in zip(pipes.epilogue, (1, 1, 2, 2))
                )
                self._epilogue_work_tile(
                    st,
                    self._epilogue_operands(st),
                    tile_pipes,
                    epi_work,
                    epi_sched if self.lse else None,
                )
                epi_sched.advance_to_next_work()
                epi_work = epi_sched.get_current_work()
            tmem_ptr = st.tmem.retrieve_ptr(self.qk_acc_dtype)
        elif cutlass.const_expr(self.lse):
            # With an LSE output, the epilogue reads its operands and the tensor memory address in each tile: its
            # register limit does not hold them live across work tiles.
            epi_pipes = pipes.epilogue
            while epi_work.is_valid_tile:
                epi_pipes = self._epilogue_work_tile(
                    st, self._epilogue_operands(st), epi_pipes, epi_work
                )
                epi_sched.advance_to_next_work()
                epi_work = epi_sched.get_current_work()
            tmem_ptr = st.tmem.retrieve_ptr(self.qk_acc_dtype)
        else:
            epi = self._epilogue_operands(st)
            epi_pipes = pipes.epilogue
            while epi_work.is_valid_tile:
                epi_pipes = self._epilogue_work_tile(st, epi, epi_pipes, epi_work)
                epi_sched.advance_to_next_work()
                epi_work = epi_sched.get_current_work()
            tmem_ptr = epi.tmem_ptr
        tmem.relinquish_alloc_permit()
        self.tmem_dealloc_barrier.arrive_and_wait()
        tmem.free(tmem_ptr)

    @cute.jit
    def _run_load_warp(self, st):
        """Run the load warp (load.py) with its operands from the state."""
        storage = self._role_storage(st)
        tile_sched, work_tile = self._role_work("load", st.tile_sched, st.work_tile)
        self.load_warp(
            (
                st.tma_atom_q,
                st.mQ_qdl,
                st.q_sf_tma,
                st.tma_atom_k,
                st.mK_kdl,
                st.k_sf_tma,
                st.sQ,
                st.sK,
                st.qk_sf_smem,
                st.qk_thr_mma,
            ),
            (st.tma_atom_v, st.mV_dkl, st.sV, st.pv_thr_mma),
            (st.tma_atom_vm, st.tma_tensor_vm, st.sMB_tma, st.sMB_addr, st.vm_empty),
            (
                st.pipes.load_q_producer,
                st.pipes.load_kv_producer,
                storage.load_kv_mbar_ptr.data_ptr() + self.kv_stage,
            ),
            (st.cta_coord_vmnk, st.kv_cta_layout, st.kv_mcast_mask),
            (tile_sched, work_tile),
            st.n_kv_tiles,
            st.tidx,
        )

    @cute.jit
    def _run_mma_warp(self, st):
        """Run the MMA warp (mma.py) with its operands from the state."""
        storage, pipes = self._role_storage(st), st.pipes
        tmem_ptr = st.tmem.retrieve_ptr(self.qk_acc_dtype)
        tStS = cute.make_tensor(tmem_ptr + self.tmem_s_offset, st.s_tmem_layout)
        qk_mma = self.qk.mma_setup(
            st.qk_tiled_mma, tmem_ptr, st.sQ, st.sK, st.qk_sf_smem, st.qk_sf_smem_layouts
        )

        idesc_pv = self.pv_idesc()
        v_addr0 = Int32(storage.sK.data_ptr().toint()) + self.kv_k_bytes
        sq_addr = None
        if cutlass.const_expr(self.qk.q_tmem):
            sq_addr = Int32(storage.sQ.data_ptr().toint())
        # K/V ring slot empty barriers (the load warp's kv_empty_ptr)
        kv_empty_addr = Int32(storage.load_kv_mbar_ptr.data_ptr().toint()) + self.kv_stage * 8
        ones_addr = Int32(storage.sOnes.data_ptr().toint())
        smem_base = Int32(storage.load_q_mbar_ptr.data_ptr().toint())  # the first field: offset 0
        tmem_base = Int32(tmem_ptr.toint())
        o0_addr = tmem_base + self.tmem_o0_offset
        o1_addr = tmem_base + self.tmem_o1_offset
        p0_addr = tmem_base + self.tmem_p0_offset
        p1_addr = tmem_base + self.tmem_p1_offset
        ones_u32 = cute.make_tensor(
            cute.recast_ptr(storage.sOnes.data_ptr(), dtype=Int32),
            cute.make_layout(self.v_phase_bytes // 4),
        )
        self.mma_warp(
            qk_mma,
            tStS,
            (tmem_base, o0_addr, o1_addr, p0_addr, p1_addr, idesc_pv),
            (v_addr0, sq_addr, kv_empty_addr, ones_addr, smem_base, st.p_tail_ptr),
            ones_u32,
            (
                pipes.mma_s0_producer,
                pipes.mma_s1_producer,
                pipes.load_q_consumer,
                pipes.load_kv_consumer,
                pipes.mma_epi_producer,
                pipes.p0_mma_consumer,
                pipes.p1_mma_consumer,
            ),
            self._role_work("mma", st.tile_sched, st.work_tile),
            st.n_kv_tiles,
            st.tidx,
        )

    @cute.jit
    def _run_softmax(self, st):
        """Run the softmax warpgroup of the thread's warp (softmax.py): both warpgroups run one traced body.

        The warpgroup's S/P/stats pipelines are the S0/P0/stats0 ones rebased by the warpgroup at runtime (the barriers
        of warpgroup 1 sit right after those of warpgroup 0 in SMEM), and so are its P/O TMEM columns.
        """
        storage, pipes = self._role_storage(st), st.pipes
        # log2-domain softmax multiplier of the raw scores, a device scalar (the score scale from the
        # preparation); never read on the host
        score_scale = load_invariant(Float32, st.score_scale_addr)
        wg = st.warp_idx // self.warps_per_wg
        tmem_ptr = st.tmem.retrieve_ptr(self.qk_acc_dtype)
        tStS = cute.make_tensor(tmem_ptr + self.tmem_s_offset, st.s_tmem_layout)
        tOtOi = cute.make_tensor(
            tmem_ptr + self.tmem_o0_offset + wg * (self.tmem_o1_offset - self.tmem_o0_offset),
            st.o_tmem_layout,
        )
        _, mma_si_consumer = _rebase_pipe(pipes.mma_s0_pipe, wg * 2).make_participants()
        pi_mma_producer, _ = _rebase_pipe(pipes.p0_mma_pipe, wg * 2).make_participants()
        si_epi_producer, _ = _rebase_pipe(
            pipes.s0_epi_pipe, wg * 2 * self.softmax_epi_stage
        ).make_participants()
        # the addresses of K slots 0..7 and 8..15 of this thread's row of its warpgroup's means A operand
        # (K-major BF16 rows of 32 bytes, 32-byte swizzle: the two 16-byte halves of row r swap when bit 2 of
        # r is set) and the TMEM address of its lane's O_j columns from HEAD_DIM on
        row = st.tidx % (self.threads_per_wg)
        a_row = st.sMA_addr + wg * MEANS_A_BYTES + row * 32
        swz = ((row >> 2) & 1) * 16
        vs_row = (
            a_row + swz,
            a_row + (16 ^ swz),
            Int32(tmem_ptr.toint())
            + (((st.warp_idx % self.warps_per_wg) * self.threads_per_warp) << 16)
            + self.tmem_o0_offset
            + wg * (self.tmem_o1_offset - self.tmem_o0_offset)
            + HEAD_DIM,
        )
        self.softmax(
            wg=wg,
            tensor_args=(
                tStS,
                st.sVec[None, None, None, wg] if self.split else None,
                tOtOi,
                st.pv_thr_mma,
                # the warpgroup's own P-empty barrier (committed after each PV_j)
                storage.p0_mma_mbar_ptr.data_ptr() + self.p_mma_stage + wg * 2,
                st.p_tail_ptr,
            ),
            pipeline_args=(mma_si_consumer, si_epi_producer, pi_mma_producer),
            qk_thr_mma=st.qk_thr_mma,
            value_args=(st.seqlen_k, st.n_kv_tiles, score_scale),
            sched_args=self._role_work("softmax", st.tile_sched, st.work_tile),
            vs_row=vs_row,
        )

    @staticmethod
    def _participant_after(participant, n):
        """Return a copy of the pipeline participant `participant` (at its initial state) advanced by n stages."""
        participant = participant.clone()
        participant.advance(n)
        return participant

    def _epilogue_operands(self, st):
        """Return what the epilogue warpgroup reads for every work tile."""
        # the split epilogue reads both scales in each merge
        score_scale = scale_output = None
        if cutlass.const_expr(not self.split):
            score_scale = ld_global_nc_f32(st.score_scale_addr)
            scale_output = load_invariant(Float32, st.v_scale_addr)
        tmem_ptr = st.tmem.retrieve_ptr(self.qk_acc_dtype)
        tOtO0 = cute.make_tensor(tmem_ptr + self.tmem_o0_offset, st.o_tmem_layout)
        tOtO1 = cute.make_tensor(tmem_ptr + self.tmem_o1_offset, st.o_tmem_layout)
        vec0 = vec1 = None
        if cutlass.const_expr(self.split):
            # this thread's rows of the anchor exchange of softmax warpgroups 0 and 1
            thread_idx = st.tidx % (self.threads_per_wg)
            vec0 = st.sVec[thread_idx, None, None, 0]
            vec1 = st.sVec[thread_idx, None, None, 1]
        return State(
            score_scale=score_scale,
            scale_output=scale_output,
            v_scale_addr=st.v_scale_addr,
            tmem_ptr=tmem_ptr,
            tOtO0=tOtO0,
            tOtO1=tOtO1,
            vec0=vec0,
            vec1=vec1,
        )

    @cute.jit
    def _epilogue_work_tile(self, st, epi, epi_pipes, work_tile, sched=None):
        """Run the epilogue of both O tiles of a work tile (epilogue.py); return epi_pipes as they are after it.
        sched: the scheduler at the work tile (split launch with an LSE output)."""
        s0_epi_consumer, s1_epi_consumer, mma_epi_consumer, epi_store_producer = epi_pipes
        # with lengths: the rows of the work tile's 256 below the valid queries of its batch element; the epilogue
        # stores the rows after them as zeros
        live_rows = None
        if cutlass.const_expr(self.lens):
            n_q = self.valid_keys(work_tile)
            if cutlass.const_expr(not self.lens.seq):
                n_q = valid_len(st.lens.q, work_tile.tile_idx[2][1], st.seqlen_q)
            live_rows = n_q - work_tile.tile_idx[0] * self.cta_tiler[0]
        # with an LSE output: its arguments (_lse_args). The split epilogue gets the state and the scheduler: it makes
        # them in its merge phase, so that the coordinates of the work tile do not stay live through its publish phase.
        lse_args = None
        if cutlass.const_expr(self.lse):
            if cutlass.const_expr(self.split):
                lse_args = (st, sched)
            else:
                lse_args = self._lse_args(st, work_tile, epi.score_scale)
        if cutlass.const_expr(self.split):
            # both O tiles in one pass: publish first, then merge (the two merges run on different SMs)
            s0_epi_consumer, s1_epi_consumer, mma_epi_consumer, epi_store_producer = (
                self.epilogue_split(
                    st.pv_thr_mma,
                    (epi.tOtO0, epi.tOtO1, epi.vec0, epi.vec1, st.sO),
                    (
                        s0_epi_consumer,
                        s1_epi_consumer,
                        mma_epi_consumer,
                        epi_store_producer,
                    ),
                    epi.v_scale_addr,
                    tuple(work_tile.tile_idx[i] for i in (PART, NPARTS, SLOT_BASE)),
                    st.split_args,
                    st.score_scale_addr,
                    lse_args,
                    live_rows,
                )
            )
        else:
            # one O tile at a time (the softmax warpgroups rescale O themselves)
            s0_epi_consumer, mma_epi_consumer, epi_store_producer = self.epilogue_tile(
                st.pv_thr_mma,
                (epi.tOtO0, st.sO[None, None, 0]),
                (s0_epi_consumer, mma_epi_consumer, epi_store_producer),
                epi.v_scale_addr,
                0,
                lse_args,
                live_rows,
            )
            s1_epi_consumer, mma_epi_consumer, epi_store_producer = self.epilogue_tile(
                st.pv_thr_mma,
                (epi.tOtO1, st.sO[None, None, 1 if self.epi_stage > 1 else 0]),
                (s1_epi_consumer, mma_epi_consumer, epi_store_producer),
                epi.v_scale_addr,
                1,
                lse_args,
                live_rows,
            )
        return s0_epi_consumer, s1_epi_consumer, mma_epi_consumer, epi_store_producer

    def _lse_args(self, st, work_tile, score_scale):
        """Return the LSE arguments of a work tile (epilogue.py, _store_lse): the LSE address of its first query row,
        its rows below the padded query length, the head count (the row stride) and the score scale."""
        h, b = work_tile.tile_idx[2]
        row0 = work_tile.tile_idx[0] * self.cta_tiler[0]
        heads = cute.size(st.mQ_qdl.shape[2][0])
        return (
            st.lse_addr
            + ((Int64(b) * Int64(st.seqlen_q) + Int64(row0)) * Int64(heads) + Int64(h)) * 4,
            st.seqlen_q - row0,
            heads,
            score_scale,
        )

    def _role_work(self, role, tile_sched, work_tile):
        """Return the scheduler and the first work of a warp role: those of the CTA, or a scheduler of its own."""
        # the roles of own_loads in a main launch with lengths: a scheduler at the same work with loads of its own
        if self.lens and not self.split and role in self.own_loads:
            tile_sched = tile_sched.own_loads()
            work_tile = tile_sched.get_current_work()
        elif self.lse:
            # with an LSE output, each role gets its first work itself: the coordinates of the setup's work do not
            # stay live into the roles and their register limits
            work_tile = tile_sched.get_current_work()
        return tile_sched, work_tile

    def kv_range(self, work_tile, n_kv_tiles):
        """Return (first KV tile, KV tile count) of a work item: the whole row, or one KV piece of a split unit."""
        if cutlass.const_expr(self.split):
            return work_tile.tile_idx[KV_BEGIN], work_tile.tile_idx[KV_TILES]
        # with lengths the row ends with the KV tile that holds the last valid key of the batch element (and so does
        # the last live piece of a split unit: sched.py)
        if cutlass.const_expr(self.lens):
            return 0, cute.ceil_div(self.valid_keys(work_tile), self.qk_mma_tiler[1])
        return 0, n_kv_tiles

    def valid_keys(self, work_tile):
        """Return the valid prefix length of the batch element of a work item of a launch with lengths."""
        return work_tile.tile_idx[SPLIT_VALID_LEN if self.split else VALID_LEN]


PingPongAttention.kernel.set_name_prefix(
    PingPongAttention.__name__, remove_cutlass_symbol=True, keep_mangled_name=False
)
