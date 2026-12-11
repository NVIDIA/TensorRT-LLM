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
# FORKED_FROM: tensorrt_llm/_torch/cute_dsl_kernels/megamoe_genphase_levers.py@0d95ec46cc
"""Levers of the MegaMoE-local backend on the generation-phase MegaMoE kernel.

Each lever is a component subclass that overrides only the methods it changes; none adds state, so a kernel that
applies them keeps the plain kernel's workspaces and results (``sort_local_prefix`` re-lays the token communication's
shared memory within the plain footprint):

* ``weight_evict_first`` (:class:`EvictFirstWeightMainloop`): the routed weight and weight-scale TMA loads carry the
  L2 evict_first hint, so the streamed weights leave the token, scale and flag lines resident.
* ``token_comm_pdl`` (:class:`PdlGenphaseTokenComm`): the token-communication grid launches under programmatic
  dependent launch and waits on its grid dependency before any of its roles runs. Its launch latency and prologue
  then overlap the tail of the launch before it. The main kernel reads the routing only through this grid's
  workspace, never directly.
* ``fenceless_exchange`` (:class:`LeverGenphaseTokenComm`): the top-k exchange sends each route as one tagged 64-bit
  word with a relaxed system-scope store, and the receiving sort polls the words themselves and clears each one it
  read, so the exchange needs no staging copy, no system fence and no ready flag, and keeps no state from one launch
  to the next.
* ``sort_local_prefix`` (:class:`LeverGenphaseTokenComm`): each sort CTA derives its source's segment bases itself,
  with the helper's fold, load ranking and padded prefix on the same count rows, instead of waiting for the helper's
  published prefixes. The helper still publishes every table for the other readers, and the refine, which reads them,
  waits for them itself.
* ``tail_single_sync`` (:class:`SingleSyncTailBarrier`, :class:`SingleCtaSharedResetWorkspace`): the main kernel's
  tail runs one grid sync instead of two. CTA 0 alone resets the shared tail space and then publishes the NVLink
  arrival, so no second grid sync has to order every CTA's reset before it.
* ``l2_prefetch`` (on): the token communication orders the local experts by index instead of by descending load, and
  every CTA's TMA-A warp bulk-prefetches into L2, at kernel entry and long before the routing counts land, its share of
  the FC1 weight tiles the first claims read under that order (:data:`DEFAULT_L2_PREFETCH_FC1_TILES` cluster tiles;
  :func:`l2_prefetch_fc1_tiles_for`). The weight stream is otherwise idle until the counts land. Every FC2 contribution
  lands in its own (token, top-k) row of the pre-reduced plane, so the order changes no result; with the in-kernel top-k
  reduce the kernel keeps the load order and does not prefetch.
* ``refine_local_tables`` (on with ``sort_local_prefix``): the refine derives its expert table and block total from
  the count rows (the helper's fold, ranking and padded prefixes) instead of waiting for the helper's prefixes.
* ``refine_direct_store`` (on): each refine thread
  stores its own word of every atom straight to the pool behind one proxy fence, instead of staging runs in SMEM
  and bulk-storing them behind a group barrier each.
* ``refine_static_claim`` (on with ``refine_local_tables``): refine group ``r`` takes blocks ``r, r + G, ...`` (G refine
  groups, pushers' first) instead of from a global counter, so a claim costs no counter round trip.
* ``sort_sf_scatter`` (with ``sort_local_prefix``, from ``SORT_SF_SCATTER_DEFAULT_MIN_WORLD`` ranks): each sort CTA
  writes the canonical scale-factor rows of its own source's routes as it places them and counts its source once per
  local expert; the main kernel's TMA-B waits for W counts and the refine does not run.
* ``pusher_sf`` (on where a pusher warp walks at most ``PUSHER_SF_MAX_CHUNKS_PER_WARP`` route chunks; needs
  ``sort_local_prefix``, off beside the fenceless exchange, ``sort_sf_scatter`` and ``fc1_sfb_direct``): the sorts place
  each source's routes in route order inside an expert (no shared-memory atomics), and each pusher CTA, idle once its
  payload has drained, owns local experts: it walks every source's top-k plane in the sorts' pool order, which gives
  each owned expert's source rows and every expert's total (hence the scale-factor bases) without the count rows or the
  gather index, and writes the expert's canonical scale-factor blocks with whole-line stores. The refine does not run;
  the main kernel's TMA-B waits for the expert's owner.
* ``scheduler_local_sizes`` (on with the expert-index order): the main kernel's scheduler warp folds the count rows into
  per-expert sizes in SMEM (which the TMA-B warp reads too) instead of waiting for the helper's published sizes.
* ``scheduler_preclaim`` (on with ``die_aware``): the scheduler settles the cluster's die and its leader takes the first
  own-die FC1 id before the counts land; the first claim decision then needs no counter round trip.
* ``fc1_sfb_direct`` (off, :data:`_FC1_SFB_DIRECT`): the main kernel's TMA-B warp
  copies the FC1 scale factors of every live tile row from the plain plane (through ``gather_index``) straight
  into its SFB stage in the block-scaled atom order and completes those bytes on the pair leader's full barrier, so
  the token communication runs no refine and the FC1 scale factors no longer wait for it. The refine levers and
  ``sort_sf_scatter`` have nothing to act on and are off with it. Only 128-token tiles take it
  (:data:`FC1_SFB_DIRECT_MAX_TOKEN_TILE`): a 256-token tile has twice the rows per lane and a shallow token pipeline,
  and there the per-k-tile build costs more than the refine it saves.
* ``route_quant_fold`` (on): the token communication routes and
  quantizes the decode rows itself (``megamoe_route_quant_fold``), so the route-quant seat launches nothing. Each
  exchange CTA routes its slice of the top-k plane (up to two rows a warp) and sends it to every peer; CTA 0 fences
  once for all slices. The pushers quantize their rows (several warps a row) and push them, to every peer up to
  ``RQ_FOLD_BROADCAST_MAX_WORLD`` ranks, else to the peers they route to. The stage (ids, weights, E2M1 and scale
  rows) is the seat's bit for bit.
* ``norm_emit`` (with ``fenceless_exchange``; set per launch by the MegaMoE-local backend when the model's route-quant
  norm sent the stage, ``DEP_ROUTER_EMIT``): the norm that stages the routing already stored every route's tagged word
  in each peer's inbox and pushed each row's E2M1 and scale rows into the planes of the peers its experts live on
  (``norm_emit_geometry`` is what it addresses). The exchange CTAs only sort what their peer sent; the first pusher
  CTA publishes the payload once the norm grid completed (one system fence, the pusher count on every peer's two
  counters, as the batched publish adds); the other pushers send nothing and keep their scale-factor roles. The grid
  launches after the norm completed, not under PDL: a shared expert launched beside the norm on another stream would
  lose its own early launch (one-node MB: its first GEMM started 2.5-3 us later and the step was 2.5-5 us a layer
  slower where that path is critical). Receivers see
  what the token communication would have sent, so ranks that emit and ranks that do not share one exchange.
* ``gate_poll`` (on from ``GATE_POLL_DEFAULT_MIN_WORLD`` ranks): the TMA-B warp polls an FC1 tile's scale-factor
  readiness and an FC2 tile's FC1 completion counter without sleeping between the acquire loads (``GATE_POLL_NS``; the
  plain kernel sleeps 150 and 500 ns), so the last expert's FC2 starts sooner after its last FC1 tile signals. Only the
  polling changes, so the results are bit for bit the same.
* ``fc2_kslice`` (on from ``FC2_KSLICE_DEFAULT_MIN_WORLD`` ranks): every FC1 tile also counts itself on the K slice of
  the FC2 k-tile that reads its intermediate columns, and an FC2 tile whose token block is not complete yet loads each
  k-tile once its own slice is, so the last expert's FC2 runs the slices its first FC1 round produced while the leftover
  round finishes. Same k-tiles in the same order, so the results are bit for bit the same; declined (logged) where
  ``fc2_kslice_decline_reason`` names a reason. The kernel name carries ``_fc2kslice``.
* ``gather_first`` (on from 32 ranks at the launch buckets of ``GATHER_FIRST_DEFAULT_BUCKETS``, the form it is
  measured faster in): the TMA-B warp acquires an FC1 tile's first k-tile stage and
  releases the Gather-B warps onto it before it waits for the expert's scale factors, so the first activation gather
  overlaps that wait instead of following it. The gather reads only the payload and the gather index, which the
  Gather-B warps' own entry waits cover; the stage's expected bytes include its SFB copy, which is still issued only
  after the scale-factor gate, so the MMA reads the same bytes and the results are bit for bit the same. Declined
  with ``fc1_sfb_direct`` (that path builds its scale factors itself). The kernel name carries ``_gfirst``.
  ``GATHER_FIRST_DEFAULT_DEPTH`` (1) hands over up to that many first k-tile stages: past the first, a stage is handed
  over only if a non-blocking probe of its empty barrier finds it free, and the SFB copies of all of them follow the
  gate in k order (the kernel name carries ``_gfd<depth>``). At 32 ranks and bucket 32 a depth of 6 beside
  ``sf_words_early`` measured slower than depth 1.
* ``sf_words_early`` (with ``fenceless_sf`` and without ``flpay``; on from 32 ranks at the launch buckets of
  ``SF_WORDS_EARLY_DEFAULT_BUCKETS``): a pusher sends its scale-factor words before its activation rows, and lane 0 of
  every pusher warp does one relaxed add to the local ``payload_pushed`` counter right after its word stores, so the
  words leave the SM then rather than with the warp's next write (the ``after`` order, ``sf_words_early_first`` False,
  keeps the words after the activation rows and adds only the write). Same stores of the same values; nothing waits on
  the counter, which the tail resets. The kernel name carries ``_sfwe`` (``_sfwa`` for the ``after`` order).
* ``fenceless_sf`` (with ``sort_sf_scatter`` beside the fenceless exchange; on from 32 ranks at the launch buckets of
  ``FENCELESS_SF_DEFAULT_BUCKETS``, where it is faster than the plain plane; at bucket 64 and above it is slower, so it
  stays off there): after its activation rows, a pusher
  sends each token's scale-factor row as inverted 64-bit words (16-byte relaxed system-scope stores into
  ``sf_word_inbox``) instead of a bulk copy into the plain plane, and each sort CTA copies its source's rows into the
  canonical pool as soon as their words are non-zero, instead of after every peer's payload publication. A word that
  stays zero is read again once the payload counter is complete (an all-ones scale-factor word encodes to zero), so the
  publication still bounds the wait. The sort clears every word it read before it counts its source in
  ``fc1_sf_ready``. No sort waits for the scale-factor counter any more, so the main kernel's epilogues wait for both
  payload counters before the tail resets them, as with ``fc1_sfb_direct``. The canonical bytes are the same, so the
  results are bit for bit the same. The kernel name carries ``_fenceless_sf``. A ``fenceless_sf`` launch ends with the
  epoch tail where the epoch tail runs.
* ``flpay`` (with ``fenceless_sf``; off: ``_FLPAY_MIN_WORLD`` is None): the activation rows travel as fenceless words
  too. A pusher sends each token's E2M1 row as 64-bit words XOR ``payload_word_xor`` (16-byte relaxed system-scope
  stores into ``payload_word_inbox``) instead of a bulk copy into the plain plane, and once its pushes are out, every
  pusher warp but the one that publishes decodes rows of the sources it is given: it waits for the source's sort to name
  the tokens that route here (``payload_token_mask``), reloads a row until no word is zero, stores the decoded row to
  the plain plane where the FC1 gather reads it and clears the words. The FC1 gather waits for every receiver warp
  (``payload_decoded``) instead of every pusher's publication. A word that stays zero is read again once the payload
  counter is complete (only the data word equal to the mask encodes to zero), so the publication still bounds the wait,
  and the publication no longer waits on any receiver. Every epilogue acquires the receivers' count before the tail
  sync, which orders their clears before the next launch's words. The plain plane holds the same bytes, so the results
  are bit for bit the same. The kernel name carries ``_flpay``. Only a process that may run it carries the inbox in its
  workspace layout (``flpay_runs_at``): the symmetric workspace is allocated before the KV cache is sized.
* ``fc2_stsm`` (on): the FC2 epilogue loads each warp's
  accumulator slice in the 16x256b TMEM layout, which is the stmatrix fragment layout, and stages each 64-token
  subtile of the BF16 combine rows with eight ``stmatrix.x4.trans`` per thread instead of one 16-bit store per
  element; the staged rows are padded by 16 B so the eight rows of a block hit distinct banks. The bulk copies (and
  the in-kernel top-k reduce's bulk reduce-adds) read the same values from the same rows at the region's row stride,
  so the results are bit for bit the same. The kernel name carries ``_fc2stsm``.
* ``comm_done_wait`` (on with the batched publish): every token-communication CTA counts itself in ``comm_cta_done``
  after its last access to the tail-reset counters, and the main kernel's tail waits for all of them and for every
  pusher publication before it resets those counters. The tail reset assumes the main kernel outlives the token
  communication, which holds wherever an FC1 tile waits for the refine; on a rank no token routes to (no FC1 tile) the
  tail could otherwise reset a counter a refine participant has yet to read (that launch's refine then never sees its
  target) or one a late publication still adds to (the next launch's count then never equals its target). Only the
  tail's start moves, so the results are bit for bit the same. The kernel name carries ``_cdw``.
* ``idle_slot_skip`` (on at the launch buckets of ``IDLE_SLOT_SKIP_DEFAULT_BUCKETS``; needs ``l2_prefetch`` and
  redundant expert slots): the launch passes the local slots its slot map names
  (``slot_routed_mask``) and the entry FC1 L2 prefetch predicts the claim order over those slots only. A slot the map
  never names receives no row, so its size is zero and the claims skip it; without the mask the prefetch spends its
  tiles on such a slot's weights and leaves the routed slots after it cold. It only moves weight lines into L2, so the
  results are bit for bit the same. The kernel name carries ``_idleskip``.
* ``die_aware`` (:class:`~.megamoe_die_aware.DieAwarePhaseInterleavedFc12Scheduler`, upstream ``n_split``):
  the weights arrive die-major (``megamoe_die_placement``) and each cluster claims the weight-row half that lives in
  its own die's HBM from per-die work counters, stealing the other die's work once its own is claimed. Unlike the
  levers above it changes the weight layout the launch expects and adds two work counters to the local workspace.

:class:`GenphaseLeverMixin` applies them to a generation-phase kernel class.
"""

import functools
import math
from typing import ClassVar, Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Boolean, Int32, Int64, T, dsl_user_op

from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.symmetric_buffer import (
    SymmetricBufferDevice,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.dsl_helpers import (
    smem_exclusive_prefix,
    spin_wait,
    tma_multicast_mask,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.iket_compat import iket
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.helpers.utils import (
    ceil_div,
    padded_expert_rows,
)
from tensorrt_llm.logger import logger

from .cutedsl_megamoe.communication.token_protocol import TokenSrcMetadata
from .cutedsl_megamoe.helpers.device_workspace import DeviceWorkspace
from .cutedsl_megamoe.helpers.kernel_stamps import (
    GenphaseCommStampSlot,
    GenphaseStampSlot,
    KernelStamps,
)
from .cutedsl_megamoe.helpers.ptx_helpers import (
    TmaCacheHintEvictFirst,
    cp_async_bulk_s2g,
    exit,
    fence_proxy_async_shared_cta,
    ld_relaxed_sys_b64,
    nanosleep,
    read_clock64,
    red_add_relaxed_sys_s32,
    red_add_release_gpu_s32,
    red_async_add_release_gpu_s32,
    st_relaxed_sys_b64,
    tma_load_1d,
)
from .cutedsl_megamoe.helpers.smem_workspace import SmemWorkspace
from .cutedsl_megamoe.helpers.software_sync import NvlinkBarrier, SoftwareGridSync
from .cutedsl_megamoe.kernel_src.rubin.inference.mega.block_scaled_swap_ab_fc12_extension import (
    BlockScaledSwapAbFc12Extension,
)
from .cutedsl_megamoe.kernel_src.rubin.inference.mega.block_scaled_swap_ab_fc12_mainloop_gen_specialized import (
    BlockScaledSwapAbFc12MainloopGenSpecialized,
)
from .cutedsl_megamoe.kernel_src.rubin.inference.mega.token_comm_gen_specialized import (
    GenphaseTokenComm,
    GenphaseTokenCommArgs,
)
from .cutedsl_megamoe.kernel_src.schedulers.base import SchedulerConsumer
from .cutedsl_megamoe.kernel_src.schedulers.fc12_mapping import BlockPhase
from .megamoe_die_aware import die_aware_scheduler_type, die_table_tag
from .megamoe_route_quant_fold import (
    RQ_FOLD_EXPERTS,
    RQ_FOLD_MAX_TOPK,
    RQ_SF_VEC,
    RQ_VEC,
    bulk_s2g,
    consume,
    ld_global_f32,
    ld_global_u8,
    ld_global_v4,
    load_route_inputs,
    quant_vector,
    route_core,
    route_loaded,
    route_ptx,
    sigmoid_rows,
    st_shared_b32,
    st_shared_u8,
)
from .megamoe_route_quant_fold import f32_bits as _f32_bits


@dsl_user_op
def _stg_b32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    """Plain 32-bit global store."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_global(*, loc=None, ip=None) -> None:
    """Order this thread's generic-proxy global writes before later async-proxy (TMA) reads of them."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.global;",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed_sys_v2_b64(address: Int64, *, loc=None, ip=None) -> Tuple[Int64, Int64]:
    """Two naturally aligned 64-bit words with one relaxed system-scope vector load (each element is its own
    single-copy-atomic access, as for ``ld_relaxed_sys_b64``)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64()] * 2),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.sys.global.v2.b64 {$0, $1}, [$2];",
        "=l,=l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(Int64(llvm.extractvalue(T.i64(), result, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _st_relaxed_sys_v2_b64(
    address: Int64, first: Int64, second: Int64, *, loc=None, ip=None
) -> None:
    """Two naturally aligned 64-bit words with one relaxed system-scope vector store (each element atomic)."""
    llvm.inline_asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int64(first).ir_value(loc=loc, ip=ip),
            Int64(second).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v2_b64(address: Int64, *, loc=None, ip=None) -> Tuple[Int64, Int64]:
    """Two 64-bit words with one plain 16-byte global load."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i64()] * 2),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.b64 {$0, $1}, [$2];",
        "=l,=l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(Int64(llvm.extractvalue(T.i64(), result, [i], loc=loc, ip=ip)) for i in range(2))


@dsl_user_op
def _st_global_v2_b64(address: Int64, first: Int64, second: Int64, *, loc=None, ip=None) -> None:
    """Two 64-bit words with one plain 16-byte global store."""
    llvm.inline_asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int64(first).ir_value(loc=loc, ip=ip),
            Int64(second).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b64 [$0], {$1, $2};",
        "l,l,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _red_add_relaxed_gpu_s32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    """GPU-scope relaxed reduction (no return value, no ordering)."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.add.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_acquire_sys_s32(address: Int64, *, loc=None, ip=None) -> Int32:
    """32-bit global load with system-scope acquire semantics."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.acquire.sys.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _match_any_b32(value: Int32, *, loc=None, ip=None) -> Int32:
    """The full warp's lanes whose ``value`` equals this lane's (``match.any.sync``)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(value).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


__all__ = [
    "EvictFirstWeightMainloop",
    "GenphaseLeverMixin",
    "LeverGenphaseTokenComm",
    "token_comm_variant",
]


class EvictFirstWeightMainloop(BlockScaledSwapAbFc12MainloopGenSpecialized):
    """The generation-phase FC1 / FC2 mainloop with L2 evict_first routed weight loads."""

    @cute.jit
    def run_tma_a(
        self,
        *,
        fc1_tma_a_tensor: cute.Tensor,
        fc1_tma_a_atom: cute.CopyAtom,
        fc1_tma_sfa_tensor: cute.Tensor,
        fc1_tma_sfa_atom: cute.CopyAtom,
        fc2_tma_a_tensor: cute.Tensor,
        fc2_tma_a_atom: cute.CopyAtom,
        fc2_tma_sfa_tensor: cute.Tensor,
        fc2_tma_sfa_atom: cute.CopyAtom,
        ab_pipeline: pipeline.PipelineAsync,
        ab_pipeline_state: pipeline.PipelineState,
        sched_consumer: SchedulerConsumer,
        kernel_extension: BlockScaledSwapAbFc12Extension,
        stamps: Optional[KernelStamps] = None,
    ) -> None:
        """Run the TMA-A warp that loads weights and their scale factors, each load marked L2 evict_first."""
        multicast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.use_2cta_instrs):
            multicast_mask = tma_multicast_mask(
                self.cluster_shape_mn,
                None,
                self.cta_coord_in_cluster,
                None,
                self.use_2cta_instrs,
                "a",
            )

        a_cta_layout = cute.make_layout(
            cute.slice_(self.cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        sfa_cta_layout = a_cta_layout
        thread_mma = self.tiled_mma.get_slice(self.mma_cta_index)

        # The two phases keep separate loop bodies rather than selecting atoms from
        # a shared one: `is_fc1` is a runtime predicate, so the atoms and the
        # per-phase tensor views cannot be chosen by a Python conditional.
        stamp_empty_wait = Int64(0)
        stamp_k_tiles = Int64(0)
        stamp_fc1_tiles = Int64(0)
        stamp_fc2_tiles = Int64(0)
        work_tile = sched_consumer.consume_work()
        while work_tile.is_valid_tile:
            is_fc1 = work_tile.phase == Int32(BlockPhase.Linear1)
            if cutlass.const_expr(stamps is not None):
                if is_fc1:
                    stamp_fc1_tiles = stamp_fc1_tiles + Int64(1)
                else:
                    stamp_fc2_tiles = stamp_fc2_tiles + Int64(1)
            if is_fc1:
                iket.range_push("tma_weight_fc1")
                k_tile_count = self.fc1_k_tile_count
                real_a, a_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "a", fc1_tma_a_tensor, work_tile
                )
                real_sfa, sfa_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "sfa", fc1_tma_sfa_tensor, work_tile
                )

                global_a = cute.local_tile(
                    real_a, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                global_sfa = cute.local_tile(
                    real_sfa, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                partitioned_global_a = thread_mma.partition_A(global_a)
                partitioned_global_sfa = thread_mma.partition_A(global_sfa)

                partitioned_smem_a, partitioned_global_a = cpasync.tma_partition(
                    fc1_tma_a_atom,
                    self.main_vmnk_coord[2],
                    a_cta_layout,
                    cute.group_modes(self.a_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_a, 0, 3),
                )
                partitioned_smem_sfa, partitioned_global_sfa = cpasync.tma_partition(
                    fc1_tma_sfa_atom,
                    self.main_vmnk_coord[2],
                    sfa_cta_layout,
                    cute.group_modes(self.sfa_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_sfa, 0, 3),
                )
                partitioned_smem_sfa = cute.filter_zeros(partitioned_smem_sfa)
                partitioned_global_sfa = cute.filter_zeros(partitioned_global_sfa)

                mma_tile_m = kernel_extension.local_tile_m(work_tile) // self.mma_cta_count
                global_a_slice = partitioned_global_a[(None, mma_tile_m, None, 0)]
                global_sfa_slice = partitioned_global_sfa[(None, mma_tile_m, None, 0)]

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    if cutlass.const_expr(stamps is not None):
                        stamp_t0 = read_clock64()
                    ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    if cutlass.const_expr(stamps is not None):
                        stamp_empty_wait = stamp_empty_wait + (read_clock64() - stamp_t0)
                        if stamp_k_tiles == Int64(0):
                            stamps.mark(GenphaseStampSlot.tma_a_first_issue_gt)
                        if stamp_k_tiles == Int64(self.num_weight_ab_stages):
                            stamps.mark(GenphaseStampSlot.tma_a_fill_gt)
                        stamp_k_tiles = stamp_k_tiles + Int64(1)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if k_tile_idx + 1 < k_tile_count:
                        empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    cute.copy(
                        fc1_tma_a_atom,
                        global_a_slice[(None, k_tile_idx)],
                        partitioned_smem_a[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=a_descriptor_ptr,
                        mcast_mask=multicast_mask,
                        cache_policy=cutlass.Int64(TmaCacheHintEvictFirst),
                    )
                    cute.copy(
                        fc1_tma_sfa_atom,
                        global_sfa_slice[(None, k_tile_idx)],
                        partitioned_smem_sfa[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=sfa_descriptor_ptr,
                        mcast_mask=multicast_mask,
                        cache_policy=cutlass.Int64(TmaCacheHintEvictFirst),
                    )
            else:
                iket.range_push("tma_weight_fc2")
                k_tile_count = self.fc2_k_tile_count
                real_a, a_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "a", fc2_tma_a_tensor, work_tile
                )
                real_sfa, sfa_descriptor_ptr = kernel_extension.get_gmem_tensor(
                    "sfa", fc2_tma_sfa_tensor, work_tile
                )

                global_a = cute.local_tile(
                    real_a, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                global_sfa = cute.local_tile(
                    real_sfa, cute.slice_(self.mma_tiler_mnk, (None, 0, None)), (None, None, None)
                )
                partitioned_global_a = thread_mma.partition_A(global_a)
                partitioned_global_sfa = thread_mma.partition_A(global_sfa)

                partitioned_smem_a, partitioned_global_a = cpasync.tma_partition(
                    fc2_tma_a_atom,
                    self.main_vmnk_coord[2],
                    a_cta_layout,
                    cute.group_modes(self.a_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_a, 0, 3),
                )
                partitioned_smem_sfa, partitioned_global_sfa = cpasync.tma_partition(
                    fc2_tma_sfa_atom,
                    self.main_vmnk_coord[2],
                    sfa_cta_layout,
                    cute.group_modes(self.sfa_smem_tensor, 0, 3),
                    cute.group_modes(partitioned_global_sfa, 0, 3),
                )
                partitioned_smem_sfa = cute.filter_zeros(partitioned_smem_sfa)
                partitioned_global_sfa = cute.filter_zeros(partitioned_global_sfa)

                mma_tile_m = kernel_extension.local_tile_m(work_tile) // self.mma_cta_count
                global_a_slice = partitioned_global_a[(None, mma_tile_m, None, 0)]
                global_sfa_slice = partitioned_global_sfa[(None, mma_tile_m, None, 0)]

                empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                for k_tile_idx in cutlass.range(k_tile_count, unroll=1):
                    if cutlass.const_expr(stamps is not None):
                        stamp_t0 = read_clock64()
                    ab_pipeline.producer_acquire(ab_pipeline_state, empty_status)
                    if cutlass.const_expr(stamps is not None):
                        stamp_empty_wait = stamp_empty_wait + (read_clock64() - stamp_t0)
                        if stamp_k_tiles == Int64(0):
                            stamps.mark(GenphaseStampSlot.tma_a_first_issue_gt)
                        if stamp_k_tiles == Int64(self.num_weight_ab_stages):
                            stamps.mark(GenphaseStampSlot.tma_a_fill_gt)
                        stamp_k_tiles = stamp_k_tiles + Int64(1)
                    tma_barrier = ab_pipeline.producer_get_barrier(ab_pipeline_state)
                    stage_index = ab_pipeline_state.index
                    ab_pipeline_state.advance()
                    if k_tile_idx + 1 < k_tile_count:
                        empty_status = ab_pipeline.producer_try_acquire(ab_pipeline_state)
                    cute.copy(
                        fc2_tma_a_atom,
                        global_a_slice[(None, k_tile_idx)],
                        partitioned_smem_a[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=a_descriptor_ptr,
                        mcast_mask=multicast_mask,
                        cache_policy=cutlass.Int64(TmaCacheHintEvictFirst),
                    )
                    cute.copy(
                        fc2_tma_sfa_atom,
                        global_sfa_slice[(None, k_tile_idx)],
                        partitioned_smem_sfa[(None, stage_index)],
                        tma_bar_ptr=tma_barrier,
                        tma_desc_ptr=sfa_descriptor_ptr,
                        mcast_mask=multicast_mask,
                        cache_policy=cutlass.Int64(TmaCacheHintEvictFirst),
                    )

            iket.range_pop()
            work_tile = sched_consumer.consume_work()

        if cutlass.const_expr(stamps is not None):
            stamps.mark(GenphaseStampSlot.tma_a_end_gt)
            stamps.store(GenphaseStampSlot.tma_a_empty_wait_cyc, stamp_empty_wait)
            stamps.store(GenphaseStampSlot.tma_a_k_tiles, stamp_k_tiles)
            stamps.store(GenphaseStampSlot.tma_a_fc1_tiles, stamp_fc1_tiles)
            stamps.store(GenphaseStampSlot.tma_a_fc2_tiles, stamp_fc2_tiles)
        ab_pipeline.producer_tail(ab_pipeline_state)


#: Ranks up to which the route-quant fold's pushers send every row to every peer instead of routing it.
RQ_FOLD_BROADCAST_MAX_WORLD = 4
#: Rows of the top-k plane one exchange warp routes at most for the route-quant fold to run.
RQ_FOLD_MAX_ROWS_PER_EXCHANGE_WARP = 2


def pusher_sf_decline_reason(
    token_comm: GenphaseTokenComm,
    *,
    fenceless_exchange: bool,
    sort_sf_scatter: bool,
    skip_refine: bool,
    sort_local_prefix: bool,
) -> Optional[str]:
    """Why ``token_comm`` with the given token-comm levers cannot run ``pusher_sf``, or None (it then refines)."""
    if fenceless_exchange:
        return "the fenceless exchange clears the top-k words the pushers would read"
    if skip_refine or sort_sf_scatter:
        return "another lever already writes the canonical scale factors"
    if not sort_local_prefix:
        return "the pushers derive the segment bases with the sorts' local-prefix routines"
    threads = token_comm.threads_per_cta
    if token_comm.world_size >= threads:
        return f"{token_comm.world_size} ranks (one waiting thread per source)"
    chunks_per_warp = ceil_div(
        token_comm.world_size * ceil_div(token_comm.routes_per_rank, 32), threads // 32
    )
    if chunks_per_warp > PUSHER_SF_MAX_CHUNKS_PER_WARP:
        return f"{chunks_per_warp} route chunks per warp (at most {PUSHER_SF_MAX_CHUNKS_PER_WARP})"
    table_bytes = (
        ceil_div(token_comm.routes_per_rank, threads)
        * (threads // 32)
        * token_comm.histogram_bucket_count
        * 4
    )
    if table_bytes > PUSHER_SF_MAX_RANK_TABLE_BYTES:
        return f"a {table_bytes} B sort rank table (at most {PUSHER_SF_MAX_RANK_TABLE_BYTES} B)"
    source_rows = token_comm.world_size * token_comm.max_tokens_per_rank
    if source_rows > 32767:
        return f"{source_rows} source rows (an Int16 list entry holds at most 32767)"
    owned = ceil_div(token_comm.experts_per_rank, token_comm.pusher_cta_count)
    list_bytes = owned * source_rows * min(token_comm.topk, token_comm.experts_per_rank) * 2
    if list_bytes > PUSHER_SF_MAX_LIST_BYTES:
        return f"a {list_bytes} B source-row list (at most {PUSHER_SF_MAX_LIST_BYTES} B)"
    if token_comm.refine_run_count > 32:
        return f"{token_comm.refine_run_count} 16-byte runs per scale-factor row (one lane each, at most 32)"
    return None


class LeverGenphaseTokenComm(GenphaseTokenComm):
    """The generation-phase token communication with the MegaMoE-local token-comm levers, chosen per subclass.

    ``token_comm_pdl`` launches it under PDL. ``batched_publish`` publishes each step's readiness once per GPU after one
    system fence: CTA 0 sends the top-k plane to every peer and bumps all their ready flags, and the pushers count
    their drains on a GPU-scope counter so that one of them publishes the payload flags for all of them.
    ``fenceless_exchange`` sends each route to each peer as one tagged word (see ``word_tag_shift``) and each exchange
    CTA's sort polls the words its peer sent, in place of the staged plane, the system fence and the ready flag.
    ``sort_local_prefix`` lets each sort CTA wait for every source's counts and derive its own segment bases (see
    ``_derive_source_bases``) instead of waiting for the helper's prefixes; the sort and helper share one SMEM lifetime,
    and the refine waits for the helper's prefixes itself (``_run_refine``).
    """

    token_comm_pdl: ClassVar[bool] = False
    batched_publish: ClassVar[bool] = False
    fenceless_exchange: ClassVar[bool] = False
    sort_local_prefix: ClassVar[bool] = False
    refine_local_tables: ClassVar[bool] = False
    #: ``comm_done_wait``: every CTA counts itself in ``comm_cta_done`` after its last access to a tail-reset
    #: counter; the main kernel's tail waits for ``grid_cta_count`` of them (see the lever list).
    signals_cta_done: ClassVar[bool] = True
    comm_cta_done_region: ClassVar[str] = "genphase.token_comm.comm_cta_done"
    refine_direct_store: ClassVar[bool] = False
    refine_static_claim: ClassVar[bool] = False
    sort_sf_scatter: ClassVar[bool] = False
    #: ``fenceless_sf`` (with ``sort_sf_scatter`` and ``fenceless_exchange``): the scale-factor rows travel as inverted
    #: words in ``sf_word_inbox`` and each sort copies its source's rows as their words land.
    fenceless_sf: ClassVar[bool] = False
    #: Whether a ``fenceless_sf`` launch may end with the epoch tail: the kernel refuses the epoch tail beside the
    #: fenceless scale-factor words otherwise.
    epoch_tail_with_fenceless_sf: ClassVar[bool] = True
    #: ``flpay`` (with ``fenceless_sf``): the activation rows travel as words in ``payload_word_inbox`` and the pusher
    #: CTAs decode them into the plain plane once their own pushes are out.
    flpay: ClassVar[bool] = False
    #: ``sf_words_early`` (with ``fenceless_sf``, without ``flpay``; set per instance): the scale-factor words go out
    #: before the activation rows (``sf_words_first``) and every pusher warp writes once right after them
    #: (``sf_words_flush``), so the words leave the SM at once.
    sf_words_first: ClassVar[bool] = False
    sf_words_flush: ClassVar[bool] = False
    #: ``last_publish`` (with ``batched_publish``): the pusher whose drain completes the drained count publishes the
    #: payload flags, instead of the first pusher spinning on the count.
    last_publish: ClassVar[bool] = False
    #: ``pusher_sf``: the sorts place each source's routes in route order within an expert, so the pushers can
    #: recompute every route's pool row from the top-k inbox and the count rows, and they write the canonical
    #: scale-factor rows in place of the refine.
    pusher_sf: ClassVar[bool] = False
    #: ``wfold``: the sorts' and the refine's count-row folds take one lane per source and one warp per bucket
    #: (``_fold_count_rows``) instead of one thread walking all W sources.
    wfold: ClassVar[bool] = False
    #: The main kernel builds the FC1 scale factors from the plain rows (``fc1_sfb_direct``): no refine.
    skip_refine: ClassVar[bool] = False
    #: ``route_quant_fold``: the exchange CTAs route the rows of their slice of the top-k plane and the pushers route
    #: and quantize the rows they push, in place of the route-quant seat's launch (``megamoe_route_quant_fold``).
    route_quant_fold: ClassVar[bool] = False
    #: The routed scaling factor the fold's routing weights carry.
    rq_scaling_factor: ClassVar[float] = 1.0
    #: ``norm_emit``: the launch's routing norm sent the words and the payload (see the lever list).
    norm_emit: ClassVar[bool] = False
    #: The fold's pushers send every row to every peer without routing it (receivers read only the rows routed to
    #: them, so the results are the same) up to ``RQ_FOLD_BROADCAST_MAX_WORLD`` ranks, where a token's experts reach
    #: most peers anyway and the routing would hold the pushes behind it.
    rq_broadcast_enabled: ClassVar[bool] = True

    @property
    def sf_preload(self) -> bool:
        """``sf_preload`` runs here: the sorts' scale-factor word copy."""
        return bool(_SF_PRELOAD and self.fenceless_sf and self.sort_sf_scatter)

    @property
    def derive_in_warp(self) -> bool:
        """``derive_warp`` runs here: the warp fold and a bucket count one warp covers."""
        return bool(_DERIVE_WARP and self.wfold and self.local_expert_bucket_count <= 32)

    @property
    def rq_push_broadcast(self) -> bool:
        return self.rq_broadcast_enabled and self.world_size <= RQ_FOLD_BROADCAST_MAX_WORLD

    sort_expert_data_base_region: ClassVar[str] = "genphase.token_comm.smem.sort_expert_data_base"
    sort_expert_sf_base_region: ClassVar[str] = "genphase.token_comm.smem.sort_expert_sf_base"
    sort_rank_table_region: ClassVar[str] = "genphase.token_comm.smem.sort_rank_table"
    sort_token_mask_region: ClassVar[str] = "genphase.token_comm.smem.sort_token_mask"
    pusher_sf_warp_counts_region: ClassVar[str] = "genphase.token_comm.smem.pusher_sf_warp_counts"
    pusher_sf_source_rows_region: ClassVar[str] = "genphase.token_comm.smem.pusher_sf_source_rows"
    pushers_drained_region: ClassVar[str] = "genphase.token_comm.pushers_drained"
    #: Route-quant fold: exchange CTAs whose top-k slice has landed on every peer; CTA 0 publishes for all of them.
    rq_slices_sent_region: ClassVar[str] = "genphase.token_comm.rq_slices_sent"

    # A tagged word is one aligned Int64: bits 0-15 a 16-bit payload, bits 16-31 the tag (``word_present_tag``, which
    # a cleared slot never carries), bits 32-63 a 32-bit payload (the score bits, or zero).
    word_payload_mask: ClassVar[int] = 0xFFFF
    word_tag_shift: ClassVar[int] = 16
    word_present_tag: ClassVar[int] = 1
    word_poll_sleep_cycles: ClassVar[int] = 64
    #: ``flpay``: every payload word travels XOR this mask. Zero data (the common word) then never travels as zero,
    #: and the one data word that does (16 E2M1 values alternating -6 and +6) takes the payload-counter fallback.
    payload_word_xor: ClassVar[int] = 0x7F7F7F7F7F7F7F7F
    #: ``flpay``: rows whose loads one receiver warp keeps in flight before it checks the first.
    payload_rows_in_flight: ClassVar[int] = 4
    #: ``flpay``: sleep between a receiver lane's reloads of a row that has not fully landed.
    payload_poll_sleep_cycles: ClassVar[int] = 64

    @property
    def payload_receiver_warps_per_cta(self) -> int:
        """Pusher warps that decode payload rows (``flpay``): all but warp 0, which publishes the pusher."""
        return self.threads_per_cta // 32 - 1

    @property
    def payload_decoded_target(self) -> int:
        """``payload_decoded`` once every receiver warp is done: each counts itself once, idle or not."""
        return self.pusher_cta_count * self.payload_receiver_warps_per_cta

    @property
    def payload_parts_per_source(self) -> int:
        """Receiver warps one source's rows are split over (``flpay``): part ``q`` takes the source's routed tokens
        ``q, q + Q, ...``; with fewer receiver warps than sources each warp walks several sources."""
        return max(1, self.payload_decoded_target // self.world_size)

    @property
    def refine_static_stride(self) -> int:
        """Refine groups in the grid: the helper's and every pusher's (``refine_static_claim``)."""
        return (self.pusher_cta_count + 1) * self.refine_participant_groups

    @property
    def route_rounds(self) -> int:
        """Routes one thread covers when a CTA walks a whole top-k plane."""
        return int(ceil_div(self.routes_per_rank, self.threads_per_cta))

    @property
    def pusher_sf_chunks_per_source(self) -> int:
        """32-route chunks of one source's top-k plane (``pusher_sf``)."""
        return int(ceil_div(self.routes_per_rank, 32))

    @property
    def pusher_sf_chunks(self) -> int:
        """Chunks of every source's plane, which each pusher CTA walks in pool order."""
        return self.world_size * self.pusher_sf_chunks_per_source

    @property
    def pusher_sf_chunks_per_warp(self) -> int:
        return int(ceil_div(self.pusher_sf_chunks, self.threads_per_cta // 32))

    @property
    def pusher_sf_owned_experts(self) -> int:
        """Local experts one pusher CTA owns (pusher ``p`` owns ``p, p + P, ...``)."""
        return int(ceil_div(self.experts_per_rank, self.pusher_cta_count))

    @property
    def pusher_sf_list_rows(self) -> int:
        """Most routed rows one expert can receive, on the sorts' bound: ``min(topk, experts_per_rank)`` routes
        per source token (a padded token row can name one expert in several slots)."""
        return self.world_size * self.max_tokens_per_rank * min(self.topk, self.experts_per_rank)

    @property
    def pusher_sf_rank_table_entries(self) -> int:
        """Entries of the sorts' stable-rank table: one count per (route round, warp, histogram bucket)."""
        return self.route_rounds * (self.threads_per_cta // 32) * self.histogram_bucket_count

    def pusher_sf_decline_reason(self) -> Optional[str]:
        """Why this component cannot run ``pusher_sf``, or None."""
        return pusher_sf_decline_reason(
            self,
            fenceless_exchange=self.fenceless_exchange,
            sort_sf_scatter=self.sort_sf_scatter,
            skip_refine=self.skip_refine,
            sort_local_prefix=self.sort_local_prefix,
        )

    @property
    def rq_rows_per_cta(self) -> int:
        """Rows of the top-k plane each exchange CTA routes and sends (route-quant fold): a whole number of
        16-byte bulk-copy granules."""
        rows = ceil_div(self.max_tokens_per_rank, self.world_size)
        granule = 4 // math.gcd(self.topk, 4)
        return int(ceil_div(rows, granule) * granule)

    @property
    def rq_pusher_parts(self) -> int:
        """Warps that share one row in the fold's pushers: the most that every row of the bucket still gets, each
        quantizing and pushing a whole number of 16-byte granules of both planes."""
        steps = self.hidden_size // (32 * RQ_VEC)
        parts = 1
        for candidate in range(1, steps + 1):
            if (
                steps % candidate == 0
                and (self.hidden_size // 2 // candidate) % 16 == 0
                and (self.hidden_size // RQ_SF_VEC // candidate) % 16 == 0
                and candidate * self.max_tokens_per_rank <= self.pusher_global_warp_count
            ):
                parts = candidate
        return parts

    def rq_fold_decline_reason(self) -> Optional[str]:
        """Why this component cannot run the route-quant fold, or None."""
        if self.fenceless_exchange:
            return "the fenceless exchange sends tagged words, not slices"
        if not self.batched_publish:
            return "the fold publishes its slices through the batched publish"
        if self.expert_count != RQ_FOLD_EXPERTS:
            return f"{self.expert_count} experts (the fold routes {RQ_FOLD_EXPERTS})"
        if not 1 <= self.topk <= RQ_FOLD_MAX_TOPK or self.world_size > RQ_FOLD_MAX_WORLD:
            return f"top-{self.topk} over {self.world_size} ranks"
        if self.topk_index_dtype is not cutlass.Int32:
            return "the top-k ids are not Int32"
        if self.hidden_size % (32 * RQ_VEC) != 0:
            return f"hidden {self.hidden_size} is not a whole number of warp vectors"
        if (
            self.plain_activation_row_elements != self.hidden_size
            or self.plain_activation_sf_row_elements != self.hidden_size // RQ_SF_VEC
        ):
            return "the plain rows are padded"
        if (self.max_tokens_per_rank * self.topk) % 4 != 0:
            return "the top-k plane is not a whole number of 16-byte granules"
        if self.rq_rows_per_cta > RQ_FOLD_MAX_ROWS_PER_EXCHANGE_WARP * (self.threads_per_cta // 32):
            return f"{self.rq_rows_per_cta} rows an exchange CTA (the fold routes up to two a warp)"
        return None

    def _register_local_regions(self, workspace: DeviceWorkspace) -> None:
        if self.fenceless_exchange and self.invalid_expert_marker > self.word_payload_mask:
            raise ValueError(
                f"The tagged exchange carries expert indices below {self.word_payload_mask + 1}."
            )
        super()._register_local_regions(workspace)
        if self.cta_done_wait:
            # Token-communication CTAs past their last access to a tail-reset counter (``comm_done_wait``).
            workspace.register(
                self.comm_cta_done_region,
                cutlass.Int32,
                (1,),
                buffer_space="local",
                reset="tail_reset",
            )
        if self.batched_publish:
            # Pushers that have drained their payload; the publishing pusher waits for all of them.
            workspace.register(
                self.pushers_drained_region,
                cutlass.Int32,
                (1,),
                buffer_space="local",
                reset="tail_reset",
            )
            # Registered with the batched publish whether or not the fold runs, so that both forms share one local
            # workspace layout.
            workspace.register(
                self.rq_slices_sent_region,
                cutlass.Int32,
                (1,),
                buffer_space="local",
                reset="tail_reset",
            )

    @cute.jit
    def launch(
        self,
        args: GenphaseTokenCommArgs,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        device_workspace: DeviceWorkspace,
        stream: cuda.CUstream,
    ) -> None:
        """Launch the communication kernel ahead of the dependent main kernel."""
        if cutlass.const_expr(self.apply_topk_at_fc1 and args.topk_scores is None):
            raise ValueError("apply_topk_at_fc1 requires topk_scores.")
        if cutlass.const_expr(args.topk_indices.element_type is not self.topk_index_dtype):
            raise TypeError(
                f"topk_indices must be the declared {self.topk_index_dtype}, got {args.topk_indices.element_type}."
            )
        if cutlass.const_expr(args.activation.element_type is not self.activation_dtype):
            raise TypeError(
                f"activation must be {self.activation_dtype}, got {args.activation.element_type}."
            )
        if cutlass.const_expr(args.activation_sf.element_type is not self.activation_sf_dtype):
            raise TypeError(
                f"activation_sf must be {self.activation_sf_dtype}, got {args.activation_sf.element_type}."
            )
        # Row addressing uses each plane's own layout, so the padded stride is a
        # requirement rather than something this component can paper over: a whole
        # padded row is bulk-copied, and a tighter caller stride would be read past
        # its last row. `from_dlpack` unpacks sub-byte tensors, so both strides are
        # already in logical elements and comparable.
        for plane_name, plane, row_elements in (
            ("activation", args.activation, self.plain_activation_row_elements),
            ("activation_sf", args.activation_sf, self.plain_activation_sf_row_elements),
        ):
            if cutlass.const_expr(isinstance(plane.stride[0], int)):
                if cutlass.const_expr(plane.stride[0] != row_elements):
                    raise ValueError(
                        f"{plane_name} needs the padded row stride {row_elements}, got {plane.stride[0]}."
                    )

        if cutlass.const_expr(self.route_quant_fold):
            if cutlass.const_expr(args.rq_router_logits is None or args.rq_topk_weights is None):
                raise ValueError("route_quant_fold needs the rq_* inputs and the top-k weights.")
        if cutlass.const_expr(self.slot_map_experts > 0 and args.slot_map is None):
            raise ValueError("slot_map_experts needs the slot map.")
        self._kernel(
            args.topk_indices,
            args.topk_scores,
            args.activation,
            args.activation_sf,
            local_rank,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host.make_device_object(),
            device_workspace,
            args.rq_router_logits,
            args.rq_bias,
            args.rq_hidden_states,
            args.rq_global_scale,
            args.rq_pad_mask,
            args.rq_num_tokens,
            args.rq_topk_weights,
            args.slot_map,
        ).launch(
            grid=[self.launch_cluster_width, 1, self.launch_cluster_count],
            cluster=(self.launch_cluster_width, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.token_comm_pdl,
        )

    @cute.kernel
    def _kernel(
        self,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        local_rank: Int32,
        local_workspace: cute.Pointer,
        shared_workspace: cute.Pointer,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        device_workspace: DeviceWorkspace,
        rq_router_logits: Optional[cute.Pointer] = None,
        rq_bias: Optional[cute.Pointer] = None,
        rq_hidden_states: Optional[cute.Pointer] = None,
        rq_global_scale: Optional[cute.Pointer] = None,
        rq_pad_mask: Optional[cute.Pointer] = None,
        rq_num_tokens: Optional[Int32] = None,
        rq_topk_weights: Optional[cute.Tensor] = None,
        slot_map: Optional[cute.Pointer] = None,
    ) -> None:
        """Dispatch CTA roles.

        The dependent main kernel is released before anything else so its weight
        streaming overlaps the whole payload transfer.

        Every role takes the launch context explicitly rather than through
        instance attributes: the component is shared by all CTAs, and stashing
        per-CTA values on it makes the data flow invisible at the call site.
        """
        cute.arch.griddepcontrol_launch_dependents()

        cta_idx_in_cluster, _, cluster_idx = cute.arch.block_idx()
        linear_cta_idx = cluster_idx * Int32(self.launch_cluster_width) + cta_idx_in_cluster

        # Cluster padding: these CTAs hold no role and are counted by no readiness
        # target, so they leave before allocating anything rather than falling
        # through the whole body. The predicate is CTA-uniform and no barrier here
        # is cluster-scoped, so the cluster peer is unaffected; the dependent grid
        # was released above.
        if linear_cta_idx >= Int32(self.grid_cta_count):
            exit()

        thread_idx, _, _ = cute.arch.thread_idx()

        storage = cutlass.utils.SmemAllocator().allocate(self._smem_workspace.storage_class())
        smem_base = storage.buffer.data_ptr()

        device_workspace.assign_device_members(local_workspace, shared_workspace)
        if cutlass.const_expr(self.norm_emit):
            # The sorts read only the words, which are their own flags; the other roles wait for the norm.
            if linear_cta_idx >= Int32(self.world_size):
                cute.arch.griddepcontrol_wait()
        elif cutlass.const_expr(self.token_comm_pdl):
            # Under PDL this grid can start before the launch that produced the routing and the activation
            # completes; every role below reads them.
            cute.arch.griddepcontrol_wait()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.entry_gt)

        if linear_cta_idx < Int32(self.world_size):
            if cutlass.const_expr(self.norm_emit):
                # The norm sent this rank's words to every peer: place what peer `linear_cta_idx` sent.
                self._run_sort(
                    device_workspace,
                    local_rank,
                    smem_base,
                    linear_cta_idx,
                    thread_idx,
                    Int32(self.word_present_tag),
                )
            elif cutlass.const_expr(self.route_quant_fold):
                # This CTA routes its slice of the plane and sends it to every peer, then counting-sorts what peer
                # `linear_cta_idx` sent.
                self._run_fold_exchange(
                    device_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    topk_indices,
                    rq_topk_weights,
                    rq_router_logits,
                    rq_bias,
                    rq_pad_mask,
                    rq_num_tokens,
                    smem_base,
                    linear_cta_idx,
                    thread_idx,
                    slot_map,
                )
                self._run_sort(device_workspace, local_rank, smem_base, linear_cta_idx, thread_idx)
            elif cutlass.const_expr(self.fenceless_exchange):
                # Dual identity: this CTA sends tagged words to peer `linear_cta_idx` and then
                # places the words that same peer sent here.
                self._run_tagged_exchange_and_sort(
                    device_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    topk_indices,
                    topk_scores,
                    smem_base,
                    linear_cta_idx,
                    thread_idx,
                    slot_map,
                )
            else:
                if cutlass.const_expr(self.batched_publish):
                    # CTA 0 sends the plane to every peer and publishes every ready flag
                    # once; each CTA then counting-sorts what peer `linear_cta_idx` sent.
                    if linear_cta_idx == Int32(0):
                        self._run_exchange_to_all_peers(
                            device_workspace,
                            peer_rank_ptr_mapper,
                            local_rank,
                            topk_indices,
                            topk_scores,
                            smem_base,
                            thread_idx,
                            slot_map,
                        )
                else:
                    # Dual identity: this CTA sends to peer `linear_cta_idx` and then
                    # counting-sorts what that same peer sent back.
                    self._run_exchange(
                        device_workspace,
                        peer_rank_ptr_mapper,
                        local_rank,
                        topk_indices,
                        topk_scores,
                        smem_base,
                        linear_cta_idx,
                        thread_idx,
                        slot_map,
                    )
                self._run_sort(device_workspace, local_rank, smem_base, linear_cta_idx, thread_idx)
            self._signal_cta_done(device_workspace, thread_idx)
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.exit_gt)
            exit()
        elif linear_cta_idx == Int32(self.helper_cta_index):
            self._run_helper(device_workspace, local_rank, smem_base, thread_idx)
        elif cutlass.const_expr(self.norm_emit):
            # The norm pushed this rank's payload to every peer that wants it; the first pusher publishes it.
            if linear_cta_idx == Int32(self.pusher_cta_begin):
                self._publish_norm_emit(device_workspace, peer_rank_ptr_mapper, thread_idx)
        elif cutlass.const_expr(self.route_quant_fold):
            self._run_fold_pusher(
                device_workspace,
                peer_rank_ptr_mapper,
                local_rank,
                activation,
                activation_sf,
                rq_router_logits,
                rq_bias,
                rq_hidden_states,
                rq_global_scale,
                rq_pad_mask,
                rq_num_tokens,
                smem_base,
                linear_cta_idx - Int32(self.pusher_cta_begin),
                thread_idx,
                slot_map,
            )
        else:
            self._run_pusher(
                device_workspace,
                peer_rank_ptr_mapper,
                local_rank,
                topk_indices,
                activation,
                activation_sf,
                smem_base,
                linear_cta_idx - Int32(self.pusher_cta_begin),
                thread_idx,
                slot_map,
            )

        if cutlass.const_expr(self.skip_refine):
            # The main kernel builds the FC1 scale factors from the plain rows itself: nothing is left to refine.
            pass
        else:
            if cutlass.const_expr(self.sort_sf_scatter):
                # The sorts already wrote every routed row's canonical scale factors: nothing is left to refine.
                pass
            else:
                if cutlass.const_expr(self.pusher_sf):
                    # The pushers write the canonical scale factors; the helper has nothing left to do.
                    if linear_cta_idx != Int32(self.helper_cta_index):
                        self._run_pusher_sf(
                            device_workspace,
                            local_rank,
                            smem_base,
                            linear_cta_idx - Int32(self.pusher_cta_begin),
                            thread_idx,
                        )
                else:
                    self._run_refine(device_workspace, smem_base, thread_idx)
        self._signal_cta_done(device_workspace, thread_idx)
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exit_gt)

        device_workspace.remove_device_members()

    @cute.jit
    def _signal_cta_done(self, device_workspace: DeviceWorkspace, thread_idx: Int32) -> None:
        """``comm_done_wait``: count this CTA in ``comm_cta_done`` once every thread is past its last access to a
        tail-reset counter (the CTA barrier orders them before the release)."""
        if cutlass.const_expr(self.cta_done_wait):
            cute.arch.sync_threads()
            if thread_idx == Int32(0):
                red_add_release_gpu_s32(device_workspace.ptr(self.comm_cta_done_region), Int32(1))

    @property
    def cta_done_wait(self) -> bool:
        """``comm_done_wait`` runs: its switch and the batched publish, whose forms never share a local workspace
        with the plain one (the counter needs its own tail-reset slot)."""
        return bool(self.signals_cta_done and self.batched_publish)

    @cute.jit
    def _run_exchange_to_all_peers(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        smem_base: cute.Pointer,
        thread_idx: Int32,
        slot_map: Optional[cute.Pointer] = None,
    ) -> None:
        """Send this rank's top-k plane to every peer, then publish all their ready flags at once.

        Thread ``t`` copies the staged plane to peer ``t`` and drains its own copy. One system fence by thread 0,
        between two CTA barriers, then orders every copy before the flag bumps, which thread ``t`` makes to peer ``t``
        as relaxed reductions: the publication pattern of ``_publish_payload_flags``. While the payload is on the
        wire, a fence followed by relaxed reductions reaches the peers sooner than one asynchronous release per copy.
        """
        iket.range_push("exchange")
        index_stage = self._smem_workspace.tensor(self.exchange_topk_stage_region, smem_base)
        load_mbarrier = self._smem_workspace.ptr(self.exchange_mbarrier_region, smem_base)

        index_plane_bytes = self.routes_per_rank * int(self.topk_index_dtype.width) // 8
        score_plane_bytes = self.routes_per_rank * 4
        staged_bytes = index_plane_bytes
        if cutlass.const_expr(self.apply_topk_at_fc1):
            staged_bytes = index_plane_bytes + score_plane_bytes

        if thread_idx == Int32(0):
            cute.arch.mbarrier_init(load_mbarrier, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if thread_idx == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(load_mbarrier, Int32(staged_bytes))
            tma_load_1d(
                index_stage.iterator, topk_indices.iterator, load_mbarrier, Int32(index_plane_bytes)
            )
            if cutlass.const_expr(self.apply_topk_at_fc1):
                score_stage = self._smem_workspace.tensor(
                    self.exchange_score_stage_region, smem_base
                )
                tma_load_1d(
                    score_stage.iterator,
                    topk_scores.iterator,
                    load_mbarrier,
                    Int32(score_plane_bytes),
                )
        cute.arch.mbarrier_wait(load_mbarrier, 0)
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exchange_staged_gt)

        self._canonicalize_wire_indices(index_stage, thread_idx, local_rank, slot_map)
        # Every thread rewrote its own share of the staged plane; the copies read all of it.
        cute.arch.sync_threads()

        index_inbox = device_workspace.tensor(self.topk_index_inbox_region)
        own_index_slab = index_inbox[local_rank, None, None]
        wire_indices = self._wire_index_view(index_stage)
        # Thread t serves peer t; the modulo only keeps the other threads' unused offset in range.
        peer_offset = peer_rank_ptr_mapper.map(
            Int64(0), thread_idx % Int32(self.world_size), Int64(0)
        )

        if thread_idx < Int32(self.world_size):
            cp_async_bulk_s2g(
                cute.make_ptr(
                    cutlass.Int32,
                    own_index_slab.iterator.toint() + peer_offset,
                    AddressSpace.gmem,
                    assumed_align=16,
                ),
                wire_indices.iterator,
                Int32(self.topk_slab_elements * 4),
            )
            if cutlass.const_expr(self.apply_topk_at_fc1):
                score_inbox = device_workspace.tensor(self.topk_score_inbox_region)
                own_score_slab = score_inbox[local_rank, None, None]
                cp_async_bulk_s2g(
                    cute.make_ptr(
                        cutlass.Float32,
                        own_score_slab.iterator.toint() + peer_offset,
                        AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    self._smem_workspace.tensor(
                        self.exchange_score_stage_region, smem_base
                    ).iterator,
                    Int32(self.topk_slab_elements * 4),
                )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exchange_copied_gt)
        if thread_idx == Int32(0):
            cute.arch.fence_acq_rel_sys()
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exchange_fenced_gt)
        if thread_idx < Int32(self.world_size):
            # Each destination's `topk_ready[source]` slot still has exactly one producer.
            own_ready_slot = device_workspace.ptr(self.topk_ready_region) + local_rank
            red_add_relaxed_sys_s32(own_ready_slot.toint() + peer_offset, Int32(1))
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exchange_sent_gt)
        iket.range_pop()

    @cute.jit
    def _run_fold_exchange(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        topk_weights: cute.Tensor,
        router_logits: cute.Pointer,
        bias: cute.Pointer,
        pad_mask: cute.Pointer,
        num_tokens: Int32,
        smem_base: cute.Pointer,
        exchange_cta: Int32,
        thread_idx: Int32,
        slot_map: Optional[cute.Pointer] = None,
    ) -> None:
        """Route rows ``[c R, (c + 1) R)`` of the top-k plane (one warp per row) and send that slice to every peer.

        The rows at and past ``num_tokens`` (and pad rows) take ids -1 and weights 0, as the route-quant seat stages
        them. Each row's ids and weights also land in ``topk_indices`` / ``topk_weights`` (the stage the backend
        returns); the wire carries the ids in the plane's Int32 wire form. CTA 0 flags every peer once all slices
        landed, after one system fence, as the batched publish does for the whole plane.
        """
        iket.range_push("fold.exchange")
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        lane_idx = thread_idx % Int32(32)
        warp_count = self.threads_per_cta // 32
        rows = self.rq_rows_per_cta
        row_rounds = ceil_div(rows, warp_count)
        route_asm = route_ptx(self.topk, self.rq_scaling_factor, rows=row_rounds)
        index_stage = self._smem_workspace.tensor(self.exchange_topk_stage_region, smem_base)
        index_base = Int32(index_stage.iterator.toint())
        score_base = Int32(0)
        if cutlass.const_expr(self.apply_topk_at_fc1):
            score_base = Int32(
                self._smem_workspace.tensor(
                    self.exchange_score_stage_region, smem_base
                ).iterator.toint()
            )
        row_begin = exchange_cta * Int32(rows)
        logits_base = router_logits.toint()
        # Every round's loads go out before any routing (a live row's own address, else row 0's), and the rounds'
        # routing runs as one interleaved block; a row past the live rows keeps ids -1 and weights 0.
        loaded = []
        for row_round in cutlass.range_constexpr(row_rounds):
            row = row_begin + warp_idx + Int32(row_round * warp_count)
            source_row = Int32(0)
            if row < num_tokens:
                source_row = row
            pad = ld_global_u8(pad_mask.toint() + Int64(source_row))
            logits, biases = load_route_inputs(
                logits_base + Int64(source_row) * Int64(RQ_FOLD_EXPERTS * 4), bias.toint(), lane_idx
            )
            loaded.append((pad, logits, biases))
        score_bias, sigmoids, pads = sigmoid_rows(loaded)
        if cutlass.const_expr(self.stamp_slots > 0):
            # Stamped builds time the routing inputs (loaded and through the sigmoid) and the reductions apart.
            consume([v for row_s in sigmoids for v in row_s])
            if warp_idx == Int32(0):
                self._stamp(device_workspace, GenphaseCommStampSlot.refine_prefix_seen_gt)
        experts, weights = route_core(route_asm, score_bias, sigmoids, lane_idx, pads)
        if cutlass.const_expr(self.stamp_slots > 0):
            if warp_idx == Int32(0):
                self._stamp(device_workspace, GenphaseCommStampSlot.refine_metadata_seen_gt)
        for row_round in cutlass.range_constexpr(row_rounds):
            local_row = warp_idx + Int32(row_round * warp_count)
            row = row_begin + local_row
            in_slice = (local_row < Int32(rows)) & (row < Int32(self.max_tokens_per_rank))
            if in_slice:
                expert = Int32(-1)
                weight = cutlass.Float32(0.0)
                if row < num_tokens:
                    expert = experts[row_round]
                    weight = weights[row_round]
                if lane_idx < Int32(self.topk):
                    wire = Int32(self.invalid_expert_marker)
                    if cutlass.Uint32(expert) < cutlass.Uint32(self.caller_expert_count):
                        wire = self._slot_of(expert, row, local_rank, slot_map)
                    cell = row * Int32(self.topk) + lane_idx
                    st_shared_b32(index_base + cell * Int32(4), wire)
                    if cutlass.const_expr(self.apply_topk_at_fc1):
                        st_shared_b32(score_base + cell * Int32(4), _f32_bits(weight))
                    topk_indices[row, lane_idx] = expert
                    topk_weights[row, lane_idx] = weight
        fence_proxy_async_shared_cta()
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exchange_staged_gt)

        live_rows = Int32(self.max_tokens_per_rank) - row_begin
        if live_rows > Int32(rows):
            live_rows = Int32(rows)
        offset_bytes = row_begin * Int32(self.topk * 4)
        index_inbox = device_workspace.tensor(self.topk_index_inbox_region)
        own_index_slab = index_inbox[local_rank, None, None]
        peer_offset = peer_rank_ptr_mapper.map(
            Int64(0), thread_idx % Int32(self.world_size), Int64(0)
        )
        if thread_idx < Int32(self.world_size):
            if live_rows > Int32(0):
                num_bytes = live_rows * Int32(self.topk * 4)
                bulk_s2g(
                    own_index_slab.iterator.toint() + peer_offset + Int64(offset_bytes),
                    index_base + offset_bytes,
                    num_bytes,
                )
                if cutlass.const_expr(self.apply_topk_at_fc1):
                    own_score_slab = device_workspace.tensor(self.topk_score_inbox_region)[
                        local_rank, None, None
                    ]
                    bulk_s2g(
                        own_score_slab.iterator.toint() + peer_offset + Int64(offset_bytes),
                        score_base + offset_bytes,
                        num_bytes,
                    )
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exchange_copied_gt)
        # One system fence per GPU, as the batched publish: every other exchange CTA counts its landed slice on a
        # GPU-scope counter, and CTA 0 acquires all of them, fences once and flags every peer.
        sent = device_workspace.ptr(self.rq_slices_sent_region)
        if exchange_cta != Int32(0):
            if thread_idx == Int32(0):
                red_add_release_gpu_s32(sent, Int32(1))
        else:
            if thread_idx == Int32(0):
                spin_wait(sent, lambda value: value == Int32(self.world_size - 1), scope="gpu")
                cute.arch.fence_acq_rel_sys()
            cute.arch.sync_threads()
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.exchange_fenced_gt)
            if thread_idx < Int32(self.world_size):
                own_ready_slot = device_workspace.ptr(self.topk_ready_region) + local_rank
                red_add_relaxed_sys_s32(own_ready_slot.toint() + peer_offset, Int32(1))
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.exchange_sent_gt)
        iket.range_pop()

    @cute.jit
    def _run_fold_pusher(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        router_logits: cute.Pointer,
        bias: cute.Pointer,
        hidden_states: cute.Pointer,
        global_scale: cute.Pointer,
        pad_mask: cute.Pointer,
        num_tokens: Int32,
        smem_base: cute.Pointer,
        pusher_idx: Int32,
        thread_idx: Int32,
        slot_map: Optional[cute.Pointer] = None,
    ) -> None:
        """Route and quantize this warp's rows, then push each to the peers it routes to and to the local stage.

        ``rq_pusher_parts`` warps share a row, each owning a contiguous part of it (job j: row j // parts, part
        j % parts). A warp routes its row (the exchange CTAs' code on the same inputs, so the same experts),
        quantizes its part into its staging slot (E2M1 words and E4M3 scale bytes), and bulk-copies that part of both
        planes to every destination peer and to ``activation`` / ``activation_sf``. Rows at and past
        ``num_tokens`` are neither quantized nor pushed; pad rows are quantized and go to no peer, as with the seat.
        """
        iket.range_push("fold.pusher")
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        lane_idx = thread_idx % Int32(32)
        global_warp_idx = pusher_idx * Int32(self.pusher_warp_count) + warp_idx
        depth = self.pusher_pipeline_depth
        route_asm = route_ptx(self.topk, self.rq_scaling_factor)
        sf_stage = self._smem_workspace.tensor(self.pusher_sf_stage_region, smem_base)
        data_stage = self._smem_workspace.tensor(self.pusher_data_stage_region, smem_base)
        data_bytes = self.hidden_size // 2
        sf_bytes = self.hidden_size // RQ_SF_VEC
        scale = ld_global_f32(global_scale.toint())
        plain_data = self.plain_activation_tensor(device_workspace)
        plain_sf = self.plain_activation_sf_tensor(device_workspace)

        parts = self.rq_pusher_parts
        part_steps = self.hidden_size // (32 * RQ_VEC) // parts
        part_data_bytes = data_bytes // parts
        part_sf_bytes = sf_bytes // parts
        for job_round in cutlass.range_constexpr(
            ceil_div(self.max_tokens_per_rank * parts, self.pusher_global_warp_count)
        ):
            job = global_warp_idx + Int32(job_round * self.pusher_global_warp_count)
            token = job // Int32(parts)
            part = job % Int32(parts)
            slot = job_round % depth
            # The row's loads (routing inputs and this part's BF16 vectors) all go out before any is used; a job
            # past the live rows loads row 0 and does nothing with it.
            source_row = Int32(0)
            if token < num_tokens:
                source_row = token
            pad = ld_global_u8(pad_mask.toint() + Int64(source_row))
            logits, biases = load_route_inputs(
                router_logits.toint() + Int64(source_row) * Int64(RQ_FOLD_EXPERTS * 4),
                bias.toint(),
                lane_idx,
            )
            row = hidden_states.toint() + Int64(source_row) * Int64(self.hidden_size * 2)
            first_vector = part * Int32(part_steps * 32)
            vectors = []
            for step in cutlass.range_constexpr(part_steps):
                vectors.append(
                    ld_global_v4(
                        row + Int64(first_vector + Int32(step * 32) + lane_idx) * Int64(16)
                    )
                )
            if token < num_tokens:
                mask = cutlass.Uint32((1 << self.world_size) - 1)
                if cutlass.const_expr(not self.rq_push_broadcast):
                    expert, _ = route_loaded(route_asm, logits, biases, lane_idx, pad)
                    bit = cutlass.Uint32(0)
                    owned = (lane_idx < Int32(self.topk)) & (
                        cutlass.Uint32(expert) < cutlass.Uint32(self.caller_expert_count)
                    )
                    if owned:
                        bit = cutlass.Uint32(1) << (
                            cutlass.Uint32(self._slot_of(expert, token, local_rank, slot_map))
                            // cutlass.Uint32(self.experts_per_rank)
                        )
                    mask = cutlass.Uint32(cute.arch.warp_redux_sync(bit, "or"))
                if job_round == 0:
                    if warp_idx == Int32(0):
                        self._stamp(device_workspace, GenphaseCommStampSlot.pusher_classified_gt)

                data_base = Int32(data_stage[warp_idx, slot, None].iterator.toint())
                sf_base = Int32(sf_stage[warp_idx, slot, None].iterator.toint())
                for step in cutlass.range_constexpr(part_steps):
                    vector = Int32(step * 32) + lane_idx
                    word, sf_byte = quant_vector(vectors[step], scale)
                    st_shared_b32(data_base + vector * Int32(4), word)
                    if lane_idx % Int32(2) == Int32(0):
                        st_shared_u8(sf_base + vector // Int32(2), sf_byte)
                fence_proxy_async_shared_cta()
                cute.arch.sync_warp()
                if job_round == 0:
                    if warp_idx == Int32(0):
                        self._stamp(device_workspace, GenphaseCommStampSlot.pusher_sf_pass_gt)

                data_offset = Int64(part * Int32(part_data_bytes))
                sf_offset = Int64(part * Int32(part_sf_bytes))
                # Lane d sends to peer d, lane world_size to the local stage: the copies issue in parallel.
                if lane_idx < Int32(self.world_size):
                    if (mask >> cutlass.Uint32(lane_idx)) & cutlass.Uint32(1) != cutlass.Uint32(0):
                        peer_offset = peer_rank_ptr_mapper.map(Int64(0), lane_idx, Int64(0))
                        bulk_s2g(
                            plain_sf[local_rank, token, None].iterator.toint()
                            + peer_offset
                            + sf_offset,
                            sf_base,
                            Int32(part_sf_bytes),
                        )
                        bulk_s2g(
                            plain_data[local_rank, token, None].iterator.toint()
                            + peer_offset
                            + data_offset,
                            data_base,
                            Int32(part_data_bytes),
                        )
                # Below 32 ranks a spare lane writes the local stage; at 32 the local rank's lane does after its push.
                if cutlass.const_expr(self.world_size < 32):
                    stage_lane = Int32(self.world_size)
                else:
                    stage_lane = local_rank
                if lane_idx == stage_lane:
                    bulk_s2g(
                        activation_sf[token, None].iterator.toint() + sf_offset,
                        sf_base,
                        Int32(part_sf_bytes),
                    )
                    bulk_s2g(
                        activation[token, None].iterator.toint() + data_offset,
                        data_base,
                        Int32(part_data_bytes),
                    )
                cute.arch.cp_async_bulk_commit_group()
            cute.arch.sync_warp()
            cute.arch.cp_async_bulk_wait_group(depth - 1, read=True)
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.pusher_data_pass_gt)
        iket.range_pop()

        iket.range_push("pusher.publish")
        self._publish_payload_flags(device_workspace, peer_rank_ptr_mapper, thread_idx)
        iket.range_pop()

    @cute.jit
    def _run_pusher(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        activation: cute.Tensor,
        activation_sf: cute.Tensor,
        smem_base: cute.Pointer,
        pusher_idx: Int32,
        thread_idx: Int32,
        slot_map: Optional[cute.Pointer] = None,
    ) -> None:
        """Push this rank's tokens to every peer that routed to them.

        Both planes go out before either flag does. Publishing the scale factors
        early -- so that a peer's rewrite could start while the activation was
        still on the wire -- cost a full ``cp_async_bulk_wait_group(0)`` and a
        block-wide barrier between the two passes, which held the activation pass
        behind the last scale-factor store. With a single publication point the
        pass order no longer reaches the consumer and the staging pipeline runs
        straight through.
        """
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        lane_idx = thread_idx % Int32(32)
        mbarriers = self._smem_workspace.ptr(self.pusher_mbarrier_region, smem_base)
        # CTA-major (``pusher_stripe``): consecutive tokens on consecutive pusher CTAs, so a decode launch's few tokens
        # leave from as many SMs as there are tokens. Only which warp pushes a token depends on it.
        global_warp_idx = warp_idx * Int32(self.pusher_cta_count) + pusher_idx
        sf_stage = self._smem_workspace.tensor(self.pusher_sf_stage_region, smem_base)
        data_stage = self._smem_workspace.tensor(self.pusher_data_stage_region, smem_base)

        # Initialized once for both passes. The barriers used to be reset on entry
        # to each pass because the phase was a compile-time function of the round
        # index, which is only true of a pass that starts from a known phase; the
        # state below carries the real phase across both instead.
        if thread_idx < Int32(self.pusher_warp_count * self.pusher_pipeline_depth):
            cute.arch.mbarrier_init(mbarriers + thread_idx, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        iket.range_push("pusher.classify")
        destination_masks = self._classify_tokens(
            topk_indices, global_warp_idx, lane_idx, local_rank, slot_map
        )
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.pusher_classified_gt)
        iket.range_pop()
        stage_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.pusher_pipeline_depth
        )

        if cutlass.const_expr(self.fenceless_sf and self.sf_words_first):
            # ``sf_words_early``: the words first, sent on by one write per warp, so the sorts' copies start while
            # the activation rows are on the wire; the payload publication below still covers both.
            iket.range_push("pusher.sf_words")
            self._push_sf_words(
                device_workspace,
                peer_rank_ptr_mapper,
                local_rank,
                destination_masks,
                activation_sf,
                global_warp_idx,
                lane_idx,
            )
            if lane_idx == Int32(0):
                _red_add_relaxed_gpu_s32(
                    Int64(device_workspace.ptr(self.payload_pushed_region).toint()), Int32(1)
                )
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.pusher_sf_pass_gt)
            iket.range_pop()

            iket.range_push("pusher.data")
            stage_state = self._push_one_plane(
                peer_rank_ptr_mapper,
                local_rank,
                destination_masks,
                stage_state,
                activation,
                self.plain_activation_tensor(device_workspace),
                data_stage,
                mbarriers,
                self.plain_activation_row_elements * int(self.activation_dtype.width) // 8,
                global_warp_idx,
                warp_idx,
                lane_idx,
            )
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.pusher_data_pass_gt)
            iket.range_pop()
        elif cutlass.const_expr(self.fenceless_sf):
            # The scale-factor words are not on the consumer's path: the sorts copy them long before the payload
            # publication the main kernel waits for, so the activation rows go out first.
            iket.range_push("pusher.data")
            if cutlass.const_expr(self.flpay):
                self._push_payload_words(
                    device_workspace,
                    peer_rank_ptr_mapper,
                    local_rank,
                    destination_masks,
                    activation,
                    global_warp_idx,
                    lane_idx,
                )
            else:
                stage_state = self._push_one_plane(
                    peer_rank_ptr_mapper,
                    local_rank,
                    destination_masks,
                    stage_state,
                    activation,
                    self.plain_activation_tensor(device_workspace),
                    data_stage,
                    mbarriers,
                    self.plain_activation_row_elements * int(self.activation_dtype.width) // 8,
                    global_warp_idx,
                    warp_idx,
                    lane_idx,
                )
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.pusher_data_pass_gt)
            iket.range_pop()

            iket.range_push("pusher.sf_words")
            self._push_sf_words(
                device_workspace,
                peer_rank_ptr_mapper,
                local_rank,
                destination_masks,
                activation_sf,
                global_warp_idx,
                lane_idx,
            )
            if cutlass.const_expr(self.flpay or self.sf_words_flush):
                # The warp now polls for the peers' words and writes nothing until they land, while its system-scope
                # word stores can wait in the SM for its next write: with every rank's receivers in that state, the
                # words reach no peer until a drain timeout. One write per warp sends them on (``sf_words_early``
                # takes the same write for the scale-factor words alone).
                if lane_idx == Int32(0):
                    _red_add_relaxed_gpu_s32(
                        Int64(device_workspace.ptr(self.payload_pushed_region).toint()), Int32(1)
                    )
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.pusher_sf_pass_gt)
            iket.range_pop()
        else:
            iket.range_push("pusher.sf")
            stage_state = self._push_one_plane(
                peer_rank_ptr_mapper,
                local_rank,
                destination_masks,
                stage_state,
                activation_sf,
                self.plain_activation_sf_tensor(device_workspace),
                sf_stage,
                mbarriers,
                self.plain_activation_sf_row_elements * int(self.activation_sf_dtype.width) // 8,
                global_warp_idx,
                warp_idx,
                lane_idx,
            )
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.pusher_sf_pass_gt)
            iket.range_pop()

            iket.range_push("pusher.data")
            stage_state = self._push_one_plane(
                peer_rank_ptr_mapper,
                local_rank,
                destination_masks,
                stage_state,
                activation,
                self.plain_activation_tensor(device_workspace),
                data_stage,
                mbarriers,
                self.plain_activation_row_elements * int(self.activation_dtype.width) // 8,
                global_warp_idx,
                warp_idx,
                lane_idx,
            )
            if thread_idx < Int32(32):
                self._stamp(device_workspace, GenphaseCommStampSlot.pusher_data_pass_gt)
            iket.range_pop()

        iket.range_push("pusher.publish")
        self._publish_payload_flags(device_workspace, peer_rank_ptr_mapper, thread_idx)
        iket.range_pop()

        if cutlass.const_expr(self.fenceless_sf):
            if cutlass.const_expr(self.flpay):
                # Warp 0 published this pusher above and takes no part: the publication must never wait on a
                # receive, since a receiver's zero-word fallback waits on every pusher's publication.
                if warp_idx >= Int32(1):
                    iket.range_push("pusher.receive")
                    self._receive_payload_words(
                        device_workspace, pusher_idx, warp_idx, lane_idx, thread_idx
                    )
                    iket.range_pop()

    @cute.jit
    def _push_payload_words(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        destination_masks: cute.Tensor,
        activation: cute.Tensor,
        global_warp_idx: Int32,
        lane_idx: Int32,
    ) -> None:
        """``flpay``: send this warp's tokens' activation rows as encoded words.

        Lane ``l`` loads 16-byte chunks ``l, l + 32, ...`` of the token's row straight from the caller's plane and
        stores each, XOR ``payload_word_xor``, into this rank's row of every destination's ``payload_word_inbox`` with
        one relaxed system-scope vector store: each 64-bit element is its own aligned location, so a reader sees zero
        or the whole word. The same tokens and destinations as the vendored activation pass.
        """
        chunk_count = self.payload_word_count // 2
        chunk_rounds = ceil_div(chunk_count, 32)
        row_bytes = self.payload_word_count * 8
        word_xor = Int64(self.payload_word_xor)
        inbox_base = Int64(device_workspace.ptr(self.payload_word_inbox_region).toint())
        # The launch requires the advertised padded row stride, so a row starts at a fixed byte offset.
        activation_base = Int64(activation.iterator.toint())
        encoded = cute.make_rmem_tensor((chunk_rounds, 2), cutlass.Int64)
        for token_round in cutlass.range_constexpr(self.pusher_tokens_per_warp):
            token = global_warp_idx + Int32(token_round * self.pusher_global_warp_count)
            any_destination = destination_masks[token_round, 0]
            for mask_word in cutlass.range_constexpr(1, self.destination_mask_words):
                any_destination = any_destination | destination_masks[token_round, mask_word]
            if any_destination != cutlass.Uint32(0):
                source_row = activation_base + Int64(token) * Int64(row_bytes)
                own_row = inbox_base + Int64(
                    local_rank * Int32(self.max_tokens_per_rank) + token
                ) * Int64(row_bytes)
                for chunk_round in cutlass.range_constexpr(chunk_rounds):
                    chunk = Int32(chunk_round * 32) + lane_idx
                    encoded[chunk_round, 0] = Int64(0)
                    encoded[chunk_round, 1] = Int64(0)
                    if chunk < Int32(chunk_count):
                        first, second = _ld_global_v2_b64(source_row + Int64(chunk) * Int64(16))
                        encoded[chunk_round, 0] = first ^ word_xor
                        encoded[chunk_round, 1] = second ^ word_xor
                for destination_rank in cutlass.range_constexpr(self.world_size):
                    mask_word = destination_rank // 32
                    peer_bit = cutlass.Uint32(1 << (destination_rank % 32))
                    if (destination_masks[token_round, mask_word] & peer_bit) != cutlass.Uint32(0):
                        peer_offset = peer_rank_ptr_mapper.map(
                            Int64(0), Int32(destination_rank), Int64(0)
                        )
                        for chunk_round in cutlass.range_constexpr(chunk_rounds):
                            chunk = Int32(chunk_round * 32) + lane_idx
                            if chunk < Int32(chunk_count):
                                _st_relaxed_sys_v2_b64(
                                    own_row + peer_offset + Int64(chunk) * Int64(16),
                                    encoded[chunk_round, 0],
                                    encoded[chunk_round, 1],
                                )

    @cute.jit
    def _receive_payload_words(
        self,
        device_workspace: DeviceWorkspace,
        pusher_idx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        thread_idx: Int32,
    ) -> None:
        """``flpay``: decode the rows of this warp's (source, part) items into the plain plane, then count the warp.

        Item ``i`` (``i = receiver, receiver + R, ...`` over ``R`` receiver warps) is source ``i % W``, part
        ``i // W``. For each, the warp waits for the source's sort to publish which of its tokens route here, then
        walks the part's tokens ``q, q + Q, ...`` and decodes the routed ones ``payload_rows_in_flight`` at a time:
        every load of a batch is issued before the first check, and each lane reloads its own chunks until none is
        zero. Once the payload counter is complete every push is visible, so after that acquire the reload is final and
        a word still zero is the encoded mask. A decoded row goes to the plain plane where the FC1 gather reads it, and
        its words are cleared; after a proxy fence the warp counts itself in ``payload_decoded``, which the gather and
        every epilogue acquire, so the clears precede the tail and the next launch's words.
        """
        receiver = pusher_idx * Int32(self.payload_receiver_warps_per_cta) + warp_idx - Int32(1)
        parts = self.payload_parts_per_source
        items = self.world_size * parts
        rows_in_flight = self.payload_rows_in_flight
        chunk_count = self.payload_word_count // 2
        chunk_rounds = ceil_div(chunk_count, 32)
        row_bytes = self.payload_word_count * 8
        word_xor = Int64(self.payload_word_xor)
        inbox_base = Int64(device_workspace.ptr(self.payload_word_inbox_region).toint())
        plane_base = Int64(device_workspace.ptr(self.plain_activation_region).toint())
        payload_counter = Int64(device_workspace.ptr(self.token_data_ready_region).toint())
        mask_ready = device_workspace.ptr(self.payload_mask_ready_region)
        token_mask = device_workspace.tensor(self.payload_token_mask_region)
        # Stamped builds (a pusher CTA runs no refine beside the sorts' scale-factor scatter, so the receive phase
        # reuses the refine group-1 records): warp 1 marks the receive start, every receiver warp its own end (the
        # last store standing is about the latest warp).
        if thread_idx < Int32(64):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_group1_first_publish_gt)

        rows = cute.make_rmem_tensor((rows_in_flight,), cutlass.Int32)
        words = cute.make_rmem_tensor((rows_in_flight, chunk_rounds, 2), cutlass.Int64)
        item = receiver
        while item < Int32(items):
            source = item % Int32(self.world_size)
            part = item // Int32(self.world_size)
            if lane_idx == Int32(0):
                spin_wait(mask_ready + source, lambda value: value == Int32(1), scope="gpu")
            cute.arch.sync_warp()
            mask_word = Int32(0)
            if lane_idx < Int32(self.token_mask_words):
                mask_word = token_mask[source, lane_idx]
            source_row_base = source * Int32(self.max_tokens_per_rank)

            token = part
            while token < Int32(self.max_tokens_per_rank):
                # The next routed tokens of this part, at most rows_in_flight of them (-1: none).
                for batch_row in cutlass.range_constexpr(rows_in_flight):
                    rows[batch_row] = Int32(-1)
                    searching = token < Int32(self.max_tokens_per_rank)
                    while searching:
                        word = Int32(cute.arch.shuffle_sync(mask_word, token >> Int32(5)))
                        missed = ((word >> (token & Int32(31))) & Int32(1)) == Int32(0)
                        if not missed:
                            rows[batch_row] = token
                        token = token + Int32(parts)
                        searching = missed & (token < Int32(self.max_tokens_per_rank))

                for batch_row in cutlass.range_constexpr(rows_in_flight):
                    if rows[batch_row] >= Int32(0):
                        word_row = inbox_base + Int64(source_row_base + rows[batch_row]) * Int64(
                            row_bytes
                        )
                        for chunk_round in cutlass.range_constexpr(chunk_rounds):
                            chunk = Int32(chunk_round * 32) + lane_idx
                            words[batch_row, chunk_round, 0] = Int64(-1)
                            words[batch_row, chunk_round, 1] = Int64(-1)
                            if chunk < Int32(chunk_count):
                                (
                                    words[batch_row, chunk_round, 0],
                                    words[batch_row, chunk_round, 1],
                                ) = _ld_relaxed_sys_v2_b64(word_row + Int64(chunk) * Int64(16))

                for batch_row in cutlass.range_constexpr(rows_in_flight):
                    if rows[batch_row] >= Int32(0):
                        dense_row = Int64(source_row_base + rows[batch_row]) * Int64(row_bytes)
                        word_row = inbox_base + dense_row
                        waiting = Boolean(False)
                        for chunk_round in cutlass.range_constexpr(chunk_rounds):
                            for half in cutlass.range_constexpr(2):
                                waiting = waiting | (
                                    words[batch_row, chunk_round, half] == Int64(0)
                                )
                        while waiting:
                            nanosleep(self.payload_poll_sleep_cycles)
                            final = _ld_acquire_sys_s32(payload_counter) == Int32(
                                self.payload_ready_target
                            )
                            waiting = Boolean(False)
                            for chunk_round in cutlass.range_constexpr(chunk_rounds):
                                chunk = Int32(chunk_round * 32) + lane_idx
                                if chunk < Int32(chunk_count):
                                    (
                                        words[batch_row, chunk_round, 0],
                                        words[batch_row, chunk_round, 1],
                                    ) = _ld_relaxed_sys_v2_b64(word_row + Int64(chunk) * Int64(16))
                                for half in cutlass.range_constexpr(2):
                                    waiting = waiting | (
                                        words[batch_row, chunk_round, half] == Int64(0)
                                    )
                            if final:
                                waiting = Boolean(False)
                        for chunk_round in cutlass.range_constexpr(chunk_rounds):
                            chunk = Int32(chunk_round * 32) + lane_idx
                            if chunk < Int32(chunk_count):
                                _st_global_v2_b64(
                                    plane_base + dense_row + Int64(chunk) * Int64(16),
                                    words[batch_row, chunk_round, 0] ^ word_xor,
                                    words[batch_row, chunk_round, 1] ^ word_xor,
                                )
                                _st_relaxed_sys_v2_b64(
                                    word_row + Int64(chunk) * Int64(16), Int64(0), Int64(0)
                                )
            item = item + Int32(self.payload_decoded_target)

        _fence_proxy_async_global()
        cute.arch.sync_warp()
        if lane_idx == Int32(0):
            red_add_release_gpu_s32(device_workspace.ptr(self.payload_decoded_region), Int32(1))
        self._stamp(device_workspace, GenphaseCommStampSlot.refine_group1_last_publish_gt)

    @cute.jit
    def _push_sf_words(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        destination_masks: cute.Tensor,
        activation_sf: cute.Tensor,
        global_warp_idx: Int32,
        lane_idx: Int32,
    ) -> None:
        """``fenceless_sf``: send this warp's tokens' scale-factor rows as inverted words.

        Lane ``l`` loads 16 bytes (words ``2l`` and ``2l + 1``) of the token's row straight from the caller's plane
        and stores them, bitwise inverted, into this rank's row of every destination's ``sf_word_inbox`` with one
        relaxed system-scope vector store: each 64-bit element is its own aligned location, so a reader sees zero or
        the whole word. The inversion keeps a zero word free to mean "not here yet"; only an all-ones scale-factor
        word inverts to zero, and the reader takes it from the payload counter instead. The same tokens and
        destinations as the vendored scale-factor pass.
        """
        pair_count = self.sf_word_count // 2
        pair_rounds = ceil_div(pair_count, 32)
        row_bytes = self.sf_word_count * 8
        inbox_base = device_workspace.ptr(self.sf_word_inbox_region).toint()
        inverted = cute.make_rmem_tensor((pair_rounds, 2), cutlass.Int64)
        for token_round in cutlass.range_constexpr(self.pusher_tokens_per_warp):
            token = global_warp_idx + Int32(token_round * self.pusher_global_warp_count)
            any_destination = destination_masks[token_round, 0]
            for mask_word in cutlass.range_constexpr(1, self.destination_mask_words):
                any_destination = any_destination | destination_masks[token_round, mask_word]
            if any_destination != cutlass.Uint32(0):
                source_row = activation_sf[token, None].iterator.toint()
                own_row = Int64(inbox_base) + Int64(
                    local_rank * Int32(self.max_tokens_per_rank) + token
                ) * Int64(row_bytes)
                for pair_round in cutlass.range_constexpr(pair_rounds):
                    pair = Int32(pair_round * 32) + lane_idx
                    inverted[pair_round, 0] = Int64(0)
                    inverted[pair_round, 1] = Int64(0)
                    if pair < Int32(pair_count):
                        first, second = _ld_global_v2_b64(
                            Int64(source_row) + Int64(pair) * Int64(16)
                        )
                        inverted[pair_round, 0] = first ^ Int64(-1)
                        inverted[pair_round, 1] = second ^ Int64(-1)
                for destination_rank in cutlass.range_constexpr(self.world_size):
                    mask_word = destination_rank // 32
                    peer_bit = cutlass.Uint32(1 << (destination_rank % 32))
                    if (destination_masks[token_round, mask_word] & peer_bit) != cutlass.Uint32(0):
                        peer_offset = peer_rank_ptr_mapper.map(
                            Int64(0), Int32(destination_rank), Int64(0)
                        )
                        for pair_round in cutlass.range_constexpr(pair_rounds):
                            pair = Int32(pair_round * 32) + lane_idx
                            if pair < Int32(pair_count):
                                _st_relaxed_sys_v2_b64(
                                    own_row + peer_offset + Int64(pair) * Int64(16),
                                    inverted[pair_round, 0],
                                    inverted[pair_round, 1],
                                )

    @cute.jit
    def _publish_payload_flags(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        thread_idx: Int32,
    ) -> None:
        """Drain both payload passes, then tell every peer this pusher is finished.

        The flags go to all peers, including ones this CTA sent nothing to: a peer
        counts publications, so a silent pusher would leave it short.

        The fan-out gives each lane a different peer, so the address is not
        warp-uniform and the asynchronous release reduction -- whose operands come
        from uniform registers -- cannot be used here. One system fence covering
        both counters is what replaces it, and covering both is why the two passes
        share this publication point.
        """
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.pusher_drained_gt)
        if cutlass.const_expr(self.last_publish):
            # Taken only beside the batched publish (the mixin's rule).
            # The pusher whose drain completes the count publishes for all of them: an acquire-release add on the
            # GPU-scope counter returns the count before it, so exactly one pusher reads P - 1 and no pusher spins
            # on the counter. Its system fence covers the other pushers' payloads, which its acquire saw released,
            # and every peer still waits for the same total as with one publication per pusher.
            drained = device_workspace.ptr(self.pushers_drained_region)
            if thread_idx < Int32(32):
                earlier = Int32(0)
                if thread_idx == Int32(0):
                    earlier = Int32(
                        cute.arch.atomic_add(drained, Int32(1), sem="acq_rel", scope="gpu")
                    )
                    if earlier == Int32(self.pusher_cta_count - 1):
                        self._stamp(device_workspace, GenphaseCommStampSlot.pusher_drain_seen_gt)
                        cute.arch.fence_acq_rel_sys()
                earlier = Int32(cute.arch.shuffle_sync(earlier, Int32(0)))
                cute.arch.sync_warp()
                if earlier == Int32(self.pusher_cta_count - 1):
                    self._stamp(device_workspace, GenphaseCommStampSlot.pusher_fenced_gt)
                    if thread_idx < Int32(self.world_size):
                        for region_name in (
                            self.token_sf_plain_ready_region,
                            self.token_data_ready_region,
                        ):
                            counter_address = device_workspace.ptr(region_name).toint()
                            red_add_relaxed_sys_s32(
                                peer_rank_ptr_mapper.map(counter_address, thread_idx, Int64(0)),
                                Int32(self.pusher_cta_count),
                            )
                    self._stamp(device_workspace, GenphaseCommStampSlot.pusher_published_gt)
        else:
            if cutlass.const_expr(self.batched_publish):
                # Count this pusher as drained on a GPU-scope counter. The first pusher acquires the full
                # count, fences once at system scope and adds the pusher count to each peer's two
                # counters, so a peer still waits for the same total as with one publication per pusher.
                drained = device_workspace.ptr(self.pushers_drained_region)
                if thread_idx == Int32(0):
                    red_add_release_gpu_s32(drained, Int32(1))
                cta_idx_in_cluster, _, cluster_idx = cute.arch.block_idx()
                linear_cta_idx = cluster_idx * Int32(self.launch_cluster_width) + cta_idx_in_cluster
                if linear_cta_idx == Int32(self.pusher_cta_begin):
                    if thread_idx == Int32(0):
                        spin_wait(
                            drained,
                            lambda value: value == Int32(self.pusher_cta_count),
                            scope="gpu",
                        )
                        self._stamp(device_workspace, GenphaseCommStampSlot.pusher_drain_seen_gt)
                        cute.arch.fence_acq_rel_sys()
                        self._stamp(device_workspace, GenphaseCommStampSlot.pusher_fenced_gt)
                    cute.arch.sync_threads()
                    if thread_idx < Int32(self.world_size):
                        for region_name in (
                            self.token_sf_plain_ready_region,
                            self.token_data_ready_region,
                        ):
                            counter_address = device_workspace.ptr(region_name).toint()
                            red_add_relaxed_sys_s32(
                                peer_rank_ptr_mapper.map(counter_address, thread_idx, Int64(0)),
                                Int32(self.pusher_cta_count),
                            )
                    if thread_idx < Int32(32):
                        self._stamp(device_workspace, GenphaseCommStampSlot.pusher_published_gt)
            else:
                if thread_idx == Int32(0):
                    cute.arch.fence_acq_rel_sys()
                cute.arch.sync_threads()
                if thread_idx < Int32(self.world_size):
                    for region_name in (
                        self.token_sf_plain_ready_region,
                        self.token_data_ready_region,
                    ):
                        counter_address = device_workspace.ptr(region_name).toint()
                        red_add_relaxed_sys_s32(
                            peer_rank_ptr_mapper.map(counter_address, thread_idx, Int64(0)),
                            Int32(1),
                        )
                if thread_idx < Int32(32):
                    self._stamp(device_workspace, GenphaseCommStampSlot.pusher_published_gt)

    @cute.jit
    def _publish_norm_emit(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        thread_idx: Int32,
    ) -> None:
        """``norm_emit``: publish the payload the routing norm pushed, for all the pushers.

        This CTA waited on the norm's grid, so every payload store the norm made is visible to it; one system fence
        then orders them before the counter adds, and every peer gets the pusher count on both counters, the total
        the batched publish would add.
        """
        if thread_idx < Int32(32):
            if thread_idx == Int32(0):
                cute.arch.fence_acq_rel_sys()
                self._stamp(device_workspace, GenphaseCommStampSlot.pusher_fenced_gt)
            cute.arch.sync_warp()
            if thread_idx < Int32(self.world_size):
                for region_name in (
                    self.token_sf_plain_ready_region,
                    self.token_data_ready_region,
                ):
                    counter_address = device_workspace.ptr(region_name).toint()
                    red_add_relaxed_sys_s32(
                        peer_rank_ptr_mapper.map(counter_address, thread_idx, Int64(0)),
                        Int32(self.pusher_cta_count),
                    )
            self._stamp(device_workspace, GenphaseCommStampSlot.pusher_published_gt)

    def _build_smem_workspace(self) -> SmemWorkspace:
        """Place the five role lifetimes on one overlay.

        Every CTA walks a strict subset of the roles in time order (exchange then
        sort then refine, or pusher then refine), and no two roles are live at
        once, so the physical footprint is the largest single role rather than
        their sum.
        """
        warp_count = self.threads_per_cta // 32
        workspace = SmemWorkspace()
        workspace.register_mbarrier(self.exchange_mbarrier_region, 1)
        workspace.register_mbarrier(
            self.pusher_mbarrier_region, warp_count * self.pusher_pipeline_depth
        )
        workspace.register_mbarrier(self.refine_mbarrier_region, self.refine_participant_groups)
        overlay = workspace.create_overlay("genphase.token_comm.smem.role")
        # Staged at slab rather than route granularity: the wire transfer moves a
        # whole padded slab so that its byte count is bulk-copy aligned even when
        # `max_tokens_per_rank * topk` is not, and the staging buffer has to cover
        # what the transfer reads.
        exchange = overlay.add_lifetime("exchange")
        exchange.register_tensor(
            self.exchange_topk_stage_region,
            self.topk_index_dtype,
            (self.topk_slab_elements,),
            byte_alignment=16,
        )
        if self.apply_topk_at_fc1:
            exchange.register_tensor(
                self.exchange_score_stage_region,
                cutlass.Float32,
                (self.topk_slab_elements,),
                byte_alignment=16,
            )

        sort = overlay.add_lifetime("sort")
        sort.register_tensor(
            self.sort_histogram_region,
            cutlass.Int32,
            (self.histogram_bucket_count,),
            byte_alignment=16,
        )
        sort.register_tensor(
            self.sort_prefix_region,
            cutlass.Int32,
            (self.local_expert_bucket_count,),
            byte_alignment=16,
        )
        sort.register_tensor(
            self.sort_warp_totals_region,
            cutlass.Int32,
            (self.threads_per_cta // 32,),
            byte_alignment=16,
        )
        if cutlass.const_expr(self.sort_sf_scatter):
            for region_name in (self.sort_expert_data_base_region, self.sort_expert_sf_base_region):
                sort.register_tensor(
                    region_name, cutlass.Int32, (self.local_expert_bucket_count,), byte_alignment=16
                )
        if cutlass.const_expr(self.flpay):
            sort.register_tensor(
                self.sort_token_mask_region,
                cutlass.Int32,
                (self.token_mask_words,),
                byte_alignment=16,
            )
        if cutlass.const_expr(self.pusher_sf):
            # The sorts rank in route order through this table; a pusher CTA, which never sorts, runs the helper's
            # routines on the same lifetime once its staging has drained, so the pusher's regions live here too.
            sort.register_tensor(
                self.sort_rank_table_region,
                cutlass.Int32,
                (self.route_rounds, warp_count, self.histogram_bucket_count),
                stride=(warp_count * self.histogram_bucket_count, self.histogram_bucket_count, 1),
                byte_alignment=16,
            )
            for region_name in (self.sort_expert_data_base_region, self.sort_expert_sf_base_region):
                sort.register_tensor(
                    region_name, cutlass.Int32, (self.local_expert_bucket_count,), byte_alignment=16
                )
            sort.register_tensor(
                self.pusher_sf_warp_counts_region,
                cutlass.Int32,
                (self.pusher_sf_owned_experts, warp_count),
                stride=(warp_count, 1),
                byte_alignment=16,
            )
            # Int16: a source row is below world_size * max_tokens_per_rank, which the decline caps at 2^15.
            sort.register_tensor(
                self.pusher_sf_source_rows_region,
                cutlass.Int16,
                (self.pusher_sf_owned_experts, self.pusher_sf_list_rows),
                stride=(self.pusher_sf_list_rows, 1),
                byte_alignment=16,
            )

        if cutlass.const_expr(self.sort_local_prefix):
            # A sort CTA runs the helper's routines on the helper's regions, so the two roles share a lifetime.
            helper = sort
        else:
            helper = overlay.add_lifetime("helper")
        helper.register_tensor(
            self.helper_count_matrix_region,
            cutlass.Int32,
            (self.world_size, self.local_expert_bucket_count),
            stride=(self.local_expert_bucket_count, 1),
            byte_alignment=16,
        )
        for region_name in (
            self.helper_totals_region,
            self.helper_scan_input_region,
            self.helper_prefix_region,
        ):
            helper.register_tensor(
                region_name, cutlass.Int32, (self.local_expert_bucket_count,), byte_alignment=16
            )
        helper.register_tensor(
            self.helper_warp_totals_region,
            cutlass.Int32,
            (self.threads_per_cta // 32,),
            byte_alignment=16,
        )
        for region_name in (self.helper_slot_to_expert_region, self.helper_totals_by_slot_region):
            helper.register_tensor(
                region_name, cutlass.Int32, (self.local_expert_bucket_count,), byte_alignment=16
            )
        if not self.ranks_experts_in_warp:
            helper.register_tensor(
                self.helper_load_bin_region,
                cutlass.Int32,
                (self.load_bin_count,),
                byte_alignment=16,
            )

        pusher = overlay.add_lifetime("pusher")
        for region_name, dtype, row_elements in (
            (
                self.pusher_data_stage_region,
                self.activation_dtype,
                self.plain_activation_row_elements,
            ),
            (
                self.pusher_sf_stage_region,
                self.activation_sf_dtype,
                self.plain_activation_sf_row_elements,
            ),
        ):
            pusher.register_tensor(
                region_name,
                dtype,
                (warp_count, self.pusher_pipeline_depth, row_elements),
                stride=(self.pusher_pipeline_depth * row_elements, row_elements, 1),
                byte_alignment=16,
            )

        refine = overlay.add_lifetime("refine")
        refine.register_tensor(
            self.refine_claim_region,
            cutlass.Int32,
            (self.refine_participant_groups, self.refine_claim_fields),
            stride=(self.refine_claim_fields, 1),
            byte_alignment=16,
        )
        refine.register_tensor(
            self.refine_expert_table_region,
            cutlass.Int32,
            (self.refine_table_rows, self.local_expert_bucket_count),
            stride=(self.local_expert_bucket_count, 1),
            byte_alignment=16,
        )
        # The column extent is what the runs traverse rather than `hidden_sf`: a
        # staging row is written and read at that width, and `hidden_sf` is only
        # the live prefix of it.
        refine.register_tensor(
            self.refine_staging_region,
            self.activation_sf_dtype,
            (self.refine_participant_groups, 128, self.refine_row_columns),
            stride=(self.refine_staging_group_stride, self.refine_staging_row_stride, 1),
            byte_alignment=16,
        )
        refine.register_tensor(
            self.refine_output_region,
            self.activation_sf_dtype,
            (
                self.refine_participant_groups,
                self.refine_output_stages,
                self.refine_output_stage_elements,
            ),
            stride=(
                self.refine_output_stages * self.refine_output_stage_elements,
                self.refine_output_stage_elements,
                1,
            ),
            byte_alignment=16,
        )

        workspace.finalize(max_bytes=self.smem_limit_bytes)
        return workspace

    @cute.jit
    def _place_expert_at_slot(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        slot: Int32,
        expert: Int32,
        routed_count: Int32,
    ) -> None:
        """Record one expert's position in the processing order.

        Four destinations, all built from values the caller already holds, which
        is why neither ranking implementation ever reads a load back through the
        permutation it just produced.

        A slot below ``experts_per_rank`` can name a padded bucket, and that is
        harmless rather than merely unlikely: descending order puts every expert
        holding at least one route ahead of every empty one, so such a slot always
        carries a zero size, the scheduler emits no tile for it, and the main
        kernel never translates it.
        """
        self._smem_workspace.tensor(self.helper_slot_to_expert_region, smem_base)[slot] = expert
        self._smem_workspace.tensor(self.helper_totals_by_slot_region, smem_base)[slot] = (
            routed_count
        )
        if cutlass.const_expr(self.sort_local_prefix):
            # A sort or refine CTA ranks without a workspace: the order stays in its SMEM, the helper publishes it.
            if cutlass.const_expr(device_workspace is not None):
                device_workspace.tensor(self.slot_to_expert_region)[slot] = expert
                if slot < Int32(self.experts_per_rank):
                    device_workspace.tensor(self.expert_sizes_by_slot_region)[slot] = routed_count
        else:
            device_workspace.tensor(self.slot_to_expert_region)[slot] = expert
            if slot < Int32(self.experts_per_rank):
                device_workspace.tensor(self.expert_sizes_by_slot_region)[slot] = routed_count

    @cute.jit
    def _run_sort(
        self,
        device_workspace: DeviceWorkspace,
        local_rank: Int32,
        smem_base: cute.Pointer,
        source_rank: Int32,
        thread_idx: Int32,
        tag: Optional[Int32] = None,
    ) -> None:
        """Bucket one source rank's routes by local expert, then place them.

        Waiting on one source's slot rather than on all of them means an
        early-arriving peer gets counted while the last one is still on the wire.

        The bucket index and within-bucket offset stay in registers across the wait
        for the global prefix. Staging the sorted routes in SMEM instead would cost
        a round trip to save registers that are not scarce here.

        With the fenceless exchange (``tag`` given) each thread waits on its own
        tagged words instead of a ready flag, and keeps their score bits for the
        scatter.
        """
        histogram = self._smem_workspace.tensor(self.sort_histogram_region, smem_base)
        base_row = self._smem_workspace.tensor(self.sort_prefix_region, smem_base)

        for bucket_round in cutlass.range_constexpr(
            ceil_div(self.histogram_bucket_count, self.threads_per_cta)
        ):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.histogram_bucket_count):
                histogram[bucket] = Int32(0)
        if cutlass.const_expr(self.flpay):
            token_mask = self._smem_workspace.tensor(self.sort_token_mask_region, smem_base)
            for mask_round in cutlass.range_constexpr(
                ceil_div(self.token_mask_words, self.threads_per_cta)
            ):
                mask_index = Int32(mask_round * self.threads_per_cta) + thread_idx
                if mask_index < Int32(self.token_mask_words):
                    token_mask[mask_index] = Int32(0)

        # Spans the release, not just the poll: what matters is when the whole CTA
        # is let through, and the same holds for every other wait range below.
        iket.range_push("sort.wait_topk")
        if cutlass.const_expr(self.fenceless_exchange):
            words = self._poll_source_words(device_workspace, source_rank, thread_idx, tag)
        else:
            if thread_idx == Int32(0):
                spin_wait(
                    device_workspace.ptr(self.topk_ready_region) + source_rank,
                    lambda value: value == Int32(self.topk_ready_target),
                    scope="sys",
                )
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.sort_topk_seen_gt)
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("sort.count")
        route_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        buckets = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
        offsets = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)

        # Indexed with the (token, slot) pair rather than a flat route number. A
        # single integer coordinate into a rank-2 layout walks it leftmost-mode
        # fastest, which would classify one route while labelling another; the pair
        # is both the address and the route identity, so the two cannot drift.
        index_slab = device_workspace.tensor(self.topk_index_inbox_region)[source_rank, None, None]
        local_expert_begin = local_rank * Int32(self.experts_per_rank)

        for route_round in cutlass.range_constexpr(route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            buckets[route_round] = Int32(self.trash_bucket_index)
            if route < Int32(self.routes_per_rank):
                # One unsigned compare covers "not this rank's" and "invalid":
                # the wire marker and any wild value both land outside the window.
                if cutlass.const_expr(self.fenceless_exchange):
                    local_expert = self._word_payload(words[route_round]) - local_expert_begin
                else:
                    local_expert = (
                        index_slab[route // Int32(self.topk), route % Int32(self.topk)]
                        - local_expert_begin
                    )
                if cutlass.Uint32(local_expert) < cutlass.Uint32(self.experts_per_rank):
                    buckets[route_round] = local_expert

        if cutlass.const_expr(self.flpay):
            self._mark_routed_tokens(smem_base, buckets, thread_idx)

        preloaded_sf_words = None

        if cutlass.const_expr(self.pusher_sf):
            self._place_routes_in_order(smem_base, buckets, offsets, thread_idx)
        else:
            for route_round in cutlass.range_constexpr(route_rounds):
                offsets[route_round] = Int32(
                    cute.arch.atomic_add(
                        histogram.iterator + buckets[route_round],
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                )
        cute.arch.sync_threads()

        expert_counts = device_workspace.tensor(self.expert_counts_by_rank_region)
        for bucket_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        ):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.local_expert_bucket_count):
                expert_counts[source_rank, bucket] = histogram[bucket]
        if cutlass.const_expr(self.flpay):
            # The payload receivers decode exactly the tokens this mask names, released with the counts.
            source_token_mask = device_workspace.tensor(self.payload_token_mask_region)
            for mask_round in cutlass.range_constexpr(
                ceil_div(self.token_mask_words, self.threads_per_cta)
            ):
                mask_index = Int32(mask_round * self.threads_per_cta) + thread_idx
                if mask_index < Int32(self.token_mask_words):
                    source_token_mask[source_rank, mask_index] = token_mask[mask_index]
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("sort.wait_prefix")
        if thread_idx == Int32(0):
            red_async_add_release_gpu_s32(
                device_workspace.ptr(self.rank_count_ready_region), Int32(1)
            )
            if cutlass.const_expr(self.flpay):
                red_add_release_gpu_s32(
                    device_workspace.ptr(self.payload_mask_ready_region) + source_rank, Int32(1)
                )
            self._stamp(device_workspace, GenphaseCommStampSlot.sort_counts_published_gt)
            if cutlass.const_expr(self.sort_local_prefix):
                spin_wait(
                    device_workspace.ptr(self.rank_count_ready_region),
                    lambda value: value == Int32(self.rank_count_ready_target),
                    scope="gpu",
                )
            else:
                spin_wait(
                    device_workspace.ptr(self.prefix_ready_region),
                    lambda value: value == Int32(1),
                    scope="gpu",
                )
            self._stamp(device_workspace, GenphaseCommStampSlot.sort_prefix_seen_gt)
        if cutlass.const_expr(self.sf_preload):
            # After the count publication: the loads overlap the wait for every source's counts.
            preloaded_sf_words = self._preload_source_sf_words(
                device_workspace, buckets, source_rank, thread_idx
            )
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("sort.scatter")
        if cutlass.const_expr(self.sort_local_prefix):
            self._derive_source_bases(
                device_workspace, local_rank, smem_base, source_rank, thread_idx
            )
        else:
            # This source's segment start inside each expert, staged once: every thread
            # needs it for up to `route_rounds` unrelated buckets.
            source_expert_base = device_workspace.tensor(self.source_expert_base_region)
            for bucket_round in cutlass.range_constexpr(
                ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
            ):
                bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if bucket < Int32(self.local_expert_bucket_count):
                    base_row[bucket] = source_expert_base[source_rank, bucket]
        cute.arch.sync_threads()

        gather_index = device_workspace.tensor(self.gather_index_region)
        token_metadata = device_workspace.tensor(self.token_src_metadata_region)
        routed_scores = self.fc1_topk_scores_tensor(device_workspace)
        if cutlass.const_expr(self.apply_topk_at_fc1):
            if cutlass.const_expr(self.fenceless_exchange):
                routed_score_bits = cute.make_tensor(
                    cute.recast_ptr(routed_scores.iterator, dtype=cutlass.Int32),
                    routed_scores.layout,
                )
            else:
                score_slab = device_workspace.tensor(self.topk_score_inbox_region)[
                    source_rank, None, None
                ]
        dense_row_begin = source_rank * Int32(self.max_tokens_per_rank)

        for route_round in cutlass.range_constexpr(route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            if buckets[route_round] != Int32(self.trash_bucket_index):
                source_token = route // Int32(self.topk)
                source_slot = route % Int32(self.topk)
                pool_row = base_row[buckets[route_round]] + offsets[route_round]
                gather_index[pool_row] = dense_row_begin + source_token
                token_metadata[pool_row] = TokenSrcMetadata(
                    src_rank=source_rank, src_token=source_token, src_topk=source_slot
                ).pack()
                if cutlass.const_expr(self.apply_topk_at_fc1):
                    if cutlass.const_expr(self.fenceless_exchange):
                        routed_score_bits[pool_row] = self._word_high(words[route_round])
                    else:
                        routed_scores[pool_row] = score_slab[source_token, source_slot]

        cute.arch.sync_threads()
        if thread_idx == Int32(0):
            red_async_add_release_gpu_s32(
                device_workspace.ptr(self.metadata_ready_region), Int32(1)
            )
            self._stamp(device_workspace, GenphaseCommStampSlot.sort_scatter_done_gt)
        iket.range_pop()

        if cutlass.const_expr(self.sort_sf_scatter):
            if cutlass.const_expr(self.fenceless_sf):
                self._scatter_source_sf_words(
                    device_workspace,
                    smem_base,
                    buckets,
                    offsets,
                    dense_row_begin,
                    thread_idx,
                    preloaded_sf_words,
                )
            else:
                self._scatter_source_sf_rows(
                    device_workspace,
                    smem_base,
                    buckets,
                    offsets,
                    dense_row_begin,
                    thread_idx,
                )

    @cute.jit
    def _mark_routed_tokens(
        self, smem_base: cute.Pointer, buckets: cute.Tensor, thread_idx: Int32
    ) -> None:
        """``flpay``: set this source's bit of every token with a route here in the sort's token mask.

        A warp's 32 routes are ``32 // topk`` whole tokens (the lever needs ``topk`` to divide a warp), so lane 0 ORs
        each token's slots out of one ballot and adds the warp's token bits to the one mask word they share; bits of
        different warps never overlap, so the adds are ORs and a token with several routes here is set once.
        """
        token_mask = self._smem_workspace.tensor(self.sort_token_mask_region, smem_base)
        lane_idx = thread_idx % Int32(32)
        warp_idx = thread_idx // Int32(32)
        tokens_per_warp = 32 // self.topk
        slot_bits = (1 << self.topk) - 1
        for route_round in cutlass.range_constexpr(self.route_rounds):
            routed = buckets[route_round] != Int32(self.trash_bucket_index)
            ballot = cutlass.Uint32(cute.arch.vote_ballot_sync(routed))
            if lane_idx == Int32(0):
                if ballot != cutlass.Uint32(0):
                    token_bits = cutlass.Uint32(0)
                    for token_in_warp in cutlass.range_constexpr(tokens_per_warp):
                        slots = (
                            ballot >> cutlass.Uint32(token_in_warp * self.topk)
                        ) & cutlass.Uint32(slot_bits)
                        if slots != cutlass.Uint32(0):
                            token_bits = token_bits | cutlass.Uint32(1 << token_in_warp)
                    first_token = (
                        Int32(route_round * self.threads_per_cta) + warp_idx * Int32(32)
                    ) // Int32(self.topk)
                    cute.arch.atomic_add(
                        token_mask.iterator + (first_token >> Int32(5)),
                        Int32(token_bits << cutlass.Uint32(first_token & Int32(31))),
                        sem="relaxed",
                        scope="cta",
                    )

    @cute.jit
    def _scatter_source_sf_rows(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        buckets: cute.Tensor,
        offsets: cute.Tensor,
        dense_row_begin: Int32,
        thread_idx: Int32,
    ) -> None:
        """Write this source's routed rows of the canonical scale-factor pool, then count this source in every
        local expert's ``fc1_sf_ready`` (``sort_sf_scatter``).

        Canonical row ``sf_base[e] + i`` holds the scale factors of the token at data row ``data_base[e] + i``,
        which is what the refine builds block by block from ``gather_index``; here the thread that placed a route
        at data row ``r`` copies that token's row to ``sf_base[e] + (r - data_base[e])`` itself. Every byte lands
        where the refine would put it; rows past an expert's live count stay unwritten, and the MMA's dynamic
        instruction extent never reads them. An expert is ready once all W sorts counted, whatever its size.
        """
        iket.range_push("sort.sf_scatter")
        if thread_idx == Int32(0):
            spin_wait(
                device_workspace.ptr(self.token_sf_plain_ready_region),
                lambda value: value == Int32(self.payload_ready_target),
                scope="sys",
            )
        cute.arch.sync_threads()
        # Stamped builds time the phase apart (a sort CTA runs no refine, so it reuses the refine's records): the
        # payload flag seen, the stores issued, the proxy fence and barrier passed.
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_sf_seen_gt)

        base_row = self._smem_workspace.tensor(self.sort_prefix_region, smem_base)
        expert_data_base = self._smem_workspace.tensor(self.sort_expert_data_base_region, smem_base)
        expert_sf_base = self._smem_workspace.tensor(self.sort_expert_sf_base_region, smem_base)
        plain_sf = self.dense_activation_sf_tensor(device_workspace)
        canonical = self.canonical_activation_sf_tensor(device_workspace)
        word_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128
        )
        # The whole row is loaded before any store: a store is an opaque asm statement, so a load placed after one
        # would wait for it and every run would pay a full load latency.
        words = cute.make_rmem_tensor(
            cute.make_layout(
                (self.refine_atoms_per_stage, self.refine_run_count),
                stride=(1, self.refine_atoms_per_stage),
            ),
            cutlass.Int32,
        )
        route_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        for route_round in cutlass.range_constexpr(route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            expert = buckets[route_round]
            if expert != Int32(self.trash_bucket_index):
                pool_row = base_row[expert] + offsets[route_round]
                sf_row = expert_sf_base[expert] + (pool_row - expert_data_base[expert])
                source_address = plain_sf[
                    dense_row_begin + route // Int32(self.topk), None
                ].iterator.toint()
                row_address = cute.domain_offset((sf_row, Int32(0)), canonical).iterator.toint()
                for run in cutlass.range_constexpr(self.refine_run_count):
                    # 16 bytes of the plain row: one Int32 word (4 scale factors) for each of 4 atoms.
                    run_words = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.Int32,
                            source_address + Int64(run * self.refine_run_columns),
                            AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((self.refine_atoms_per_stage,)),
                    )
                    cute.copy(word_atom, run_words, words[None, run])
                for run in cutlass.range_constexpr(self.refine_run_count):
                    for atom in cutlass.range_constexpr(self.refine_atoms_per_stage):
                        atom_idx = run * self.refine_atoms_per_stage + atom
                        if cutlass.const_expr(atom_idx < self.refine_total_atoms):
                            _stg_b32(Int64(row_address) + Int64(atom_idx * 512), words[atom, run])
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_table_gt)
        _fence_proxy_async_global()
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_first_claim_gt)
        fc1_sf_ready = device_workspace.ptr(self.fc1_sf_ready_region)
        for bucket_round in cutlass.range_constexpr(
            ceil_div(self.experts_per_rank, self.threads_per_cta)
        ):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.experts_per_rank):
                red_add_release_gpu_s32(fc1_sf_ready + bucket, Int32(1))
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.sort_sf_published_gt)
        iket.range_pop()

    @cute.jit
    def _scatter_source_sf_words(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        buckets: cute.Tensor,
        offsets: cute.Tensor,
        dense_row_begin: Int32,
        thread_idx: Int32,
        preloaded: Optional[cute.Tensor] = None,
    ) -> None:
        """``fenceless_sf``: ``_scatter_source_sf_rows`` reading this source's rows from ``sf_word_inbox``.

        With ``preloaded`` (``sf_preload``) a route's first load is the one ``_preload_source_sf_words`` issued.

        The thread that placed a route loads its token's whole word row (16-byte relaxed system-scope vector loads,
        every load issued before the first check) and reloads it until no word is zero. Once the payload counter is
        complete every push is visible, so after that acquire the reload is final and a word still zero encodes an
        all-ones scale-factor word. Every byte lands where ``_scatter_source_sf_rows`` puts it. After a block-wide
        barrier (a token routed to two local experts is read by two threads) each thread clears its row, and only then
        does the source count itself in ``fc1_sf_ready``, which orders the clears before the next launch's words as
        for the top-k words.
        """
        iket.range_push("sort.sf_words")
        # Stamped builds: the word phase starts (in place of the payload flag seen), the stores issued, the clears
        # and barrier passed, as for _scatter_source_sf_rows.
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_sf_seen_gt)

        base_row = self._smem_workspace.tensor(self.sort_prefix_region, smem_base)
        expert_data_base = self._smem_workspace.tensor(self.sort_expert_data_base_region, smem_base)
        expert_sf_base = self._smem_workspace.tensor(self.sort_expert_sf_base_region, smem_base)
        canonical = self.canonical_activation_sf_tensor(device_workspace)
        inbox_base = Int64(device_workspace.ptr(self.sf_word_inbox_region).toint())
        payload_counter = Int64(device_workspace.ptr(self.token_sf_plain_ready_region).toint())
        word_count = self.sf_word_count
        pair_count = word_count // 2
        row_bytes = word_count * 8
        words = cute.make_rmem_tensor((word_count,), cutlass.Int64)
        route_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        for route_round in cutlass.range_constexpr(route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            expert = buckets[route_round]
            if expert != Int32(self.trash_bucket_index):
                pool_row = base_row[expert] + offsets[route_round]
                sf_row = expert_sf_base[expert] + (pool_row - expert_data_base[expert])
                word_row = inbox_base + Int64(dense_row_begin + route // Int32(self.topk)) * Int64(
                    row_bytes
                )
                row_address = Int64(
                    cute.domain_offset((sf_row, Int32(0)), canonical).iterator.toint()
                )
                if cutlass.const_expr(preloaded is not None):
                    for word in cutlass.range_constexpr(word_count):
                        words[word] = preloaded[route_round * word_count + word]
                else:
                    for pair in cutlass.range_constexpr(pair_count):
                        words[2 * pair], words[2 * pair + 1] = _ld_relaxed_sys_v2_b64(
                            word_row + Int64(pair * 16)
                        )
                waiting = Boolean(False)
                for word in cutlass.range_constexpr(word_count):
                    waiting = waiting | (words[word] == Int64(0))
                while waiting:
                    nanosleep(self.word_poll_sleep_cycles)
                    final = _ld_acquire_sys_s32(payload_counter) == Int32(self.payload_ready_target)
                    for pair in cutlass.range_constexpr(pair_count):
                        words[2 * pair], words[2 * pair + 1] = _ld_relaxed_sys_v2_b64(
                            word_row + Int64(pair * 16)
                        )
                    waiting = Boolean(False)
                    for word in cutlass.range_constexpr(word_count):
                        waiting = waiting | (words[word] == Int64(0))
                    if final:
                        waiting = Boolean(False)
                for word in cutlass.range_constexpr(word_count):
                    plain = words[word] ^ Int64(-1)
                    for half in cutlass.range_constexpr(2):
                        atom_idx = 2 * word + half
                        if cutlass.const_expr(atom_idx < self.refine_total_atoms):
                            _stg_b32(
                                row_address + Int64(atom_idx * 512),
                                Int32((plain >> Int64(32 * half)) & Int64(0xFFFFFFFF)),
                            )
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_table_gt)
        cute.arch.sync_threads()
        for route_round in cutlass.range_constexpr(route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            if buckets[route_round] != Int32(self.trash_bucket_index):
                word_row = inbox_base + Int64(dense_row_begin + route // Int32(self.topk)) * Int64(
                    row_bytes
                )
                for pair in cutlass.range_constexpr(pair_count):
                    _st_relaxed_sys_v2_b64(word_row + Int64(pair * 16), Int64(0), Int64(0))
        _fence_proxy_async_global()
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_first_claim_gt)
        fc1_sf_ready = device_workspace.ptr(self.fc1_sf_ready_region)
        for bucket_round in cutlass.range_constexpr(
            ceil_div(self.experts_per_rank, self.threads_per_cta)
        ):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.experts_per_rank):
                red_add_release_gpu_s32(fc1_sf_ready + bucket, Int32(1))
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.sort_sf_published_gt)
        iket.range_pop()

    # ------------------------------------------------------------------
    @cute.jit
    def _fold_count_rows(
        self,
        expert_counts: cute.Tensor,
        totals: cute.Tensor,
        ahead: Optional[cute.Tensor],
        local_rank: Optional[Int32],
        ring_position: Optional[Int32],
        lane_idx: Int32,
        warp_idx: Int32,
    ) -> None:
        """Fold the W count rows with one lane per source and one warp per bucket (``wfold``).

        Lane ``l`` of the warp on bucket ``b`` loads the count of sources ``l, l + 32, ...`` and the warp sums them
        with one ``redux.sync`` a round. Every load of the warp is issued before the first sum, unpredicated (a lane
        past the last source or bucket reads row or bucket 0 and contributes zero), so the fold costs one load
        latency rather than W dependent steps. With ``ahead`` the same pass also sums the sources whose ring position
        (from ``local_rank``) is below ``ring_position``: the segment offset the ring walk would add. Integer sums,
        so every value equals the one-thread fold's. Lane 0 writes; the caller's barrier publishes.
        """
        warp_count = self.threads_per_cta // 32
        bucket_rounds = ceil_div(self.local_expert_bucket_count, warp_count)
        source_rounds = ceil_div(self.world_size, 32)
        loaded = cute.make_rmem_tensor((bucket_rounds * source_rounds,), cutlass.Int32)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            bucket = Int32(bucket_round * warp_count) + warp_idx
            read_bucket = bucket
            if cutlass.const_expr(self.local_expert_bucket_count % warp_count != 0):
                if bucket >= Int32(self.local_expert_bucket_count):
                    read_bucket = Int32(0)
            for source_round in cutlass.range_constexpr(source_rounds):
                other_rank = Int32(source_round * 32) + lane_idx
                read_rank = other_rank
                if cutlass.const_expr(self.world_size % 32 != 0):
                    if other_rank >= Int32(self.world_size):
                        read_rank = Int32(0)
                loaded[bucket_round * source_rounds + source_round] = expert_counts[
                    read_rank, read_bucket
                ]
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            bucket = Int32(bucket_round * warp_count) + warp_idx
            if bucket < Int32(self.local_expert_bucket_count):
                expert_total = Int32(0)
                ahead_total = Int32(0)
                for source_round in cutlass.range_constexpr(source_rounds):
                    other_rank = Int32(source_round * 32) + lane_idx
                    other_count = loaded[bucket_round * source_rounds + source_round]
                    if cutlass.const_expr(self.world_size % 32 != 0):
                        if other_rank >= Int32(self.world_size):
                            other_count = Int32(0)
                    expert_total = expert_total + Int32(
                        cute.arch.warp_redux_sync(other_count, "add")
                    )
                    if cutlass.const_expr(ahead is not None):
                        ahead_count = Int32(0)
                        other_position = (other_rank - local_rank + Int32(self.world_size)) % Int32(
                            self.world_size
                        )
                        if other_position < ring_position:
                            ahead_count = other_count
                        ahead_total = ahead_total + Int32(
                            cute.arch.warp_redux_sync(ahead_count, "add")
                        )
                if lane_idx == Int32(0):
                    totals[bucket] = expert_total
                    if cutlass.const_expr(ahead is not None):
                        ahead[bucket] = ahead_total

    @cute.jit
    def _derive_source_bases(
        self,
        device_workspace: DeviceWorkspace,
        local_rank: Int32,
        smem_base: cute.Pointer,
        source_rank: Int32,
        thread_idx: Int32,
    ) -> None:
        """This source's segment base inside each expert, into ``sort_prefix``, from all W count rows.

        The helper's fold, load ranking and padded data prefix, then its ring-order walk over the sources up to this
        one: integer steps on the count rows the helper folds after the same flag, so every base equals the helper's
        ``source_expert_base`` entry. Nothing is published; the helper still writes every table.
        """
        lane_idx = thread_idx % Int32(32)
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        count_matrix = self._smem_workspace.tensor(self.helper_count_matrix_region, smem_base)
        totals = self._smem_workspace.tensor(self.helper_totals_region, smem_base)
        scan_input = self._smem_workspace.tensor(self.helper_scan_input_region, smem_base)
        prefix = self._smem_workspace.tensor(self.helper_prefix_region, smem_base)
        warp_totals = self._smem_workspace.tensor(self.helper_warp_totals_region, smem_base)
        loads_in_scan_order = self._smem_workspace.tensor(
            self.helper_totals_by_slot_region, smem_base
        )
        scan_order_experts = self._smem_workspace.tensor(
            self.helper_slot_to_expert_region, smem_base
        )
        base_row = self._smem_workspace.tensor(self.sort_prefix_region, smem_base)

        expert_counts = device_workspace.tensor(self.expert_counts_by_rank_region)
        bucket_rounds = ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        ring_position = (source_rank - local_rank + Int32(self.world_size)) % Int32(self.world_size)
        if cutlass.const_expr(self.wfold):
            # Totals, and into ``base_row`` the counts of the sources ahead of this one in ring order.
            self._fold_count_rows(
                expert_counts, totals, base_row, local_rank, ring_position, lane_idx, warp_idx
            )
        else:
            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if bucket < Int32(self.local_expert_bucket_count):
                    expert_total = Int32(0)
                    for other_rank in cutlass.range_constexpr(self.world_size):
                        other_count = expert_counts[Int32(other_rank), bucket]
                        count_matrix[Int32(other_rank), bucket] = other_count
                        expert_total = expert_total + other_count
                    totals[bucket] = expert_total
        cute.arch.sync_threads()

        if cutlass.const_expr(self.derive_in_warp):
            # Warp 0, lane e = bucket e: its slot (the ranking's rule), then both padded prefixes as the sums of the
            # earlier slots' padded loads. The caller's barrier publishes the bases.
            if warp_idx == Int32(0):
                self._derive_source_bases_in_warp(smem_base, lane_idx)
        else:
            self._rank_experts_by_load(None, smem_base, thread_idx, lane_idx, warp_idx)

            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if scan_entry < Int32(self.local_expert_bucket_count):
                    scan_input[scan_entry] = padded_expert_rows(
                        loads_in_scan_order[scan_entry], self.token_padding_block
                    )
            cute.arch.sync_threads()
            smem_exclusive_prefix(
                scan_input,
                prefix,
                warp_totals,
                self.threads_per_cta,
                thread_idx,
                lane_idx,
                warp_idx,
            )
            cute.arch.sync_threads()

            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if scan_entry < Int32(self.local_expert_bucket_count):
                    expert = scan_order_experts[scan_entry]
                    segment_begin = prefix[scan_entry]
                    if cutlass.const_expr(self.wfold):
                        # Each expert is one scan entry's, so this thread alone reads and rewrites its entry.
                        segment_begin = segment_begin + base_row[expert]
                    else:
                        for earlier in cutlass.range_constexpr(self.world_size - 1):
                            if Int32(earlier) < ring_position:
                                earlier_rank = (local_rank + Int32(earlier)) % Int32(
                                    self.world_size
                                )
                                segment_begin = segment_begin + count_matrix[earlier_rank, expert]
                    base_row[expert] = segment_begin
                    if cutlass.const_expr(self.sort_sf_scatter):
                        self._smem_workspace.tensor(self.sort_expert_data_base_region, smem_base)[
                            expert
                        ] = prefix[scan_entry]

            if cutlass.const_expr(self.sort_sf_scatter):
                # The scale-factor row space: the same scan on the SF padding block, as the helper's sf_expert_base.
                cute.arch.sync_threads()
                for bucket_round in cutlass.range_constexpr(bucket_rounds):
                    scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
                    if scan_entry < Int32(self.local_expert_bucket_count):
                        scan_input[scan_entry] = padded_expert_rows(
                            loads_in_scan_order[scan_entry], self.sf_padding_block
                        )
                cute.arch.sync_threads()
                smem_exclusive_prefix(
                    scan_input,
                    prefix,
                    warp_totals,
                    self.threads_per_cta,
                    thread_idx,
                    lane_idx,
                    warp_idx,
                )
                cute.arch.sync_threads()
                for bucket_round in cutlass.range_constexpr(bucket_rounds):
                    scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
                    if scan_entry < Int32(self.local_expert_bucket_count):
                        self._smem_workspace.tensor(self.sort_expert_sf_base_region, smem_base)[
                            scan_order_experts[scan_entry]
                        ] = prefix[scan_entry]

    @cute.jit
    def _preload_source_sf_words(
        self,
        device_workspace: DeviceWorkspace,
        buckets: cute.Tensor,
        source_rank: Int32,
        thread_idx: Int32,
    ) -> cute.Tensor:
        """``sf_preload``: issue this thread's routes' scale-factor word loads (the copy's first loads) early.

        Route ``r`` of this thread loads its token's word row into entries ``[r * words, (r + 1) * words)``; a route
        that is not this rank's keeps zeros and is never read. A word not landed yet reads zero, which sends the copy
        to its reload loop.
        """
        word_count = self.sf_word_count
        route_rounds = ceil_div(self.routes_per_rank, self.threads_per_cta)
        inbox_base = Int64(device_workspace.ptr(self.sf_word_inbox_region).toint())
        dense_row_begin = source_rank * Int32(self.max_tokens_per_rank)
        words = cute.make_rmem_tensor((route_rounds * word_count,), cutlass.Int64)
        for route_round in cutlass.range_constexpr(route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            for word in cutlass.range_constexpr(word_count):
                words[route_round * word_count + word] = Int64(0)
            if buckets[route_round] != Int32(self.trash_bucket_index):
                word_row = inbox_base + Int64(dense_row_begin + route // Int32(self.topk)) * Int64(
                    word_count * 8
                )
                for pair in cutlass.range_constexpr(word_count // 2):
                    (
                        words[route_round * word_count + 2 * pair],
                        words[route_round * word_count + 2 * pair + 1],
                    ) = _ld_relaxed_sys_v2_b64(word_row + Int64(pair * 16))
        return words

    @cute.jit
    def _derive_source_bases_in_warp(self, smem_base: cute.Pointer, lane_idx: Int32) -> None:
        """``derive_warp``: one warp's form of the ranking and the two padded scans of ``_derive_source_bases``.

        Lane ``e`` holds bucket ``e``'s total and the counts of the sources ahead of this one (``wfold`` left both in
        SMEM). Its slot follows ``_rank_experts_by_index`` or ``_rank_by_counting_in_warp``; its data and scale-factor
        segment begins are the sums of the padded loads of the buckets in earlier slots, which is the exclusive scan
        the CTA-wide form takes over the slot order.
        """
        buckets = self.local_expert_bucket_count
        totals = self._smem_workspace.tensor(self.helper_totals_region, smem_base)
        base_row = self._smem_workspace.tensor(self.sort_prefix_region, smem_base)
        own_load = Int32(0)
        own_ahead = Int32(0)
        if lane_idx < Int32(buckets):
            own_load = totals[lane_idx]
            own_ahead = base_row[lane_idx]
        own_slot = lane_idx
        if cutlass.const_expr(not self.static_expert_order):
            own_slot = Int32(0)
            for other in cutlass.range_constexpr(buckets):
                other_load = Int32(cute.arch.shuffle_sync(own_load, Int32(other)))
                if (other_load > own_load) | ((other_load == own_load) & (Int32(other) < lane_idx)):
                    own_slot = own_slot + Int32(1)
        data_rows = padded_expert_rows(own_load, self.token_padding_block)
        sf_rows = padded_expert_rows(own_load, self.sf_padding_block)
        data_begin = Int32(0)
        sf_begin = Int32(0)
        for other in cutlass.range_constexpr(buckets):
            other_slot = Int32(cute.arch.shuffle_sync(own_slot, Int32(other)))
            other_data = Int32(cute.arch.shuffle_sync(data_rows, Int32(other)))
            other_sf = Int32(cute.arch.shuffle_sync(sf_rows, Int32(other)))
            if other_slot < own_slot:
                data_begin = data_begin + other_data
                sf_begin = sf_begin + other_sf
        if lane_idx < Int32(buckets):
            base_row[lane_idx] = data_begin + own_ahead
            if cutlass.const_expr(self.sort_sf_scatter):
                self._smem_workspace.tensor(self.sort_expert_data_base_region, smem_base)[
                    lane_idx
                ] = data_begin
                self._smem_workspace.tensor(self.sort_expert_sf_base_region, smem_base)[
                    lane_idx
                ] = sf_begin

    @cute.jit
    def _place_routes_in_order(
        self,
        smem_base: cute.Pointer,
        buckets: cute.Tensor,
        offsets: cute.Tensor,
        thread_idx: Int32,
    ) -> None:
        """Each route's offset inside its bucket = the number of this source's earlier routes in that bucket
        (``pusher_sf``), and the histogram = the bucket totals, as the atomic placement would count them.

        Route ``round * threads + warp * 32 + lane`` is ranked by (round, warp, lane): ``match.any`` gives the rank
        among the warp's lanes, and an exclusive scan over the (round, warp) counts of each bucket gives the rank of
        the warp's first route. Any reader of the same top-k plane derives the same offsets, which is what lets the
        pushers place scale-factor rows without reading ``gather_index``.
        """
        warp_count = self.threads_per_cta // 32
        lane_idx = thread_idx % Int32(32)
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        histogram = self._smem_workspace.tensor(self.sort_histogram_region, smem_base)
        table = self._smem_workspace.tensor(self.sort_rank_table_region, smem_base)
        route_rounds = self.route_rounds
        table_entries = self.pusher_sf_rank_table_entries
        flat_table = cute.make_tensor(table.iterator, cute.make_layout((table_entries,)))
        for entry_round in cutlass.range_constexpr(ceil_div(table_entries, self.threads_per_cta)):
            entry = Int32(entry_round * self.threads_per_cta) + thread_idx
            if entry < Int32(table_entries):
                flat_table[entry] = Int32(0)
        cute.arch.sync_threads()

        lanes_below = (Int32(1) << lane_idx) - Int32(1)
        within_warp = cute.make_rmem_tensor((route_rounds,), cutlass.Int32)
        for route_round in cutlass.range_constexpr(route_rounds):
            peers = _match_any_b32(buckets[route_round])
            within_warp[route_round] = Int32(cute.arch.popc(peers & lanes_below))
            if within_warp[route_round] == Int32(0):
                table[Int32(route_round), warp_idx, buckets[route_round]] = Int32(
                    cute.arch.popc(peers)
                )
        cute.arch.sync_threads()

        for bucket_round in cutlass.range_constexpr(
            ceil_div(self.histogram_bucket_count, self.threads_per_cta)
        ):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.histogram_bucket_count):
                running = Int32(0)
                for route_round in cutlass.range_constexpr(route_rounds):
                    for warp in cutlass.range_constexpr(warp_count):
                        count = table[Int32(route_round), Int32(warp), bucket]
                        table[Int32(route_round), Int32(warp), bucket] = running
                        running = running + count
                histogram[bucket] = running
        cute.arch.sync_threads()

        for route_round in cutlass.range_constexpr(route_rounds):
            offsets[route_round] = (
                table[Int32(route_round), warp_idx, buckets[route_round]] + within_warp[route_round]
            )

    @cute.jit
    def _route_bucket(
        self, index_slab: cute.Tensor, route: Int32, local_expert_begin: Int32
    ) -> Int32:
        """The sort's bucket of one route of a source's top-k plane (the trash bucket past the plane)."""
        bucket = Int32(self.trash_bucket_index)
        if route < Int32(self.routes_per_rank):
            local_expert = (
                index_slab[route // Int32(self.topk), route % Int32(self.topk)] - local_expert_begin
            )
            if cutlass.Uint32(local_expert) < cutlass.Uint32(self.experts_per_rank):
                bucket = Int32(local_expert)
        return bucket

    @cute.jit
    def _derive_expert_bases_from_totals(self, smem_base: cute.Pointer, thread_idx: Int32) -> None:
        """The experts' scale-factor bases from the totals in ``helper_totals``, into ``sort_expert_sf_base``.

        The helper's load ranking and padded scale-factor prefix on the same totals, so every base equals the
        helper's (the pushers address canonical rows only, so the data-row prefix is not needed).
        """
        lane_idx = thread_idx % Int32(32)
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        scan_input = self._smem_workspace.tensor(self.helper_scan_input_region, smem_base)
        prefix = self._smem_workspace.tensor(self.helper_prefix_region, smem_base)
        warp_totals = self._smem_workspace.tensor(self.helper_warp_totals_region, smem_base)
        loads_in_scan_order = self._smem_workspace.tensor(
            self.helper_totals_by_slot_region, smem_base
        )
        scan_order_experts = self._smem_workspace.tensor(
            self.helper_slot_to_expert_region, smem_base
        )
        bucket_rounds = ceil_div(self.local_expert_bucket_count, self.threads_per_cta)

        self._rank_experts_by_load(None, smem_base, thread_idx, lane_idx, warp_idx)

        for padding_block, region_name in (
            (self.sf_padding_block, self.sort_expert_sf_base_region),
        ):
            column = self._smem_workspace.tensor(region_name, smem_base)
            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if scan_entry < Int32(self.local_expert_bucket_count):
                    scan_input[scan_entry] = padded_expert_rows(
                        loads_in_scan_order[scan_entry], padding_block
                    )
            cute.arch.sync_threads()
            smem_exclusive_prefix(
                scan_input,
                prefix,
                warp_totals,
                self.threads_per_cta,
                thread_idx,
                lane_idx,
                warp_idx,
            )
            cute.arch.sync_threads()
            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                scan_entry = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if scan_entry < Int32(self.local_expert_bucket_count):
                    column[scan_order_experts[scan_entry]] = prefix[scan_entry]
            cute.arch.sync_threads()

    @cute.jit
    def _run_pusher_sf(
        self,
        device_workspace: DeviceWorkspace,
        local_rank: Int32,
        smem_base: cute.Pointer,
        pusher_idx: Int32,
        thread_idx: Int32,
    ) -> None:
        """Write the canonical scale-factor rows of the experts this pusher owns, in place of the refine
        (``pusher_sf``).

        Pusher ``p`` owns local experts ``p, p + P, ...``. Once every source's top-k plane has landed it walks the
        planes in the sorts' pool order (sources in ring order from this rank, routes in route order, which is where
        ``_place_routes_in_order`` and the segment bases put them), so the ``i``-th route of an owned expert is
        that expert's pool row ``data_base + i`` and canonical row ``sf_base + i``. The same walk counts every local
        expert, and the helper's ranking and prefixes on those totals give the bases: nothing waits for the sorts.
        The expert's source rows land in SMEM in pool order; then each 128-row block is written whole, thread ``t``
        holding the row whose word sits at position ``t`` of every atom, so a warp's stores are 128 contiguous
        bytes. The owner counts the expert once in ``fc1_sf_ready``; the main kernel's TMA-B waits for that.
        """
        warp_count = self.threads_per_cta // 32
        lane_idx = thread_idx % Int32(32)
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        chunks = self.pusher_sf_chunks_per_source
        chunks_per_warp = self.pusher_sf_chunks_per_warp
        owned_count = self.pusher_sf_owned_experts
        trash = Int32(self.trash_bucket_index)

        iket.range_push("pusher_sf.wait_topk")
        if thread_idx < Int32(self.world_size):
            spin_wait(
                device_workspace.ptr(self.topk_ready_region) + thread_idx,
                lambda value: value == Int32(self.topk_ready_target),
                scope="sys",
            )
        totals = self._smem_workspace.tensor(self.helper_totals_region, smem_base)
        warp_counts = self._smem_workspace.tensor(self.pusher_sf_warp_counts_region, smem_base)
        for bucket_round in cutlass.range_constexpr(
            ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        ):
            bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if bucket < Int32(self.local_expert_bucket_count):
                totals[bucket] = Int32(0)
        # The barrier also ends the pusher's SMEM lifetime: its publish waited for every bulk copy to drain.
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_sf_seen_gt)
        iket.range_pop()

        iket.range_push("pusher_sf.walk")
        # Warp w walks pool-order chunks [w * chunks_per_warp, (w + 1) * chunks_per_warp): chunk g is chunk
        # g % chunks of the source at ring position g // chunks. Every index is loaded before any is used.
        index_inbox = device_workspace.tensor(self.topk_index_inbox_region)
        local_expert_begin = local_rank * Int32(self.experts_per_rank)
        lanes_below = (Int32(1) << lane_idx) - Int32(1)
        walk_buckets = cute.make_rmem_tensor((chunks_per_warp,), cutlass.Int32)
        for step in cutlass.range_constexpr(chunks_per_warp):
            walk_buckets[step] = trash
            pool_chunk = warp_idx * Int32(chunks_per_warp) + Int32(step)
            if pool_chunk < Int32(self.pusher_sf_chunks):
                source_rank = (local_rank + pool_chunk // Int32(chunks)) % Int32(self.world_size)
                walk_buckets[step] = self._route_bucket(
                    index_inbox[source_rank, None, None],
                    (pool_chunk % Int32(chunks)) * Int32(32) + lane_idx,
                    local_expert_begin,
                )
        owned_running = cute.make_rmem_tensor((owned_count,), cutlass.Int32)
        for owned in cutlass.range_constexpr(owned_count):
            owned_running[owned] = Int32(0)
        for step in cutlass.range_constexpr(chunks_per_warp):
            if walk_buckets[step] != trash:
                cute.arch.atomic_add(
                    totals.iterator + walk_buckets[step], Int32(1), sem="relaxed", scope="cta"
                )
            for owned in cutlass.range_constexpr(owned_count):
                expert = pusher_idx + Int32(owned * self.pusher_cta_count)
                owned_running[owned] = owned_running[owned] + Int32(
                    cute.arch.popc(cute.arch.vote_ballot_sync(walk_buckets[step] == expert))
                )
        if lane_idx == Int32(0):
            for owned in cutlass.range_constexpr(owned_count):
                warp_counts[Int32(owned), warp_idx] = owned_running[owned]
        cute.arch.sync_threads()
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_first_claim_gt)
        iket.range_pop()

        iket.range_push("pusher_sf.bases")
        self._derive_expert_bases_from_totals(smem_base, thread_idx)
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_table_gt)
        iket.range_pop()

        iket.range_push("pusher_sf.list")
        source_rows = self._smem_workspace.tensor(self.pusher_sf_source_rows_region, smem_base)
        for owned in cutlass.range_constexpr(owned_count):
            expert = pusher_idx + Int32(owned * self.pusher_cta_count)
            position = Int32(0)
            for earlier_warp in cutlass.range_constexpr(warp_count):
                if Int32(earlier_warp) < warp_idx:
                    position = position + warp_counts[Int32(owned), Int32(earlier_warp)]
            for step in cutlass.range_constexpr(chunks_per_warp):
                mine = walk_buckets[step] == expert
                ballot = Int32(cute.arch.vote_ballot_sync(mine))
                if mine:
                    pool_chunk = warp_idx * Int32(chunks_per_warp) + Int32(step)
                    source_rank = (local_rank + pool_chunk // Int32(chunks)) % Int32(
                        self.world_size
                    )
                    route = (pool_chunk % Int32(chunks)) * Int32(32) + lane_idx
                    source_rows[
                        Int32(owned), position + Int32(cute.arch.popc(ballot & lanes_below))
                    ] = cutlass.Int16(
                        source_rank * Int32(self.max_tokens_per_rank) + route // Int32(self.topk)
                    )
                position = position + Int32(cute.arch.popc(ballot))
        iket.range_pop()

        iket.range_push("pusher_sf.wait_payload")
        if thread_idx == Int32(0):
            spin_wait(
                device_workspace.ptr(self.token_sf_plain_ready_region),
                lambda value: value == Int32(self.payload_ready_target),
                scope="sys",
            )
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_prefix_seen_gt)
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("pusher_sf.blocks")
        group_threads = self.refine_warps_per_group * 32
        group_idx = thread_idx // Int32(group_threads)
        thread_in_group = thread_idx % Int32(group_threads)
        # Thread t holds word t of every atom: row 32 * (t % 4) + t / 4 of the block.
        block_row = Int32(32) * (thread_in_group % Int32(4)) + thread_in_group // Int32(4)
        expert_sf_base = self._smem_workspace.tensor(self.sort_expert_sf_base_region, smem_base)
        plain_sf = self.dense_activation_sf_tensor(device_workspace)
        canonical = self.canonical_activation_sf_tensor(device_workspace)
        run_bytes = self.refine_run_columns * int(self.activation_sf_dtype.width) // 8
        words = cute.make_rmem_tensor((self.refine_run_count, 4), cutlass.Int32)
        for owned in cutlass.range_constexpr(owned_count):
            expert = pusher_idx + Int32(owned * self.pusher_cta_count)
            if expert < Int32(self.experts_per_rank):
                expert_rows = totals[expert]
                block = group_idx
                while block * Int32(self.sf_padding_block) < expert_rows:
                    row = block * Int32(self.sf_padding_block) + block_row
                    if row < expert_rows:
                        source_address = plain_sf[
                            Int32(source_rows[Int32(owned), row]), None
                        ].iterator.toint()
                        for run in cutlass.range_constexpr(self.refine_run_count):
                            loaded = ld_global_v4(source_address + Int64(run * run_bytes))
                            for word in cutlass.range_constexpr(4):
                                words[run, word] = loaded[word]
                        block_address = cute.domain_offset(
                            (
                                expert_sf_base[expert] + block * Int32(self.sf_padding_block),
                                Int32(0),
                            ),
                            canonical,
                        ).iterator.toint()
                        for run in cutlass.range_constexpr(self.refine_run_count):
                            for word in cutlass.range_constexpr(4):
                                if cutlass.const_expr(run * 4 + word < self.refine_total_atoms):
                                    _stg_b32(
                                        Int64(block_address)
                                        + Int64((run * 4 + word) * 512)
                                        + Int64(thread_in_group) * Int64(4),
                                        words[run, word],
                                    )
                    block = block + Int32(self.refine_participant_groups)
        _fence_proxy_async_global()
        cute.arch.sync_threads()
        fc1_sf_ready = device_workspace.ptr(self.fc1_sf_ready_region)
        if thread_idx < Int32(owned_count):
            expert = pusher_idx + thread_idx * Int32(self.pusher_cta_count)
            if expert < Int32(self.experts_per_rank):
                red_add_release_gpu_s32(fc1_sf_ready + expert, Int32(1))
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_group0_first_publish_gt)
        iket.range_pop()

    @cute.jit
    def _run_refine(
        self, device_workspace: DeviceWorkspace, smem_base: cute.Pointer, thread_idx: Int32
    ) -> None:
        """The vendored refine, after the helper's prefixes when the sorts derive their own bases.

        The refine reads the helper's refine block prefix and expert tables once ``metadata_ready`` is complete.
        Without ``sort_local_prefix`` every sort waits for ``prefix_ready`` before it adds to ``metadata_ready``,
        which orders those reads after the helper's writes; with it the sorts do not, so the refine waits itself.
        """
        if cutlass.const_expr(self.refine_local_tables):
            self._run_refine_local_tables(device_workspace, smem_base, thread_idx)
        else:
            if cutlass.const_expr(self.sort_local_prefix):
                if thread_idx == Int32(0):
                    spin_wait(
                        device_workspace.ptr(self.prefix_ready_region),
                        lambda value: value == Int32(1),
                        scope="gpu",
                    )
                    self._stamp(device_workspace, GenphaseCommStampSlot.refine_prefix_seen_gt)
                cute.arch.sync_threads()
            GenphaseTokenComm._run_refine(self, device_workspace, smem_base, thread_idx)

    @cute.jit
    def _run_refine_local_tables(
        self, device_workspace: DeviceWorkspace, smem_base: cute.Pointer, thread_idx: Int32
    ) -> None:
        """The refine on a table it derives from the count rows itself (``refine_local_tables``).

        It waits for every source's count row instead of for the helper's prefixes, and builds the four per-expert
        columns and the block total with the helper's fold, load ranking and padded prefixes (integer steps on the
        same rows, so every entry equals the helper's), then waits for the gather index and the scale factors.
        """
        iket.range_push("refine.wait_counts")
        if thread_idx == Int32(0):
            spin_wait(
                device_workspace.ptr(self.rank_count_ready_region),
                lambda value: value == Int32(self.rank_count_ready_target),
                scope="gpu",
            )
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_prefix_seen_gt)
        cute.arch.sync_threads()
        iket.range_pop()

        iket.range_push("refine.table")
        expert_table, block_total = self._derive_refine_expert_table(
            device_workspace, smem_base, thread_idx
        )
        if thread_idx < Int32(32):
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_table_gt)
        iket.range_pop()

        iket.range_push("refine.wait")
        if thread_idx == Int32(0):
            spin_wait(
                device_workspace.ptr(self.metadata_ready_region),
                lambda value: value == Int32(self.metadata_ready_target),
                scope="gpu",
            )
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_metadata_seen_gt)
            spin_wait(
                device_workspace.ptr(self.token_sf_plain_ready_region),
                lambda value: value == Int32(self.payload_ready_target),
                scope="sys",
            )
            self._stamp(device_workspace, GenphaseCommStampSlot.refine_sf_seen_gt)
        if cutlass.const_expr(self.refine_static_claim):
            # Seed each group's claim one round before its rank: pushers' groups first (they reach the refine
            # first), then the helper's.
            if thread_idx < Int32(self.refine_participant_groups):
                cta_idx_in_cluster, _, cluster_idx = cute.arch.block_idx()
                linear_cta_idx = cluster_idx * Int32(self.launch_cluster_width) + cta_idx_in_cluster
                refiner = linear_cta_idx - Int32(self.pusher_cta_begin)
                if linear_cta_idx == Int32(self.helper_cta_index):
                    refiner = Int32(self.pusher_cta_count)
                self._smem_workspace.tensor(self.refine_claim_region, smem_base)[
                    thread_idx, self.refine_claim_block
                ] = (
                    refiner * Int32(self.refine_participant_groups)
                    + thread_idx
                    - Int32(self.refine_static_stride)
                )
        cute.arch.sync_threads()
        iket.range_pop()
        self._refine_blocks(device_workspace, smem_base, thread_idx, expert_table, block_total)

    @cute.jit
    def _derive_refine_expert_table(
        self, device_workspace: DeviceWorkspace, smem_base: cute.Pointer, thread_idx: Int32
    ):
        """The refine expert table and block total from the W count rows, as the helper derives and publishes them.

        The helper's scratch regions and the refine table can share SMEM, so every value is carried in registers
        across the last barrier before the table is written.
        """
        lane_idx = thread_idx % Int32(32)
        warp_idx = cute.arch.make_warp_uniform(thread_idx // Int32(32))
        totals = self._smem_workspace.tensor(self.helper_totals_region, smem_base)
        scan_input = self._smem_workspace.tensor(self.helper_scan_input_region, smem_base)
        prefix = self._smem_workspace.tensor(self.helper_prefix_region, smem_base)
        warp_totals = self._smem_workspace.tensor(self.helper_warp_totals_region, smem_base)
        loads_in_scan_order = self._smem_workspace.tensor(
            self.helper_totals_by_slot_region, smem_base
        )
        scan_order_experts = self._smem_workspace.tensor(
            self.helper_slot_to_expert_region, smem_base
        )

        expert_counts = device_workspace.tensor(self.expert_counts_by_rank_region)
        bucket_rounds = ceil_div(self.local_expert_bucket_count, self.threads_per_cta)
        if cutlass.const_expr(self.wfold):
            self._fold_count_rows(expert_counts, totals, None, None, None, lane_idx, warp_idx)
        else:
            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                bucket = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if bucket < Int32(self.local_expert_bucket_count):
                    expert_total = Int32(0)
                    for source_rank in cutlass.range_constexpr(self.world_size):
                        expert_total = expert_total + expert_counts[Int32(source_rank), bucket]
                    totals[bucket] = expert_total
        cute.arch.sync_threads()

        self._rank_experts_by_load(None, smem_base, thread_idx, lane_idx, warp_idx)

        # Per slot this thread owns: expert, load, data base, scale-factor base, refine block base.
        held = cute.make_rmem_tensor((bucket_rounds, 5), cutlass.Int32)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            slot = Int32(bucket_round * self.threads_per_cta) + thread_idx
            held[bucket_round, 0] = Int32(0)
            held[bucket_round, 1] = Int32(0)
            if slot < Int32(self.local_expert_bucket_count):
                held[bucket_round, 0] = scan_order_experts[slot]
                held[bucket_round, 1] = loads_in_scan_order[slot]

        block_total = Int32(0)
        for column in cutlass.range_constexpr(3):
            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                slot = Int32(bucket_round * self.threads_per_cta) + thread_idx
                if slot < Int32(self.local_expert_bucket_count):
                    if cutlass.const_expr(column == 0):
                        scan_input[slot] = padded_expert_rows(
                            held[bucket_round, 1], self.token_padding_block
                        )
                    elif cutlass.const_expr(column == 1):
                        scan_input[slot] = padded_expert_rows(
                            held[bucket_round, 1], self.sf_padding_block
                        )
                    else:
                        scan_input[slot] = ceil_div(
                            held[bucket_round, 1], Int32(self.sf_padding_block)
                        )
            cute.arch.sync_threads()
            column_total = smem_exclusive_prefix(
                scan_input,
                prefix,
                warp_totals,
                self.threads_per_cta,
                thread_idx,
                lane_idx,
                warp_idx,
            )
            cute.arch.sync_threads()
            for bucket_round in cutlass.range_constexpr(bucket_rounds):
                slot = Int32(bucket_round * self.threads_per_cta) + thread_idx
                held[bucket_round, 2 + column] = Int32(0)
                if slot < Int32(self.local_expert_bucket_count):
                    held[bucket_round, 2 + column] = prefix[slot]
            if cutlass.const_expr(column == 2):
                block_total = column_total
            cute.arch.sync_threads()

        expert_table = self._smem_workspace.tensor(self.refine_expert_table_region, smem_base)
        for bucket_round in cutlass.range_constexpr(bucket_rounds):
            slot = Int32(bucket_round * self.threads_per_cta) + thread_idx
            if slot < Int32(self.local_expert_bucket_count):
                expert = held[bucket_round, 0]
                expert_table[self.refine_table_data_base, expert] = held[bucket_round, 2]
                expert_table[self.refine_table_sf_base, expert] = held[bucket_round, 3]
                expert_table[self.refine_table_block_base, expert] = held[bucket_round, 4]
                # Padded buckets read as empty so the ownership test rejects them.
                expert_size = Int32(0)
                if expert < Int32(self.experts_per_rank):
                    expert_size = held[bucket_round, 1]
                expert_table[self.refine_table_expert_size, expert] = expert_size
        cute.arch.sync_threads()
        return expert_table, block_total

    @cute.jit
    def _claim_next_block(
        self,
        claim: cute.Tensor,
        expert_table: cute.Tensor,
        work_counter: cute.Pointer,
        block_total: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> Int32:
        """Take the next block and publish everything it implies.

        Only the group's first warp resolves the block, and the barrier that has
        to be here anyway hands the result to the rest. Resolving inside the block
        body instead would have every warp repeat the same ballot and every thread
        the same table lookups to reach one group-uniform answer.

        The fields are assembled in registers and published as one 16-byte store,
        so a reader either sees the whole claim or none of it.

        The owning expert is returned rather than stored with them: only the
        thread that publishes this block's readiness needs it, and that thread is
        in the warp that just resolved it. Widening the claim would cost the
        single-store property for a value no other thread reads.
        """
        owning_expert = Int32(-1)
        if thread_in_group < Int32(32):
            claimed_block = Int32(0)
            if thread_in_group == Int32(0):
                if cutlass.const_expr(self.refine_static_claim):
                    # The group's previous claim plus the number of groups (seeded with the group's rank minus
                    # that number): a fixed round robin, no counter round trip.
                    claimed_block = claim[group_idx, self.refine_claim_block] + Int32(
                        self.refine_static_stride
                    )
                else:
                    claimed_block = Int32(
                        cute.arch.atomic_add(work_counter, Int32(1), sem="relaxed", scope="gpu")
                    )
            # Broadcast rather than staged through shared memory: the ballot below
            # needs the whole warp to agree on the block, and a shuffle gets it
            # there without a second barrier.
            claimed_block = Int32(cute.arch.shuffle_sync(claimed_block, Int32(0)))

            resolved = cute.make_rmem_tensor((self.refine_claim_fields,), cutlass.Int32)
            resolved[self.refine_claim_block] = claimed_block
            resolved[self.refine_claim_data_row] = Int32(0)
            resolved[self.refine_claim_sf_row] = Int32(0)
            resolved[self.refine_claim_live_rows] = Int32(0)
            if claimed_block < block_total:
                block_rows = Int32(self.sf_padding_block)
                owning_expert = self._resolve_block_expert(
                    expert_table, claimed_block, thread_in_group
                )
                rows_before = (
                    claimed_block - expert_table[self.refine_table_block_base, owning_expert]
                ) * block_rows
                expert_size = expert_table[self.refine_table_expert_size, owning_expert]
                data_base = expert_table[self.refine_table_data_base, owning_expert]
                sf_base = expert_table[self.refine_table_sf_base, owning_expert]
                resolved[self.refine_claim_data_row] = data_base + rows_before
                resolved[self.refine_claim_sf_row] = sf_base + rows_before
                resolved[self.refine_claim_live_rows] = cutlass.min(
                    expert_size - rows_before, block_rows
                )

            if thread_in_group == Int32(0):
                claim_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128
                )
                cute.copy(claim_atom, resolved, claim[group_idx, None])
        cute.arch.barrier(barrier_id=group_barrier, number_of_threads=group_threads)
        return owning_expert

    @cute.jit
    def _scatter_block_atoms(
        self,
        device_workspace: DeviceWorkspace,
        smem_base: cute.Pointer,
        sf_row_begin: Int32,
        group_idx: Int32,
        thread_in_group: Int32,
        group_barrier: Int32,
        group_threads: int,
    ) -> None:
        """The vendored scatter, or with ``refine_direct_store`` every thread storing its own words.

        Thread ``t`` owns word ``t`` of every atom of the block (the stage side put that word's source row in
        staging row ``t``), so it reads its row a run at a time and stores each of the run's live atoms' word ``t``
        straight to the pool: the same bytes at the same addresses as the staged bulk stores, without a group
        barrier per run. A proxy fence then orders the generic stores before the TMA loads that read them.
        """
        if cutlass.const_expr(not self.refine_direct_store):
            GenphaseTokenComm._scatter_block_atoms(
                self,
                device_workspace,
                smem_base,
                sf_row_begin,
                group_idx,
                thread_in_group,
                group_barrier,
                group_threads,
            )
        else:
            staging = self._smem_workspace.tensor(self.refine_staging_region, smem_base)
            canonical = self.canonical_activation_sf_tensor(device_workspace)
            sf_vec_size = self.quant_kind.sf_vec_size
            columns_per_run = self.refine_run_columns
            row_address = staging[group_idx, thread_in_group, None].iterator.toint()
            word_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128
            )
            # The whole row is read before any store (a store is an opaque asm statement).
            words = cute.make_rmem_tensor(
                cute.make_layout(
                    (self.refine_atoms_per_stage, self.refine_run_count),
                    stride=(1, self.refine_atoms_per_stage),
                ),
                cutlass.Int32,
            )
            for run in cutlass.range_constexpr(self.refine_run_count):
                # One run is 4 atoms of 4 scale factors: 16 bytes of the staging row, one Int32 word per atom.
                run_words = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Int32,
                        row_address + Int32(run * columns_per_run),
                        AddressSpace.smem,
                        assumed_align=16,
                    ),
                    cute.make_layout((self.refine_atoms_per_stage,)),
                )
                cute.copy(word_atom, run_words, words[None, run])
            for run in cutlass.range_constexpr(self.refine_run_count):
                run_base = cute.domain_offset(
                    (sf_row_begin, Int32(run * columns_per_run * sf_vec_size)), canonical
                ).iterator.toint()
                for atom in cutlass.range_constexpr(self.refine_atoms_per_stage):
                    if cutlass.const_expr(
                        run * self.refine_atoms_per_stage + atom < self.refine_total_atoms
                    ):
                        _stg_b32(
                            Int64(run_base) + Int64(atom * 512) + Int64(thread_in_group) * Int64(4),
                            words[atom, run],
                        )
            _fence_proxy_async_global()

    # Tagged-word exchange (fenceless_exchange)
    # ------------------------------------------------------------------
    #
    # A route travels as one aligned 64-bit word (see `word_tag_shift`) written with a relaxed system-scope store
    # and read with a relaxed system-scope load. Those are morally strong accesses of one naturally aligned 64-bit
    # location, so the reader sees the old word or the new word, never a mix: a word that carries the tag carries
    # this launch's payload. The words are the whole message (nothing else is read on the strength of having seen
    # one), so no fence and no release / acquire pair is needed between sender and receiver.
    #
    # Between launches every slot is zero, so the tag is one constant and no rank's launch count has to match
    # another's. The inbox is zero_on_first_allocate, so the symmetric buffer starts with it zeroed and every
    # barrier-reset fence re-zeroes it; each launch writes every slot of every inbox once, and the slot's one
    # reader clears it right after reading it. A sender cannot write a slot before its reader cleared it in the
    # launch before: the next launch starts on a rank only after the tail barrier, and every rank enters it only
    # after the readers of its inbox (the exchange CTAs) cleared their slots and then published what they derived
    # from them, which its main kernel waits for.

    @cute.jit
    def _pack_word(self, tag: Int32, payload: Int32, high: Int32) -> Int64:
        low = (tag << Int32(self.word_tag_shift)) | (payload & Int32(self.word_payload_mask))
        return (Int64(high) << Int64(32)) | (Int64(low) & Int64(0xFFFFFFFF))

    @cute.jit
    def _word_payload(self, word: Int64) -> Int32:
        return Int32(word & Int64(self.word_payload_mask))

    @cute.jit
    def _word_high(self, word: Int64) -> Int32:
        return Int32(word >> Int64(32))

    @cute.jit
    def _poll_source_words(
        self, device_workspace: DeviceWorkspace, source_rank: Int32, thread_idx: Int32, tag: Int32
    ) -> cute.Tensor:
        """This thread's words (slots ``t, t + threads_per_cta, ...``) of the slab ``source_rank`` sent here.

        Every first load is issued before the first wait so that the waits overlap. Each slot is cleared once it
        holds the tag; the sort publishes what it derived only after that, which orders the clear before the next
        launch's word.
        """
        slab_address = device_workspace.tensor(self.topk_word_inbox_region)[
            source_rank, None
        ].iterator.toint()
        words = cute.make_rmem_tensor((self.route_rounds,), cutlass.Int64)
        for route_round in cutlass.range_constexpr(self.route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            words[route_round] = Int64(0)
            if route < Int32(self.routes_per_rank):
                words[route_round] = ld_relaxed_sys_b64(slab_address + Int64(route) * Int64(8))
        for route_round in cutlass.range_constexpr(self.route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            if route < Int32(self.routes_per_rank):
                word = words[route_round]
                while (
                    Int32((word >> Int64(self.word_tag_shift)) & Int64(self.word_payload_mask))
                    != tag
                ):
                    nanosleep(self.word_poll_sleep_cycles)
                    word = ld_relaxed_sys_b64(slab_address + Int64(route) * Int64(8))
                words[route_round] = word
                st_relaxed_sys_b64(slab_address + Int64(route) * Int64(8), Int64(0))
        return words

    @cute.jit
    def _wire_index(
        self,
        raw_index,
        row: Optional[Int32] = None,
        local_rank: Optional[Int32] = None,
        slot_map: Optional[cute.Pointer] = None,
    ) -> Int32:
        """A caller index in wire form: the invalid marker for anything outside the global expert range, else the
        index (the slot ``_slot_of`` gives routed row ``row`` with ``slot_map_experts``)."""
        wire = Int32(self.invalid_expert_marker)
        if not self._is_unowned_expert(raw_index):
            wire = self._slot_of(raw_index, row, local_rank, slot_map)
        return wire

    @cute.jit
    def _score_bits_view(self, topk_scores: cute.Tensor) -> cute.Tensor:
        """Int32 view of the score plane: a score travels as its exact bits."""
        return cute.make_tensor(
            cute.recast_ptr(topk_scores.iterator, dtype=cutlass.Int32), topk_scores.layout
        )

    @cute.jit
    def _run_tagged_exchange_and_sort(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        smem_base: cute.Pointer,
        peer_rank: Int32,
        thread_idx: Int32,
        slot_map: Optional[cute.Pointer] = None,
    ) -> None:
        """Send peer ``peer_rank`` its tagged words, then place the words that peer sent here."""
        tag = Int32(self.word_present_tag)
        self._run_fenceless_exchange(
            device_workspace,
            peer_rank_ptr_mapper,
            local_rank,
            topk_indices,
            topk_scores,
            peer_rank,
            thread_idx,
            tag,
            slot_map,
        )
        self._run_sort(device_workspace, local_rank, smem_base, peer_rank, thread_idx, tag)

    @cute.jit
    def _run_fenceless_exchange(
        self,
        device_workspace: DeviceWorkspace,
        peer_rank_ptr_mapper: SymmetricBufferDevice,
        local_rank: Int32,
        topk_indices: cute.Tensor,
        topk_scores: Optional[cute.Tensor],
        destination_rank: Int32,
        thread_idx: Int32,
        tag: Int32,
        slot_map: Optional[cute.Pointer] = None,
    ) -> None:
        """Send this rank's whole top-k plane to one peer as tagged words.

        Thread ``t`` reads routes ``t, t + threads_per_cta, ...`` straight from the caller's planes and stores
        each as one word (wire index, tag, score bits) into this rank's slab at the peer. A word is its own ready
        flag: no staging copy, no system fence, no counter.
        """
        iket.range_push("exchange")
        own_slab = device_workspace.tensor(self.topk_word_inbox_region)[local_rank, None]
        peer_slab_address = peer_rank_ptr_mapper.map(own_slab.iterator.toint(), destination_rank)
        if cutlass.const_expr(self.apply_topk_at_fc1):
            score_bits = self._score_bits_view(topk_scores)
        for route_round in cutlass.range_constexpr(self.route_rounds):
            route = Int32(route_round * self.threads_per_cta) + thread_idx
            if route < Int32(self.routes_per_rank):
                token = route // Int32(self.topk)
                slot = route - token * Int32(self.topk)
                high = Int32(0)
                if cutlass.const_expr(self.apply_topk_at_fc1):
                    high = score_bits[token, slot]
                word = self._pack_word(
                    tag,
                    self._wire_index(topk_indices[token, slot], token, local_rank, slot_map),
                    high,
                )
                st_relaxed_sys_b64(peer_slab_address + Int64(route) * Int64(8), word)
        iket.range_pop()


def token_comm_variant(
    token_comm_pdl: bool,
    batched_publish: bool,
    fenceless_exchange: bool = False,
    sort_local_prefix: bool = False,
    refine_local_tables: bool = False,
    refine_direct_store: bool = False,
    sort_sf_scatter: bool = False,
    refine_static_claim: bool = False,
    skip_refine: bool = False,
    rq_scaling_factor: Optional[float] = None,
    pusher_sf: bool = False,
    wfold: bool = False,
    last_publish: bool = False,
    norm_emit: bool = False,
    slot_map_experts: int = 0,
    fenceless_sf: bool = False,
    flpay: bool = False,
) -> type:
    """The ``LeverGenphaseTokenComm`` subclass that runs exactly the given token-comm levers.

    ``rq_scaling_factor`` (not None) turns the route-quant fold on with that routed scaling factor.
    ``slot_map_experts`` (> 0) maps that many logical experts' routes onto redundant slots (``_slot_of``)."""
    # Normalized before the cache, which keys on the call form: (True, False) and
    # (True, False, False) must name the same class.
    return _token_comm_variant_cached(
        bool(token_comm_pdl),
        bool(batched_publish),
        bool(fenceless_exchange),
        bool(sort_local_prefix),
        bool(refine_local_tables),
        bool(refine_direct_store),
        bool(sort_sf_scatter),
        bool(refine_static_claim),
        bool(skip_refine),
        None if rq_scaling_factor is None else float(rq_scaling_factor),
        bool(pusher_sf),
        bool(wfold),
        bool(last_publish),
        bool(norm_emit),
        int(slot_map_experts),
        bool(fenceless_sf),
        bool(flpay),
    )


@functools.lru_cache(maxsize=None)
def _token_comm_variant_cached(
    token_comm_pdl: bool,
    batched_publish: bool,
    fenceless_exchange: bool,
    sort_local_prefix: bool,
    refine_local_tables: bool,
    refine_direct_store: bool,
    sort_sf_scatter: bool,
    refine_static_claim: bool,
    skip_refine: bool,
    rq_scaling_factor: Optional[float] = None,
    pusher_sf: bool = False,
    wfold: bool = False,
    last_publish: bool = False,
    norm_emit: bool = False,
    slot_map_experts: int = 0,
    fenceless_sf: bool = False,
    flpay: bool = False,
) -> type:
    name = (
        "LeverGenphaseTokenComm"
        + ("Pdl" if token_comm_pdl else "")
        + ("BatchedPublish" if batched_publish else "")
        + ("FencelessExchange" if fenceless_exchange else "")
        + ("SortLocalPrefix" if sort_local_prefix else "")
        + ("RefineLocalTables" if refine_local_tables else "")
        + ("RefineDirectStore" if refine_direct_store else "")
        + ("SortSfScatter" if sort_sf_scatter else "")
        + ("RefineStaticClaim" if refine_static_claim else "")
        + ("SkipRefine" if skip_refine else "")
        + ("RqFold" if rq_scaling_factor is not None else "")
        + ("PusherSf" if pusher_sf else "")
        + ("Wfold" if wfold else "")
        + ("LastPublish" if last_publish else "")
        + ("NormEmit" if norm_emit else "")
        + (f"SlotMap{slot_map_experts}" if slot_map_experts else "")
        + ("FencelessSf" if fenceless_sf else "")
        + ("Flpay" if flpay else "")
    )
    attrs = {
        "__module__": __name__,
        "token_comm_pdl": token_comm_pdl,
        "batched_publish": batched_publish,
        "fenceless_exchange": fenceless_exchange,
        "sort_local_prefix": sort_local_prefix,
        "refine_local_tables": refine_local_tables,
        "refine_direct_store": refine_direct_store,
        "sort_sf_scatter": sort_sf_scatter,
        "refine_static_claim": refine_static_claim,
        "skip_refine": skip_refine,
        "pusher_sf": pusher_sf,
        "route_quant_fold": rq_scaling_factor is not None,
        "rq_scaling_factor": 1.0 if rq_scaling_factor is None else rq_scaling_factor,
        "wfold": wfold,
        "last_publish": last_publish,
        "norm_emit": norm_emit,
        "slot_map_experts": slot_map_experts,
        "fenceless_sf": fenceless_sf,
        "flpay": flpay,
    }
    return type(name, (LeverGenphaseTokenComm,), attrs)


#: Most 16-byte rounds CTA 0's epilogue threads may take to reset the shared tail space alone.
TAIL_SINGLE_SYNC_MAX_RESET_ROUNDS = 8

#: FC1 cluster tiles prefetched at entry: 58 cluster tiles (91 MB of FC1 weights, 1.26 claim waves of the 46-cluster
#: launch). One-node MB, served side placement: 23 / 35 / 46 / 58 / 69 tiles save 0.7-1.0 / 0.8-1.3 / 1.4-1.9 /
#: 1.4-2.1 / 1.3-1.9 us a layer; 92 tiles stopped helping and 138 hurt (the 126 MiB L2 no longer holds them).
DEFAULT_L2_PREFETCH_FC1_TILES = 58
#: FC1 cluster tiles the generation-phase kernel prefetches into L2 at entry (``l2_prefetch``).
_L2_PREFETCH_FC1_TILES = DEFAULT_L2_PREFETCH_FC1_TILES

#: FC1 cluster tiles prefetched at entry by the bucket-32 kernel from 32 ranks (the 43-cluster launch beside the
#: 40-SM shared-expert side). EP32 8-node MB, served side placement, bitwise: 41 vs 58 tiles -0.38 / -0.45 / -0.51 /
#: -0.17 us a layer at 8 / 16 / 24 / 32 rows a rank (the deeper prefetch lands on the shared expert's weight stream);
#: 16 vs 41 tiles with every rank arriving together: -0.20 / -0.49 / +0.37 us a layer at 16 / 24 / 32 rows; with the
#: served cross-rank arrival skew (2 random ranks a layer 3-6 us late, the shared expert ending before the routed
#: path as in served traces): +0.27 / +0.35 / +0.22, and 24 tiles +0.37 / +0.38 / +0.40, while 58 tiles is flat
#: (-0.04 / -0.01 / +0.15). The served decode waits on the latest rank, so 41 stays.
L2_PREFETCH_W32_FC1_TILES = 41
L2_PREFETCH_W32_MIN_WORLD = 32
L2_PREFETCH_W32_BUCKETS: Tuple[int, ...] = (32,)


def l2_prefetch_fc1_tiles_for(world_size: int, bucket: Optional[int]) -> int:
    """FC1 cluster tiles a launch prefetches: :data:`L2_PREFETCH_W32_FC1_TILES` for the bucket-32 kernel from
    :data:`L2_PREFETCH_W32_MIN_WORLD` ranks, else :data:`DEFAULT_L2_PREFETCH_FC1_TILES`."""
    if world_size >= L2_PREFETCH_W32_MIN_WORLD and bucket in L2_PREFETCH_W32_BUCKETS:
        return L2_PREFETCH_W32_FC1_TILES
    return _L2_PREFETCH_FC1_TILES


#: Most ranks the route-quant fold runs on: one pusher lane a peer (a warp's 32 lanes); at 32 ranks the lane of the
#: local rank also writes the local stage.
RQ_FOLD_MAX_WORLD = 32
#: At 32 ranks the fold runs from this token bucket up: at bucket 32 an exchange CTA routes one row and the fold is
#: slower than the route-quant seat (EP32 MB: side +0.8 us a layer at 24 rows; -0.3..-1.1 at 64..80 rows).
RQ_FOLD_W32_MIN_BUCKET = 64

#: ``refine_local_tables``: the refine derives its expert table from the count rows.
_REFINE_LOCAL_TABLES = True
#: ``refine_direct_store``: the refine stores its atoms' words directly.
_REFINE_DIRECT_STORE = True
#: ``refine_static_claim``: the refine groups take blocks round robin instead of from a counter.
_REFINE_STATIC_CLAIM = True

#: ``derive_warp``: with ``wfold`` and at most 32 local histogram buckets, a sort CTA derives its segment bases in one
#: warp: the load order and both padded prefixes come from warp shuffles in warp 0 instead of the CTA-wide ranking
#: and two CTA-wide scans. The same integer sums in the same order, so every base is bitwise the CTA-wide
#: derivation's, without its CTA barriers.
_DERIVE_WARP = True

#: ``sf_preload``: a ``fenceless_sf`` sort loads its routes' scale-factor words before the count hand-off, once it
#: knows which routes are its own, so their latency hides behind the wait for every source's counts; the copy then
#: starts from the loaded words and reloads only a row that still holds a zero word. The same words land in the same
#: places.
_SF_PRELOAD = True

#: ``sort_sf_scatter`` below :data:`SORT_SF_SCATTER_DEFAULT_MIN_WORLD` ranks: off (a routed row's scale factors land
#: one word in each of its atoms, so a sort CTA issues scattered stores that outweigh the refine hops it saves beyond
#: the smallest buckets).
_SORT_SF_SCATTER = False

#: World size from which ``sort_sf_scatter`` is on: at 32 ranks a sort CTA places one source's few routes (about
#: rows x top-k / 32), so its scale-factor stores cost less than the refine they replace.
SORT_SF_SCATTER_DEFAULT_MIN_WORLD = 32
_SORT_SF_SCATTER_MIN_WORLD: Optional[int] = SORT_SF_SCATTER_DEFAULT_MIN_WORLD


#: Most 32-route chunks one pusher warp walks (W x ceil(max_tokens x topk / 32) / 8). One-node MB, EP4 world with
#: 4/8/16 local experts, served side placement: at two chunks a warp (32-token launches) the pass saves 0.5-4.3 us
#: a layer, bitwise; at four (64-token launches) and more the walk's loads and the experts' padded rows put it
#: behind the refine, so those launches keep the refine.
PUSHER_SF_MAX_CHUNKS_PER_WARP = 2
#: Largest SMEM list of an owner's source rows (owned experts x the sorts' per-expert row bound, Int16).
PUSHER_SF_MAX_LIST_BYTES = 49152
#: Largest sort rank table (route rounds x warps x histogram buckets, Int32) the stable placement stages in SMEM.
PUSHER_SF_MAX_RANK_TABLE_BYTES = 8192
#: ``pusher_sf``: the pushers write the canonical scale-factor rows instead of the refine.
_PUSHER_SF = True

#: ``scheduler_local_sizes``: the main kernel's scheduler folds the count rows itself.
_SCHEDULER_LOCAL_SIZES = True
#: ``scheduler_preclaim``: the die-aware scheduler takes its first FC1 id at entry.
_SCHEDULER_PRECLAIM = True

#: Largest token tile (MMA N) that builds its FC1 scale factors from the plain rows. One-node MB, served side
#: placement: 128-token tiles save 1.0-2.3 us a layer; 256-token tiles lost 2.0-2.7 us.
FC1_SFB_DIRECT_MAX_TOKEN_TILE = 128
#: ``fc1_sfb_direct``: off. The one-node microbenchmark (back-to-back launches) saves about 0.8 us a layer at 64 rows,
#: but in the full model the 128-token-tile decode step is slower with it (DEP4 ruler, 64 rows per rank: +0.37 ms a
#: step), and served DEP8 decode steps at <= 64 rows per rank are slower too.
_FC1_SFB_DIRECT = False

#: Smallest expert-parallel width that takes ``wfold`` (bitwise: integer sums in the same groups). At 32 ranks (4
#: local experts) the folds save 1.6-2.9 us a layer; at 4 ranks (32 local experts) the scheduler warp's 32-expert fold
#: costs more than the walk it replaces.
WFOLD_MIN_WORLD = 32
_WFOLD = True
_WFOLD_MIN_WORLD = WFOLD_MIN_WORLD


#: World size from which ``last_publish`` is on.
LAST_PUBLISH_DEFAULT_MIN_WORLD = 32
_LAST_PUBLISH_MIN_WORLD: Optional[int] = LAST_PUBLISH_DEFAULT_MIN_WORLD

#: World size from which ``gate_poll`` is on (EP8 and wider: a small exact gain at EP8 too).
GATE_POLL_DEFAULT_MIN_WORLD = 8
#: Nanoseconds between the TMA-B warp's polls of the FC1 scale-factor readiness and of the FC2 dependency counter
#: under ``gate_poll`` (the plain kernel sleeps 150 and 500).
GATE_POLL_NS = (0, 0)
_GATE_POLL_MIN_WORLD: Optional[int] = GATE_POLL_DEFAULT_MIN_WORLD

#: World size from which ``fc2_kslice`` is on.
FC2_KSLICE_DEFAULT_MIN_WORLD = 32
_FC2_KSLICE_MIN_WORLD: Optional[int] = FC2_KSLICE_DEFAULT_MIN_WORLD

#: World size from which ``gather_first`` is on.
GATHER_FIRST_DEFAULT_MIN_WORLD: Optional[int] = 32
#: Launch buckets (rows a rank) that take ``gather_first``: the bucket it is measured faster at.
GATHER_FIRST_DEFAULT_BUCKETS: Tuple[int, ...] = (32,)
_GATHER_FIRST_MIN_WORLD: Optional[int] = GATHER_FIRST_DEFAULT_MIN_WORLD
_GATHER_FIRST_BUCKETS: Optional[frozenset] = frozenset(GATHER_FIRST_DEFAULT_BUCKETS)

#: First k-tile stages ``gather_first`` hands over before the scale-factor gate.
GATHER_FIRST_DEFAULT_DEPTH = 1
_GATHER_FIRST_DEPTH = GATHER_FIRST_DEFAULT_DEPTH

#: World size from which ``sf_words_early`` is on.
SF_WORDS_EARLY_DEFAULT_MIN_WORLD: Optional[int] = 32
#: Launch buckets (rows a rank) that take ``sf_words_early``: those ``fenceless_sf`` runs at.
SF_WORDS_EARLY_DEFAULT_BUCKETS: Tuple[int, ...] = (32,)
_SF_WORDS_EARLY_MIN_WORLD: Optional[int] = SF_WORDS_EARLY_DEFAULT_MIN_WORLD
_SF_WORDS_EARLY_BUCKETS: frozenset = frozenset(SF_WORDS_EARLY_DEFAULT_BUCKETS)
#: ``sf_words_early`` sends the words before the activation rows (``first``), not after them.
_SF_WORDS_EARLY_FIRST = True

#: ``fc2_stsm``: the FC2 epilogue stages the BF16 combine rows with stmatrix.
_FC2_STSM = True

#: World size from which ``fenceless_sf`` is on.
FENCELESS_SF_DEFAULT_MIN_WORLD: Optional[int] = 32
#: Launch buckets (rows a rank) that take ``fenceless_sf``: at 32 ranks it is faster than the plain plane at bucket 32
#: and slower at 64 and above.
FENCELESS_SF_DEFAULT_BUCKETS: Tuple[int, ...] = (32,)
_FENCELESS_SF_MIN_WORLD: Optional[int] = FENCELESS_SF_DEFAULT_MIN_WORLD
_FENCELESS_SF_BUCKETS: Optional[frozenset] = frozenset(FENCELESS_SF_DEFAULT_BUCKETS)


#: World size from which the activation rows travel as fenceless words (``flpay``), or None: off.
_FLPAY_MIN_WORLD: Optional[int] = None


def flpay_runs_at(world_size: int) -> bool:
    """Whether this process may run ``flpay`` at ``world_size``; the token communication's layout carries the payload
    inbox only then."""
    return _FLPAY_MIN_WORLD is not None and world_size >= _FLPAY_MIN_WORLD


#: Launch buckets (rows a rank) that take ``idle_slot_skip``. At 32 ranks with 6 slots a rank the plan's bucket-32
#: maps leave one or two slots of almost every rank without rows; bucket 64 routes every copy. Only the entry L2
#: prefetch changes, so the results are bit for bit the same; with 6 slots a rank and two of them without rows at
#: bucket 32 the prefetch then warms the routed slots instead (about 1 us a layer at 16 and 24 rows a rank on four
#: ranks).
IDLE_SLOT_SKIP_DEFAULT_BUCKETS: Tuple[int, ...] = (32,)
_IDLE_SLOT_SKIP_BUCKETS: frozenset = frozenset(IDLE_SLOT_SKIP_DEFAULT_BUCKETS)


def idle_slot_skip_decline_reason(
    *, l2_prefetch_fc1_tiles: int, slot_map_experts: int, local_slots: int
) -> Optional[str]:
    """Why a generation-phase kernel cannot take ``idle_slot_skip``, or None.

    The lever narrows the entry FC1 L2 prefetch (``l2_prefetch``) to the local slots the launch's slot map names, so
    it needs that prefetch, redundant expert slots (without them the map names every slot) and a slot mask that fits
    one 32-bit word.
    """
    if l2_prefetch_fc1_tiles <= 0:
        return "no entry FC1 L2 prefetch"
    if slot_map_experts <= 0:
        return "no redundant expert slots"
    if local_slots > 32:
        return f"{local_slots} local slots do not fit one mask word"
    return None


def flpay_decline_reason(token_comm: GenphaseTokenComm, *, fenceless_sf: bool) -> Optional[str]:
    """Why ``token_comm`` cannot take ``flpay``, or None."""
    if not fenceless_sf:
        return "the scale-factor rows do not travel as fenceless words (no fenceless_sf)"
    if not token_comm.payload_word_inbox_registered:
        return "the workspace layout carries no payload inbox"
    if 32 % token_comm.topk != 0:
        return f"top-{token_comm.topk} does not divide a warp (the sorts mark tokens per warp)"
    if token_comm.threads_per_cta < 64:
        return "a pusher CTA has no warp besides the publishing one"
    if token_comm.token_mask_words > 32:
        return f"{token_comm.max_tokens_per_rank} rows a rank (one lane holds 32 rows of a source's mask)"
    if token_comm.payload_word_count % 2 != 0:
        return f"{token_comm.payload_word_count} payload words a row"
    return None


def fenceless_sf_decline_reason(
    *,
    sort_sf_scatter: bool,
    fenceless_exchange: bool,
    norm_emit: bool,
    route_quant_fold: bool,
    pusher_sf: bool,
    skip_refine: bool,
) -> Optional[str]:
    """Why a generation-phase kernel cannot take ``fenceless_sf``, or None."""
    if not sort_sf_scatter:
        return "the sorts do not write the scale factors (no sort_sf_scatter)"
    if not fenceless_exchange:
        return "no fenceless exchange"
    if norm_emit:
        return "the routing norm pushes the payload"
    if route_quant_fold:
        return "the route-quant fold pushes the payload"
    if pusher_sf or skip_refine:
        return "another lever writes the scale factors"
    return None


#: Most ranks the routing norm sends to (one lane of a warp a peer): ``kAddRmsNormEmitMaxWorld`` of the norm.
NORM_EMIT_MAX_WORLD = 32


def norm_emit_decline_reason(
    *,
    norm_emit: bool,
    fenceless_exchange: bool,
    route_quant_fold: bool,
    apply_topk_at_fc1: bool,
    world_size: int,
) -> Optional[str]:
    """Why a kernel cannot take ``norm_emit``, or None (also None when it is not asked for)."""
    if not norm_emit:
        return None
    if not fenceless_exchange:
        return "the norm sends tagged words, which only the fenceless exchange reads"
    if route_quant_fold:
        return "the route-quant fold routes in the token communication"
    if apply_topk_at_fc1:
        return "the words carry no scores (the top-k weights apply in FC1)"
    if not 1 <= world_size <= NORM_EMIT_MAX_WORLD:
        return f"{world_size} ranks (the norm sends to at most {NORM_EMIT_MAX_WORLD})"
    return None


def norm_emit_stand_in_refused(kernel) -> bool:
    """Whether ``kernel``'s token communication is a fenceless form whose receivers read words that a routing norm
    does not send (``fenceless_sf``, ``flpay``). One launch can mix ranks whose norm sent the stage with ranks whose
    token communication sends it, so no norm may stand in for such a form on any rank, and a geometry an earlier
    launch advertised for its workspace no longer holds."""
    comm = getattr(kernel, "token_comm", None)
    return bool(
        isinstance(comm, LeverGenphaseTokenComm)
        and comm.fenceless_exchange
        and (comm.fenceless_sf or comm.flpay)
    )


def norm_emit_geometry(kernel) -> Optional[Tuple[int, ...]]:
    """What the routing norm addresses to send a launch's stage the way ``kernel``'s token communication would, as
    byte offsets into its symmetric (shared) workspace and the exchange's constants, or None when the kernel's
    token communication is not the fenceless form the norm can stand in for.

    ``(inbox, inbox_source_stride, act, act_source_stride, act_row_bytes, sf, sf_source_stride, sf_row_bytes, world,
    topk, experts_per_rank, experts, rows, tag_word)``: source ``s``'s slab of the word inbox starts at
    ``inbox + s * inbox_source_stride`` (8-byte words, slot ``row * topk + k``), its E2M1 and block-scale rows at
    ``act + s * act_source_stride + row * act_row_bytes`` (and the same for ``sf``).
    """
    comm = getattr(kernel, "token_comm", None)
    workspace = getattr(kernel, "_device_workspace", None)
    if (
        not isinstance(comm, LeverGenphaseTokenComm)
        or workspace is None
        or not comm.fenceless_exchange
    ):
        return None
    if (
        comm.route_quant_fold
        or comm.apply_topk_at_fc1
        or comm.topk_index_dtype is not cutlass.Int32
        or norm_emit_stand_in_refused(kernel)
    ):
        return None
    act_row_bytes = comm.plain_activation_row_elements * int(comm.activation_dtype.width) // 8
    sf_row_bytes = comm.plain_activation_sf_row_elements * int(comm.activation_sf_dtype.width) // 8
    return (
        int(workspace.offset(comm.topk_word_inbox_region)),
        int(comm.routes_per_rank * 8),
        int(workspace.offset(comm.plain_activation_region)),
        int(comm.max_tokens_per_rank * act_row_bytes),
        int(act_row_bytes),
        int(workspace.offset(comm.plain_activation_sf_region)),
        int(comm.max_tokens_per_rank * sf_row_bytes),
        int(sf_row_bytes),
        int(comm.world_size),
        int(comm.topk),
        int(comm.experts_per_rank),
        int(comm.expert_count),
        int(comm.max_tokens_per_rank),
        int(comm.word_present_tag) << int(comm.word_tag_shift),
    )


class SingleSyncTailBarrier(NvlinkBarrier):
    """The tail's NVLink publish without a grid sync of its own.

    Runs with :class:`SingleCtaSharedResetWorkspace`: CTA 0, the only publisher, reset the shared tail space itself,
    and the CTA barrier ``arrive_and_wait`` opens with orders that reset before the publish. The tail's first grid
    sync already ordered every CTA's epilogue before the reset.
    """

    @cute.jit
    def assign_device_members(self, workspace: DeviceWorkspace, peer_rank_ptr_mapper) -> None:
        # The vendored method with its base call made explicit: a zero-argument super() in a cute.jit method resolves
        # from the instance's class, which for this subclass is the vendored method itself.
        SoftwareGridSync.assign_device_members(self, workspace)
        self._phase_counter = workspace.ptr(self.phase_counter_region)
        self._signal = workspace.ptr(self.signal_region)
        self._peer_rank_ptr_mapper = peer_rank_ptr_mapper

    @cute.jit
    def arrive_and_wait(
        self,
        participating_threads: int,
        actual_cta_count: Int32,
        linear_cta_idx: Int32,
        thread_idx_in_group: Int32,
        *,
        prologue_grid_sync: bool,
        epilogue_grid_sync: bool,
    ) -> None:
        NvlinkBarrier.arrive_and_wait(
            self,
            participating_threads,
            actual_cta_count,
            linear_cta_idx,
            thread_idx_in_group,
            prologue_grid_sync=False,
            epilogue_grid_sync=epilogue_grid_sync,
        )


class SingleCtaSharedResetWorkspace(DeviceWorkspace):
    """A device workspace whose shared tail space only the first ``shared_reset_threads`` threads (CTA 0's epilogue
    threads in the main kernel's tail) reset; the local tail space keeps the caller's thread split."""

    shared_reset_threads: int = 0

    @cute.jit
    def reset_tail_space(self, buffer_space, tid: Int32, total_threads: int) -> None:
        if cutlass.const_expr(buffer_space == "shared"):
            if tid < Int32(self.shared_reset_threads):
                DeviceWorkspace.reset_tail_space(self, buffer_space, tid, self.shared_reset_threads)
        else:
            DeviceWorkspace.reset_tail_space(self, buffer_space, tid, total_threads)


def _retarget(component, vendored: type, subclass: type):
    """Make an already-built ``vendored`` component run ``subclass``'s methods; ``subclass`` adds no state."""
    if type(component) is not vendored or not issubclass(subclass, vendored):
        raise TypeError(f"expected a {vendored.__name__}, got {type(component).__name__}")
    component.__class__ = subclass
    return component


class GenphaseLeverMixin:
    """Generation-phase kernel mixin that runs its token communication and mainloop with the enabled levers.

    The class attributes are set per kernel variant, and ``name`` (the compiled-kernel cache key) encodes them.
    """

    weight_evict_first: ClassVar[bool] = False
    token_comm_pdl: ClassVar[bool] = False
    batched_publish: ClassVar[bool] = False
    fenceless_exchange: ClassVar[bool] = False
    sort_local_prefix: ClassVar[bool] = False
    tail_single_sync: ClassVar[bool] = False
    die_aware: ClassVar[bool] = False
    #: The die-aware scheduler's packed SM -> die table, or None for the ``(smid >> 1) & 1`` formula.
    die_table_words: ClassVar[Optional[tuple]] = None
    #: The ``l2_prefetch`` lever (the kernel name encodes it).
    l2_prefetch_fc1_tiles: ClassVar[int] = _L2_PREFETCH_FC1_TILES
    static_expert_order: ClassVar[bool] = _L2_PREFETCH_FC1_TILES > 0
    #: The ``refine_local_tables`` and ``refine_direct_store`` levers (the kernel name encodes them).
    refine_local_tables: ClassVar[bool] = _REFINE_LOCAL_TABLES
    refine_direct_store: ClassVar[bool] = _REFINE_DIRECT_STORE
    #: ``refine_static_claim`` (needs ``refine_local_tables``).
    refine_static_claim: ClassVar[bool] = _REFINE_STATIC_CLAIM
    #: The ``sort_sf_scatter`` lever (needs ``sort_local_prefix``); a variant without the
    #: prerequisite runs without it.
    sort_sf_scatter: ClassVar[bool] = _SORT_SF_SCATTER
    #: ``sort_sf_scatter`` is on from this world size (None: off).
    sort_sf_scatter_min_world: ClassVar[Optional[int]] = _SORT_SF_SCATTER_MIN_WORLD
    #: ``scheduler_local_sizes`` (needs the expert-index order) and ``scheduler_preclaim``
    #: (needs ``die_aware``).
    scheduler_local_sizes: ClassVar[bool] = _SCHEDULER_LOCAL_SIZES
    scheduler_preclaim: ClassVar[bool] = _SCHEDULER_PRECLAIM
    #: ``fc1_sfb_direct``; with it the refine levers and ``sort_sf_scatter`` are off.
    fc1_sfb_direct: ClassVar[bool] = _FC1_SFB_DIRECT
    #: ``pusher_sf``; off where ``pusher_sf_decline_reason`` names a reason (the refine runs).
    pusher_sf: ClassVar[bool] = _PUSHER_SF
    #: The route-quant fold's routed scaling factor (``route_quant_fold``), or None when the fold is off.
    rq_scaling_factor: ClassVar[Optional[float]] = None
    #: ``wfold`` (needs ``sort_local_prefix``, whose sorts and refine run the folds); it also folds
    #: the scheduler's sizes with ``scheduler_local_sizes``.
    wfold: ClassVar[bool] = _WFOLD
    #: ``last_publish`` (needs ``batched_publish``) from this world size (None: off).
    last_publish_min_world: ClassVar[Optional[int]] = _LAST_PUBLISH_MIN_WORLD
    last_publish: ClassVar[bool] = False
    #: ``norm_emit`` (needs ``fenceless_exchange``, not the route-quant fold): set per launch.
    norm_emit: ClassVar[bool] = False
    #: ``gate_poll`` from this world size (None: off); the kernel name carries the poll intervals.
    gate_poll_min_world: ClassVar[Optional[int]] = _GATE_POLL_MIN_WORLD
    gate_poll: ClassVar[bool] = False
    #: ``fc2_kslice`` from this world size (None: off); the kernel name carries ``_fc2kslice``.
    fc2_kslice_min_world: ClassVar[Optional[int]] = _FC2_KSLICE_MIN_WORLD
    #: ``gather_first`` from this world size (None: off); the kernel name carries ``_gfirst``.
    gather_first_min_world: ClassVar[Optional[int]] = _GATHER_FIRST_MIN_WORLD
    #: ``gather_first`` only at these launch buckets (None: every bucket).
    gather_first_buckets: ClassVar[Optional[frozenset]] = _GATHER_FIRST_BUCKETS
    gather_first: ClassVar[bool] = False
    #: Most first k-tile stages ``gather_first`` hands over before the gate; above 1 the kernel name
    #: carries ``_gfd<depth>``.
    gather_first_depth: ClassVar[int] = _GATHER_FIRST_DEPTH
    #: ``sf_words_early`` from this world size (None: off) at these launch buckets, in this order.
    sf_words_early_min_world: ClassVar[Optional[int]] = _SF_WORDS_EARLY_MIN_WORLD
    sf_words_early_buckets: ClassVar[frozenset] = _SF_WORDS_EARLY_BUCKETS
    sf_words_early_first: ClassVar[bool] = _SF_WORDS_EARLY_FIRST
    sf_words_early: ClassVar[bool] = False
    #: ``fc2_stsm``; the kernel name carries ``_fc2stsm``.
    fc2_stsm: ClassVar[bool] = _FC2_STSM
    #: ``fenceless_sf`` from this world size (None: off); the kernel name carries ``_fenceless_sf``.
    fenceless_sf_min_world: ClassVar[Optional[int]] = _FENCELESS_SF_MIN_WORLD
    #: ``fenceless_sf`` only at these launch buckets (None: every bucket).
    fenceless_sf_buckets: ClassVar[Optional[frozenset]] = _FENCELESS_SF_BUCKETS
    fenceless_sf: ClassVar[bool] = False
    #: ``flpay`` (needs ``fenceless_sf``) from this world size (None: off); the kernel name
    #: carries ``_flpay``.
    flpay_min_world: ClassVar[Optional[int]] = _FLPAY_MIN_WORLD
    flpay: ClassVar[bool] = False
    #: Redundant expert slots: the logical expert count the caller's top-k ids name (0: off); the launch then passes
    #: the slot map (``GenphaseTokenComm.slot_map_experts``). Set per kernel variant (the name encodes it).
    slot_map_experts: ClassVar[int] = 0
    #: ``idle_slot_skip`` at these launch buckets; resolved per kernel (``idle_slot_skip``,
    #: where ``idle_slot_skip_decline_reason`` names none): the launch passes ``slot_routed_mask`` and the kernel name
    #: carries ``_idleskip``.
    idle_slot_skip_buckets: ClassVar[frozenset] = _IDLE_SLOT_SKIP_BUCKETS
    idle_slot_skip: ClassVar[bool] = False

    def _phase_interleaved_scheduler_type(self) -> type:
        if self.die_aware:
            return die_aware_scheduler_type(self.die_table_words)
        return super()._phase_interleaved_scheduler_type()

    def _build_device_workspace(self):
        # Levers whose prerequisite is off are dropped first, before the variant or the name reads them.
        if (
            self.sort_sf_scatter_min_world is not None
            and getattr(self, "world_size", 0) >= self.sort_sf_scatter_min_world
        ):
            self.sort_sf_scatter = True
        token_tile = getattr(self, "mma_tiler_mnk", (0, 0, 0))[1]
        self.fc1_sfb_direct = bool(
            self.fc1_sfb_direct and 0 < token_tile <= FC1_SFB_DIRECT_MAX_TOKEN_TILE
        )
        if self.fc1_sfb_direct:
            # No refine runs, so the levers that reshape it (or replace it) have nothing to act on.
            self.sort_sf_scatter = False
            self.refine_local_tables = False
            self.refine_direct_store = False
            self.refine_static_claim = False
        self.sort_sf_scatter = bool(self.sort_sf_scatter and self.sort_local_prefix)
        self.refine_local_tables = bool(self.refine_local_tables and self.sort_local_prefix)
        self.refine_static_claim = bool(self.refine_static_claim and self.refine_local_tables)
        if self.pusher_sf:
            reason = pusher_sf_decline_reason(
                self.token_comm,
                fenceless_exchange=self.fenceless_exchange,
                sort_sf_scatter=self.sort_sf_scatter,
                skip_refine=self.fc1_sfb_direct,
                sort_local_prefix=self.sort_local_prefix,
            )
            if reason is not None:
                logger.info_once(
                    f"MegaMoE genphase: the pusher scale-factor pass is off here ({reason}); the refine runs.",
                    key=f"megamoe_pusher_sf_declined_{reason}",
                )
                self.pusher_sf = False
            else:
                logger.info_once(
                    "MegaMoE genphase: the pushers write the canonical FC1 scale factors in place of the refine.",
                    key="megamoe_pusher_sf_on",
                )
        self.last_publish = bool(
            self.batched_publish
            and self.last_publish_min_world is not None
            and getattr(self, "world_size", 0) >= self.last_publish_min_world
            and getattr(self, "world_size", 0) <= 32
        )
        self.wfold = bool(
            self.wfold
            and self.sort_local_prefix
            and getattr(self, "world_size", 0) >= _WFOLD_MIN_WORLD
        )
        reason = norm_emit_decline_reason(
            norm_emit=self.norm_emit,
            fenceless_exchange=self.fenceless_exchange,
            route_quant_fold=self.rq_scaling_factor is not None,
            apply_topk_at_fc1=bool(getattr(self.token_comm, "apply_topk_at_fc1", False)),
            world_size=getattr(self, "world_size", 0),
        )
        if reason is not None:
            raise ValueError(f"norm_emit: {reason}.")
        self.fenceless_sf = False
        if (
            self.fenceless_sf_min_world is not None
            and getattr(self, "world_size", 0) >= self.fenceless_sf_min_world
            and (
                self.fenceless_sf_buckets is None
                or getattr(self, "max_tokens_per_rank", None) in self.fenceless_sf_buckets
            )
        ):
            reason = fenceless_sf_decline_reason(
                sort_sf_scatter=self.sort_sf_scatter,
                fenceless_exchange=self.fenceless_exchange,
                norm_emit=self.norm_emit,
                route_quant_fold=self.rq_scaling_factor is not None,
                pusher_sf=self.pusher_sf,
                skip_refine=self.fc1_sfb_direct,
            )
            if reason is None and self.token_comm.sf_word_count % 2 != 0:
                # Read only once the levers it needs are on: the words travel in 16-byte pairs.
                reason = f"{self.token_comm.sf_word_count} scale-factor words a row"
            if reason is None:
                self.fenceless_sf = True
                logger.info_once(
                    "MegaMoE genphase: scale-factor rows travel as fenceless words and the sorts copy them as they "
                    "land.",
                    key="megamoe_fenceless_sf_on",
                )
            else:
                logger.info_once(
                    f"MegaMoE genphase: scale-factor rows wait for the payload publication here ({reason}).",
                    key=f"megamoe_fenceless_sf_declined_{reason}",
                )
        self.flpay = False
        if (
            self.flpay_min_world is not None
            and getattr(self, "world_size", 0) >= self.flpay_min_world
        ):
            reason = flpay_decline_reason(self.token_comm, fenceless_sf=self.fenceless_sf)
            if reason is None:
                self.flpay = True
                logger.info_once(
                    "MegaMoE genphase: activation rows travel as fenceless words and the pushers decode them as "
                    "they land.",
                    key="megamoe_flpay_on",
                )
            else:
                logger.info_once(
                    f"MegaMoE genphase: activation rows wait for the payload publication here ({reason}).",
                    key=f"megamoe_flpay_declined_{reason}",
                )
        if (
            self.token_comm_pdl
            or self.batched_publish
            or self.fenceless_exchange
            or self.sort_local_prefix
            or self.refine_direct_store
            or self.fc1_sfb_direct
            or self.rq_scaling_factor is not None
            or self.pusher_sf
        ):
            _retarget(
                self.token_comm,
                GenphaseTokenComm,
                token_comm_variant(
                    self.token_comm_pdl,
                    self.batched_publish,
                    self.fenceless_exchange,
                    self.sort_local_prefix,
                    self.refine_local_tables,
                    self.refine_direct_store,
                    self.sort_sf_scatter,
                    self.refine_static_claim,
                    self.fc1_sfb_direct,
                    self.rq_scaling_factor,
                    self.pusher_sf,
                    self.wfold,
                    self.last_publish,
                    self.norm_emit,
                    self.slot_map_experts,
                    self.fenceless_sf,
                    self.flpay,
                ),
            )
            if self.rq_scaling_factor is not None:
                reason = self.token_comm.rq_fold_decline_reason()
                if reason is not None:
                    raise ValueError(f"route_quant_fold: {reason}.")
        self.sf_words_early = bool(
            self.sf_words_early_min_world is not None
            and getattr(self, "world_size", 0) >= self.sf_words_early_min_world
            and getattr(self, "max_tokens_per_rank", None) in self.sf_words_early_buckets
            and self.fenceless_sf
            and not self.flpay
        )
        if self.sf_words_early:
            self.token_comm.sf_words_first = self.sf_words_early_first
            self.token_comm.sf_words_flush = True
            logger.info_once(
                "MegaMoE genphase: the pushers send the scale-factor words "
                + (
                    "before the activation rows"
                    if self.sf_words_early_first
                    else "after the activation rows"
                )
                + " and send them on at once.",
                key="megamoe_sf_words_early_on",
            )
        if self.sort_local_prefix or self.sort_sf_scatter or self.pusher_sf:
            # The component laid out its SMEM in its constructor, as the vendored class. The lever layout must not
            # outgrow it: the launch and the co-residency of the two kernels are sized from that footprint.
            vendored_bytes = self.token_comm.smem_bytes
            self.token_comm._smem_workspace = self.token_comm._build_smem_workspace()
            if self.token_comm.smem_bytes > vendored_bytes:
                raise ValueError(
                    f"The token-comm levers need {self.token_comm.smem_bytes} B of SMEM, "
                    f"above the vendored {vendored_bytes} B."
                )
        self.scheduler_local_sizes = bool(self.scheduler_local_sizes and self.static_expert_order)
        self.scheduler_preclaim = bool(self.scheduler_preclaim and self.die_aware)
        if self.l2_prefetch_fc1_tiles == _L2_PREFETCH_FC1_TILES > 0:
            # The module's count, not a variant's own (zero when the in-kernel reduce keeps the load order).
            tiles = l2_prefetch_fc1_tiles_for(
                int(getattr(self, "world_size", 0)), getattr(self, "max_tokens_per_rank", None)
            )
            if tiles != self.l2_prefetch_fc1_tiles:
                self.l2_prefetch_fc1_tiles = tiles
                logger.info_once(
                    f"MegaMoE genphase: the entry FC1 L2 prefetch takes {tiles} cluster tiles at this bucket "
                    f"(else {_L2_PREFETCH_FC1_TILES}).",
                    key="megamoe_l2pf_w32_tiles_on",
                )
        self.idle_slot_skip = False
        if getattr(self, "max_tokens_per_rank", None) in self.idle_slot_skip_buckets:
            reason = idle_slot_skip_decline_reason(
                l2_prefetch_fc1_tiles=int(self.l2_prefetch_fc1_tiles),
                slot_map_experts=int(self.slot_map_experts),
                local_slots=int(getattr(self, "local_expert_count", 0)),
            )
            if reason is None:
                # Only which weight lines the TMA-A warp moves into L2 at entry changes; no result reads them.
                self.idle_slot_skip = True
                logger.info_once(
                    "MegaMoE genphase: the entry FC1 L2 prefetch skips the slots the slot map leaves without rows.",
                    key="megamoe_idle_slot_skip_on",
                )
            else:
                logger.info_once(
                    f"MegaMoE genphase: the entry FC1 L2 prefetch keeps every slot here ({reason}).",
                    key=f"megamoe_idle_slot_skip_declined_{reason}",
                )
        if self.tail_single_sync:
            _retarget(self.tail_barrier, NvlinkBarrier, SingleSyncTailBarrier)
        # The kernel drops it where its shape declines (``fc2_kslice_decline_reason``), before it lays out the slice
        # counters.
        fc2_kslice_wanted = bool(
            self.fc2_kslice_min_world is not None
            and getattr(self, "world_size", 0) >= self.fc2_kslice_min_world
        )
        self.fc2_kslice = fc2_kslice_wanted
        workspace = super()._build_device_workspace()
        if self.fc2_kslice:
            logger.info_once(
                "MegaMoE genphase: FC2 tiles wait per K slice of their FC1 inputs.",
                key="megamoe_fc2_kslice_on",
            )
        elif fc2_kslice_wanted:
            reason = self.fc2_kslice_decline_reason()
            logger.info_once(
                f"MegaMoE genphase: FC2 tiles wait for their whole token block here ({reason}).",
                key=f"megamoe_fc2_kslice_declined_{reason}",
            )
        if self.fc2_stsm:
            # The generation-phase kernel always stores FC2 through the BF16 UBLK staging, which takes it.
            logger.info_once(
                "MegaMoE genphase: the FC2 epilogue stages the BF16 combine rows with stmatrix.",
                key="megamoe_fc2_stsm_on",
            )
        if self.tail_single_sync:
            threads = 32 * len(self.epilogue_warp_ids)
            rounds = ceil_div(workspace.tail_reset_bytes("shared") // 16, threads)
            if rounds > TAIL_SINGLE_SYNC_MAX_RESET_ROUNDS:
                raise ValueError(
                    f"tail_single_sync: CTA 0 would take {rounds} rounds to reset the shared tail space "
                    f"(at most {TAIL_SINGLE_SYNC_MAX_RESET_ROUNDS})."
                )
            _retarget(workspace, DeviceWorkspace, SingleCtaSharedResetWorkspace)
            workspace.shared_reset_threads = threads
        return workspace

    @cute.jit
    def _fold_scheduler_sizes(self, sizes: cute.Tensor) -> None:
        """Scheduler warp: wait for every source's count row and fold them into per-expert sizes in SMEM.

        The vendored fold walks the sources one lane per expert; with ``wfold`` lane ``l`` loads source ``l`` (and
        ``l + 32``, ...) and the warp sums each expert with one ``redux.sync`` a round. Integer sums, so every size
        equals the helper's.
        """
        lane_idx = cute.arch.lane_idx()
        if lane_idx == Int32(0):
            spin_wait(
                self._device_workspace.ptr(self.token_comm.rank_count_ready_region),
                lambda value: value == Int32(self.token_comm.rank_count_ready_target),
                scope="gpu",
            )
        cute.arch.sync_warp()
        expert_counts = self._device_workspace.tensor(self.token_comm.expert_counts_by_rank_region)
        if cutlass.const_expr(self.wfold):
            source_rounds = ceil_div(self.world_size, 32)
            # Every load before the first sum, unpredicated: a lane past the last source reads row 0 and adds zero.
            loaded = cute.make_rmem_tensor(
                (self.local_expert_count * source_rounds,), cutlass.Int32
            )
            for expert in cutlass.range_constexpr(self.local_expert_count):
                for source_round in cutlass.range_constexpr(source_rounds):
                    source_rank = Int32(source_round * 32) + lane_idx
                    if cutlass.const_expr(self.world_size % 32 != 0):
                        if source_rank >= Int32(self.world_size):
                            source_rank = Int32(0)
                    loaded[expert * source_rounds + source_round] = expert_counts[
                        source_rank, Int32(expert)
                    ]
            for expert in cutlass.range_constexpr(self.local_expert_count):
                expert_total = Int32(0)
                for source_round in cutlass.range_constexpr(source_rounds):
                    source_count = loaded[expert * source_rounds + source_round]
                    if cutlass.const_expr(self.world_size % 32 != 0):
                        if Int32(source_round * 32) + lane_idx >= Int32(self.world_size):
                            source_count = Int32(0)
                    expert_total = expert_total + Int32(
                        cute.arch.warp_redux_sync(source_count, "add")
                    )
                if lane_idx == Int32(0):
                    sizes[Int32(expert)] = expert_total
        else:
            for expert_round in cutlass.range_constexpr(ceil_div(self.local_expert_count, 32)):
                expert = Int32(expert_round * 32) + lane_idx
                if expert < Int32(self.local_expert_count):
                    expert_total = Int32(0)
                    for source_rank in cutlass.range_constexpr(self.world_size):
                        expert_total = expert_total + expert_counts[Int32(source_rank), expert]
                    sizes[expert] = expert_total
        cute.arch.sync_warp()

    def _build_mainloop_and_smem(self, problem_desc, resolved_impl_desc):
        mainloop, smem_workspace = super()._build_mainloop_and_smem(
            problem_desc, resolved_impl_desc
        )
        if self.weight_evict_first:
            _retarget(
                mainloop, BlockScaledSwapAbFc12MainloopGenSpecialized, EvictFirstWeightMainloop
            )
        if self.sort_sf_scatter:
            mainloop.fc1_sf_ready_sources = self.world_size
        if self.pusher_sf:
            # Each expert's owning pusher counts it once, after the expert's last scale-factor store.
            mainloop.fc1_sf_ready_sources = 1
        if self.fc1_sfb_direct:
            mainloop.fc1_sfb_direct = True
            mainloop.fc1_plain_sf_row_bytes = (
                self.token_comm.plain_activation_sf_row_elements
                * int(self.token_comm.activation_sf_dtype.width)
                // 8
            )
            mainloop.validate_fc1_sfb_direct()
        self.gate_poll = bool(
            self.gate_poll_min_world is not None
            and getattr(self, "world_size", 0) >= self.gate_poll_min_world
        )
        if self.gate_poll:
            mainloop.fc1_sf_ready_poll_ns, mainloop.fc2_dependency_poll_ns = GATE_POLL_NS
        self.gather_first = bool(
            self.gather_first_min_world is not None
            and getattr(self, "world_size", 0) >= self.gather_first_min_world
            and (
                self.gather_first_buckets is None
                or getattr(self, "max_tokens_per_rank", None) in self.gather_first_buckets
            )
            and not self.fc1_sfb_direct
        )
        if self.gather_first:
            mainloop.fc1_gather_first = True
            mainloop.fc1_gather_first_depth = self.gather_first_depth
            logger.info_once(
                "MegaMoE genphase: the FC1 gather of a tile's first k-tile runs ahead of its scale-factor gate.",
                key="megamoe_gather_first_on",
            )
        return mainloop, smem_workspace

    def name(self) -> str:
        suffixes = (
            ("_weight_evict_first", self.weight_evict_first),
            ("_token_comm_pdl", self.token_comm_pdl),
            ("_batched_publish", self.batched_publish),
            ("_fenceless_exchange", self.fenceless_exchange),
            ("_sort_local_prefix", self.sort_local_prefix),
            ("_tail_single_sync", self.tail_single_sync),
            ("_refine_local_tables", self.refine_local_tables),
            ("_refine_direct_store", self.refine_direct_store),
            ("_refine_static_claim", self.refine_static_claim),
            ("_sort_sf_scatter", self.sort_sf_scatter),
            ("_fc1_sfb_direct", self.fc1_sfb_direct),
            ("_pusher_sf", self.pusher_sf),
            (
                f"_rq_fold_{float(self.rq_scaling_factor or 0.0).hex()}",
                self.rq_scaling_factor is not None,
            ),
            ("_bcast", self.rq_scaling_factor is not None and self.token_comm.rq_push_broadcast),
            ("_sched_local_sizes", self.scheduler_local_sizes),
            ("_sched_preclaim", self.scheduler_preclaim),
            ("_wfold", self.wfold),
            ("_last_publish", self.last_publish),
            ("_norm_emit", self.norm_emit),
            (f"_slotmap{self.slot_map_experts}", self.slot_map_experts > 0),
            ("_fenceless_sf", self.fenceless_sf),
            ("_flpay", self.flpay),
            (f"_die_aware_{die_table_tag(self.die_table_words)}", self.die_aware),
            ("_idleskip", self.idle_slot_skip),
            ("_gfirst", self.gather_first),
            (f"_gfd{self.gather_first_depth}", self.gather_first and self.gather_first_depth > 1),
            ("_sfwe", self.sf_words_early and self.sf_words_early_first),
            ("_sfwa", self.sf_words_early and not self.sf_words_early_first),
            ("_sfpre", self.fenceless_sf and _SF_PRELOAD),
            (
                "_pstripe",
                self.rq_scaling_factor is None
                and not self.norm_emit
                and isinstance(self.token_comm, LeverGenphaseTokenComm),
            ),
            (
                "_dwarp",
                self.sort_local_prefix
                and isinstance(self.token_comm, LeverGenphaseTokenComm)
                and self.token_comm.derive_in_warp,
            ),
        )
        return super().name() + "".join(suffix for suffix, enabled in suffixes if enabled)
