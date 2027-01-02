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
"""Cluster-scoped mbarrier waits and TMEM accumulator handoffs for tcgen05 kernels."""

from dataclasses import dataclass, fields, replace
from typing import Any, Optional

import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm as _nvvm
from cutlass.cutlass_dsl import Boolean, Int32, dsl_user_op
from cutlass.experimental import primitives as prims


@cute.jit
def mbarrier_wait_relaxed_cluster(mbar_ptr: cute.Pointer, phase: Int32) -> None:
    """Wait for completion at cluster scope without acquiring shared memory."""
    phase_complete = prims.mbarrier_try_wait_parity(
        mbar_ptr, phase, scope=prims.MBarrierScope.CLUSTER, order=prims.MemOrder.RELAXED
    )
    while not phase_complete:
        phase_complete = prims.mbarrier_try_wait_parity(
            mbar_ptr, phase, scope=prims.MBarrierScope.CLUSTER, order=prims.MemOrder.RELAXED
        )


@cute.jit
def mbarrier_wait_acquire_cluster(mbar_ptr: cute.Pointer, phase: Int32) -> None:
    """Wait for a phase of this CTA's mbarrier with cluster-scope acquire semantics.

    Use it where the phase is completed by a thread of another CTA: a peer's ``st.async``
    complete-tx or a peer's remote arrive. The default ``.acquire.cta`` wait does not
    synchronize with those releases, so shared memory they wrote would be read unordered.
    Spins on ``mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64`` (the default wait's
    suspend hint) and then issues ``fence.acquire.sync_restrict::shared::cluster.cluster``.
    """
    mbarrier_wait_relaxed_cluster(mbar_ptr, phase)
    prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)


@dataclass(frozen=True)
class _ClusterBarrier:
    """Use the same scope for speculative waits, blocking waits and the producer tail."""

    barrier: pipeline.MbarrierArray
    tmem: bool = False

    def __getattr__(self, name: str) -> object:
        return getattr(self.barrier, name)

    def try_wait(
        self,
        index: Int32,
        phase: Int32,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> Boolean:
        done = prims.mbarrier_wait_parity(
            self.barrier.get_barrier(index),
            phase,
            prims.MBarrierWait.TEST,
            scope=prims.MBarrierScope.CLUSTER,
            order=prims.MemOrder.RELAXED,
            loc=loc,
            ip=ip,
        )
        if not self.tmem:
            prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)
        return done

    def wait(
        self,
        index: Int32,
        phase: Int32,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        if self.tmem:
            mbarrier_wait_relaxed_cluster(self.barrier.get_barrier(index), phase)
        else:
            mbarrier_wait_acquire_cluster(self.barrier.get_barrier(index), phase)


class _ClusterRelayBarrier(_ClusterBarrier):
    """Signal the MMA leader from either CTA in a pair."""

    def arrive(
        self,
        index: Int32,
        dst: Int32,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        if not self.tmem:
            prims.fence_sync_restrict(prims.MemOrder.RELEASE)
        cute.arch.mbarrier_arrive(
            self.barrier.get_barrier(index), dst, relaxed=True, scope=_nvvm.MemScopeKind.CLUSTER
        )


def make_operand_pipeline(
    factory: type[pipeline.PipelineAsync] = pipeline.PipelineTmaUmma,
    *,
    local_full: bool = False,
    tmem: bool = False,
    **kwargs: Any,
) -> pipeline.PipelineAsync:
    """Order peer writes before MMA and peer MMA reads before stage reuse.

    The leader observes both CTAs through the full barrier. Local gathers use
    a separate relay for this step. Only the empty barrier is remote for them.
    TMEM-only handoffs use tcgen05 fences at the call sites instead of SMEM fences.
    """
    pipe = factory.create(**kwargs)
    if pipe.consumer_mask is None:
        return pipe
    full = pipe.sync_object_full
    if factory is pipeline.PipelineAsyncUmma:
        full = _ClusterRelayBarrier(full, tmem)
    elif not local_full:
        full = _ClusterBarrier(full)
    return replace(
        pipe, sync_object_full=full, sync_object_empty=_ClusterBarrier(pipe.sync_object_empty, tmem)
    )


def make_gather_pipeline(
    factory: type[pipeline.PipelineAsync], **kwargs: Any
) -> pipeline.PipelineAsync:
    """Count one local arrival for the gather and one tcgen05 commit for the MMA."""
    return make_operand_pipeline(
        factory,
        local_full=True,
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 2),
        **kwargs,
    )


@cute.jit
def release_gather_warp(pipe: pipeline.PipelineAsync, state: pipeline.PipelineState) -> None:
    """Publish the completed gather and any in-place repack before stage reuse.

    The separate tcgen05 commit covers the MMA reads only.
    """
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive(pipe.consumer_get_barrier(state))


class AccumulatorPipeline(pipeline.PipelineUmmaAsync):
    """Order TMEM on both the blocking wait and successful probe paths."""

    @staticmethod
    def peer_barrier(barrier: pipeline.MbarrierArray) -> _ClusterRelayBarrier:
        """Return a two-CTA stage to the MMA leader after the TMEM fence."""
        return _ClusterRelayBarrier(barrier, tmem=True)

    @dsl_user_op
    def producer_acquire(
        self,
        state: pipeline.PipelineState,
        try_acquire_token: Optional[Boolean] = None,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        super().producer_acquire(state, try_acquire_token, loc=loc, ip=ip)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

    @dsl_user_op
    def consumer_wait(
        self,
        state: pipeline.PipelineState,
        try_wait_token: Optional[Boolean] = None,
        *,
        loc: Optional[ir.Location] = None,
        ip: Optional[ir.InsertionPoint] = None,
    ) -> None:
        super().consumer_wait(state, try_wait_token, loc=loc, ip=ip)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)


@cute.jit
def release_accumulator(pipe: pipeline.PipelineAsync, state: pipeline.PipelineState) -> None:
    """Return one arrival per thread after all its TMEM loads complete.

    Args:
        pipe: Pipeline counting every consuming thread.
        state: Stage whose last load has been issued.
    """
    cute.arch.fence_view_async_tmem_load()
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    pipe.consumer_release(state)


@cute.jit
def release_accumulator_warp(pipe: pipeline.PipelineAsync, state: pipeline.PipelineState) -> None:
    """Return one arrival per warp after every lane completes its TMEM loads.

    Args:
        pipe: Pipeline counting consuming warps.
        state: Stage released collectively by all lanes of the warp.
    """
    cute.arch.fence_view_async_tmem_load()
    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
    cute.arch.sync_warp()
    with cute.arch.elect_one():
        pipe.consumer_release(state)


def make_accumulator_pipeline(**kwargs: Any) -> AccumulatorPipeline:
    """Build a fenced accumulator pipeline with CUTLASS's full-barrier acquire.

    Args:
        **kwargs: Arguments for PipelineUmmaAsync.create, including the barrier
            storage, stage count, producer/consumer groups and CTA layout.

    Wait and acquire order the following TMEM accesses, including on a probe hit.
    Release with release_accumulator or release_accumulator_warp to match the
    consumer count. The 2-CTA empty barrier carries only TMEM completion. Acquire
    router metadata separately before reading global memory.
    """
    pipe = pipeline.PipelineUmmaAsync.create(**kwargs)
    args = {field.name: getattr(pipe, field.name) for field in fields(pipe)}
    if pipe.consumer_mask is not None:
        args["sync_object_empty"] = AccumulatorPipeline.peer_barrier(pipe.sync_object_empty)
    return AccumulatorPipeline(**args)
