# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Base resource and work throttling shared by the 2CTA MLA resources."""

import cutlass.cute as cute
import cutlass
from cutlass import Boolean, pipeline
from cutlass.cutlass_dsl import dsl_user_op, if_generate
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
)
from dataclasses import dataclass, fields as dataclass_fields, replace
from typing import ClassVar
from ...device.task_locals import install_task_local_specs


@dataclass(frozen=True)
class _ClusterBarriers:
    """Synchronize each end of a two-CTA MMA pipeline at cluster scope."""

    barriers: pipeline.MbarrierArray
    publish_smem: bool = False

    @property
    def tx_count(self):
        return self.barriers.tx_count

    def get_barrier(self, *args, **kwargs):
        return self.barriers.get_barrier(*args, **kwargs)

    def arrive_and_expect_tx(self, *args, **kwargs):
        self.barriers.arrive_and_expect_tx(*args, **kwargs)

    @dsl_user_op
    def arrive(self, index, dst, *args, loc=None, ip=None):
        if self.barriers.op_type is pipeline.PipelineOp.AsyncThread and dst is not None:
            ptr = self.get_barrier(index, loc=loc, ip=ip)
            remote = prims.mapa(ptr, dst, loc=loc, ip=ip)
            # A full P slot publishes shared data. An empty accumulator slot orders TMEM operations.
            if self.publish_smem:
                prims.fence_sync_restrict(prims.MemOrder.RELEASE, loc=loc, ip=ip)
            else:
                prims.tcgen05_fence(
                    prims.Tcgen05Fence.BEFORE_THREAD_SYNC, loc=loc, ip=ip
                )
            prims.mbarrier_arrive(
                remote, scope=prims.MemScope.CLUSTER, relaxed=True, loc=loc, ip=ip
            )
        else:
            self.barriers.arrive(index, dst, *args, loc=loc, ip=ip)

    @dsl_user_op
    def try_wait(self, index, phase, *, loc=None, ip=None):
        return prims.mbarrier_wait_parity(
            self.get_barrier(index, loc=loc, ip=ip),
            phase,
            prims.MBarrierWait.TRY,
            scope=prims.MBarrierScope.CLUSTER,
            order=prims.MemOrder.ACQUIRE,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def wait(self, index, phase, *, loc=None, ip=None):
        self.wait_for_phase(index, phase)
        # Only shared data needs the cluster acquire. The TCGen05 fence orders TMEM access.
        prims.fence_sync_restrict(prims.MemOrder.ACQUIRE, loc=loc, ip=ip)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC, loc=loc, ip=ip)

    @cute.jit
    def wait_for_phase(self, index, phase):
        while not prims.mbarrier_wait_parity(
            self.get_barrier(index),
            phase,
            prims.MBarrierWait.TRY,
            scope=prims.MBarrierScope.CLUSTER,
            order=prims.MemOrder.RELAXED,
        ):
            pass


def _paired_pipeline(pipe):
    """Use cluster synchronization for TMA, P and accumulator stages shared by a CTA pair."""
    if isinstance(pipe, pipeline.PipelineAsyncUmma):
        cls = type(pipe)

        class PairedProducer(cls):
            @dsl_user_op
            def producer_commit(self, state, *, loc=None, ip=None):
                if (
                    self.producer_op == pipeline.PipelineOp.AsyncThread
                    and self.cta_group is cute.nvgpu.tcgen05.CtaGroup.TWO
                ):
                    self.sync_object_full.arrive(state.index, 0, loc=loc, ip=ip)
                else:
                    super().producer_commit(state, loc=loc, ip=ip)

        pipe = PairedProducer(
            **{f.name: getattr(pipe, f.name) for f in dataclass_fields(pipe)}
        )
    return replace(
        pipe,
        sync_object_full=_ClusterBarriers(pipe.sync_object_full, publish_smem=True),
        sync_object_empty=_ClusterBarriers(pipe.sync_object_empty),
    )


@dataclass(kw_only=True)
class HighThroughputMlaResource(MemoryResource):
    """Base class that binds captured-schedule task-local variables."""

    task_local_specs: ClassVar[tuple[tuple, ...]] = ()

    def create_pipeline(self, pipeline_config):
        base = super().create_pipeline(pipeline_config)
        if isinstance(
            base,
            (
                pipeline.PipelineTmaUmma,
                pipeline.PipelineUmmaAsync,
                pipeline.PipelineAsyncUmma,
            ),
        ):
            return _paired_pipeline(base)
        return base

    def __post_init__(self) -> None:
        install_task_local_specs(self, self.task_local_specs)


# =====================================================================
# WorkThrottleBarrierResource — Cluster-safe CLC scheduler pacing
# =====================================================================


@dataclass(kw_only=True)
class WorkThrottleBarrierResource(MemoryResource):
    """Pace CLC schedule token reuse against the leader CTA's active MMA task.

    The barrier has no payload.  Its producer task already runs only on CTA 0,
    so ordinary public pipeline ownership is sufficient for every stage and
    producer-tail operation.
    """

    is_barrier: cutlass.Constexpr[bool] = True


# Both CTAs publish converted payloads to the leader with a cluster release.
# The consumer must acquire at the same scope before reading either payload.
def with_cluster_acquire_waits(base: object) -> object:
    """Return ``base`` (a TmaUmma pipeline) with consumer waits/try-waits on the full barriers using acquire at cluster scope."""
    cls = type(base)

    class ClusterAcquirePipeline(cls):  # type: ignore[valid-type, misc]
        @dsl_user_op
        def consumer_try_wait(self, state, *, loc=None, ip=None) -> Boolean:
            """Adapt the pipeline try-wait hook to the cluster-scope payload acquire."""
            return self.try_cluster_acquire(state)

        @dsl_user_op
        def consumer_wait(
            self, state, try_wait_token=None, *, loc=None, ip=None
        ) -> None:
            """Complete the cluster acquire unless an earlier successful try-wait already did so."""
            if_generate(
                try_wait_token is None or try_wait_token == 0,
                lambda: self.wait_cluster_acquire(state),
                loc=loc,
                ip=ip,
            )

        @cute.jit
        def try_cluster_acquire(self, state) -> Boolean:
            """Try the full-stage barrier with cluster acquire ordering for both CTAs' payloads."""
            bar = self.sync_object_full.get_barrier(state.index)
            return prims.mbarrier_wait_parity(
                bar,
                state.phase,
                prims.MBarrierWait.TRY,
                scope=prims.MBarrierScope.CLUSTER,
                order=prims.MemOrder.ACQUIRE,
            )

        @cute.jit
        def wait_cluster_acquire(self, state) -> None:
            """Wait until the full stage is visible under the producer's cluster release."""
            while not self.try_cluster_acquire(state):
                pass

    values = {f.name: getattr(base, f.name) for f in dataclass_fields(base)}
    return ClusterAcquirePipeline(**values)
