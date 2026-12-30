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

"""CTA and cluster barriers for warp-specialized CuTe DSL kernels."""

from dataclasses import dataclass, replace

import cutlass.cute as cute
from cutlass import pipeline
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.pipeline import NamedBarrier


class SubsetNamedBarrier(NamedBarrier):
    """Use non-aligned instructions when warps meet at different call sites.

    Wait on this object directly for TMEM allocation. The allocator can
    reconstruct its barrier as a NamedBarrier when it crosses a JIT boundary.
    """

    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None) -> None:
        prims.barrier_cta_sync(self.barrier_id, thread_count=self.num_threads, loc=loc, ip=ip)

    @dsl_user_op
    def arrive(self, *, loc=None, ip=None) -> None:
        prims.barrier_cta_arrive(self.barrier_id, self.num_threads, loc=loc, ip=ip)

    wait_unaligned = arrive_and_wait


@dataclass(frozen=True)
class _ClusterBarriers:
    """Synchronize each end of a two-CTA MMA pipeline at cluster scope."""

    barriers: pipeline.MbarrierArray
    publish_smem: bool = False

    @property
    def cg(self):
        return self.barriers.cg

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
                prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC, loc=loc, ip=ip)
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
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC, loc=loc, ip=ip)

    @cute.jit
    def wait_for_phase(self, index, phase):
        while not self.try_wait(index, phase):
            pass


def cluster_pipeline(pipe):
    """Use cluster synchronization for TMA, P and accumulator stages shared by a CTA pair."""
    return replace(
        pipe,
        sync_object_full=_ClusterBarriers(pipe.sync_object_full, publish_smem=True),
        sync_object_empty=_ClusterBarriers(pipe.sync_object_empty),
    )
