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

"""Named CTA barriers for warp-specialized CuTe DSL kernels."""

import cutlass.cute as cute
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


@dsl_user_op
def fence_tma_readers(*, loc=None, ip=None) -> None:
    """Order every lane's shared loads before the signaling lane releases a TMA slot."""
    cute.arch.fence_view_async_shared(loc=loc, ip=ip)
    cute.arch.sync_warp(loc=loc, ip=ip)
