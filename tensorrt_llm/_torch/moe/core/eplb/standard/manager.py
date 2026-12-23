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

"""Standard EPLB manager for static and online placement."""

import os
from typing import Optional, Protocol

import torch
from mpi4py import MPI

import tensorrt_llm
import tensorrt_llm.bindings.internal.runtime as _tbr

from ..base import BaseMoeLoadBalancer
from .layer import SingleLayerMoeLoadBalancer


class _WarmupPlacement(Protocol):
    """The loader supplies the controller that freezes placement after warmup."""

    def finalize(self) -> None: ...


class MoeLoadBalancer(BaseMoeLoadBalancer):
    """Manage Standard placement and the native balancer for one model on this rank."""

    def __init__(
        self,
        ep_rank: int,
        ep_size: int,
        layer_updates_per_iter: int,
        shared_memory_base_name: Optional[str] = None,
        warmup_placement: Optional[_WarmupPlacement] = None,
    ):
        """
        Initialize a MoeLoadBalancer instance.

        Args:
            ep_rank: The rank of the current process in expert parallelism
            ep_size: The total number of processes in expert parallelism
            layer_updates_per_iter: The number of layers to update per iteration
            shared_memory_base_name: Shared memory base name, will use 'moe_shared' if None
            warmup_placement: Optional ``WarmupPlacementController`` that re-places the experts
                of the static layers during warmup, then freezes (needs static routing).
        """
        if warmup_placement is not None and layer_updates_per_iter > 0:
            raise ValueError(
                "warmup placement keeps the layers static; it needs layer_updates_per_iter == 0"
            )
        self.warmup_placement = warmup_placement
        self.is_shutdown = True
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.layer_updates_per_iter = layer_updates_per_iter
        self.load_balancer_impl = _tbr.MoeLoadBalancer(ep_rank, ep_size, layer_updates_per_iter)
        self._previous_balancer = None
        self.single_layer_load_balancers = []
        self.shared_memory_base_name = shared_memory_base_name or os.getenv(
            "TRTLLM_EPLB_SHM_NAME", "moe_shared"
        )
        self._setup_mpi_comm()
        self.is_shutdown = False

        self.iter_id = 0
        self.in_iter = False
        self._invalid = False

        self.enable_statistic = False
        self.enable_update_weights = False

        self.next_layer_repeated_count = None

    # Without per-layer dynamic EPLB, executor teardown is rank-local and this
    # balancer is released by its own finalizer, which unlinks its shared memory.
    shutdown_on_finalize = True

    def __del__(self):
        if not getattr(self, "is_shutdown", True):
            self.shutdown()

    def is_static_routing(self):
        return self.layer_updates_per_iter == 0

    def _setup_mpi_comm(self):
        global_mpi_comm = tensorrt_llm.mpi_comm()
        shared_mpi_comm = global_mpi_comm.Split_type(split_type=MPI.COMM_TYPE_SHARED)
        shared_size = shared_mpi_comm.Get_size()
        local_size = tensorrt_llm.local_mpi_size()
        assert shared_size == local_size, (
            f"Interesting, shared size {shared_size} is not same as local size {local_size}"
        )
        self.shared_mpi_comm = shared_mpi_comm

    def set_use_gpu_memcpy(self, use_gpu_memcpy: bool):
        self.load_balancer_impl.set_use_gpu_memcpy(use_gpu_memcpy)

    def set_repeated_for_next_layer(self, repeated_count: int):
        """
        Set repeat count for next layer.

        Args:
            repeated_count: The repeat count for next layer
        """
        assert repeated_count > 0, "repeat count must be greater than 0"
        self.next_layer_repeated_count = repeated_count

    def add_layer(
        self,
        expert_count: int,
        top_k: int,
        slot_count_per_rank: int,
        aux_stream: Optional[torch.cuda.Stream] = None,
    ) -> SingleLayerMoeLoadBalancer:
        """
        Add a new layer to the load balancer.

        Args:
            expert_count: The number of experts in the layer
            top_k: The number of experts each token selects
            slot_count_per_rank: The number of slots per rank
            aux_stream: The auxiliary stream for overlapping

        Returns:
            A SingleLayerMoeLoadBalancer instance for the new layer
        """
        single_layer_load_balancer_impl = self.load_balancer_impl.add_layer(
            expert_count, top_k, slot_count_per_rank
        )
        updates_enabled = not self.is_static_routing()
        repeat_count = 1
        if self.next_layer_repeated_count is not None:
            repeat_count = self.next_layer_repeated_count
            self.next_layer_repeated_count = None
        single_layer_load_balancer = SingleLayerMoeLoadBalancer(
            single_layer_load_balancer_impl,
            self.shared_mpi_comm,
            expert_count,
            updates_enabled=updates_enabled,
            repeated_count=repeat_count,
            aux_stream=aux_stream,
        )
        single_layer_load_balancer.set_shared_memory_base_name(self.shared_memory_base_name)
        self.single_layer_load_balancers.append(single_layer_load_balancer)
        return single_layer_load_balancer

    def register_weight_slots_after_to_cuda(self):
        """
        Register weights after model.to("cuda") and before finalize_model().
        """
        for layer in self.single_layer_load_balancers:
            layer.register_weight_slots_after_to_cuda()

    def finalize_model(self):
        """
        Finalize the model after all layers have been added.
        This must be called before starting any iterations.
        """

        # All shared memory create before this barrier.
        self.shared_mpi_comm.barrier()
        # All shared memory mapping after this barrier.
        for single_layer_load_balancer in self.single_layer_load_balancers:
            single_layer_load_balancer.py_finalize_model()
        self.load_balancer_impl.finalize_model()
        if self.warmup_placement is not None:
            self.warmup_placement.finalize()
        torch.cuda.empty_cache()

    def set_warm_up_iter_count(self, iter_count: int):
        """
        Set the number of warm-up iterations.

        Args:
            iter_count: The number of warm-up iterations
        """
        self.load_balancer_impl.set_warm_up_iter_count(iter_count)

    def reconfigure_mask_only(self, dead_ranks: list[int]) -> None:
        """
        Reconfigure EPLB routing so slots on dead EP ranks are unreachable.

        This validates that every expert still has at least one surviving
        replica. The caller must separately gate degraded-mode capacity/HBM
        headroom before invoking this method.
        """
        if self.in_iter:
            raise RuntimeError("Cannot reconfigure EPLB mask while an iteration is active")
        self.load_balancer_impl.reconfigure_mask_only(list(dead_ranks))

    def invalidate(self) -> None:
        """Disallow new iterations when a forward cannot guarantee consistent placement."""
        self._invalid = True

    def start_iter(self) -> None:
        """Start an iteration unless an earlier forward invalidated the load balancer.

        Raises:
            RuntimeError: If a forward left the placement or layer ownership uncertain.
        """
        # Each queued iteration requires a hand-back from layer zero.
        if self._invalid:
            raise RuntimeError(
                "An earlier forward failed to finish online EPLB statistics or cleanup. "
                "Recreate the load balancer before starting another iteration."
            )
        assert not self.in_iter, "already in forward"
        self.in_iter = True
        self.load_balancer_impl.start_iter(
            self.iter_id, self.enable_statistic, self.enable_update_weights
        )

    def end_iter(self):
        """End the current iteration."""
        assert self.in_iter, "not in forward, cannot end_iter"
        self.load_balancer_impl.end_iter(self.iter_id)
        self.in_iter = False
        self.iter_id += 1

    def shutdown(self, local_safe: bool = True) -> bool:
        """Collectively release resources after an all-rank safety preflight."""
        if self.is_shutdown:
            return True
        local_safe = bool(local_safe and not self.in_iter)
        if not all(self.shared_mpi_comm.allgather(local_safe)):
            return False
        # Stop the C++ weight-update threads first. They read the host weights
        # that the cleanup below closes.
        self.load_balancer_impl.shutdown()
        for single_layer_load_balancer in self.single_layer_load_balancers:
            single_layer_load_balancer.py_pre_shutdown_cleanup()
        # use this sync to make sure all the shm resources can be cleaned up
        self.shared_mpi_comm.barrier()
        for single_layer_load_balancer in self.single_layer_load_balancers:
            single_layer_load_balancer.py_post_shutdown_cleanup()
        self.shared_mpi_comm.barrier()
        self.is_shutdown = True
        return True

    def __repr__(self):
        """
        Return a string representation of the load balancer.

        Returns:
            A string representation of the load balancer
        """
        return (
            f"MoeLoadBalancer(ep_rank={self.ep_rank}, ep_size={self.ep_size}, "
            f"layer_updates_per_iter={self.layer_updates_per_iter})"
        )
