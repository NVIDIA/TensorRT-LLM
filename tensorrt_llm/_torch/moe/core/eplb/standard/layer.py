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

"""Standard layer placement, weight registration, statistics and stage ordering."""

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import torch
from mpi4py import MPI

import tensorrt_llm.bindings.internal.runtime as _tbr
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.utils import EventType

from .host_tensor_sharer import HostMoeTensorSharer

if TYPE_CHECKING:
    from tensorrt_llm._torch.distributed import AllReduce


def _tensor_to_weight(t: torch.Tensor) -> _tbr.MoeWeight:
    """
    Convert a tensor to a MoeWeight object.

    Args:
        t: The tensor to convert
    """
    if t.dim() > 2:
        # MoeWeight is a 2D (height, width, pitch) cudaMemcpy2D descriptor, so a
        # higher-rank weight -- e.g. a TRTLLM-Gen BlockMajorK expert weight,
        # [K / blockK, Mn, blockK] -- is described by its leading dims collapsed,
        # which covers the same bytes. Contiguity makes that flatten a view; a
        # copy would leave weight_ptr dangling once this function returns.
        assert t.is_contiguous(), (
            f"a {t.dim()}D weight must be contiguous to be described by a "
            f"single pitch, shape={tuple(t.shape)}, strides={t.stride()}"
        )
        t = t.flatten(0, -2)
    shape = [1, 1]
    pitch = 1
    elt_size = torch.tensor([], dtype=t.dtype).element_size()
    if t.dim() == 2:
        shape[0] = t.size(0)
        shape[1] = t.size(1)
        pitch = t.stride(0)
    elif t.dim() == 1:
        shape[1] = t.size(0)
        pitch = t.size(0)
    else:
        pass
    mw = _tbr.MoeWeight()
    mw.height = shape[0]
    mw.width = shape[1] * elt_size
    mw.pitch = pitch * elt_size
    mw.weight_ptr = t.data_ptr()
    return mw


class SingleLayerMoeLoadBalancer:
    """
    A class representing a single layer of the Mixture of Experts (MoE) load balancer.
    This class wraps the C++ implementation of SingleLayerMoeLoadBalancer.
    """

    # Standard EPLB routes to slot IDs and has no per-invocation replica plan.
    produces_replica_plan = False
    stages_routes = False

    def __init__(
        self,
        single_layer_load_balancer_impl: _tbr.SingleLayerMoeLoadBalancer,
        shared_mpi_comm: MPI.Comm,
        expert_count: int,
        updates_enabled: bool = True,
        repeated_count=1,
        aux_stream: Optional[torch.cuda.Stream] = None,
    ):
        """
        Initialize a SingleLayerMoeLoadBalancer instance.

        Args:
            single_layer_load_balancer_impl: The C++ implementation of SingleLayerMoeLoadBalancer
            shared_mpi_comm: The MPI communicator for shared memory
            expert_count: total number of experts
            updates_enabled: whether to enable weight updates
            repeated_count: the repeated count of current layer, used when forward is repeated more than once like MTP.
        """
        self.single_layer_load_balancer_impl = single_layer_load_balancer_impl
        self.single_layer_load_balancer_ptr = single_layer_load_balancer_impl.get_pointer()
        self.expert_count = expert_count
        self.updates_enabled = updates_enabled
        self.repeated_count = repeated_count
        layer_id = self.single_layer_load_balancer_impl.get_layer_id()
        self.host_tensor_sharer = (
            HostMoeTensorSharer(layer_id, expert_count, shared_mpi_comm)
            if self.updates_enabled
            else None
        )
        self.register_weight_fns = []
        self.to_migrate_weight_fns = []

        shared_rank = shared_mpi_comm.Get_rank()
        shared_size = shared_mpi_comm.Get_size()

        load_expert_start = shared_rank * self.expert_count // shared_size
        load_expert_end = min(
            (shared_rank + 1) * self.expert_count // shared_size, self.expert_count
        )
        self.load_expert_ids = list(range(load_expert_start, load_expert_end))

        if self.updates_enabled:
            self.aux_stream = aux_stream if aux_stream is not None else torch.cuda.Stream()
            self.event_dict = {
                key: torch.cuda.Event() for key in [EventType.Main, EventType.MoeBalancer]
            }
            # Recorded on the auxiliary stream after the statistic allreduce of
            # update_statistic_with_local_ids; see
            # wait_for_statistic_allreduce.
            self.statistic_allreduce_event = torch.cuda.Event()
        else:
            self.aux_stream = None
            self.event_dict = None
            self.statistic_allreduce_event = None

        self.statistic_flag_tensor = None
        self.local_statistic_tensor = None
        self.func_called_count = {
            name: 0
            for name in [
                "start_wait_gpu_stage",
                "done_wait_gpu_stage",
                "start_set_cpu_stage",
                "done_set_cpu_stage",
                "update_local_statistic",
                "get_local_statistic_tensor",
                "update_statistic_with_gathered_statistic",
                "update_statistic_with_local_ids",
                "update_statistic_with_global_ids",
                "route",
            ]
        }

    def get_layer_idx(self):
        return self.single_layer_load_balancer_impl.get_layer_id()

    def get_old_rank_expert_ids(self):
        return self.single_layer_load_balancer_impl.get_old_rank_expert_ids()

    def get_load_expert_ids(self):
        assert self.updates_enabled, (
            "should not call get_load_expert_ids when using statistic routing"
        )
        return self.load_expert_ids

    def get_repeat_count(self):
        return self.repeated_count

    def is_static_routing(self):
        return not self.updates_enabled

    def is_dynamic_routing(self):
        return self.updates_enabled

    def records_statistics(self) -> bool:
        return self.is_dynamic_routing()

    def need_load_shared_weights(self):
        return self.is_dynamic_routing()

    def set_shared_memory_base_name(self, shared_memory_base_name):
        """
        Set the shared memory base name for the layer.

        Args:
            shared_memory_base_name: The base name for the shared memory
        """
        if self.updates_enabled:
            self.host_tensor_sharer.set_shared_memory_base_name(shared_memory_base_name)

    def _add_weight_slot(self, slot_id: int, name: str, weight_slot: _tbr.MoeWeight):
        """
        Add a weight slot to the layer.

        Args:
            slot_id: The ID of the slot
            name: The name of the weight
            weight_slot: The weight object
        """
        self.single_layer_load_balancer_impl.add_single_weight_slot(slot_id, name, weight_slot)

    def register_weight_slot(self, local_slot_id: int, name: str, t: torch.Tensor):
        """
        Register a weight slot to the layer.

        Args:
            local_slot_id: The ID of the slot at local rank
            name: The name of the weight
            t: The weight tensor
        """
        moe_weight = _tensor_to_weight(t)
        self._add_weight_slot(local_slot_id, name, moe_weight)

    def _add_raw_host_weight_for_unmap(self, raw_weight_tensors: List[torch.Tensor]):
        """
        Add a raw weight (mmapped Tensor) to LoadBalancer for later `madvise` to save host memory.

        Args:
            raw_weight_tensors: A list of raw weight tensors
        """
        self.host_tensor_sharer.add_raw_host_weight_for_unmap(raw_weight_tensors)

    def _add_host_weight(self, expert_id: int, name: str, host_weight: _tbr.MoeWeight):
        """
        Add a host weight to the layer.

        Args:
            expert_id: The ID of the expert
            name: The name of the weight
            host_weight: The host weight object
        """
        self.single_layer_load_balancer_impl.add_single_host_weight(expert_id, name, host_weight)

    def _add_host_weight_from_tensor(self, expert_id: int, name: str, t: torch.Tensor):
        """
        Add a host weight to the layer from a tensor.
        """
        host_weight = _tensor_to_weight(t)
        self._add_host_weight(expert_id, name, host_weight)

    def set_initial_weight_assignments(self, initial_weight_assignments: List[int]):
        """
        Set the initial weight assignments for the layer.

        Args:
            initial_weight_assignments: A list of initial weight assignments
        """
        self.single_layer_load_balancer_impl.set_initial_weight_assignments(
            initial_weight_assignments
        )

    def add_to_migrate_weight_fn(self, fn: Callable, args: Tuple, kwargs: Dict = {}):
        self.to_migrate_weight_fns.append((fn, args, kwargs))

    def add_register_weight_fn(self, fn: Callable, args: Tuple, kwargs: Dict = {}):
        """
        Add weight register function, this function doesn't run fn directly but run all functions after model.to("cuda")
        so this function can be called when model is not on GPU yet.
        """
        self.register_weight_fns.append((fn, args, kwargs))

    def make_tensor_host_accessible(self, wt: torch.Tensor):
        torch.ops.trtllm.migrate_to_host_accessible(wt)
        torch.cuda.empty_cache()

    def register_weight_slots_after_to_cuda(self):
        """
        Register weights after model.to("cuda") and before finalize_model().
        """
        for fn, args, kwargs in self.to_migrate_weight_fns:
            fn(*args, **kwargs)

        self.to_migrate_weight_fns = []

        for fn, args, kwargs in self.register_weight_fns:
            fn(*args, **kwargs)

        self.register_weight_fns = []

    def py_finalize_model(self):
        """
        Finalize the model after all layers have been added.
        This must be called before starting any iterations.
        """
        if self.updates_enabled:
            self.host_tensor_sharer.finalize_host_tensor_sharing(self._add_host_weight_from_tensor)

    def start_wait_gpu_stage(self):
        """
        Start to wait for the GPU stage to complete.
        """
        assert self.func_called_count["start_wait_gpu_stage"] == 0
        self.func_called_count["start_wait_gpu_stage"] += 1
        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    self.statistic_flag_tensor = torch.ops.trtllm.moe_load_balance_wait_gpu_stage(
                        self.single_layer_load_balancer_ptr
                    )
                    self.event_dict[EventType.MoeBalancer].record()
            else:
                self.statistic_flag_tensor = torch.ops.trtllm.moe_load_balance_wait_gpu_stage(
                    self.single_layer_load_balancer_ptr
                )

    def done_wait_gpu_stage(self):
        """
        Done waiting for the GPU stage to complete.
        """
        assert self.func_called_count["start_wait_gpu_stage"] == 1
        assert self.func_called_count["done_wait_gpu_stage"] == 0
        self.func_called_count["done_wait_gpu_stage"] += 1
        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.MoeBalancer].wait()

    def start_set_cpu_stage(self):
        """
        Start to set the CPU stage.
        """
        assert self.func_called_count["done_wait_gpu_stage"] == 1
        assert self.func_called_count["start_set_cpu_stage"] == 0
        self.func_called_count["start_set_cpu_stage"] += 1
        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    torch.ops.trtllm.moe_load_balance_set_cpu_stage(
                        self.single_layer_load_balancer_ptr
                    )
                    self.event_dict[EventType.MoeBalancer].record()
            else:
                torch.ops.trtllm.moe_load_balance_set_cpu_stage(self.single_layer_load_balancer_ptr)

    def done_set_cpu_stage(self):
        """
        Done setting the CPU stage.
        """
        assert self.func_called_count["start_set_cpu_stage"] == 1
        for name in self.func_called_count:
            self.func_called_count[name] = 0
        self.statistic_flag_tensor = None
        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.MoeBalancer].wait()

    def update_local_statistic(
        self, local_raw_expert_ids: torch.Tensor, is_first_stage: bool, is_last_stage: bool
    ):
        """
        Update local statistics of the expert IDs.

        Args:
            local_raw_expert_ids: The local raw expert IDs
            is_first_stage: Whether this is the first stage
            is_last_stage: Whether this is the last stage
        """
        assert self.func_called_count["done_wait_gpu_stage"] == 1
        assert self.func_called_count["update_statistic_with_global_ids"] == 0
        self.func_called_count["update_local_statistic"] += 1
        if self.updates_enabled:
            if self.local_statistic_tensor is None:
                self.local_statistic_tensor = torch.zeros(
                    (self.expert_count,), dtype=torch.int32, device=torch.device("cuda")
                )
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    torch.ops.trtllm.moe_hierarchical_statistic_local_device(
                        local_raw_expert_ids,
                        self.local_statistic_tensor,
                        self.statistic_flag_tensor,
                        self.single_layer_load_balancer_ptr,
                        is_first_stage,
                        is_last_stage,
                    )
            else:
                torch.ops.trtllm.moe_hierarchical_statistic_local_device(
                    local_raw_expert_ids,
                    self.local_statistic_tensor,
                    self.statistic_flag_tensor,
                    self.single_layer_load_balancer_ptr,
                    is_first_stage,
                    is_last_stage,
                )

    def get_local_statistic_tensor(self) -> Optional[torch.Tensor]:
        """
        Get the local statistic tensor.
        Returns:
            The local statistic tensor if using statistic else None
        """
        assert self.func_called_count["update_local_statistic"] > 0
        self.func_called_count["get_local_statistic_tensor"] += 1
        if self.updates_enabled:
            if do_multi_stream():
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.MoeBalancer].record()
                self.event_dict[EventType.MoeBalancer].wait()
            return self.local_statistic_tensor
        return None

    def update_statistic_with_gathered_statistic(
        self, gathered_local_statistic_tensor: torch.Tensor
    ):
        """
        Update statistics of the expert IDs, using gathered local statistic tensors.

        Args:
            gathered_local_statistic_tensor: Local statistics of shape (world_size, self.expert_count).
        """
        assert self.func_called_count["get_local_statistic_tensor"] > 0
        assert self.func_called_count["update_statistic_with_local_ids"] == 0
        assert self.func_called_count["update_statistic_with_global_ids"] == 0
        self.func_called_count["update_statistic_with_gathered_statistic"] += 1

        def _update_statistic() -> None:
            torch.ops.trtllm.moe_hierarchical_statistic_update(
                gathered_local_statistic_tensor,
                self.statistic_flag_tensor,
                self.single_layer_load_balancer_ptr,
            )

        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    _update_statistic()
            else:
                _update_statistic()

    def update_statistic_with_local_ids(
        self,
        local_raw_expert_ids: torch.Tensor,
        is_first_stage: bool,
        is_last_stage: bool,
        allreduce: Optional["AllReduce"] = None,
    ):
        """
        Update statistics of the expert IDs, using local raw expert IDs.

        Args:
            local_raw_expert_ids: The local raw expert IDs
            is_first_stage: Whether this is the first stage
            is_last_stage: Whether this is the last stage
            allreduce: The allreduce object
        """
        assert self.func_called_count["done_wait_gpu_stage"] == 1
        assert self.func_called_count["update_statistic_with_gathered_statistic"] == 0
        assert self.func_called_count["update_statistic_with_global_ids"] == 0
        self.func_called_count["update_statistic_with_local_ids"] += 1

        def _update_statistic():
            if is_last_stage:
                global_statistic_info = allreduce(self.local_statistic_tensor)
                torch.ops.trtllm.moe_hierarchical_statistic_update(
                    global_statistic_info,
                    self.statistic_flag_tensor,
                    self.single_layer_load_balancer_ptr,
                )

        if self.updates_enabled:
            self.update_local_statistic(local_raw_expert_ids, is_first_stage, is_last_stage)
            if do_multi_stream():
                with torch.cuda.stream(self.aux_stream):
                    _update_statistic()
                    self.statistic_allreduce_event.record()
            else:
                _update_statistic()

    def wait_for_statistic_allreduce(self) -> None:
        """Order the current stream after this layer's statistic allreduce.

        Under multi-stream, update_statistic_with_local_ids runs the EP-wide
        allreduce on the auxiliary stream, overlapped with what the current
        stream does next. A MoE kernel that waits for the other ranks inside
        the kernel (fused communication) must not run alongside it: which of
        the two becomes resident first can differ from rank to rank, in eager
        forwards and in CUDA graph replays alike, and a rank whose MoE kernel
        holds the SMs its allreduce needs blocks every rank. The scheduler
        issues the wait right before run_moe, so routing overlaps the
        allreduce, and quantization too where the scheduler quantizes (not
        under DeepGEMM's fused prepare, which quantizes inside run_moe). A
        backend that takes MoERunContext.before_launch (CuteDSL) issues it
        after its staging, so its quantization and staging overlap it as well.
        Without multi-stream the allreduce already ran on the current stream.
        """
        if self.updates_enabled and do_multi_stream():
            self.statistic_allreduce_event.wait()

    def update_statistic_with_global_ids(
        self, gathered_raw_expert_ids: torch.Tensor, is_first_stage: bool, is_last_stage: bool
    ):
        """
        Update statistics of the expert IDs, using gathered raw expert IDs from all ranks.

        Args:
            gathered_raw_expert_ids: The gathered raw expert IDs from all ranks
            is_first_stage: Whether this is the first stage
            is_last_stage: Whether this is the last stage
        """
        assert self.func_called_count["done_wait_gpu_stage"] == 1
        assert self.func_called_count["update_statistic_with_gathered_statistic"] == 0
        assert self.func_called_count["update_statistic_with_local_ids"] == 0
        self.func_called_count["update_statistic_with_global_ids"] += 1
        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    torch.ops.trtllm.moe_load_balance_statistic(
                        gathered_raw_expert_ids,
                        self.statistic_flag_tensor,
                        self.single_layer_load_balancer_ptr,
                        is_first_stage,
                        is_last_stage,
                    )
            else:
                torch.ops.trtllm.moe_load_balance_statistic(
                    gathered_raw_expert_ids,
                    self.statistic_flag_tensor,
                    self.single_layer_load_balancer_ptr,
                    is_first_stage,
                    is_last_stage,
                )

    def route(
        self, token_selected_experts: torch.Tensor, offset_by_ep_rank: bool = False
    ) -> torch.Tensor:
        """
        Route the tokens to experts.

        Args:
            token_selected_experts: The experts selected by each token
            offset_by_ep_rank: Whether to offset the round robin position by ep_rank

        Returns:
            A tensor of routed slot IDs
        """
        if self.is_dynamic_routing():
            assert self.func_called_count["done_wait_gpu_stage"] == 1
            self.func_called_count["route"] += 1
        return torch.ops.trtllm.moe_load_balance_routing(
            token_selected_experts, offset_by_ep_rank, self.single_layer_load_balancer_ptr
        )

    def py_pre_shutdown_cleanup(self):
        """
        Close this rank's mappings of the shared host weights.

        Call after the C++ shutdown and before the barrier.
        """
        if self.updates_enabled:
            self.host_tensor_sharer.pre_shutdown_cleanup()

    def py_post_shutdown_cleanup(self):
        """
        Clean up the resources after C++ shutdown and barrier
        """
        if self.updates_enabled:
            self.host_tensor_sharer.post_shutdown_cleanup()
