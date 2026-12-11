# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import os
import threading
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, contextmanager, nullcontext
from multiprocessing import resource_tracker, shared_memory
from typing import (TYPE_CHECKING, Callable, Dict, List, Optional, Protocol,
                    Sequence, Tuple, runtime_checkable)

import numpy as np
import torch
from mpi4py import MPI

import tensorrt_llm
import tensorrt_llm.bindings.internal.runtime as _tbr
from tensorrt_llm._torch.distributed import AllReduce
from tensorrt_llm._torch.mmap_utils import advise_tensor_pageout
from tensorrt_llm._torch.modules.multi_stream_utils import do_multi_stream
from tensorrt_llm._torch.utils import EventType
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig

    from .moe_warmup_placement import WarmupPlacementController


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
            f"single pitch, shape={tuple(t.shape)}, strides={t.stride()}")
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


class HostMoeTensorSharer:
    """
    A class representing a host tensor sharer.
    """

    def __init__(self, layer_id: int, expert_count: int,
                 shared_mpi_comm: MPI.Comm):
        """
        Initialize a HostMoeTensorSharer instance.

        Args:
            shared_mpi_comm: The MPI communicator for shared memory
        """
        self.shared_mpi_comm = shared_mpi_comm
        self.layer_id = layer_id
        self.expert_count = expert_count
        self.shared_memory_base_name = None

        self.local_rank = self.shared_mpi_comm.Get_rank()
        self.local_size = self.shared_mpi_comm.Get_size()

        self.expert_start = self.local_rank * self.expert_count // self.local_size
        self.expert_end = (self.local_rank +
                           1) * self.expert_count // self.local_size

        self.name_info = {}  # key is weight name, value is (dtype, shape)
        self.host_weights = {}

        self.own_shm = None
        self.imported_shms = []

        self.shared_tensors = {}
        self.names = []

        self.loaded_shared_weights = []

    def set_shared_memory_base_name(self, shared_memory_base_name):
        """
        Set the shared memory base name for the layer.

        Args:
            shared_memory_base_name: The base name for the shared memory
        """
        self.shared_memory_base_name = shared_memory_base_name

    def get_shared_memory_name(self, rank: Optional[int] = None):
        """
        Get the shared memory name for the layer.

        Args:
            rank: The rank who created the shared memory. Current rank if None
        """
        if rank is None:
            rank = self.local_rank
        assert 0 <= rank < self.local_size
        assert isinstance(self.shared_memory_base_name,
                          str), "self.shared_memory_base_name must be a string"
        shared_memory_name = f"{self.shared_memory_base_name}_l{self.layer_id}_lr{rank}_all"
        return shared_memory_name

    def pre_register_host_tensor_with_shape(self, expert_id: int, name: str,
                                            dtype, tensor_shape):
        """
        Pre-register a host tensor with shape.
        This function is invoked by the processes that don't load the weights.
        It just records the shape of the weight tensor, and the process that
        loads the weights will call share_host_tensor_with_shape to share the
        actual weight tensor. After the weight tensor is shared, e.g. after the
        barrier in finalize_model, the processes that pre-registers the weight
        tensor will add the weight tensor to the layer.

        Args:
            expert_id: The ID of the expert
            name: The name of the weight
        """
        assert 0 <= expert_id < self.expert_count
        assert expert_id < self.expert_start or expert_id >= self.expert_end
        if name not in self.name_info:
            self.name_info[name] = (dtype, tensor_shape)
        else:
            assert dtype == self.name_info[name][0] and tensor_shape == self.name_info[name][1], \
                f'weights name={name}, dtype={dtype}, shape={tensor_shape}, but already registered with dtype={self.name_info[name][0]}, shape={self.name_info[name][1]}'

    def share_host_tensor_with_shape(self, expert_id: int, name: str,
                                     t: torch.Tensor):
        """
        Share a host tensor with shape.
        This function is invoked by the processes that load the weights.
        It creates a shared memory for the weight tensor, and then shares the
        weight tensor with the processes that pre-register the weight tensor.

        Args:
            expert_id: The ID of the expert
            name: The name of the weight
            t: The weight tensor
        """
        assert t.is_contiguous() == True, "t.is_contiguous() must be True"
        assert (expert_id, name) not in self.shared_tensors.keys()
        assert self.expert_start <= expert_id < self.expert_end
        self.shared_tensors[(expert_id, name)] = t
        dtype = t.dtype
        tensor_shape = t.shape
        if name not in self.name_info:
            self.name_info[name] = (dtype, tensor_shape)
        else:
            assert dtype == self.name_info[name][0] and tensor_shape == self.name_info[name][1], \
                f'weights name={name}, dtype={dtype}, shape={tensor_shape}, but already registered with dtype={self.name_info[name][0]}, shape={self.name_info[name][1]}'

    @staticmethod
    def align_size(size: int):
        return (size + 256 - 1) // 256 * 256

    def add_raw_host_weight_for_unmap(self,
                                      raw_weight_tensors: List[torch.Tensor]):
        """
        Add a raw weight (mmapped Tensor) to HostMoeTensorSharer for later `madvise` to save host memory.

        Args:
            raw_weight_tensors: A list of raw weight tensors
        """
        self.loaded_shared_weights.extend(raw_weight_tensors)

    def finalize_layer_weights(self):
        self.names = list(sorted(self.name_info.keys()))
        assert len(
            self.shared_tensors.keys()) == (self.expert_end -
                                            self.expert_start) * len(self.names)

        total_size = 0
        for name in self.names:
            dtype, shape = self.name_info[name]
            for expert_id in range(self.expert_start, self.expert_end):
                t = self.shared_tensors[(expert_id, name)]
                assert dtype == t.dtype and shape == t.shape
                data_size = t.numel() * t.element_size()
                aligned_size = self.align_size(data_size)
                total_size += aligned_size

        shm_name = self.get_shared_memory_name()
        try:
            shm = shared_memory.SharedMemory(name=shm_name,
                                             create=True,
                                             size=total_size)
        except FileExistsError:
            tensorrt_llm.logger.warning(
                f'Found exist EPLB shared memory name: {shm_name}, unlinking...'
            )
            existing_shm = shared_memory.SharedMemory(name=shm_name)
            existing_shm.close()
            existing_shm.unlink()
            shm = shared_memory.SharedMemory(name=shm_name,
                                             create=True,
                                             size=total_size)
        self.own_shm = shm

        offset = 0
        for name in self.names:
            for expert_id in range(self.expert_start, self.expert_end):
                t = self.shared_tensors[(expert_id, name)].contiguous().cpu()
                data_size = t.numel() * t.element_size()
                aligned_size = self.align_size(data_size)
                shm.buf[offset:offset + data_size] = t.flatten().view(
                    torch.int8).numpy().tobytes()
                dtype = t.dtype
                tensor_shape = t.shape
                elt_count = t.numel()
                st = torch.frombuffer(shm.buf,
                                      dtype=dtype,
                                      offset=offset,
                                      count=elt_count).view(tensor_shape)
                key = (expert_id, name)
                assert key not in self.host_weights.keys(
                ), f"key={key} already exists"
                self.host_weights[key] = st
                offset += aligned_size
        self.shared_tensors = {}

        for raw_weight in self.loaded_shared_weights:
            advise_tensor_pageout(raw_weight)

        self.loaded_shared_weights = []

        gc.collect()

    def finalize_host_tensor_sharing(self, add_host_weight_fn: Callable = None):
        """
        Finalize the host tensor sharing.
        """
        for rank in range(self.local_size):
            if rank == self.local_rank:
                continue

            shm_name = self.get_shared_memory_name(rank)
            shm = shared_memory.SharedMemory(name=shm_name)
            self.imported_shms.append(shm)

            rank_expert_start = rank * self.expert_count // self.local_size
            rank_expert_end = (rank + 1) * self.expert_count // self.local_size

            offset = 0
            for name in self.names:
                dtype, shape = self.name_info[name]
                elt_count = int(np.prod(shape))
                data_size = torch.tensor([],
                                         dtype=dtype).element_size() * elt_count
                aligned_size = self.align_size(data_size)
                for expert_id in range(rank_expert_start, rank_expert_end):
                    t = torch.frombuffer(shm.buf,
                                         dtype=dtype,
                                         offset=offset,
                                         count=elt_count).view(shape)
                    key = (expert_id, name)
                    assert key not in self.host_weights.keys(
                    ), f"key={key} already exists"
                    self.host_weights[key] = t
                    offset += aligned_size

        if add_host_weight_fn is not None:
            for key, t in self.host_weights.items():
                add_host_weight_fn(key[0], key[1], t)

        self.host_weights.clear()

    def pre_shutdown_cleanup(self):
        """
        Close this rank's mappings of the shared host weights.

        Call after the C++ load balancer has shut down, so no weight update
        still reads them, and before the barrier that lets the owner unlink them.
        """
        for shm in self.imported_shms:
            shm.close()
            resource_tracker.unregister(shm._name, "shared_memory")
        self.imported_shms = None
        if self.own_shm:
            self.own_shm.close()

    def post_shutdown_cleanup(self):
        """
        Clean up the resources before C++ shutdown and barrier
        """
        if self.own_shm:
            self.own_shm.unlink()
            self.own_shm = None


GenerationProgress = Callable[[int, int], Tuple[int, int, int]]
"""``(start, stop)`` -> the tokens the generation requests ``[start, stop)`` still
have to produce, how many of them are requests and the tokens they accept per
step, each summed (``BaseMoeLoadBalancer.observe_scheduled_batch``)."""


@runtime_checkable
class MoeLayerLoadBalancer(Protocol):
    """What every MoE module calls on its layer's load-balancer handle.

    The host statistics, weight-migration and stage hooks of standard EPLB are called only while
    ``is_dynamic_routing()``; the statistics hooks ``update_local_statistic`` and
    ``update_statistic_with_local_ids`` only while ``records_statistics()``.
    """

    # The routes come with a per-forward replica plan (per-layer dynamic EPLB).
    produces_replica_plan: bool
    # route() takes token_final_scales and may write the routes into the backend's staging.
    stages_routes: bool

    def get_repeat_count(self) -> int:
        ...

    def is_static_routing(self) -> bool:
        ...

    def is_dynamic_routing(self) -> bool:
        ...

    def records_statistics(self) -> bool:
        ...

    def need_load_shared_weights(self) -> bool:
        ...

    def get_load_expert_ids(self) -> List[int]:
        ...

    def set_initial_weight_assignments(
            self, initial_weight_assignments: Optional[Sequence[int]]) -> None:
        ...

    def route(self,
              token_selected_experts: torch.Tensor,
              offset_by_ep_rank: bool = False,
              **kwargs) -> torch.Tensor:
        ...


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
            aux_stream: Optional[torch.cuda.Stream] = None):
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
        self.single_layer_load_balancer_ptr = single_layer_load_balancer_impl.get_pointer(
        )
        self.expert_count = expert_count
        self.updates_enabled = updates_enabled
        self.repeated_count = repeated_count
        layer_id = self.single_layer_load_balancer_impl.get_layer_id()
        self.host_tensor_sharer = HostMoeTensorSharer(
            layer_id, expert_count,
            shared_mpi_comm) if self.updates_enabled else None
        self.register_weight_fns = []
        self.to_migrate_weight_fns = []

        shared_rank = shared_mpi_comm.Get_rank()
        shared_size = shared_mpi_comm.Get_size()

        load_expert_start = shared_rank * self.expert_count // shared_size
        load_expert_end = min(
            (shared_rank + 1) * self.expert_count // shared_size,
            self.expert_count)
        self.load_expert_ids = list(range(load_expert_start, load_expert_end))

        if self.updates_enabled:
            self.aux_stream = aux_stream if aux_stream is not None else torch.cuda.Stream(
            )
            self.event_dict = {
                key: torch.cuda.Event()
                for key in [EventType.Main, EventType.MoeBalancer]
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
        assert self.updates_enabled, "should not call get_load_expert_ids when using statistic routing"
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
            self.host_tensor_sharer.set_shared_memory_base_name(
                shared_memory_base_name)

    def _add_weight_slot(self, slot_id: int, name: str,
                         weight_slot: _tbr.MoeWeight):
        """
        Add a weight slot to the layer.

        Args:
            slot_id: The ID of the slot
            name: The name of the weight
            weight_slot: The weight object
        """
        self.single_layer_load_balancer_impl.add_single_weight_slot(
            slot_id, name, weight_slot)

    def register_weight_slot(self, local_slot_id: int, name: str,
                             t: torch.Tensor):
        """
        Register a weight slot to the layer.

        Args:
            local_slot_id: The ID of the slot at local rank
            name: The name of the weight
            t: The weight tensor
        """
        moe_weight = _tensor_to_weight(t)
        self._add_weight_slot(local_slot_id, name, moe_weight)

    def _add_raw_host_weight_for_unmap(self,
                                       raw_weight_tensors: List[torch.Tensor]):
        """
        Add a raw weight (mmapped Tensor) to LoadBalancer for later `madvise` to save host memory.

        Args:
            raw_weight_tensors: A list of raw weight tensors
        """
        self.host_tensor_sharer.add_raw_host_weight_for_unmap(
            raw_weight_tensors)

    def _add_host_weight(self, expert_id: int, name: str,
                         host_weight: _tbr.MoeWeight):
        """
        Add a host weight to the layer.

        Args:
            expert_id: The ID of the expert
            name: The name of the weight
            host_weight: The host weight object
        """
        self.single_layer_load_balancer_impl.add_single_host_weight(
            expert_id, name, host_weight)

    def _add_host_weight_from_tensor(self, expert_id: int, name: str,
                                     t: torch.Tensor):
        """
        Add a host weight to the layer from a tensor.
        """
        host_weight = _tensor_to_weight(t)
        self._add_host_weight(expert_id, name, host_weight)

    def set_initial_weight_assignments(self,
                                       initial_weight_assignments: List[int]):
        """
        Set the initial weight assignments for the layer.

        Args:
            initial_weight_assignments: A list of initial weight assignments
        """
        self.single_layer_load_balancer_impl.set_initial_weight_assignments(
            initial_weight_assignments)

    def add_to_migrate_weight_fn(self,
                                 fn: Callable,
                                 args: Tuple,
                                 kwargs: Dict = {}):
        self.to_migrate_weight_fns.append((fn, args, kwargs))

    def add_register_weight_fn(self,
                               fn: Callable,
                               args: Tuple,
                               kwargs: Dict = {}):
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
        Register weights after model has been moved to cuda, should be invoked after model.to("cuda") and before finalize_model.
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
            self.host_tensor_sharer.finalize_host_tensor_sharing(
                self._add_host_weight_from_tensor)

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
                        self.single_layer_load_balancer_ptr)
                    self.event_dict[EventType.MoeBalancer].record()
            else:
                self.statistic_flag_tensor = torch.ops.trtllm.moe_load_balance_wait_gpu_stage(
                    self.single_layer_load_balancer_ptr)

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
                        self.single_layer_load_balancer_ptr)
                    self.event_dict[EventType.MoeBalancer].record()
            else:
                torch.ops.trtllm.moe_load_balance_set_cpu_stage(
                    self.single_layer_load_balancer_ptr)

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

    def update_local_statistic(self, local_raw_expert_ids: torch.Tensor,
                               is_first_stage: bool, is_last_stage: bool):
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
                self.local_statistic_tensor = torch.empty(
                    (self.expert_count, ),
                    dtype=torch.int32,
                    device=torch.device('cuda'))
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    torch.ops.trtllm.moe_hierarchical_statistic_local_device(
                        local_raw_expert_ids, self.local_statistic_tensor,
                        self.statistic_flag_tensor,
                        self.single_layer_load_balancer_ptr, is_first_stage,
                        is_last_stage)
            else:
                torch.ops.trtllm.moe_hierarchical_statistic_local_device(
                    local_raw_expert_ids, self.local_statistic_tensor,
                    self.statistic_flag_tensor,
                    self.single_layer_load_balancer_ptr, is_first_stage,
                    is_last_stage)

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
            self, gathered_local_statistic_tensor: torch.Tensor):
        """
        Update statistics of the expert IDs, using gathered local statistic tensors.

        Args:
            gathered_local_statistic_tensor: gathered local statistics info, should have shape (world_size, self.expert_count)
        """
        assert self.func_called_count["get_local_statistic_tensor"] > 0
        assert self.func_called_count["update_statistic_with_local_ids"] == 0
        assert self.func_called_count["update_statistic_with_global_ids"] == 0
        self.func_called_count["update_statistic_with_gathered_statistic"] += 1

        def _update_statistic():
            global_statistic_info = torch.sum(gathered_local_statistic_tensor,
                                              dim=0,
                                              dtype=torch.int32)
            torch.ops.trtllm.moe_hierarchical_statistic_update(
                global_statistic_info, self.statistic_flag_tensor,
                self.single_layer_load_balancer_ptr)

        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    _update_statistic()
            else:
                _update_statistic()

    def update_statistic_with_local_ids(self,
                                        local_raw_expert_ids: torch.Tensor,
                                        is_first_stage: bool,
                                        is_last_stage: bool,
                                        allreduce: Optional[AllReduce] = None):
        """
        Update statistics of the expert IDs, using local raw expert IDs.

        Args:
            local_raw_expert_ids: The local raw expert IDs
            is_first_stage: Whether this is the first stage
            is_last_stage: Whether this is the last stage
            allreduce: The allreduce object
        """
        assert self.func_called_count["done_wait_gpu_stage"] == 1
        assert self.func_called_count[
            "update_statistic_with_gathered_statistic"] == 0
        assert self.func_called_count["update_statistic_with_global_ids"] == 0
        self.func_called_count["update_statistic_with_local_ids"] += 1

        def _update_statistic():
            if is_last_stage:
                global_statistic_info = allreduce(self.local_statistic_tensor)
                torch.ops.trtllm.moe_hierarchical_statistic_update(
                    global_statistic_info, self.statistic_flag_tensor,
                    self.single_layer_load_balancer_ptr)

        if self.updates_enabled:
            self.update_local_statistic(local_raw_expert_ids, is_first_stage,
                                        is_last_stage)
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

    def update_statistic_with_global_ids(self,
                                         gathered_raw_expert_ids: torch.Tensor,
                                         is_first_stage: bool,
                                         is_last_stage: bool):
        """
        Update statistics of the expert IDs, using gathered raw expert IDs from all ranks.

        Args:
            gathered_raw_expert_ids: The gathered raw expert IDs from all ranks
            is_first_stage: Whether this is the first stage
            is_last_stage: Whether this is the last stage
        """
        assert self.func_called_count["done_wait_gpu_stage"] == 1
        assert self.func_called_count[
            "update_statistic_with_gathered_statistic"] == 0
        assert self.func_called_count["update_statistic_with_local_ids"] == 0
        self.func_called_count["update_statistic_with_global_ids"] += 1
        if self.updates_enabled:
            if do_multi_stream():
                self.event_dict[EventType.Main].record()
                with torch.cuda.stream(self.aux_stream):
                    self.event_dict[EventType.Main].wait()
                    torch.ops.trtllm.moe_load_balance_statistic(
                        gathered_raw_expert_ids, self.statistic_flag_tensor,
                        self.single_layer_load_balancer_ptr, is_first_stage,
                        is_last_stage)
            else:
                torch.ops.trtllm.moe_load_balance_statistic(
                    gathered_raw_expert_ids, self.statistic_flag_tensor,
                    self.single_layer_load_balancer_ptr, is_first_stage,
                    is_last_stage)

    def route(self,
              token_selected_experts: torch.Tensor,
              offset_by_ep_rank: bool = False) -> torch.Tensor:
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
            token_selected_experts, offset_by_ep_rank,
            self.single_layer_load_balancer_ptr)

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


# Global variable to store the current active MoE load balancer instance
_current_moe_load_balancer = threading.local()


class BaseMoeLoadBalancer(ABC):
    """Model-level lifecycle shared by every MoE load-balancer mode.

    Model construction enters the balancer as a context manager so that MoE
    layers register through ``get_moe_load_balancer``. The engine drives each
    forward through ``MoeLoadBalancerIterContext`` (``set_iter_info``,
    ``start_iter``, and ``end_iter`` or, when the forward raises,
    ``abort_iter``), and workers release resources with a collective
    ``shutdown``. Subclasses initialize ``_previous_balancer``,
    ``enable_statistic``, ``enable_update_weights`` and
    ``next_layer_repeated_count``.
    """

    @abstractmethod
    def is_static_routing(self) -> bool:
        """Whether the placement stays fixed, so no iteration hooks run."""

    def is_dynamic_routing(self) -> bool:
        return not self.is_static_routing()

    @abstractmethod
    def set_repeated_for_next_layer(self, repeated_count: int) -> None:
        """Set how many times the next added layer is invoked per forward."""

    @contextmanager
    def unbalanced_layer(self):
        """Build the next MoE layer as plain EP, outside this balancer.

        For a layer no implementation supporting this balancer's mode can
        serve (``moe_resolution.resolve_moe_impl``). While the context is open
        this balancer is not the current one, so the layer registers nothing:
        no slots, statistics or decisions cover it. The repeat count set for
        the next layer was meant for that layer and is dropped with it. The
        balancer is current again afterwards, also on error.
        """
        if get_moe_load_balancer() is not self:
            raise RuntimeError(
                "only the current load balancer can build a layer outside it")
        del _current_moe_load_balancer.instance
        try:
            yield
        finally:
            _current_moe_load_balancer.instance = self
            self.next_layer_repeated_count = None

    @abstractmethod
    def add_layer(self,
                  expert_count: int,
                  top_k: int,
                  slot_count_per_rank: int,
                  aux_stream: Optional[torch.cuda.Stream] = None):
        """Register one MoE layer and return its layer load balancer."""

    @abstractmethod
    def register_weight_slots_after_to_cuda(self) -> None:
        """Register weight slots after the model has been moved to CUDA."""

    @abstractmethod
    def finalize_model(self) -> None:
        """Finish model-level setup after every layer has been added."""

    @abstractmethod
    def set_warm_up_iter_count(self, iter_count: int) -> None:
        """Set the number of warm-up iterations."""

    @abstractmethod
    def start_iter(self) -> None:
        """Start one forward iteration."""

    @abstractmethod
    def end_iter(self) -> None:
        """End the current forward iteration."""

    def abort_iter(self, error: BaseException) -> None:
        """End an iteration whose forward raised ``error``; defaults to ``end_iter``."""
        self.end_iter()

    @abstractmethod
    def shutdown(self, local_safe: bool = True) -> bool:
        """Collectively release resources; return False if any rank is unsafe."""

    def prepare_runtime(
        self, model: torch.nn.Module,
        decode_tokens: Sequence[int] = ()) -> None:
        """Finish the setup that needs the loaded model, before the KV cache is sized.

        ``decode_tokens`` are the tokens per GPU per forward of every CUDA graph
        bucket the deployment decodes in. Every rank must call it. Nothing by
        default.
        """

    def observe_scheduled_batch(
            self,
            num_generation_requests: int,
            generation_only: bool,
            is_warmup: bool,
            generation_progress: GenerationProgress,
            generation_rows: Optional[Tuple[int, int]] = None) -> None:
        """See the batch the executor is about to run. Nothing by default.

        Args:
            num_generation_requests: The generation requests of the batch.
            generation_only: Whether the batch runs no context request.
            is_warmup: Whether the executor is warming up.
            generation_progress: ``generation_progress(start, stop)`` sums, over
                the generation requests ``[start, stop)``, the tokens they
                still have to produce, how many of them are requests and the
                tokens they accept per step.
            generation_rows: ``[start, stop)`` of the forward's local tokens
                that the generation requests' tokens fill (after the context
                tokens).
        """

    def iteration_stats(self) -> Optional[Dict[str, int | float]]:
        """Counters the executor reports with its iteration statistics, under
        ``moeLoadBalancerStats``. None by default."""
        return None

    def set_iter_info(self, enable_statistic: Optional[bool],
                      enable_update_weights: Optional[bool]):
        if enable_statistic is not None:
            self.enable_statistic = enable_statistic
        if enable_update_weights is not None:
            self.enable_update_weights = enable_update_weights

    def __enter__(self):
        """
        Enter the context manager.

        Returns:
            The load balancer instance
        """
        # Save the previous load balancer (if any)
        try:
            self._previous_balancer = getattr(_current_moe_load_balancer,
                                              'instance', None)
        except AttributeError:
            self._previous_balancer = None

        # Set the current instance as the active load balancer
        _current_moe_load_balancer.instance = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Exit the context manager.

        Args:
            exc_type: The exception type
            exc_val: The exception value
            exc_tb: The exception traceback

        Returns:
            False to not suppress exceptions
        """
        # Restore the previous load balancer
        if self._previous_balancer is not None:
            _current_moe_load_balancer.instance = self._previous_balancer
        else:
            delattr(_current_moe_load_balancer, 'instance')

        # Do not suppress exceptions
        return False


class MoeLoadBalancer(BaseMoeLoadBalancer):
    """
    A class representing a Mixture of Experts (MoE) load balancer.
    This class can be used as a context manager to manage the lifecycle of a MoeLoadBalancer.
    """

    def __init__(
            self,
            ep_rank: int,
            ep_size: int,
            layer_updates_per_iter: int,
            shared_memory_base_name: Optional[str] = None,
            warmup_placement: Optional["WarmupPlacementController"] = None):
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
        self.load_balancer_impl = _tbr.MoeLoadBalancer(ep_rank, ep_size,
                                                       layer_updates_per_iter)
        self._previous_balancer = None
        self.single_layer_load_balancers = []
        self.shared_memory_base_name = shared_memory_base_name or os.getenv(
            'TRTLLM_EPLB_SHM_NAME', 'moe_shared')
        self._setup_mpi_comm()
        self.is_shutdown = False

        self.iter_id = 0
        self.in_iter = False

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
        # if we don't update, then it is statistic routing.
        return self.layer_updates_per_iter == 0

    def _setup_mpi_comm(self):
        global_mpi_comm = tensorrt_llm.mpi_comm()
        shared_mpi_comm = global_mpi_comm.Split_type(
            split_type=MPI.COMM_TYPE_SHARED)
        shared_size = shared_mpi_comm.Get_size()
        local_size = tensorrt_llm.local_mpi_size()
        assert shared_size == local_size, \
            f"Interesting, shared size {shared_size} is not same as local size {local_size}"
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
        aux_stream: Optional[torch.cuda.Stream] = None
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
            expert_count, top_k, slot_count_per_rank)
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
            aux_stream=aux_stream)
        single_layer_load_balancer.set_shared_memory_base_name(
            self.shared_memory_base_name)
        self.single_layer_load_balancers.append(single_layer_load_balancer)
        return single_layer_load_balancer

    def register_weight_slots_after_to_cuda(self):
        """
        Register weights after model has been moved to cuda, should be invoked after model.to("cuda") and before finalize_model.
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
            raise RuntimeError(
                "Cannot reconfigure EPLB mask while an iteration is active")
        self.load_balancer_impl.reconfigure_mask_only(list(dead_ranks))

    def start_iter(self):
        """
        Start a new iteration.
        """
        assert self.in_iter == False, "already in forward"
        self.in_iter = True
        self.load_balancer_impl.start_iter(self.iter_id, self.enable_statistic,
                                           self.enable_update_weights)

    def end_iter(self):
        """
        End the current iteration.

        Args:
            iter_id: The ID of the iteration to end
        """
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
        return f"MoeLoadBalancer(ep_rank={self.ep_rank}, ep_size={self.ep_size}, layer_updates_per_iter={self.layer_updates_per_iter})"


moe_model_arch_list = [
    'DeepseekV3ForCausalLM',
    'DeepseekV32ForCausalLM',
    'DeepseekV4ForCausalLM',
    'DeepseekV41ForCausalLM',
    'DeepseekV41ForConditionalGeneration',
    'GlmMoeDsaForCausalLM',
    'GptOssForCausalLM',
    'KimiK25ForConditionalGeneration',
    'KimiK3ForConditionalGeneration',
    'KimiLinearForCausalLM',
    'MixtralForCausalLM',
    'Llama4ForConditionalGeneration',
    'NemotronHForCausalLM',
    'NemotronH_Omni_Reasoning_V3',
    'NemotronShortcutForCausalLM',
    'Qwen2MoeForCausalLM',
    'Qwen3MoeForCausalLM',
    'Qwen3_5MoeForCausalLM',
    'Qwen4ExpForCausalLM',
    'Qwen4ExpForConditionalGeneration',
    # Composite MoE VLMs are routed through their top-level
    # ConditionalGeneration arch, so EPLB setup must recognize those here (the
    # text-only arches above never match for the VLM wrapper). The inner MoE LM
    # (Qwen3MoeForCausalLM / Qwen3_5MoeForCausalLM) inherits the setup() state
    # via the wrapper's deepcopy of model_config. Same pattern as
    # Llama4ForConditionalGeneration.
    'Qwen3VLMoeForConditionalGeneration',
    'Qwen3_5MoeForConditionalGeneration',
]

# Architectures the engine balances under adaptive EPLB, or under standard
# online/slot-replicated EPLB (without ``initial_global_assignments`` and with
# either ``layer_updates_per_iter > 0`` or redundant ``num_slots > num_experts``).
# Static 1-slot-per-expert placements (with ``initial_global_assignments`` or
# identity ``num_slots == num_experts`` and ``layer_updates_per_iter == 0``)
# create no engine balancer: the Kimi K3.1 targets read a static expert
# placement from ``moe_config.load_balancer`` themselves (sm_107 dep16, sm_103
# DEP16).
adaptive_only_moe_model_arch_list = [
    'KimiK31ForConditionalGeneration',
]


def _pretrained_num_experts(pretrained_config) -> Optional[int]:
    """Return routed expert count from ``pretrained_config`` (or its ``text_config``), or None."""
    for cfg in (pretrained_config,
                getattr(pretrained_config, "text_config", None)):
        if cfg is None:
            continue
        for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return None


def _balances_architecture(
    architecture: Optional[str],
    mode: str,
    config: Optional[object] = None,
    num_experts: Optional[int] = None,
) -> bool:
    """Whether the engine balances ``architecture`` under the EPLB config's
    ``mode``: an architecture of ``moe_model_arch_list`` under any mode, or one
    of ``adaptive_only_moe_model_arch_list`` under ``adaptive`` or standard
    default-slot online/redundant-slot EPLB (never 1:1 static placement)."""
    if architecture in moe_model_arch_list:
        return True
    if architecture not in adaptive_only_moe_model_arch_list:
        return False
    if mode == "adaptive":
        return True
    if mode == "standard" and config is not None:
        if getattr(config, "initial_global_assignments", None) is not None:
            return False
        updates = getattr(config, "layer_updates_per_iter", 0) or 0
        if updates > 0:
            return True
        num_slots = getattr(config, "num_slots", None)
        if num_slots is not None and num_experts is not None:
            return num_slots > num_experts
    return False


#: The EPLB modes ``moe_load_balancer_mode`` reports.
MOE_LOAD_BALANCER_MODES = frozenset(
    {"static", "online", "per_layer_dynamic", "adaptive"})


def moe_load_balancer_mode(model_config,
                           mapping: Optional[Mapping]) -> Optional[str]:
    """Return the EPLB mode the engine runs this model with, or None.

    ``maybe_create_moe_load_balancer`` creates a balancer exactly when this
    returns a mode, so code that decides before the model is built, such as
    the modeling_v2 resolver, agrees with the loader on whether EPLB runs.

    Args:
        model_config: The model's ``ModelConfig``. Its ``moe_load_balancer``
            and the first of ``pretrained_config.architectures`` are read.
        mapping: The mapping the model is built with.

    Returns:
        ``"static"`` for standard EPLB that keeps its initial placement
        (``layer_updates_per_iter == 0``), ``"online"`` for standard EPLB
        that updates layers, ``"per_layer_dynamic"`` for per-layer dynamic
        EPLB, ``"adaptive"`` for adaptive EPLB, and None when no balancer is
        created: no ``moe_load_balancer`` config, an architecture the mode
        does not balance (outside ``moe_model_arch_list``, or of
        ``adaptive_only_moe_model_arch_list`` under another mode than
        adaptive), a single EP rank, or smart routing
        (``moe_cluster_size > 1``).
    """
    config = model_config.moe_load_balancer
    if config is None or mapping is None:
        return None
    architectures = getattr(model_config.pretrained_config, "architectures",
                            None) or [None]
    mode = getattr(config, "mode", "standard")
    num_experts = _pretrained_num_experts(model_config.pretrained_config)
    if not _balances_architecture(architectures[0], mode, config, num_experts):
        return None
    if mapping.moe_ep_size <= 1 or mapping.moe_cluster_size > 1:
        return None
    if mode == "standard":
        return "online" if config.layer_updates_per_iter > 0 else "static"
    return mode


def maybe_create_moe_load_balancer(
    model_config, mapping: Optional[Mapping]
) -> AbstractContextManager[BaseMoeLoadBalancer | None]:
    ep_rank = model_config.mapping.moe_ep_rank
    ep_size = model_config.mapping.moe_ep_size
    model_arch = model_config.pretrained_config.architectures[0]
    using_ep = mapping and mapping.moe_ep_size > 1
    config = model_config.moe_load_balancer
    mode = getattr(config, "mode", "standard")
    num_experts = _pretrained_num_experts(model_config.pretrained_config)
    in_supported_model_arch = _balances_architecture(model_arch, mode, config,
                                                     num_experts)
    using_smart_router = mapping and mapping.moe_cluster_size > 1
    moe_load_balancer: AbstractContextManager[BaseMoeLoadBalancer
                                              | None] = nullcontext()
    if config is not None and mode in ("per_layer_dynamic", "adaptive"):
        name = "per-layer dynamic" if mode == "per_layer_dynamic" else "adaptive"
        if not in_supported_model_arch:
            raise ValueError(f"{name} EPLB does not support model architecture "
                             f"{model_arch!r}")
        if not using_ep:
            raise ValueError(f"{name} EPLB requires expert "
                             "parallelism (moe_ep_size > 1)")
        if using_smart_router:
            raise ValueError(f"{name} EPLB is incompatible with smart routing "
                             "(moe_cluster_size > 1)")
    if getattr(config, "warmup_placement", None) is not None:
        if not in_supported_model_arch:
            raise ValueError(
                f"warmup placement does not support model architecture {model_arch!r}"
            )
        if not using_ep:
            raise ValueError(
                "warmup placement requires expert parallelism (moe_ep_size > 1)"
            )
        if using_smart_router:
            raise ValueError(
                "warmup placement is incompatible with smart routing (moe_cluster_size > 1)"
            )
        if mapping.world_size != ep_size:
            raise ValueError(
                "warmup placement requires pure expert parallelism: "
                f"world size {mapping.world_size} != moe_ep_size {ep_size}")

    if moe_load_balancer_mode(model_config, mapping) is not None:
        config.setup(ep_rank=ep_rank, ep_size=ep_size)
        if mode == "per_layer_dynamic":
            from .per_layer_dynamic_eplb import PerLayerDynamicMoeLoadBalancer

            moe_load_balancer = PerLayerDynamicMoeLoadBalancer(
                ep_rank=ep_rank,
                ep_size=ep_size,
                config=config,
                mapping=mapping,
            )
            logger.info(
                "Created per-layer dynamic MoE LoadBalancer, num_slots=%s, "
                "auxiliary_sms=%s, planner=%s, helper_slot_mode=%s...",
                config.num_slots,
                getattr(config, "auxiliary_sms", 4),
                getattr(config, "planner", "halo_q"),
                getattr(config, "helper_slot_mode", "per_layer_resident"),
            )
        elif mode == "adaptive":
            from tensorrt_llm._utils import normalize_disagg_role

            from .adaptive_eplb import AdaptiveMoeLoadBalancer

            # The role the launcher exports to every rank of the server: a context server is
            # refused, an aggregated one balances only the steps without context tokens.
            role = normalize_disagg_role(os.environ.get("TRTLLM_DISAGG_ROLE"))
            moe_load_balancer = AdaptiveMoeLoadBalancer(ep_rank=ep_rank,
                                                        ep_size=ep_size,
                                                        config=config,
                                                        mapping=mapping,
                                                        server_role=role)
            logger.info("Created adaptive MoE LoadBalancer, num_slots=%s...",
                        config.num_slots)
        elif mode == "standard":
            if config.layer_updates_per_iter > 0:
                # TODO: remove this when supported.
                # cpu_arch = platform.machine().lower()
                # assert cpu_arch == 'aarch64', "online load balancer only support aarch64, e.g. GB200 now, x86 coming soon."
                pass

            warmup_placement = _create_warmup_placement(model_config, ep_rank,
                                                        ep_size)
            moe_load_balancer = MoeLoadBalancer(
                ep_rank=ep_rank,
                ep_size=ep_size,
                layer_updates_per_iter=config.layer_updates_per_iter,
                warmup_placement=warmup_placement)
            logger.info(
                "Created standard MoE LoadBalancer, layer_updates_per_iter=%s, "
                "warmup placement %s...",
                config.layer_updates_per_iter,
                "on" if warmup_placement is not None else "off",
            )
        else:
            raise ValueError(f"Unknown MoE load-balancer mode: {mode!r}")
    return moe_load_balancer


def _create_warmup_placement(
        model_config: "ModelConfig", ep_rank: int,
        ep_size: int) -> Optional["WarmupPlacementController"]:
    """The controller of ``moe_load_balancer.warmup_placement``, or None when unset."""
    from .moe_warmup_placement import (OnlineDriftConfig,
                                       WarmupPlacementController,
                                       register_controller)
    settings = getattr(model_config.moe_load_balancer, "warmup_placement", None)
    if settings is None:
        return None
    # MoE layers past the target's decoder layers are draft (MTP) layers.
    text_config = getattr(model_config.pretrained_config, "text_config", None)
    if text_config is None:
        text_config = model_config.pretrained_config
    num_layers = getattr(text_config, "num_hidden_layers", None)
    drift_config = OnlineDriftConfig(step_ema=settings.step_ema,
                                     drift_alpha=settings.drift_alpha)
    controller = WarmupPlacementController(settings,
                                           ep_rank=ep_rank,
                                           ep_size=ep_size,
                                           num_target_layers=num_layers,
                                           drift_config=drift_config)
    register_controller(controller)
    return controller


class MoeLoadBalancerIterContext:

    def __init__(self,
                 moe_load_balancer: Optional[BaseMoeLoadBalancer],
                 enable_statistic: Optional[bool] = None,
                 enable_updates: Optional[bool] = None):
        self.moe_load_balancer = moe_load_balancer
        self.enable_statistic = enable_statistic
        self.enable_updates = enable_updates

    def __enter__(self):
        """
        Enter the context manager.

        Returns:
            The MoeLoadBalancerIterContext instance
        """
        if self.moe_load_balancer is not None and not self.moe_load_balancer.is_static_routing(
        ):
            self.moe_load_balancer.set_iter_info(self.enable_statistic,
                                                 self.enable_updates)
            self.moe_load_balancer.start_iter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Exit the context manager.

        Args:
            exc_type: The exception type
            exc_val: The exception value
            exc_tb: The exception traceback

        Returns:
            False to not suppress exceptions
        """
        if self.moe_load_balancer is not None and not self.moe_load_balancer.is_static_routing(
        ):
            if exc_type is None:
                self.moe_load_balancer.end_iter()
            else:
                self.moe_load_balancer.abort_iter(exc_val)
        return False


def get_moe_load_balancer() -> Optional[BaseMoeLoadBalancer]:
    """
    Get the current active MoE load balancer instance.

    Returns:
        The current active load balancer instance, or None if not in a load-balancer context
    """
    try:
        return getattr(_current_moe_load_balancer, 'instance', None)
    except AttributeError:
        return None


def moe_load_balancer_set_repeated_for_next_layer(repeat_count: int):
    """
    Set repeated count for next Single Layer created.

    Args:
        repeat_count: repeated count
    """
    load_balancer = get_moe_load_balancer()
    if load_balancer is not None:
        load_balancer.set_repeated_for_next_layer(repeat_count)


def moe_load_balancer_add_single_layer(
    expert_count: int,
    top_k: int,
    slot_count_per_rank: int,
    aux_stream: Optional[torch.cuda.Stream] = None
) -> Optional[SingleLayerMoeLoadBalancer]:
    """
    Add a new layer to the current active MoeLoadBalancer.

    Args:
        expert_count: The number of experts in the layer
        top_k: The number of experts each token selects
        slot_count_per_rank: The number of slots per rank
        aux_stream: The auxiliary stream for overlapping

    Returns:
        A SingleLayerMoeLoadBalancer instance for the new layer, or None if not in a MoeLoadBalancer context
    """
    load_balancer = get_moe_load_balancer()
    if load_balancer is not None:
        return load_balancer.add_layer(expert_count, top_k, slot_count_per_rank,
                                       aux_stream)
    return None
