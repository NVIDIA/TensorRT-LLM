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

"""Shared host copies of experts for online weight updates."""

import gc
from multiprocessing import resource_tracker, shared_memory
from typing import Callable, List, Optional

import numpy as np
import torch
from mpi4py import MPI

import tensorrt_llm
from tensorrt_llm._torch.mmap_utils import advise_tensor_pageout


class HostMoeTensorSharer:
    """
    A class representing a host tensor sharer.
    """

    def __init__(self, layer_id: int, expert_count: int, shared_mpi_comm: MPI.Comm):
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
        self.expert_end = (self.local_rank + 1) * self.expert_count // self.local_size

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
        assert isinstance(self.shared_memory_base_name, str), (
            "self.shared_memory_base_name must be a string"
        )
        shared_memory_name = f"{self.shared_memory_base_name}_l{self.layer_id}_lr{rank}_all"
        return shared_memory_name

    def pre_register_host_tensor_with_shape(self, expert_id: int, name: str, dtype, tensor_shape):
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
        self._record_layout(name, dtype, tensor_shape)

    def _record_layout(self, name: str, dtype: torch.dtype, shape: torch.Size) -> None:
        """All local and remote experts must agree on the layout of each shared weight."""
        expected = self.name_info.setdefault(name, (dtype, shape))
        assert expected == (dtype, shape), (
            f"{name} has dtype={dtype}, shape={shape}, expected dtype={expected[0]}, shape={expected[1]}"
        )

    def share_host_tensor_with_shape(self, expert_id: int, name: str, t: torch.Tensor):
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
        assert t.is_contiguous(), "t.is_contiguous() must be True"
        assert (expert_id, name) not in self.shared_tensors.keys()
        assert self.expert_start <= expert_id < self.expert_end
        self._record_layout(name, t.dtype, t.shape)
        self.shared_tensors[(expert_id, name)] = t

    @staticmethod
    def align_size(size: int):
        return (size + 256 - 1) // 256 * 256

    def add_raw_host_weight_for_unmap(self, raw_weight_tensors: List[torch.Tensor]):
        """
        Add a raw weight (mmapped Tensor) to HostMoeTensorSharer for later `madvise` to save host memory.

        Args:
            raw_weight_tensors: A list of raw weight tensors
        """
        self.loaded_shared_weights.extend(raw_weight_tensors)

    def finalize_layer_weights(self):
        self.names = list(sorted(self.name_info.keys()))
        assert len(self.shared_tensors.keys()) == (self.expert_end - self.expert_start) * len(
            self.names
        )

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
            shm = shared_memory.SharedMemory(name=shm_name, create=True, size=total_size)
        except FileExistsError:
            tensorrt_llm.logger.warning(
                f"Found exist EPLB shared memory name: {shm_name}, unlinking..."
            )
            existing_shm = shared_memory.SharedMemory(name=shm_name)
            existing_shm.close()
            existing_shm.unlink()
            shm = shared_memory.SharedMemory(name=shm_name, create=True, size=total_size)
        self.own_shm = shm

        offset = 0
        for name in self.names:
            for expert_id in range(self.expert_start, self.expert_end):
                t = self.shared_tensors[(expert_id, name)].contiguous().cpu()
                data_size = t.numel() * t.element_size()
                aligned_size = self.align_size(data_size)
                shm.buf[offset : offset + data_size] = (
                    t.flatten().view(torch.int8).numpy().tobytes()
                )
                dtype = t.dtype
                tensor_shape = t.shape
                elt_count = t.numel()
                st = torch.frombuffer(shm.buf, dtype=dtype, offset=offset, count=elt_count).view(
                    tensor_shape
                )
                key = (expert_id, name)
                assert key not in self.host_weights.keys(), f"key={key} already exists"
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
                data_size = torch.tensor([], dtype=dtype).element_size() * elt_count
                aligned_size = self.align_size(data_size)
                for expert_id in range(rank_expert_start, rank_expert_end):
                    t = torch.frombuffer(shm.buf, dtype=dtype, offset=offset, count=elt_count).view(
                        shape
                    )
                    key = (expert_id, name)
                    assert key not in self.host_weights.keys(), f"key={key} already exists"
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
