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

# Adapted from
# https://github.com/deepseek-ai/DeepEP/blob/aae9fa9a6dd0fec2a723fbb85ec4b22460fab670/README.md
import os
import weakref
from contextlib import contextmanager
from typing import Iterator, List, Optional, Tuple, Union

import torch
from torch.utils._python_dispatch import _disable_current_modes

from tensorrt_llm._errors import CollectiveInitError
from tensorrt_llm._utils import mpi_comm, mpi_disabled
from tensorrt_llm.mapping import Mapping

from .moe_comm_timeout_guard import register_moe_comm_timeout_proxy

try:
    from tensorrt_llm import deep_ep
    from tensorrt_llm.deep_ep import Buffer
    deep_ep_installed = True
except ImportError as e:
    # An ImportError chained to an AttributeError (from
    # tensorrt_llm.__getattr__) means deep_ep raised while importing; surface
    # it instead of silently disabling DeepEP.
    if isinstance(e.__cause__, AttributeError):
        raise
    deep_ep_installed = False


class _DeepEPTimeoutProxy:
    """Applies MoE communication timeouts to DeepEP's normal kernels.

    DeepEP keeps the kernel timeout and its CPU-side wait timeout
    process-wide, so one proxy serves every buffer. Low-latency kernels do not
    use them.
    """

    name = "DeepEP"

    def set_timeout_seconds(self, seconds: Optional[int]) -> None:
        # DeepEP restores its compile-time defaults for 0.
        deep_ep.set_timeout_seconds(0 if seconds is None else seconds)


_TIMEOUT_PROXY = _DeepEPTimeoutProxy()


class _DeepEpSizeRecord:
    """Lightweight weak-referenceable record of a DeepEP buffer's requested sizes.

    Kept on the wrapper and registered with ``DeepEpProvider`` so report threads
    never hold a strong reference to ``deep_ep.Buffer`` (whose destructor runs a
    collective intranode barrier).
    """

    __slots__ = ("__weakref__", "num_nvl_bytes", "num_rdma_bytes")

    def __init__(self, num_nvl_bytes: int, num_rdma_bytes: int) -> None:
        self.num_nvl_bytes = num_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes


class DeepEPBootstrapError(CollectiveInitError):
    """Collective initialization failed; continuing with another backend is unsafe."""


def get_deep_ep_group(mapping: Mapping) -> torch.distributed.ProcessGroup:
    """Resolve EP-only MoE layers against the executor's TP mesh."""
    if mapping.moe_tp_size != 1 or mapping.moe_ep_size != mapping.tp_size:
        raise RuntimeError(
            "DeepEP requires an EP group matching the TP group (moe_tp_size=1)")
    group = mapping.tp_group_pg
    if group.size() != mapping.moe_ep_size or group.rank(
    ) != mapping.moe_ep_rank:
        raise RuntimeError(
            "DeepEP's TP process group does not match the layer's EP mapping")
    return group


@contextmanager
def deep_ep_preflight(mapping: Mapping) -> Iterator[None]:
    """Agree on local validation failures before any rank allocates a native buffer."""
    if not mpi_disabled():
        yield
        return
    group = get_deep_ep_group(mapping)
    reason = None
    try:
        yield
    except Exception as exc:
        reason = str(exc)
    reasons = [None] * group.size()
    try:
        with _disable_current_modes():
            torch.distributed.all_gather_object(reasons, reason, group=group)
    except Exception as exc:
        raise DeepEPBootstrapError(
            "DeepEP preflight collective failed") from exc
    for reason in reasons:
        if reason is not None:
            raise RuntimeError(f"DeepEP unavailable on an EP rank: {reason}")


class _DeepEPBufferGroup:
    """Own the bootstrap communicator shared by normal and low-latency buffers."""

    def __init__(self, mapping: Mapping) -> None:
        self.comm = None
        self.group = None
        self.buffer = None
        self._bootstrap_error: DeepEPBootstrapError | None = None
        self._monitor_record: _DeepEpSizeRecord | None = None
        if mpi_disabled():
            self.group = get_deep_ep_group(mapping)
            self.world_size = self.group.size()
        else:
            self.comm = mpi_comm().Split(mapping.pp_rank, mapping.moe_ep_rank)
            self.world_size = self.comm.Get_size()

    def __del__(self) -> None:
        if getattr(self, "comm", None) is not None:
            self.comm.Free()

    def _create_buffer(self, num_nvl_bytes: int, num_rdma_bytes: int,
                       **kwargs) -> None:
        if self._bootstrap_error is not None:
            raise self._bootstrap_error
        del self.buffer  # Destruct before Construct.
        self.buffer = None
        self._monitor_record = None
        try:
            # Object collectives stage real tensors even during meta model construction.
            with _disable_current_modes():
                self.buffer = Buffer(self.group,
                                     num_nvl_bytes,
                                     num_rdma_bytes,
                                     comm=self.comm,
                                     **kwargs)
        except Exception as exc:
            self._bootstrap_error = DeepEPBootstrapError(
                f"DeepEP native buffer initialization failed: {exc}")
            raise self._bootstrap_error from exc


class VariableLengthBuffer(_DeepEPBufferGroup):
    """ A wrapper of deep_ep.Buffer that accepts future size change
    """

    def __init__(self, mapping: Mapping):
        super().__init__(mapping)
        register_moe_comm_timeout_proxy(_TIMEOUT_PROXY)

    def reserve(self, hidden_size: int, hidden_dtype: torch.dtype):
        """ Ensure the buffer capacity is large enough.

            Reserve is a collective operation that requires all EP ranks to be sync
        """
        # NOTES: you may also replace `get_*_config` with your auto-tuned results via all the tests
        num_nvl_bytes, num_rdma_bytes = 0, 0
        hidden_bytes = hidden_size * max(hidden_dtype.itemsize,
                                         torch.bfloat16.itemsize)
        world_size = self.world_size
        for config in (Buffer.get_dispatch_config(world_size),
                       Buffer.get_combine_config(world_size)):
            num_nvl_bytes = max(
                config.get_nvl_buffer_size_hint(hidden_bytes, world_size),
                num_nvl_bytes)
            num_rdma_bytes = max(
                config.get_rdma_buffer_size_hint(hidden_bytes, world_size),
                num_rdma_bytes)

        # Allocate a buffer if not existed or not enough buffer size
        if self.buffer is None or self.buffer.num_nvl_bytes < num_nvl_bytes or self.buffer.num_rdma_bytes < num_rdma_bytes:
            if self.buffer is not None:
                num_nvl_bytes = max(num_nvl_bytes, self.buffer.num_nvl_bytes)
                num_rdma_bytes = max(num_rdma_bytes, self.buffer.num_rdma_bytes)
            self._create_buffer(num_nvl_bytes, num_rdma_bytes)
            self._monitor_record = _DeepEpSizeRecord(
                int(self.buffer.num_nvl_bytes), int(self.buffer.num_rdma_bytes))
        elif getattr(self, "_monitor_record", None) is None:
            self._monitor_record = _DeepEpSizeRecord(
                int(self.buffer.num_nvl_bytes), int(self.buffer.num_rdma_bytes))
        from tensorrt_llm._torch.memory.monitor import providers

        providers.register_component(providers.DeepEpProvider,
                                     self._monitor_record,
                                     torch.cuda.current_device())

    def dispatch(self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                 topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                 num_experts: int, global_expert_id_offset: int, all_rank_max_num_tokens: int, ep_size: int, use_cuda_graph: bool) -> \
            Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, List, Tuple]:
        # NOTES: an optional `previous_event` means a CUDA event captured that you want to make it as a dependency
        # of the dispatch kernel, it may be useful with communication-computation overlap. For more information, please
        # refer to the docs of `Buffer.dispatch`

        # Calculate layout before actual dispatch
        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event = \
            self.buffer.get_dispatch_layout(topk_idx, num_experts)
        assert event.event is None

        # Do MoE dispatch
        # For more advanced usages, please refer to the docs of the `dispatch` function
        if use_cuda_graph:
            num_worst_tokens = all_rank_max_num_tokens * ep_size
        else:
            num_worst_tokens = 0
        recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event = \
            self.buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                                 num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                                 is_token_in_rank=is_token_in_rank, num_tokens_per_expert=num_tokens_per_expert,
                                 global_expert_id_offset=global_expert_id_offset, num_worst_tokens=num_worst_tokens)
        assert event.event is None

        # For event management, please refer to the docs of the `EventOverlap` class
        return recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle

    def combine(self, x: torch.Tensor, handle: Tuple) -> torch.Tensor:
        # Do MoE combine
        # For more advanced usages, please refer to the docs of the `combine` function
        combined_x, _, event = self.buffer.combine(x, handle)
        assert event.event is None

        # For event management, please refer to the docs of the `EventOverlap` class
        return combined_x


class VariableLengthLowLatencyBuffer(_DeepEPBufferGroup):
    """ A wrapper of deep_ep.Buffer that accepts future size change
    """

    def __init__(self, mapping: Mapping):
        super().__init__(mapping)
        self.num_experts = None

    def reserve(self, num_max_dispatch_tokens_per_rank: int, hidden_size: int,
                num_experts: int):
        """ Ensure the buffer capacity is large enough.

            Reserve is a collective operation that requires all EP ranks to be sync
        """
        # NOTES: the low-latency mode will consume much more space than the normal mode
        # So we recommend that `num_max_dispatch_tokens_per_rank` (the actual batch size in the decoding engine) should be less than 256
        world_size = self.world_size
        num_rdma_bytes = Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank, hidden_size, world_size,
            num_experts)
        allow_nvlink_for_low_latency_mode = (os.environ.get(
            "TRTLLM_DEEP_EP_DISABLE_P2P_FOR_LOW_LATENCY_MODE", "0") == "0")

        assert self.num_experts is None or self.num_experts == num_experts
        # Allocate a buffer if not existed or not enough buffer size
        if self.buffer is None or self.buffer.num_rdma_bytes < num_rdma_bytes:
            # NOTES: for best performance, the QP number **must** be equal to the number of the local experts
            assert num_experts % world_size == 0
            self._create_buffer(0,
                                num_rdma_bytes,
                                low_latency_mode=True,
                                num_qps_per_rank=num_experts // world_size,
                                allow_nvlink_for_low_latency_mode=
                                allow_nvlink_for_low_latency_mode)
            self.num_experts = num_experts
            self._monitor_record = _DeepEpSizeRecord(
                int(self.buffer.num_nvl_bytes), int(self.buffer.num_rdma_bytes))
        elif getattr(self, "_monitor_record", None) is None:
            self._monitor_record = _DeepEpSizeRecord(
                int(self.buffer.num_nvl_bytes), int(self.buffer.num_rdma_bytes))
        from tensorrt_llm._torch.memory.monitor import providers

        providers.register_component(providers.DeepEpProvider,
                                     self._monitor_record,
                                     torch.cuda.current_device())

    def low_latency_dispatch(self, hidden_states: torch.Tensor,
                             topk_idx: torch.Tensor,
                             num_max_dispatch_tokens_per_rank: int,
                             num_experts: int):
        assert num_experts == self.num_experts

        # Do MoE dispatch, compatible with CUDA graph (but you may restore some buffer status once you replay)
        recv_hidden_states, recv_expert_count, handle, event, hook = \
            self.buffer.low_latency_dispatch(hidden_states, topk_idx, num_max_dispatch_tokens_per_rank, num_experts, use_fp8=False)
        assert event.event is None
        assert hook is None

        # NOTES: the actual tensor will not be received only if you call `hook()`,
        # it is useful for double-batch overlapping, but **without any SM occupation**
        # If you don't want to overlap, please set `return_recv_hook=False`
        # Later, you can use our GEMM library to do the computation with this specific format
        return recv_hidden_states, recv_expert_count, handle

    def low_latency_combine(self, hidden_states: torch.Tensor,
                            topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                            handle: Tuple):
        # Do MoE combine, compatible with CUDA graph (but you may restore some buffer status once you replay)
        combined_hidden_states, event, hook = \
            self.buffer.low_latency_combine(hidden_states, topk_idx, topk_weights, handle)
        assert event.event is None
        assert hook is None

        # NOTES: the same behavior as described in the dispatch kernel
        return combined_hidden_states

    def low_latency_dispatch_fp4(self, hidden_states: torch.Tensor,
                                 scales: torch.Tensor, topk_idx: torch.Tensor,
                                 num_max_dispatch_tokens_per_rank: int,
                                 num_experts: int):
        assert num_experts == self.num_experts

        recv_hidden_states, recv_scales, recv_expert_count, handle, event, hook = \
            self.buffer.low_latency_dispatch_fp4(hidden_states, scales, topk_idx, num_max_dispatch_tokens_per_rank, num_experts)
        assert event.event is None
        assert hook is None

        return recv_hidden_states, recv_scales, recv_expert_count, handle

    def low_latency_combine_low_precision(self, precision: str,
                                          hidden_states: torch.Tensor,
                                          global_scales: Optional[torch.Tensor],
                                          topk_idx: torch.Tensor,
                                          topk_weights: torch.Tensor,
                                          handle: Tuple):
        """
            Arguments:
                precision: the precision of the low-precision kernel, "fp8" for FP8, "nvfp4" for NVFP4.
        """
        combined_hidden_states, event, hook = \
            self.buffer.low_latency_combine_low_precision(precision, hidden_states, global_scales, topk_idx, topk_weights, handle)
        assert event.event is None
        assert hook is None

        return combined_hidden_states

    def clean_low_latency_buffer(self, num_max_dispatch_tokens_per_rank: int,
                                 hidden: int, num_experts: int) -> None:
        self.buffer.clean_low_latency_buffer(num_max_dispatch_tokens_per_rank,
                                             hidden, num_experts)


class BufferPool:
    """ A pool that allocates buffers on demand.

        Although the pool interface allows creating multiple buffers, the
        current version of DeepEP supports at most one `deep_ep.Buffer` at a
        time. Please ensure that all references to `VariableLengthBuffer` are
        released before getting another buffer.
    """

    def __init__(self):
        self.buffers: dict[Mapping,
                           weakref.ReferenceType[VariableLengthBuffer]] = {}
        self.low_latency_buffers: dict[
            Mapping,
            weakref.ReferenceType[VariableLengthLowLatencyBuffer]] = {}

        self._pinned: list[VariableLengthBuffer
                           | VariableLengthLowLatencyBuffer] | None = None

    @contextmanager
    def pinned(self) -> Iterator[None]:
        """Retain borrowed wrappers until the outermost model-build scope ends."""
        if self._pinned is not None:
            yield
            return
        self._pinned = []
        try:
            yield
        finally:
            self._pinned = None

    def get_buffer(self, mapping: Mapping) -> VariableLengthBuffer:
        """ Get_buffer is a collective operation that requires all ranks to be sync
        """
        if mapping in self.buffers and self.buffers[mapping]() is not None:
            buffer = self.buffers[mapping]()
        else:
            buffer = VariableLengthBuffer(mapping)
            self.buffers[mapping] = weakref.ref(buffer)
        if self._pinned is not None:
            self._pinned.append(buffer)
        return buffer

    def get_low_latency_buffer(
            self, mapping: Mapping) -> VariableLengthLowLatencyBuffer:
        """ Get_low_latency_buffer is a collective operation that requires all ranks to be sync
        """
        if mapping in self.low_latency_buffers and self.low_latency_buffers[
                mapping]() is not None:
            buffer = self.low_latency_buffers[mapping]()
        else:
            buffer = VariableLengthLowLatencyBuffer(mapping)
            self.low_latency_buffers[mapping] = weakref.ref(buffer)
        if self._pinned is not None:
            self._pinned.append(buffer)
        return buffer


# The default pool
# You may create own pools for better resource management.
buffer_pool = BufferPool()
