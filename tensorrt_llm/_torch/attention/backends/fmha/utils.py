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

import math
from collections.abc import MutableMapping
from functools import lru_cache
from typing import TYPE_CHECKING, Optional

import torch
import triton

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.math_utils import ceil_div

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


def get_kv_page_offset(
    attn: "TrtllmAttention",
    metadata: "TrtllmAttentionMetadata",
    seq_offset: int,
    *,
    cache: Optional[MutableMapping[tuple[int, int], int]] = None,
) -> Optional[int]:
    """Return the V-page displacement relative to a K page ID."""
    manager = metadata.kv_cache_manager
    local_layer_idx = attn.local_layer_idx
    if local_layer_idx is None:
        local_layer_idx = int(attn.get_local_layer_idx(metadata))
    pool_mapping = metadata.host_kv_cache_pool_mapping
    pool_index = int(pool_mapping[local_layer_idx, 0])
    cache_key = (id(manager), pool_index)
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    # A cache view may use different page units and K/V roots from its owner.
    view_offset = getattr(manager, "get_attention_op_kv_page_offset", None)
    if view_offset is not None:
        kv_offset = view_offset(local_layer_idx)
        if kv_offset is not None and cache is not None:
            cache[cache_key] = kv_offset
        return kv_offset

    if isinstance(manager, KVCacheManagerV2):
        if manager._use_per_layer_page_tables:
            # The mapping indexes layers here, while kv_offset indexes lifecycle groups.
            key = manager.impl.get_page_index_converter(local_layer_idx, Role.KEY)
            value = manager.impl.get_page_index_converter(local_layer_idx, Role.VALUE)
            if key.scale != value.scale or key.expansion != value.expansion:
                return None
            kv_offset = (value.layer_offset - key.layer_offset) * key.expansion
        else:
            kv_offset = int(manager.kv_offset[pool_index])
        if kv_offset > 0:
            if cache is not None:
                cache[cache_key] = kv_offset
            return kv_offset
        return None

    if isinstance(manager, KVCacheManager):
        host_block_offsets = manager.host_kv_cache_block_offsets
        if host_block_offsets is None or host_block_offsets.ndim != 4:
            return None
        if pool_index >= host_block_offsets.shape[0]:
            return None

        rows = host_block_offsets[pool_index]
        if 0 <= seq_offset < rows.shape[0]:
            row_deltas = rows[seq_offset, 1] - rows[seq_offset, 0]
            positive = row_deltas[row_deltas > 0]
            if positive.numel() > 0:
                kv_offset = int(positive[0])
                if cache is not None:
                    cache[cache_key] = kv_offset
                return kv_offset
        all_deltas = rows[:, 1] - rows[:, 0]
        positive = all_deltas[all_deltas > 0]
        if positive.numel() == 0:
            return None
        kv_offset = int(positive[0])
        if cache is not None:
            cache[cache_key] = kv_offset
        return kv_offset

    raise TypeError(f"Unsupported KV cache manager: {type(manager).__name__}.")


@lru_cache(maxsize=128)
def get_trtllm_gen_context_workspace_size(
    dtype: torch.dtype,
    max_num_seq: int,
    max_num_tokens: int,
    num_heads: int,
    head_size: int,
    rotary_embedding_dim: int,
    fp8_context_fmha: bool,
) -> int:
    """Return the fused context-preprocessing workspace size in bytes."""
    if max_num_tokens == 0:
        return 0
    layout = thop.get_trtllm_gen_context_workspace_layout(
        dtype,
        max_num_seq,
        max_num_tokens,
        num_heads,
        head_size,
        rotary_embedding_dim,
        True,
        fp8_context_fmha,
    )
    return int(layout["total_size"])


@lru_cache(maxsize=128)
def get_trtllm_gen_generation_workspace_layout(
    dtype: torch.dtype,
    batch_beam: int,
    num_tokens: int,
    num_heads: int,
    head_size: int,
    num_kv_heads: int,
    rotary_embedding_dim: int,
    *,
    skip_fmha_workspace: bool = False,
) -> dict[str, int]:
    """Offsets and sizes of the fused generation-preprocessing workspace."""
    return thop.get_trtllm_gen_generation_workspace_layout(
        dtype,
        batch_beam,
        num_tokens,
        num_heads,
        head_size,
        rotary_embedding_dim,
        num_kv_heads,
        skip_fmha_workspace=skip_fmha_workspace,
    )


def prepare_generation_preprocess_workspace(
    attn: "TrtllmAttention",
    q: torch.Tensor,
    metadata: "TrtllmAttentionMetadata",
    workspace: torch.Tensor,
    *,
    skip_fmha_workspace: bool = False,
) -> None:
    """Grow the shared workspace for generation preprocessing before CUDA graph capture.

    The layout must use the same ``skip_fmha_workspace`` setting as the preprocess call.
    """
    max_num_sequences = metadata.max_num_sequences or metadata.max_num_requests
    layout = get_trtllm_gen_generation_workspace_layout(
        q.dtype,
        max_num_sequences,
        max(q.size(0), max_num_sequences),
        attn.num_heads,
        attn.head_dim,
        attn.num_kv_heads,
        attn.rope_dim,
        skip_fmha_workspace=skip_fmha_workspace,
    )
    required = int(layout["total_size"])
    if workspace.numel() * workspace.element_size() < required:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Generation preprocessing workspace must be sized before CUDA graph capture."
            )
        workspace.resize_((ceil_div(required, workspace.element_size()),))


@lru_cache(maxsize=128)
def get_trtllm_gen_workspace_size(
    dtype: torch.dtype,
    num_tokens: int,
    num_gen_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    max_num_requests: int,
    rotary_embedding_dim: int,
    fp8_context_fmha: bool,
) -> int:
    """Bytes of the larger of the fused context and generation preprocessing workspaces."""
    context_size = get_trtllm_gen_context_workspace_size(
        dtype,
        max_num_requests,
        num_tokens,
        num_heads,
        head_size,
        rotary_embedding_dim,
        fp8_context_fmha,
    )
    if num_gen_tokens == 0:
        return context_size
    layout = get_trtllm_gen_generation_workspace_layout(
        dtype,
        max_num_requests,
        num_gen_tokens,
        num_heads,
        head_size,
        num_kv_heads if num_kv_heads > 0 else num_heads,
        rotary_embedding_dim,
    )
    return max(context_size, int(layout["total_size"]))


_MIN_MLA_WORKSPACE_BYTES = 32 * 1024 * 1024


def trtllm_gen_mla_workspace_bytes(kv_lora_rank: int, sm_count: int) -> int:
    """Bytes of generation workspace required by TrtllmGenFmha<MLA> on ``sm_count`` SMs."""
    max_rows = 256 * sm_count
    scratch = max_rows * (8 + 2 * kv_lora_rank)
    aligned = ceil_div(scratch, 256) * 256
    return max(_MIN_MLA_WORKSPACE_BYTES, aligned)


# The trtllm-gen kernels index the counters in groups of eight.
_MULTI_CTAS_KV_COUNTER_ALIGNMENT = 8


def get_multi_ctas_kv_counter_size(
    num_heads: int,
    max_num_sequences: int,
    multi_processor_count: int,
) -> int:
    """Bytes the trtllm-gen multi-CTA KV counter needs.

    One counter per head per decoder sequence, floored at the SM count for the kernels
    that split a single head across blocks, then rounded up to the group size.
    """
    num_counters = max(num_heads * max_num_sequences, multi_processor_count)
    aligned_num_counters = (
        (num_counters + _MULTI_CTAS_KV_COUNTER_ALIGNMENT - 1)
        // _MULTI_CTAS_KV_COUNTER_ALIGNMENT
        * _MULTI_CTAS_KV_COUNTER_ALIGNMENT
    )
    return aligned_num_counters * torch.int32.itemsize


def get_multi_ctas_kv_counter(
    counter: Optional[torch.Tensor],
    device: torch.device,
    num_heads: int,
    max_num_sequences: int,
) -> torch.Tensor:
    """Initialize a counter buffer once and reuse it when it already fits.

    The buffer is per FMHA library, not shared: two libraries running different phases
    of one batch each need their own, and the kernels reset it at the end of a launch.
    Generation consumers dereference it without a null check, so a library dispatching a
    generation phase must supply one.
    """
    index = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device("cuda", index)
    size = get_multi_ctas_kv_counter_size(
        num_heads, max_num_sequences, get_multi_processor_count_for_device(index)
    )
    if (
        counter is None
        or counter.device != device
        or counter.dtype != torch.uint8
        or not counter.is_contiguous()
        or counter.numel() < size
    ):
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "The multi-CTA KV counter must be allocated before CUDA graph capture."
                )
            counter = torch.zeros(size, dtype=torch.uint8, device=device)
    return counter


@lru_cache(maxsize=None)
def get_multi_processor_count_for_device(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# Page and row indices into KV pools are int32 in the attention kernels.
MAX_KV_POOL_INDEX = (1 << 31) - 1


@lru_cache(maxsize=None)
def get_kv_pool_growth_bound_bytes(device_index: int) -> int:
    """Bytes no KV pool on this device can outgrow: device memory plus 1 GiB of slack.

    KV pool rebalancing grows pools in place, after attention has taken their
    extent (into a cached pool view or a captured decode CUDA graph). An extent
    derived from the current pool size then cuts off the pages a later grow
    adds, so an extent that outlives the step must be sized to this bound.
    """
    return torch.cuda.get_device_properties(device_index).total_memory + (1 << 30)


def get_current_kv_pool_growth_bound_bytes() -> int:
    """``get_kv_pool_growth_bound_bytes`` for the current CUDA device."""
    return get_kv_pool_growth_bound_bytes(torch.cuda.current_device())


def kv_pool_rebalance_enabled(kv_cache_manager: object) -> bool:
    """Whether KV pool rebalancing may grow this manager's pools after startup.

    Only then must an extent that outlives the step be sized to the growth bound;
    otherwise the pools keep their startup size and the current extent is exact.
    Anything but a real ``True`` (a manager without the flag, a mock) counts as off.
    """
    return getattr(kv_cache_manager, "enable_kv_pool_rebalance", False) is True


def get_bmm1_scale(attn: "TrtllmAttention") -> float:
    return 1.0 / (math.sqrt(attn.head_dim) * attn.q_scaling)


def get_attention_chunk_size(attn: "TrtllmAttention") -> int:
    return attn.attention_chunk_size if attn.attention_chunk_size is not None else 0


@triton.jit
def _pdl_wait_kernel(_anchor):
    gdc_wait_with_memory_clobber()


def pdl_wait_barrier(anchor: torch.Tensor) -> None:
    """Flush preceding grid writes before a PDL-enabled trtllm-gen FMHA reads tables/lengths.

    Launches a 1-CTA wait kernel on every call so the preceding producer grid's global-memory
    writes are visible before the FMHA reads metadata ahead of its own ``griddepcontrol.wait``.
    Always launching (and only gating ``launch_pdl`` on Python's ``get_env_enable_pdl()``) keeps
    the barrier effective even when C++ ``getEnvEnablePDL()`` and Python's ``TRTLLM_ENABLE_PDL``
    parsing disagree (C++ enables PDL for any value other than exact ``"0"``).
    """
    # pyrefly: ignore [unexpected-keyword]
    _pdl_wait_kernel[(1,)](anchor, num_warps=1, launch_pdl=get_env_enable_pdl())
