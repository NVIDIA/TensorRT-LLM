# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import functools
import math
import os
import sys
import weakref
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Dict, NewType, Optional, Tuple, TypeAlias, cast

if sys.version_info[:2] >= (3, 12):
    from typing import override
else:
    from typing_extensions import override

import flashinfer
import numpy as np
import torch
from flashinfer.jit.core import check_cuda_arch
from typing_extensions import Self

from tensorrt_llm._utils import current_cuda_stream, nvtx_range, wait_event
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.runtime.kv_cache_manager_v2 import BAD_PAGE_INDEX

from ...memory_buffer_utils import Buffers
from ...metadata import KVCacheParams
from ...pyexecutor.device_copy import CopySite
from ...pyexecutor.device_copy import copy as copy_to_device
from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from ...utils import get_global_attrs, get_model_extra_attrs, torch_multi_arange
from ..kernels.helix_kv_cache import append_helix_kv_cache
from .interface import (AttentionBackend, AttentionForwardArgs,
                        AttentionInputType, AttentionMetadata,
                        CustomAttentionMask, MLAParams, PredefinedAttentionMask,
                        merge_attention_forward_args)
from .utils import check_page_table, log_attention_failure_context

# Guard on a visible GPU: with CUDA_VISIBLE_DEVICES="" (pure client) the
# check would force a CUDA context at import time.
if torch.cuda.is_available() and torch.cuda.device_count() > 0:
    try:
        check_cuda_arch()
    except RuntimeError:
        # Override TORCH_CUDA_ARCH_LIST for JIT compilation of flashinfer kernels
        # since the existed TORCH_CUDA_ARCH_LIST may be too general and flashinfer requires sm75+.
        capability = torch.cuda.get_device_capability()
        arch_list = f"{capability[0]}.{capability[1]}"
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list

from tensorrt_llm._utils import maybe_pin_memory, prefer_pinned

_FORCE_RAGGED_FA2 = False
"""Used for testing."""

_MAX_CUDA_THREADS_PER_BLOCK = 1024

# XQA workspace: the first 8 MiB are multi-block semaphores, which must start zeroed and which the
# kernel returns to zero; the rest is multi-block partial-result scratch.
_XQA_WORKSPACE_BYTES = 128 * 1024 * 1024
_xqa_workspaces: Dict[int, torch.Tensor] = {}


def _get_xqa_workspace(device: torch.device) -> torch.Tensor:
    """Return the per-device zero-initialized XQA workspace."""
    index = device.index
    workspace = _xqa_workspaces.get(index)
    if workspace is None:
        workspace = torch.zeros(_XQA_WORKSPACE_BYTES,
                                dtype=torch.uint8,
                                device=device)
        _xqa_workspaces[index] = workspace
    return workspace


@functools.cache
def _xqa_block_offsets(width: int, device: int) -> torch.Tensor:
    return torch.arange(width, dtype=torch.int32, device=f"cuda:{device}")


def _softmax_scale(head_dim: int, q_scaling: Optional[float]) -> float:
    return 1.0 / (math.sqrt(head_dim) *
                  (1.0 if q_scaling is None else q_scaling))


def _get_attention_layer_indices(kv_cache_manager: Any) -> list[int]:
    """Return layers that own key/value cache buffers."""
    layer_offsets = getattr(kv_cache_manager, 'layer_offsets', {})
    is_attention_layer = getattr(kv_cache_manager, 'is_attention_layer', None)
    if is_attention_layer is not None:
        return [
            layer_idx for layer_idx in layer_offsets
            if is_attention_layer(layer_idx)
        ]

    # Compatibility fallback for managers without an explicit layer predicate.
    num_kv_heads = getattr(kv_cache_manager, 'num_kv_heads_per_layer', None)
    if num_kv_heads is None:
        return list(layer_offsets)
    return [
        layer_idx for layer_idx, layer_offset in layer_offsets.items()
        if num_kv_heads[layer_offset] > 0
    ]


def _slice_paged_kv_cache_heads(
    paged_kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    start: int,
    end: int,
    kv_layout: str,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if kv_layout == "HND":
        head_axis = 2
    elif kv_layout == "NHD":
        head_axis = 3
    else:
        raise ValueError(f"Unsupported kv_layout: {kv_layout}")

    if isinstance(paged_kv_cache, tuple):
        head_axis -= 1
        index = [slice(None)] * 4
        index[head_axis] = slice(start, end)
        return tuple(cache[tuple(index)] for cache in paged_kv_cache)

    index = [slice(None)] * 5
    index[head_axis] = slice(start, end)
    return paged_kv_cache[tuple(index)]


def _get_page_table_num_blocks(kv_cache_manager, request_ids,
                               logical_num_blocks: list[int],
                               num_contexts: int) -> list[int]:
    """Keep context rows logical and expose every reserved generation page."""
    generation_request_ids = request_ids[num_contexts:]
    reserved_num_blocks = [
        len(block_ids) for block_ids in
        kv_cache_manager.get_batch_cache_indices(generation_request_ids)
    ]
    return list(logical_num_blocks[:num_contexts]) + [
        max(logical, reserved) for logical, reserved in zip(
            logical_num_blocks[num_contexts:], reserved_num_blocks)
    ]


def _append_paged_kv_cache(
    append_key: torch.Tensor,
    append_value: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    paged_kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    kv_layout: str = "NHD",
) -> None:
    """Split FlashInfer paged-KV appends that exceed CUDA's CTA limit."""
    head_dim = append_key.shape[-1]
    vec_size = max(16 // append_key.element_size(), head_dim // 32)
    threads_per_head = head_dim // vec_size
    max_heads_per_launch = _MAX_CUDA_THREADS_PER_BLOCK // threads_per_head

    num_kv_heads = append_key.shape[1]
    if num_kv_heads <= max_heads_per_launch:
        flashinfer.page.append_paged_kv_cache(
            append_key=append_key,
            append_value=append_value,
            batch_indices=batch_indices,
            positions=positions,
            paged_kv_cache=paged_kv_cache,
            kv_indices=kv_indices,
            kv_indptr=kv_indptr,
            kv_last_page_len=kv_last_page_len,
            kv_layout=kv_layout,
        )
        return

    for start in range(0, num_kv_heads, max_heads_per_launch):
        end = min(start + max_heads_per_launch, num_kv_heads)
        flashinfer.page.append_paged_kv_cache(
            append_key=append_key[:, start:end],
            append_value=append_value[:, start:end],
            batch_indices=batch_indices,
            positions=positions,
            paged_kv_cache=_slice_paged_kv_cache_heads(paged_kv_cache, start,
                                                       end, kv_layout),
            kv_indices=kv_indices,
            kv_indptr=kv_indptr,
            kv_last_page_len=kv_last_page_len,
            kv_layout=kv_layout,
        )


# Perf knob for the FlashInfer decode wrapper's kernel choice; see
# ``FlashInferAttentionMetadata._use_tensor_cores``. "auto" (default) keeps
# FlashInfer's GQA-ratio heuristic, "0" forces the split-K decode kernel, "1"
# forces the tensor-core (paged-prefill) one. It never applies where only the
# tensor-core kernel exists.
FI_DECODE_TENSOR_CORES_ENV = "TRTLLM_FI_DECODE_TENSOR_CORES"

_TENSOR_CORE_OVERRIDES = {"0": False, "1": True}


def decode_tensor_cores_override() -> Optional[bool]:
    """Read ``TRTLLM_FI_DECODE_TENSOR_CORES``; ``None`` means keep the heuristic."""
    value = os.environ.get(FI_DECODE_TENSOR_CORES_ENV, "").strip().lower()
    if value in ("", "auto"):
        return None
    if value not in _TENSOR_CORE_OVERRIDES:
        raise ValueError(
            f"{FI_DECODE_TENSOR_CORES_ENV} must be one of 0/1/auto, got "
            f"{value!r}")
    return _TENSOR_CORE_OVERRIDES[value]


@dataclass(kw_only=True, frozen=True)
class FlashInferMultiItemParams:
    """Multi-item scoring related parameters for FlashInfer APIs.

    cf. https://github.com/flashinfer-ai/flashinfer/pull/1015 and FlashInfer wrapper.plan()
    """
    prefix_len_ptr: torch.Tensor
    max_item_len_ptr: torch.Tensor
    token_pos_in_items_ptr: torch.Tensor
    token_pos_in_items_len: int


@dataclass(kw_only=True, frozen=True)
class PlanParams:
    """Parameters that affect FlashInfer wrapper planning.

    Include values that change wrapper-owned CUDA graph state, even when a backend derives them
    again at runtime.
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    q_dtype: torch.dtype
    kv_dtype: torch.dtype

    attention_mask_type: AttentionMaskType
    attention_mask_data: Optional[torch.Tensor] = None
    multi_item_params: Optional[FlashInferMultiItemParams] = None
    sm_scale: Optional[float] = None
    window_left: Optional[int] = None
    kv_pool_id: Optional[int] = None
    # Decode wrappers bake the speculative query width into their launch plan, so it must
    # distinguish cache entries. The generation batch size deliberately does not: CUDA graph
    # metadata is built per captured batch size and owns a private wrapper cache, while eager
    # metadata replans its wrappers on every prepare(). Keying on it instead grew the eager cache
    # -- and its per-wrapper block tables, which are always sized by max_num_requests -- once per
    # live batch size observed.
    q_len_per_req: int = 1


# NB: Some features (multi-item scoring) are only supported with the paged KV-cache wrapper.
#     With page_size=1, the latter can also be used for ragged KV data.
_PageSizeOnePrefillWrapper = NewType(
    "_PageSizeOnePrefillWrapper",
    flashinfer.BatchPrefillWithPagedKVCacheWrapper)
_RaggedPrefillWrapper: TypeAlias = flashinfer.BatchPrefillWithRaggedKVCacheWrapper | _PageSizeOnePrefillWrapper


@dataclass(kw_only=True, frozen=True)
class RaggedPlanParams:
    """
    Parameters for MLA ragged prefill (context phase with expanded K, V).
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    head_dim_vo: int
    q_dtype: torch.dtype
    kv_dtype: torch.dtype
    sm_scale: Optional[float] = None


@dataclass(kw_only=True, frozen=True)
class MLAPlanParams:
    """
    Parameters for FlashInfer MLA using BatchMLAPagedAttentionWrapper.
    """

    num_heads: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    page_size: int
    q_dtype: torch.dtype
    kv_dtype: torch.dtype
    sm_scale: Optional[float] = None


@dataclass(kw_only=True)
class FlashInferWrappers:
    is_planned: bool
    fa2_plan_num_blocks: Optional[tuple[int, ...]] = field(default=None,
                                                           repr=False)
    decode_wrapper: Optional[
        flashinfer.BatchDecodeWithPagedKVCacheWrapper] = None
    prefill_wrapper: Optional[
        flashinfer.BatchPrefillWithPagedKVCacheWrapper] = None
    ragged_prefill_wrapper: Optional[_RaggedPrefillWrapper] = None
    helix_lse: Optional[torch.Tensor] = field(default=None, repr=False)
    helix_window_wrapper: Optional[
        flashinfer.BatchPrefillWithPagedKVCacheWrapper] = None
    helix_window_plan_event: Optional[torch.cuda.Event] = field(default=None,
                                                                repr=False)
    # Persistent trtllm-gen decode block tables, built on the host by
    # _build_decode_block_tables().  The device buffer must keep a stable
    # address across steps so graph-captured decode kernels keep reading
    # valid memory; the pinned host buffer feeds the async H2D.
    decode_block_tables: Optional[torch.Tensor] = field(default=None,
                                                        repr=False)
    host_decode_block_tables: Optional[torch.Tensor] = field(default=None,
                                                             repr=False)
    # Remember the previously populated rectangle so a smaller subsequent batch can clear stale rows
    # and columns before narrowing future updates.
    decode_block_table_active_rows: int = field(default=0, repr=False)
    decode_block_table_active_width: int = field(default=0, repr=False)


# Environment variable arming the host-side page-table check, and how many
# reports one run may emit before it goes quiet.
_PAGE_TABLE_CHECK_ENV = "TRTLLM_FI_PAGE_TABLE_CHECK"
_PAGE_TABLE_CHECK_REPORTS = 20


@dataclass(kw_only=True)
class _XqaTargetInputs:
    """XQA inputs for target generation rows: one q_len-1 row per token i of a request with
    n tokens and KV length L, with length L - (n - 1 - i)."""
    # Keyed by KV pool (None without VSWA).
    block_tables: Dict[Optional[int], torch.Tensor]
    row_kv_lens: torch.Tensor
    capacity: int
    num_rows: int = 0
    # Set once a forward reads the inputs.
    in_use: bool = False


@dataclass(kw_only=True)
class FlashInferAttentionMetadata(AttentionMetadata):
    # Report budget for the page-table check. A class attribute, because it
    # bounds a run's log rather than a batch's, and deliberately unannotated so
    # that @dataclass does not turn it into a field.
    _page_table_check_budget = _PAGE_TABLE_CHECK_REPORTS

    workspace_buffer: Optional[torch.Tensor] = None
    helix_global_prompt_lens: Optional[list[int]] = None
    _helix_positions_host: Optional[list[int]] = field(init=False,
                                                       default=None,
                                                       repr=False)
    _helix_inactive_host: Optional[list[bool]] = field(init=False,
                                                       default=None,
                                                       repr=False)
    _helix_runtime_host: Optional[torch.Tensor] = field(init=False,
                                                        default=None,
                                                        repr=False)
    _helix_runtime: Optional[torch.Tensor] = field(init=False,
                                                   default=None,
                                                   repr=False)
    paged_kv_indptr_decode: torch.Tensor = field(init=False)
    paged_kv_indptr_prefill: torch.Tensor = field(init=False)
    _paged_kv_indices: torch.Tensor = field(init=False, repr=False)
    _paged_kv_last_page_len: torch.Tensor = field(init=False)
    _qo_indptr: torch.Tensor = field(init=False)
    _kv_indptr: torch.Tensor = field(init=False)
    _ragged_qo_indptr_buf: torch.Tensor = field(init=False)
    _ragged_kv_indptr_buf: torch.Tensor = field(init=False)
    _cached_token_lens: torch.Tensor = field(init=False)
    # Attention-visible KV lengths. These exclude pages reserved for future speculative tokens when
    # the structural page table exposes extra capacity.
    _logical_kv_lens: torch.Tensor = field(init=False, repr=False)
    _plan_params_to_wrappers: Dict[PlanParams,
                                   FlashInferWrappers] = field(init=False)

    # MLA wrappers and stable buffers.
    # Cached plan params + is-planned flag let prepare() refresh the plan
    # outside stream capture (flashinfer plan() does device->host syncs).
    _ragged_prefill_wrapper: Optional[
        flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper] = field(
            init=False, default=None)
    _mla_decode_wrapper: Optional[object] = field(init=False, default=None)
    _mla_context_wrapper: Optional[object] = field(init=False, default=None)
    _mla_ragged_plan_params: Optional[RaggedPlanParams] = field(init=False,
                                                                default=None)
    _mla_context_plan_params: Optional[MLAPlanParams] = field(init=False,
                                                              default=None)
    _mla_decode_plan_params: Optional[MLAPlanParams] = field(init=False,
                                                             default=None)
    num_ctx_cached_tokens: int = field(init=False, default=0)
    _mla_ragged_planned: bool = field(init=False, default=False)
    _mla_context_planned: bool = field(init=False, default=False)
    _mla_decode_planned: bool = field(init=False, default=False)
    _mla_qo_indptr_buf: Optional[torch.Tensor] = field(init=False, default=None)
    _mla_kv_len_arr_buf: Optional[torch.Tensor] = field(init=False,
                                                        default=None)

    _multi_item_params: Optional[FlashInferMultiItemParams] = field(
        init=False, default=None)
    _draft_metadata: Optional["FlashInferAttentionMetadata"] = field(
        init=False, default=None, repr=False)
    _draft_kv_runtime_lens: torch.Tensor = field(init=False, repr=False)
    _is_shared_kv_draft_view: bool = field(init=False,
                                           default=False,
                                           repr=False)
    _is_separate_kv_draft_view: bool = field(init=False,
                                             default=False,
                                             repr=False)
    _uses_full_draft_page_table: bool = field(init=False,
                                              default=False,
                                              repr=False)
    # Whether target generation rows expose reserved speculative pages while keeping their
    # attention-visible lengths in `_logical_kv_lens`.
    _uses_full_generation_page_table: bool = field(init=False,
                                                   default=False,
                                                   repr=False)
    # Shared-KV draft views without trtllm-gen decode run XQA, which reads KV lengths from
    # `_draft_kv_runtime_lens` on the device and needs no plan(). One full-width block table per
    # KV pool (key None without VSWA), refreshed by `_sync_draft_view` before every step.
    _xqa_draft_block_tables: Optional[Dict[Optional[int],
                                           torch.Tensor]] = field(init=False,
                                                                  default=None,
                                                                  repr=False)
    _xqa_target: Optional[_XqaTargetInputs] = field(init=False,
                                                    default=None,
                                                    repr=False)
    # Gather scratch for the XQA block tables.
    _xqa_block_index: Optional[torch.Tensor] = field(init=False,
                                                     default=None,
                                                     repr=False)

    def needs_plan(self, plan_params: PlanParams) -> bool:
        if plan_params not in self._plan_params_to_wrappers:
            return True

        wrappers = self._plan_params_to_wrappers[plan_params]
        return not wrappers.is_planned

    def is_cuda_graph_capture_ready(self) -> bool:
        return (super().is_cuda_graph_capture_ready()
                and (self._draft_metadata is None
                     or self._draft_metadata.is_cuda_graph_capture_ready())
                and all(wrappers.is_planned
                        for wrappers in self._plan_params_to_wrappers.values()))

    def get_prefill_wrapper(
        self, plan_params: PlanParams
    ) -> flashinfer.BatchPrefillWithPagedKVCacheWrapper:
        assert plan_params in self._plan_params_to_wrappers, "Plan params not found, make sure to call plan()"
        result = self._plan_params_to_wrappers[plan_params].prefill_wrapper
        assert result is not None, "Prefill wrapper was not created in plan()"
        return result

    def get_decode_wrapper(
        self, plan_params: PlanParams
    ) -> flashinfer.BatchDecodeWithPagedKVCacheWrapper:
        assert plan_params in self._plan_params_to_wrappers, "Plan params not found, make sure to call plan()"
        result = self._plan_params_to_wrappers[plan_params].decode_wrapper
        if self._is_shared_kv_draft_view or self._is_separate_kv_draft_view:
            if result._backend != "trtllm-gen":
                raise ValueError(
                    "FlashInfer draft metadata views require the trtllm-gen "
                    "decode backend.")
        self._publish_decode_wrapper_kv_lens(result)
        return result

    def get_ragged_prefill_wrapper(
            self, plan_params: PlanParams) -> _RaggedPrefillWrapper:
        assert plan_params in self._plan_params_to_wrappers, "Plan params not found, make sure to call plan()"
        result = self._plan_params_to_wrappers[
            plan_params].ragged_prefill_wrapper
        assert result is not None, "Ragged prefill wrapper was not created in plan()"
        return result

    def plan_ragged(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        plan_params: RaggedPlanParams,
    ) -> flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper:
        """Plan MLA ragged prefill with expanded K, V (not paged)."""
        if self._ragged_prefill_wrapper is None:
            self._ragged_prefill_wrapper = flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper(
                self.workspace_buffer,
                "NHD",
            )
        if self._mla_ragged_plan_params != plan_params:
            self._mla_ragged_planned = False
            self._mla_ragged_plan_params = plan_params

        if self._mla_ragged_planned:
            return self._ragged_prefill_wrapper

        if self.is_cuda_graph and torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "Cannot plan() flashinfer MLA ragged prefill while the stream "
                "is capturing. Make sure prepare() has run at least one "
                "warmup forward pass before capture.")

        # Split append_paged_mla_kv_cache from plan() when this wrapper needs a
        # new plan. Reusing a cached plan avoids this sync on later layers.
        torch.cuda.current_stream().synchronize()

        self._do_plan_ragged(qo_indptr, kv_indptr, plan_params)
        self._mla_ragged_planned = True

        return self._ragged_prefill_wrapper

    def _do_plan_ragged(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        plan_params: RaggedPlanParams,
    ) -> None:
        assert self._ragged_prefill_wrapper is not None
        self._ragged_prefill_wrapper.plan(
            qo_indptr,
            kv_indptr,
            plan_params.num_heads,
            plan_params.num_kv_heads,
            plan_params.head_dim,
            head_dim_vo=plan_params.head_dim_vo,
            use_fp16_qk_reduction=False,
            causal=True,
            q_data_type=plan_params.q_dtype,
            kv_data_type=plan_params.kv_dtype,
            sm_scale=plan_params.sm_scale,
        )

    def plan_mla_decode(
        self,
        plan_params: MLAPlanParams,
    ) -> object:
        """Plan MLA decode using BatchMLAPagedAttentionWrapper.

        Caches the wrapper and plan params; the actual plan() call is driven
        by prepare() so it runs outside of CUDA graph capture.
        """
        if self._mla_decode_wrapper is None:
            self._mla_decode_wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                self.workspace_buffer,
                use_cuda_graph=self.is_cuda_graph,
                qo_indptr=self._mla_qo_indptr_buf,
                kv_indptr=self.paged_kv_indptr_decode,
                kv_indices=self._paged_kv_indices,
                kv_len_arr=self._mla_kv_len_arr_buf,
                backend="auto",
            )

        if self._mla_decode_plan_params != plan_params:
            self._mla_decode_planned = False

        # Cache params so prepare() can re-plan on subsequent forward passes.
        self._mla_decode_plan_params = plan_params

        if self._mla_decode_planned:
            return self._mla_decode_wrapper

        if self.is_cuda_graph and torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "Cannot plan() flashinfer MLA decode while the stream is "
                "capturing. Make sure prepare() has run at least one warmup "
                "forward pass before capture.")

        # Split append_paged_mla_kv_cache from plan() on a cache miss. prepare()
        # calls _do_plan_mla_decode() directly and does not need this sync.
        torch.cuda.current_stream().synchronize()
        self._do_plan_mla_decode(plan_params)
        self._mla_decode_planned = True
        return self._mla_decode_wrapper

    def plan_mla_context(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_last_page_len: torch.Tensor,
        plan_params: MLAPlanParams,
    ) -> object:
        """Plan MLA context with cached KV using BatchMLAPagedAttentionWrapper."""
        if self._mla_context_wrapper is None:
            self._mla_context_wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(
                self.workspace_buffer,
                use_cuda_graph=False,
                backend="auto",
            )

        if self._mla_context_plan_params != plan_params:
            self._mla_context_planned = False
            self._mla_context_plan_params = plan_params

        if self._mla_context_planned:
            return self._mla_context_wrapper

        if self.is_cuda_graph and torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "Cannot plan() flashinfer MLA context while the stream is "
                "capturing. Make sure prepare() has run at least one warmup "
                "forward pass before capture.")

        # Split append_paged_mla_kv_cache from plan() when this wrapper needs a
        # new plan. Reusing a cached plan avoids this sync on later layers.
        torch.cuda.current_stream().synchronize()

        self._do_plan_mla_context(
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_last_page_len,
            plan_params,
        )
        self._mla_context_planned = True

        return self._mla_context_wrapper

    def _do_plan_mla_context(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_last_page_len: torch.Tensor,
        plan_params: MLAPlanParams,
    ) -> None:
        assert self._mla_context_wrapper is not None

        num_pages_per_seq = kv_indptr[1:] - kv_indptr[:-1]
        kv_len_arr = (num_pages_per_seq -
                      1) * plan_params.page_size + kv_last_page_len

        self._mla_context_wrapper.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_len_arr,
            plan_params.num_heads,
            plan_params.kv_lora_rank,
            plan_params.qk_rope_head_dim,
            plan_params.page_size,
            causal=True,
            q_data_type=plan_params.q_dtype,
            kv_data_type=plan_params.kv_dtype,
            sm_scale=plan_params.sm_scale,
        )

    def _do_plan_mla_decode(self, plan_params: MLAPlanParams) -> None:
        """Compute MLA decode plan inputs and call wrapper.plan().

        Must run outside of CUDA graph capture.
        """
        num_gen = self.num_generations
        kv_indptr = self.paged_kv_indptr_decode[:num_gen + 1]
        kv_indices = self._paged_kv_indices[self.num_context_blocks:self.
                                            num_context_blocks +
                                            self.num_generation_blocks]
        kv_last_page = self._paged_kv_last_page_len[self.num_contexts:self.
                                                    num_contexts + num_gen]

        # _qo_indptr is ordered [context_seqs..., generation_seqs...]; rebase
        # the generation slice to 0.
        num_ctx = self.num_contexts
        qo_indptr = self._qo_indptr[num_ctx:num_ctx + num_gen +
                                    1] - self._qo_indptr[num_ctx]

        if self._uses_full_generation_page_table:
            kv_len_arr = self._logical_kv_lens[num_ctx:num_ctx + num_gen]
        else:
            num_pages_per_seq = kv_indptr[1:] - kv_indptr[:-1]
            kv_len_arr = (num_pages_per_seq -
                          1) * plan_params.page_size + kv_last_page

        self._mla_decode_wrapper.plan(
            qo_indptr,
            kv_indptr,
            kv_indices,
            kv_len_arr,
            plan_params.num_heads,
            plan_params.kv_lora_rank,
            plan_params.qk_rope_head_dim,
            plan_params.page_size,
            causal=True,
            q_data_type=plan_params.q_dtype,
            kv_data_type=plan_params.kv_dtype,
            sm_scale=plan_params.sm_scale,
        )

    @property
    def paged_kv_indices(self) -> torch.Tensor:
        return self._paged_kv_indices[:self.num_generation_blocks +
                                      self.num_context_blocks]

    def get_paged_kv_indices_for_layer(self, layer_idx: int) -> torch.Tensor:
        """Return page indices for the pool that *layer_idx* belongs to.

        For non-VSWA models this returns the default shared indices.
        For VSWA models it returns the pool-specific indices.
        """
        if (self._vswa_layer_to_pool is None
                or self._vswa_pool_indices_cache is None):
            return self.paged_kv_indices
        pool_id = self._vswa_layer_to_pool.get(layer_idx)
        if pool_id is None:
            return self.paged_kv_indices
        total_blocks = self.num_generation_blocks + self.num_context_blocks
        return self._vswa_pool_indices_cache[pool_id][:total_blocks]

    def _sanitize_swa_page_indices(self, page_indices: torch.Tensor,
                                   layer_idx: int) -> None:
        """Replace evicted SWA pages with a safe in-range page index."""
        window_vec = getattr(self.kv_cache_manager, 'max_attention_window_vec',
                             None)
        if not window_vec:
            return
        local_layer_idx = self.kv_cache_manager.layer_offsets[layer_idx]
        if window_vec[local_layer_idx] is None:
            return

        # KVCacheManagerV2 marks evicted out-of-window pages with -1.
        # FlashInfer may dereference page IDs before applying window_left, so
        # keep masked positions in range. The SWA mask excludes their values
        # from the attention result.
        #
        # Page 0 is a live page owned by whichever request holds it, so parking
        # there has the kernel dereference a stranger's keys and values, with
        # the mask as the only thing keeping them out of the result. When the
        # KV cache manager has reserved a guard page (TRTLLM_KV_GUARD_PAGE),
        # park on that instead: a page no request can own, holding a known
        # pattern. The default -- no guard page -- keeps page 0.
        page_indices.masked_fill_(page_indices == BAD_PAGE_INDEX,
                                  self._swa_park_page(layer_idx))

    def _swa_park_page(self, layer_idx: int) -> int:
        """Page index that masked-out entries are pointed at for this layer."""
        guard = getattr(self.kv_cache_manager, 'guard_page_index', None)
        if guard is None:
            return 0
        page = guard(layer_idx)
        return 0 if page is None else int(page)

    def swap_paged_kv_indices_for_layer(self, layer_idx: int) -> None:
        """Copy pool-specific page indices into the shared buffer.

        The FlashInfer wrappers reference ``_paged_kv_indices`` directly,
        so we overwrite its contents with the correct pool's data before
        each layer's plan/run cycle.  We track the currently active pool
        so we only copy when the pool actually changes.

        """
        if self._vswa_layer_to_pool is None:
            return
        pool_id = self._vswa_layer_to_pool.get(layer_idx)
        if pool_id is None:
            return  # Layer not in VSWA mapping
        active = getattr(self, '_vswa_active_pool_id', None)
        if pool_id == active and not self.is_cuda_graph:
            return  # Buffer already has the right data
        n = self._paged_kv_indices.numel() if self.is_cuda_graph else (
            self.num_generation_blocks + self.num_context_blocks)
        src = self._vswa_pool_indices_cache[pool_id][:n]
        self._paged_kv_indices[:n].copy_(src, non_blocking=True)
        self._vswa_active_pool_id = pool_id
        # Keep the host mirror in lockstep with the device buffer so decode
        # plans build their block tables from the active pool's indices.
        self._host_paged_kv_indices = self._host_pool_indices[pool_id]

    @property
    def paged_kv_last_page_len(self) -> torch.Tensor:
        return self._paged_kv_last_page_len[:self.num_contexts +
                                            self.num_generations]

    @property
    def qo_indptr(self) -> torch.Tensor:
        return self._qo_indptr[:self.num_contexts + self.num_generations + 1]

    @property
    def kv_indptr(self) -> torch.Tensor:
        return self._kv_indptr[:self.num_contexts + self.num_generations + 1]

    @property
    def cached_token_lens(self) -> torch.Tensor:
        return self._cached_token_lens[:self.num_contexts +
                                       self.num_generations]

    @property
    def batch_indices(self) -> torch.Tensor:
        return self._batch_indices[:self.num_tokens]

    @property
    def positions(self) -> torch.Tensor:
        return self._positions[:self.num_tokens]

    def get_draft_metadata(
        self,
        draft_kv_cache_manager: Optional[Any] = None,
    ) -> "FlashInferAttentionMetadata":
        """Return a planned draft view over shared or separate KV cache."""
        uses_shared_kv_cache = draft_kv_cache_manager is None
        if self._draft_metadata is None:
            draft_metadata = copy.copy(self)
            draft_metadata._is_shared_kv_draft_view = uses_shared_kv_cache
            draft_metadata._is_separate_kv_draft_view = (
                not uses_shared_kv_cache)
            draft_metadata._draft_metadata = None
            draft_metadata._xqa_target = None
            draft_metadata.workspace_buffer = self.workspace_buffer
            draft_metadata.cuda_graph_buffers = None
            draft_metadata.cross = None
            if uses_shared_kv_cache:
                draft_metadata.max_num_tokens = self.max_num_requests
            else:
                draft_metadata.kv_cache_manager = draft_kv_cache_manager
            draft_metadata._seq_lens = None
            draft_metadata._seq_lens_cuda = None
            draft_metadata._seq_lens_kv = None
            draft_metadata._seq_lens_kv_cuda = None
            draft_metadata._saved_tensors = {}
            if uses_shared_kv_cache:
                draft_metadata.seq_lens = torch.ones((self.max_num_requests, ),
                                                     dtype=torch.int)
                draft_metadata.num_contexts = 0
            else:
                draft_metadata.seq_lens = self.seq_lens
                draft_metadata.num_contexts = self.num_contexts
            draft_metadata.seq_lens_kv = None
            if not uses_shared_kv_cache:
                for pool_id in set((self._vswa_layer_to_pool or {}).values()):
                    setattr(draft_metadata, f"_vswa_pool_buf_{pool_id}", None)
            draft_metadata.__post_init__()
            if not uses_shared_kv_cache:
                # Keep the existing speculative worker's backend-neutral
                # kv_lens_cuda protocol scoped to the separate-KV draft view.
                draft_metadata.kv_lens_cuda = (
                    draft_metadata._draft_kv_runtime_lens)
            self._draft_metadata = draft_metadata
            draft_metadata._sync_draft_view(self)
        elif (self._draft_metadata._is_shared_kv_draft_view
              != uses_shared_kv_cache):
            raise RuntimeError(
                "FlashInfer metadata cannot mix shared and separate draft KV "
                "views.")
        if not uses_shared_kv_cache:
            # The separate view runs on the target's staging copy of the draft manager.
            self.sync_draft_mixed_precision_staging()
        return self._draft_metadata

    def _sync_draft_view(self, target: "FlashInferAttentionMetadata") -> None:
        """Refresh a shared- or separate-KV draft metadata view."""
        if not (self._is_shared_kv_draft_view
                or self._is_separate_kv_draft_view):
            raise RuntimeError("Only a draft metadata view can be synchronized")

        num_seqs = target.num_seqs
        self.request_ids = target.request_ids
        self.prompt_lens = target.prompt_lens
        self.kv_cache_params = target.kv_cache_params
        self.all_rank_num_tokens = target.all_rank_num_tokens

        if self._is_separate_kv_draft_view:
            self.padded_num_tokens = target.padded_num_tokens
            self.seq_lens = target.seq_lens
            self.seq_lens_kv = None
            self.num_contexts = target.num_contexts
            self._uses_full_draft_page_table = False
            # Reuse the target's staging copy of a mixed-precision draft manager.
            self.mixed_precision_staging = target.draft_mixed_precision_staging
            self.draft_mixed_precision_staging = None
            self.prepare()
            torch.add(
                target._cached_token_lens[:num_seqs],
                target.seq_lens_kv_cuda[:num_seqs],
                out=self._draft_kv_runtime_lens[:num_seqs],
            )
            if self.num_contexts == 0:
                self._prepare_full_draft_page_table()
            return

        self.kv_cache_manager = target.kv_cache_manager
        self.seq_lens = torch.ones((num_seqs, ), dtype=torch.int)
        self.seq_lens_kv = None
        self.num_contexts = 0
        self.num_blocks = list(target.num_blocks)
        self.num_context_blocks = 0
        self.num_generation_blocks = sum(self.num_blocks)
        self.num_ctx_cached_tokens = 0
        self._multi_item_params = None

        total_blocks = self.num_generation_blocks
        self._paged_kv_indices[:total_blocks].copy_(
            target._paged_kv_indices[:total_blocks], non_blocking=True)
        self._host_paged_kv_indices = target._host_paged_kv_indices

        if (target._vswa_layer_to_pool is not None
                and target._vswa_pool_indices_cache is not None):
            self._vswa_pool_indices_cache = {}
            self._host_pool_indices = dict(target._host_pool_indices)
            for pool_id, source in target._vswa_pool_indices_cache.items():
                destination = getattr(self, f"_vswa_pool_buf_{pool_id}")
                destination[:total_blocks].copy_(source[:total_blocks],
                                                 non_blocking=True)
                self._vswa_pool_indices_cache[pool_id] = destination
            primary_pool_id = self._primary_kv_pool_id
            self._vswa_active_pool_id = primary_pool_id
            self._host_paged_kv_indices = self._host_pool_indices[
                primary_pool_id]
            self._paged_kv_indices[:total_blocks].copy_(
                self._vswa_pool_indices_cache[primary_pool_id][:total_blocks],
                non_blocking=True)
        else:
            self._vswa_pool_indices_cache = None
            self._host_pool_indices = {}
            self._vswa_active_pool_id = None

        host_indptr = maybe_pin_memory(
            torch.from_numpy(
                np.concatenate([[0], np.cumsum(self.num_blocks)
                                ]).astype(np.int32, copy=False)))
        self.paged_kv_indptr_decode[:num_seqs + 1].copy_(host_indptr,
                                                         non_blocking=True)
        self._host_paged_kv_indptr_decode = host_indptr
        self.paged_kv_indptr_prefill[0].zero_()
        self.paged_kv_indptr = self.paged_kv_indptr_decode[:num_seqs + 1]
        self._paged_kv_last_page_len[:num_seqs].copy_(
            target._paged_kv_last_page_len[:num_seqs], non_blocking=True)
        self._cached_token_lens[:num_seqs].copy_(
            target._cached_token_lens[:num_seqs], non_blocking=True)

        host_qo_indptr = torch.arange(num_seqs + 1,
                                      dtype=torch.int32,
                                      pin_memory=prefer_pinned())
        self._qo_indptr[:num_seqs + 1].copy_(host_qo_indptr, non_blocking=True)
        full_kv_lens = (target._cached_token_lens[:num_seqs] +
                        target.seq_lens_kv_cuda[:num_seqs])
        self._draft_kv_runtime_lens[:num_seqs].copy_(full_kv_lens)

        if self._xqa_draft_block_tables is not None:
            self._build_xqa_draft_block_tables()

        if self.is_cuda_graph:
            # Graph replay keeps the captured trtllm-gen plan. Refresh only
            # its stable block-table buffers; re-planning the wrapper would
            # mutate state owned by the captured kernel.
            for plan_params, wrappers in self._plan_params_to_wrappers.items():
                self._build_decode_block_tables(plan_params, wrappers)
        else:
            self._clean_cached_plans(defer_plan=False)

    def get_xqa_draft_block_tables(self,
                                   pool_id: Optional[int]) -> torch.Tensor:
        """Return the XQA block table of one KV pool for a shared-KV draft view."""
        if not self._is_shared_kv_draft_view:
            raise RuntimeError(
                "XQA draft block tables exist only on the shared-KV view")
        if self._xqa_draft_block_tables is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "XQA draft block tables must be built by an eager forward "
                    "before CUDA graph capture.")
            self._build_xqa_draft_block_tables()
        if pool_id not in self._xqa_draft_block_tables:
            raise RuntimeError(
                f"No XQA draft block table for KV pool {pool_id}")
        return self._xqa_draft_block_tables[pool_id][:self.num_seqs]

    def _build_xqa_draft_block_tables(self) -> None:
        """Write the target page table into the per-pool XQA block tables of the draft view.

        Rows follow the view's sequence order (contexts first, as in the target).
        """
        if self._xqa_draft_block_tables is None:
            self._xqa_draft_block_tables = {}
        num_seqs = self.num_seqs
        self._write_xqa_block_tables(self._xqa_draft_block_tables,
                                     self.max_num_requests,
                                     self.paged_kv_indptr_decode[:num_seqs],
                                     self.num_blocks[:num_seqs])

    def _write_xqa_block_tables(self,
                                tables: Dict[Optional[int], torch.Tensor],
                                capacity: int,
                                row_block_starts: Optional[torch.Tensor] = None,
                                num_blocks: Optional[list[int]] = None) -> None:
        """Gather rows of the device page indices into persistent per-pool XQA block tables.

        ``tables`` maps each KV pool (key None without VSWA) to a ``[capacity,
        max_blocks_per_seq]`` table, allocated here once so captured kernels keep a stable address.
        Row r takes the pool's flat page indices from ``row_block_starts[r]`` on; XQA reads only
        the pages its KV length covers. Without ``row_block_starts``, only allocates.
        """
        width = self._max_num_blocks_per_seq
        if (self._vswa_layer_to_pool is not None
                and self._vswa_pool_indices_cache is not None):
            pool_sources = self._vswa_pool_indices_cache
        else:
            pool_sources = {None: self._paged_kv_indices}
        for pool_id in pool_sources:
            if pool_id not in tables:
                tables[pool_id] = torch.zeros((capacity, width),
                                              dtype=torch.int32,
                                              device='cuda')
        if (self._xqa_block_index is None
                or self._xqa_block_index.shape[0] < capacity
                or self._xqa_block_index.shape[1] != width):
            self._xqa_block_index = torch.empty((capacity, width),
                                                dtype=torch.int32,
                                                device='cuda')
        if row_block_starts is None or row_block_starts.numel() == 0:
            return

        if max(num_blocks) > width:
            raise RuntimeError(
                f"XQA block table needs {max(num_blocks)} blocks per sequence, "
                f"but capacity is {width}")
        last_block = self.num_context_blocks + self.num_generation_blocks - 1
        num_rows = row_block_starts.numel()
        block_index = self._xqa_block_index[:num_rows]
        torch.add(row_block_starts[:, None],
                  _xqa_block_offsets(width, row_block_starts.device.index),
                  out=block_index)
        block_index = block_index.clamp_(max=last_block).view(-1)
        for pool_id, indices in pool_sources.items():
            torch.index_select(indices,
                               0,
                               block_index,
                               out=tables[pool_id][:num_rows].view(-1))

    def uses_xqa_target_decode(self, flashinfer_backend: str) -> bool:
        """Whether this layer's target generation rows run XQA instead of a decode plan.

        The reservation-width page table keeps attention-visible lengths only on the device;
        FA2 plans need them on the host, while trtllm-gen and XQA read them on the device.
        """
        return (self._uses_full_generation_page_table
                and flashinfer_backend != "trtllm-gen"
                and not self._is_shared_kv_draft_view
                and not self._is_separate_kv_draft_view)

    def get_xqa_target_inputs(
            self, pool_id: Optional[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the XQA block table of one KV pool and the per-row KV lengths, one row per
        query token."""
        xqa = self._xqa_target
        if xqa is None or not xqa.in_use:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "XQA target block tables must be built by an eager forward "
                    "before CUDA graph capture.")
            # Lengths come from `_logical_kv_lens`, which already carries any overlap offsets
            # applied this step; later prepare() builds are corrected along with it.
            xqa = self._build_xqa_target_inputs()
            xqa.in_use = True
        if pool_id not in xqa.block_tables:
            raise RuntimeError(
                f"No XQA target block table for KV pool {pool_id}")
        rows = slice(0, xqa.num_rows)
        return xqa.block_tables[pool_id][rows], xqa.row_kv_lens[rows]

    def _allocate_xqa_target_inputs(self) -> _XqaTargetInputs:
        """Return the XQA target inputs, allocating them on the first call."""
        if self._xqa_target is None:
            capacity = min(
                self.max_num_tokens,
                self.max_num_requests *
                (self.kv_cache_manager.max_draft_len + 1))
            block_tables: Dict[Optional[int], torch.Tensor] = {}
            self._write_xqa_block_tables(block_tables, capacity)
            row_kv_lens = torch.zeros((capacity, ),
                                      dtype=torch.int32,
                                      device='cuda')
            # Publish last, so a failed allocation is retried.
            self._xqa_target = _XqaTargetInputs(block_tables=block_tables,
                                                row_kv_lens=row_kv_lens,
                                                capacity=capacity)
        return self._xqa_target

    def _build_xqa_target_inputs(self) -> _XqaTargetInputs:
        """Write the generation rows' XQA block tables and KV lengths.

        Row lengths are gathered on the device from `_logical_kv_lens`.
        """
        num_contexts = self.num_contexts
        num_generations = self.num_generations
        xqa = self._allocate_xqa_target_inputs()
        capacity = xqa.capacity
        xqa.num_rows = 0
        if not self._uses_full_generation_page_table or num_generations == 0:
            return xqa

        gen = slice(num_contexts, num_contexts + num_generations)
        row_repeats = self.seq_lens_kv.numpy()[gen].astype(np.int64)
        num_rows = int(row_repeats.sum())
        if num_rows > capacity:
            raise RuntimeError(
                f"XQA target verify needs {num_rows} query rows, but capacity "
                f"is {capacity}")
        gen_num_blocks = np.asarray(self.num_blocks[gen], dtype=np.int64)

        # Row r is query token i of request b: it sees KV length L_b - (n_b - 1 - i), an
        # offset of i - (n_b - 1) from L_b.
        row_offsets = np.arange(num_rows) - np.repeat(
            np.cumsum(row_repeats) - 1, row_repeats)
        row_request = np.repeat(np.arange(num_generations), row_repeats)
        total_rows = num_rows

        # Each row's sequence index, length offset and first page, uploaded via a fresh pinned buffer.
        gen_block_starts = self.num_context_blocks + np.cumsum(
            gen_num_blocks) - gen_num_blocks
        host_rows = torch.empty((3, total_rows),
                                dtype=torch.int32,
                                pin_memory=prefer_pinned())
        host_rows.numpy()[0] = num_contexts + row_request
        host_rows.numpy()[1] = row_offsets
        host_rows.numpy()[2] = gen_block_starts[row_request]
        device_rows = host_rows.to('cuda', non_blocking=True)
        torch.add(self._logical_kv_lens.index_select(0, device_rows[0]),
                  device_rows[1],
                  out=xqa.row_kv_lens[:total_rows])

        self._write_xqa_block_tables(xqa.block_tables, capacity, device_rows[2],
                                     gen_num_blocks.tolist())
        xqa.num_rows = num_rows
        return xqa

    def update_shared_kv_draft_lengths(
        self,
        target: "FlashInferAttentionMetadata",
        num_accepted_tokens: torch.Tensor,
        num_contexts: int,
    ) -> None:
        """Publish the accepted target prefix to assistant decode wrappers."""
        if not self._is_shared_kv_draft_view:
            raise RuntimeError(
                "Draft KV lengths can only be set on the shared-KV view")
        num_seqs = target.num_seqs
        cached_lens = target._cached_token_lens[:num_seqs]
        runtime_lens = self._draft_kv_runtime_lens[:num_seqs]
        if num_contexts > 0:
            runtime_lens[:num_contexts].copy_(
                cached_lens[:num_contexts] +
                target.seq_lens_kv_cuda[:num_contexts])
        runtime_lens[num_contexts:num_seqs].copy_(
            cached_lens[num_contexts:num_seqs] +
            num_accepted_tokens[num_contexts:num_seqs])
        self._update_draft_kv_lengths()

    def apply_spec_decode_kv_lens_offsets(
        self,
        offsets: torch.Tensor,
        num_generations: int,
        tokens_per_generation: int,
        *,
        num_chunked_contexts: int = 0,
        restore: bool = False,
    ) -> None:
        """Apply overlap-scheduler corrections to FlashInfer's live KV state."""
        if self._is_shared_kv_draft_view or self._is_separate_kv_draft_view:
            raise RuntimeError(
                "Speculative KV offsets must be applied to target metadata")
        if not self._uses_full_generation_page_table:
            return
        if num_chunked_contexts == 0 and num_generations == 0:
            return

        direction = -1 if restore else 1
        num_contexts = self.num_contexts
        if num_chunked_contexts > 0:
            row_slice = slice(num_contexts - num_chunked_contexts, num_contexts)
            runtime_offsets = offsets[:num_chunked_contexts]
            num_runtime_tokens = num_chunked_contexts * tokens_per_generation
            token_slice = slice(self.num_ctx_tokens - num_runtime_tokens,
                                self.num_ctx_tokens)
        else:
            row_slice = slice(num_contexts, num_contexts + num_generations)
            runtime_offsets = offsets[:num_generations]
            num_runtime_tokens = num_generations * tokens_per_generation
            token_slice = slice(self.num_ctx_tokens,
                                self.num_ctx_tokens + num_runtime_tokens)

        self._cached_token_lens[row_slice].add_(runtime_offsets,
                                                alpha=direction)
        self._logical_kv_lens[row_slice].add_(runtime_offsets, alpha=direction)
        token_offsets = runtime_offsets.repeat_interleave(tokens_per_generation)
        self._positions[token_slice].add_(token_offsets, alpha=direction)
        xqa = self._xqa_target
        if num_chunked_contexts == 0 and xqa is not None and xqa.num_rows > 0:
            # XQA target rows are the generation tokens in order.
            xqa.row_kv_lens[:num_runtime_tokens].add_(token_offsets,
                                                      alpha=direction)
        view = self.mixed_precision_staging
        if view is not None and view.manager is self.kv_cache_manager:
            # Keep the staging lengths in step with the KV lengths.
            view.lengths[:, row_slice].add_(runtime_offsets, alpha=direction)

        for wrappers in self._plan_params_to_wrappers.values():
            self._publish_decode_wrapper_kv_lens(wrappers.decode_wrapper)

    def _publish_decode_wrapper_kv_lens(self, decode_wrapper) -> None:
        """Publish device-logical lengths to a trtllm-gen decode wrapper."""
        kv_lens_buffer = getattr(decode_wrapper, "_kv_lens_buffer", None)
        if kv_lens_buffer is None or self.num_generations == 0:
            return

        if self._helix_runtime_host is not None and self.num_contexts == 0:
            copy_to_device(CopySite.ATTN_KV_LENS,
                           kv_lens_buffer[:self.num_generations],
                           self._helix_runtime_host[2, :self.num_generations])
            return

        if self._is_shared_kv_draft_view or self._is_separate_kv_draft_view:
            kv_lens_buffer[:self.num_generations].copy_(
                self._draft_kv_runtime_lens[:self.num_generations])
            return
        if not self._uses_full_generation_page_table:
            return

        start = self.num_contexts
        end = start + self.num_generations
        torch.add(
            self._cached_token_lens[start:end],
            self.seq_lens_kv_cuda[start:end],
            out=kv_lens_buffer[:self.num_generations],
        )

    def _debug_validate_page_table(self, kv_lens_host, logical_num_blocks,
                                   num_blocks) -> None:
        """Diagnostic: check the page table handed to FlashInfer is well formed.

        Every structural claim the kernel relies on is already on the host by
        the time this runs -- the index mirrors, the indptr host copies and the
        length arrays are all numpy or CPU tensors -- so the check costs no GPU
        work and no synchronization, which is what makes it usable on a path
        where a synchronization can hide the fault being chased.

        Off unless ``TRTLLM_FI_PAGE_TABLE_CHECK`` is set. Reports are bounded,
        because a malformed row repeats on every step of the request that owns
        it, and one line is printed when the check is armed and finds nothing,
        so that a clean run is distinguishable from a run the environment
        variable never reached.
        """
        if not os.environ.get(_PAGE_TABLE_CHECK_ENV, "").strip():
            return
        cls = FlashInferAttentionMetadata
        if cls._page_table_check_budget <= 0:
            return
        pool_size = getattr(self.kv_cache_manager, 'blocks_in_primary_pool',
                            None)
        pools = getattr(self, '_host_pool_indices', None) or {
            0: getattr(self, '_host_paged_kv_indices', None)
        }
        host_pools = {
            pool_id:
            (indices.cpu().numpy() if torch.is_tensor(indices) else indices)
            for pool_id, indices in pools.items()
        }
        try:
            problems = check_page_table(
                host_pools,
                num_blocks,
                logical_num_blocks,
                kv_lens_host,
                self.page_size,
                pool_size=pool_size,
            )
        except Exception as exc:  # pragma: no cover - a diagnostic must not break a run
            cls._page_table_check_budget -= 1
            logger.warning(
                f"[flashinfer] page table check failed to run: {exc}")
            return
        if problems:
            cls._page_table_check_budget -= 1
            logger.warning(
                f"[flashinfer] page table check, {self.num_contexts} context / "
                f"{self.num_generations} generation rows: " +
                "; ".join(problems))
        elif cls._page_table_check_budget == _PAGE_TABLE_CHECK_REPORTS:
            cls._page_table_check_budget -= 1
            logger.info(
                f"[flashinfer] page table check armed and clean on a batch of "
                f"{self.num_contexts} context / {self.num_generations} "
                f"generation rows, pool size {pool_size}")

    def _prepare_full_draft_page_table(self) -> None:
        """Expose every allocated draft page and use device KV lengths."""
        if self._uses_full_draft_page_table:
            return
        assert self.request_ids is not None
        block_ids_per_seq = self.kv_cache_manager.get_batch_cache_indices(
            self.request_ids, layer_idx=self._primary_kv_layer_idx)
        self.num_blocks = [len(block_ids) for block_ids in block_ids_per_seq]
        self.num_context_blocks = 0
        self.num_generation_blocks = sum(self.num_blocks)
        paged_kv_indices = self.kv_cache_manager.get_batch_cache_indices_flat(
            self.request_ids,
            self.num_blocks,
            layer_idx=self._primary_kv_layer_idx)
        self._paged_kv_indices[:paged_kv_indices.numel()].copy_(
            paged_kv_indices, non_blocking=True)
        self._host_paged_kv_indices = paged_kv_indices

        host_indptr = maybe_pin_memory(
            torch.from_numpy(
                np.concatenate([[0], np.cumsum(self.num_blocks)
                                ]).astype(np.int32, copy=False)))
        num_seqs = self.num_seqs
        self.paged_kv_indptr_decode[:num_seqs + 1].copy_(host_indptr,
                                                         non_blocking=True)
        self._host_paged_kv_indptr_decode = host_indptr
        self.paged_kv_indptr = self.paged_kv_indptr_decode[:num_seqs + 1]
        self._uses_full_draft_page_table = True
        self._update_draft_kv_lengths()

        if self.is_cuda_graph:
            for plan_params, wrappers in self._plan_params_to_wrappers.items():
                self._build_decode_block_tables(plan_params, wrappers)
        elif not torch.cuda.is_current_stream_capturing():
            self._clean_cached_plans(defer_plan=False)

    def _update_draft_kv_lengths(self) -> None:
        """Publish runtime KV lengths to a shared or separate draft view."""
        num_seqs = self.num_seqs
        runtime_lens = self._draft_kv_runtime_lens[:num_seqs]
        self._cached_token_lens[:num_seqs].copy_(runtime_lens)
        self._paged_kv_last_page_len[:num_seqs].copy_(runtime_lens)
        self._paged_kv_last_page_len[:num_seqs].sub_(1)
        torch.remainder(self._paged_kv_last_page_len[:num_seqs],
                        self.page_size,
                        out=self._paged_kv_last_page_len[:num_seqs])
        self._paged_kv_last_page_len[:num_seqs].add_(1)
        if self._is_shared_kv_draft_view:
            return

        self._cached_token_lens[:num_seqs].sub_(1)
        self._positions[:num_seqs].copy_(self._cached_token_lens[:num_seqs])
        torch.arange(num_seqs + 1,
                     dtype=torch.int32,
                     device=self._qo_indptr.device,
                     out=self._qo_indptr[:num_seqs + 1])
        torch.arange(num_seqs,
                     dtype=torch.int32,
                     device=self._batch_indices.device,
                     out=self._batch_indices[:num_seqs])

    def update_for_spec_dec(self) -> None:
        if not self._is_separate_kv_draft_view:
            return
        self._prepare_full_draft_page_table()
        self._update_draft_kv_lengths()

    @property
    def needs_helix_global_prompt_lens(self) -> bool:
        return (self.mapping is not None and self.mapping.has_cp_helix()
                and not isinstance(self.kv_cache_manager, KVCacheManagerV2))

    def update_helix_param(
        self,
        helix_position_offsets: list[int],
        helix_is_inactive_rank: list[bool],
        helix_owned_new_tokens: Optional[list[int]] = None,
        helix_global_prompt_lens: Optional[list[int]] = None,
    ) -> None:
        """Store global query positions and inactive rows for HELIX generation."""
        super().update_helix_param(helix_position_offsets,
                                   helix_is_inactive_rank,
                                   helix_owned_new_tokens,
                                   helix_global_prompt_lens)
        self._helix_positions_host = list(helix_position_offsets)
        self._helix_inactive_host = list(helix_is_inactive_rank)
        if helix_global_prompt_lens is not None:
            if len(helix_global_prompt_lens) != len(helix_position_offsets):
                raise ValueError("HELIX prompt lengths must match query rows")
            self.helix_global_prompt_lens = list(helix_global_prompt_lens)

    def __post_init__(self) -> None:
        if (isinstance(self.kv_cache_manager, KVCacheManagerV2)
                and self.kv_cache_manager.enable_swa_scratch_reuse):
            raise ValueError(
                "FlashInfer attention does not support SWA scratch reuse. "
                "Set kv_cache_config.enable_swa_scratch_reuse=False or use "
                "the TRTLLM attention backend.")
        super().__post_init__()
        self._post_init_with_buffers(self.cuda_graph_buffers)

    def _post_init_with_buffers(self, buffers) -> None:
        capture_graph = self.is_cuda_graph

        if self.workspace_buffer is None:
            # Note: even though flashinfer only recommends 128 MB, we have to push it
            # a bit higher to cover all possible CUDA graph cases. If it's too small,
            # warmup will crash.
            # FlashInfer's split-KV decode plan sizes its temp buffers proportionally to
            # SM count; 320 MB was tuned for a 148-SM baseline, so scale up (never down)
            # on GPUs with more SMs.
            baseline_sms = 148
            baseline_bytes = 320 * 1024 * 1024
            num_sms = torch.cuda.get_device_properties(
                torch.cuda.current_device()).multi_processor_count
            workspace_bytes = max(baseline_bytes,
                                  baseline_bytes * num_sms // baseline_sms)
            self.workspace_buffer = self.get_empty(
                buffers,
                (workspace_bytes, ),
                dtype=torch.uint8,
                cache_name="workspace_buffer",
                capture_graph=capture_graph,
            )

        self.paged_kv_indptr_decode = torch.empty((self.max_num_requests + 1, ),
                                                  device='cuda',
                                                  dtype=torch.int)
        self.paged_kv_indptr_prefill = torch.empty(
            (self.max_num_requests + 1, ), device='cuda', dtype=torch.int)
        self._paged_kv_last_page_len = torch.empty((self.max_num_requests, ),
                                                   device='cuda',
                                                   dtype=torch.int)

        self._qo_indptr = torch.zeros(self.max_num_requests + 1,
                                      device='cuda',
                                      dtype=torch.int)

        self._kv_indptr = torch.zeros(
            self.max_num_requests + 1, device='cuda',
            dtype=torch.int) if self.is_cross else self._qo_indptr

        self._ragged_qo_indptr_buf = self.get_empty(
            buffers,
            (self.max_num_requests + 1, ),
            dtype=torch.int32,
            cache_name="_ragged_qo_indptr_buf",
            capture_graph=capture_graph,
        )
        self._ragged_kv_indptr_buf = self.get_empty(
            buffers,
            (self.max_num_requests + 1, ),
            dtype=torch.int32,
            cache_name="_ragged_kv_indptr_buf",
            capture_graph=capture_graph,
        )

        self._cached_token_lens = torch.empty((self.max_num_requests, ),
                                              dtype=torch.int,
                                              device='cuda')
        self._logical_kv_lens = self.get_empty(
            buffers,
            (self.max_num_requests, ),
            dtype=torch.int,
            cache_name="_logical_kv_lens",
            capture_graph=capture_graph,
        )
        self._draft_kv_runtime_lens = self.get_empty(
            buffers,
            (self.max_num_requests, ),
            dtype=torch.int,
            cache_name="_draft_kv_runtime_lens",
            capture_graph=capture_graph,
        )
        if (self.mapping is not None and self.mapping.has_cp_helix()
                and not self.enable_context_mla_with_cached_kv):
            self._helix_runtime = self.get_empty(
                buffers,
                (3, self.max_num_tokens),
                dtype=torch.int32,
                cache_name="_helix_runtime",
                capture_graph=capture_graph,
            )
            self._batch_indices = self._helix_runtime[0]
            self._positions = self._helix_runtime[1]
        else:
            self._batch_indices = torch.empty((self.max_num_tokens, ),
                                              dtype=torch.int,
                                              device='cuda')
            self._positions = torch.empty((self.max_num_tokens, ),
                                          dtype=torch.int,
                                          device='cuda')
        self._plan_params_to_wrappers = {}

        # Host-side state for sync-free trtllm-gen decode plans, retained by
        # prepare(): a host mirror of _paged_kv_indices (kept in lockstep
        # with the device buffer, with per-pool copies for VSWA swaps) and a
        # host copy of the decode indptr.  The per-plan_params persistent
        # block-table buffers live on FlashInferWrappers.
        self._host_pool_indices: Dict[int, torch.Tensor] = {}
        self._host_paged_kv_indices: Optional[torch.Tensor] = None
        self._host_paged_kv_indptr_decode: Optional[torch.Tensor] = None
        self._uses_full_generation_page_table = False
        self._max_num_blocks_per_seq = 0

        # VSWA (Variable Sliding Window Attention): models with per-layer
        # max_attention_window create separate V2 pool groups with independent
        # page numbering.  We need per-pool paged_kv_indices so each layer can
        # use the indices that match its pool's buffer.
        self._vswa_layer_to_pool: Optional[Dict[int, int]] = None
        self._vswa_pool_indices_cache: Optional[Dict[int, torch.Tensor]] = None
        self._primary_kv_layer_idx: Optional[int] = None
        self._primary_kv_pool_id = 0

        if self.kv_cache_manager is not None:
            blocks_in_primary_pool = self.kv_cache_manager.blocks_in_primary_pool
            attention_layer_indices = _get_attention_layer_indices(
                self.kv_cache_manager)

            # Maximum block count across attention pools: sizes the shared
            # page-index buffer and the VSWA pool buffers below.
            max_num_blocks = blocks_in_primary_pool
            for layer_idx in attention_layer_indices:
                layer_buffer = self.kv_cache_manager.get_buffers(layer_idx)
                if layer_buffer is not None:
                    max_num_blocks = max(max_num_blocks, layer_buffer.shape[0])
            if self._has_mixed_precision_staging():
                # The staging page space spans every sequence slot.
                max_num_blocks = max(
                    max_num_blocks,
                    (self.max_num_sequences or self.max_num_requests) *
                    self.kv_cache_manager.max_blocks_per_seq)
            self._paged_kv_indices = self.get_empty(
                buffers,
                (max_num_blocks, ),
                dtype=torch.int,
                cache_name="_paged_kv_indices",
                capture_graph=capture_graph,
            )
            self._max_num_blocks_per_seq = self.kv_cache_manager.max_blocks_per_seq

            # Layers may share one page-index list only when they are in the
            # same pool, page-index scale, and KV factor: VSWA splits pools,
            # and per-layer geometry (e.g. Gemma4 sliding/global head_dim)
            # splits scales even when all windows collapse to max_seq_len and
            # is_vswa is False. Mixed K-only/KV layers can use different view
            # indices even with the same physical scale. Guarded on V2-specific
            # attributes (V1 managers lack the per-pool infrastructure).
            mgr = self.kv_cache_manager
            get_scale = getattr(mgr, 'get_layer_page_index_scale', None)
            get_kv_factor = getattr(mgr, 'get_layer_kv_factor', None)
            layer_space: Dict[int, int] = {}
            if hasattr(mgr, 'layer_to_pool_mapping_dict') and get_scale:
                space_ids = {}
                for layer_idx in attention_layer_indices:
                    layer_offset = mgr.layer_offsets[layer_idx]
                    key = (mgr.layer_to_pool_mapping_dict[layer_offset],
                           get_scale(layer_idx),
                           get_kv_factor(layer_idx) if get_kv_factor else None)
                    if (self._has_mixed_precision_staging() and layer_offset
                            in mgr.mixed_precision_high_layers):
                        key = ("mixed_precision_staging", )
                    space_ids.setdefault(key, len(space_ids))
                    layer_space[layer_idx] = space_ids[key]
            if layer_space:
                self._primary_kv_layer_idx = next(iter(layer_space))
                self._primary_kv_pool_id = layer_space[
                    self._primary_kv_layer_idx]
            if layer_space and (getattr(mgr, 'is_vswa', False)
                                or len(set(layer_space.values())) > 1):
                self._vswa_layer_to_pool = {}
                self._vswa_pool_to_rep_layer: Dict[int, int] = {}
                for layer_idx, pool_id in layer_space.items():
                    self._vswa_layer_to_pool[layer_idx] = pool_id
                    if pool_id not in self._vswa_pool_to_rep_layer:
                        self._vswa_pool_to_rep_layer[pool_id] = layer_idx
                # Pre-allocate VSWA pool cache buffers.  These must be
                # stable (never reallocated) so that CUDA-graph-recorded
                # copies reference valid addresses across replays.
                # max_num_blocks (computed above) covers ALL pools so that
                # secondary pool buffers are large enough.
                for pool_id in set(self._vswa_layer_to_pool.values()):
                    buf_key = f'_vswa_pool_buf_{pool_id}'
                    if getattr(self, buf_key, None) is None:
                        setattr(
                            self, buf_key,
                            torch.empty(max_num_blocks,
                                        dtype=torch.int,
                                        device='cuda'))
        # Stable buffers for FlashInfer MLA decode; required for CUDA graphs.
        self._mla_qo_indptr_buf = self.get_empty(
            buffers,
            (self.max_num_requests + 1, ),
            dtype=torch.int32,
            cache_name="_mla_qo_indptr_buf",
            capture_graph=capture_graph,
        )
        self._mla_kv_len_arr_buf = self.get_empty(
            buffers,
            (self.max_num_requests, ),
            dtype=torch.int32,
            cache_name="_mla_kv_len_arr_buf",
            capture_graph=capture_graph,
        )
        # Rebind the wrapper to the freshly allocated buffers.
        self._ragged_prefill_wrapper = None
        self._mla_decode_wrapper = None
        self._mla_context_wrapper = None
        self._mla_ragged_plan_params = None
        self._mla_context_plan_params = None
        self._mla_decode_plan_params = None
        self._mla_ragged_planned = False
        self._mla_context_planned = False
        self._mla_decode_planned = False
        self._multi_item_params = None

    def create_cuda_graph_metadata(
            self,
            max_batch_size: int,
            sub_cross_metadata: bool = False,
            max_draft_tokens: int = 0,
            buffers=None,
            encode_only: bool = False,
            *,
            forward_scratch_buffers: Optional[Buffers] = None) -> Self:
        metadata = super().create_cuda_graph_metadata(
            max_batch_size,
            sub_cross_metadata,
            max_draft_tokens,
            buffers,
            encode_only,
            forward_scratch_buffers=forward_scratch_buffers)
        metadata.max_num_requests = max_batch_size
        metadata.max_num_tokens = max_batch_size * (1 + max_draft_tokens)
        # The graph owns distinct assistant wrappers and stable metadata
        # buffers; never inherit eager state through the shallow copy.
        metadata._draft_metadata = None
        metadata._xqa_target = None
        metadata._xqa_block_index = None
        # Post init again to make sure all tensors are allocated
        metadata.__post_init__()
        return metadata

    @property
    def page_size(self) -> int:
        """
        Number of tokens per cache page
        """
        assert self.kv_cache_manager is not None, (
            "page_size is undefined without a KV cache manager; use the "
            "ragged prefill path instead.")
        return self.kv_cache_manager.tokens_per_block

    def _plan_ragged_no_kv(
        self,
        plan_params: PlanParams,
        ragged_prefill_wrapper: Any,
        flashinfer_backend: str,
    ) -> None:
        is_causal = plan_params.attention_mask_type == AttentionMaskType.causal
        if plan_params.attention_mask_data is not None:
            window_left = -1
        else:
            window_left = plan_params.window_left

        # Lengths are already on GPU via AttentionMetadata (seq_lens setter -> _seq_lens_cuda).
        assert self.seq_lens_cuda is not None
        assert self.seq_lens is not None

        # NB: When kv_cache_manager is None (e.g. ViT), ragged prefill runs only for the context phase.
        #     Restrict seq_lens and index tensors to the first num_contexts entries accordingly.
        #
        # NB: flashinfer expects seq_len (BatchPrefillWithPagedKVCacheWrapper only), paged_kv_last_page_len, qo_indptr,
        #     and paged_kv_indptr to be host tensors (if not, it synchronously copies them to the host).
        #     => not using self.qo_indptr and self.kv_indptr here
        num_contexts = self.num_contexts
        q_and_kv_seqlens = self.seq_lens[:num_contexts]
        q_and_kv_seqlens_cuda = self.seq_lens_cuda[:self.num_contexts]
        query_output_indptr = torch.zeros(
            num_contexts + 1,
            dtype=torch.int32,
            pin_memory=prefer_pinned(),
        )
        key_value_indptr = query_output_indptr
        num_query_output_heads = plan_params.num_heads
        num_key_value_heads = plan_params.num_kv_heads
        attention_head_dim = plan_params.head_dim

        max_query_tokens_per_sequence = 0
        if num_contexts > 0:
            query_output_indptr[1:].copy_(torch.cumsum(q_and_kv_seqlens, dim=0))
            # key_value_indptr is query_output_indptr
            max_query_tokens_per_sequence = cast(int,
                                                 q_and_kv_seqlens.max().item())

        if (multi_item_params := plan_params.multi_item_params) is not None:
            if flashinfer_backend not in ["fa2", "fa3"]:
                raise ValueError(
                    "The selected FlashInfer attention backend does not support multi-item attention masking."
                )
            assert isinstance(ragged_prefill_wrapper,
                              flashinfer.BatchPrefillWithPagedKVCacheWrapper
                              )  # _PageSizeOnePrefillWrapper
            plan_kwargs = dict(
                prefix_len_ptr=multi_item_params.prefix_len_ptr,
                token_pos_in_items_ptr=multi_item_params.token_pos_in_items_ptr,
                token_pos_in_items_len=multi_item_params.token_pos_in_items_len,
                max_item_len_ptr=multi_item_params.max_item_len_ptr,
                paged_kv_indptr=key_value_indptr,
                paged_kv_indices=torch.arange(key_value_indptr[-1].item(),
                                              device=key_value_indptr.device,
                                              dtype=key_value_indptr.dtype),
                paged_kv_last_page_len=torch.ones_like(q_and_kv_seqlens),
                page_size=1,
                seq_lens=q_and_kv_seqlens,
            )
        else:
            assert isinstance(ragged_prefill_wrapper,
                              flashinfer.BatchPrefillWithRaggedKVCacheWrapper)
            max_key_value_tokens_per_sequence = max_query_tokens_per_sequence
            # Do not pass v_indptr/o_indptr for self-attention. When they are omitted, FlashInfer
            # aliases them to the CUDA-graph-stable kv/qo buffers; passing them explicitly creates
            # fresh CUDA tensors during plan(), leaving replay with stale captured offset pointers.
            plan_kwargs = dict(
                kv_indptr=key_value_indptr,
                seq_lens=q_and_kv_seqlens_cuda,
                seq_lens_q=q_and_kv_seqlens_cuda,
                max_sequence_kv=
                max_key_value_tokens_per_sequence,  # breaks BatchPrefillWithPagedKVCacheWrapper
            )
        ragged_prefill_wrapper.plan(
            qo_indptr=query_output_indptr,
            num_qo_heads=num_query_output_heads,
            num_kv_heads=num_key_value_heads,
            head_dim_qk=attention_head_dim,
            custom_mask=plan_params.attention_mask_data,
            causal=is_causal,
            sm_scale=plan_params.sm_scale,
            window_left=window_left,
            q_data_type=plan_params.q_dtype,
            kv_data_type=plan_params.kv_dtype,
            max_token_per_sequence=max_query_tokens_per_sequence,
            **plan_kwargs,
        )

    def _process_multi_item_part_lens(
        self,
        multi_item_part_lens: list[list[int]],
        *,
        device: torch.device,
    ) -> FlashInferMultiItemParams:
        if self.num_generations > 0:
            raise ValueError(
                "\"multi_item_part_lens\" not supported for generation requests."
            )
        if len(multi_item_part_lens) != self.num_contexts:
            raise ValueError(
                "\"multi_item_part_lens\" needs to be provided for all requests."
            )
        if any([len(part_lens) < 2 for part_lens in multi_item_part_lens]):
            raise ValueError(
                "\"multi_item_part_lens\" must have at least two elements")

        prefix_len_ptr = torch.tensor(
            [req_part_lens[0] for req_part_lens in multi_item_part_lens],
            pin_memory=prefer_pinned(),
            dtype=torch.uint32,
        ).to(device=device, non_blocking=True)
        token_pos_in_items_raw_lens = [  # 'raw' lengths before padding
            sum(req_part_lens[1:]) + len(req_part_lens)
            for req_part_lens in multi_item_part_lens
        ]
        token_pos_in_items_len = max(token_pos_in_items_raw_lens)
        max_item_len_ptr = torch.tensor(
            [max(req_part_lens[1:]) for req_part_lens in multi_item_part_lens],
            pin_memory=prefer_pinned(),
            dtype=torch.uint16,
        ).to(device=device, non_blocking=True)

        # token_pos_in_items_ptr is obtained by concatenating range(item_len + 1) for each item in
        # every request, followed by [0] (final delimiter) which is fused with padding for simplicity.
        range_ends = torch.tensor(
            [
                item_len + 1
                for req_part_lens, token_pos_in_items_raw_len in zip(
                    multi_item_part_lens,
                    token_pos_in_items_raw_lens,
                    strict=True) for item_len in
                chain(req_part_lens[1:],
                      [token_pos_in_items_len - token_pos_in_items_raw_len])
            ],
            pin_memory=prefer_pinned(),
            dtype=torch.int32,
        ).to(device=device, non_blocking=True)
        token_pos_in_items_ptr = torch_multi_arange(
            range_ends,
            output_length=(token_pos_in_items_len * len(multi_item_part_lens)),
        )
        # next, mask out the padding
        mask_entries = torch.arange(2, dtype=torch.uint8).to(
            device=device,
            non_blocking=True,
            dtype=torch.bool,
        ).repeat(len(multi_item_part_lens))  # NB: .expand() does not work here
        mask_entry_repeats = torch.tensor(
            [
                repeat
                for token_pos_in_items_raw_len in token_pos_in_items_raw_lens
                for repeat in [
                    token_pos_in_items_raw_len,
                    token_pos_in_items_len - token_pos_in_items_raw_len,
                ]
            ],
            pin_memory=prefer_pinned(),
            dtype=torch.int32,
        ).to(device=device, non_blocking=True)
        padding_mask = torch.repeat_interleave(
            input=mask_entries,
            repeats=mask_entry_repeats,
            output_size=token_pos_in_items_ptr.size(0),
        )
        token_pos_in_items_ptr.masked_fill_(padding_mask, 0)
        token_pos_in_items_ptr = token_pos_in_items_ptr.to(dtype=torch.uint16,
                                                           non_blocking=True)

        return FlashInferMultiItemParams(
            prefix_len_ptr=prefix_len_ptr,
            max_item_len_ptr=max_item_len_ptr,
            token_pos_in_items_ptr=token_pos_in_items_ptr,
            token_pos_in_items_len=token_pos_in_items_len,
        )

    def _build_decode_block_tables(
            self, plan_params: PlanParams,
            wrappers: FlashInferWrappers) -> Optional[torch.Tensor]:
        """Build the trtllm-gen decode block table on the host.

        When ``block_tables`` is not passed to
        ``BatchDecodeWithPagedKVCacheWrapper.plan()``, flashinfer rebuilds
        it with a per-request loop whose slice bounds are GPU scalars —
        one cudaStreamSynchronize + one scalar D2H read per generation
        request per plan.  Instead, build the ``[num_gens, max_n]`` table
        here with one vectorized pass over the host mirror of the active
        pool's flat page indices (no GPU reads) and push it with a single
        async H2D into a persistent device buffer held by ``wrappers``.
        Under CUDA-graph metadata the buffer is allocated once at full
        capacity width and never moves, so captured decode kernels keep
        reading valid memory while prepare() refreshes the contents in
        place; the eager path re-plans every step and may grow its buffer
        geometrically.

        Returns None when the host data (or memory for the buffer) is
        unavailable; the caller then falls back to flashinfer's own
        rebuild — itself sync-free now that the plan indptr is a host
        tensor. Such a plan remains uncached under CUDA-graph metadata:
        warmup may retry, but capture requires the full-capacity buffer.
        """
        if plan_params.attention_mask_data is not None:
            # Masked plans are flushed every step, taking their wrappers
            # (and any buffers on them) along; don't churn per-step
            # block-table allocations for them.
            return None
        num_gens = self.num_generations
        if num_gens == 0:
            return None
        host_paged_kv_indices = self._host_pool_indices.get(
            plan_params.kv_pool_id, self._host_paged_kv_indices)
        if host_paged_kv_indices is None:
            return None
        gen_num_blocks = np.asarray(self.num_blocks[self.num_contexts:],
                                    dtype=np.int64)
        max_n = int(gen_num_blocks.max())
        if max_n > self._max_num_blocks_per_seq:
            # A request can never reference more than max_blocks_per_seq;
            # defensive guard for inconsistent metadata.
            return None
        block_tables = wrappers.decode_block_tables
        if (self.is_cuda_graph and block_tables is not None
                and block_tables.size(1) < max_n):
            # Never reallocate under CUDA graphs: captured decode kernels
            # hold the buffer address.
            return None
        if block_tables is None or block_tables.size(1) < max_n:
            if self.is_cuda_graph:
                # Allocated once at capture warmup; full capacity width so
                # replays never need a wider table.
                width = self._max_num_blocks_per_seq
            else:
                # Eager path replans (and re-reads the table) every step,
                # so the buffer may grow geometrically as sequences do.
                width = min(max(64, 1 << (max_n - 1).bit_length()),
                            self._max_num_blocks_per_seq)
            try:
                block_tables = torch.zeros((self.max_num_requests, width),
                                           dtype=torch.int32,
                                           device='cuda')
            except torch.OutOfMemoryError:
                # E.g. the KV-estimation warmup forwards run with device
                # memory deliberately exhausted; fall back to flashinfer's
                # rebuild rather than failing the forward.
                return None
            wrappers.decode_block_tables = block_tables
        host_block_tables = wrappers.host_decode_block_tables
        if host_block_tables is None or host_block_tables.size(1) < max_n:
            host_width = min(max(64, 1 << (max_n - 1).bit_length()),
                             block_tables.size(1))
            host_block_tables = torch.zeros((self.max_num_requests, host_width),
                                            dtype=torch.int32,
                                            pin_memory=prefer_pinned())
            wrappers.host_decode_block_tables = host_block_tables
        start = self.num_context_blocks
        decode_flat = host_paged_kv_indices.numpy()[start:start +
                                                    int(gen_num_blocks.sum())]
        table = host_block_tables.numpy()[:num_gens, :max_n]
        table[:] = 0
        table[np.arange(max_n)[None, :] < gen_num_blocks[:, None]] = \
            decode_flat
        # Rewriting the host buffer is safe: _plan_with_params synchronizes
        # the stream before planning, so the previous plan's H2D has
        # completed.
        block_tables[:num_gens, :max_n].copy_(
            host_block_tables[:num_gens, :max_n], non_blocking=True)
        # Seed the extent used by `prepare()` to clear entries if the first graph replay has fewer
        # requests or a narrower block table.
        wrappers.decode_block_table_active_rows = num_gens
        wrappers.decode_block_table_active_width = max_n
        return block_tables[:num_gens]

    def _clean_cached_plans(
        self,
        *,
        defer_plan: bool,
        refreshed_plans: AbstractSet[PlanParams] = frozenset()):
        for plan_params in list(self._plan_params_to_wrappers.keys()):
            # Generally, plan_params with non-trivial attention masking are relevant only the
            # corresponding forward pass. So, flush them out here as they won't be relevant for
            # subsequent forward calls.
            if plan_params.attention_mask_data is None and plan_params.multi_item_params is None:
                wrappers = self._plan_params_to_wrappers[plan_params]
                if (self._helix_runtime_host is not None
                        and wrappers.helix_window_wrapper is not None):
                    wrappers.is_planned = False
                    self._plan_helix_window(plan_params)
                    continue
                if (wrappers.fa2_plan_num_blocks is not None
                        or plan_params in refreshed_plans):
                    continue
                wrappers.is_planned = False
                if not defer_plan:
                    decode_wrapper = wrappers.decode_wrapper
                    self._plan_with_params(
                        plan_params,
                        flashinfer_backend=(decode_wrapper._backend
                                            if decode_wrapper is not None else
                                            "fa2"))
            else:
                del self._plan_params_to_wrappers[plan_params]

    def _refresh_fa2_cuda_graph_plans(self) -> None:
        """Refresh captured FA2 schedules after page metadata is finalized."""
        num_blocks = tuple(self.num_blocks[self.num_contexts:])
        for plan_params, wrappers in self._plan_params_to_wrappers.items():
            if (plan_params.attention_mask_data is not None
                    or plan_params.multi_item_params is not None
                    or wrappers.fa2_plan_num_blocks is None):
                continue
            if not num_blocks:
                wrappers.fa2_plan_num_blocks = None
            elif wrappers.fa2_plan_num_blocks != num_blocks:
                # Graph replay does not re-enter forward_impl. Each wrapper
                # owns its persistent integer plan workspace, while the shared
                # float workspace is run scratch.
                wrappers.is_planned = False
                self._plan_with_params(plan_params)

    def prepare(self) -> None:

        def _to_int32_tensor(arr: np.ndarray) -> torch.Tensor:
            """Host int32 staging tensor for async H2D copies; pinned when
            beneficial.

            torch.tensor(..., pin_memory=True) rejects numpy sources, hence
            from_numpy + pin.
            """
            return maybe_pin_memory(
                torch.from_numpy(arr.astype(np.int32, copy=False)))

        helix_generation = self._helix_runtime is not None and self.num_contexts == 0
        if helix_generation:
            assert self.request_ids is not None
            if self.num_seqs != len(self.request_ids):
                raise NotImplementedError(
                    "FlashInfer HELIX generation supports beam width one only.")

        super().prepare()
        extra_attrs = get_model_extra_attrs()
        if extra_attrs is None:
            get_global_attrs().attention_metadata = weakref.ref(self)
        # start and end indices of each sequence in the ragged query
        assert self.seq_lens_cuda is not None
        torch.cumsum(self.seq_lens_cuda,
                     dim=0,
                     dtype=torch.int32,
                     out=self._qo_indptr[1:self.seq_lens_cuda.size(0) + 1])

        if self.multi_item_part_lens is not None:
            self._multi_item_params = self._process_multi_item_part_lens(
                self.multi_item_part_lens, device=self.seq_lens_cuda.device)
        else:
            self._multi_item_params = None

        if self.kv_cache_manager is None:
            assert self.request_ids is not None
            assert self.num_generations == 0, (
                "FlashInfer without a KV cache manager only supports context-only "
                "batches (num_generations == 0) in TRT-LLM.")
            if self.is_cross:
                raise NotImplementedError(
                    "FlashInfer without a KV cache manager is not tested for cross attention."
                )
            self.kv_cache_params = KVCacheParams(use_cache=False)
            n = self.num_seqs
            self._cached_token_lens[:n].zero_()
            self.num_ctx_cached_tokens = 0
            self._clean_cached_plans(defer_plan=False)
            return

        if self._multi_item_params is not None:
            raise ValueError(
                "multi_item_part_lens with KV cache is not supported")

        # number of tokens in the kv cache for each sequence in the batch
        num_cached_tokens_per_seq = self.kv_cache_params.num_cached_tokens_per_seq
        cached_token_lens = torch.tensor(num_cached_tokens_per_seq,
                                         dtype=torch.int,
                                         pin_memory=prefer_pinned())
        self._cached_token_lens[:cached_token_lens.size(0)].copy_(
            cached_token_lens, non_blocking=True)
        if self.num_contexts > 0:
            self.num_ctx_cached_tokens = sum(
                num_cached_tokens_per_seq[:self.num_contexts])
        else:
            self.num_ctx_cached_tokens = 0

        # Number of tokens needed in the KV cache for each sequence after the next pass.
        # Kept on the host: every consumer below needs host values, so a device-side computation
        # would force a sync per step. These logical block counts describe committed history, not
        # all pages that the KV manager has reserved for fixed-width speculative appends.
        helix_runtime_host = None
        if helix_generation:
            assert self.seq_lens_kv is not None
            if (self.kv_cache_manager.max_draft_len > 0
                    or not np.all(self.seq_lens_kv.numpy() == 1)):
                raise NotImplementedError(
                    "FlashInfer HELIX generation supports single-beam, non-speculative single-token queries."
                )
            assert self._helix_inactive_host is not None
            cached = np.asarray(num_cached_tokens_per_seq, dtype=np.int32)
            inactive = np.asarray(self._helix_inactive_host, dtype=np.bool_)
            kv_lens_host = cached + ~inactive
            helix_runtime_host = _to_int32_tensor(
                np.stack(
                    (np.arange(self.num_seqs), np.where(inactive, -1,
                                                        cached), kv_lens_host)))
        else:
            kv_lens_host = np.asarray(
                num_cached_tokens_per_seq,
                dtype=np.int64) + self.seq_lens_kv.numpy()
        self._helix_runtime_host = helix_runtime_host
        logical_num_blocks = ((kv_lens_host + self.page_size - 1) //
                              self.page_size)
        num_blocks = logical_num_blocks
        use_full_generation_page_table = self.kv_cache_params.use_full_generation_page_table
        self._uses_full_generation_page_table = use_full_generation_page_table
        if use_full_generation_page_table:
            # Generation rows need every reserved page to keep a speculative append addressable
            # across a page boundary. Treating that wider table as the logical sequence would make
            # FlashInfer attend to uncommitted draft slots, so plans and positions use the separate
            # device logical lengths populated below.
            assert self.request_ids is not None
            num_blocks = np.asarray(
                _get_page_table_num_blocks(
                    self.kv_cache_manager,
                    self.request_ids,
                    logical_num_blocks.tolist(),
                    self.num_contexts,
                ),
                dtype=np.int64,
            )
        self.num_blocks = num_blocks.tolist()

        assert self.request_ids is not None

        # start and end indices of each sequence in the ragged key and value
        # for self attention it's the same as qo_indptr so avoid computing twice.
        if self.is_cross:
            # start and end indices of each sequence in the ragged key and value
            torch.cumsum(self.seq_lens_kv_cuda,
                         dim=0,
                         dtype=torch.int32,
                         out=self._kv_indptr[1:self.seq_lens_kv_cuda.size(0) +
                                             1])

        # number of cache blocks used by each sequence in the cache
        # NOTE: do not use len(block_ids) - that will give you a number
        # that can be too big if using chunked prefill/kv cache reuse
        # since we allocate all blocks ahead of time.
        self.num_context_blocks = sum(self.num_blocks[:self.num_contexts])
        self.num_generation_blocks = sum(self.num_blocks[self.num_contexts:])

        if self._has_mixed_precision_staging():
            self.prepare_mixed_precision_kv(
                self.kv_layout, self.kv_cache_manager.tokens_per_block)

        # indices of used cache blocks for each sequence
        primary_layer_idx = self._primary_kv_layer_idx
        kv_cache_manager = (self.get_mixed_precision_kv_view(primary_layer_idx)
                            or self.kv_cache_manager)
        paged_kv_indices = kv_cache_manager.get_batch_cache_indices_flat(
            self.request_ids, self.num_blocks, layer_idx=primary_layer_idx)
        if primary_layer_idx is not None:
            self._sanitize_swa_page_indices(paged_kv_indices, primary_layer_idx)

        self._paged_kv_indices[:paged_kv_indices.size(0)].copy_(
            paged_kv_indices, non_blocking=True)

        # Retain a host mirror of _paged_kv_indices: decode plans build the
        # trtllm-gen block tables from host data, with no GPU round trips.
        # The VSWA block below re-points the mirror at the active pool's
        # copy whenever the device buffer is swapped.
        self._host_paged_kv_indices = paged_kv_indices

        # VSWA: build per-pool page index CUDA tensors so each layer can use
        # the indices that match its own pool's buffer.  Tensors live on CUDA
        # so that forward_impl swap via copy_() is device-to-device (CUDA-graph
        # capturable).
        if self._vswa_layer_to_pool is not None:
            unique_pools = set(self._vswa_layer_to_pool.values())
            primary_pool_id = self._primary_kv_pool_id
            # Use dedicated pre-allocated buffers for each pool's indices.
            # These buffers are created in __post_init__ so their addresses
            # stay stable across CUDA-graph replays.
            total_idx = paged_kv_indices.size(0)
            primary_buf = getattr(self, f'_vswa_pool_buf_{primary_pool_id}')
            primary_buf[:total_idx].copy_(self._paged_kv_indices[:total_idx],
                                          non_blocking=True)
            self._vswa_pool_indices_cache = {
                primary_pool_id: primary_buf,
            }
            self._host_pool_indices = {primary_pool_id: paged_kv_indices}
            for pool_id in unique_pools:
                if pool_id == primary_pool_id:
                    continue
                rep_layer = self._vswa_pool_to_rep_layer[pool_id]
                kv_cache_manager = (self.get_mixed_precision_kv_view(rep_layer)
                                    or self.kv_cache_manager)
                pool_indices = \
                    kv_cache_manager.get_batch_cache_indices_flat(
                        self.request_ids, self.num_blocks, layer_idx=rep_layer)
                self._sanitize_swa_page_indices(pool_indices, rep_layer)
                buf = getattr(self, f'_vswa_pool_buf_{pool_id}')
                buf[:pool_indices.size(0)].copy_(pool_indices,
                                                 non_blocking=True)
                self._vswa_pool_indices_cache[pool_id] = buf
                self._host_pool_indices[pool_id] = pool_indices
            self._vswa_active_pool_id = primary_pool_id

        # number of tokens in the last cache block used by each sequence,
        # derived from the logical rather than reservation-width page count.
        paged_kv_last_page_len = _to_int32_tensor(kv_lens_host -
                                                  (logical_num_blocks - 1) *
                                                  self.page_size)
        self._paged_kv_last_page_len[:paged_kv_last_page_len.size(0)].copy_(
            paged_kv_last_page_len, non_blocking=True)

        # Ragged page table, see https://docs.flashinfer.ai/tutorials/kv_layout.html#page-table-layout
        # For decoding, this MUST be allocated ahead of time (for CUDA graphs).
        # Prefill is prepared here as well just for the sake of consistency.
        paged_kv_indptr_decode = _to_int32_tensor(
            np.concatenate([[0], np.cumsum(num_blocks[self.num_contexts:])]))
        self.paged_kv_indptr_decode[:paged_kv_indptr_decode.size(0)].copy_(
            paged_kv_indptr_decode, non_blocking=True)
        # Retain the host copy: decode plans hand it to flashinfer so that
        # its indptr.cpu()/get_seq_lens calls do no D2H work.
        self._host_paged_kv_indptr_decode = paged_kv_indptr_decode

        paged_kv_indptr_prefill = _to_int32_tensor(
            np.concatenate([[0], np.cumsum(num_blocks[:self.num_contexts])]))
        self.paged_kv_indptr_prefill[:paged_kv_indptr_prefill.size(0)].copy_(
            paged_kv_indptr_prefill, non_blocking=True)

        # This paged_kv_indptr attribute has both prefill and decode information in it.
        # It's for the append_paged_kv_cache kernel.
        if self.num_contexts == 0:
            self.paged_kv_indptr = self.paged_kv_indptr_decode[:
                                                               paged_kv_indptr_decode
                                                               .size(0)]
        elif self.num_generations == 0:
            self.paged_kv_indptr = self.paged_kv_indptr_prefill[:
                                                                paged_kv_indptr_prefill
                                                                .size(0)]
        else:
            assert not self.is_cuda_graph, "Cannot mix decode/prefill with CUDA graphs"
            # Accumulate on the host and stage through pinned memory: .cuda()
            # on an unpinned tensor is a synchronous H2D that stalls the
            # executor thread behind in-flight kernels on every mixed step.
            self.paged_kv_indptr = _to_int32_tensor(
                np.concatenate([[0],
                                np.cumsum(num_blocks)])).to(device='cuda',
                                                            non_blocking=True)

        # For cross attention, num_tokens is 0 during decode, and we don't need to update kv cache.
        if helix_runtime_host is not None:
            copy_to_device(
                CopySite.FLASHINFER_HELIX_RUNTIME,
                self._helix_runtime[:, :self.num_seqs],
                helix_runtime_host,
            )
        elif self.num_tokens > 0:
            if use_full_generation_page_table:
                # The page-table indptr now describes addressable capacity. Deriving positions from
                # it would count reserved pages as committed KV and potentially shift appends beyond
                # the true sequence end.
                logical_kv_lens = _to_int32_tensor(kv_lens_host)
                self._logical_kv_lens[:logical_kv_lens.numel()].copy_(
                    logical_kv_lens, non_blocking=True)
                position_kv_lens = self._logical_kv_lens[:self.num_seqs]
            else:
                position_kv_lens = flashinfer.get_seq_lens(
                    self.paged_kv_indptr,
                    self.paged_kv_last_page_len,
                    self.page_size,
                )
            batch_indices, positions = flashinfer.get_batch_indices_positions(
                self.kv_indptr,
                position_kv_lens,
                self.num_tokens,
            )
            self._batch_indices[:batch_indices.size(0)].copy_(batch_indices,
                                                              non_blocking=True)
            self._positions[:positions.size(0)].copy_(positions,
                                                      non_blocking=True)

        # Re-plan MLA wrappers outside of forward/capture using the params
        # cached by prior warmup forwards. Forward still handles first-use or
        # dtype/shape changes by syncing only on a plan cache miss.
        self._mla_ragged_planned = False
        self._mla_context_planned = False
        self._mla_decode_planned = False
        if (self.num_contexts > 0 and self._mla_ragged_plan_params is not None
                and self._ragged_prefill_wrapper is not None):
            ragged_indptr = self.qo_indptr[:self.num_contexts + 1]
            self._do_plan_ragged(ragged_indptr, ragged_indptr,
                                 self._mla_ragged_plan_params)
            self._mla_ragged_planned = True

        if (self.num_contexts > 0 and self._mla_context_plan_params is not None
                and self._mla_context_wrapper is not None):
            num_contexts = self.num_contexts
            num_context_blocks = self.num_context_blocks
            context_qo_indptr = self.qo_indptr[:num_contexts + 1]
            context_kv_indptr = self.paged_kv_indptr_prefill[:num_contexts + 1]
            context_kv_indices = self._paged_kv_indices[:num_context_blocks]
            context_last_page_len = self._paged_kv_last_page_len[:num_contexts]
            self._do_plan_mla_context(
                qo_indptr=context_qo_indptr,
                kv_indptr=context_kv_indptr,
                kv_indices=context_kv_indices,
                kv_last_page_len=context_last_page_len,
                plan_params=self._mla_context_plan_params,
            )
            self._mla_context_planned = True

        # Re-plan the MLA decode wrapper outside of any stream capture.
        if (self.num_generations > 0
                and self._mla_decode_plan_params is not None
                and self._mla_decode_wrapper is not None):
            self._do_plan_mla_decode(self._mla_decode_plan_params)
            self._mla_decode_planned = True

        # VSWA: restore primary pool indices as the default.
        if (self._vswa_layer_to_pool is not None
                and self._vswa_pool_indices_cache is not None):
            primary_pool_id = self._primary_kv_pool_id
            total_blocks = self.num_generation_blocks + self.num_context_blocks
            src = self._vswa_pool_indices_cache[primary_pool_id][:total_blocks]
            self._paged_kv_indices[:total_blocks].copy_(src, non_blocking=True)
            self._vswa_active_pool_id = primary_pool_id
            self._host_paged_kv_indices = \
                self._host_pool_indices[primary_pool_id]

        if self._xqa_target is not None and self._xqa_target.in_use:
            self._build_xqa_target_inputs()
        elif self._uses_full_generation_page_table:
            # Allocate now so the KV-cache estimator's profiling run accounts for it.
            self._allocate_xqa_target_inputs()

        self._debug_validate_page_table(kv_lens_host, logical_num_blocks,
                                        num_blocks)

        active_wrappers = sum(pp.attention_mask_data is None
                              for pp in self._plan_params_to_wrappers)
        multiple_plans = active_wrappers > 1
        graph_decode = self.is_cuda_graph and self.num_generations > 0
        refreshed_plans = set()
        # CUDA graph + trtllm-gen: update _block_tables and _kv_lens_buffer
        # so the trtllm-gen decode kernel uses current page indices.
        if graph_decode and (multiple_plans
                             or self._vswa_pool_indices_cache is not None):
            decode_blocks = num_blocks[self.num_contexts:]
            max_blocks = int(decode_blocks.max())
            max_plan_len = None
            for plan_params, wrappers in self._plan_params_to_wrappers.items():
                if plan_params.attention_mask_data is not None:
                    continue
                decode_wrapper = wrappers.decode_wrapper
                block_tables = wrappers.decode_block_tables
                if block_tables is None:
                    continue
                pool_id = plan_params.kv_pool_id
                reuse_plan = (multiple_plans
                              and decode_wrapper._backend == "trtllm-gen"
                              and wrappers.is_planned
                              and not self._is_separate_kv_draft_view
                              and max_blocks <= block_tables.size(1))
                if pool_id is None and not reuse_plan:
                    continue
                batch_size, table_width = block_tables.shape
                rows = min(batch_size, self.num_generations)
                num_blocks_per_row = decode_blocks[:rows]
                active_width = int(num_blocks_per_row.max())
                # Include the previous live extent once when the batch or its longest sequence
                # shrinks. The zero-filled copy below clears entries that are no longer live; the
                # next update can shrink.
                update_rows = min(
                    batch_size,
                    max(rows, wrappers.decode_block_table_active_rows))
                update_width = min(
                    table_width,
                    max(active_width, wrappers.decode_block_table_active_width))
                host_block_tables = wrappers.host_decode_block_tables
                if (host_block_tables is None
                        or host_block_tables.size(0) < update_rows
                        or host_block_tables.size(1) < update_width):
                    # Grow geometrically to avoid reallocating whenever the longest sequence
                    # acquires one more KV-cache block.
                    host_width = min(
                        max(64, 1 << (update_width - 1).bit_length()),
                        table_width)
                    host_block_tables = torch.zeros(
                        (self.max_num_requests, host_width),
                        dtype=torch.int32,
                        pin_memory=prefer_pinned())
                    wrappers.host_decode_block_tables = host_block_tables

                # Build only the live (or previously live) rectangle on the host. This preserves
                # padded-row zeroing when batch size shrinks without launching full-capacity
                # `arange`, `gather`, `where`, `zero`, and copy kernels on every decode step.
                host_table = host_block_tables[:update_rows, :update_width]
                host_table.zero_()
                host_pool_indices = (self._host_paged_kv_indices
                                     if pool_id is None else
                                     self._host_pool_indices[pool_id])
                # Pool indices are flattened as context blocks followed by each generation request's
                # blocks.
                source_offset = self.num_context_blocks
                # This loop scales with the number of generation requests. Vectorizing ragged
                # rows would require padded mask or index tensor, so keep contiguous row copies
                # until profiling identifies this as a CPU bottleneck.
                for row, num_blocks_for_row in enumerate(num_blocks_per_row):
                    num_blocks_for_row = int(num_blocks_for_row)
                    host_table[row, :num_blocks_for_row].copy_(
                        host_pool_indices[source_offset:source_offset +
                                          num_blocks_for_row])
                    source_offset += num_blocks_for_row
                # Keep the graph-captured device address stable and transfer only the compact
                # rectangle prepared in pinned host memory.
                block_tables[:update_rows, :update_width].copy_(
                    host_block_tables[:update_rows, :update_width],
                    non_blocking=True)
                wrappers.decode_block_table_active_rows = rows
                wrappers.decode_block_table_active_width = active_width
                kv_lens_buf = getattr(decode_wrapper, '_kv_lens_buffer', None)
                if reuse_plan:
                    # run() also reads the host launch bound during capture. Account
                    # for reserved pages just as plan(indptr, last_page_len) does.
                    if max_plan_len is None:
                        plan_lens = flashinfer.get_seq_lens(
                            paged_kv_indptr_decode,
                            paged_kv_last_page_len[self.num_contexts:],
                            self.page_size)
                        max_plan_len = int(plan_lens.max())
                    decode_wrapper._max_kv_len = max_plan_len
                    refreshed_plans.add(plan_params)
                if kv_lens_buf is not None:
                    decode_kv_lens = _to_int32_tensor(
                        kv_lens_host[self.num_contexts:self.num_contexts +
                                     self.num_generations])
                    kv_lens_buf[:self.num_generations].copy_(decode_kv_lens,
                                                             non_blocking=True)
                    if self.num_generations < batch_size:
                        kv_lens_buf[self.num_generations:batch_size].zero_()

        # Refresh captured FA2 schedules only after all page metadata updates.
        # Under CUDA graphs every non-trtllm-gen decode wrapper carries
        # fa2_plan_num_blocks, so this is what keeps replayed plans current;
        # the deferral below only affects wrappers without a recorded tuple.
        # Eager multi-wrapper batches plan on demand. Graph batches must have
        # every warmed decode wrapper ready before the next forward starts.
        if not (self._is_separate_kv_draft_view and self.is_cuda_graph):
            self._refresh_fa2_cuda_graph_plans()
            self._clean_cached_plans(defer_plan=multiple_plans
                                     and not graph_decode,
                                     refreshed_plans=refreshed_plans)

        if (not self._is_shared_kv_draft_view
                and not self._is_separate_kv_draft_view
                and self._draft_metadata is not None):
            self._draft_metadata._sync_draft_view(self)

        if self.cross is not None and self.cross is not self:
            self.cross.prepare()

    def plan(self,
             num_heads: int,
             num_kv_heads: int,
             head_dim: int,
             q_dtype: torch.dtype,
             kv_dtype: torch.dtype,
             attention_mask_type: int,
             q_scaling: Optional[float] = None,
             attention_window_size: Optional[int] = None,
             attention_mask_data: Optional[torch.Tensor] = None,
             flashinfer_backend: str = "fa2") -> PlanParams:

        sm_scale = None
        if q_scaling is not None:
            sm_scale = _softmax_scale(head_dim, q_scaling)

        # FlashInfer decode accepts one q_len_per_req. Current paths keep generation widths
        # uniform (including padded speculative drafts); guard against malformed metadata or
        # future per-request draft widths rather than launching the wrong shape.
        q_len_per_req = 1
        if self.num_generations > 0:
            generation_seq_lens = self.seq_lens[self.
                                                num_contexts:self.num_contexts +
                                                self.num_generations]
            q_len_per_req = int(generation_seq_lens[0])
            if not torch.all(generation_seq_lens == q_len_per_req):
                raise ValueError(
                    "FlashInfer decode requires a uniform query length per "
                    f"request, but got {generation_seq_lens.tolist()}")

        plan_params = PlanParams(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            sm_scale=sm_scale,
            window_left=attention_window_size
            if attention_window_size is not None else -1,
            attention_mask_type=AttentionMaskType(attention_mask_type),
            # Only the prefill planner consumes the mask tensor. Decode graphs
            # reuse the same wrapper if a caller provides a fresh tensor.
            attention_mask_data=None if self.is_cuda_graph
            and self.num_contexts == 0 else attention_mask_data,
            multi_item_params=self._multi_item_params,
            kv_pool_id=getattr(self, "_vswa_active_pool_id", None),
            q_len_per_req=q_len_per_req,
        )
        return self._plan_with_params(plan_params, flashinfer_backend)

    def _use_tensor_cores(self, plan_params: PlanParams,
                          flashinfer_backend: str,
                          use_graph_tensor_cores: bool):
        # FlashInfer's BatchDecodeWithPagedKVCacheWrapper with tensor cores on
        # plans and runs the paged-*prefill* kernel against a synthetic
        # qo_indptr instead of the split-K decode kernel. FP8 KV needs it, and
        # so does a >= 4 query-to-KV head ratio by FlashInfer's own perf
        # heuristic -- which is a preference, not a requirement, and is worth
        # measuring per model.
        needs_tensor_cores = plan_params.kv_dtype in [
            torch.float8_e4m3fn, torch.float8_e5m2
        ]
        heuristic = needs_tensor_cores or (plan_params.num_heads //
                                           plan_params.num_kv_heads >= 4)
        override = decode_tensor_cores_override()
        # Multi-token queries (speculative decode) have no split-K decode
        # kernel either, so the knob only applies where both kernels exist.
        #
        # Those two are the exemptions this function owns; flashinfer 0.6.18
        # enforces a third. Passing a fixed_split_size raises "fixed_split_size
        # is only supported by tensor core decode for now" (decode.py:1136).
        # Nothing in this repo passes one, so it is always None here and that
        # guard cannot fire -- but if it ever starts being passed, an off
        # override would show up as a ValueError from inside plan() rather than
        # as a kernel choice, and this needs a third exemption.
        #
        # Two facts checked against the installed wheel rather than assumed,
        # because an A/B between these kernels depends on both. The
        # non-tensor-core module is selected with use_sliding_window =
        # (window_left != -1) and is passed window_left, so it serves
        # sliding-window layers too. And the CUDA-graph split-K replan
        # bookkeeping keys on the wrapper's backend, not on the tensor-core
        # choice, so replay stays correct either way.
        if (override is None or needs_tensor_cores
                or plan_params.q_len_per_req > 1):
            use_tensor_cores = heuristic
        else:
            use_tensor_cores = override

        # Warn when a requirement overrides TRTLLM_FI_DECODE_TENSOR_CORES=0.
        # CUDA graphs with head_dim > 128 and the trtllm-gen backend are
        # requirements, not preferences, so they correctly outrank an "off"
        # override -- but not silently: the override names an A/B leg, and a
        # leg that is quietly the other leg gets recorded as "no difference",
        # the one outcome worse than an error (it costs a measurement and reads
        # as a finding). Same reason a misspelled value raises above instead of
        # falling back to the default. ``use_graph_tensor_cores`` is passed in
        # because the caller also needs it for the wrapper's own flag.
        if ((use_graph_tensor_cores or flashinfer_backend == "trtllm-gen")
                and not use_tensor_cores and override is False):
            reason = ("CUDA graph with head_dim > 128"
                      if use_graph_tensor_cores else "the trtllm-gen backend")
            logger.warning_once(
                f"{FI_DECODE_TENSOR_CORES_ENV}=0 ignored: {reason} requires "
                "the tensor-core decode wrapper. This plan runs WITH tensor "
                "cores, so it is not the split-K arm.",
                key="fi_decode_tensor_cores_override_forced_on")

        return use_tensor_cores

    @staticmethod
    @functools.wraps(flashinfer.BatchPrefillWithPagedKVCacheWrapper)
    def _page_size_one_prefill_wrapper_builder(*args, **kwargs):
        return _PageSizeOnePrefillWrapper(
            flashinfer.BatchPrefillWithPagedKVCacheWrapper(*args, **kwargs))

    def _plan_helix_window(self, plan_params: PlanParams) -> PlanParams:
        wrappers = self._plan_params_to_wrappers.setdefault(
            plan_params, FlashInferWrappers(is_planned=False))
        if wrappers.helix_window_plan_event is not None:
            wait_event(wrappers.helix_window_plan_event)
        if wrappers.helix_window_wrapper is None:
            wrapper_kwargs: Dict[str, Any] = {}
            if self.is_cuda_graph:
                window_pages = (plan_params.window_left +
                                self.page_size) // self.page_size + 1
                page_capacity = self.max_num_requests * window_pages
                max_row_mask_bits = window_pages * self.page_size
                mask_capacity = self.max_num_requests * (
                    (max_row_mask_bits + 7) // 8) + 4
                wrapper_kwargs = dict(
                    qo_indptr_buf=self._qo_indptr[:self.max_num_requests + 1],
                    paged_kv_indptr_buf=torch.empty(self.max_num_requests + 1,
                                                    dtype=torch.int32,
                                                    device='cuda'),
                    paged_kv_indices_buf=torch.empty(page_capacity,
                                                     dtype=torch.int32,
                                                     device='cuda'),
                    paged_kv_last_page_len_buf=torch.empty(
                        self.max_num_requests, dtype=torch.int32,
                        device='cuda'),
                    custom_mask_buf=torch.empty(mask_capacity,
                                                dtype=torch.uint8,
                                                device='cuda'),
                    mask_indptr_buf=torch.empty(self.max_num_requests + 1,
                                                dtype=torch.int32,
                                                device='cuda'),
                )
            wrappers.helix_window_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace_buffer,
                self.kv_layout,
                use_cuda_graph=self.is_cuda_graph,
                backend="fa2",
                **wrapper_kwargs,
            )
        local_ends = self._helix_runtime_host[2].numpy()
        full_indptr = self._host_paged_kv_indptr_decode.numpy()
        full_indices = self._host_pool_indices.get(
            plan_params.kv_pool_id, self._host_paged_kv_indices).numpy()
        page_indices = []
        window_lens = []
        window_blocks = []
        masks = []
        for sequence, (position, local_end) in enumerate(
                zip(self._helix_positions_host, local_ends)):
            global_start = max(0, position - plan_params.window_left)
            prompt_len = (self.helix_global_prompt_lens[sequence] if
                          self.helix_global_prompt_lens is not None else None)
            local_start = self.kv_cache_manager.helix_local_prefix_len(
                global_start, prompt_len)
            first_page = local_start // self.page_size
            last_page = (local_end + self.page_size - 1) // self.page_size
            if local_start == local_end:
                last_page = first_page
                window_len = 0
            else:
                window_len = local_end - first_page * self.page_size
            page_start = full_indptr[sequence]
            page_indices.append(full_indices[page_start +
                                             first_page:page_start + last_page])
            window_lens.append(window_len)
            window_blocks.append(last_page - first_page)
            masks.append(np.arange(window_len) >= local_start % self.page_size)
        host_mask = maybe_pin_memory(
            torch.from_numpy(
                np.concatenate([
                    np.packbits(row_mask, bitorder="little")
                    for row_mask in masks
                ])))
        last_page_lens = maybe_pin_memory(
            torch.from_numpy(((np.asarray(window_lens) - 1) % self.page_size +
                              1).astype(np.int32)))
        window_indptr = maybe_pin_memory(
            torch.from_numpy(
                np.concatenate(
                    ([0], np.cumsum(window_blocks))).astype(np.int32)))
        window_indices = maybe_pin_memory(
            torch.from_numpy(np.concatenate(page_indices)))
        query_indptr = maybe_pin_memory(
            torch.arange(self.num_generations + 1, dtype=torch.int32))
        mask_indptr = maybe_pin_memory(
            torch.from_numpy(
                np.concatenate(
                    ([0],
                     np.cumsum([(len(row_mask) + 7) // 8
                                for row_mask in masks]))).astype(np.int32)))
        window_wrapper = wrappers.helix_window_wrapper
        packed_mask = host_mask
        if self.is_cuda_graph:
            device_indices = window_wrapper._paged_kv_indices_buf[:len(
                window_indices)]
            device_mask = window_wrapper._custom_mask_buf[:len(host_mask)]
            copy_to_device(CopySite.FLASHINFER_HELIX_WINDOW_INDICES,
                           device_indices, window_indices)
            copy_to_device(CopySite.FLASHINFER_HELIX_WINDOW_MASK, device_mask,
                           host_mask)
            window_indices = device_indices
            packed_mask = device_mask
        window_wrapper.plan(
            query_indptr,
            window_indptr,
            window_indices,
            last_page_lens,
            plan_params.num_heads,
            plan_params.num_kv_heads,
            plan_params.head_dim,
            self.page_size,
            causal=False,
            packed_custom_mask=packed_mask,
            non_blocking=True,
            sm_scale=plan_params.sm_scale,
            q_data_type=plan_params.q_dtype,
            kv_data_type=plan_params.kv_dtype,
            o_data_type=plan_params.q_dtype,
        )
        copy_to_device(CopySite.FLASHINFER_HELIX_WINDOW_MASK_INDPTR,
                       window_wrapper._mask_indptr_buf, mask_indptr)
        if wrappers.helix_window_plan_event is None:
            wrappers.helix_window_plan_event = torch.cuda.Event()
        wrappers.helix_window_plan_event.record(current_cuda_stream())
        wrappers.is_planned = True
        return plan_params

    def _plan_with_params(self,
                          plan_params: PlanParams,
                          flashinfer_backend: str = "fa2") -> PlanParams:
        if not self.needs_plan(plan_params):
            return plan_params

        if self.is_cuda_graph and torch.cuda.is_current_stream_capturing():
            raise ValueError(
                "Cannot plan() for flashinfer kernels while stream is capturing. "
                "Make sure you run a few warmup runs before capturing the graph!"
            )

        if (self._helix_runtime_host is not None
                and plan_params.window_left is not None
                and plan_params.window_left >= 0):
            return self._plan_helix_window(plan_params)

        if self.kv_cache_manager is None:
            if plan_params.multi_item_params is None:
                ragged_builder = flashinfer.BatchPrefillWithRaggedKVCacheWrapper
                # NB: cuDNN chosen in https://github.com/NVIDIA/TensorRT-LLM/pull/12911
                ragged_flashinfer_backend = "cudnn" if not _FORCE_RAGGED_FA2 else "fa2"
            else:
                if self.is_cuda_graph:
                    raise NotImplementedError(
                        "FlashInfer multi-item masking without a KV cache manager "
                        "does not support CUDA graph capture.")
                ragged_flashinfer_backend = flashinfer_backend
                # BatchPrefillWithRaggedKVCacheWrapper silently ignores multi-item scoring arguments,
                # using flashinfer.BatchPrefillWithPagedKVCacheWrapper with page_size=1 instead.
                # NB: https://github.com/sgl-project/sglang/pull/10979 also uses the paged-KV kernels.
                ragged_builder = self._page_size_one_prefill_wrapper_builder
            if plan_params in self._plan_params_to_wrappers:
                ragged_prefill_wrapper = self._plan_params_to_wrappers[
                    plan_params].ragged_prefill_wrapper
                assert ragged_prefill_wrapper is not None
                assert ragged_prefill_wrapper._backend == ragged_flashinfer_backend
            else:
                wrapper_kwargs: Dict[str, Any] = {}
                if plan_params.multi_item_params is None:
                    qo_indptr_buf = self._ragged_qo_indptr_buf[:self.
                                                               num_contexts + 1]
                    kv_indptr_buf = self._ragged_kv_indptr_buf[:self.
                                                               num_contexts + 1]
                    wrapper_kwargs = dict(
                        use_cuda_graph=self.is_cuda_graph,
                        qo_indptr_buf=qo_indptr_buf,
                        kv_indptr_buf=kv_indptr_buf,
                    )
                ragged_prefill_wrapper = ragged_builder(
                    self.workspace_buffer,
                    "NHD",  # ragged KVs use always NHD
                    backend=ragged_flashinfer_backend,
                    **wrapper_kwargs,
                )
            if self.num_contexts <= 0:
                raise ValueError(
                    "FlashInfer ragged prefill without KV cache requires "
                    "num_contexts >= 1.")
            self._plan_ragged_no_kv(
                plan_params,
                ragged_prefill_wrapper,
                flashinfer_backend=ragged_flashinfer_backend)
            self._plan_params_to_wrappers[plan_params] = FlashInferWrappers(
                is_planned=True,
                ragged_prefill_wrapper=ragged_prefill_wrapper,
            )
            return plan_params

        if plan_params.multi_item_params is not None:
            raise ValueError(
                "Multi-item masking not implemented for paged KV cache.")

        # One FlashInferWrappers per plan_params, mutated in place across
        # replans: it carries the persistent decode block tables, whose
        # device buffer address must survive replans for CUDA graphs.
        wrappers = self._plan_params_to_wrappers.get(plan_params)
        if wrappers is None:
            wrappers = FlashInferWrappers(is_planned=False)
            self._plan_params_to_wrappers[plan_params] = wrappers

        if wrappers.prefill_wrapper is None:
            wrappers.prefill_wrapper = \
                flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    self.workspace_buffer,
                    self.kv_layout,
                    backend=flashinfer_backend,
                    qo_indptr_buf=self.qo_indptr,
                    paged_kv_indptr_buf=self.paged_kv_indptr_prefill,
                    paged_kv_indices_buf=self._paged_kv_indices,
                    paged_kv_last_page_len_buf=self._paged_kv_last_page_len,
                    use_cuda_graph=self.is_cuda_graph)
        prefill_wrapper = wrappers.prefill_wrapper

        is_causal = plan_params.attention_mask_type == AttentionMaskType.causal

        # When Q is cast to FP8 (for NVFP4 models), output must remain
        # BF16 — pass o_data_type explicitly so the plan selects
        # QkvE4m3OBfloat16 cubins instead of QkvE4m3OE4m3.
        o_dtype = (torch.bfloat16 if plan_params.q_dtype
                   in (torch.float8_e4m3fn, torch.float8_e5m2) else None)

        def prefill_plan():
            # Setting `window_left` to -1 for custom attention mask is important.
            # Else, FlashInfer proceeds to use SWA regardless of attention_mask_data.
            if plan_params.attention_mask_data is not None:
                window_left = -1
            else:
                window_left = plan_params.window_left
            prefill_wrapper.plan(
                self.qo_indptr[:self.num_contexts + 1],
                self.paged_kv_indptr_prefill[:self.num_contexts + 1],
                self._paged_kv_indices[:self.num_context_blocks],
                self._paged_kv_last_page_len[:self.num_contexts],
                plan_params.num_heads,
                plan_params.num_kv_heads,
                plan_params.head_dim,
                self.page_size,
                causal=is_causal,
                sm_scale=plan_params.sm_scale,
                window_left=window_left,
                q_data_type=plan_params.q_dtype,
                kv_data_type=plan_params.kv_dtype,
                o_data_type=o_dtype,
                custom_mask=plan_params.attention_mask_data,
            )

        use_graph_tensor_cores = self.is_cuda_graph and plan_params.head_dim > 128
        if wrappers.decode_wrapper is None:
            use_tensor_cores = self._use_tensor_cores(plan_params,
                                                      flashinfer_backend,
                                                      use_graph_tensor_cores)
            # Gemma4's H256/H512 plans need a tensor-core wrapper with a stable
            # CUDA Graph launch layout. prepare() may refresh its split-K
            # schedule in the wrapper's fixed workspace as KV pages change.

            wrappers.decode_wrapper = \
                flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace_buffer,
                    self.kv_layout,
                    use_cuda_graph=self.is_cuda_graph,
                    paged_kv_indptr_buffer=self.paged_kv_indptr_decode,
                    paged_kv_indices_buffer=self._paged_kv_indices,
                    paged_kv_last_page_len_buffer=self._paged_kv_last_page_len,
                    use_tensor_cores=use_tensor_cores or use_graph_tensor_cores
                    or flashinfer_backend == "trtllm-gen",
                    backend=flashinfer_backend
                    if (flashinfer_backend != "fa2"
                        or self._helix_runtime_host is not None) else
                    ("fa2" if torch.cuda.get_device_capability() == (
                        9, 0) else "auto"),
                )
        decode_wrapper = wrappers.decode_wrapper

        def decode_plan() -> bool:
            assert decode_wrapper is not None
            if (self._uses_full_generation_page_table
                    and decode_wrapper._backend != "trtllm-gen"):
                raise ValueError(
                    "Reservation-width FlashInfer page tables require the "
                    "trtllm-gen decode backend's independent KV lengths.")
            # Host int32 indptr (retained by prepare, which always runs
            # before plans): flashinfer moves it to the device itself, and
            # its indptr.cpu()/get_seq_lens calls stay free of D2H syncs.
            paged_kv_indptr = self._host_paged_kv_indptr_decode
            assert paged_kv_indptr is not None
            # Persistent, host-built block table: skips flashinfer's
            # per-request rebuild loop, whose GPU-scalar slice bounds cost
            # one sync + one scalar D2H per generation request per plan.
            block_tables = None
            if decode_wrapper._backend == 'trtllm-gen':
                block_tables = self._build_decode_block_tables(
                    plan_params, wrappers)
            page_indices = self.paged_kv_indices
            if (block_tables is None and decode_wrapper._backend == "trtllm-gen"
                    and plan_params.kv_pool_id is not None):
                # FlashInfer builds its own block table when memory profiling
                # cannot allocate a full-width one. Use this wrapper's KV pool.
                page_indices = self._vswa_pool_indices_cache[
                    plan_params.kv_pool_id][:len(page_indices)]
            decode_wrapper.plan(
                paged_kv_indptr[:self.num_generations + 1],
                page_indices[self.num_context_blocks:],
                self.paged_kv_last_page_len[self.num_contexts:],
                plan_params.num_heads,
                plan_params.num_kv_heads,
                plan_params.head_dim,
                self.page_size,
                sm_scale=plan_params.sm_scale,
                window_left=plan_params.window_left,
                q_data_type=plan_params.q_dtype,
                kv_data_type=plan_params.kv_dtype,
                o_data_type=o_dtype,
                block_tables=block_tables,
                # Keep FlashInfer's recorded graph shape aligned with the wrapper cache key.
                q_len_per_req=plan_params.q_len_per_req,
                disable_split_kv=False,
            )
            # Graph replay reuses the split-KV schedule plan() computed, so
            # record the page tuple this decode plan was built for; prepare()
            # re-plans through _refresh_fa2_cuda_graph_plans() when the
            # generation page counts change. trtllm-gen is excluded because it
            # does its own per-step block-table/kv_lens refresh in prepare().
            if self.is_cuda_graph and decode_wrapper._backend != 'trtllm-gen':
                wrappers.fa2_plan_num_blocks = tuple(
                    self.num_blocks[self.num_contexts:])
            self._publish_decode_wrapper_kv_lens(decode_wrapper)
            return (not self.is_cuda_graph
                    or decode_wrapper._backend != "trtllm-gen"
                    or block_tables is not None)

        # Must sync after append_paged_kv_cache and before plan.
        torch.cuda.current_stream().synchronize()

        if self.num_contexts > 0:
            prefill_plan()

        # Generation rows that run XQA need no decode plan.
        decode_plan_ready = True
        if (self.num_generations > 0
                and not self.uses_xqa_target_decode(flashinfer_backend)):
            decode_plan_ready = decode_plan()

        wrappers.is_planned = decode_plan_ready

        return plan_params


class FlashInferAttention(AttentionBackend[FlashInferAttentionMetadata]):

    Metadata = FlashInferAttentionMetadata

    @classmethod
    def support_mla(cls) -> bool:
        return True

    @override
    @classmethod
    def support_multi_item_scoring(cls) -> bool:
        return True

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: Optional[int] = None,
        quant_config: Optional[QuantConfig] = None,
        q_scaling: Optional[float] = None,
        skip_create_weights_in_init: bool = False,
        mla_params: Optional[MLAParams] = None,
        **kwargs,
    ):
        self.flashinfer_backend = kwargs.pop('flashinfer_backend', "fa2")
        super().__init__(layer_idx, num_heads, head_dim, num_kv_heads,
                         quant_config, **kwargs)
        if not skip_create_weights_in_init:
            self.update_quant_config(self.quant_config)
        self.q_scaling = q_scaling
        # Host copy of the FP8 output scale, valid while the scale tensor and its version match.
        self._xqa_out_scale_src: Optional[torch.Tensor] = None
        self._xqa_out_scale_version = -1
        self._xqa_out_scale_host = 1.0

        self.is_mla_enable = mla_params is not None
        if self.is_mla_enable:
            self.kv_lora_rank = mla_params.kv_lora_rank
            self.qk_rope_head_dim = mla_params.qk_rope_head_dim
            self.qk_nope_head_dim = mla_params.qk_nope_head_dim
            self.v_head_dim = mla_params.v_head_dim

    def supports_variable_window(self, metadata: AttentionMetadata) -> bool:
        """Triton pads head dimensions to powers of two (dot requires at least 16).

        Grouped-query indexing requires an integral number of query heads per KV head.
        """
        return (self.flashinfer_backend in ("fa2", "fa3")
                and isinstance(metadata, FlashInferAttentionMetadata)
                and metadata.kv_cache_manager is not None
                and metadata.num_contexts > 0 and not self.has_fp8_kv_cache and
                not (metadata.num_generations > 0 and
                     metadata.uses_xqa_target_decode(self.flashinfer_backend))
                and not self.is_mla_enable and self.head_dim >= 16
                and self.num_heads > 0 and self.num_kv_heads > 0
                and self.num_heads % self.num_kv_heads == 0)

    def update_quant_config(self, new_quant_config: Optional[QuantConfig]):
        self.quant_config = new_quant_config
        self.has_fp8_kv_cache = False
        if self.quant_config:
            self.has_fp8_kv_cache = self.quant_config.layer_quant_mode.has_fp8_kv_cache(
            )

    def runs_without_host_plan(self,
                               metadata: FlashInferAttentionMetadata) -> bool:
        # The XQA shared-KV draft step reads its lengths and block tables on the device.
        return (metadata._is_shared_kv_draft_view
                and self.flashinfer_backend != "trtllm-gen")

    def _get_mla_caches(
        self,
        metadata: "FlashInferAttentionMetadata",
    ):
        """Derive per-instance MLA ckv/kpe cache views from the standard KV buffer.

        For MLA models the KV cache manager allocates a single buffer per layer
        with kv_factor=1 and head_dim = kv_lora_rank + qk_rope_head_dim.
        get_buffers() (NHD layout) returns a tensor with shape
        [num_pages, 1, page_size, 1, kv_lora_rank + qk_rope_head_dim].

        We squeeze out the singleton kv_factor and num_kv_heads dimensions
        to obtain [num_pages, page_size, kv_lora_rank + qk_rope_head_dim]
        and then create non-allocating views for ckv and kpe.

        Returns:
            (ckv_cache, kpe_cache) with shapes
            [num_pages, page_size, kv_lora_rank] and
            [num_pages, page_size, qk_rope_head_dim].
        """
        # NHD layout: [num_pages, kv_factor=1, page_size, num_kv_heads=1, head_dim]
        kv_buf = metadata.kv_cache_manager.get_buffers(self.layer_idx)
        # Mixed precision gives MLA layers a second page space (the staging
        # copy), so select this layer's page indices. Other MLA models keep
        # their existing single-page-space behavior.
        if metadata.mixed_precision_staging is not None:
            metadata.swap_paged_kv_indices_for_layer(self.layer_idx)
        # [num_pages, page_size, kv_lora_rank + qk_rope_head_dim]
        combined = kv_buf.squeeze(1).squeeze(2)
        if self.has_fp8_kv_cache:
            combined = combined.view(torch.float8_e4m3fn)
        ckv_cache = combined[..., :self.kv_lora_rank]
        kpe_cache = combined[..., self.kv_lora_rank:]
        return ckv_cache, kpe_cache

    def _mla_forward_context(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        metadata: FlashInferAttentionMetadata,
        output: torch.Tensor,
        latent_cache: torch.Tensor,
    ) -> None:
        """MLA context phase: append latent to MLA caches, run ragged prefill."""
        # 1. Append latent_cache to separate ckv/kpe paged caches.
        # latent_cache shape: [num_ctx_tokens, kv_lora_rank + qk_rope_head_dim]
        num_ctx_tokens = metadata.num_ctx_tokens
        append_ckv = latent_cache[:, :self.kv_lora_rank]
        append_kpe = latent_cache[:, self.kv_lora_rank:]

        kv_dtype = q.dtype
        if self.has_fp8_kv_cache:
            kv_dtype = torch.float8_e4m3fn
            append_ckv = append_ckv.to(kv_dtype)
            append_kpe = append_kpe.to(kv_dtype)

        ckv_cache, kpe_cache = self._get_mla_caches(metadata)

        ctx_batch_indices = metadata.batch_indices[:num_ctx_tokens]
        ctx_positions = metadata.positions[:num_ctx_tokens]

        flashinfer.page.append_paged_mla_kv_cache(
            append_ckv,
            append_kpe,
            ctx_batch_indices,
            ctx_positions,
            ckv_cache,
            kpe_cache,
            metadata.paged_kv_indices,
            metadata.paged_kv_indptr,
            metadata.paged_kv_last_page_len,
        )

        # 2. Run ragged prefill with expanded q, k, v
        num_contexts = metadata.num_contexts
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        q_ctx = q[:num_ctx_tokens].view(-1, self.num_heads, qk_head_dim)
        k_ctx = k[:num_ctx_tokens].view(-1, self.num_kv_heads, qk_head_dim)
        v_ctx = v[:num_ctx_tokens].view(-1, self.num_kv_heads, self.v_head_dim)

        sm_scale = None
        if self.q_scaling is not None:
            sm_scale = _softmax_scale(qk_head_dim, self.q_scaling)

        ragged_params = RaggedPlanParams(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=qk_head_dim,
            head_dim_vo=self.v_head_dim,
            q_dtype=q.dtype,
            kv_dtype=k.dtype,
            sm_scale=sm_scale,
        )

        qo_indptr = metadata.qo_indptr[:num_contexts + 1]
        kv_indptr = qo_indptr  # self-attention: same as qo

        wrapper = metadata.plan_ragged(qo_indptr, kv_indptr, ragged_params)

        out_view = output[:num_ctx_tokens].view(-1, self.num_heads,
                                                self.v_head_dim)
        wrapper.run(q_ctx, k_ctx, v_ctx, out=out_view)

    def _mla_forward_generation(
        self,
        q: torch.Tensor,
        metadata: FlashInferAttentionMetadata,
        output: torch.Tensor,
        latent_cache: Optional[torch.Tensor] = None,
    ) -> None:
        """MLA generation phase: append latent to MLA caches, then BatchMLAPagedAttentionWrapper decode."""
        kv_dtype = q.dtype
        if self.has_fp8_kv_cache:
            kv_dtype = torch.float8_e4m3fn
        ckv_cache, kpe_cache = self._get_mla_caches(metadata)

        assert latent_cache is not None, (
            "FlashInfer MLA generation requires latent_cache.")
        # Append latent_cache to the paged MLA KV cache first.
        # latent_cache shape: [num_tokens, kv_lora_rank + qk_rope_head_dim]
        # RoPE must already be applied to the k_pe portion before calling this.
        append_ckv = latent_cache[:, :self.kv_lora_rank]
        append_kpe = latent_cache[:, self.kv_lora_rank:]
        if self.has_fp8_kv_cache:
            append_ckv = append_ckv.to(kv_dtype)
            append_kpe = append_kpe.to(kv_dtype)
        num_ctx_tokens = metadata.num_ctx_tokens
        gen_batch_indices = metadata.batch_indices[num_ctx_tokens:]
        gen_positions = metadata.positions[num_ctx_tokens:]
        flashinfer.page.append_paged_mla_kv_cache(
            append_ckv,
            append_kpe,
            gen_batch_indices,
            gen_positions,
            ckv_cache,
            kpe_cache,
            metadata.paged_kv_indices,
            metadata.paged_kv_indptr,
            metadata.paged_kv_last_page_len,
        )

        # fused_q layout: [num_tokens, num_heads * (kv_lora_rank + qk_rope_head_dim)]
        # Split into q_nope (absorbed) and q_pe (rope)
        num_tokens = q.shape[0]
        q_3d = q.view(num_tokens, self.num_heads, self.head_dim)
        q_nope = q_3d[..., :self.kv_lora_rank]
        q_pe = q_3d[..., self.kv_lora_rank:]

        # sm_scale is based on qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        sm_scale = _softmax_scale(qk_head_dim, self.q_scaling)

        plan_params = MLAPlanParams(
            num_heads=self.num_heads,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            page_size=metadata.page_size,
            q_dtype=q.dtype,
            kv_dtype=kv_dtype,
            sm_scale=sm_scale,
        )

        wrapper = metadata.plan_mla_decode(plan_params)

        # output: [num_tokens, num_heads, kv_lora_rank]
        wrapper.run(q_nope,
                    q_pe,
                    ckv_cache,
                    kpe_cache,
                    out=output[:num_tokens].view(-1, self.num_heads,
                                                 self.kv_lora_rank))

    def _mla_forward_paged_context(
        self,
        q: torch.Tensor,
        metadata: FlashInferAttentionMetadata,
        output: torch.Tensor,
        latent_cache: torch.Tensor,
    ) -> None:
        """MLA context phase with paged KV: append latent and run paged MLA."""
        num_ctx_tokens = metadata.num_ctx_tokens
        kv_dtype = q.dtype
        if self.has_fp8_kv_cache:
            kv_dtype = torch.float8_e4m3fn

        ckv_cache, kpe_cache = self._get_mla_caches(metadata)

        append_ckv = latent_cache[:, :self.kv_lora_rank]
        append_kpe = latent_cache[:, self.kv_lora_rank:]
        if self.has_fp8_kv_cache:
            append_ckv = append_ckv.to(kv_dtype)
            append_kpe = append_kpe.to(kv_dtype)

        flashinfer.page.append_paged_mla_kv_cache(
            append_ckv,
            append_kpe,
            metadata.batch_indices[:num_ctx_tokens],
            metadata.positions[:num_ctx_tokens],
            ckv_cache,
            kpe_cache,
            metadata.paged_kv_indices,
            metadata.paged_kv_indptr,
            metadata.paged_kv_last_page_len,
        )

        num_tokens = q.shape[0]
        q_3d = q.view(num_tokens, self.num_heads, self.head_dim)
        q_nope = q_3d[..., :self.kv_lora_rank]
        q_pe = q_3d[..., self.kv_lora_rank:]

        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        sm_scale = _softmax_scale(qk_head_dim, self.q_scaling)

        plan_params = MLAPlanParams(
            num_heads=self.num_heads,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            page_size=metadata.page_size,
            q_dtype=q.dtype,
            kv_dtype=kv_dtype,
            sm_scale=sm_scale,
        )

        num_contexts = metadata.num_contexts
        wrapper = metadata.plan_mla_context(
            qo_indptr=metadata.qo_indptr[:num_contexts + 1],
            kv_indptr=metadata.paged_kv_indptr_prefill[:num_contexts + 1],
            kv_indices=metadata.paged_kv_indices[:metadata.num_context_blocks],
            kv_last_page_len=metadata.paged_kv_last_page_len[:num_contexts],
            plan_params=plan_params,
        )

        wrapper.run(q_nope,
                    q_pe,
                    ckv_cache,
                    kpe_cache,
                    out=output[:num_tokens].view(-1, self.num_heads,
                                                 self.kv_lora_rank))

    def forward_impl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        metadata: FlashInferAttentionMetadata,
        attention_mask_type: int,
        output: torch.Tensor,
        attention_mask_data: Optional[torch.Tensor] = None,
        attention_window_size: Optional[int] = None,
        latent_cache: Optional[torch.Tensor] = None,
        attention_input_type: AttentionInputType = AttentionInputType.mixed,
        xqa_out_scale: float = 1.0,
        softmax_stats_tensor: Optional[torch.Tensor] = None,
        variable_window_token_starts: Optional[torch.Tensor] = None,
        variable_window_token_ends: Optional[torch.Tensor] = None,
    ) -> None:
        has_variable_window = variable_window_token_starts is not None
        if has_variable_window != (variable_window_token_ends is not None):
            raise ValueError(
                "Variable-window starts and ends must be provided together")
        if has_variable_window:
            if not self.supports_variable_window(
                    metadata) or k is None or v is None:
                raise ValueError(
                    "Variable windows require fa2/fa3 paged GQA prefill without FP8 KV"
                )
            if attention_mask_data is not None:
                raise ValueError(
                    "Variable windows and dense masks are mutually exclusive")

        if (metadata._helix_runtime is not None and metadata.num_contexts == 0
                and attention_mask_data is not None):
            raise NotImplementedError(
                "FlashInfer HELIX generation does not support custom attention masks."
            )

        # MLA dispatch
        if self.is_mla_enable:
            if latent_cache is not None and k is not None and v is not None:
                # MLA context phase: ragged prefill + cache append
                self._mla_forward_context(q, k, v, metadata, output,
                                          latent_cache)
                return
            elif k is None and v is None:
                has_cached_context = (
                    attention_input_type == AttentionInputType.context_only
                    and metadata.enable_context_mla_with_cached_kv
                    and metadata.num_ctx_cached_tokens > 0)
                if has_cached_context:
                    # Context MLA with cached KV uses paged MLA.
                    assert latent_cache is not None, (
                        "FlashInfer MLA paged context requires latent_cache.")
                    self._mla_forward_paged_context(q, metadata, output,
                                                    latent_cache)
                elif attention_input_type == AttentionInputType.context_only:
                    raise ValueError("FlashInfer MLA context without cached KV "
                                     "requires key/value tensors.")
                else:
                    # MLA generation phase: paged decode + slice
                    self._mla_forward_generation(q, metadata, output,
                                                 latent_cache)
                return
            raise ValueError(
                "FlashInfer MLA received an unsupported input combination: "
                f"k is None={k is None}, v is None={v is None}, "
                f"latent_cache is None={latent_cache is None}.")

        is_helix_generation = (metadata._helix_runtime is not None
                               and metadata.num_contexts == 0)
        if softmax_stats_tensor is not None and not is_helix_generation:
            raise NotImplementedError(
                "FlashInfer returns softmax statistics only for HELIX generation."
            )

        # Query
        q = q.view(-1, self.num_heads, self.head_dim)

        if metadata.kv_cache_manager is None:
            assert k is not None and v is not None, (
                "FlashInfer without a KV cache manager requires key/value tensors."
            )
            if self.has_fp8_kv_cache:
                raise NotImplementedError(
                    "FP8 KV cache is not supported for FlashInfer without a "
                    "KV cache manager.")
            # NB: BatchPrefillWithRaggedKVCacheWrapper initialization assumes NHD layout
            assert q.shape[1:] == (self.num_heads, self.head_dim)
            assert k.shape == (q.size(0), self.num_kv_heads * self.head_dim)
            assert v.shape == (q.size(0), self.num_kv_heads * self.head_dim)
            k = k.view(-1, self.num_kv_heads, self.head_dim)
            v = v.view(-1, self.num_kv_heads, self.head_dim)
            with nvtx_range("metadata.plan"):
                plan_params = metadata.plan(
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    q_dtype=q.dtype,
                    kv_dtype=k.dtype,
                    q_scaling=self.q_scaling,
                    attention_window_size=attention_window_size,
                    attention_mask_type=attention_mask_type,
                    attention_mask_data=attention_mask_data,
                )
            wrapper = metadata.get_ragged_prefill_wrapper(plan_params)
            if isinstance(wrapper,
                          flashinfer.BatchPrefillWithPagedKVCacheWrapper):
                wrapper.run(
                    q,
                    (k.unsqueeze(1), v.unsqueeze(1)),
                    out=output.view(-1, self.num_heads, self.head_dim),
                )
            else:
                # cuDNN's ragged prefill kernel assumes contiguous NHD tensors.
                wrapper.run(
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    out=output.view(-1, self.num_heads, self.head_dim),
                )
            return

        # Key and Value
        kv_cache = metadata.kv_cache_manager.get_buffers(
            self.layer_idx, kv_layout=metadata.kv_layout)

        if (metadata._is_shared_kv_draft_view
                and self.flashinfer_backend != "trtllm-gen"):
            self._xqa_shared_kv_draft_decode(q, k, v, kv_cache, metadata,
                                             output, attention_mask_type,
                                             attention_mask_data,
                                             attention_window_size,
                                             xqa_out_scale)
            return

        num_contexts = metadata.num_contexts
        num_generations = metadata.num_generations
        num_ctx_tokens = metadata.num_ctx_tokens
        xqa_target_decode = (num_generations > 0
                             and metadata.uses_xqa_target_decode(
                                 self.flashinfer_backend))
        if (xqa_target_decode
                and attention_mask_type == int(AttentionMaskType.padding)):
            raise ValueError(
                "XQA target generation attention supports only causal masks.")

        # VSWA: swap in this layer's pool for the plan/run wrappers. XQA and the
        # KV append read the pool's own indices, so a decode-only XQA step skips it.
        if not (xqa_target_decode and num_contexts == 0):
            metadata.swap_paged_kv_indices_for_layer(self.layer_idx)

        if k is not None and v is not None:
            k = k.view(-1, self.num_kv_heads, self.head_dim)
            v = v.view(-1, self.num_kv_heads, self.head_dim)

            if self.has_fp8_kv_cache:
                assert kv_cache.dtype == torch.float8_e4m3fn, (
                    f"KV cache should have fp8 dtype, but get {kv_cache.dtype}")
                append_k = k.to(torch.float8_e4m3fn)
                append_v = v.to(torch.float8_e4m3fn)
            else:
                append_k = k
                append_v = v
            assert append_k.dtype == append_v.dtype == kv_cache.dtype, (
                f"KV cache dtype {kv_cache.dtype} does not match k/v dtype {append_k.dtype}/{append_v.dtype}"
            )

            if is_helix_generation:
                append_helix_kv_cache(
                    append_k, append_v, kv_cache, metadata.batch_indices,
                    metadata.positions,
                    metadata.get_paged_kv_indices_for_layer(self.layer_idx),
                    metadata.paged_kv_indptr, metadata.kv_layout)
            else:
                _append_paged_kv_cache(
                    append_key=append_k,
                    append_value=append_v,
                    batch_indices=metadata.batch_indices,
                    positions=metadata.positions,
                    paged_kv_cache=kv_cache,
                    kv_indices=metadata.get_paged_kv_indices_for_layer(
                        self.layer_idx),
                    kv_indptr=metadata.paged_kv_indptr,
                    kv_last_page_len=metadata.paged_kv_last_page_len,
                    kv_layout=metadata.kv_layout)

        if is_helix_generation:
            plan = metadata.plan(
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                q_dtype=q.dtype,
                kv_dtype=kv_cache.dtype,
                q_scaling=self.q_scaling,
                attention_window_size=attention_window_size,
                attention_mask_type=attention_mask_type,
                flashinfer_backend=self.flashinfer_backend,
            )
            wrappers = metadata._plan_params_to_wrappers[plan]
            compact_statistics = (softmax_stats_tensor is not None
                                  and softmax_stats_tensor.shape[-1] == 1)
            if not compact_statistics and wrappers.helix_lse is None:
                wrappers.helix_lse = torch.empty(
                    (metadata.max_num_requests, self.num_heads),
                    dtype=torch.float32,
                    device=q.device)
            lse = (softmax_stats_tensor[..., 0] if compact_statistics else
                   wrappers.helix_lse[:metadata.num_generations])
            wrapper = (wrappers.helix_window_wrapper
                       if attention_window_size is not None
                       and attention_window_size >= 0 else
                       wrappers.decode_wrapper)
            wrapper.run(q,
                        kv_cache,
                        out=output.view(-1, self.num_heads, self.head_dim),
                        lse=lse,
                        return_lse=True)
            if attention_window_size is not None and attention_window_size >= 0:
                empty = torch.isneginf(lse)
            else:
                empty = (metadata._helix_runtime[2, :metadata.num_generations]
                         == 0)[:, None].expand(-1, self.num_heads)
            output.view(-1, self.num_heads,
                        self.head_dim).masked_fill_(empty[..., None], 0)
            if softmax_stats_tensor is not None:
                if compact_statistics:
                    lse.masked_fill_(empty, float("-inf"))
                else:
                    softmax_stats_tensor[..., 0].copy_(
                        (lse * math.log(2)).masked_fill(empty, float("-inf")))
                    softmax_stats_tensor[..., 1].copy_(~empty)
            return

        # Triton prefill fallback: trtllm-gen cannot handle custom
        # (bidirectional) attention masks for head_dim>256 layers.  Use a
        # Triton prefill kernel for those layers during multimodal prefill,
        # while keeping FlashInfer for decode and all other cases.
        # Per-query variable windows also use Triton to avoid dense mask materialization.
        # KV-shared layers (k is None) keep the causal fallback below.
        use_triton_prefill = (has_variable_window
                              or (self.flashinfer_backend == "trtllm-gen"
                                  and attention_mask_data is not None
                                  and num_contexts > 0 and k is not None))
        assert not (use_triton_prefill and xqa_target_decode)

        # For trtllm-gen + FP8 KV cache: cast Q to FP8 so context cubins
        # (QkvE4m3OBfloat16) can be used.  trtllm-gen context cubins
        # require same Q/KV dtype; decode cubins support mixed dtypes, but we
        # still cast decode rows to FP8 here so decode keeps using the same
        # FP8-Q kernels it used before.  Guard on flashinfer_backend to avoid
        # affecting fa2/fa3 paths, and preserve compute-dtype Q for Triton
        # prefill (which expects compute-dtype Q/K/V and casts only cached FP8
        # prefix tiles).
        q_decode = None
        if (self.flashinfer_backend == "trtllm-gen" and self.has_fp8_kv_cache
                and q.dtype != kv_cache.dtype):
            if not use_triton_prefill:
                q = q.to(kv_cache.dtype)
            elif num_generations > 0:
                q_decode = q[num_ctx_tokens:].to(kv_cache.dtype)

        def prefill_forward(plan_params: PlanParams, out: torch.Tensor):
            wrapper = metadata.get_prefill_wrapper(plan_params)
            wrapper.run(q[:num_ctx_tokens],
                        kv_cache,
                        out=out.view(-1, self.num_heads, self.head_dim))

        if xqa_target_decode:
            if num_contexts > 0:
                prefill_forward(
                    metadata.plan(self.num_heads,
                                  self.num_kv_heads,
                                  self.head_dim,
                                  q_dtype=q.dtype,
                                  kv_dtype=kv_cache.dtype,
                                  q_scaling=self.q_scaling,
                                  attention_window_size=attention_window_size,
                                  attention_mask_type=attention_mask_type,
                                  attention_mask_data=attention_mask_data,
                                  flashinfer_backend=self.flashinfer_backend),
                    output[:num_ctx_tokens, :])
            self._xqa_target_decode(q, kv_cache, metadata, output,
                                    attention_window_size, xqa_out_scale)
            return

        def decode_forward(plan_params: PlanParams, out: torch.Tensor):
            wrapper = metadata.get_decode_wrapper(plan_params)
            wrapper.run(
                q_decode if q_decode is not None else q[num_ctx_tokens:],
                kv_cache,
                out=out.view(-1, self.num_heads, self.head_dim))

        if use_triton_prefill:
            from .triton_prefill import triton_prefill_with_custom_mask

            prefix_lens = metadata.cached_token_lens[:num_contexts].clone()

            # attention_window_size is already in flashinfer/triton convention
            # here (forward() subtracts 1 from the exclusive TRTLLM window).
            window_left = (attention_window_size
                           if attention_window_size is not None else -1)

            # Triton indexes cached K/V as HND. Transpose only its view;
            # FlashInfer append/decode retain the metadata's original layout.
            triton_kv_cache = (kv_cache.transpose(2, 3)
                               if metadata.kv_layout == "NHD" else kv_cache)

            triton_prefill_with_custom_mask(
                q=q[:num_ctx_tokens],
                k=k[:num_ctx_tokens],
                v=v[:num_ctx_tokens],
                output=output[:num_ctx_tokens].view(-1, self.num_heads,
                                                    self.head_dim),
                qo_indptr=metadata.qo_indptr[:num_contexts + 1],
                kv_cache=triton_kv_cache,
                prefix_lens=prefix_lens,
                page_table_indptr=metadata.
                paged_kv_indptr_prefill[:num_contexts + 1],
                page_table_indices=metadata.
                _paged_kv_indices[:metadata.num_context_blocks],
                page_size=metadata.page_size,
                custom_mask=attention_mask_data,
                variable_window_token_starts=variable_window_token_starts,
                variable_window_token_ends=variable_window_token_ends,
                max_len_extend=int(metadata.seq_lens[:num_contexts].max()),
                sm_scale=_softmax_scale(self.head_dim, self.q_scaling),
                window_left=window_left,
            )

            if num_generations > 0:
                # Custom masks and per-query bounds apply only to prefill.
                # Generation tokens use the layer's causal sliding window.
                decode_q_dtype = (q_decode.dtype
                                  if q_decode is not None else q.dtype)
                decode_plan_params = metadata.plan(
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    q_dtype=decode_q_dtype,
                    kv_dtype=kv_cache.dtype,
                    q_scaling=self.q_scaling,
                    attention_window_size=attention_window_size,
                    attention_mask_type=int(AttentionMaskType.causal),
                    attention_mask_data=None,
                    flashinfer_backend=self.flashinfer_backend)
                decode_forward(decode_plan_params, output[num_ctx_tokens:, :])

        else:
            # Existing FlashInfer path.  For KV-shared layers with trtllm-gen
            # + custom mask: fall back to causal (trtllm-gen has no Custom
            # cubin for head_dim>256).
            effective_mask_type = attention_mask_type
            effective_mask_data = attention_mask_data
            if (self.flashinfer_backend == "trtllm-gen"
                    and attention_mask_data is not None):
                logger.warning_once("Falling back to causal attention",
                                    key="trtllm_gen_unsupported_custom_mask")
                effective_mask_type = int(AttentionMaskType.causal)
                effective_mask_data = None

            plan_params = metadata.plan(
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                q_dtype=q.dtype,
                kv_dtype=kv_cache.dtype,
                q_scaling=self.q_scaling,
                attention_window_size=attention_window_size,
                attention_mask_type=effective_mask_type,
                attention_mask_data=effective_mask_data,
                flashinfer_backend=self.flashinfer_backend)

            if num_contexts == 0:
                decode_forward(plan_params, output)
            elif num_generations == 0:
                prefill_forward(plan_params, output)
            else:
                prefill_forward(plan_params, output[:num_ctx_tokens, :])
                decode_forward(plan_params, output[num_ctx_tokens:, :])

    def _xqa_target_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        metadata: FlashInferAttentionMetadata,
        output: torch.Tensor,
        attention_window_size: Optional[int],
        out_scale: float = 1.0,
    ) -> None:
        """Run the target's generation rows with XQA.

        XQA reads per-row KV lengths on the device and needs no plan(). Each query token is a
        q_len-1 row.
        """
        block_tables, row_kv_lens = metadata.get_xqa_target_inputs(
            self._kv_pool_id(metadata))
        start = metadata.num_ctx_tokens
        end = start + block_tables.size(0)
        out = output[start:end].view(-1, self.num_heads, self.head_dim)
        self._run_xqa(q[start:end],
                      kv_cache,
                      metadata,
                      block_tables,
                      row_kv_lens,
                      out,
                      attention_window_size,
                      out_scale=out_scale)

    def _xqa_shared_kv_draft_decode(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        kv_cache: torch.Tensor,
        metadata: FlashInferAttentionMetadata,
        output: torch.Tensor,
        attention_mask_type: int,
        attention_mask_data: Optional[torch.Tensor],
        attention_window_size: Optional[int],
        out_scale: float = 1.0,
    ) -> None:
        """Run a Q-only draft step over the target KV prefix with XQA.

        The shared-KV view keeps the accepted-prefix length of every sequence in
        ``_draft_kv_runtime_lens`` on the device. XQA reads it there, so the step needs no
        host plan and stays valid under CUDA graph replay.
        """
        if k is not None or v is not None:
            raise ValueError(
                "Shared-KV draft attention reads the target KV cache and "
                "takes no key/value inputs.")
        if (attention_mask_data is not None
                or attention_mask_type != int(AttentionMaskType.causal)):
            raise ValueError(
                "XQA shared-KV draft attention supports only causal masks.")
        if metadata.num_contexts != 0:
            raise RuntimeError("Shared-KV draft views have no context rows.")
        num_seqs = metadata.num_seqs
        self._run_xqa(q[:num_seqs],
                      kv_cache,
                      metadata,
                      metadata.get_xqa_draft_block_tables(
                          self._kv_pool_id(metadata)),
                      metadata._draft_kv_runtime_lens[:num_seqs],
                      output[:num_seqs].view(-1, self.num_heads, self.head_dim),
                      attention_window_size,
                      out_scale=out_scale)

    def _xqa_fp8_out_scale(
            self, out_scale: Optional[torch.Tensor],
            metadata: FlashInferAttentionMetadata) -> Optional[float]:
        """Host value of ``out_scale`` when this call writes FP8 output, else None.

        XQA writes FP8 output only over an FP8 KV cache, so it is used when every row of the
        call runs XQA (shared-KV draft steps and generation-only target steps) and o_proj takes
        per-tensor FP8 input.
        """
        if (out_scale is None or not self.has_fp8_kv_cache
                or not self.quant_config.layer_quant_mode.has_fp8_qdq()
                or self.is_mla_enable
                or self.flashinfer_backend == "trtllm-gen"):
            return None
        if not (metadata._is_shared_kv_draft_view or
                (metadata.num_contexts == 0 and metadata.num_generations > 0
                 and metadata.uses_xqa_target_decode(self.flashinfer_backend))):
            return None
        if (out_scale is not self._xqa_out_scale_src
                or out_scale._version != self._xqa_out_scale_version):
            # The scale is a static weight: read it once outside graph capture.
            if torch.cuda.is_current_stream_capturing():
                return None
            self._xqa_out_scale_host = float(out_scale.item())
            self._xqa_out_scale_src = out_scale
            self._xqa_out_scale_version = out_scale._version
        return self._xqa_out_scale_host

    def _kv_pool_id(self,
                    metadata: FlashInferAttentionMetadata) -> Optional[int]:
        """The VSWA KV pool of this layer (None without VSWA)."""
        layer_to_pool = metadata._vswa_layer_to_pool
        return (layer_to_pool.get(self.layer_idx)
                if layer_to_pool is not None else None)

    def _run_xqa(self,
                 q: torch.Tensor,
                 kv_cache: torch.Tensor,
                 metadata: FlashInferAttentionMetadata,
                 block_tables: torch.Tensor,
                 seq_lens: torch.Tensor,
                 out: torch.Tensor,
                 attention_window_size: Optional[int],
                 out_scale: float = 1.0) -> None:
        """Run XQA over paged KV with device-resident block tables and per-row KV lengths.

        ``out_scale`` multiplies the output; with an FP8 ``out``, XQA applies it before the cast.
        """
        q_scaling = self.q_scaling if self.q_scaling is not None else 1.0
        flashinfer.decode.xqa_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache,
            workspace_buffer=_get_xqa_workspace(q.device),
            block_tables=block_tables,
            seq_lens=seq_lens.view(torch.uint32),
            max_seq_len=block_tables.size(1) * metadata.page_size,
            bmm1_scale=1 / (math.sqrt(self.head_dim) * q_scaling),
            bmm2_scale=out_scale,
            window_left=(attention_window_size
                         if attention_window_size is not None else -1),
            out=out,
            kv_layout=metadata.kv_layout,
        )

    def forward(self,
                q: torch.Tensor,
                k: Optional[torch.Tensor],
                v: Optional[torch.Tensor],
                metadata: FlashInferAttentionMetadata,
                forward_args: Optional[AttentionForwardArgs] = None,
                **kwargs) -> torch.Tensor:
        forward_args = merge_attention_forward_args(forward_args, kwargs)
        if (not self.is_mla_enable and metadata._helix_runtime is not None
                and metadata.num_contexts == 0
                and forward_args.softmax_stats_tensor is not None):
            forward_args.softmax_stats_is_lse = True

        attention_mask_data = forward_args.attention_mask_data
        latent_cache = forward_args.latent_cache
        if forward_args.attention_mask == CustomAttentionMask.CUSTOM:
            assert attention_mask_data is not None, "attention_mask_data is required for custom attention mask."
            attention_mask_type = int(AttentionMaskType.custom_mask)
            attention_mask_data = attention_mask_data if attention_mask_data.ndim == 1 else attention_mask_data.flatten(
            )
        elif forward_args.attention_mask == PredefinedAttentionMask.CAUSAL:
            attention_mask_type = int(AttentionMaskType.causal)
            attention_mask_data = None
        elif forward_args.attention_mask == PredefinedAttentionMask.FULL:
            attention_mask_type = int(AttentionMaskType.padding)
            attention_mask_data = None
        else:
            raise ValueError("Unexpected attention mask type")

        output = forward_args.output
        xqa_out_scale = None
        if output is None:
            xqa_out_scale = self._xqa_fp8_out_scale(forward_args.out_scale,
                                                    metadata)
        if output is None:
            if xqa_out_scale is not None:
                # XQA quantizes the output for the FP8 o_proj, which then skips its own quantize.
                output = q.new_empty(q.shape, dtype=torch.float8_e4m3fn)
            elif self.is_mla_enable and latent_cache is not None and k is not None and v is not None:
                # MLA context: output has v_head_dim per head, not head_dim
                output = q.new_empty(
                    [q.shape[0], self.num_heads * self.v_head_dim])
            elif self.is_mla_enable and k is None and v is None:
                # MLA generation: output has kv_lora_rank per head
                output = q.new_empty(
                    [q.shape[0], self.num_heads * self.kv_lora_rank])
            elif q.dtype == torch.float8_e4m3fn:
                # Q may arrive pre-quantized to FP8 (fused model-side QKV
                # prep); the trtllm-gen FP8 cubins emit BF16
                # (QkvE4m3OBfloat16), so the output must not follow q's dtype.
                output = q.new_empty(q.shape, dtype=torch.bfloat16)
            else:
                output = torch.empty_like(q)

        # FlashInfer's sliding window attention is inclusive, while the attention window size defined
        # in TRTLLM is exclusive. Subtract 1 from the attention window size for consistent behavior.
        attention_window_size = forward_args.attention_window_size
        if attention_window_size is not None:
            attention_window_size = attention_window_size - 1

        try:
            self.forward_impl(
                q=q,
                k=k,
                v=v,
                metadata=metadata,
                attention_mask_type=attention_mask_type,
                attention_mask_data=attention_mask_data,
                attention_window_size=attention_window_size,
                output=output,
                latent_cache=latent_cache,
                attention_input_type=forward_args.attention_input_type,
                xqa_out_scale=(xqa_out_scale
                               if xqa_out_scale is not None else 1.0),
                softmax_stats_tensor=forward_args.softmax_stats,
                variable_window_token_starts=forward_args.
                variable_window_token_starts,
                variable_window_token_ends=forward_args.
                variable_window_token_ends,
            )
        except RuntimeError as exc:
            # Report the TRTLLM-convention (exclusive) window, not the
            # decremented FlashInfer one, so both backends log the same number.
            log_attention_failure_context(
                type(self).__name__, self.layer_idx, metadata,
                forward_args.attention_window_size, exc)
            raise
        return output
