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

"""TRT-LLM FMHA adapter for the vendored PrimTS kernels."""

from __future__ import annotations

import dataclasses
import math
import os
import weakref
from collections import OrderedDict
from collections.abc import Callable
from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING, Any, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import get_sm_version, torch_dtype_to_binding
from tensorrt_llm.bindings.internal import thop
from tensorrt_llm.functional import AttentionMaskType
from tensorrt_llm.logger import logger
from tensorrt_llm.math_utils import ceil_div, pad_up
from tensorrt_llm.quantization.mode import QuantMode

from .interface import FmhaPhase
from .phased import FmhaParams, PhasedFmha
from .prims_ts_mla_warmup import _MlaContextPlan, _MlaDecodePlan, _scale_profile
from .registry import fmha_lib
from .utils import get_kv_page_offset, get_multi_processor_count_for_device

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.prims_ts.context import (
        BatchPrefillPagedTSWrapper,
        BatchPrefillTSWrapper,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.decode import BatchDecodePagedTSWrapper
    from tensorrt_llm._torch.attention.backends.prims_ts.mla_decode import (
        BatchMLADecodePagedTSWrapper,
    )
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


_MIN_CUTLASS_COMPILER_VERSION = "13.3"
_WORKSPACE_ALIGNMENT = 32
# MLA context scratch views kept per layer. One chunked-prefill step uses a few
# (Q, K) shapes: full chunks, the tail chunk and the current chunk.
_MLA_CONTEXT_VIEW_CACHE_ENTRIES = 8
# `1` runs every MLA context call with the wrapper's request validation, which
# rejects a request that breaks the zero-offset causal promise. It synchronizes
# with the host on every call, so it is meant for tests.
_VALIDATE_MLA_CONTEXT_ENV = "TLLM_PRIMS_TS_VALIDATE_MLA_CONTEXT"


def _rebind_decode_plan(wrapper: BatchDecodePagedTSWrapper, root_bytes: torch.Tensor) -> bool:
    """Bind a standard decode plan's scratch views to the tail its batch reserves in ``root_bytes``.

    Workaround until PrimTS exposes a public rebind of a plan's workspace: the plan state keeps
    its static workspace layout and compiled kernels, so only the views change. This allocates
    nothing and launches no kernel. No scratch needs initializing: run_generation zeroes the
    split-KV counter before every launch that reads it, fixed-length queries use the plan's own
    offsets, and attention sinks are compiled out. Returns False, leaving the plan unchanged, when
    the scratch does not fit.
    """
    from tensorrt_llm._torch.attention.backends.prims_ts.common.workspace import (
        validate_workspace_buffer,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.decode.launch import (
        bind_decode_workspace,
    )

    state = wrapper.plan_state
    scratch_bytes = state.workspace_buffer.numel() * state.workspace_buffer.element_size()
    # The tail prepare_workspace reserves for this batch's scratch (_get_decode_workspace).
    offset = (root_bytes.numel() - scratch_bytes) // _WORKSPACE_ALIGNMENT * _WORKSPACE_ALIGNMENT
    if offset < 0:
        return False
    buffer = root_bytes[offset : offset + scratch_bytes]
    try:
        validate_workspace_buffer(
            buffer, device=state.device, required_bytes=state.workspace_layout.total_bytes
        )
    except ValueError:
        return False
    wrapper.plan_state = dataclasses.replace(
        state,
        workspace_buffer=buffer,
        workspace=bind_decode_workspace(buffer, state.workspace_layout),
    )
    return True


def _rebind_mla_decode_plan(
    wrapper: BatchMLADecodePagedTSWrapper, root_bytes: torch.Tensor
) -> bool:
    """Bind an MLA decode plan's scratch views to ``root_bytes``, like _rebind_decode_plan.

    MLA planning initializes no scratch either. Returns False, leaving the plan unchanged, when
    the scratch does not fit.
    """
    from tensorrt_llm._torch.attention.backends.prims_ts.common.workspace import (
        validate_workspace_buffer,
    )
    from tensorrt_llm._torch.attention.backends.prims_ts.variants.mla_decode.launch import (
        bind_mla_workspace,
    )

    state = wrapper.plan_state
    try:
        validate_workspace_buffer(
            root_bytes, device=state.device, required_bytes=state.workspace_layout.total_bytes
        )
    except ValueError:
        return False
    wrapper.plan_state = dataclasses.replace(
        state,
        workspace_buffer=root_bytes,
        workspace_views=bind_mla_workspace(root_bytes, state.workspace_layout),
    )
    return True


@cache
def _get_cached_workspace_size_functions() -> tuple[Callable[..., int], Callable[..., int]]:
    """Share scalar size caches across layers without eagerly importing PrimTS.

    Callers must pass an explicit device index and no tensor arguments.
    """
    from tensorrt_llm._torch.attention.backends.prims_ts import (
        get_prims_ts_batch_decode_max_workspace_size,
        get_prims_ts_batch_mla_decode_max_workspace_size,
    )

    return (
        cache(get_prims_ts_batch_decode_max_workspace_size),
        cache(get_prims_ts_batch_mla_decode_max_workspace_size),
    )


def _is_prepared_helix_mla_context(
    metadata: "TrtllmAttentionMetadata", forward_args: AttentionForwardArgs
) -> bool:
    """Whether the MLA caller already applied RoPE and appended owner-local KV."""
    return (
        forward_args.attention_input_type == AttentionInputType.context_only
        and metadata.helix_context_local_slots is not None
        and forward_args.latent_cache is None
    )


def _has_uniform_generation_query_lengths(
    metadata: "TrtllmAttentionMetadata", num_gen_tokens: int
) -> bool:
    """Check the fixed-query MLA caller contract using only host metadata."""
    num_generations = metadata.num_generations
    query_lens = metadata.seq_lens
    if (
        num_generations <= 0
        or num_gen_tokens <= 0
        or num_gen_tokens % num_generations
        or query_lens is None
        or query_lens.device.type != "cpu"
        or query_lens.ndim != 1
        or query_lens.numel() < metadata.num_contexts + num_generations
    ):
        return False
    # Original prompt lengths do not describe this step's verification rows.
    query_lens = query_lens[metadata.num_contexts : metadata.num_contexts + num_generations]
    return bool((query_lens == num_gen_tokens // num_generations).all())


def _mla_context_has_q_offset(meta: "TrtllmAttentionMetadata", batch_size: int) -> bool:
    """Return False only when the host lengths show Sq == Sk for each of the first
    ``batch_size`` requests of an MLA context call.

    The host copies must equal the device lengths the kernel reads
    (``seq_lens_cuda`` behind ``mla_prepare_ctx_cu_seqlens``, and
    ``kv_lens_cuda_runtime``). Runs are validated only under
    ``TLLM_PRIMS_TS_VALIDATE_MLA_CONTEXT=1``. Missing or device-resident lengths
    keep the offset schedule.
    """
    q_lens, kv_lens = meta.seq_lens, meta.kv_lens_runtime
    if q_lens is None or kv_lens is None or q_lens.is_cuda or kv_lens.is_cuda:
        return True
    return bool((q_lens[:batch_size] != kv_lens[:batch_size]).any())


def _mla_context_capacities(
    query_length: int,
    kv_length: int,
    *,
    head_dim: int,
    head_dim_vo: int | None,
    qk_dtype: torch.dtype,
    pv_dtype: torch.dtype,
    output_dtype: torch.dtype,
    packed: bool,
    uniform_packed_lengths: bool,
    mask_type: str,
    window_left: int,
) -> tuple[int, int]:
    """Bucket expanded MLA capacities without changing its live packed lengths."""
    query_capacity = 1 << (max(query_length, 1) - 1).bit_length()
    kv_capacity = 1 << (max(kv_length, 1) - 1).bit_length()
    if (
        (head_dim, head_dim_vo) == (192, 128)
        and packed
        and not uniform_packed_lengths
        and mask_type in ("causal", "dense")
        and window_left == -1
        and qk_dtype == pv_dtype
        and qk_dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
        and output_dtype in (torch.float16, torch.bfloat16)
    ):
        # This query-paired kernel has two M128 peers and N128 KV tiles.
        # Raising sub-tile capacities preserves the work domain; indptrs
        # continue to supply the actual ragged lengths and causal offsets.
        query_capacity = max(query_capacity, 256)
        kv_capacity = max(kv_capacity, 128)
    return query_capacity, kv_capacity


def get_paged_kv_storage_unsupported_reason(
    attn: "TrtllmAttention",
    metadata: "TrtllmAttentionMetadata",
) -> Optional[str]:
    """Return why the TRT-LLM paged KV storage cannot feed a fixed page-table kernel."""
    if metadata.kv_cache_manager is None:
        return "a KV cache manager is required."
    if metadata.kv_cache_block_offsets is None:
        return "paged KV-cache block offsets are required."
    if metadata.host_kv_cache_pool_pointers is None:
        return "KV-cache pool pointers are required."
    pool_mapping = metadata.host_kv_cache_pool_mapping
    if pool_mapping is None:
        return "KV-cache pool mapping is required."
    if metadata.kv_layout != "HND":
        return "only HND KV-cache layout is supported."
    manager = metadata.kv_cache_manager
    if isinstance(manager, KVCacheManagerV2):
        if manager.enable_swa_scratch_reuse:
            return "KVCacheManagerV2 SWA scratch reuse is not supported."
    elif isinstance(manager, KVCacheManager):
        if manager.num_pools != 1:
            return "KVCacheManagerV1 with multiple memory pools is not supported."
        local_layer_idx = attn.local_layer_idx
        if (
            pool_mapping.ndim != 2
            or pool_mapping.shape[1] < 2
            or local_layer_idx is None
            or not 0 <= local_layer_idx < pool_mapping.shape[0]
        ):
            return "KVCacheManagerV1 has an invalid layer-to-pool mapping."
        pool_index = int(pool_mapping[local_layer_idx, 0])
        layer_idx_in_pool = int(pool_mapping[local_layer_idx, 1])
        if pool_index != 0 or not 0 <= layer_idx_in_pool < manager.num_local_layers:
            return "KVCacheManagerV1 has an invalid layer-to-pool mapping."
    else:
        return f"unsupported KV cache manager {type(manager).__name__}."
    return None


def get_paged_kv_policy_unsupported_reason(
    attn: "TrtllmAttention",
    metadata: "TrtllmAttentionMetadata",
    *,
    allow_fp8_kv_cache: bool = False,
    allow_linear_mla: bool = False,
) -> Optional[str]:
    """Return why the request's decoding policy is outside the fixed page-table envelope."""
    if metadata.beam_width != 1:
        return "beam search is not supported."
    if metadata.is_spec_dec_tree or metadata.is_spec_dec_dynamic_tree:
        return "tree speculative decoding is not supported."
    if not allow_linear_mla and (metadata.is_spec_decoding_enabled or metadata.use_spec_decoding):
        return "speculative decoding is not supported by the initial adapter."
    position_embedding_type = int(attn.position_embedding_type)
    if position_embedding_type in (4, 5, 6, 7, 10):
        return f"position embedding type {position_embedding_type} is not supported."
    try:
        quant_mode = QuantMode(attn.quant_mode)
    except (TypeError, ValueError):
        return "invalid KV-cache quantization mode."
    is_supported_fp8 = (
        (attn.is_mla_enable or allow_fp8_kv_cache)
        and quant_mode.has_fp8_kv_cache()
        and not quant_mode.has_int8_kv_cache()
        and not quant_mode.has_fp4_kv_cache()
    )
    if quant_mode.has_kv_cache_quant() and not is_supported_fp8:
        if allow_fp8_kv_cache:
            return "only FP8 E4M3 KV-cache quantization is supported."
        return "quantized KV cache is supported only for FP8 MLA."
    return None


def get_attention_feature_unsupported_reason(
    metadata: "TrtllmAttentionMetadata",
    forward_args: "AttentionForwardArgs",
    *,
    allow_helix: bool = False,
) -> Optional[str]:
    """Return which optional attention feature the fused-kernel adapters do not implement."""
    if metadata.helix_position_offsets is not None and not allow_helix:
        return "Helix parallelism is not supported."
    if forward_args.relative_attention_bias is not None:
        return "relative attention bias is not supported."
    if forward_args.attention_sinks is not None:
        return "attention sinks are not supported."
    if forward_args.attention_mask_data is not None:
        return "custom attention masks are not supported."
    if forward_args.enable_dsv4_epilogue_fusion:
        return "DSv4 epilogue fusion is not supported."
    return None


@fmha_lib("prims_ts")
class PrimsTSFmha(PhasedFmha):
    """Task-scheduled standard/MLA context and decode FMHA library.

    Standard FP8 KV cache uses fused preprocessing to quantize Q with the
    shared Q/K/V scale. Kernels consume FP8 Q/K/V and write the model's FP16
    or BF16 output directly, using preprocessing-produced device scales.
    """

    supports_per_tensor_fp8 = True
    supports_vc_attention = True
    CONTIGUOUS_CONTEXT_WORKSPACE_CACHE_KEY = "prims_ts.contiguous_context_workspace"

    SUPPORTED_SMS = frozenset({100, 103, 107})
    SUPPORTED_MLA_SMS = frozenset({100, 103, 107})
    SUPPORTED_PAGE_SIZES = {16, 32, 64, 128}
    SUPPORTED_CONTEXT_HEAD_DIMS = {128, 256}
    SUPPORTED_MLA_CONTEXT_HEAD_DIMS = {(128, 128), (192, 128), (256, 256)}
    SUPPORTED_DECODE_HEAD_DIMS = {64, 128, 256}
    SUPPORTED_DTYPES = {torch.float16, torch.bfloat16}
    MAX_DECODE_GQA_RATIO = 32

    def __init__(self, attn: "TrtllmAttention") -> None:
        super().__init__(attn)
        # Library selection is fixed when the attention instance is created.
        self._explicitly_enabled = any(
            entry.strip().removeprefix("+").strip() == "prims_ts"
            for entry in os.environ.get("TLLM_FMHA_LIBS", "").split(",")
        )
        # Cache each manager/pool's K-to-V page displacement without retaining
        # the manager itself.
        self._kv_page_offset_cache: dict[tuple[int, int], int] = {}
        self._multi_processor_count: Optional[int] = None
        # Standard-attention decode admits only single-token generation.
        self._context_wrappers: dict[int, "BatchPrefillPagedTSWrapper"] = {}
        # Cache-free context plans, keyed by (batch, seq_len, q/v/out dtype, mask).
        self._contiguous_context_wrappers: dict[tuple[Any, ...], "BatchPrefillTSWrapper"] = {}
        # VC-Attention-QK16 K/V preparation with its token permutation, one per layer.
        self._decode_wrappers: dict[int, "BatchDecodePagedTSWrapper"] = {}
        self._mla_decode_wrappers: dict[tuple[int, int], "BatchMLADecodePagedTSWrapper"] = {}
        self._mla_decode_plan_capacity: int | None = None
        self._mla_context_wrappers: dict[
            tuple[int, int, int, str, bool, bool], "BatchPrefillTSWrapper"
        ] = {}
        self._mla_context_plan_profiles: set[_MlaContextPlan] = set()
        # Leading zero of a single-request MLA context KV indptr, per device.
        self._kv_indptr_zero: dict[torch.device, torch.Tensor] = {}
        # MLA context scratch views of the current workspace (`_mla_context_buffer_base`),
        # keyed by (Q shape, K shape, batch size, quant mode), least recently used first.
        self._mla_context_buffer_views: OrderedDict[
            tuple[tuple[int, ...], tuple[int, ...], int, int], dict[str, torch.Tensor]
        ] = OrderedDict()
        self._mla_context_buffer_base: tuple[int, int] | None = None
        self._mla_decode_plan_profiles: set[_MlaDecodePlan] = set()
        # Dense MLA's quantization scales are fixed for this layer/model. PrimTS
        # takes host scalars, so read them once during eager warmup, not capture.
        self._mla_fp8_scales: tuple[float, float] | None = None
        # Decode plans retain views into the shared workspace, which
        # _update_workspace_allocation keeps on its current allocation: the
        # allocation they are bound to and the tensor it belongs to.
        self._workspace_allocation: Optional[tuple[object, ...]] = None
        self._workspace_ref: Optional[weakref.ref[torch.Tensor]] = None
        # Byte range reserved for PrimTS decode scratch within the caller-owned
        # shared FMHA workspace.
        self._decode_workspace_offset_bytes: Optional[int] = None
        self._decode_workspace_required_bytes = 0

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        sm = get_sm_version()
        if sm not in cls.SUPPORTED_SMS:
            logger.debug(
                f"PrimTS FMHA is unavailable: requires SM100, SM103, or SM107, got SM{sm}."
            )
            return False
        if attn.is_mla_enable and sm not in cls.SUPPORTED_MLA_SMS:
            logger.debug(f"PrimTS MLA FMHA is unavailable on SM{sm}.")
            return False
        try:
            cutlass = import_module("cutlass")
            compiler_version_supported = cutlass.target_version(
                min_version=_MIN_CUTLASS_COMPILER_VERSION
            )
        except Exception as error:  # noqa: BLE001 - availability probes must fail closed
            logger.debug(
                "PrimTS FMHA is unavailable: could not query the active CUTLASS compiler "
                f"version: {error}"
            )
            return False
        if not compiler_version_supported:
            logger.debug(
                "PrimTS FMHA is unavailable: the active CUTLASS compiler must target "
                f"CUDA>={_MIN_CUTLASS_COMPILER_VERSION}."
            )
            return False
        try:
            import_module("cutlass.experimental.task_scheduling")
        except ImportError:
            logger.debug("PrimTS FMHA is unavailable: CUTLASS task scheduling is missing.")
            return False
        missing_ops = cls._missing_fused_nanobind_ops()
        if missing_ops:
            logger.debug(f"PrimTS FMHA is unavailable: missing nanobind ops {missing_ops}.")
            return False
        return True

    @staticmethod
    def _missing_fused_nanobind_ops() -> list[str]:
        required_ops = (
            "get_trtllm_gen_context_workspace_layout",
            "get_trtllm_gen_generation_workspace_layout",
            "trtllm_gen_context_preprocess",
            "trtllm_gen_context_postprocess",
            "trtllm_gen_generation_preprocess",
            "build_trtllm_gen_kv_cache_metadata",
        )
        return [name for name in required_ops if not hasattr(thop, name)]

    def _is_supported(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> bool:
        favorable, reason = self._is_perf_favorable(forward_args)
        if not favorable:
            logger.debug(f"PrimTS FMHA is not performance-favorable: {reason}")
            return False
        supported, reason = self._is_supported_with_reason(
            q,
            k,
            v,
            self.attn,
            metadata,
            forward_args,
            phase=phase,
        )
        if not supported:
            logger.debug(f"PrimTS FMHA does not support request: {reason}")
        return supported

    def _is_perf_favorable(self, forward_args: AttentionForwardArgs) -> tuple[bool, str]:
        """Honor explicit selection; otherwise use the measured MLA generation path."""
        if self._explicitly_enabled:
            return True, ""
        if not self.attn.is_mla_enable:
            return False, "standard attention is not enabled by the performance policy."
        if forward_args.attention_input_type != AttentionInputType.generation_only:
            return False, "only MLA generation is enabled by the performance policy."
        # On SM100 and SM103, MLA generation is opt-in (TLLM_FMHA_LIBS=+prims_ts):
        # its decode kernels compile at startup for every new configuration,
        # which costs minutes on a cold cache (TRTLLM-18200).
        if get_sm_version() != 107:
            return (
                False,
                "MLA generation is enabled by the performance policy only on SM107; "
                "set TLLM_FMHA_LIBS=+prims_ts to select it on SM100/SM103.",
            )
        return True, ""

    def _is_supported_with_reason(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        attn: "TrtllmAttention",
        meta: "TrtllmAttentionMetadata",
        fwd: AttentionForwardArgs,
        *,
        phase: Optional[FmhaPhase] = None,
    ) -> tuple[bool, str]:
        """Return a conservative, side-effect-free whole-request support decision."""
        sparse_runtime_params = fwd.sparse_runtime_params
        # PrimTS prepares workspace for every active request phase before
        # dispatch. Accept the phased dispatcher keyword, but do not narrow
        # support until that preparation is phase-aware too.
        del phase
        if q.device.type != "cuda":
            return False, "CUDA tensors are required."
        if not q.is_contiguous():
            return False, "the attention input must be contiguous."
        if meta.kv_cache_manager is None:
            if k is None or v is None or fwd.is_fused_qkv:
                return False, "cache-free attention takes separate Q, K and V."
        elif not attn.is_mla_enable and (k is not None or v is not None or not fwd.is_fused_qkv):
            return False, "only fused QKV input is supported."
        elif getattr(fwd, "vc_attention", False):
            return False, "VC-Attention runs on cache-free context attention only."
        if meta.is_cross:
            return False, "cross attention is not supported."
        output = fwd.output
        if output is None:
            return False, "an output tensor is required."
        if output.device != q.device or not output.is_contiguous():
            return False, "output must be a contiguous tensor on the query device."
        if fwd.output_sf is not None or fwd.out_scale is not None:
            return False, "quantized attention output is not supported."

        if attn.sparse_params is not None:
            return False, "sparse attention is not supported."
        if (
            sparse_runtime_params.sparse_kv_indices is not None
            or sparse_runtime_params.sparse_attn_indices is not None
        ):
            return False, "sparse attention metadata is not supported."
        if meta.num_sparse_topk > 0:
            return False, "sparse attention metadata is not supported."
        is_mla = attn.is_mla_enable
        is_mla_generation = (
            is_mla and fwd.attention_input_type == AttentionInputType.generation_only
        )
        feature_reason = get_attention_feature_unsupported_reason(
            meta,
            fwd,
            allow_helix=is_mla_generation or (is_mla and _is_prepared_helix_mla_context(meta, fwd)),
        )
        if feature_reason is not None:
            return False, feature_reason
        if fwd.sage_attn_qk_dtype is not None:
            return False, "SageAttention is not supported."
        if meta.kv_cache_manager is None:
            return self._is_supported_without_kv_cache(q, k, v, attn, meta, fwd)
        storage_reason = get_paged_kv_storage_unsupported_reason(attn, meta)
        if storage_reason is not None:
            return False, storage_reason

        try:
            mask_type = AttentionMaskType(fwd.mask_type)
        except (AttributeError, TypeError, ValueError):
            return False, "the attention mask is not causal or dense."
        if mask_type not in (AttentionMaskType.causal, AttentionMaskType.padding):
            return False, f"attention mask type {mask_type} is not supported."
        policy_reason = get_paged_kv_policy_unsupported_reason(
            attn,
            meta,
            allow_fp8_kv_cache=True,
            allow_linear_mla=is_mla
            and fwd.attention_input_type
            in (AttentionInputType.context_only, AttentionInputType.generation_only),
        )
        if policy_reason is not None:
            return False, policy_reason
        is_fp8_kv = QuantMode(attn.quant_mode).has_fp8_kv_cache()
        is_fp8_mla = is_mla and is_fp8_kv

        input_type = fwd.attention_input_type
        if input_type not in (
            AttentionInputType.context_only,
            AttentionInputType.generation_only,
            AttentionInputType.mixed,
        ):
            return False, f"invalid attention input type {input_type}."
        num_contexts = int(meta.num_contexts)
        num_generations = int(meta.num_generations)
        has_context = num_contexts > 0 and input_type != AttentionInputType.generation_only
        has_generation = num_generations > 0 and input_type != AttentionInputType.context_only
        if not has_context and not has_generation:
            return False, "the request contains no active attention phase."
        if has_context and (attn.attention_chunk_size or 0) != 0:
            return False, "chunked context attention is not supported."

        tokens_per_block = meta.tokens_per_block
        if tokens_per_block not in self.SUPPORTED_PAGE_SIZES:
            return False, (
                f"page size {tokens_per_block} is unsupported; "
                f"supported sizes are {sorted(self.SUPPORTED_PAGE_SIZES)}."
            )
        if attn.num_heads <= 0 or attn.num_kv_heads <= 0:
            return False, "query and KV head counts must be positive."
        if is_mla and has_generation:
            if attn.num_kv_heads != 1:
                return False, "MLA decode requires one logical KV head."
            if attn.num_heads > 128:
                return False, "MLA decode supports at most 128 local query heads."
        elif not is_mla:
            if attn.num_heads % attn.num_kv_heads != 0:
                return False, "the query head count must be divisible by the KV head count."
            if has_generation and attn.num_heads // attn.num_kv_heads > self.MAX_DECODE_GQA_RATIO:
                return False, f"decode GQA ratio exceeds {self.MAX_DECODE_GQA_RATIO}."

        if q.dtype not in self.SUPPORTED_DTYPES:
            return False, f"query dtype {q.dtype} is unsupported."
        cache_dtype = meta.kv_cache_manager.dtype
        expected_dtype = torch.float8_e4m3fn if is_fp8_kv else q.dtype
        if cache_dtype != torch_dtype_to_binding(expected_dtype):
            if is_fp8_kv:
                return False, "FP8 attention requires an FP8 E4M3 KV cache."
            return False, f"query and KV-cache dtypes must match, got {q.dtype} and {cache_dtype}."
        if is_fp8_mla and getattr(meta.kv_cache_manager, "mla_kv_cache_residual_dim", 0):
            return False, "FP8 MLA requires a full FP8 KV cache without a high-precision residual."
        if output.dtype != q.dtype:
            return False, f"output dtype must match query dtype, got {output.dtype} and {q.dtype}."

        if q.ndim != 2:
            return False, f"fused attention input must be rank 2, got rank {q.ndim}."
        if is_mla and has_context:
            if input_type != AttentionInputType.context_only:
                return False, "MLA context must be dispatched separately from generation."
            if (attn.head_dim, attn.v_head_dim) not in self.SUPPORTED_MLA_CONTEXT_HEAD_DIMS:
                return False, "MLA context supports QK/V=(128,128), (192,128) or (256,256)."
            if attn.kv_lora_rank != 512 or attn.qk_rope_head_dim != 64:
                return (
                    False,
                    "native MLA context cache preparation requires latent=512 and RoPE=64.",
                )
            if attn.qk_nope_head_dim != attn.head_dim - attn.qk_rope_head_dim:
                return (
                    False,
                    "MLA context QK dimension must equal its non-RoPE plus RoPE dimensions.",
                )
            if attn.num_kv_heads != attn.num_heads:
                return False, "MLA context requires expanded K/V for every query head."
            if k is None or v is None or fwd.is_fused_qkv:
                return False, "MLA context requires separate Q/K/V."
            if q.shape[1] != attn.num_heads * attn.head_dim:
                return False, "MLA context query has an incompatible extent."
            if (
                k.ndim != 2
                or k.shape[1] != attn.num_heads * attn.head_dim
                or v.ndim != 2
                or v.shape != (k.shape[0], attn.num_heads * attn.v_head_dim)
            ):
                return False, "MLA context K/V have incompatible extents."
            if (
                k.device != q.device
                or v.device != q.device
                or k.dtype != q.dtype
                or v.dtype != q.dtype
                or not k.is_contiguous()
            ):
                return False, "MLA context requires contiguous K and matching Q/K/V dtype/device."
            if v.stride(1) != 1 or v.stride(0) < attn.num_heads * attn.v_head_dim:
                return False, "MLA context requires nonoverlapping V rows with unit feature stride."
            if v.stride(0) * v.element_size() % 16:
                return False, "MLA context requires a 16-byte-aligned V token stride."
            if output.numel() != q.shape[0] * attn.num_heads * attn.v_head_dim:
                return False, "MLA context output has an incompatible extent."
        elif is_mla:
            if has_context or input_type != AttentionInputType.generation_only:
                return False, "MLA is supported only for generation-only requests."
            # The latent and RoPE components form one query, not fused QKV.
            # PhasedFmha routes this through query_input with is_fused_qkv=False.
            if k is not None or v is not None or fwd.is_fused_qkv:
                return False, "MLA decode requires query-only input and no separate K/V."
            if q.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
                return False, "MLA decode requires BF16 query input and output."
            if attn.kv_lora_rank != 512 or attn.qk_rope_head_dim != 64:
                return False, (
                    "MLA decode requires kv_lora_rank=512 and qk_rope_head_dim=64, got "
                    f"{attn.kv_lora_rank} and {attn.qk_rope_head_dim}."
                )
            if attn.head_dim != attn.kv_lora_rank + attn.qk_rope_head_dim:
                return False, "MLA head dimension must equal the latent plus RoPE dimensions."
            if attn.qk_nope_head_dim is None or attn.qk_nope_head_dim <= 0:
                return False, "MLA decode requires a positive qk_nope_head_dim."
            expected_width = attn.num_heads * (attn.kv_lora_rank + attn.qk_rope_head_dim)
            if q.shape[1] != expected_width:
                return False, f"MLA query width must be {expected_width}, got {q.shape[1]}."
            if output.numel() != q.shape[0] * attn.num_heads * attn.kv_lora_rank:
                return False, "MLA output has an incompatible extent."
            if is_fp8_mla:
                error = self._mla_fp8_input_error(q, fwd)
                if error is not None:
                    return False, error
        else:
            if is_fp8_kv:
                for name, scale in (
                    ("kv_scale_orig_quant", fwd.kv_scale_orig_quant),
                    ("kv_scale_quant_orig", fwd.kv_scale_quant_orig),
                ):
                    if (
                        scale is None
                        or scale.dtype != torch.float32
                        or scale.device != q.device
                        or not scale.is_contiguous()
                        or scale.numel() != 1
                    ):
                        return (
                            False,
                            f"FP8 attention requires scalar float32 {name} on the query device.",
                        )
            expected_width = (attn.num_heads + 2 * attn.num_kv_heads) * attn.head_dim
            if q.shape[1] != expected_width:
                return False, f"fused QKV width must be {expected_width}, got {q.shape[1]}."
            if output.numel() != q.shape[0] * attn.num_heads * attn.head_dim:
                return False, "attention output has an incompatible extent."
            if has_context and attn.head_dim not in self.SUPPORTED_CONTEXT_HEAD_DIMS:
                return False, f"context head dimension {attn.head_dim} is unsupported."
            if has_generation and attn.head_dim not in self.SUPPORTED_DECODE_HEAD_DIMS:
                return False, f"decode head dimension {attn.head_dim} is unsupported."

        num_ctx_tokens = int(meta.num_ctx_tokens)
        num_gen_tokens = (
            q.shape[0]
            if input_type == AttentionInputType.generation_only
            else q.shape[0] - num_ctx_tokens
        )
        if has_generation and (
            num_gen_tokens <= 0 or num_generations <= 0 or num_gen_tokens % num_generations != 0
        ):
            return False, "generation tokens must be uniformly divisible across requests."
        if has_generation and not is_mla and num_gen_tokens != num_generations:
            return False, "only single-token generation is supported by the initial adapter."
        is_helix = meta.helix_position_offsets is not None
        if is_mla_generation:
            seq_len_q = num_gen_tokens // num_generations
            if seq_len_q > 1:
                if mask_type != AttentionMaskType.causal:
                    return False, "MLA multi-token generation requires a causal mask."
                # Selection-cache hits rely on the caller preserving fixed-width Q.
                if not _has_uniform_generation_query_lengths(meta, num_gen_tokens):
                    raise ValueError(
                        "The fixed-query PrimTS MLA generation adapter requires uniform "
                        "per-request query lengths."
                    )
            stats = fwd.softmax_stats_tensor
            if is_helix and stats is None:
                return False, "Helix MLA generation requires softmax statistics."
            if stats is not None and (
                stats.dtype != torch.float32
                or stats.device != q.device
                or not stats.is_contiguous()
                or stats.shape != (num_gen_tokens, attn.num_heads, 2)
            ):
                return False, "MLA softmax statistics must be contiguous FP32 [tokens, heads, 2]."
            if is_helix:
                if mask_type != AttentionMaskType.causal:
                    return False, "Helix MLA generation requires a causal mask."
                lengths = meta.helix_global_kv_lens
                if (
                    lengths is None
                    or lengths.dtype != torch.int32
                    or lengths.device != q.device
                    or lengths.ndim != 1
                    or not lengths.is_contiguous()
                    or lengths.numel() < num_generations
                ):
                    return False, "Helix MLA requires contiguous int32 global KV lengths."
                if seq_len_q != 1 and not meta._helix_spec_tokens_valid:
                    return (
                        False,
                        "Helix MLA multi-token generation requires prepared global lengths.",
                    )

        host_kv_lens = meta.kv_lens_runtime
        if host_kv_lens is None or host_kv_lens.numel() < num_contexts + num_generations:
            return False, "host KV lengths are required for safe policy selection."
        # Metadata retains both phases even when MLA dispatches them separately.
        if input_type == AttentionInputType.context_only:
            active_kv_lens = host_kv_lens[:num_contexts]
        elif input_type == AttentionInputType.generation_only:
            active_kv_lens = host_kv_lens[num_contexts : num_contexts + num_generations]
        else:
            active_kv_lens = host_kv_lens[: num_contexts + num_generations]
        allows_empty_chunk = (
            is_mla
            and has_context
            and mask_type == AttentionMaskType.padding
            and fwd.softmax_stats_tensor is not None
        )
        min_kv_length = 0 if allows_empty_chunk or (is_mla_generation and is_helix) else 1
        if active_kv_lens.numel() == 0 or int(active_kv_lens.min()) < min_kv_length:
            return False, "every active request must contain at least one KV token."
        max_kv_length = int(active_kv_lens.max())
        max_seq_len = int(meta.max_seq_len)
        if max_kv_length > max_seq_len:
            return False, "an active KV length exceeds the configured maximum sequence length."
        attention_window_size = fwd.attention_window_size
        if not isinstance(attention_window_size, int) or attention_window_size <= 0:
            return False, "attention_window_size must be a positive integer."
        if attention_window_size < max_seq_len:
            return False, (
                "sliding-window attention uses cyclic TRT-LLM page tables, which are not "
                "compatible with the PrimTS fixed row-strided page-table ABI."
            )

        if (
            not is_mla
            and get_kv_page_offset(
                attn,
                meta,
                0,
                cache=self._kv_page_offset_cache,
            )
            is None
        ):
            return False, "the K-to-V page displacement could not be resolved."
        return True, ""

    def _is_supported_without_kv_cache(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn: "TrtllmAttention",
        meta: "TrtllmAttentionMetadata",
        fwd: AttentionForwardArgs,
    ) -> tuple[bool, str]:
        """Support decision for separate-QKV context attention without a KV cache."""
        if attn.is_mla_enable:
            return False, "cache-free attention does not support MLA."
        if fwd.attention_input_type == AttentionInputType.generation_only or int(
            meta.num_generations
        ):
            return False, "cache-free attention serves the context phase only."
        num_contexts = int(meta.num_contexts)
        if num_contexts <= 0:
            return False, "the request contains no active context requests."
        if (attn.attention_chunk_size or 0) != 0:
            return False, "chunked context attention is not supported."
        try:
            mask_type = AttentionMaskType(fwd.mask_type)
        except (AttributeError, TypeError, ValueError):
            return False, "the attention mask is not causal or dense."
        if mask_type not in (AttentionMaskType.causal, AttentionMaskType.padding):
            return False, f"attention mask type {mask_type} is not supported."
        if attn.num_heads <= 0 or attn.num_kv_heads <= 0 or attn.num_heads % attn.num_kv_heads:
            return False, "the query head count must be a positive multiple of the KV head count."
        if attn.head_dim not in self.SUPPORTED_CONTEXT_HEAD_DIMS:
            return False, f"context head dimension {attn.head_dim} is unsupported."
        if q.dtype not in self.SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
            return (
                False,
                f"Q, K and V must share a supported dtype, got {q.dtype}/{k.dtype}/{v.dtype}.",
            )
        if fwd.v_fp8_per_tensor and not fwd.qk_fp8_per_tensor and q.dtype != torch.bfloat16:
            return False, f"the attention recipe keeps Q/K in BF16, got {q.dtype}."
        if fwd.vc_attention:
            if attn.num_heads != attn.num_kv_heads:
                return False, "VC-Attention requires equal Q and K/V head counts."
            if attn.head_dim != 128:
                return False, "VC-Attention requires head dimension 128."
            if mask_type != AttentionMaskType.padding:
                return False, "VC-Attention requires a dense mask."
        output = fwd.output
        if output.dtype != q.dtype:
            return False, f"output dtype must match query dtype, got {output.dtype} and {q.dtype}."
        if q.ndim != 2 or k.ndim != 2 or v.ndim != 2:
            return False, "attention inputs must be rank 2."
        if not k.is_contiguous() or not v.is_contiguous():
            return False, "the attention input must be contiguous."
        kv_width = attn.num_kv_heads * attn.head_dim
        if (
            q.shape[1] != attn.num_heads * attn.head_dim
            or k.shape[1] != kv_width
            or v.shape[1] != kv_width
        ):
            return False, "Q, K and V widths do not match the layer's heads and head dimension."
        if k.shape[0] != q.shape[0] or v.shape[0] != q.shape[0]:
            return False, "cache-free attention requires equal Q and K/V lengths."
        if output.numel() != q.shape[0] * attn.num_heads * attn.head_dim:
            return False, "attention output has an incompatible extent."
        seq_len = int(meta.max_seq_len)
        host_lens = meta.prompt_lens_cpu_runtime
        if host_lens is None or host_lens.numel() < num_contexts:
            return False, "host context lengths are required."
        active_lens = host_lens[:num_contexts]
        if (
            seq_len <= 0
            or q.shape[0] != num_contexts * seq_len
            or not bool((active_lens == seq_len).all())
        ):
            return False, "cache-free attention requires uniform sequence lengths."
        window = fwd.attention_window_size
        if isinstance(window, int) and 0 < window < seq_len:
            return False, "sliding-window attention is not supported."
        return True, ""

    @staticmethod
    def _mla_fp8_input_error(q: torch.Tensor, fwd: AttentionForwardArgs) -> str | None:
        """Check the preprocessing buffers without reading device values."""
        quant_q = fwd.quant_q_buffer
        if quant_q is None:
            return "FP8 MLA decode requires quant_q_buffer from MLA preprocessing."
        if (
            quant_q.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or quant_q.device != q.device
            or not quant_q.is_contiguous()
            or quant_q.numel() < q.numel()
        ):
            return (
                "FP8 MLA quant_q_buffer must be contiguous uint8 or FP8 E4M3 on the "
                "query device, with at least one element per query element."
            )
        for name, scale in (
            ("mla_bmm1_scale", fwd.mla_bmm1_scale),
            ("mla_bmm2_scale", fwd.mla_bmm2_scale),
        ):
            if (
                scale is None
                or scale.dtype != torch.float32
                or scale.device != q.device
                or not scale.is_contiguous()
                or scale.numel() < 1
            ):
                return (
                    f"FP8 MLA {name} must contain a contiguous float32 value on the query device."
                )
        return None

    def _get_mla_fp8_inputs(
        self, q: torch.Tensor, fwd: AttentionForwardArgs
    ) -> tuple[torch.Tensor, float, float]:
        error = self._mla_fp8_input_error(q, fwd)
        if error is not None:
            raise RuntimeError(error)
        if self._mla_fp8_scales is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "PrimTS FP8 MLA scales must be cached before CUDA graph capture."
                )
            # The producer stores the regular BMM1 scale at index 0, and its
            # log2 version at index 1. PrimTS expects the regular scale.
            bmm1_scale = float(fwd.mla_bmm1_scale.view(-1)[0].item())
            bmm2_scale = float(fwd.mla_bmm2_scale.view(-1)[0].item())
            if not all(math.isfinite(scale) and scale > 0 for scale in (bmm1_scale, bmm2_scale)):
                raise RuntimeError("PrimTS FP8 MLA scales must be finite and positive.")
            self._mla_fp8_scales = (bmm1_scale, bmm2_scale)
        # Reinterpret the producer's bytes; do not quantize the BF16 query again.
        query = fwd.quant_q_buffer.view(-1)[: q.numel()].view(torch.float8_e4m3fn)
        return query, *self._mla_fp8_scales

    @staticmethod
    def _get_fixed_block_tables(
        block_tables: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Return the live TRT-LLM K-page table as a zero-copy row-strided view."""
        if block_tables.ndim != 3 or block_tables.shape[1] != 2:
            raise RuntimeError(
                "PrimTS expects block tables with shape [batch, 2, max_blocks], got "
                f"{tuple(block_tables.shape)}."
            )
        if block_tables.dtype != torch.int32:
            raise RuntimeError(f"PrimTS expects int32 block tables, got {block_tables.dtype}.")
        if batch_size <= 0 or batch_size > block_tables.shape[0]:
            raise RuntimeError(
                f"Invalid PrimTS block-table batch size {batch_size} for "
                f"{block_tables.shape[0]} rows."
            )
        return block_tables[:batch_size, 0, :]

    def _get_generation_workspace_layout(
        self,
        dtype: torch.dtype,
        num_requests: int,
        num_tokens: int,
    ) -> dict[str, int]:
        """Return the shared TRT-LLM generation preprocessing layout."""

        return thop.get_trtllm_gen_generation_workspace_layout(
            dtype,
            num_requests,
            num_tokens,
            self.attn.num_heads,
            self.attn.head_dim,
            self.attn.rope_dim,
            self.attn.num_kv_heads,
            0,
            False,
            skip_fmha_workspace=True,
        )

    @staticmethod
    def _get_sequence_lengths(
        sequence_lengths: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Return the live active sequence-length view required by PrimTS."""
        if sequence_lengths.dtype != torch.int32:
            raise RuntimeError(
                f"PrimTS expects int32 sequence lengths, got {sequence_lengths.dtype}."
            )
        if batch_size <= 0 or batch_size > sequence_lengths.numel():
            raise RuntimeError(
                f"Invalid PrimTS sequence-length batch size {batch_size} for "
                f"{sequence_lengths.numel()} entries."
            )
        return sequence_lengths[:batch_size]

    def _update_workspace_allocation(self, workspace: torch.Tensor) -> None:
        """Keep the decode plans, which retain views into the workspace, on its current allocation.

        When the workspace grew in place (a shape's preparation resized the same tensor, maybe in
        another layer), each cached plan's views are bound again on the new allocation without
        planning: a standard decode plan on the tail its batch reserves, an MLA plan on the whole
        workspace. Binding allocates nothing and launches no kernel, so it is also safe inside a
        CUDA graph capture, and every shape planned so far stays planned for capture. A plan whose
        scratch does not fit is dropped, as are all the plans of another workspace; the next
        forward of a dropped shape plans it again.
        """

        storage = workspace.untyped_storage()
        allocation = (
            workspace.device,
            storage.data_ptr(),
            storage.nbytes(),
            workspace.storage_offset(),
            workspace.numel(),
            workspace.element_size(),
        )
        if allocation == self._workspace_allocation:
            return
        if self._workspace_ref is None or self._workspace_ref() is not workspace:
            self._decode_wrappers.clear()
            self._mla_decode_wrappers.clear()
        else:
            root_bytes = workspace.reshape(-1).view(torch.uint8)
            for batch_size, wrapper in list(self._decode_wrappers.items()):
                if not _rebind_decode_plan(wrapper, root_bytes):
                    del self._decode_wrappers[batch_size]
            for key, wrapper in list(self._mla_decode_wrappers.items()):
                if not _rebind_mla_decode_plan(wrapper, root_bytes):
                    del self._mla_decode_wrappers[key]
        self._workspace_allocation = allocation
        self._workspace_ref = weakref.ref(workspace)
        self._mla_context_buffer_views.clear()
        self._mla_context_buffer_base = None

    def _get_or_plan_context_wrapper(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        batch_size: int,
        max_q_len: int,
        max_kv_len: int,
        page_size: int,
        mask_type: str,
        window_left: int,
        softmax_scale: float | torch.Tensor,
        output_dtype: torch.dtype,
        output_scale: float | torch.Tensor = 1.0,
    ) -> "BatchPrefillPagedTSWrapper":
        wrapper = self._context_wrappers.get(batch_size)
        if wrapper is not None:
            return wrapper
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PrimTS context must be planned before CUDA graph capture.")
        from tensorrt_llm._torch.attention.backends.prims_ts.context import (
            BatchPrefillPagedTSWrapper,
        )

        wrapper = BatchPrefillPagedTSWrapper(kv_layout="HND")
        wrapper.plan(
            device=q.device,
            batch_size=batch_size,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            num_qo_heads=int(q.shape[-2]),
            num_kv_heads=int(k_cache.shape[1]),
            head_dim=int(q.shape[-1]),
            q_dtype=q.dtype,
            k_dtype=k_cache.dtype,
            v_dtype=v_cache.dtype,
            out_dtype=output_dtype,
            page_size=page_size,
            mask_type=mask_type,
            window_left=window_left,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            # Context preprocessing clears unused native and FP8 V rows in
            # the final physical page before attention consumes the cache.
            paged_v_tail_is_zero=True,
        )
        self._context_wrappers[batch_size] = wrapper
        return wrapper

    def _get_or_plan_decode_wrapper(
        self,
        workspace_buffer: torch.Tensor,
        *,
        batch_size: int,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        seq_len_q: int,
        max_kv_len: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        output_dtype: torch.dtype,
        mask_type: str,
        window_left: int,
        softmax_scale: float | torch.Tensor | None = None,
        output_scale: float | torch.Tensor = 1.0,
    ) -> "BatchDecodePagedTSWrapper":
        if batch_size <= 0:
            raise RuntimeError("PrimTS decode requires a positive batch size.")
        wrapper = self._decode_wrappers.get(batch_size)
        if wrapper is not None:
            return wrapper
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PrimTS decode must be planned before CUDA graph capture.")
        from tensorrt_llm._torch.attention.backends.prims_ts.decode import BatchDecodePagedTSWrapper

        wrapper = BatchDecodePagedTSWrapper(kv_layout="HND")
        wrapper.plan(
            workspace_buffer.device,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            max_kv_len,
            max_q_len=seq_len_q,
            packed_query=False,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=output_dtype,
            mask_type=mask_type,
            window_left=window_left,
            workspace_buffer=workspace_buffer,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
        )
        self._decode_wrappers[batch_size] = wrapper
        return wrapper

    def _get_or_plan_mla_decode_wrapper(
        self,
        workspace_buffer: torch.Tensor,
        *,
        batch_size: int,
        num_heads: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        page_size: int,
        max_q_len: int,
        max_kv_len: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        output_dtype: torch.dtype,
        mask_type: str,
        lse_mode: str = "none",
        cp_world: int = 1,
        cp_interleave_size: int = 1,
    ) -> "BatchMLADecodePagedTSWrapper":
        if batch_size <= 0:
            raise RuntimeError("PrimTS MLA decode requires a positive batch size.")
        # Within a prepared KV capacity, dense MLA instances fix the mask,
        # dtypes, Helix geometry and LSE mode. Only batch and verify width vary.
        key = (batch_size, max_q_len)
        wrapper = self._mla_decode_wrappers.get(key)
        if wrapper is not None:
            return wrapper
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("PrimTS MLA decode must be planned before CUDA graph capture.")
        from tensorrt_llm._torch.attention.backends.prims_ts.mla_decode import (
            BatchMLADecodePagedTSWrapper,
        )

        wrapper = BatchMLADecodePagedTSWrapper()
        plan_kwargs = dict(
            device=workspace_buffer.device,
            batch_size=batch_size,
            num_qo_heads=num_heads,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            page_size=page_size,
            max_kv_len=max_kv_len,
            max_q_len=max_q_len,
            packed_query=False,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
            out_dtype=output_dtype,
            mask_type=mask_type,
            lse_mode=lse_mode,
            cp_world=cp_world,
            cp_interleave_size=cp_interleave_size,
        )
        # Helix neutralizes empty rows before combining the ranks' partials.
        wrapper.plan(**plan_kwargs, workspace_buffer=workspace_buffer, zero_empty_rows=False)
        self._mla_decode_plan_profiles.add(_MlaDecodePlan(**plan_kwargs))
        self._mla_decode_wrappers[key] = wrapper
        return wrapper

    @staticmethod
    def _mla_cp_geometry(metadata: "TrtllmAttentionMetadata") -> tuple[int, int]:
        """Return model-invariant CP geometry while keeping page capacity local."""
        if metadata.helix_position_offsets is None:
            return 1, 1
        return int(metadata.mapping.cp_size), int(metadata.tokens_per_block)

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> None:
        """Run the request on the cache-free context path or the phased paged path."""
        if metadata.kv_cache_manager is None and not int(metadata.num_generations):
            self._forward_without_kv_cache(q, k, v, metadata, forward_args)
            return
        super().forward(q, k, v, metadata, forward_args)

    def _forward_without_kv_cache(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> None:
        """Separate-QKV context attention without a KV cache on the contiguous kernel."""
        attn = self.attn
        output = forward_args.output
        if output is None:
            raise RuntimeError("PrimTS context requires an output buffer.")
        batch_size = int(metadata.num_contexts)
        seq_len = int(metadata.max_seq_len)
        # Library selection is cached without sequence lengths, so a ragged batch can
        # reach this path on a cache hit. Re-check before the view below.
        host_lens = metadata.prompt_lens_cpu_runtime[:batch_size]
        if q.shape[0] != batch_size * seq_len or not bool((host_lens == seq_len).all()):
            raise RuntimeError("PrimTS cache-free context requires uniform sequence lengths.")
        num_heads, num_kv_heads, head_dim = attn.num_heads, attn.num_kv_heads, attn.head_dim
        # The fixed contiguous plan takes compact [B, S, H, D] operands.
        q_bshd = q.view(batch_size, seq_len, num_heads, head_dim)
        k_bshd = k.view(batch_size, seq_len, num_kv_heads, head_dim)
        v_bshd = v.view(batch_size, seq_len, num_kv_heads, head_dim)
        # Per-tensor E4M3 operands as selected by the recipe. The Q and K dequant scales
        # fold into the per-run softmax scale and the V dequant scale into the
        # kernel output scale.
        softmax_scale = self._get_bmm1_scale(attn)
        if forward_args.qk_fp8_per_tensor:
            q_bshd, q_dequant_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(q_bshd)
            k_bshd, k_dequant_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(k_bshd)
            softmax_scale = (
                q_dequant_scale.float() * k_dequant_scale.float() * softmax_scale
            ).reshape(1)
        output_scale = 1.0
        vc_params = None
        vc_repair_tiles = 0
        vc_demean = True
        if forward_args.vc_attention:
            # The caller prepared the VC-Attention operands. They carry the V scale and
            # tile means (and under QK8 the E4M3 Q/K with their block scales), so no
            # per-tensor scale is folded here.
            vc_operands = forward_args.vc_operands
            if vc_operands is None:
                raise RuntimeError("VC-Attention requires prepared operands in vc_operands.")
            k_bshd, v_bshd, vc_params = vc_operands.k, vc_operands.v, vc_operands.params
            vc_demean = vc_operands.demean
            vc_repair_tiles = vc_operands.repair_tiles
            if vc_operands.q is not None:
                q_bshd = vc_operands.q
        elif forward_args.v_fp8_per_tensor:
            v_bshd, v_dequant_scale = torch.ops.tensorrt_llm.quantize_e4m3_per_tensor(v_bshd)
            output_scale = v_dequant_scale.float().reshape(1)
        out = output.view(batch_size, seq_len, num_heads, head_dim)
        mask_type = self._get_prims_mask_type(forward_args)
        # A VC plan is compiled per demean phase and repair tile count, so the
        # operands of either V-Smooth phase meet a matching plan.
        key = (
            batch_size,
            seq_len,
            q_bshd.dtype,
            v_bshd.dtype,
            out.dtype,
            mask_type,
            vc_demean,
            vc_repair_tiles,
            isinstance(softmax_scale, torch.Tensor),
            isinstance(output_scale, torch.Tensor),
        )
        wrapper = self._contiguous_context_wrappers.get(key)
        if wrapper is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("PrimTS context must be planned before CUDA graph capture.")
            from tensorrt_llm._torch.attention.backends.prims_ts.context import (
                BatchPrefillTSWrapper,
                get_prims_ts_batch_prefill_workspace_size,
            )
            from tensorrt_llm._torch.attention.backends.prims_ts.vc_attention import (
                VCAttentionConfig,
            )

            logger.info(
                f"PrimTS cache-free context: q/k_dtype={q_bshd.dtype} v_dtype={v_bshd.dtype} "
                f"vc_attention={forward_args.vc_attention} "
                f"batch={batch_size} seq_len={seq_len} heads={num_heads}/{num_kv_heads} head_dim={head_dim}"
            )
            vc_config = (
                VCAttentionConfig(demean=vc_demean, repair_tiles=vc_repair_tiles)
                if vc_params is not None
                else None
            )
            context_workspace = None
            if vc_config is not None and q.device.type == "cuda":
                required_bytes = get_prims_ts_batch_prefill_workspace_size(
                    device=q.device,
                    batch_size=batch_size,
                    max_q_len=seq_len,
                    max_kv_len=seq_len,
                    num_qo_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    q_dtype=q_bshd.dtype,
                    k_dtype=k_bshd.dtype,
                    v_dtype=v_bshd.dtype,
                    out_dtype=out.dtype,
                    mask_type=mask_type,
                    vc_config=vc_config,
                )
                if required_bytes > 0:
                    plan_caches = getattr(metadata, "fmha_plan_caches", None)
                    if isinstance(plan_caches, dict):
                        shared = plan_caches.setdefault(
                            self.CONTIGUOUS_CONTEXT_WORKSPACE_CACHE_KEY, {}
                        )
                        context_workspace = shared.get(q.device)
                        if context_workspace is None or context_workspace.numel() < required_bytes:
                            context_workspace = torch.empty(
                                required_bytes, dtype=torch.uint8, device=q.device
                            )
                            shared[q.device] = context_workspace
                    else:
                        context_workspace = torch.empty(
                            required_bytes, dtype=torch.uint8, device=q.device
                        )
            wrapper = BatchPrefillTSWrapper()
            plan_kwargs: dict[str, Any] = dict(
                device=q.device,
                batch_size=batch_size,
                max_q_len=seq_len,
                max_kv_len=seq_len,
                num_qo_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                q_dtype=q_bshd.dtype,
                k_dtype=k_bshd.dtype,
                v_dtype=v_bshd.dtype,
                out_dtype=out.dtype,
                mask_type=mask_type,
                softmax_scale=softmax_scale,
                output_scale=output_scale,
                vc_config=vc_config,
            )
            if context_workspace is not None:
                plan_kwargs["workspace_buffer"] = context_workspace
            wrapper.plan(**plan_kwargs)
            self._contiguous_context_wrappers[key] = wrapper
        wrapper.run(
            q_bshd,
            k_bshd,
            v_bshd,
            out=out,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            vc=vc_params,
            validate=False,
        )

    def prepare_workspace(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
    ) -> None:
        del v
        block_offsets = metadata.kv_cache_block_offsets
        if block_offsets is None:
            raise RuntimeError("PrimTS requires paged KV-cache block offsets.")
        column_capacity = int(block_offsets.shape[-1])
        input_type = forward_args.attention_input_type
        has_context = metadata.num_contexts > 0 and input_type != AttentionInputType.generation_only
        has_generation = (
            metadata.num_generations > 0 and input_type != AttentionInputType.context_only
        )
        if self._multi_processor_count is None:
            self._multi_processor_count = get_multi_processor_count_for_device(q.device.index)

        required_preprocess_bytes = 0
        if has_context and self.attn.is_mla_enable:
            assert k is not None
            required_preprocess_bytes = self._mla_context_workspace_layout(
                q, k, int(metadata.num_contexts)
            )[1]
        if has_context and not self.attn.is_mla_enable:
            context_layout = thop.get_trtllm_gen_context_workspace_layout(
                q.dtype,
                int(metadata.num_contexts),
                int(metadata.num_ctx_tokens),
                self.attn.num_heads,
                self.attn.head_dim,
                self.attn.rope_dim,
                True,
                QuantMode(self.attn.quant_mode).has_fp8_kv_cache(),
                skip_fmha_workspace=True,
            )
            required_preprocess_bytes = max(
                required_preprocess_bytes, int(context_layout["total_size"])
            )
        if has_generation and not self.attn.is_mla_enable:
            num_gen_tokens_for_layout = (
                q.shape[0]
                if input_type == AttentionInputType.generation_only
                else q.shape[0] - int(metadata.num_ctx_tokens)
            )
            generation_layout = self._get_generation_workspace_layout(
                q.dtype,
                int(metadata.num_generations),
                num_gen_tokens_for_layout,
            )
            required_preprocess_bytes = max(
                required_preprocess_bytes, int(generation_layout["total_size"])
            )

        if not has_generation:
            current_workspace_bytes = workspace.numel() * workspace.element_size()
            if current_workspace_bytes < required_preprocess_bytes:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "TRT-LLM QKV preprocessing workspace must be sized before "
                        "CUDA graph capture."
                    )
                required_numel = ceil_div(required_preprocess_bytes, workspace.element_size())
                workspace.resize_((required_numel,))
            self._update_workspace_allocation(workspace)
            return

        batch_size = int(metadata.num_generations)
        num_gen_tokens = (
            q.shape[0]
            if input_type == AttentionInputType.generation_only
            else q.shape[0] - int(metadata.num_ctx_tokens)
        )
        seq_len_q = num_gen_tokens // batch_size
        max_seq_len = column_capacity * int(metadata.tokens_per_block)
        mask_type = self._get_prims_mask_type(forward_args)
        # is_supported() rejects cyclic sliding-window page tables. Keep the
        # sizing key aligned with the non-windowed plan selected at runtime.
        window_left = -1

        kernel_dtype = (
            torch.float8_e4m3fn if QuantMode(self.attn.quant_mode).has_fp8_kv_cache() else q.dtype
        )
        raw_max_requests = getattr(metadata, "max_num_requests", None)
        raw_max_tokens = getattr(metadata, "max_num_tokens", None)
        sizing_max_batch = batch_size
        if (
            isinstance(raw_max_requests, int)
            and not isinstance(raw_max_requests, bool)
            and raw_max_requests > 0
        ):
            cap = raw_max_requests
            if (
                isinstance(raw_max_tokens, int)
                and not isinstance(raw_max_tokens, bool)
                and raw_max_tokens > 0
            ):
                cap = min(cap, max(raw_max_tokens // seq_len_q, 1))
            sizing_max_batch = max(batch_size, cap)
        (
            get_prims_ts_batch_decode_max_workspace_size,
            get_prims_ts_batch_mla_decode_max_workspace_size,
        ) = _get_cached_workspace_size_functions()
        if self.attn.is_mla_enable:
            # Warmup can replace the page-table capacity even when the shared
            # workspace allocation is unchanged. Decode plans retain that bound.
            if self._mla_decode_plan_capacity != max_seq_len:
                if self._mla_decode_plan_capacity is not None:
                    self._mla_decode_wrappers.clear()
                    self._mla_decode_plan_profiles.clear()
                self._mla_decode_plan_capacity = max_seq_len

            cp_world, cp_interleave_size = self._mla_cp_geometry(metadata)
            required_bytes = get_prims_ts_batch_mla_decode_max_workspace_size(
                sizing_max_batch,
                self.attn.num_heads,
                int(self.attn.kv_lora_rank),
                int(self.attn.qk_rope_head_dim),
                int(metadata.tokens_per_block),
                max_seq_len,
                max_q_len=seq_len_q,
                q_dtype=kernel_dtype,
                kv_dtype=kernel_dtype,
                out_dtype=forward_args.output.dtype,
                mask_type=mask_type,
                cp_world=cp_world,
                cp_interleave_size=cp_interleave_size,
                device=q.device,
            )
        else:
            required_bytes = get_prims_ts_batch_decode_max_workspace_size(
                sizing_max_batch,
                self.attn.num_heads,
                self.attn.num_kv_heads,
                self.attn.head_dim,
                int(metadata.tokens_per_block),
                max_seq_len,
                seq_len_q=seq_len_q,
                q_dtype=kernel_dtype,
                kv_dtype=kernel_dtype,
                out_dtype=forward_args.output.dtype,
                mask_type=mask_type,
                window_left=window_left,
                device=q.device,
            )

        decode_workspace_min_offset_bytes: Optional[int] = None
        if self.attn.is_mla_enable:
            required_workspace_bytes = required_bytes
        else:
            self._decode_workspace_required_bytes = required_bytes
            # QKV preprocessing leaves its query and sequence metadata live
            # while PrimTS runs. Keep PrimTS scratch in a separate aligned tail,
            # anchored to the final root allocation so cached batch profiles
            # retain a stable address across mixed-context layout changes.
            # FlashInfer requires the caller workspace base to be 32-byte aligned.
            decode_workspace_min_offset_bytes = pad_up(
                required_preprocess_bytes, _WORKSPACE_ALIGNMENT
            )
            required_workspace_bytes = decode_workspace_min_offset_bytes + required_bytes
        current_workspace_bytes = workspace.numel() * workspace.element_size()
        if current_workspace_bytes < required_workspace_bytes:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "PrimTS caller workspace must be sized before CUDA graph capture."
                )
            required_numel = ceil_div(required_workspace_bytes, workspace.element_size())
            workspace.resize_((required_numel,))
        if decode_workspace_min_offset_bytes is not None:
            current_workspace_bytes = workspace.numel() * workspace.element_size()
            available_tail_bytes = current_workspace_bytes - required_bytes
            decode_workspace_offset_bytes = (
                available_tail_bytes // _WORKSPACE_ALIGNMENT * _WORKSPACE_ALIGNMENT
            )
            if decode_workspace_offset_bytes < decode_workspace_min_offset_bytes:
                raise RuntimeError("PrimTS decode workspace tail does not fit its root allocation.")
            self._decode_workspace_offset_bytes = decode_workspace_offset_bytes
        self._update_workspace_allocation(workspace)

    @staticmethod
    def _get_prims_mask_type(forward_args: AttentionForwardArgs) -> str:
        mask_type = AttentionMaskType(forward_args.mask_type)
        return "causal" if mask_type == AttentionMaskType.causal else "dense"

    @staticmethod
    def _get_bmm1_scale(attn: "TrtllmAttention") -> float:
        return 1.0 / (math.sqrt(attn.head_dim) * attn.q_scaling)

    @staticmethod
    def _standard_kv_views(
        kv_pool: torch.Tensor,
        kv_page_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if kv_pool.ndim != 4:
            raise RuntimeError(
                f"PrimTS expects a flat rank-4 KV page pool, got {tuple(kv_pool.shape)}."
            )
        usable_pages = kv_pool.shape[0] - kv_page_offset
        if kv_page_offset <= 0 or usable_pages <= 0:
            raise RuntimeError(
                f"Invalid PrimTS K-to-V page displacement {kv_page_offset} "
                f"for a {kv_pool.shape[0]}-page pool."
            )
        return (
            kv_pool.narrow(0, 0, usable_pages),
            kv_pool.narrow(0, kv_page_offset, usable_pages),
        )

    def _mla_context_workspace_layout(
        self, q: torch.Tensor, k: torch.Tensor, batch_size: int
    ) -> tuple[dict[str, tuple[int, int, torch.dtype, tuple[int, ...]]], int]:
        """Pack context scratch into the shared, memory-accounted FMHA allocation."""
        fp8 = QuantMode(self.attn.quant_mode).has_fp8_kv_cache()
        tensors = [
            ("kv_indptr", (batch_size + 1,), torch.int32),
            ("bmm1_scale", (2,), torch.float32),
            ("bmm2_scale", (1,), torch.float32),
        ]
        if fp8:
            tensors.append(
                (
                    "v",
                    (k.shape[0], self.attn.num_heads * self.attn.v_head_dim),
                    torch.float8_e4m3fn,
                )
            )
            tensors.extend(
                (name, tuple(tensor.shape), torch.float8_e4m3fn)
                for name, tensor in (("q", q), ("k", k))
            )
        layout = {}
        offset = 0
        for name, shape, dtype in tensors:
            size = math.prod(shape) * dtype.itemsize
            layout[name] = (offset, size, dtype, shape)
            offset = pad_up(offset + size, _WORKSPACE_ALIGNMENT)
        return layout, offset

    def _mla_context_buffers(
        self, workspace: torch.Tensor, q: torch.Tensor, k: torch.Tensor, batch_size: int
    ) -> dict[str, torch.Tensor]:
        """Views of the context scratch, reused while the workspace and shapes are unchanged.

        Up to `_MLA_CONTEXT_VIEW_CACHE_ENTRIES` shapes keep their views; a replaced
        workspace drops them all.
        """
        base = (workspace.data_ptr(), workspace.numel() * workspace.element_size())
        views = self._mla_context_buffer_views
        if base != self._mla_context_buffer_base:
            # Views of a replaced workspace would keep its memory alive.
            views.clear()
            self._mla_context_buffer_base = base
        key = (tuple(q.shape), tuple(k.shape), batch_size, int(self.attn.quant_mode))
        buffers = views.get(key)
        if buffers is not None:
            views.move_to_end(key)
            return buffers
        layout, _ = self._mla_context_workspace_layout(q, k, batch_size)
        flat = workspace.view(torch.uint8).view(-1)
        buffers = {
            name: flat.narrow(0, offset, size).view(dtype).view(shape)
            for name, (offset, size, dtype, shape) in layout.items()
        }
        views[key] = buffers
        if len(views) > _MLA_CONTEXT_VIEW_CACHE_ENTRIES:
            views.popitem(last=False)
        return buffers

    def run_mla_context(self, params: FmhaParams) -> None:
        """Run expanded MLA, including cached-prefix and chunk-merge calls."""
        attn, meta, fwd = params.attn, params.meta, params.fwd
        assert meta.helix_position_offsets is None or _is_prepared_helix_mla_context(meta, fwd), (
            "PrimTS Helix MLA context requires owner-prepared Q/K/V with no latent cache."
        )
        q, k, v = params.query_input, params.key_input, params.value_input
        assert q is not None and k is not None and v is not None
        assert params.output is not None
        buffers = self._mla_context_buffers(params.workspace, q, k, params.batch_size)
        qo_indptr = meta.mla_prepare_ctx_cu_seqlens()
        assert qo_indptr is not None
        kv_indptr = buffers["kv_indptr"]
        # KV lengths change for each cached-prefill chunk, unlike the Q offsets.
        if params.batch_size == 1 and params.sequence_lengths.dtype == torch.int32:
            # One request: [0, kv_len] in a single copy kernel instead of a fill and a scan.
            zero = self._kv_indptr_zero.get(q.device)
            if zero is None:
                zero = torch.zeros(1, dtype=torch.int32, device=q.device)
                self._kv_indptr_zero[q.device] = zero
            torch.cat((zero, params.sequence_lengths[:1]), out=kv_indptr)
        else:
            kv_indptr[0].zero_()
            torch.cumsum(
                params.sequence_lengths[: params.batch_size],
                0,
                dtype=torch.int32,
                out=kv_indptr[1:],
            )
        attn._ensure_rope_table_size(meta.max_seq_len)
        # The scratch layout holds FP8 Q/K/V exactly when the KV cache is FP8.
        fp8 = "q" in buffers
        q_processed, k_processed = (buffers["q"], buffers["k"]) if fp8 else (q, k)
        v_processed = buffers["v"] if fp8 else v
        sm_scale = self._get_bmm1_scale(attn)
        softmax_scale = buffers["bmm1_scale"][:1] if fp8 else sm_scale
        output_scale = buffers["bmm2_scale"] if fp8 else 1.0
        torch.ops.trtllm.mla_context_preprocess(
            q,
            k,
            v,
            fwd.latent_cache,
            qo_indptr,
            params.sequence_lengths[: params.batch_size],
            attn.rotary_cos_sin,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            attn.num_heads,
            params.input_seq_length,
            attn.get_local_layer_idx(meta),
            params.tokens_per_block,
            params.cyclic_attention_window_size,
            attn.quant_mode,
            sm_scale,
            q_processed,
            k_processed,
            v_processed,
            buffers["bmm1_scale"],
            buffers["bmm2_scale"],
        )
        mask = self._get_prims_mask_type(fwd)
        stats = fwd.softmax_stats_tensor
        fwd.softmax_stats_is_lse = stats is not None
        lse = fwd.softmax_stats.squeeze(-1) if stats is not None else None
        # Dense cached chunks traverse the planned KV domain. Bucket current
        # capacities instead of traversing max_seq_len for every small chunk.
        q_capacity, kv_capacity = _mla_context_capacities(
            params.input_seq_length,
            params.max_past_kv_length,
            head_dim=attn.head_dim,
            head_dim_vo=attn.v_head_dim,
            qk_dtype=q_processed.dtype,
            pv_dtype=v_processed.dtype,
            output_dtype=params.output.dtype,
            packed=True,
            uniform_packed_lengths=False,
            mask_type=mask,
            window_left=-1,
        )
        # Fresh and current-chunk causal calls have Sq == Sk for every request,
        # which admits the zero-offset causal schedule.
        has_q_offset = mask == "causal" and _mla_context_has_q_offset(meta, params.batch_size)
        key = (params.batch_size, q_capacity, kv_capacity, mask, stats is not None, has_q_offset)
        wrapper = self._mla_context_wrappers.get(key)
        if wrapper is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("PrimTS MLA context must be planned before CUDA graph capture.")
            from tensorrt_llm._torch.attention.backends.prims_ts.context import (
                BatchPrefillTSWrapper,
            )

            wrapper = BatchPrefillTSWrapper()
            plan_kwargs = dict(
                device=q.device,
                batch_size=params.batch_size,
                max_q_len=q_capacity,
                max_kv_len=kv_capacity,
                num_qo_heads=attn.num_heads,
                num_kv_heads=attn.num_heads,
                head_dim=attn.head_dim,
                head_dim_vo=attn.v_head_dim,
                q_dtype=q_processed.dtype,
                k_dtype=k_processed.dtype,
                v_dtype=v_processed.dtype,
                out_dtype=params.output.dtype,
                packed_query=True,
                mask_type=mask,
                lse_mode="base2" if stats is not None else "none",
                has_q_offset=has_q_offset,
            )
            # Planning needs only the scale operand kinds. Do not retain views
            # of the profiling workspace; every run supplies its current scales.
            wrapper.plan(
                **plan_kwargs,
                softmax_scale=torch.empty_like(softmax_scale)
                if isinstance(softmax_scale, torch.Tensor)
                else softmax_scale,
                output_scale=torch.empty_like(output_scale)
                if isinstance(output_scale, torch.Tensor)
                else output_scale,
            )
            self._mla_context_plan_profiles.add(
                _MlaContextPlan(
                    **plan_kwargs,
                    softmax_scale=_scale_profile(softmax_scale),
                    output_scale=_scale_profile(output_scale),
                )
            )
            self._mla_context_wrappers[key] = wrapper
        wrapper.run(
            q_processed.view(-1, attn.num_heads, attn.head_dim),
            k_processed.view(-1, attn.num_heads, attn.head_dim),
            v_processed.view(-1, attn.num_heads, attn.v_head_dim),
            qo_indptr,
            kv_indptr,
            out=params.output,
            lse=lse,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            validate=os.environ.get(_VALIDATE_MLA_CONTEXT_ENV) == "1"
            and not torch.cuda.is_current_stream_capturing(),
        )

    def run_context(self, params: FmhaParams) -> None:
        if params.qkv_input is None or params.output is None:
            raise RuntimeError("PrimTS context requires QKV input and an output buffer.")
        if params.sequence_lengths is None or params.context_lengths is None:
            raise RuntimeError("PrimTS context requires sequence and context lengths.")
        if self._multi_processor_count is None:
            raise RuntimeError("PrimTS context workspace was not prepared.")

        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        rope_params = attn.rope_params
        attention_chunk_size = attn.attention_chunk_size or 0
        (
            q_processed,
            kv_pool,
            block_tables,
            _kv_scale_pool,
            bmm1_scale,
            bmm2_scale,
            fmha_workspace,
            cu_q_seqlens,
            _cu_kv_seqlens,
            _max_q_len,
            _max_kv_len,
            window_left,
        ) = thop.trtllm_gen_context_preprocess(
            params.qkv_input,
            params.workspace,
            params.sequence_lengths,
            params.context_lengths,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            fwd.out_scale,
            attn.rotary_inv_freq,
            attn.rotary_cos_sin,
            fwd.mrope_rotary_cos_sin,
            attn.local_layer_idx,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            params.tokens_per_block,
            fwd.mask_type,
            attn.quant_mode,
            params.max_attention_window_size,
            params.cyclic_attention_window_size,
            params.num_tokens,
            params.batch_size,
            params.input_seq_length,
            params.max_past_kv_length,
            rope_params.dim,
            rope_params.theta,
            int(rope_params.scale_type),
            rope_params.scale,
            rope_params.max_positions,
            attn.position_embedding_type,
            self._get_bmm1_scale(attn),
            1.0,
            attention_chunk_size,
            QuantMode(attn.quant_mode).has_fp8_kv_cache(),
            True,
            False,
            self._multi_processor_count,
            params.total_num_blocks,
            params.kv_factor,
            True,
            fwd.cross_kv,
            False,
            skip_fmha_workspace=True,
        )
        if fmha_workspace.numel() != 0:
            raise RuntimeError("PrimTS context preprocessing returned an FMHA workspace.")
        # The returned pool and block table share the THOP flat-page index ABI.
        if kv_pool is None or block_tables is None:
            raise RuntimeError("TRT-LLM preprocessing did not return PrimTS KV metadata.")
        kv_page_offset = get_kv_page_offset(
            attn,
            meta,
            params.seq_offset,
            cache=self._kv_page_offset_cache,
        )
        if kv_page_offset is None:
            raise RuntimeError("PrimTS could not resolve the K-to-V page displacement.")
        k_cache, v_cache = self._standard_kv_views(kv_pool, kv_page_offset)
        max_q_len = int(meta.max_context_length)
        max_kv_len = int(meta.max_seq_len)
        fixed_block_tables = self._get_fixed_block_tables(block_tables, params.batch_size)
        seq_lens_kv = self._get_sequence_lengths(
            params.sequence_lengths,
            params.batch_size,
        )
        use_fp8 = QuantMode(attn.quant_mode).has_fp8_kv_cache()
        if use_fp8:
            q_processed = self._view_fp8_query(q_processed, params.num_tokens)
        softmax_scale = bmm1_scale.reshape(-1)[:1] if use_fp8 else self._get_bmm1_scale(attn)
        output_scale = bmm2_scale.reshape(-1)[:1] if use_fp8 else 1.0
        mask_type = self._get_prims_mask_type(fwd)
        wrapper = self._get_or_plan_context_wrapper(
            q_processed,
            k_cache,
            v_cache,
            batch_size=params.batch_size,
            max_q_len=max_q_len,
            max_kv_len=max_kv_len,
            page_size=params.tokens_per_block,
            mask_type=mask_type,
            window_left=window_left,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            output_dtype=params.output.dtype,
        )
        wrapper.run(
            q_processed,
            k_cache,
            v_cache,
            cu_q_seqlens,
            block_tables=fixed_block_tables,
            seq_lens_kv=seq_lens_kv,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            out=params.output,
            validate=False,
        )

        thop.trtllm_gen_context_postprocess(
            params.qkv_input,
            params.workspace,
            params.sequence_lengths,
            params.context_lengths,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            fwd.out_scale,
            attn.rotary_cos_sin,
            fwd.mrope_rotary_cos_sin,
            attn.local_layer_idx,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            params.tokens_per_block,
            fwd.mask_type,
            attn.quant_mode,
            params.max_attention_window_size,
            params.cyclic_attention_window_size,
            params.num_tokens,
            params.batch_size,
            params.input_seq_length,
            params.max_past_kv_length,
            rope_params.dim,
            rope_params.theta,
            int(rope_params.scale_type),
            rope_params.scale,
            rope_params.max_positions,
            attn.position_embedding_type,
            self._get_bmm1_scale(attn),
            QuantMode(attn.quant_mode).has_fp8_kv_cache(),
            True,
            False,
            attention_chunk_size,
            self._multi_processor_count,
            skip_fmha_workspace=True,
        )

    def _run_generation_preprocess(self, params: FmhaParams) -> tuple[Any, ...]:
        """Run the shared TRT-LLM generation QKV and cache preprocessing."""

        if self._multi_processor_count is None:
            raise RuntimeError("PrimTS generation workspace was not prepared.")
        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        rope_params = attn.rope_params
        attention_chunk_size = attn.attention_chunk_size or 0
        return thop.trtllm_gen_generation_preprocess(
            params.qkv_input,
            params.workspace,
            params.sequence_lengths,
            params.spec_decoding_generation_lengths,
            params.spec_decoding_position_offsets,
            meta.kv_cache_block_offsets,
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            fwd.kv_scale_orig_quant,
            fwd.kv_scale_quant_orig,
            fwd.out_scale,
            attn.rotary_inv_freq,
            attn.rotary_cos_sin,
            fwd.mrope_position_deltas,
            attn.local_layer_idx,
            params.seq_offset,
            attn.num_heads,
            attn.num_kv_heads,
            attn.head_dim,
            params.tokens_per_block,
            attn.quant_mode,
            params.max_attention_window_size,
            params.cyclic_attention_window_size,
            params.num_tokens,
            params.batch_size,
            params.input_seq_length,
            params.max_past_kv_length,
            rope_params.dim,
            rope_params.theta,
            int(rope_params.scale_type),
            rope_params.scale,
            rope_params.max_positions,
            attn.position_embedding_type,
            self._get_bmm1_scale(attn),
            1.0,
            QuantMode(attn.quant_mode).has_fp8_kv_cache(),
            attn.predicted_tokens_per_seq,
            attention_chunk_size,
            self._multi_processor_count,
            params.total_num_blocks,
            params.kv_factor,
            True,
            False,
            skip_fmha_workspace=True,
        )

    def run_generation(self, params: FmhaParams) -> None:
        if params.qkv_input is None or params.output is None:
            raise RuntimeError("PrimTS decode requires QKV input and an output buffer.")
        if params.sequence_lengths is None:
            raise RuntimeError("PrimTS decode requires sequence lengths.")
        if self._multi_processor_count is None:
            raise RuntimeError("PrimTS decode workspace was not prepared.")

        attn = params.attn
        meta = params.meta
        fwd = params.fwd
        batch_size = params.batch_size
        (
            q_processed,
            kv_pool,
            block_tables,
            _kv_scale_pool,
            bmm1_scale,
            bmm2_scale,
            fmha_workspace,
            _cu_seqlens,
            _max_q_len,
            _max_kv_len,
            window_left,
            is_multi_token_gen,
        ) = self._run_generation_preprocess(params)
        if fmha_workspace.numel() != 0:
            raise RuntimeError("PrimTS generation preprocessing returned an FMHA workspace.")
        if is_multi_token_gen:
            raise RuntimeError("PrimTS was selected for unsupported speculative decoding.")
        # The returned pool and block table share the THOP flat-page index ABI.
        if kv_pool is None or block_tables is None:
            raise RuntimeError("TRT-LLM preprocessing did not return PrimTS KV metadata.")
        kv_page_offset = get_kv_page_offset(
            attn,
            meta,
            params.seq_offset,
            cache=self._kv_page_offset_cache,
        )
        if kv_page_offset is None:
            raise RuntimeError("PrimTS could not resolve the K-to-V page displacement.")
        k_cache, v_cache = self._standard_kv_views(kv_pool, kv_page_offset)
        fixed_block_tables = self._get_fixed_block_tables(block_tables, batch_size)
        max_seq_len = int(block_tables.shape[-1]) * params.tokens_per_block
        seq_lens = self._get_sequence_lengths(params.sequence_lengths, batch_size)
        use_fp8 = QuantMode(attn.quant_mode).has_fp8_kv_cache()
        if use_fp8:
            q_processed = self._view_fp8_query(q_processed, params.num_tokens)
        query = q_processed.view(
            batch_size,
            params.input_seq_length,
            attn.num_heads,
            attn.head_dim,
        )
        output = params.output.view_as(query)
        if params.input_seq_length == 1:
            query = query[:, 0]
            output = output[:, 0]
        mask_type = self._get_prims_mask_type(fwd)
        decode_workspace = self._get_decode_workspace(params.workspace)
        softmax_scale = bmm1_scale.reshape(-1)[:1] if use_fp8 else self._get_bmm1_scale(attn)
        output_scale = bmm2_scale.reshape(-1)[:1] if use_fp8 else 1.0
        wrapper = self._get_or_plan_decode_wrapper(
            decode_workspace,
            batch_size=batch_size,
            num_qo_heads=attn.num_heads,
            num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim,
            page_size=params.tokens_per_block,
            seq_len_q=params.input_seq_length,
            max_kv_len=max_seq_len,
            q_dtype=query.dtype,
            kv_dtype=k_cache.dtype,
            output_dtype=output.dtype,
            mask_type=mask_type,
            window_left=window_left,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
        )
        plan_state = wrapper.plan_state
        if plan_state is None:
            raise RuntimeError("PrimTS decode wrapper has no compiled plan.")
        # Only the fused global-memory reducer consumes the split-KV counter.
        # Direct, cluster-reduced, and separately reduced plans do not read it.
        policy = dict(plan_state.policy)
        requires_control_reset = bool(policy["use_split_kv"]) and not (
            bool(policy["use_separate_reduction_kernel"])
            or bool(policy["use_cluster_smem_reduction"])
        )
        if requires_control_reset:
            plan_state.workspace.split_kv_counter.zero_()
        wrapper.run(
            query,
            (k_cache, v_cache),
            seq_lens,
            block_tables=fixed_block_tables,
            softmax_scale=softmax_scale,
            output_scale=output_scale,
            out=output,
            validate=False,
        )

    def _view_fp8_query(self, q_processed: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """View the packed FP8 prefix written by fused QKV preprocessing.

        Generation reserves a model-dtype Q buffer, but writes one byte per
        element when FP8 is enabled. Its unused trailing bytes are not queries.
        """
        numel = num_tokens * self.attn.num_heads * self.attn.head_dim
        return (
            q_processed.view(torch.uint8)
            .reshape(-1)[:numel]
            .view(torch.float8_e4m3fn)
            .view(num_tokens, self.attn.num_heads, self.attn.head_dim)
        )

    def _get_decode_workspace(
        self,
        root_workspace: torch.Tensor,
    ) -> torch.Tensor:
        """Return the caller-owned PrimTS tail after QKV preprocessing storage."""

        byte_offset = self._decode_workspace_offset_bytes
        if byte_offset is None:
            raise RuntimeError("PrimTS decode workspace was not prepared.")
        root_bytes = root_workspace.reshape(-1).view(torch.uint8)
        byte_end = byte_offset + self._decode_workspace_required_bytes
        if byte_end > root_bytes.numel():
            raise RuntimeError("PrimTS decode workspace was not sized before kernel execution.")
        return root_bytes[byte_offset:byte_end]

    def run_mla_generation(self, params: FmhaParams) -> None:
        if params.query_input is None or params.output is None:
            raise RuntimeError("PrimTS MLA decode requires query input and an output buffer.")
        if params.sequence_lengths is None:
            raise RuntimeError("PrimTS MLA decode requires sequence lengths.")

        attn = params.attn
        meta = params.meta
        batch_size = params.batch_size
        kv_cache, block_tables, _kv_scale_pool = thop.build_trtllm_gen_kv_cache_metadata(
            meta.host_kv_cache_pool_pointers,
            meta.host_kv_cache_pool_mapping,
            meta.kv_cache_block_offsets,
            attn.local_layer_idx,
            attn.num_kv_heads,
            params.tokens_per_block,
            attn.head_dim,
            params.kv_factor,
            params.total_num_blocks,
            attn.quant_mode,
            params.seq_offset,
            batch_size,
            params.query_input.dtype,
        )
        # The returned pool and block table share the THOP flat-page index ABI.
        if kv_cache is None or block_tables is None:
            raise RuntimeError("TRT-LLM did not return PrimTS MLA KV metadata.")
        fixed_block_tables = self._get_fixed_block_tables(block_tables, batch_size)
        seq_len_q = params.input_seq_length
        if QuantMode(attn.quant_mode).has_fp8_kv_cache():
            query, bmm1_scale, bmm2_scale = self._get_mla_fp8_inputs(params.query_input, params.fwd)
        else:
            query = params.query_input
            bmm1_scale = 1.0 / (
                attn.q_scaling * math.sqrt(int(attn.qk_nope_head_dim) + int(attn.qk_rope_head_dim))
            )
            bmm2_scale = 1.0
        query = query.view(
            batch_size,
            seq_len_q,
            attn.num_heads,
            int(attn.kv_lora_rank) + int(attn.qk_rope_head_dim),
        )
        output = params.output.view(
            batch_size,
            seq_len_q,
            attn.num_heads,
            int(attn.kv_lora_rank),
        )
        max_seq_len = int(block_tables.shape[-1]) * params.tokens_per_block
        mask_type = self._get_prims_mask_type(params.fwd)
        sequence_lengths = params.sequence_lengths
        cp_rank = 0
        if meta.helix_position_offsets is not None:
            if seq_len_q != 1 and not meta._helix_spec_tokens_valid:
                raise RuntimeError(
                    "Helix MLA multi-token generation requires prepared global lengths."
                )
            # This stable view is generation-relative, unlike the batch-indexed
            # rank-local lengths in params.sequence_lengths. The metadata
            # producer refreshes it after device-side overlap correction.
            sequence_lengths = meta.helix_global_kv_lens
            if sequence_lengths is None:
                raise RuntimeError("Helix MLA requires global KV lengths.")
            cp_rank = int(meta.mapping.cp_rank)
        seq_lens = self._get_sequence_lengths(sequence_lengths, batch_size)
        cp_world, cp_interleave_size = self._mla_cp_geometry(meta)
        stats = params.fwd.softmax_stats_tensor
        params.fwd.softmax_stats_is_lse = stats is not None
        if stats is not None:
            stats = params.fwd.softmax_stats.view(batch_size, seq_len_q, attn.num_heads)
        caller_workspace = params.workspace.reshape(-1).view(torch.uint8)
        wrapper = self._get_or_plan_mla_decode_wrapper(
            caller_workspace,
            batch_size=batch_size,
            num_heads=attn.num_heads,
            kv_lora_rank=int(attn.kv_lora_rank),
            qk_rope_head_dim=int(attn.qk_rope_head_dim),
            page_size=params.tokens_per_block,
            max_q_len=seq_len_q,
            max_kv_len=max_seq_len,
            q_dtype=query.dtype,
            kv_dtype=kv_cache.dtype,
            output_dtype=output.dtype,
            mask_type=mask_type,
            lse_mode="base2" if stats is not None else "none",
            cp_world=cp_world,
            cp_interleave_size=cp_interleave_size,
        )
        wrapper.run(
            query,
            kv_cache,
            block_tables=fixed_block_tables,
            seq_lens_kv=seq_lens,
            out=output,
            softmax_scale=bmm1_scale,
            output_scale=bmm2_scale,
            lse=stats,
            cp_rank=cp_rank,
            validate=False,
        )


__all__ = ["PrimsTSFmha"]
