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

import contextlib
import contextvars
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Optional, cast

import torch

from tensorrt_llm._torch.attention.backends.cpp_schema import cpp_field
from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
    CustomAttentionMask,
    PredefinedAttentionMask,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType

from .cache_key import FmhaCacheKeySpec, has_both_phases
from .interface import Fmha
from .utils import (
    MAX_KV_POOL_INDEX,
    get_current_kv_pool_growth_bound_bytes,
    kv_pool_rebalance_enabled,
)

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


@dataclass(slots=True)
class FmhaParams:
    """Phase inputs with exactly one of packed QKV or a separate query tensor.

    MLA and prepared decode use ``query_input`` with ``is_fused_qkv=False``.

    This class also defines the native schema. Device token/sequence tensors are
    phase-local views; host tensors, block offsets and FP4 scaling factors remain
    whole-batch and native accessors apply ``seq_offset`` / ``token_offset``.
    """

    attn: "TrtllmAttention"
    meta: "TrtllmAttentionMetadata"
    fwd: AttentionForwardArgs
    workspace: torch.Tensor
    qkv_input: Optional[torch.Tensor] = None
    query_input: Optional[torch.Tensor] = None
    key_input: Optional[torch.Tensor] = None
    value_input: Optional[torch.Tensor] = None
    output: Optional[torch.Tensor] = None
    sequence_lengths: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    context_lengths: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    # Compatibility callers can provide totals when their past lengths omit new tokens.
    host_total_kv_lens: Optional[torch.Tensor] = None
    input_seq_length: int = 0
    max_past_kv_length: int = 0
    max_attention_window_size: int = 0
    cyclic_attention_window_size: int = 0
    num_tokens: int = 0
    seq_offset: int = 0
    # First query token of this phase on the axis of the q handed to the
    # library, which covers the whole batch only where both phases share one
    # tensor. The phase tensors above are already sliced by it; a library that
    # indexes a separate per-token input, such as a sparse block table, needs
    # it to take the matching slice.
    token_offset: int = 0
    tokens_per_block: int = 64
    kv_factor: int = 0
    total_num_blocks: int = 0
    # Number of sequence rows in the active phase.
    batch_size: int = 0
    # Number of logical requests in the active phase.
    num_requests: int = 0
    use_spec_decoding: bool = False
    # Metadata retains these buffers between steps. Only an active generation
    # phase exposes them to native preprocessing, which also tests pointer presence.
    spec_decoding_generation_lengths: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    spec_decoding_position_offsets: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    spec_decoding_packed_mask: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    spec_decoding_bl_tree_mask_offset: Optional[torch.Tensor] = cpp_field(dtype=torch.int64)
    spec_decoding_bl_tree_mask: Optional[torch.Tensor] = cpp_field(dtype=torch.uint32)
    spec_bl_tree_first_sparse_mask_offset_kv: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    is_cross: bool = False
    # Generation tokens of the batch this context phase belongs to, so the native op can
    # reserve the generation phase's workspace before the first launch. Zero for a
    # generation phase or a context-only batch.
    num_gen_tokens: int = 0
    # This layer's index within its KV-cache manager, from `attn.get_local_layer_idx(meta)`.
    local_layer_idx: int = 0
    # A prepared query is [tokens, heads, head_dim] with RoPE applied and K/V already cached.
    # Its heads may include folded draft tokens. FP8 queries default to the output's activation
    # dtype unless the caller supplies the unquantized input dtype.
    is_prepared_query: bool = False
    activation_dtype: Optional[DataType] = None
    # Optional caller-owned semaphores for a prepared launch. Otherwise the native op owns them.
    multi_ctas_kv_counter: Optional[torch.Tensor] = cpp_field(dtype=torch.int32)
    # Upper bound on segment requests times folded heads, for preallocating counters and stats.
    max_num_segment_rows: int = 0
    # Minimum number of KV splits per (sequence, KV head). Zero keeps the device default.
    min_kv_splits: int = 0


def get_spec_decoding_position_offsets(
    metadata: "TrtllmAttentionMetadata",
) -> Optional[torch.Tensor]:
    """Return the active int32 offsets as a zero-copy [requests, query width] view."""
    if not (metadata.is_spec_decoding_enabled and metadata.use_spec_decoding):
        return None
    offsets = metadata.spec_decoding_position_offsets
    if offsets is not None and offsets.dim() == 1:
        if not metadata.is_sm_version_trtllm_gen_kernel(sm=get_sm_version()):
            # Hopper offsets use the current compact query width, which can be
            # smaller than the persistent buffer's capacity.
            query_len = metadata.spec_decoding_query_len
            if query_len <= 0:
                raise ValueError(
                    "1-D speculative position offsets require a positive query length."
                )
            offsets = offsets[: metadata.max_num_requests * query_len].view(
                metadata.max_num_requests, query_len
            )
        else:
            offsets = offsets.view(metadata.max_num_requests, -1)
    return offsets


def _host_max(t: torch.Tensor, start: int, end: int) -> int:
    """``int(t[start:end].max())``, read through NumPy for a CPU tensor."""
    if t.is_cpu:
        return int(t.numpy()[start:end].max())
    return int(t[start:end].max())


def _generation_kv_bound(
    host_max: int,
    max_seq_len: Optional[int],
    input_seq_length: int,
    attention_window_size: Optional[int] = None,
) -> int:
    """The bound a generation call passes as ``max_past_kv_length``.

    A CUDA graph bakes this bound at capture. The single-token decode kernel sizes its shared
    memory from it and indexes that memory with the device lengths of every replay, but the draft
    loop of a one-model drafter appends tokens beyond the dummy requests of a capture. Inside
    ``bound_capture_by_max_seq_len``, raise it during a capture to the longest past length before
    this call's query tokens: the cache's longest sequence, or the layer's attention window when
    that is shorter, less the call's ``input_seq_length``. That keeps ``max_past_kv_length + 1``
    within the window. Any other call keeps the host maximum.
    """
    if (
        max_seq_len is not None
        and _BOUND_CAPTURE.get()
        and torch.cuda.is_current_stream_capturing()
    ):
        longest = int(max_seq_len)
        if attention_window_size:
            longest = min(longest, int(attention_window_size))
        return max(host_max, longest - input_seq_length)
    return host_max


_BOUND_CAPTURE = contextvars.ContextVar("fmha_bound_capture_by_max_seq_len", default=False)


@contextlib.contextmanager
def bound_capture_by_max_seq_len():
    """Bound the generation calls of a CUDA graph capture by ``max_seq_len`` (see ``_generation_kv_bound``).

    The one-model drafters whose draft loop advances the host KV lengths need this. Any other
    capture keeps the bound of the dummy requests.
    """
    token = _BOUND_CAPTURE.set(True)
    try:
        yield
    finally:
        _BOUND_CAPTURE.reset(token)


def _capture_max_seq_len(metadata: "TrtllmAttentionMetadata") -> Optional[int]:
    """``metadata.max_seq_len`` inside ``bound_capture_by_max_seq_len``, else None."""
    return metadata.max_seq_len if _BOUND_CAPTURE.get() else None


def _host_sum(t: torch.Tensor, start: int, end: int) -> int:
    """``int(t[start:end].sum())``, read through NumPy for a CPU tensor."""
    if t.is_cpu:
        return int(t.numpy()[start:end].sum(dtype="int64"))
    return int(t[start:end].sum())


def _context_max_lens(metadata: "TrtllmAttentionMetadata") -> tuple[int, int]:
    """``(max_q_len, max_kv_len)`` of the step's context requests, cached on metadata when available."""
    cached_fn = getattr(type(metadata), "context_max_lens", None)
    if cached_fn is not None:
        return cached_fn(metadata)
    num_contexts = metadata.num_contexts
    return (
        _host_max(metadata.prompt_lens_cpu_runtime, 0, num_contexts),
        _host_max(metadata.kv_lens_runtime, 0, num_contexts),
    )


def _generation_max_kv_len(metadata: "TrtllmAttentionMetadata") -> int:
    """Maximum KV length of the step's generation requests, cached on metadata when available."""
    cached_fn = getattr(type(metadata), "generation_max_kv_len", None)
    if cached_fn is not None:
        return cached_fn(metadata)
    seq_offset = metadata.num_contexts
    return _host_max(metadata.kv_lens_runtime, seq_offset, seq_offset + metadata.num_generations)


def _leading_rows(t: torch.Tensor, n: int) -> torch.Tensor:
    """``t[:n]``; ``t`` itself when it has n rows."""
    return t if t.shape[0] == n else t[:n]


def _kv_rows(t: torch.Tensor, num_ctx_tokens: int, kv_row_total: int | None) -> torch.Tensor:
    """Keep a full-KV span; otherwise limit dense input to the context prefix."""
    if kv_row_total is not None and t.shape[0] == kv_row_total:
        return t
    return _leading_rows(t, num_ctx_tokens)


class PhasedFmha(Fmha):
    """FMHA helper for paged-KV libraries that split work by request phase."""

    REQUIRES_PAGED_KV = True
    # Required by backends that construct tensor views over the KV pool.
    NEEDS_BLOCK_EXTENT = True
    # Whether the manager may serve the generation rows of a mixed batch with this
    # library while a phased library that supports the whole batch (e.g. the thop op)
    # serves the context requests; see ``FmhaManager._select_non_mla``. Opt-in per
    # library so that the selection of every other library is unchanged.
    pairs_with_whole_batch_context: ClassVar[bool] = False
    # Whether the library serves only generation rows that all carry the same number of query
    # tokens; FmhaManager then keys its selection cache on that (``generation_rows_uniform``).
    requires_uniform_generation_rows: ClassVar[bool] = False

    def cache_key_spec(self) -> tuple[FmhaCacheKeySpec, ...]:
        """Keep the default key safe for phased libraries that use the capability flags."""
        specs = super().cache_key_spec()
        if self.requires_uniform_generation_rows:
            from .combined import generation_rows_uniform_key

            specs += (FmhaCacheKeySpec(generation_rows_uniform_key),)
        if self.pairs_with_whole_batch_context:
            specs += (FmhaCacheKeySpec(self._mixed_generation_choice),)
        return specs

    def _mixed_generation_choice(
        self, q: torch.Tensor, metadata: "TrtllmAttentionMetadata", args: AttentionForwardArgs
    ) -> bool:
        return not has_both_phases(metadata, args) or self.serves_mixed_generation_rows(metadata)

    def serves_mixed_generation_rows(self, metadata: "TrtllmAttentionMetadata") -> bool:
        """Per-step choice of a library paired with a whole-batch context library: whether it
        should serve this mixed batch's generation rows. A custom cache spec must cover
        changes to this decision. Use only host data."""
        return True

    def __init__(self, attn: "TrtllmAttention"):
        super().__init__(attn)
        self.kv_factor = 1 if attn.is_mla_enable else 2
        self.generation_out_head_size = attn.out_head_size(is_gen_only=True)
        self.context_out_head_size = attn.out_head_size(is_gen_only=False)
        self._v1_total_num_blocks_cache: Optional[tuple[object, int, int]] = None

    # (weak manager, layer, pages): the V2 growth bound in pages, constant per manager
    # and layer. Weak, so a shut-down manager (the KV-cache estimation one) is not kept
    # alive by an instance that is not called again. On the class for instances built
    # without running __init__.
    _v2_growth_bound_cache: Optional[tuple["weakref.ReferenceType[KVCacheManagerV2]", int, int]] = (
        None
    )

    def _get_total_num_blocks(
        self,
        meta: "TrtllmAttentionMetadata",
    ) -> int:
        kv_cache_manager = meta.kv_cache_manager
        if kv_cache_manager is None:
            return 0

        local_layer_idx = self.attn.local_layer_idx
        if local_layer_idx is None:
            local_layer_idx = self.attn.get_local_layer_idx(meta)

        # Views can address a different page size and pool root than their
        # owning manager, so its physical pool bound cannot be reused.
        view_bound = getattr(kv_cache_manager, "get_attention_op_num_blocks", None)
        if view_bound is not None:
            return int(view_bound(local_layer_idx))

        if isinstance(kv_cache_manager, KVCacheManagerV2):
            # Kernels bound page reads by this extent and decode CUDA graphs capture it,
            # while KV pool rebalancing grows pools in place after capture. With
            # rebalancing the current page bound would cut off the pages a later grow
            # adds, so return a bound no pool can outgrow. Without it the pools keep
            # their startup size and the current bound is exact.
            impl = kv_cache_manager.impl
            upper_bound = int(impl.get_page_index_upper_bound(local_layer_idx, Role.KEY))
            if kv_pool_rebalance_enabled(kv_cache_manager):
                # This runs for every layer on each eager step, so the growth bound
                # (fixed per manager and layer) is cached: the branch makes one binding
                # call, as before the bound existed.
                cached = self._v2_growth_bound_cache
                if (
                    cached is not None
                    and cached[0]() is kv_cache_manager
                    and cached[1] == local_layer_idx
                ):
                    stable = cached[2]
                else:
                    stride = int(impl.get_page_stride(local_layer_idx, Role.KEY))
                    stable = get_current_kv_pool_growth_bound_bytes() // stride
                    self._v2_growth_bound_cache = (
                        weakref.ref(kv_cache_manager),
                        local_layer_idx,
                        stable,
                    )
                upper_bound = max(upper_bound, stable)
            if kv_cache_manager._use_per_layer_page_tables:
                # Per-layer tables include the layer offset and address the pool root.
                converter = impl.get_page_index_converter(local_layer_idx, Role.KEY)
                upper_bound += converter.layer_offset * converter.expansion
            return min(MAX_KV_POOL_INDEX, int(upper_bound))
        if not isinstance(kv_cache_manager, KVCacheManager):
            raise TypeError(f"Unsupported KV cache manager: {type(kv_cache_manager).__name__}.")

        # KVCacheManager V1 compatibility path.
        cached_v1_extent = self._v1_total_num_blocks_cache
        if (
            cached_v1_extent is not None
            and cached_v1_extent[0] is kv_cache_manager
            and cached_v1_extent[1] == local_layer_idx
        ):
            return cached_v1_extent[2]

        pool_mapping = meta.host_kv_cache_pool_mapping
        if pool_mapping is None or pool_mapping.ndim != 2 or pool_mapping.shape[1] < 2:
            raise RuntimeError("KV-cache pool mapping must have shape [num_layers, >=2].")
        if not 0 <= local_layer_idx < pool_mapping.shape[0]:
            raise RuntimeError(
                f"Local layer index {local_layer_idx} is outside the KV-cache pool mapping."
            )

        pool_index = int(pool_mapping[local_layer_idx, 0])
        layer_index_in_pool = int(pool_mapping[local_layer_idx, 1])
        layers_in_pool = int((pool_mapping[:, 0] == pool_index).sum())
        if not 0 <= layer_index_in_pool < layers_in_pool:
            raise RuntimeError(
                f"Layer index {layer_index_in_pool} is outside KV-cache pool {pool_index} "
                f"with {layers_in_pool} layers."
            )

        blocks_in_pool = int(kv_cache_manager.impl.get_primary_pool_data(local_layer_idx).shape[0])
        total_num_blocks = (blocks_in_pool * layers_in_pool - layer_index_in_pool) * self.kv_factor
        self._v1_total_num_blocks_cache = (
            kv_cache_manager,
            local_layer_idx,
            total_num_blocks,
        )
        return total_num_blocks

    def prepare_workspace(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
    ) -> None:
        pass

    def _out_tensor(
        self,
        output: torch.Tensor,
        num_tokens: int,
        is_gen_only: bool,
        fused_epilogue: bool,
    ) -> torch.Tensor:
        """The call's output as the [num_tokens, heads, head size] view the phases write."""
        if fused_epilogue:
            # DSv4 owns a contiguous [groups, tokens, K] output buffer for each phase.
            return output
        out_head_size = self.generation_out_head_size if is_gen_only else self.context_out_head_size
        if output.dtype == torch.uint8:
            # NVFP4 stores two output values in each byte.
            out_head_size //= 2
        return output.view(num_tokens, self.attn.num_heads, out_head_size)

    def _shared_params(
        self,
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
        total_num_blocks: int,
        num_gen_tokens: int = 0,
    ) -> FmhaParams:
        """FmhaParams with the fields of the call that both phases share.

        ``total_num_blocks`` is ``_get_total_num_blocks(metadata)``, or 0 without NEEDS_BLOCK_EXTENT;
        ``num_gen_tokens`` the call's generation tokens (0 without a generation phase).
        """
        attn = self.attn
        attention_window_size = forward_args.attention_window_size
        cache_indirection = metadata.cache_indirection
        max_attention_window_size = (
            attention_window_size
            if metadata.beam_width == 1
            else (
                cache_indirection.size(2)
                if cache_indirection is not None
                else attention_window_size
            )
        )
        tokens_per_block = (
            metadata.tokens_per_block if metadata.tokens_per_block is not None else 64
        )
        local_layer_idx = attn.local_layer_idx
        if local_layer_idx is None:
            local_layer_idx = attn.get_local_layer_idx(metadata)
        return FmhaParams(
            attn=attn,
            meta=metadata,
            fwd=forward_args,
            workspace=workspace,
            max_attention_window_size=max_attention_window_size,
            cyclic_attention_window_size=attention_window_size,
            tokens_per_block=tokens_per_block,
            kv_factor=self.kv_factor,
            total_num_blocks=total_num_blocks,
            is_cross=metadata.is_cross,
            num_gen_tokens=num_gen_tokens,
            local_layer_idx=local_layer_idx,
        )

    def context_params(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
        total_num_blocks: int,
        max_q_len: int,
        max_kv_len: int,
        num_gen_tokens: int = 0,
    ) -> FmhaParams:
        """FmhaParams of the context phase of a call (forward() and NativeFmha._is_supported()).

        Args:
            q, k, v: The call's inputs [num_tokens, ...], context tokens first; k / v None with fused QKV.
                MLA calls contain only one phase; expanded context K/V may include a cached prefix
                or chunk whose row count differs from Q.
            metadata: The context phase is its first num_contexts sequences and num_ctx_tokens tokens.
            forward_args: The call's arguments; its output [num_tokens, ...] is written.
            workspace: The call's attention workspace.
            total_num_blocks: _get_total_num_blocks(metadata), or 0 without NEEDS_BLOCK_EXTENT.
            max_q_len: Largest prompt length of the context sequences.
            max_kv_len: Largest KV length of the context sequences.
            num_gen_tokens: Generation tokens of the call (0 without a generation phase).
        """
        num_seqs = metadata.num_contexts
        num_ctx_tokens = metadata.num_ctx_tokens
        params = self._shared_params(
            metadata, forward_args, workspace, total_num_blocks, num_gen_tokens
        )
        fused_epilogue = forward_args.enable_dsv4_epilogue_fusion
        out_tensor = self._out_tensor(forward_args.output, q.shape[0], False, fused_epilogue)
        phase_input = _leading_rows(q, num_ctx_tokens)
        params.qkv_input = phase_input if forward_args.is_fused_qkv else None
        params.query_input = None if forward_args.is_fused_qkv else phase_input
        if self.attn.is_mla_enable:
            # An expanded MLA prefix or KV chunk can be longer than its Q span.
            params.key_input = k
            params.value_input = v
        elif k is not None or v is not None:
            kv_row_total = (
                _host_sum(metadata.kv_lens_runtime, 0, num_seqs)
                if metadata.kv_lens_runtime is not None
                else None
            )
            params.key_input = _kv_rows(k, num_ctx_tokens, kv_row_total) if k is not None else None
            params.value_input = (
                _kv_rows(v, num_ctx_tokens, kv_row_total) if v is not None else None
            )
        else:
            params.key_input = None
            params.value_input = None
        params.output = out_tensor if fused_epilogue else _leading_rows(out_tensor, num_ctx_tokens)
        params.sequence_lengths = metadata.kv_lens_cuda_runtime
        params.context_lengths = metadata.prompt_lens_cuda_runtime
        params.max_past_kv_length = max_kv_len
        params.num_tokens = num_ctx_tokens
        params.seq_offset = 0
        params.token_offset = 0
        params.input_seq_length = max_q_len
        params.batch_size = num_seqs
        params.num_requests = num_seqs
        return params

    def generation_params(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
        workspace: torch.Tensor,
        total_num_blocks: int,
        num_gen_tokens: int,
        params: Optional[FmhaParams] = None,
    ) -> FmhaParams:
        """FmhaParams of the generation phase of a call.

        Args:
            q, k, v: The call's inputs [num_tokens, ...], context tokens first; k / v None with fused QKV.
            metadata: The generation phase is its num_generations sequences after the num_contexts ones.
            forward_args: The call's arguments; its output [num_tokens, ...] is written.
            workspace: The call's attention workspace.
            total_num_blocks: _get_total_num_blocks(metadata), or 0 without NEEDS_BLOCK_EXTENT.
            num_gen_tokens: Generation tokens of the call.
            params: The call's context-phase params to fill in place, or None for new ones.
        """
        if params is None:
            params = self._shared_params(
                metadata, forward_args, workspace, total_num_blocks, num_gen_tokens
            )
        num_tokens = q.shape[0]
        is_gen_only = forward_args.attention_input_type == AttentionInputType.generation_only
        fused_epilogue = forward_args.enable_dsv4_epilogue_fusion
        out_tensor = self._out_tensor(forward_args.output, num_tokens, is_gen_only, fused_epilogue)
        is_fused_qkv = forward_args.is_fused_qkv
        seq_offset = metadata.num_contexts
        token_offset = 0 if is_gen_only else metadata.num_ctx_tokens
        num_seqs = metadata.num_generations

        input_seq_length = num_gen_tokens // num_seqs if num_seqs > 0 else 1
        max_past_kv_len = _generation_kv_bound(
            _generation_max_kv_len(metadata),
            _capture_max_seq_len(metadata),
            input_seq_length,
            getattr(forward_args, "attention_window_size", None),
        )

        params.use_spec_decoding = metadata.is_spec_decoding_enabled and metadata.use_spec_decoding
        if params.use_spec_decoding:
            params.spec_decoding_generation_lengths = metadata.spec_decoding_generation_lengths
            params.spec_decoding_position_offsets = get_spec_decoding_position_offsets(metadata)
            params.spec_decoding_packed_mask = metadata.spec_decoding_packed_mask
            params.spec_decoding_bl_tree_mask_offset = metadata.spec_decoding_bl_tree_mask_offset
            params.spec_decoding_bl_tree_mask = metadata.spec_decoding_bl_tree_mask
            params.spec_bl_tree_first_sparse_mask_offset_kv = (
                metadata.spec_bl_tree_first_sparse_mask_offset_kv
            )

        phase_input = q[token_offset : token_offset + num_gen_tokens]
        params.qkv_input = phase_input if is_fused_qkv else None
        params.query_input = None if is_fused_qkv else phase_input
        params.key_input = (
            k[token_offset : token_offset + num_gen_tokens] if k is not None else None
        )
        params.value_input = (
            v[token_offset : token_offset + num_gen_tokens] if v is not None else None
        )
        params.output = (
            out_tensor
            if fused_epilogue
            else out_tensor[token_offset : token_offset + num_gen_tokens]
        )
        params.sequence_lengths = metadata.kv_lens_cuda_runtime[seq_offset:]
        params.context_lengths = metadata.prompt_lens_cuda_runtime[
            seq_offset : seq_offset + num_seqs
        ]
        params.max_past_kv_length = max_past_kv_len
        params.num_tokens = num_gen_tokens
        params.seq_offset = seq_offset
        params.token_offset = token_offset
        params.input_seq_length = input_seq_length
        params.batch_size = num_seqs
        params.num_requests = num_seqs // metadata.beam_width
        return params

    def forward(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: "TrtllmAttentionMetadata",
        forward_args: AttentionForwardArgs,
    ) -> None:
        attn = self.attn
        output = forward_args.output
        if output is None:
            raise RuntimeError(f"{type(self).__name__} requires output.")
        if self.REQUIRES_PAGED_KV and metadata.kv_cache_block_offsets is None:
            raise RuntimeError(f"{type(self).__name__} requires paged KV cache.")

        workspace = cast(torch.Tensor, metadata.effective_workspace)

        num_tokens = q.size(0)
        attention_input_type = forward_args.attention_input_type
        is_gen_only = attention_input_type == AttentionInputType.generation_only

        num_contexts = metadata.num_contexts
        num_ctx_tokens = metadata.num_ctx_tokens
        num_generations = metadata.num_generations
        has_context = num_contexts > 0 and not is_gen_only
        has_generation = (
            num_generations > 0 and attention_input_type != AttentionInputType.context_only
        )
        fused_epilogue = forward_args.enable_dsv4_epilogue_fusion
        if fused_epilogue and has_context and has_generation:
            raise ValueError("DSv4 fused epilogue requires separate context and generation calls.")
        num_gen_tokens = num_tokens if is_gen_only else num_tokens - num_ctx_tokens
        if num_gen_tokens < 0:
            raise RuntimeError(
                f"Invalid FMHA token counts: num_tokens={num_tokens}, "
                f"num_ctx_tokens={num_ctx_tokens}, attention_input_type={attention_input_type}."
            )

        self.prepare_workspace(
            q,
            k,
            v,
            metadata,
            forward_args,
            workspace,
        )

        total_num_blocks = self._get_total_num_blocks(metadata) if self.NEEDS_BLOCK_EXTENT else 0
        phase_num_gen_tokens = num_gen_tokens if has_generation else 0

        params = None
        if has_context:
            max_q_len, max_kv_len = _context_max_lens(metadata)
            params = self.context_params(
                q,
                k,
                v,
                metadata,
                forward_args,
                workspace,
                total_num_blocks,
                max_q_len=max_q_len,
                max_kv_len=max_kv_len,
                num_gen_tokens=phase_num_gen_tokens,
            )
            if attn.is_mla_enable:
                self.run_mla_context(params)
            else:
                self.run_context(params)

        if has_generation:
            params = self.generation_params(
                q,
                k,
                v,
                metadata,
                forward_args,
                workspace,
                total_num_blocks,
                num_gen_tokens,
                params,
            )
            if attn.is_mla_enable:
                self.run_mla_generation(params)
            else:
                # The custom mask covers only the context portion of a mixed batch.
                if (
                    not metadata.is_cross
                    and params.fwd.attention_mask == CustomAttentionMask.CUSTOM
                ):
                    params.fwd.attention_mask = PredefinedAttentionMask.CAUSAL
                    params.fwd.attention_mask_data = None
                self.run_generation(params)

    def run_context(self, params: FmhaParams) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support context attention.")

    def run_generation(self, params: FmhaParams) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support generation attention.")

    def run_mla_context(self, params: FmhaParams) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support MLA context attention.")

    def run_mla_generation(self, params: FmhaParams) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} does not support MLA generation attention."
        )

    @classmethod
    def serves(cls, is_mla: bool, is_gen: bool) -> bool:
        """Whether the library overrides the ``run_*`` method of this attention variant and phase."""
        name = f"run_{'mla_' if is_mla else ''}{'generation' if is_gen else 'context'}"
        return getattr(cls, name) is not getattr(PhasedFmha, name)
