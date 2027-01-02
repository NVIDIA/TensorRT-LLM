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

"""Opt-in BF16 FlashAttention-4 for packed, full-attention vision segments.

Enable with ``TLLM_FMHA_LIBS=+flash_attn4_context``. Unsupported layers and
requests retain the normal FMHA fallback. This library adds no quantization.
"""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.functional import PositionEmbeddingType

from ..interface import AttentionForwardArgs, AttentionInputType, PredefinedAttentionMask
from .flash_attn4_kernels import fa4_arch_supported, fa4_forward
from .interface import Fmha, FmhaPhase
from .registry import fmha_lib

if TYPE_CHECKING:
    from ..trtllm import TrtllmAttention, TrtllmAttentionMetadata


class _Fa4ContextInputs(NamedTuple):
    """Request properties that separate FA4 and its fallback selections."""

    attention_input_type: AttentionInputType
    query_dtype: torch.dtype
    key_dtype: torch.dtype | None
    value_dtype: torch.dtype | None
    full_window: bool
    has_window_ends: bool
    optional_operand_flags: tuple[bool, ...]
    is_cuda_graph: bool
    layout_supported: bool
    uses_kv_cache: bool
    enable_helix: bool
    qk_fp8_per_tensor: bool
    v_fp8_per_tensor: bool
    vc_attention: bool
    sage_qk_dtype: torch.dtype | None


def _optional_operand_flags(args: AttentionForwardArgs) -> tuple[bool, ...]:
    """Keep distinct optional inputs and outputs separate for fallback selection.

    Args:
        args: Forward arguments whose optional tensors affect backend selection.
    """
    return (
        args.softmax_stats_tensor is not None,
        args.output_gate is not None,
        args.out_scale is not None,
        args.out_scale_sf is not None,
        args.output_fp8 is not None,
        args.gated_out_scale is not None,
        args.quant_q_buffer is not None,
        args.quant_scale_qkv is not None,
        args.cross_kv is not None,
        args.latent_cache is not None,
        args.attention_sinks is not None,
        args.relative_attention_bias is not None,
        args.kv_append is not None,
    )


def _uses_kv_cache(metadata: TrtllmAttentionMetadata) -> bool:
    return metadata.kv_cache_manager is not None or (
        metadata.kv_cache_params is not None and metadata.kv_cache_params.use_cache
    )


def _full_window(metadata: TrtllmAttentionMetadata, args: AttentionForwardArgs) -> bool:
    # TrtllmAttention resolves an unspecified window to max_seq_len before dispatch.
    window = args.attention_window_size
    return window is None or window >= metadata.max_seq_len


def _aligned_rows(x: torch.Tensor, device: torch.device, tokens: int, width: int) -> bool:
    """Check the 16-byte start address and stride of each BF16 row."""
    return (
        x.device == device
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and x.size(0) >= tokens
        and x.size(1) == width
        and x.stride(1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
    )


def _layout_supported(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    output: torch.Tensor | None,
    metadata: TrtllmAttentionMetadata,
    width: int,
) -> bool:
    """Check host lengths, aligned BF16 input rows and contiguous BF16 output.

    Args:
        q: Query rows or packed QKV rows.
        k: Separate key rows, if present.
        v: Separate value rows, if present.
        output: Destination rows for the attention result.
        metadata: Token count and host segment lengths.
        width: Number of features per projection on this rank.
    """
    lengths = metadata.seq_lens
    if lengths is None or lengths.device.type != "cpu" or not q.is_cuda:
        return False
    device, tokens = q.device, metadata.num_tokens
    if k is None and v is None:
        if not _aligned_rows(q, device, tokens, 3 * width):
            return False
    elif (
        k is None
        or v is None
        or not _aligned_rows(q, device, tokens, width)
        or not _aligned_rows(k, device, tokens, width)
        or not _aligned_rows(v, device, tokens, width)
    ):
        return False
    return (
        output is not None
        and output.device == device
        and output.dtype == torch.bfloat16
        and output.ndim == 2
        and output.size(0) >= tokens
        and output.size(1) == width
        and output.is_contiguous()
        and output.data_ptr() % 16 == 0
    )


class _ContextCopySite(device_copy.CopySiteEnum):
    OFFSETS = ("flash_attn4_context.offsets", device_copy.Direction.H2D)


def _context_offsets(
    metadata: TrtllmAttentionMetadata, lengths: list[int], device: torch.device
) -> torch.Tensor:
    """Reuse the encoder's GPU offsets or build them once for all layers in this step."""
    cu = metadata.cu_q_seqlens
    if (
        cu is not None
        and cu.device == device
        and cu.dtype == torch.int32
        and cu.shape == (len(lengths) + 1,)
        and cu.is_contiguous()
    ):
        return cu

    # Encoder-only forwards can reuse metadata with different segment boundaries.
    key = (device, tuple(lengths))
    caches = metadata.fmha_step_caches
    cu = caches.get("flash_attn4_context", {}).get(key)
    if cu is None:
        offsets = torch.tensor(
            list(accumulate(lengths, initial=0)),
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        cu = torch.empty_like(offsets, device=device)
        device_copy.copy(_ContextCopySite.OFFSETS, cu, offsets)
        caches["flash_attn4_context"] = {key: cu}
    return cu


@fmha_lib("flash_attn4_context")
class FlashAttn4ContextFmha(Fmha):
    """Eager BF16 vision attention without a KV cache on SM103 (B300/GB300), head dimension 72."""

    @classmethod
    def _is_available(cls, attn: TrtllmAttention) -> bool:
        if not fa4_arch_supported(supported_sms=(103,)):
            return False
        return (
            not attn.is_mla_enable
            and getattr(attn, "sparse_params", None) is None
            and attn.head_dim == 72
            and attn.num_heads == attn.num_kv_heads == 16
            and PositionEmbeddingType(attn.position_embedding_type)
            == PositionEmbeddingType.learned_absolute
            and fa4_forward() is not None
        )

    def request_selection_key(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> _Fa4ContextInputs | None:
        """Key context-only calls on layout and optional operands, including distinct fallbacks."""
        if metadata.num_contexts == 0 or metadata.num_generations != 0:
            return None
        full_window = _full_window(metadata, forward_args)
        extras = _optional_operand_flags(forward_args)
        attn = self.attn
        return _Fa4ContextInputs(
            attention_input_type=forward_args.attention_input_type,
            query_dtype=q.dtype,
            key_dtype=k.dtype if k is not None else None,
            value_dtype=v.dtype if v is not None else None,
            full_window=full_window,
            has_window_ends=forward_args.variable_window_token_ends is not None,
            optional_operand_flags=extras,
            is_cuda_graph=metadata.is_cuda_graph,
            layout_supported=(
                not metadata.is_cuda_graph
                and full_window
                and not any(extras)
                and _layout_supported(
                    q, k, v, forward_args.output, metadata, attn.num_heads * attn.head_dim
                )
            ),
            uses_kv_cache=_uses_kv_cache(metadata),
            enable_helix=getattr(metadata, "enable_helix", False),
            qk_fp8_per_tensor=forward_args.qk_fp8_per_tensor,
            v_fp8_per_tensor=forward_args.v_fp8_per_tensor,
            vc_attention=forward_args.vc_attention,
            sage_qk_dtype=forward_args.sage_attn_qk_dtype,
        )

    def _is_supported(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
        *,
        phase: FmhaPhase | None = None,
    ) -> bool:
        if (
            phase == FmhaPhase.GENERATION
            or metadata.is_cuda_graph
            or metadata.num_contexts == 0
            or metadata.num_generations != 0
            or _uses_kv_cache(metadata)
            or metadata.use_spec_decoding
            or getattr(metadata, "enable_helix", False)
            or forward_args.attention_input_type == AttentionInputType.generation_only
            or forward_args.attention_mask != PredefinedAttentionMask.FULL
        ):
            return False
        if not _full_window(metadata, forward_args):
            return False
        if (
            forward_args.output_sf is not None
            or forward_args.attention_mask_data is not None
            or any(_optional_operand_flags(forward_args))
        ):
            return False
        sparse = forward_args.sparse_runtime_params
        if (
            forward_args.sage_attn_qk_dtype is not None
            or sparse.threshold_scale_factor_prefill
            or sparse.threshold_scale_factor_decode
        ):
            return False
        width = self.attn.num_heads * self.attn.head_dim
        return _layout_supported(q, k, v, forward_args.output, metadata, width)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: TrtllmAttentionMetadata,
        forward_args: AttentionForwardArgs,
    ) -> None:
        attn = self.attn
        heads, dim = attn.num_heads, attn.head_dim
        tokens = metadata.num_tokens
        output, seq_lens = forward_args.output, metadata.seq_lens
        assert output is not None and seq_lens is not None
        lengths = seq_lens[: metadata.num_contexts].tolist()
        min_length = min(lengths, default=-1)
        if len(lengths) != metadata.num_contexts or min_length < 0 or sum(lengths) != tokens:
            raise ValueError("FlashAttention-4 context requires valid packed segment lengths")
        if not tokens:
            return
        if k is None:
            q, k, v = q[:tokens].split(heads * dim, dim=-1)
        else:
            assert v is not None
            q, k, v = q[:tokens], k[:tokens], v[:tokens]
        fwd = fa4_forward()
        if fwd is None:
            raise RuntimeError("FlashAttention-4 became unavailable after FMHA selection")
        scale = 1.0 / (dim**0.5 * attn.q_scaling)
        if min_length * len(lengths) == tokens:
            dense_shape = (len(lengths), min_length, heads, dim)
            fwd(
                q.view(dense_shape),
                k.view(dense_shape),
                v.view(dense_shape),
                softmax_scale=scale,
                causal=False,
                out=output[:tokens].view(dense_shape),
            )
            return

        # Encoder self-attention uses the same segment boundaries for Q and KV.
        cu = _context_offsets(metadata, lengths, q.device)
        max_length = max(lengths)
        packed_shape = (tokens, heads, dim)
        fwd(
            q.view(packed_shape),
            k.view(packed_shape),
            v.view(packed_shape),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max_length,
            max_seqlen_k=max_length,
            softmax_scale=scale,
            causal=False,
            out=output[:tokens].view(packed_shape),
        )
