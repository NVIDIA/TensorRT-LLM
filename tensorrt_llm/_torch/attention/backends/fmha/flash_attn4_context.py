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

from typing import TYPE_CHECKING

import torch

from tensorrt_llm.functional import PositionEmbeddingType

from ..interface import AttentionForwardArgs, AttentionInputType, PredefinedAttentionMask
from .flash_attn4_kernels import fa4_arch_supported, fa4_forward
from .interface import Fmha, FmhaPhase
from .registry import fmha_lib

if TYPE_CHECKING:
    from ..trtllm import TrtllmAttention, TrtllmAttentionMetadata


@fmha_lib("flash_attn4_context")
class FlashAttn4ContextFmha(Fmha):
    """Eager no-KV BF16 vision attention for the B300 head-dimension-72 path."""

    # Tensor layouts and optional outputs can change between calls with the same cache key.
    key_request_support = True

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
            or metadata.kv_cache_manager is not None
            or metadata.use_spec_decoding
            or getattr(metadata, "enable_helix", False)
            or (metadata.kv_cache_params is not None and metadata.kv_cache_params.use_cache)
            or forward_args.attention_input_type == AttentionInputType.generation_only
            or forward_args.attention_mask != PredefinedAttentionMask.FULL
        ):
            return False
        # TrtllmAttention resolves an unspecified window to max_seq_len before dispatch.
        window = forward_args.attention_window_size
        if window is not None and window < metadata.max_seq_len:
            return False
        # These outputs/prologues require semantics beyond noncausal BF16 attention.
        if any(
            item is not None
            for item in (
                forward_args.output_sf,
                forward_args.out_scale,
                forward_args.out_scale_sf,
                forward_args.output_fp8,
                forward_args.output_gate,
                forward_args.gated_out_scale,
                forward_args.quant_q_buffer,
                forward_args.quant_scale_qkv,
                forward_args.cross_kv,
                forward_args.latent_cache,
                forward_args.attention_sinks,
                forward_args.relative_attention_bias,
                forward_args.attention_mask_data,
                forward_args.softmax_stats_tensor,
                forward_args.kv_append,
            )
        ):
            return False
        sparse = forward_args.sparse_runtime_params
        if (
            forward_args.sage_attn_qk_dtype is not None
            or sparse.threshold_scale_factor_prefill
            or sparse.threshold_scale_factor_decode
        ):
            return False
        if metadata.seq_lens is None or metadata.seq_lens.device.type != "cpu":
            return False
        width = self.attn.num_heads * self.attn.head_dim
        inputs: tuple[tuple[torch.Tensor, int], ...]
        if k is None and v is None:
            inputs = ((q, 3 * width),)
        elif k is not None and v is not None:
            inputs = ((q, width), (k, width), (v, width))
        else:
            return False
        output = forward_args.output
        return (
            all(
                x.is_cuda
                and x.device == q.device
                and x.dtype == torch.bfloat16
                and x.ndim == 2
                and x.shape[0] >= metadata.num_tokens
                and x.shape[1] == size
                and x.stride(-1) == 1
                # Each row must start on a 16-byte boundary for FA4.
                and x.stride(0) % 8 == 0
                and x.data_ptr() % 16 == 0
                for x, size in inputs
            )
            and output is not None
            and output.device == q.device
            and output.dtype == q.dtype
            and output.ndim == 2
            and output.shape[0] >= metadata.num_tokens
            and output.shape[1] == width
            and output.is_contiguous()
            and output.data_ptr() % 16 == 0
        )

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
        uniform = min_length * len(lengths) == tokens
        if not uniform:
            # Encoder self-attention shares Q and KV boundaries. Reuse the device
            # offsets from prepare_encoder_attn_metadata across all vision layers.
            cu = metadata.cu_q_seqlens
            if (
                cu is not None
                and cu.device == q.device
                and cu.dtype == torch.int32
                and cu.shape == (len(lengths) + 1,)
                and cu.is_contiguous()
            ):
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
                return

        # Equal lengths need one dense call. Group runs if device offsets are unavailable.
        offset, index = 0, 0
        while index < len(lengths):
            length = lengths[index]
            end = len(lengths) if uniform else index + 1
            while end < len(lengths) and lengths[end] == length:
                end += 1
            count = end - index
            if length:
                rows = slice(offset, offset + count * length)
                shape = (count, length, heads, dim)
                fwd(
                    q[rows].view(shape),
                    k[rows].view(shape),
                    v[rows].view(shape),
                    softmax_scale=scale,
                    causal=False,
                    out=output[rows].view(shape),
                )
            offset += count * length
            index = end
