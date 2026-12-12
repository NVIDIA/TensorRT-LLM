# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-reduction causal MHA for deterministic prefill and generation."""

from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.attention.kernels.deterministic_attention import deterministic_attention
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger

from .flashinfer_trtllm_gen import FlashInferTrtllmGenFmha, deterministic_attention_requested
from .interface import FmhaPhase
from .registry import fmha_lib

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionForwardArgs
    from tensorrt_llm._torch.attention.backends.trtllm import (
        TrtllmAttention,
        TrtllmAttentionMetadata,
    )


@fmha_lib("deterministic")
class DeterministicFmha(FlashInferTrtllmGenFmha):
    """Reuse paged-KV preprocessing with a fixed per-query reduction."""

    _supports_deterministic = True

    @classmethod
    def _is_available(cls, attn: "TrtllmAttention") -> bool:
        if not deterministic_attention_requested():
            return False
        if attn.is_mla_enable:
            reason = "MLA attention"
        elif attn.head_dim not in (64, 128, 256):
            reason = f"head dimension {attn.head_dim}"
        elif get_sm_version() != 100:
            # Prefill and decode tiles may use different Tensor Core instructions;
            # their equal rounding is verified on SM100 only.
            reason = f"SM{get_sm_version()}, the kernel is verified on SM100 only"
        elif not super()._is_available(attn):
            reason = "the TRTLLM-Gen FMHA prerequisites are missing"
        else:
            return True
        logger.warning_once(
            "Deterministic attention is requested, but the deterministic FMHA library "
            f"cannot serve this layer: {reason}. Attention falls back to a kernel whose "
            "reduction order depends on the batch.",
            key=("deterministic_fmha_unavailable", reason),
        )
        return False

    def _unsupported_reason(
        self,
        q: torch.Tensor,
        metadata: "TrtllmAttentionMetadata",
        forward_args: "AttentionForwardArgs",
    ) -> str | None:
        heads_ratio = self.attn.num_heads // self.attn.num_kv_heads
        if q.dtype != torch.bfloat16:
            return f"query dtype {q.dtype}"
        if self._get_kv_cache_dtype(metadata) != DataType.BF16:
            return f"KV cache dtype {self._get_kv_cache_dtype(metadata)}"
        if metadata.is_cross:
            return "cross attention"
        if metadata.beam_width != 1:
            return f"beam width {metadata.beam_width}"
        if metadata.tokens_per_block not in (32, 64):
            return f"KV page size {metadata.tokens_per_block}"
        if heads_ratio > self.MAX_HEADS_RATIO_GENERATION:
            return f"{heads_ratio} query heads per KV head"
        if metadata.use_spec_decoding:
            return "speculative decoding"
        if forward_args.attention_sinks is not None:
            return "attention sinks"
        # Not mask_type: that property raises for a custom mask.
        if forward_args.attention_mask != PredefinedAttentionMask.CAUSAL:
            return f"attention mask {forward_args.attention_mask!r}"
        if self.attn.attention_chunk_size:
            return "chunked attention"
        if (
            forward_args.attention_window_size is None
            or forward_args.attention_window_size < metadata.max_seq_len
        ):
            return "a sliding attention window"
        return None

    def _is_supported(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        metadata: "TrtllmAttentionMetadata",
        forward_args: "AttentionForwardArgs",
        *,
        phase: FmhaPhase | None = None,
    ) -> bool:
        reason = self._unsupported_reason(q, metadata, forward_args)
        if reason is None and not super()._is_supported(
            q, k, v, metadata, forward_args, phase=phase
        ):
            reason = "the TRTLLM-Gen paged-KV preprocessing does not support this batch"
        if reason is None:
            return True
        logger.warning_once(
            "Deterministic attention is requested, but the deterministic FMHA library "
            f"does not support this batch: {reason}. Attention falls back to a kernel "
            "whose reduction order depends on the batch.",
            key=("deterministic_fmha_unsupported", reason),
        )
        return False

    def _run_attention(self, phase: FmhaPhase, **kwargs) -> None:
        query = kwargs["query"]
        fixed_q = kwargs.get("q_len_per_req") or 0
        seq_lens = kwargs["seq_lens"]
        if phase == FmhaPhase.CONTEXT:
            # PhasedFmha keeps the generation tail in the context length view.
            # The preprocessed Q, page tables and output contain context rows
            # only; launching for the tail would read/write past those rows.
            seq_lens = seq_lens[: kwargs["batch_size"]]
        deterministic_attention(
            query=query,
            key_cache=kwargs["kv_cache"][0],
            value_cache=kwargs["kv_cache"][1],
            block_tables=kwargs["block_tables"],
            seq_lens=seq_lens,
            cu_query_lens=kwargs.get("cum_seq_lens_q"),
            fixed_query_len=fixed_q,
            max_query_len=kwargs.get("max_q_len") or fixed_q,
            scale=kwargs["bmm1_scale"],
            shared_page_indices=kwargs["uses_shared_paged_kv_idx"],
            output=kwargs["out"],
            # The generation workspace of the TRTLLM-Gen layout (32 MiB). Decode
            # runs its key segments in parallel when their partial results fit
            # in it, and serially otherwise; both give the same bits.
            workspace=kwargs.get("workspace_buffer") if phase == FmhaPhase.GENERATION else None,
        )
