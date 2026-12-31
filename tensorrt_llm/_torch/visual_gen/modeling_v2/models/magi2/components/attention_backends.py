# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 self-attention with learned sinks on each backend of the public ``AttentionConfig``.

A sink is one extra softmax logit per head whose value is zero. Backends that take sinks add them in
the kernel. For the others, ``logsumexp`` of the plain attention gives the same result::

    out_with_sink = out * exp(logsumexp) / (exp(logsumexp) + exp(sink))
"""

import math
from abc import ABC, abstractmethod

import torch
from torch import Tensor

from tensorrt_llm.visual_gen.args import AttentionConfig

from ....catalog.attention.cudnn_sdpa import CudnnSdpaRunner, cudnn_sdpa
from ....catalog.attention.cute_fmha import cute_fmha
from ....catalog.attention.flash_attention_4 import flash_attention_4
from ....catalog.attention.flashinfer_prefill import FlashInferPrefillRunner, flashinfer_prefill
from ....catalog.attention.sdpa_with_sinks import sdpa_with_sinks
from ....catalog.attention.trtllm_context_attention import (
    TrtllmContextWorkspace,
    trtllm_context_attention,
)


class AttentionResources:
    """Plans, graphs and workspaces shared by all layers. The pipeline owns and clears them."""

    def __init__(self):
        self.flashinfer = {}
        self.cudnn_graphs = {}
        self.cudnn_scales = {}
        self.trtllm = {}

    def clear(self) -> None:
        for cache in vars(self).values():
            cache.clear()


class SinkAttention(ABC):
    """Maps BF16 [1,S,H,D] Q, K, V and FP32 [H] sinks to BF16 [1,S,H,D].

    ``num_heads`` is H, the attention heads that this rank computes.
    """

    def __init__(self, num_heads: int, head_dim: int, resources: AttentionResources):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.resources = resources

    @abstractmethod
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor: ...


def _apply_sinks(out: Tensor, logsumexp: Tensor, sinks: Tensor) -> Tensor:
    """Rescale [1,S,H,D] outputs, given their natural-log [1,H,S] ``logsumexp``."""
    share = torch.sigmoid(logsumexp - sinks.view(1, -1, 1)).transpose(1, 2).unsqueeze(-1)
    return (out.float() * share).to(out.dtype)


class VanillaSinkAttention(SinkAttention):
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
        return sdpa_with_sinks(q, k, v, sinks, scale=self.scale)


class FA4SinkAttention(SinkAttention):
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
        out, logsumexp = flash_attention_4(q, k, v, softmax_scale=self.scale)
        return _apply_sinks(out, logsumexp, sinks)


class CuteSinkAttention(SinkAttention):
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
        out, log2sumexp = cute_fmha(q, k, v, sm_scale=self.scale)
        return _apply_sinks(out, log2sumexp * math.log(2), sinks)


class FlashInferSinkAttention(SinkAttention):
    def __init__(self, num_heads: int, head_dim: int, resources: AttentionResources):
        super().__init__(num_heads, head_dim, resources)
        self.runner = FlashInferPrefillRunner(
            num_heads=num_heads, head_dim=head_dim, plan_cache=resources.flashinfer
        )

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
        out, logsumexp = flashinfer_prefill(q, k, v, runner=self.runner)
        return _apply_sinks(out, logsumexp, sinks)


class CudnnSinkAttention(SinkAttention):
    def __init__(self, num_heads: int, head_dim: int, resources: AttentionResources):
        super().__init__(num_heads, head_dim, resources)
        self.runner = CudnnSdpaRunner(
            num_heads=num_heads,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            qk_dtype=None,
            v_dtype=None,
            graphs=resources.cudnn_graphs,
            scales=resources.cudnn_scales,
        )

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
        return cudnn_sdpa(q, k, v, runner=self.runner, attention_sinks=sinks)


class TrtllmSinkAttention(SinkAttention):
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, sinks: Tensor) -> Tensor:
        length = q.shape[1]
        if length not in self.resources.trtllm:
            self.resources.trtllm[length] = (
                TrtllmContextWorkspace(1, length, q.device),
                torch.zeros(2, dtype=torch.uint32, device=q.device),
            )
        workspace, skip_stats = self.resources.trtllm[length]
        return trtllm_context_attention(
            torch.cat((q, k, v), dim=2),
            None,
            None,
            workspace,
            skip_stats,
            num_heads=self.num_heads,
            attention_sinks=sinks,
        )


_BACKENDS: dict[str, type[SinkAttention]] = {
    "VANILLA": VanillaSinkAttention,
    "TRTLLM": TrtllmSinkAttention,
    "CUDNN": CudnnSinkAttention,
    "FLASHINFER": FlashInferSinkAttention,
    "CUTEDSL": CuteSinkAttention,
    "FA4": FA4SinkAttention,
}


def build_sink_attention(
    config: AttentionConfig, num_heads: int, head_dim: int, resources: AttentionResources
) -> SinkAttention:
    if config.quant_attention_config is not None or config.sparse_attention_config is not None:
        raise ValueError("MAGI-2 supports dense BF16 attention only.")
    return _BACKENDS[config.backend](num_heads, head_dim, resources)
