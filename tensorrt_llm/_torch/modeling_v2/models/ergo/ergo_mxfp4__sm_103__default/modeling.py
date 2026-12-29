# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo single-node deployments and the TP4 context worker."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph

from ..cache_layout import GlobalAttention
from ..core import (
    ErgoDecoder,
    ErgoModel,
    LayerWeights,
    MixedGlobalModel,
    PagedTarget,
    PagedTPModel,
    PlainDecodeTarget,
    PlainPrefillTarget,
    StagedDecodeTarget,
    StagedPrefillTarget,
    breakable_prefill,
)
from ..prefill_attention import LayerAttention, PrefillAttentionReplay

if TYPE_CHECKING:
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata


class ModelingV2ErgoMxfp4Sm103Default(ErgoModel):
    """Native attention on one node, with expert parallelism across the full group."""

    step_targets = (PlainPrefillTarget, PlainDecodeTarget)


class ModelingV2ErgoMixedGlobalKV(MixedGlobalModel):
    """TP4 aggregate prefill and decode over the same mixed pages."""

    step_targets = (StagedPrefillTarget, StagedDecodeTarget)


class _ContextDecoder(ErgoDecoder):
    """Prepare the paged attention bindings before each TP4 context step."""

    def prefill_step(
        self, md: TrtllmAttentionMetadata, spec_metadata: DFlashSpecMetadata | None
    ) -> AbstractContextManager[None]:
        if md.num_contexts and isinstance(self._prefill, PrefillTarget):
            return self._prefill.prepare(md, spec_metadata)
        return nullcontext()


@PrefillCudaGraph.supported(when=breakable_prefill)
class PrefillTarget(PagedTarget):
    """TP4 prefill: build the attention step outside the body the runner replaces on replay."""

    _decode = False

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        bind_attention: Callable[[TrtllmAttentionMetadata], GlobalAttention],
    ) -> None:
        super().__init__(core, layers, tp_sum, bind_attention=bind_attention)
        self._replay = PrefillAttentionReplay()

    def prepare(
        self, md: TrtllmAttentionMetadata, spec_metadata: DFlashSpecMetadata | None
    ) -> AbstractContextManager[None]:
        return self._replay.step(md.num_tokens, self._bind_layer_attention(md, spec_metadata))

    def _body_attention(
        self, md: TrtllmAttentionMetadata, spec_metadata: DFlashSpecMetadata | None
    ) -> LayerAttention:
        return self._replay.layer


class DecodeTarget(PagedTarget):
    """The TP4 context worker also runs decode steps during sizing."""

    _decode = True


class ModelingV2ErgoMxfp4Sm103Paged(PagedTPModel):
    decoder_cls = _ContextDecoder
    step_targets = (PrefillTarget, DecodeTarget)
