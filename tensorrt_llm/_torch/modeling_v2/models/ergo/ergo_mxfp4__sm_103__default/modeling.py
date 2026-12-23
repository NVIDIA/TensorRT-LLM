# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo native single-node deployments and TP4 context window recovery."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS

from ..cache_layout import GlobalAttention
from ..cache_manager import ErgoKVCacheManager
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
from ..kernels.paged_verify_launch import QUERY_ROWS
from ..prefill_attention import LayerAttention, PrefillAttentionReplay
from .window_manager import ErgoContextWindowPlan, ErgoContextWindows

if TYPE_CHECKING:
    from tensorrt_llm._torch.models.modeling_dspark import GQADSparkForCausalLM
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata


class ModelingV2ErgoMxfp4Sm103Default(ErgoModel):
    """Native attention on one node, with expert parallelism across the full group."""

    step_targets = (PlainPrefillTarget, PlainDecodeTarget)


class ModelingV2ErgoMixedGlobalKV(MixedGlobalModel):
    """TP4 aggregate prefill and decode over the same mixed pages."""

    step_targets = (StagedPrefillTarget, StagedDecodeTarget)


class _ContextDecoder(ErgoDecoder):
    """The TP4 prefill target may temporarily restore protected sliding windows."""

    def prefill_step(
        self,
        md: TrtllmAttentionMetadata,
        spec_metadata: DFlashSpecMetadata | None,
        *,
        drafter: GQADSparkForCausalLM | None,
    ) -> AbstractContextManager[None]:
        target = self._prefill if md.num_contexts else None
        manager = md.kv_cache_manager
        policy = manager.context_cache_policy if isinstance(manager, ErgoKVCacheManager) else None
        if policy is not None:
            if not isinstance(policy, ErgoContextWindows):
                raise ValueError("Unexpected context cache policy for the selected model")
            if (
                isinstance(target, PrefillTarget)
                and drafter is not None
                and spec_metadata is not None
            ):
                return target.prepare(
                    md, spec_metadata, self._protected_rows(md, spec_metadata, drafter, policy)
                )
            policy.require_unprotected_rows(md)
        if isinstance(target, PrefillTarget):
            return target.prepare(md, spec_metadata, nullcontext((0,) * md.num_contexts))
        return nullcontext()

    @contextmanager
    def _protected_rows(
        self,
        md: TrtllmAttentionMetadata,
        spec_metadata: DFlashSpecMetadata,
        drafter: GQADSparkForCausalLM,
        policy: ErgoContextWindows,
    ) -> Iterator[tuple[int, ...]]:
        with policy.borrow_context_rows(md) as floors:
            if any(floors):
                spec = self.model_config.spec_config
                policy.check_capture_layout(
                    self.window,
                    self.is_local,
                    drafter.target_layer_ids,
                    spec.target_layer_ids if spec is not None else None,
                    spec_metadata.layers_to_capture,
                )
            yield floors


@PrefillCudaGraph.supported(when=breakable_prefill)
class PrefillTarget(PagedTarget):
    """TP4 prefill: build the attention step outside the body the runner replaces on replay."""

    _decode = False

    def __init__(
        self,
        core: ErgoDecoder,
        layers: list[LayerWeights],
        tp_sum: Callable[[torch.Tensor], torch.Tensor],
        bind_attention: Callable[[TrtllmAttentionMetadata, tuple[int, ...]], GlobalAttention],
    ) -> None:
        super().__init__(core, layers, tp_sum, bind_attention=bind_attention)
        self._replay = PrefillAttentionReplay()

    @contextmanager
    def prepare(
        self,
        md: TrtllmAttentionMetadata,
        spec_metadata: DFlashSpecMetadata | None,
        scope: AbstractContextManager[tuple[int, ...]],
    ) -> Iterator[None]:
        with scope as floors:
            attention = self._step_attention(md, floors)
            layer = self._bind_layer_attention(md, spec_metadata, attention)
            with self._replay.step(md.num_tokens, layer):
                yield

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


class ModelingV2ErgoMxfp4Sm103PagedRecovery(ModelingV2ErgoMxfp4Sm103Paged):
    """Disaggregated context worker with recoverable target and standalone draft windows."""

    def __init__(self, model_config: ModelConfig) -> None:
        spec = model_config.spec_config
        mapping = model_config.mapping
        if (
            mapping.attn_tp_size != 4
            or mapping.world_size != 4
            or mapping.moe_ep_size != mapping.tp_size
            or mapping.moe_tp_size != 1
            or spec is None
            or not spec.spec_dec_mode.is_dspark()
            or not spec.spec_dec_mode.use_one_engine()
            or spec.draft_is_embedded_in_target
            or spec.enable_confidence_scheduling
            or not spec.use_rejection_sampling
            or not spec.use_ancestral_draft_sampling
            or spec.block_size != QUERY_ROWS - 1
            or spec.tokens_per_gen_step != QUERY_ROWS
        ):
            raise ValueError(
                "Window recovery requires a TP4 context worker with a standalone linear DSpark drafter"
            )
        super().__init__(model_config)
        if self.draft_model is None:
            raise ValueError("Window recovery needs a loaded drafter")
        trained = self.draft_model.target_layer_ids
        if trained is None:
            raise ValueError("Window recovery needs the drafter's trained capture layers")
        plan = ErgoContextWindowPlan(
            self.model.window, tuple(self.model.is_local), tuple(trained), minimum_saving=8192
        )
        if not plan.matches_capture_layers(spec.target_layer_ids):
            raise ValueError("Resolved capture layers disagree with the drafter's projection order")
        # Publish only after the trained drafter and target layout agree; the allocator owns the live policy.
        self.runtime_hooks = replace(
            super().runtime_hooks or DEFAULT_RUNTIME_HOOKS, context_cache_plan=plan
        )
