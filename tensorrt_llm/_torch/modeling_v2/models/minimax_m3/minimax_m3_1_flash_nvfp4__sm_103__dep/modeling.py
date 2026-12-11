# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash disaggregated generation worker on sm_103 (GB300): attention DP over 16 ranks, the routed experts
split over all of them (EP16) on the MegaMoE CuteDSL fused-communication MoE, and the standalone DSpark drafter with 7
draft tokens, under padded decode CUDA graphs and the overlap scheduler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, disable_v2_by_default
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3VLForConditionalGeneration,
    get_moe_layer_ids,
    get_text_config,
)
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, InGraph
from tensorrt_llm.logger import logger

from .. import runtime_hooks_compat
from ..runtime_hooks_compat import RuntimeHooks
from . import attention as _attention
from . import layer_fusions as _fusions
from . import megamoe as _megamoe
from . import spec as _spec
from .deployment import deployment_mismatch, moe_identity_refusals
from .limits import DepLimits

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

_TAG = "[M3.1 sm103 DEP]"

# The decode step's input copies: the graph's static input ids and position ids and the speculative sampler's Philox
# seeds and offsets are staged into one pack, scattered in parallel by the replayed decode graph's own prologue from a
# window uploaded on a side stream while the previous graph runs. The host position ids (the position-id copy's source)
# and the attention KV lengths (read by the MSA metadata preparation before the replay) stay plain copies.
COPY_PLAN = CopyPlan(
    merge=frozenset(
        {
            CopySite.GRAPH_INPUT_IDS,
            CopySite.GRAPH_POSITION_IDS,
            CopySite.SPEC_RNG_REQUEST_SEEDS,
            CopySite.SPEC_RNG_REQUEST_OFFSETS,
            CopySite.SPEC_RNG_SEEDS,
            CopySite.SPEC_RNG_OFFSETS,
        }
    ),
    parallel_scatter=True,
    final_flush=InGraph(early_copy=True),
)


def dep_runtime_hooks() -> RuntimeHooks:
    """The target's step-loop hooks: the overlap loop on the execution stream; the MSA metadata built with unchanged
    block offsets skipped, pool views reused and the sub-page tables staged inside the forward; and, with the decode
    step's MSA KV-length correction in one launch, the KV lengths derived once per speculative step. The step's input
    copies go through ``COPY_PLAN``, so none of the step-input pack switches is set."""
    kv_update = _spec.msa_kv_update_op()
    hooks = dict(
        loop_on_execution_stream=True,
        kv_lens_update_once=kv_update is not None,
    )
    msa = dict(
        skip_unchanged_block_offsets=True,
        reuse_pool_views=True,
        forward_staging=True,
        kv_update=kv_update,
    )
    return runtime_hooks_compat.build(hooks, msa=msa, target=__name__)


def _kv_cache_quant_algo(model_config: "ModelConfig") -> Optional[object]:
    quant_config = getattr(model_config, "quant_config", None)
    return getattr(quant_config, "kv_cache_quant_algo", None)


def _indexer_kv_dtype(model_config: "ModelConfig") -> Optional[str]:
    return getattr(getattr(model_config, "sparse_attention_config", None), "indexer_kv_dtype", None)


@disable_v2_by_default
class ModelingV2MiniMaxM31FlashNvfp4Sm103Dep(MiniMaxM3VLForConditionalGeneration):
    """MiniMax-M3.1 DEP16 generation worker on sm_103: the built-in model, checked, with its own decode kernels.

    The layers, weights, forward and speculative loop are the built-in class's, with these replacements, each sized
    by the engine's limits (``limits.DepLimits``):

    * Attention (``attention``): the sparse layers' decode steps run the decode producer (q, index-q, NVFP4 K/V and
      NVFP4 index-K in one launch), and the MSA decode runs the Q8KV4 NVFP4 indexer, the fused top-k select and the
      Q8KV4 sparse decode attention at 2 CTAs per SM.
    * Layer boundaries (``layer_fusions``): each boundary add + RMSNorm hands the next qkv_proj its MXFP8 input, the
      dense layers' pre-FFN norm hands gate_up_proj its own, each MoE layer's shared + routed add is fused into the
      next boundary norm, and the pre-MoE norm writes the MegaMoE NVFP4 activation into the launch bucket's staging
      and the router's replicated operand. The decode-graph MXFP8 GEMMs run their pinned tactics.
    * MoE (``megamoe``): MegaMoE launch buckets every 16 rows up to the step's rows, and the routing written straight
      into the bucket's staging.
    * Speculation (``spec``): the vocab-parallel LM head over 4 ranks, the fused FP32 head, the drafter's MXFP8
      projections, the fused Markov chain, and the single-launch greedy verify / draft / glue tail; sampled batches
      keep the stock rejection-sampling path.

    Built only for a deployment that sets ``modeling_v2`` itself (``@disable_v2_by_default``).
    """

    runtime_hooks = dep_runtime_hooks()
    copy_plan = COPY_PLAN

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        mismatch = deployment_mismatch(
            torch.cuda.get_device_capability(),
            model_config.mapping,
            model_config.moe_backend,
            model_config.spec_config,
            _kv_cache_quant_algo(model_config),
            _indexer_kv_dtype(model_config),
        )
        if mismatch is not None:
            raise NoTarget(
                f"the MiniMax-M3.1 sm_103 DEP target does not serve this deployment: {mismatch}"
            )
        self._limits = DepLimits.from_model_config(model_config)
        self._msa_decode = _attention.arm_msa_decode()
        # The MegaMoE kernel with the one-handshake routing exchange and the fc1 L2 prefetch, before any MoE layer
        # builds its kernels.
        _megamoe.install_kernel_class()
        super().__init__(model_config)
        if getattr(self.model, "disagg_remote_tail_replay", False):
            raise NoTarget(
                "the MiniMax-M3.1 sm_103 DEP target does not serve the attention-DP remote tail replay"
            )
        _, moe_layer_ids = get_moe_layer_ids(get_text_config(model_config.pretrained_config))
        refused = moe_identity_refusals(
            self.model.layers, moe_layer_ids, MoESchedulerKind.FUSED_COMM
        )
        if refused:
            raise RuntimeError(
                "the MiniMax-M3.1 sm_103 DEP target requires every MoE layer on the MegaMoE CuteDSL NVFP4 "
                "implementation with fused communication; refused: " + "; ".join(refused)
            )
        self._rank = model_config.mapping.rank
        self._hidden_size = get_text_config(model_config.pretrained_config).hidden_size
        self._rung_layers = _megamoe.apply_rungs(self.model.layers, self._limits)
        self._producer_layers = 0
        self._fusions: Dict[str, int] = {}
        self._megamoe_layers = 0
        self._spec: Dict[str, str] = {}

    def cache_derived_state(self) -> None:
        """The built-in model's derived state, then, once the weights are real and before the executor sizes its KV
        pool, the attention, layer-boundary, MoE and speculative installs and their buffers on this rank's device."""
        super().cache_derived_state()
        layers = self.model.layers
        self._producer_layers = _attention.install(layers, self._limits)
        # The MegaMoE adapter first: the pre-MoE norm writes into the staging it exposes.
        self._megamoe_layers = _megamoe.install(layers, self._limits)
        self._fusions = _fusions.install(layers, self._limits)
        self._spec = _spec.install(self, self._limits)
        device = next(self.parameters()).device
        if device.type == "cuda":
            with torch.cuda.device(device):
                _fusions.reserve(device, self._hidden_size, self._limits)
                _spec.reserve(device, self._limits)
        self._log_engagement()

    def _log_engagement(self) -> None:
        rank = self._rank
        logger.info(f"{_TAG} rank {rank}: {self._limits.summary()}")
        logger.info(
            f"{_TAG} rank {rank}: MSA decode {self._msa_decode}; decode producer "
            f"{_attention.engagement(self._producer_layers)}"
        )
        fusions = ", ".join(f"{name} {count}" for name, count in self._fusions.items()) or "none"
        logger.info(f"{_TAG} rank {rank}: layer fusions (sites): {fusions}")
        logger.info(
            f"{_TAG} rank {rank}: MegaMoE buckets {list(self._limits.megamoe_rungs)} on "
            f"{self._rung_layers} layers; fused routing staging on {self._megamoe_layers} layers"
        )
        spec = "; ".join(f"{name}: {state}" for name, state in self._spec.items()) or "none"
        logger.info(f"{_TAG} rank {rank}: speculation {spec}")
