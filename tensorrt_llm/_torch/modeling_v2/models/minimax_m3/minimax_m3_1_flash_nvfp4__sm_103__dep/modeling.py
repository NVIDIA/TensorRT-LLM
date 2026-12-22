# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash disaggregated generation worker on sm_103 (GB300): attention DP over 16 or 32 ranks, the routed
experts split over all of them on the MegaMoE CuTe DSL fused-communication MoE, and the standalone DSpark drafter with
7 draft tokens, under padded decode CUDA graphs and the overlap scheduler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, disable_v2_by_default
from tensorrt_llm._torch.models.modeling_minimaxm3 import (
    MiniMaxM3VLForConditionalGeneration,
    get_moe_layer_ids,
    get_text_config,
)
from tensorrt_llm._torch.moe.fused_moe.interface import MoESchedulerKind
from tensorrt_llm.logger import logger

from .. import m31_dspark_norms as _dspark_norms
from . import attention as _attention
from . import layers as _layers
from . import megamoe as _megamoe
from . import spec as _spec
from .deployment import DepPlan, deployment_mismatch, megamoe_cap_refusal, moe_identity_refusals
from .hooks import dep_runtime_hooks
from .process_state import Snapshot

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm._torch.model_config import ModelConfig

_TAG = "[M3.1 sm103 DEP]"

# The areas in the order they are prepared, installed and finalized: the MegaMoE kernel and backend first (the layer
# glue writes into the staging it exposes), then attention, the layer glue and the LM head / speculation.
_AREAS = (("megamoe", _megamoe), ("attention", _attention), ("layers", _layers), ("spec", _spec))


def _engagement(counts: Dict[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.items()) or "none"


@disable_v2_by_default
class ModelingV2MiniMaxM31FlashNvfp4Sm103Dep(MiniMaxM3VLForConditionalGeneration):
    """MiniMax-M3.1-Flash DEP16 / DEP32 generation worker on sm_103.

    MV2-EXCEPTION(modelcore): the layers, weights, forward and speculative loop are the built-in class's, as in the
    sm_107 DEP ModelCore; the ModelCore replaces the decode-step kernels on its instances:

    * `megamoe`: the MegaMoE kernel with the one-handshake routing exchange, the epoch tail, the fc1 L2 prefetch and
      the reserved-SM grid; the per-16-row launch buckets, the staged activation, routes and deferred top-k reduce, and
      at 16 ranks the served expert placement.
    * `attention`: the sparse layers' decode producer, MSA indexer and select, and the Q8KV4 decode with its MXFP8
      o_proj hand-off.
    * `layers`: the layer-boundary and pre-MoE norms with their MXFP8 / NVFP4 hand-offs, the router chain, the fused
      top-k reduce tail, the shared expert's MXFP8 hand-offs and the pinned MXFP8 GEMM tactics.
    * `spec`: the vocab-parallel LM head, the sampler's top-p renorm and padding rows, the DSpark worker's ancestral
      block and drafter glue, the drafter's MXFP8 projections and plain backbone norms (`load_draft_weights` folds
      their weights) and the speculative step fold.

    Every value that differs between DEP16 and DEP32 is keyed on the world size at load (`deployment.DepPlan`).
    Built only for a deployment that sets `modeling_v2` itself (`@disable_v2_by_default`).
    """

    # Read from the class before any instance exists (the DFlash policy); each instance replaces it with its own, so
    # the step fold and the admission planner it binds belong to one engine.
    runtime_hooks = dep_runtime_hooks()

    def __init__(self, model_config: "ModelConfig[PretrainedConfig]"):
        mismatch = deployment_mismatch(
            torch.cuda.get_device_capability(),
            model_config.mapping,
            model_config.moe_backend,
            model_config.spec_config,
            getattr(model_config.quant_config, "kv_cache_quant_algo", None),
            model_config.sparse_attention_config,
        )
        if mismatch is not None:
            raise NoTarget(
                f"the MiniMax-M3.1-Flash sm_103 DEP ModelCore does not serve this deployment: {mismatch}"
            )
        plan = DepPlan.from_model_config(model_config)
        cap_refusal = megamoe_cap_refusal(
            plan.megamoe_per_rank_cap,
            int(get_text_config(model_config.pretrained_config).num_experts_per_tok),
        )
        if cap_refusal is not None:
            raise NoTarget(
                f"the MiniMax-M3.1-Flash sm_103 DEP ModelCore does not serve this deployment: {cap_refusal}"
            )
        # The areas set process-wide values (their `process_state`); a construction that raises puts them back.
        snapshot = Snapshot(slot for _, area in _AREAS for slot in area.process_state())
        try:
            for _, area in _AREAS:
                area.prepare(plan)
            super().__init__(model_config)
            self.runtime_hooks = dep_runtime_hooks()
            _, moe_layer_ids = get_moe_layer_ids(get_text_config(model_config.pretrained_config))
            refused = moe_identity_refusals(
                self.model.layers, moe_layer_ids, MoESchedulerKind.FUSED_COMM
            )
            if refused:
                raise RuntimeError(
                    "the MiniMax-M3.1-Flash sm_103 DEP ModelCore requires every MoE layer on the MegaMoE CuTe DSL "
                    "NVFP4 implementation with fused communication; refused: " + "; ".join(refused)
                )
            self._dep_plan = plan
            self._dep_installed = {name: area.install(self, plan) for name, area in _AREAS}
        except BaseException:
            snapshot.restore()
            raise
        self._dep_transformed: Dict[str, int] = {}
        self._dep_finalized: Dict[str, Dict[str, int]] = {}

    def load_draft_weights(self, weights: Dict, weight_mapper=None) -> None:
        """The built-in drafter load, with ``1 + weight`` folded into the drafter's backbone norm tensors (`spec`
        builds those norms plain)."""
        super().load_draft_weights(_dspark_norms.fold_backbone_norm_weights(weights), weight_mapper)

    def transform_weights(self) -> None:
        """The built-in model's weight transforms, then the shared experts' interleaved gate_up weights (once per
        load; the layer glue's SwiGLU epilogue reads that layout)."""
        super().transform_weights()
        self._dep_transformed = _layers.transform_weights(self, self._dep_plan)

    def cache_derived_state(self) -> None:
        """The built-in model's derived state, then, once the weights are real and before the executor sizes its KV
        pool, each area's weight-derived state and buffers on this rank's device."""
        super().cache_derived_state()
        plan = self._dep_plan
        device = next(self.parameters()).device
        with torch.cuda.device(device):
            self._dep_finalized = {name: area.finalize(self, plan) for name, area in _AREAS}
        logger.info(f"{_TAG} {plan.summary()}")
        logger.info(
            f"{_TAG} rank {plan.rank} weight transforms: {_engagement(self._dep_transformed)}"
        )
        for name, _ in _AREAS:
            installed = _engagement(self._dep_installed.get(name, {}))
            finalized = _engagement(self._dep_finalized.get(name, {}))
            logger.info(
                f"{_TAG} rank {plan.rank} {name}: installed {installed}; at load {finalized}"
            )

    def forward(self, attn_metadata, *args, **kwargs):
        """The built-in forward, after the spec area's per-forward start: the vocab-parallel Markov block's setup on
        the first CUDA-graph warmup forward of a decode step, and its deferred q."""
        _spec.forward_start(self, attn_metadata, kwargs.get("spec_metadata"))
        return super().forward(attn_metadata, *args, **kwargs)
