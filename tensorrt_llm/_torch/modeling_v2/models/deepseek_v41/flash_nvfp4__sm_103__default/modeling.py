# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ModelingV2 target: deepseek-v4.1-flash-nvfp4 / sm_103 / default.

The fallback target of the family: it derives every share from the engine's `Mapping` and runs the layouts the
family's `route` admits for it when no layout-specific target (`dep2`, `dep`, `tep8_moe_tp4_ep2`) takes the
deployment. Two forward paths, chosen at construction from `mapping.enable_attention_dp`:

* `attention_dp/` -- attention data parallel (`enable_attention_dp: true`, TP group = world). Every rank owns its
  requests and holds the whole attention block and the shared expert; the routed experts run over the NVLink
  one-sided all-to-all (TRTLLM fp4 runner) or fused MegaMoE (`moe_config.backend: MEGAMOE_CUTEDSL`).
* `attention_tp/` -- tensor-parallel attention (`enable_attention_dp: false`, TP group = world = 4 or 8 ranks):
  every rank sees the same tokens, attention heads and output groups are split `tp_size` ways, the shared expert
  and routed experts likewise; generation steps past 16 rows on < 64-head ranks run `csa2_staged_generation`.

Text only: `route` declines vision checkpoints served with their image encoder (`disable_mm_encoder` off) and
`bounded_replay_on_generation`; served with `disable_mm_encoder`, `validate_request` refuses context image requests.
"""

import contextlib
from types import ModuleType

import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._features import MoeLoadBalancer, PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_decoder_replay import (
    csa2_replay_plan,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import step_hooks
from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM
from tensorrt_llm._torch.models.modeling_utils import DecoderModel
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata

from ..common import opt_into_small_m_gemm, text_model_config
from ..image_input import refuse_image_request, refuse_image_step
from ..limits import default_refused, require_peer_memory
from ..loaders import load_head


def _path(mapping) -> ModuleType:
    """The forward path of this layout: attention DP or attention TP (imported only when built)."""
    if mapping.enable_attention_dp:
        from .attention_dp import core
    else:
        from .attention_tp import core
    return core


def _static_eplb(feature: MoeLoadBalancer) -> bool:
    """Static EPLB on the attention-DP MegaMoE path; `limits.default_refused` declines the load balancer elsewhere."""
    return feature.mode == "static"


@MoeLoadBalancer.supported(when=_static_eplb)
@PrefillCudaGraph.supported(when=lambda _: False, warning_if_not_support=True)
class ModelingV2DeepseekV41FlashNvfp4Sm103Default(
    SpecDecOneEngineForCausalLM[DecoderModel, PretrainedConfig]
):
    @property
    def runtime_hooks(self) -> RuntimeHooks:
        """The built-in model's step-loop hooks (`step_hooks`), the speculative set when DSpark runs."""
        return step_hooks(getattr(self, "spec_config", None))

    def __init__(self, model_config: ModelConfig):
        from tensorrt_llm._torch.distributed.communicator import replica_setup

        with replica_setup(model_config.mapping, "target"):
            refused = default_refused(model_config)
            if refused:
                raise NoTarget(
                    f"the deepseek_v41 default target does not implement: {'; '.join(refused)}"
                )
        with replica_setup(model_config.mapping, "placement"):
            require_peer_memory(model_config)
        model_config = text_model_config(model_config)
        core = _path(model_config.mapping)
        cfg = model_config.pretrained_config
        if cfg is None:
            raise ValueError("model_config.pretrained_config is required")
        super().__init__(
            core.ModelingV2Core(model_config),
            model_config,
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
        )
        opt_into_small_m_gemm(self)

    def forward(self, *args, return_context_logits: bool = False, **kwargs) -> torch.Tensor:
        """Tell the core whether anything downstream reads non-final rows (stock's `DeepseekV41ForCausalLM.forward`)."""
        required = bool(return_context_logits)
        spec_metadata = kwargs.get("spec_metadata")
        if (
            isinstance(spec_metadata, DSparkSpecMetadata)
            and spec_metadata.gather_ids is not None
            and spec_metadata._requires_all_context_logits is not None
        ):
            required = spec_metadata._requires_all_context_logits
        kwargs["all_token_states_required"] = required
        refuse_image_step(kwargs.get("multimodal_params"))
        return super().forward(*args, return_context_logits=return_context_logits, **kwargs)

    def validate_request(self, request) -> None:
        """Engine hook at admission: this target serves text only, so context image requests are refused."""
        refuse_image_request(request)

    def prepare_adp_inputs(
        self, attn_metadata, *, all_token_states_required: bool, requests=None
    ) -> None:
        """Engine hook, before the attention-DP count exchange: fix which rows of each context chunk run the decoder."""
        attn_metadata.decoder_replay_plan = csa2_replay_plan(
            self.model, attn_metadata, all_token_states_required, requests
        )

    def release_request_state(self, request_id: int) -> None:
        """Engine hook: free the request's Engram look-back slot."""
        self.model.release_request_state(request_id)

    def prepare_request_inputs(
        self, scheduled_requests, attn_metadata, promoted_context_request_ids
    ) -> None:
        """Engine hook, called outside graph capture before the step's inputs are built."""
        stream = self.model._fwd_stream
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            self.model.on_step(scheduled_requests, attn_metadata.kv_cache_manager)

    def load_weights(self, weights, *args, **kwargs) -> None:
        self.model.load(weights)
        load_head(self, weights)

    def post_load_weights(self) -> None:
        super().post_load_weights()
        self.model.post_load()
