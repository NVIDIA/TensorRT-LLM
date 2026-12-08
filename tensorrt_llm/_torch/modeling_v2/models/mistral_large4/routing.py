# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a MistralLarge4ForCausalLM config lands. Read this file and you know.

``route`` screens the family-wide checkpoint identity (vision tower geometry, trunk/MLA/MoE
shape, per-layer NoPE/KV-sharing/indexer pattern, forward math switches, ModelOpt
MIXED_PRECISION quantization map, and native DSpark drafter), selects the ModelCore by GPU
architecture and parallel layout, and invokes that ModelCore's ``check_deployment`` before
returning it. When none fits it raises ``NoTarget`` stating the facts. There is no built-in
implementation of this architecture, so ``auto`` has nothing to fall back to and ``require``
raises the same message.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any, Optional, Tuple

from ..._router_index import NoTarget, routes
from .deployment import native_dspark

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

# Validation switch for the unified Mapping-driven default target
# (`mistral_large_4_nvfp4__sm_10x__default`).
# Why it exists: lets validation and serving tests exercise the unified default target on the
# 4-rank sm_103 tp4/tep4/dep4 layouts without changing production routing for the six existing
# per-layout targets.
# Default off: when unset (or anything other than "1"), the six per-layout targets keep every
# deployment they claim today, and the default target only takes the validated sm_103 fallback
# deployments they refuse (dep4 with enable_lm_head_tp_in_adp=True, and tp4 with MoE TP2 x EP2).
# When to set it: set TRTLLM_MISTRAL_LARGE4_DEFAULT_TARGET=1 in the environment of every rank
# (or via llm_args.env_overrides) to route sm_103 4-rank tp4, tep4 and dep4 deployments
# (speculation off) to ModelingV2MistralLarge4Nvfp4Sm10xDefault ahead of the per-layout branches.
DEFAULT_TARGET_ENV = "TRTLLM_MISTRAL_LARGE4_DEFAULT_TARGET"

_LAYERS = 72

# The per-layer structure the forward dispatches on, as this checkpoint states it. Every
# fourth layer takes no rope, in MLA and in its indexer; the NoPE layers past 35 own no latent
# and read layer 35's (itself NoPE); the first 17 layers run their own indexer and after that
# the two layers following each indexer pair reuse its selection. The forward is written
# against exactly this pattern -- every KV sharer NoPE, its source NoPE, layer 0 an indexer
# layer -- so another pattern is another forward.
_NOPE = [i % 4 == 3 for i in range(_LAYERS)]
_KV_SOURCE = [35 if i > 35 and i % 4 == 3 else i for i in range(_LAYERS)]
_INDEX_SHARING = ["full" if i < 17 or i % 4 in (0, 3) else "shared" for i in range(_LAYERS)]

# (layers, hidden, heads, q_lora, kv_lora, qk_nope, qk_rope, v, routed experts, top-k, shared
# experts, expert width, dense width, dense layers, indexer heads, indexer head dim, index_topk,
# vocab), in `route`'s order.
_SHAPE = (72, 6144, 64, None, 512, 64, 64, 128, 128, 4, 1, 6144, 24576, 1, 32, 128, 2048, 204800)

# The ModelOpt MIXED_PRECISION export's per-module quantization, as the checkpoint states it,
# by Mistral module name: the routed experts of every MoE layer NVFP4 W4A4 (16-input blocks);
# `wq`, `wo`, each indexer's `wq_b`, the shared experts and layer 0's dense MLP FP8 128x128
# blocks with dynamic 1x128 activations (FP8_PB_WO); every other module bf16. Which kernel each
# projection runs follows from it, so the whole map is compared.
_NVFP4_EXPERTS = {"quant_algo": "NVFP4", "group_size": 16}
_FP8_PB_WO = {"quant_algo": "FP8_PB_WO"}
_MIXED_PRECISION_LAYERS = {
    **{f"layers.{i}.experts": _NVFP4_EXPERTS for i in range(1, _LAYERS)},
    **{f"layers.{i}.attention.{m}": _FP8_PB_WO for i in range(_LAYERS) for m in ("wq", "wo")},
    **{
        f"layers.{i}.attention.indexer.wq_b": _FP8_PB_WO
        for i in range(_LAYERS)
        if _INDEX_SHARING[i] == "full"
    },
    **{f"layers.{i}.shared_experts.w{j}": _FP8_PB_WO for i in range(1, _LAYERS) for j in (1, 2, 3)},
    **{f"layers.0.feed_forward.w{j}": _FP8_PB_WO for j in (1, 2, 3)},
}

_EXPECTED_VISION = {
    "num_hidden_layers": 30,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "intermediate_size": 6144,
    "num_channels": 3,
    "image_size": 1540,
    "patch_size": 14,
    "rope_theta": 10000.0,
    "spatial_merge_size": 2,
    "mm_projector_id": "patch_merge",
    "adapter_bias": False,
    "add_pre_mm_projector_layer_norm": True,
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
}


def _yarn_mscale(factor: float, mscale: float) -> float:
    return 1.0 if factor <= 1 else 0.1 * mscale * math.log(factor) + 1.0


def _per_layer_structure(cfg: Any) -> bool:
    return (
        [bool(f) for f in getattr(cfg, "nope_layer_flags", None) or []] == _NOPE
        and [bool(f) for f in getattr(cfg, "indexer_nope_layer_flags", None) or []] == _NOPE
        and [int(s) for s in getattr(cfg, "kv_source_layers", None) or []] == _KV_SOURCE
        and list(getattr(cfg, "index_sharing", None) or []) == _INDEX_SHARING
    )


def _math_switches(cfg: Any) -> bool:
    """The operations the forward contains beyond the shape and the weight formats: SSMax on
    both queries, LeRoPE, the logit soft-cap, softmax top-k routing renormalised without
    groups, interleaved YaRN with no magnitude scaling, and an fp8 latent cache."""
    rope = getattr(cfg, "rope_parameters", None) or {}
    factor = float(rope.get("factor", 1.0))
    return (
        getattr(cfg, "ssmax_scaling", False) is True
        and getattr(cfg, "indexer_ssmax_scaling", False) is True
        and getattr(cfg, "lerope", False) is True
        and getattr(cfg, "softmax_tanh_gating", None) is not None
        and getattr(cfg, "scoring_func", None) == "softmax"
        and getattr(cfg, "norm_topk_prob", False) is True
        and getattr(cfg, "n_group", 1) == 1
        and getattr(cfg, "topk_group", 1) == 1
        and getattr(cfg, "topk_method", None) is None
        and rope.get("rope_type") == "yarn"
        and rope.get("attention_factor") == 1.0
        and _yarn_mscale(factor, float(rope.get("mscale", 1)))
        == _yarn_mscale(factor, float(rope.get("mscale_all_dim", 0)))
        and getattr(cfg, "fp8_kv_cache", False) is True
    )


def _nvfp4_mixed_precision(cfg: Any) -> bool:
    """The NVFP4 export: ModelOpt MIXED_PRECISION, 16-input NVFP4 blocks, and exactly the
    per-module map the forward is written against."""
    quant = getattr(cfg, "quantization_config", None) or {}
    return (
        quant.get("quant_method") == "modelopt"
        and quant.get("quant_algo") == "MIXED_PRECISION"
        and quant.get("group_size") == 16
        and quant.get("quantized_layers") == _MIXED_PRECISION_LAYERS
    )


def serves_images(pretrained_config: Any) -> bool:
    """Whether this config's target encodes images: the export carries a vision encoder."""
    return getattr(pretrained_config, "vision_config", None) is not None


def _default_target_enabled(llm_args: Optional[TorchLlmArgs]) -> bool:
    """Whether the validation switch routes sm_103 tp4/tep4/dep4 to the unified default target.

    Reads ``llm_args.env_overrides`` first (which reaches every worker rank) and falls back to
    ``os.environ``. Enabled only when set to ``"1"``; defaults off.
    """
    overrides = getattr(llm_args, "env_overrides", None) or {}
    if DEFAULT_TARGET_ENV in overrides:
        return str(overrides[DEFAULT_TARGET_ENV]) == "1"
    return os.environ.get(DEFAULT_TARGET_ENV) == "1"


@routes("MistralLarge4ForCausalLM")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    Each target is imported only on its own branch and verified via ``check_deployment`` before
    being returned, so declining on family-wide facts costs no import of modeling code.
    """
    cfg = model_config.pretrained_config
    mapping = model_config.mapping
    spec_config = model_config.spec_config
    vision = cfg.vision_config if serves_images(cfg) else None
    if vision is not None:
        if any(getattr(vision, key, None) != value for key, value in _EXPECTED_VISION.items()):
            raise NoTarget("unsupported Mistral-Large-4 vision encoder or projector geometry")
        if getattr(vision, "rms_norm_eps", 1e-5) != 1e-5:
            raise NoTarget("Mistral-Large-4 vision RMSNorm requires eps=1e-5")

    shape = (
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        getattr(cfg, "q_lora_rank", None),
        getattr(cfg, "kv_lora_rank", None),
        getattr(cfg, "qk_nope_head_dim", None),
        getattr(cfg, "qk_rope_head_dim", None),
        getattr(cfg, "v_head_dim", None),
        getattr(cfg, "n_routed_experts", None),
        getattr(cfg, "num_experts_per_tok", None),
        getattr(cfg, "n_shared_experts", None),
        getattr(cfg, "moe_intermediate_size", None),
        getattr(cfg, "intermediate_size", None),
        getattr(cfg, "first_k_dense_replace", None),
        getattr(cfg, "index_n_heads", None),
        getattr(cfg, "index_head_dim", None),
        getattr(cfg, "index_topk", None),
        cfg.vocab_size,
    )
    nvfp4_world = mapping.world_size in (4, 8)
    sm107_tp16_world = compute_capability == (10, 7) and mapping.world_size == 16
    tep = (
        mapping.tp_size == mapping.world_size
        and mapping.pp_size == 1
        and mapping.moe_ep_size == mapping.world_size
        and mapping.moe_tp_size == 1
        and not mapping.enable_attention_dp
    )
    dep = (
        mapping.tp_size == mapping.world_size
        and mapping.pp_size == 1
        and mapping.moe_ep_size == mapping.world_size
        and mapping.moe_tp_size == 1
        and mapping.enable_attention_dp
        and not mapping.enable_lm_head_tp_in_adp
    )
    tp = (
        mapping.tp_size == mapping.world_size
        and mapping.pp_size == 1
        and mapping.moe_tp_size == mapping.world_size
        and mapping.moe_ep_size == 1
        and not mapping.enable_attention_dp
    )
    layers = _per_layer_structure(cfg)
    math_ok = _math_switches(cfg)
    nvfp4 = _nvfp4_mixed_precision(cfg)
    draft = native_dspark(spec_config)
    family_ok = (
        compute_capability in ((10, 3), (10, 7))
        and shape == _SHAPE
        and draft
        and layers
        and math_ok
        and nvfp4
    )

    # Validated fallback layouts on 4 ranks that the six per-layout targets refuse:
    # (a) dep4 with vocab-parallel lm_head under attention DP (enable_lm_head_tp_in_adp=True);
    # (b) tp4 attention with routed experts split MoE TP2 x EP2.
    dep4_lm_head_tp = (
        mapping.world_size == 4
        and mapping.tp_size == 4
        and mapping.pp_size == 1
        and mapping.moe_ep_size == 4
        and mapping.moe_tp_size == 1
        and mapping.enable_attention_dp
        and mapping.enable_lm_head_tp_in_adp
    )
    tp4_moetp2_ep2 = (
        mapping.world_size == 4
        and mapping.tp_size == 4
        and mapping.pp_size == 1
        and mapping.moe_tp_size == 2
        and mapping.moe_ep_size == 2
        and not mapping.enable_attention_dp
    )
    if (
        family_ok
        and compute_capability == (10, 3)
        and mapping.world_size == 4
        and spec_config is None
        and (
            dep4_lm_head_tp
            or tp4_moetp2_ep2
            or ((tep or dep or tp) and _default_target_enabled(llm_args))
        )
    ):
        # One line on purpose: the claims suite reads the routed targets off
        # `from .<target>.modeling import <Class>` lines.
        # fmt: off
        # isort: off
        from .mistral_large_4_nvfp4__sm_10x__default.modeling import ModelingV2MistralLarge4Nvfp4Sm10xDefault
        # isort: on
        # fmt: on

        ModelingV2MistralLarge4Nvfp4Sm10xDefault.check_deployment(
            model_config, llm_args, compute_capability
        )
        return ModelingV2MistralLarge4Nvfp4Sm10xDefault

    if family_ok and nvfp4_world and tep:
        if compute_capability == (10, 7):
            # fmt: off
            # isort: off
            from .mistral_large_4_nvfp4__sm_107__tep.modeling import ModelingV2MistralLarge4Nvfp4Sm107Tep
            # isort: on
            # fmt: on

            ModelingV2MistralLarge4Nvfp4Sm107Tep.check_deployment(
                model_config, llm_args, compute_capability
            )
            return ModelingV2MistralLarge4Nvfp4Sm107Tep

        # One line on purpose: the claims suite reads the routed targets off
        # `from .<target>.modeling import <Class>` lines.
        # fmt: off
        # isort: off
        from .mistral_large_4_nvfp4__sm_103__tep.modeling import ModelingV2MistralLarge4Nvfp4Sm103Tep
        # isort: on
        # fmt: on

        ModelingV2MistralLarge4Nvfp4Sm103Tep.check_deployment(
            model_config, llm_args, compute_capability
        )
        return ModelingV2MistralLarge4Nvfp4Sm103Tep

    if family_ok and nvfp4_world and dep:
        if compute_capability == (10, 7):
            # fmt: off
            # isort: off
            from .mistral_large_4_nvfp4__sm_107__dep.modeling import ModelingV2MistralLarge4Nvfp4Sm107Dep
            # isort: on
            # fmt: on

            ModelingV2MistralLarge4Nvfp4Sm107Dep.check_deployment(
                model_config, llm_args, compute_capability
            )
            return ModelingV2MistralLarge4Nvfp4Sm107Dep

        # One line on purpose: the claims suite reads the routed targets off
        # `from .<target>.modeling import <Class>` lines.
        # fmt: off
        # isort: off
        from .mistral_large_4_nvfp4__sm_103__dep.modeling import ModelingV2MistralLarge4Nvfp4Sm103Dep
        # isort: on
        # fmt: on

        ModelingV2MistralLarge4Nvfp4Sm103Dep.check_deployment(
            model_config, llm_args, compute_capability
        )
        return ModelingV2MistralLarge4Nvfp4Sm103Dep

    if family_ok and (nvfp4_world or sm107_tp16_world) and tp:
        if compute_capability == (10, 7):
            # fmt: off
            # isort: off
            from .mistral_large_4_nvfp4__sm_107__tp.modeling import ModelingV2MistralLarge4Nvfp4Sm107Tp
            # isort: on
            # fmt: on

            ModelingV2MistralLarge4Nvfp4Sm107Tp.check_deployment(
                model_config, llm_args, compute_capability
            )
            return ModelingV2MistralLarge4Nvfp4Sm107Tp

        # One line on purpose: the claims suite reads the routed targets off
        # `from .<target>.modeling import <Class>` lines.
        # fmt: off
        # isort: off
        from .mistral_large_4_nvfp4__sm_103__tp.modeling import ModelingV2MistralLarge4Nvfp4Sm103Tp
        # isort: on
        # fmt: on

        ModelingV2MistralLarge4Nvfp4Sm103Tp.check_deployment(
            model_config, llm_args, compute_capability
        )
        return ModelingV2MistralLarge4Nvfp4Sm103Tp

    quant = "ModelOpt MIXED_PRECISION (NVFP4 experts, FP8_PB_WO linears)" if nvfp4 else "differs"
    spec = "off" if spec_config is None else spec_config.spec_dec_mode.name
    sm107_default_note = (
        " sm_107 is not validated for mistral_large_4_nvfp4__sm_10x__default."
        if compute_capability == (10, 7) and (dep4_lm_head_tp or tp4_moetp2_ep2)
        else ""
    )
    raise NoTarget(
        f"compute capability {compute_capability}, config shape {shape}, "
        f"world_size={mapping.world_size} tp={mapping.tp_size} pp={mapping.pp_size} "
        f"moe_ep={mapping.moe_ep_size} moe_tp={mapping.moe_tp_size} "
        f"attention_dp={mapping.enable_attention_dp} "
        f"lm_head_tp_in_adp={mapping.enable_lm_head_tp_in_adp}, speculative decoding {spec}, "
        f"per-layer NoPE/KV-sharing/indexer-sharing pattern "
        f"{'as written' if layers else 'differs'}, math switches "
        f"(SSMax, LeRoPE, soft-cap, softmax routing, YaRN magnitude 1, fp8 KV) "
        f"{'as written' if math_ok else 'differ'}, quantization {quant};{sm107_default_note} "
        "the mistral_large4 "
        "targets are Mistral-Large-4-1T-A52B-NVFP4 (ModelOpt MIXED_PRECISION: NVFP4 routed "
        "experts, FP8_PB_WO linears, group 16, its 475-module map) on sm103 or sm107 in the tep, "
        "dep and tp layouts; each target serves 4 ranks on one node or 8 ranks over two nodes of "
        "four (world_size=tp=4 or 8, pp=1), and on sm107 tp also serves 16 ranks over four nodes "
        "of four (world_size=tp=16, pp=1); tep is tensor-parallel attention, expert-parallel "
        "MoE, attention DP off (world_size=4 tp=4 pp=1 moe_ep=4 moe_tp=1, or world_size=8 tp=8 "
        "pp=1 moe_ep=8 moe_tp=1: tep8); dep is attention data parallel with lm_head TP off, "
        "expert-parallel MoE (world_size=4 tp=4 pp=1 moe_ep=4 moe_tp=1, or world_size=8 tp=8 "
        "pp=1 moe_ep=8 moe_tp=1: dep8); tp is tensor-parallel attention, tensor-parallel MoE "
        "(every expert on every rank, cut by width), attention DP off (world_size=4 tp=4 pp=1 "
        "moe_ep=1 moe_tp=4, or world_size=8 tp=8 pp=1 moe_ep=1 moe_tp=8: tp8, or on sm107 "
        "world_size=16 tp=16 pp=1 moe_ep=1 moe_tp=16: tp16). "
        "The sm103 default target also serves dep4 with lm_head TP and tp4 with MoE TP2 x EP2. "
        f"Set {DEFAULT_TARGET_ENV}=1 to select it for sm103 tp4, tep4 or dep4. "
        "This target requires text only and speculative decoding off. "
        "For the per-layout targets, speculative decoding is off or native DSpark: fixed block/depth 3, layers "
        "1,18,36,54,71, three dense draft layers, window 2048, eagle norm, "
        "position-specific masks and rank-512 RNN, AUTO/VANILLA attention with "
        "separate draft KV"
    )
