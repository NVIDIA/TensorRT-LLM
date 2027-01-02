# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where a DeepseekV41ForCausalLM config lands. Read this file and you know.

``route`` is one forward-reading decision: the facts that fix which code runs,
compared against the deployments the targets below were written for. When none
fits it raises ``NoTarget`` stating the criterion that failed. In ``auto`` the
engine then uses the built-in DeepseekV41 implementation; in ``require`` it
raises that error.

The same checkpoint is published with a vision tower, whose ``architectures[0]``
is ``DeepseekV41ForConditionalGeneration`` and whose text model is nested under
``text_config``; both names land here and the text model is what is routed on.
With the image encoder on (``disable_mm_encoder`` off), ``dep2``, ``dep`` and
``tep8_moe_tp4_ep2`` route to their ``*Images`` classes (``vision/image_model.py``);
``cep2``, ``default`` and the sm120 target serve text only and decline vision checkpoints
with the encoder on. With ``disable_mm_encoder`` on, every target routes to its
text class, which refuses a context request that carries image input
(``image_input.py``).

SM103 and SM107 run the NVFP4 checkpoint. TP16 as two TP8 attention replicas over MoE TP4 x EP4
(four GPUs a tray, text input, speculative decoding only with an embedded DSpark draft) routes to
``flash_nvfp4__sm_107__tep16_moe_tp4_ep4`` on SM107; on SM103 only the GB300 low-latency generation server
(``limits.ll_tep16_unmet``: one request, embedded DSpark k5 with rejection sampling) routes, to ``tep8_moe_tp4_ep2``.
RTX PRO 6000 (sm120) runs the native release, whose routed experts are MXFP4, on one target: four ranks of one node,
tensor-parallel attention, the experts split moe_tp2 x moe_ep2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, engine_kv_cache_quant_algo, routes
from .limits import (
    _is_megamoe,
    bounded_replay_on_generation,
    cep2_refused,
    default_refused,
    dep2_refused,
    dep_refused,
    ll_tep16_unmet,
    serves_images,
    sm120_tp4_refused,
    tep8_refused,
)

# sm is part of a target's identity, not a knob: each target's kernels and their
# tactics are measured on its own GPU.
_SM = (10, 3)
_SM107 = (10, 7)
_SM120 = (12, 0)

# (num_hidden_layers, hidden_size, n_routed_experts, q_lora_rank) of
# DeepSeek-V4.1-Flash. q_lora_rank is in the shape because it changes the
# attention weight layout.
_SHAPE = (40, 5120, 384, 1280)

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs


def _serves_images(model_config: ModelConfig, llm_args: TorchLlmArgs) -> bool:
    """Whether this deployment takes image input: a checkpoint with a vision tower, served with the image encoder."""
    return serves_images(model_config, llm_args)


def _other_routed_experts(model_config: ModelConfig, num_layers: int, expected) -> dict:
    """The routed-expert quantization of each layer that is not ``expected``, ``{quant_algo: [layer, ...]}``.

    Read as the built-in model reads it (``DeepseekV4MoE._get_experts_quant_config``): the layer's
    ``model.layers.<i>.mlp.experts`` entry of ``quant_config_dict`` (which ``ModelConfig`` sets from the
    checkpoint's routed-expert storage: U8 is NVFP4, I8 is MXFP4), else the global ``quant_config``.
    """
    from tensorrt_llm._torch.models.modeling_utils import layerwise_moe_quant_config

    quant_config_dict = getattr(model_config, "quant_config_dict", None)
    others: dict = {}
    for layer_idx in range(num_layers):
        experts = None
        if quant_config_dict is not None:
            experts = layerwise_moe_quant_config(
                quant_config_dict, f"model.layers.{layer_idx}.mlp.experts"
            )
        if experts is None:
            experts = model_config.quant_config
        algo = getattr(experts, "quant_algo", None)
        if algo != expected:
            others.setdefault(algo, []).append(layer_idx)
    return others


@routes("DeepseekV41ForCausalLM", "DeepseekV41ForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits.

    Each target is imported where it is returned, so declining costs no import
    of modeling code.
    """
    if llm_args.engram_config is not None and llm_args.engram_config.fabric_sharing is not None:
        raise NoTarget("engram_config.fabric_sharing requires the built-in DeepSeek-V4.1 model")
    pretrained_config = model_config.pretrained_config
    # A vision-bearing checkpoint arrives as a composite config: the text model is nested.
    text = getattr(pretrained_config, "text_config", None) or pretrained_config
    mapping = model_config.mapping
    kv_cache_quant_algo = engine_kv_cache_quant_algo(model_config, llm_args)

    if compute_capability not in (_SM, _SM107, _SM120):
        raise NoTarget(
            f"compute capability {compute_capability}; the deepseek_v41 targets are written "
            "for sm103, sm107 and sm120"
        )
    sm107 = compute_capability == _SM107
    sm120 = compute_capability == _SM120

    shape = (
        getattr(text, "num_hidden_layers", None),
        getattr(text, "hidden_size", None),
        getattr(text, "n_routed_experts", None),
        getattr(text, "q_lora_rank", None),
    )
    if shape != _SHAPE:
        raise NoTarget(
            f"config shape {shape} (num_hidden_layers, hidden_size, n_routed_experts, "
            f"q_lora_rank); the deepseek_v41 targets are DeepSeek-V4.1-Flash, {_SHAPE}"
        )

    # The routed experts' format is part of the checkpoint, not of the shape: the same shape is published with
    # NVFP4 experts (DeepSeek-V4.1-Flash-NVFP4), MXFP4 experts (the native release) or unquantized ones. The GB300
    # targets' loaders read the NVFP4 tensors (packed weights, block scales, weight_scale_2, input_scale); the
    # sm120 target reads the MXFP4 ones (packed E2M1, one UE8M0 scale per 32) and runs them as W4A8 MXFP4 x MXFP8.
    expected = QuantAlgo.W4A8_MXFP4_MXFP8 if sm120 else QuantAlgo.NVFP4
    others = _other_routed_experts(model_config, shape[0], expected)
    if others:
        found = ", ".join(
            f"{'unquantized' if algo is None else getattr(algo, 'name', algo)} in "
            f"{len(layers)} layers ({layers[0]}..{layers[-1]})"
            for algo, layers in others.items()
        )
        wanted = (
            "MXFP4 routed experts (the native DeepSeek-V4.1-Flash release) on sm120"
            if sm120
            else "NVFP4 routed experts (DeepSeek-V4.1-Flash-NVFP4) on sm103 or sm107"
        )
        raise NoTarget(f"routed experts {found}; the deepseek_v41 targets load {wanted}")

    # The pools are the engine's CSA2CacheManager's, in the byte formats the target's ops write:
    # a sliding window of 528-byte fp8 records with a UE8M0 scale per 32 channels, and fp4
    # compressed rows. The manager allocates those records for kv_cache_config.dtype
    # 'fp8_ds_mla', and for 'auto' with an FP8 KV-cache checkpoint; dtype 'fp8' gives it
    # 512-byte E4M3 rows instead (resolve_swa_cache_format).
    dtype = llm_args.kv_cache_config.dtype
    if dtype == "fp8":
        raise NoTarget(
            "kv_cache_config.dtype='fp8', whose SWA cache holds 512-byte E4M3 rows; the "
            "deepseek_v41 targets read 528-byte scaled SWA records "
            "(kv_cache_config.dtype='fp8_ds_mla')"
        )
    if dtype != "fp8_ds_mla" and kv_cache_quant_algo != QuantAlgo.FP8:
        raise NoTarget(
            f"KV cache {kv_cache_quant_algo or 'bf16'}; the deepseek_v41 targets run an fp8 "
            "KV cache of 528-byte scaled SWA records (kv_cache_config.dtype='fp8_ds_mla')"
        )
    sparse = getattr(model_config, "sparse_attention_config", None) or getattr(
        llm_args, "sparse_attention_config", None
    )
    algorithm = getattr(sparse, "algorithm", None)
    if algorithm != "csa2":
        raise NoTarget(
            f"sparse attention {algorithm}; the deepseek_v41 targets allocate their cache "
            "pools from CSA2CacheManager (sparse_attention_config.algorithm='csa2')"
        )

    images = _serves_images(model_config, llm_args)

    # SWA scratch reuse (`kv_cache_config.enable_swa_scratch_reuse`, the built-in model's default): the manager maps a
    # prefill chunk's blocks that leave the window within the step to per-layer scratch slots instead of pages. The
    # targets take it as stock does: they read the step's own rows from a step-local copy and write only the rows that
    # stay in the window (real pages) through the manager's converted tables, which map the scratch range.

    split = (
        f"world_size={mapping.world_size} tp={mapping.tp_size} pp={mapping.pp_size} "
        f"cp={mapping.cp_size} attention_dp={mapping.enable_attention_dp} "
        f"moe_tp={mapping.moe_tp_size} moe_ep={mapping.moe_ep_size}"
    )
    if mapping.pp_size != 1 or mapping.cp_size != 1:
        raise NoTarget(
            f"parallel layout {split}; no deepseek_v41 target implements pipeline or "
            "context parallelism"
        )
    # A moe cluster is a different expert split than any target implements; refused
    # here so that ``auto`` falls back instead of crashing in the model.
    if mapping.moe_cluster_size != 1:
        raise NoTarget(f"parallel layout {split} with moe_cluster_size={mapping.moe_cluster_size}")

    # The attention-DP topologies: every rank is a TP rank and holds the whole
    # attention block, the experts are split EP-wide (moe_tp 1).
    adp = (
        mapping.enable_attention_dp
        and mapping.tp_size == mapping.world_size
        and mapping.moe_ep_size == mapping.world_size
        and mapping.moe_tp_size == 1
    )
    # Which target the layout names; then that target's refusal list (``limits.py``) decides whether it runs this
    # deployment: every engine setting it does not implement is a reason, and ``NoTarget`` names them all.
    # TP16 as two TP8 attention replicas over MoE TP4 x EP4: the tep16 target on SM107, and on SM103 the tep8 target
    # for the low-latency generation server only
    attention_replicas = (
        not sm120
        and not mapping.enable_attention_dp
        and mapping.world_size == mapping.tp_size == 16
        and mapping.moe_tp_size == mapping.moe_ep_size == 4
        and mapping.gpus_per_node == 4
    )
    if sm107 or attention_replicas:
        platform = "SM107" if sm107 else "SM103 TP16"
        if sm107:
            from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

            if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
                raise NoTarget("SM107 requires the Rubin CuTe DSL helpers")
        if images or bounded_replay_on_generation(model_config, llm_args):
            raise NoTarget(f"{platform} requires text input without remote-tail replay")
        # The engine quantization policy normalizes block sizes. Use the checkpoint metadata here.
        quant = text.to_dict().get("quantization_config") or {}
        if (
            not isinstance(quant, dict)
            or quant.get("weight_block_size") not in (None, [32, 32], (32, 32))
            or quant.get("scale_fmt") not in (None, "ue8m0")
        ):
            raise NoTarget(f"{platform} requires 32x32 UE8M0 checkpoint scales")
        spec = model_config.spec_config
        if spec is not None:
            if not spec.spec_dec_mode.is_dspark() or not spec.draft_is_embedded_in_target:
                raise NoTarget(f"{platform} requires an embedded DSpark draft")
            if (
                model_config.quant_config is None
                or model_config.quant_config.quant_algo != QuantAlgo.FP8_BLOCK_SCALES
            ):
                raise NoTarget(f"{platform} DSpark requires native FP8 block scales")
        if adp and mapping.world_size == 2:
            name, refused = "dep2", dep2_refused(model_config, llm_args, sm_version=107)
        elif adp and mapping.world_size == 16 and _is_megamoe(model_config, llm_args):
            if not _is_megamoe(model_config, None):
                raise NoTarget("SM107 DEP16 requires a resolved MEGAMOE_CUTEDSL backend")
            name, refused = "dep16", dep_refused(model_config, llm_args, sm_version=107)
        elif attention_replicas:
            from tensorrt_llm._utils import mpi_disabled

            if mpi_disabled():
                raise NoTarget(f"{platform} attention replicas require MPI")
            name, refused = "sm107_tep16" if sm107 else "tep8", tep8_refused(model_config, llm_args)
            if not sm107:
                refused += ll_tep16_unmet(model_config, sm_version=103)
        else:
            raise NoTarget(f"Unsupported SM107 layout or MoE backend for {split}")
    elif sm120:
        # sm120: four ranks of one node, tensor-parallel attention without attention DP, the experts split
        # moe_tp2 x moe_ep2 (two expert groups of 192, each expert's intermediate split two ways).
        if not (
            mapping.world_size == 4
            and mapping.tp_size == 4
            and not mapping.enable_attention_dp
            and mapping.moe_tp_size == 2
            and mapping.moe_ep_size == 2
        ):
            raise NoTarget(
                f"parallel layout {split}; the deepseek_v41 sm120 target is tp4 without attention DP, "
                "moe tp2 x ep2"
            )
        name, refused = "sm120_tp4", sm120_tp4_refused(model_config, llm_args)
    elif mapping.world_size == 2 and adp:
        # dep2: the context role. Attention replicated on each of two ranks, experts split two ways.
        name, refused = "dep2", dep2_refused(model_config, llm_args)
    elif adp and mapping.world_size in (8, 32):
        # dep: the generation role at 8 or 32 ranks (deployed at batch 320 and 25).
        name, refused = "dep", dep_refused(model_config, llm_args)
    elif (
        mapping.world_size == 8
        and mapping.tp_size == 8
        and not mapping.enable_attention_dp
        and mapping.moe_ep_size == 2
        and mapping.moe_tp_size == 4
    ):
        # tep8 with the experts split 4 (tensor) x 2 (expert): the generation role.
        name, refused = "tep8", tep8_refused(model_config, llm_args)
    elif (
        mapping.world_size == 2
        and mapping.tp_size == 2
        and not mapping.enable_attention_dp
        and mapping.moe_ep_size == 2
        and mapping.moe_tp_size == 1
    ):
        # cep2: the context role at 2 ranks, scheduled as tensor parallelism. Every rank holds the whole attention
        # block and the whole KV cache, computes its own slice of each long prompt chunk and writes the other rank's
        # rows into its cache; the experts are split two ways.
        name, refused = "cep2", cep2_refused(model_config, llm_args)
    else:
        name, refused = "default", default_refused(model_config, llm_args)
    if refused:
        raise NoTarget(
            f"the deepseek_v41 {name} target at parallel layout {split} does not implement: "
            + "; ".join(refused)
        )
    # fmt: off
    # isort: off
    if name == "sm120_tp4":
        from .flash_mxfp4__sm_120__tp4_moe_tp2_ep2.modeling import ModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2
        return ModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2
    if name == "dep2":
        if sm107:
            from .flash_nvfp4__sm_107__dep2.modeling import ModelingV2DeepseekV41FlashNvfp4Sm107Dep2
            return ModelingV2DeepseekV41FlashNvfp4Sm107Dep2
        from .flash_nvfp4__sm_103__dep2.modeling import (
            ModelingV2DeepseekV41FlashNvfp4Sm103Dep2,
            ModelingV2DeepseekV41FlashNvfp4Sm103Dep2Images,
        )
        if images:
            return ModelingV2DeepseekV41FlashNvfp4Sm103Dep2Images
        return ModelingV2DeepseekV41FlashNvfp4Sm103Dep2
    if name == "cep2":
        from .flash_nvfp4__sm_103__cep2.modeling import ModelingV2DeepseekV41FlashNvfp4Sm103Cep2
        return ModelingV2DeepseekV41FlashNvfp4Sm103Cep2
    if name == "dep":
        from .flash_nvfp4__sm_103__dep.modeling import (
            ModelingV2DeepseekV41FlashNvfp4Sm103Dep,
            ModelingV2DeepseekV41FlashNvfp4Sm103DepImages,
        )
        if images:
            return ModelingV2DeepseekV41FlashNvfp4Sm103DepImages
        return ModelingV2DeepseekV41FlashNvfp4Sm103Dep
    if name == "dep16":
        from .flash_nvfp4__sm_107__dep16.modeling import ModelingV2DeepseekV41FlashNvfp4Sm107Dep16
        return ModelingV2DeepseekV41FlashNvfp4Sm107Dep16
    if name == "tep8":
        from .flash_nvfp4__sm_103__tep8_moe_tp4_ep2.modeling import (
            ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2,
            ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2Images,
        )
        if images:
            return ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2Images
        return ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2
    if name == "sm107_tep16":
        from .flash_nvfp4__sm_107__tep16_moe_tp4_ep4.modeling import ModelingV2DeepseekV41FlashNvfp4Sm107Tep16MoeTp4Ep4
        return ModelingV2DeepseekV41FlashNvfp4Sm107Tep16MoeTp4Ep4
    from .flash_nvfp4__sm_103__default.modeling import ModelingV2DeepseekV41FlashNvfp4Sm103Default
    return ModelingV2DeepseekV41FlashNvfp4Sm103Default
    # isort: on
    # fmt: on
