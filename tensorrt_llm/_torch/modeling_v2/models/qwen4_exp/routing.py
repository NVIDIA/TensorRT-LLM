# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing for Qwen4ExpForConditionalGeneration.

The family has five ModelCores, picked by the checkpoint's weight quantization and by its shape
(`common/deployment.is_qwen4_35b_a3b`):

* `qwen3_8_flash_next_nvfp4__sm_10x__default`: Qwen3.8-Flash-Next-NVFP4, and every non-Qwen4-35B-A3B
  checkpoint quantized other than FP8_BLOCK_SCALES.
* `qwen3_8_flash_next_fp8__sm_10x__default`: Qwen3.8-Flash-Next-FP8 (FP8_BLOCK_SCALES), and
  every FP8_BLOCK_SCALES checkpoint not of Qwen4-35B-A3B's shape.
* `qwen4_35b_a3b_nvfp4__sm_10x__default`: Qwen4-35B-A3B-NVFP4 (ModelOpt MIXED_PRECISION), on
  `archs.SERVED` (`sm_103` and `sm_107`).
* `qwen4_35b_a3b_fp8__sm_103__default`: Qwen4-35B-A3B-FP8 (FP8_BLOCK_SCALES).
* `qwen4_35b_a3b_bf16__sm_103__default`: Qwen4-35B-A3B with unquantized (BF16) weights.

The Qwen3.8 ModelCores run on the GPUs in `archs.SERVED`, at one of the layouts in `_LAYOUTS` or,
across nodes, at dep8, and return composite vision-language models. The Qwen4-35B-A3B ModelCores
run at the seven layouts in `_LAYOUTS` within one node (dep8 is declined): NVFP4 serves
`archs.SERVED` (`sm_103` and `sm_107`), while BF16 and FP8 serve `sm_103` only. Every ModelCore
runs one-model MTP-Eagle or no speculative decoding. An unquantized checkpoint of another shape has
no ModelCore. The picked ModelCore's `check_deployment` then declines the checkpoints and engine
choices it does not run, so `auto` falls back to the built-in implementation instead of failing in
the build.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional, Tuple

from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig
from tensorrt_llm.quantization.mode import QuantAlgo

from ..._router_index import NoTarget, routes
from . import archs

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.mapping import Mapping

# (world size, attention DP, MoE TP, MoE EP) -> the target's layout in one node. tp1 holds
# everything on one rank; tp2 and tp4 split the routed experts by intermediate, tep2, tep4 and
# dep4 by expert; dep2 is attention DP with two 256-expert windows.
_LAYOUTS = {
    (1, False, 1, 1): "tp1",
    (2, False, 2, 1): "tp2",
    (2, False, 1, 2): "tep2",
    (2, True, 1, 2): "dep2",
    (4, False, 4, 1): "tp4",
    (4, False, 1, 4): "tep4",
    (4, True, 1, 4): "dep4",
}


#: Off by default (experiment). Set to 1 to route 16-rank attention-DP / EP16 across nodes (four
#: GB300 trays in one NVLink domain, 32 experts a rank). By default at dep16 the NVFP4 target runs
#: the NVFP4 NVLink all-to-all + DEP CuTeDSL MoE stack (which requires SM103, MPI, and MNNVL;
#: checked in `check_deployment`, or set `TRTLLM_QWEN4_EXP_DP_MOE_A2A=0` for the dep8 round trip).
#: Read once at routing.
DEP16_ENV = "TRTLLM_QWEN4_EXP_DEP16"
#: Off by default (experiment). Set to 1 to route 32-rank attention-DP / EP32 (16 experts a rank,
#: eight GB300 trays in one NVLink domain); read once at routing.
DEP32_ENV = "TRTLLM_QWEN4_EXP_DEP32"
#: Off by default (experiment). Set to 1 to route 8-rank TEP8 (attention TP8 + EP8 across two
#: GB300 trays in one NVLink domain); read once at routing.
TEP8_ENV = "TRTLLM_QWEN4_EXP_TEP8"

# Environment switches that request deterministic MoE or full-engine execution.
_DETERMINISM_ENV = ("FORCE_DETERMINISTIC", "FORCE_MOE_KERNEL_DETERMINISTIC")


def _moe_finalize_fusion_disabled(model_config: ModelConfig, llm_args: TorchLlmArgs) -> bool:
    """Return True when the deployment disables MoE finalize fusion or forces determinism."""
    if getattr(model_config, "moe_disable_finalize_fusion", False):
        return True
    moe_config = getattr(llm_args, "moe_config", None)
    if getattr(moe_config, "disable_finalize_fusion", False):
        return True
    overrides = getattr(llm_args, "env_overrides", None) or {}
    for name in _DETERMINISM_ENV:
        value = str(overrides[name]) if name in overrides else os.environ.get(name, "0")
        if value == "1":
            return True
    return False


def _flag_enabled(env: str) -> bool:
    """`env`: True for 1 / true / on (case-insensitive), False unset or empty."""
    raw = os.environ.get(env, "").strip().lower()
    if raw in ("", "0", "false", "off"):
        return False
    if raw in ("1", "true", "on"):
        return True
    raise ValueError(f"{env}={raw!r}: expected 0 or 1")


def _dep16_enabled() -> bool:
    return _flag_enabled(DEP16_ENV)


def _dep32_enabled() -> bool:
    return _flag_enabled(DEP32_ENV)


def _tep8_enabled() -> bool:
    return _flag_enabled(TEP8_ENV)


def layout(mapping: Mapping) -> Optional[str]:
    """The layout ``mapping`` describes, or None.

    Attention runs TP over the whole world, or DP with the LM head whole. Across nodes only
    attention DP with the routed experts split by expert over the whole world is served
    over eight ranks (dep8), the width that was run. Pipeline and context parallelism and MoE
    clusters are other forwards.
    """
    if mapping.enable_attention_dp:
        attention_as_built = not mapping.enable_lm_head_tp_in_adp
    else:
        attention_as_built = mapping.attn_tp_size == mapping.tp_size
    if (
        not attention_as_built
        or mapping.tp_size != mapping.world_size
        or (mapping.pp_size, mapping.cp_size, mapping.moe_cluster_size) != (1, 1, 1)
    ):
        return None
    if mapping.is_multi_node():
        expert_split = mapping.moe_tp_size == 1 and mapping.moe_ep_size == mapping.world_size
        dep = mapping.enable_attention_dp and expert_split
        if dep and mapping.world_size == 8:
            return "dep8"
        if dep and mapping.world_size == 16 and _dep16_enabled():
            return "dep16"
        if dep and mapping.world_size == 32 and _dep32_enabled():
            return "dep32"
        if (
            not mapping.enable_attention_dp
            and expert_split
            and mapping.world_size == 8
            and _tep8_enabled()
        ):
            return "tep8"
        return None
    return _LAYOUTS.get(
        (mapping.world_size, mapping.enable_attention_dp, mapping.moe_tp_size, mapping.moe_ep_size)
    )


# Qwen3.8-Flash-Next publishes ``Qwen4ExpForConditionalGeneration``, and the
# config loader's composite branch writes the same name back.
@routes("Qwen4ExpForConditionalGeneration")
def route(
    model_config: ModelConfig, llm_args: TorchLlmArgs, compute_capability: Tuple[int, int]
) -> type:
    """Return the target class for this deployment, or raise ``NoTarget`` saying why none fits."""
    mapping, spec = model_config.mapping, model_config.spec_config
    quant_algo = getattr(model_config.quant_config, "quant_algo", None)
    member = layout(mapping)
    if not archs.served(compute_capability) or member is None:
        raise NoTarget(
            f"compute capability {compute_capability}, world_size={mapping.world_size} "
            f"(tp={mapping.tp_size}, pp={mapping.pp_size}, cp={mapping.cp_size}, "
            f"attention_dp={mapping.enable_attention_dp}, moe_tp={mapping.moe_tp_size}, "
            f"moe_ep={mapping.moe_ep_size}); the qwen4_exp targets serve {archs.served_names()} "
            f"at {', '.join(_LAYOUTS.values())} in one node, or dep8 across nodes"
        )
    if spec is not None and not (
        isinstance(spec, MTPDecodingConfig) and spec.spec_dec_mode.is_mtp_eagle_one_model()
    ):
        raise NoTarget(
            f"speculative decoding {spec.spec_dec_mode.name}; the target runs one-model "
            "MTP-Eagle or no speculative decoding"
        )
    if spec is not None and spec.needs_separate_draft_weights:
        raise NoTarget(
            "separate draft checkpoint (MTP weights must come from the target checkpoint)"
        )
    if _moe_finalize_fusion_disabled(model_config, llm_args):
        raise NoTarget(
            "the qwen4_exp targets do not support moe_disable_finalize_fusion / "
            "FORCE_DETERMINISTIC"
        )
    if quant_algo is None:
        from .common.deployment import is_qwen4_35b_a3b

        if not is_qwen4_35b_a3b(model_config.pretrained_config):
            raise NoTarget(
                "unquantized weights of a checkpoint not of Qwen4-35B-A3B's shape; the qwen4_exp "
                "ModelCores run unquantized weights for Qwen4-35B-A3B only"
            )
        from .qwen4_35b_a3b_bf16__sm_103__default.modeling import (
            ModelingV2Qwen435bA3bBf16Sm103Default,
        )

        ModelingV2Qwen435bA3bBf16Sm103Default.check_deployment(
            model_config, llm_args, member, compute_capability
        )
        return ModelingV2Qwen435bA3bBf16Sm103Default
    if quant_algo == QuantAlgo.FP8_BLOCK_SCALES:
        from .common.deployment import is_qwen4_35b_a3b

        if is_qwen4_35b_a3b(model_config.pretrained_config):
            from .qwen4_35b_a3b_fp8__sm_103__default.modeling import (
                ModelingV2Qwen435bA3bFp8Sm103Default,
            )

            ModelingV2Qwen435bA3bFp8Sm103Default.check_deployment(
                model_config, llm_args, member, compute_capability
            )
            return ModelingV2Qwen435bA3bFp8Sm103Default
        from .qwen3_8_flash_next_fp8__sm_10x__default.modeling import (
            ModelingV2Qwen38FlashNextFp8Sm10xDefault,
            Qwen38FlashNextFp8Sm10xDefaultForConditionalGenerationV2,
        )

        ModelingV2Qwen38FlashNextFp8Sm10xDefault.check_deployment(model_config, llm_args, member)
        return Qwen38FlashNextFp8Sm10xDefaultForConditionalGenerationV2
    from .common.deployment import is_qwen4_35b_a3b

    if is_qwen4_35b_a3b(model_config.pretrained_config):
        from .qwen4_35b_a3b_nvfp4__sm_10x__default.modeling import (
            ModelingV2Qwen435bA3bNvfp4Sm10xDefault,
        )

        ModelingV2Qwen435bA3bNvfp4Sm10xDefault.check_deployment(
            model_config, llm_args, member, compute_capability
        )
        return ModelingV2Qwen435bA3bNvfp4Sm10xDefault
    from .qwen3_8_flash_next_nvfp4__sm_10x__default.modeling import (
        ModelingV2Qwen38FlashNextNvfp4Sm10xDefault,
        Qwen38FlashNextNvfp4Sm10xDefaultForConditionalGenerationV2,
    )

    ModelingV2Qwen38FlashNextNvfp4Sm10xDefault.check_deployment(model_config, llm_args, member)
    return Qwen38FlashNextNvfp4Sm10xDefaultForConditionalGenerationV2
