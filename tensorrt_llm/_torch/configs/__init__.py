# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from tensorrt_llm._torch.configs.beam import BeamConfig, TrtllmBeamConfig
from tensorrt_llm._torch.configs.cosmos3 import Cosmos3Config
from tensorrt_llm._torch.configs.cosmos3_edge import (
    Cosmos3EdgeConfig,
    Cosmos3EdgeProjectorConfig,
    Cosmos3EdgeTextConfig,
    Cosmos3EdgeVisionConfig,
)
from tensorrt_llm._torch.configs.deepseek_v3 import DeepseekV3Config
from tensorrt_llm._torch.configs.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41TextConfig,
    DeepseekV41VisionConfig,
)
from tensorrt_llm._torch.configs.deepseekv4 import DeepseekV4Config
from tensorrt_llm._torch.configs.ergo import ErgoConfig
from tensorrt_llm._torch.configs.exaone4_5 import Exaone4_5Config
from tensorrt_llm._torch.configs.gemma4 import (
    Gemma4AssistantConfig,
    Gemma4UnifiedAudioConfig,
    Gemma4UnifiedConfig,
    Gemma4UnifiedTextConfig,
    Gemma4UnifiedVisionConfig,
)
from tensorrt_llm._torch.configs.glm5_next import (
    Glm5NextConfig,
    Glm5NextTextConfig,
    Glm5NextVisionConfig,
)
from tensorrt_llm._torch.configs.inkling2 import (
    Inkling2Config,
    Inkling2TextConfig,
    Inkling2VisionConfig,
)
from tensorrt_llm._torch.configs.k3_dspark import K3DsparkConfig
from tensorrt_llm._torch.configs.kimi_k3 import KimiK3Config, KimiK3VisionConfig
from tensorrt_llm._torch.configs.kimi_k31 import KimiK31Config, KimiK31TextConfig
from tensorrt_llm._torch.configs.kimi_linear import KimiLinearConfig
from tensorrt_llm._torch.configs.laguna import LagunaConfig
from tensorrt_llm._torch.configs.minicpmv4_6 import MiniCPMV4_6Config, MiniCPMV4_6VisionConfig
from tensorrt_llm._torch.configs.mistral_large4 import MistralLarge4Config
from tensorrt_llm._torch.configs.musespark_open import MuseSparkOpenConfig
from tensorrt_llm._torch.configs.nemotron_h import NemotronHConfig
from tensorrt_llm._torch.configs.nemotron_shortcut import (
    NemotronShortcutConfig,
    NemotronShortcutTextConfig,
)
from tensorrt_llm._torch.configs.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)


def _register_custom_configs_with_transformers() -> None:
    # Make AutoConfig.from_pretrained / AutoTokenizer.from_pretrained accept
    # model_types that TRT-LLM understands but upstream transformers does not
    # (DeepSeek-V3.2, Kimi K2, Laguna, and Cosmos3 omni ship config.json with
    # these model_types and rely on TRT-LLM's local config workarounds;
    # likewise the gemma4_unified family).
    #
    # Without this, transformers 5.5.x falls back to a bare PreTrainedConfig
    # that lacks attributes like `max_position_embeddings`, and
    # AutoTokenizer.from_pretrained then raises AttributeError before any
    # tokenizer can be constructed. Bypass AutoConfig.register's model_type
    # consistency check for aliases (for example, DeepseekV3Config.model_type
    # is "deepseek_v3") by writing into the underlying mapping directly.
    # Prefer native classes except where TRT-LLM needs config normalization
    # that those classes do not provide.
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

    custom_configs = {
        "beam": TrtllmBeamConfig,
        # "cosmos3" is the canonical model_type; "cosmos3_omni" is kept as a
        # backward-compat alias for checkpoints that predate the rename.
        "cosmos3": Cosmos3Config,
        "cosmos3_omni": Cosmos3Config,
        "cosmos3_edge": Cosmos3EdgeConfig,
        "cosmos3_edge_text": Cosmos3EdgeTextConfig,
        "cosmos3_edge_vision": Cosmos3EdgeVisionConfig,
        "cosmos3_edge_projector": Cosmos3EdgeProjectorConfig,
        "deepseek_v32": DeepseekV3Config,
        "kimi_k2": DeepseekV3Config,
        "deepseek_v4": DeepseekV4Config,
        # DeepSeek-V4.1 composite multimodal config ("deepseek_v41") plus its two
        # sub-configs. V4.1 is NOT config-compatible with V4 (the compress_ratios
        # encoding changed kind, the FP8 block moved to 32x32, the router grew a
        # second bias, and Engram is reparameterized), so it gets its own family
        # rather than an alias onto "deepseek_v4".
        "deepseek_v41": DeepseekV41Config,
        "deepseek_v41_text": DeepseekV41TextConfig,
        "deepseek_v41_vision": DeepseekV41VisionConfig,
        "ergo": ErgoConfig,
        "exaone4_5": Exaone4_5Config,
        "glm5_next": Glm5NextConfig,
        "glm5_next_text": Glm5NextTextConfig,
        "glm5_next_vision": Glm5NextVisionConfig,
        "gemma4_assistant": Gemma4AssistantConfig,
        "inkling2": Inkling2Config,
        "inkling2_text": Inkling2TextConfig,
        "inkling2_vision": Inkling2VisionConfig,
        # Kimi K3 composite multimodal config ("kimi_k3") and its text config
        # ("kimi_linear"). pyexecutor.config_utils.load_pretrained_config keeps
        # the composite KimiK3Config when the checkpoint ships text+vision
        # sub-configs and multimodal is not disabled, and otherwise flattens to
        # the text config. Registering both here lets AutoConfig / AutoTokenizer
        # resolve them without trust_remote_code.
        # The MLA DSpark drafter checkpoint ships no auto_map, so AutoConfig
        # cannot resolve its model_type on its own.
        "k3_dspark": K3DsparkConfig,
        "kimi_k3": KimiK3Config,
        "kimi_k31": KimiK31Config,
        "kimi_linear": KimiLinearConfig,
        "laguna": LagunaConfig,
        # minicpmv4_6 is only registered in transformers>=5.7.0; register our
        # own composite config so AutoTokenizer.from_pretrained works on older
        # releases (the model itself is built via load_pretrained_config).
        "minicpmv4_6": MiniCPMV4_6Config,
        # Checkpoints can name either the composite config or its text decoder.
        NemotronShortcutConfig.model_type: NemotronShortcutConfig,
        NemotronShortcutTextConfig.model_type: NemotronShortcutTextConfig,
        "gemma4_unified": Gemma4UnifiedConfig,
        "gemma4_unified_text": Gemma4UnifiedTextConfig,
        "gemma4_unified_vision": Gemma4UnifiedVisionConfig,
        "gemma4_unified_audio": Gemma4UnifiedAudioConfig,
        "qwen4_exp_text": Qwen4ExpTextConfig,
        "qwen4_exp": Qwen4ExpConfig,
        "qwen4_exp_vision": Qwen4ExpVisionConfig,
        "qwen4_moe_text": Qwen4ExpTextConfig,
        "qwen4_moe": Qwen4ExpConfig,
        "qwen4_moe_vision": Qwen4ExpVisionConfig,
    }
    # Cosmos3Config resolves vision sub-configs via ``qwen3_vl_vision``; that
    # alias is only present in newer transformers releases.
    if "qwen3_vl_vision" not in CONFIG_MAPPING:
        CONFIG_MAPPING.register("qwen3_vl_vision", Qwen3VLVisionConfig, exist_ok=True)
    # Edge requires interleaved mRoPE and projector-derived vision fields, and
    # EXAONE 4.5 normalizes trailing MTP layer_types before validation.
    # Preserve any explicitly registered application provider in _extra_content.
    extra_content = CONFIG_MAPPING._extra_content
    override_config_types = {
        # Beam disables RoPE on full-attention layers.
        "beam",
        "cosmos3_edge",
        "cosmos3_edge_text",
        "cosmos3_edge_vision",
        # Ergo derives layer_types and sliding_window from the checkpoint.
        "ergo",
        "exaone4_5",
        # Inkling 2 derives the KV cache layout from local_layer_ids.
        "inkling2",
        "inkling2_text",
        "inkling2_vision",
        # The Qwen4-Exp decoder uses full_attention for indexed attention layers.
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4_exp_vision",
    }
    for model_type, config_class in custom_configs.items():
        if model_type in extra_content:
            continue
        if model_type in CONFIG_MAPPING and model_type not in override_config_types:
            continue
        CONFIG_MAPPING.register(model_type, config_class, exist_ok=True)

    # `nemotron_h` also needs an override rather than gap-fill.
    # transformers 5.5.x ships a native NemotronHConfig, but it cannot represent
    # dense Nemotron-H checkpoints: `hybrid_override_pattern` strings containing
    # "-" (MLP) layers raise `KeyError: '-'` during config construction, so
    # AutoConfig -- and therefore AutoTokenizer -- fails outright. Our
    # NemotronHConfig.from_dict delegates straight back to the native class for
    # every pattern transformers can express, so this only affects checkpoints
    # that cannot be loaded at all today.
    CONFIG_MAPPING.register("nemotron_h", NemotronHConfig, exist_ok=True)

    # Beam uses a tokenizer.json-backed fast tokenizer, including checkpoints
    # whose optional tokenizer_config.json does not name a tokenizer class.
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    AutoTokenizer.register(
        TrtllmBeamConfig, fast_tokenizer_class=PreTrainedTokenizerFast, exist_ok=True
    )


_register_custom_configs_with_transformers()
del _register_custom_configs_with_transformers

__all__ = [
    "BeamConfig",
    "Cosmos3Config",
    "Cosmos3EdgeConfig",
    "Cosmos3EdgeProjectorConfig",
    "Cosmos3EdgeTextConfig",
    "Cosmos3EdgeVisionConfig",
    "DeepseekV3Config",
    "DeepseekV41Config",
    "DeepseekV41TextConfig",
    "DeepseekV41VisionConfig",
    "DeepseekV4Config",
    "ErgoConfig",
    "Exaone4_5Config",
    "Glm5NextConfig",
    "Glm5NextTextConfig",
    "Glm5NextVisionConfig",
    "Gemma4AssistantConfig",
    "Gemma4UnifiedAudioConfig",
    "Gemma4UnifiedConfig",
    "Gemma4UnifiedTextConfig",
    "Gemma4UnifiedVisionConfig",
    "Inkling2Config",
    "Inkling2TextConfig",
    "Inkling2VisionConfig",
    "K3DsparkConfig",
    "KimiK3Config",
    "KimiK3VisionConfig",
    "KimiK31Config",
    "KimiK31TextConfig",
    "KimiLinearConfig",
    "LagunaConfig",
    "MiniCPMV4_6Config",
    "MiniCPMV4_6VisionConfig",
    "MistralLarge4Config",
    "MuseSparkOpenConfig",
    "NemotronHConfig",
    "NemotronShortcutConfig",
    "NemotronShortcutTextConfig",
    "Qwen4ExpConfig",
    "Qwen4ExpTextConfig",
    "Qwen4ExpVisionConfig",
    "TrtllmBeamConfig",
]
