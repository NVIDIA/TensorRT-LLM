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
"""CPU unit tests for Mistral 5 Flash config, loader, input, and serving plumbing."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from transformers import AutoConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import tensorrt_llm._torch.configs as torch_configs
import tensorrt_llm._torch.modeling_v2._router_index as router_index_mod
import tensorrt_llm._torch.models.modeling_mistral as modeling_mistral_mod
from tensorrt_llm._torch.configs import Mistral5FlashConfig, Mistral5FlashVisionConfig
from tensorrt_llm._torch.configs.mistral_5_flash import (
    DEFAULT_HYBRID_LAYER_PATTERN,
    fold_hybrid_layer_pattern,
)
from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import (
    MistralConfigLoader,
    _is_mistral_5_flash,
    adapt_config_dict,
    is_mistral_5_flash_checkpoint,
)
from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
from tensorrt_llm.checkpoint_format import CheckpointFormat
from tensorrt_llm.inputs.registry import create_input_processor
from tensorrt_llm.inputs.utils import NATIVE_MISTRAL_MODEL_TYPES, renders_from_loaded_media
from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
from tensorrt_llm.llmapi.llm_utils import ModelLoader
from tensorrt_llm.llmapi.reasoning.registry import (
    MODEL_TYPE_TO_REASONING_PARSER,
    ReasoningParserFactory,
    resolve_auto_reasoning_parser,
)
from tensorrt_llm.quantization.mode import QuantAlgo
from tensorrt_llm.sampling_params import GuidedDecodingParams
from tensorrt_llm.serve.extensions.mistral_5_flash import Mistral5FlashServingExtension
from tensorrt_llm.serve.openai_protocol.chat import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from tensorrt_llm.serve.parsers.tool.tool_parser_factory import (
    MODEL_TYPE_TO_TOOL_PARSER,
    ToolParserFactory,
    resolve_auto_tool_parser,
)
from tensorrt_llm.serve.serving_extensions import get_serving_extension, required_tool_choice_mode

pytestmark = pytest.mark.cpu_only


def _make_mistral_5_flash_params() -> dict[str, Any]:
    """Return a canonical Mistral 5 Flash params.json dictionary."""
    return {
        "dim": 5632,
        "n_layers": 92,
        "head_dim": 256,
        "hidden_dim": 22528,
        "n_heads": 32,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": 262144,
        "max_seq_len": 1048576,
        "rope_theta": 10000.0,
        "nope": "nope",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "hybrid_layer_pattern": DEFAULT_HYBRID_LAYER_PATTERN,
        "gdp": {
            "n_qk_heads": 40,
            "n_v_heads": 40,
            "qk_head_dim": 128,
            "v_head_dim": 64,
            "num_householder": 3,
            "conv_kernel_size": 4,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": -20.0},
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "wide_embedding": False,
                "retention": {"max_forget": 0.1},
            }
        },
        "dsa": {
            "topk": 2048,
            "n_heads": 8,
            "head_dim": 128,
            "rope_head_dim": 0,
            "match_nope": True,
            "ssmax_scaling": False,
            "norm_eps": 1e-6,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_expert_groups": 1,
            "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16,
            "expert_hidden_dim": 7168,
            "num_shared_experts": 1,
            "expert_latent_dim": 1536,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": "logit",
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "target_activation_layers": "-1",
            "is_moe": True,
            "nope": "nope",
        },
        "vision_encoder": {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 30,
            "num_attention_heads": 16,
            "head_dim": 128,
            "num_channels": 3,
            "image_size": 1540,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def _assert_mistral_5_flash_fields(cfg: Mistral5FlashConfig) -> None:
    assert isinstance(cfg, Mistral5FlashConfig)
    assert cfg.model_type == "mistral_5_flash"
    assert cfg.architectures == ["Mistral5FlashForConditionalGeneration"]
    assert cfg.num_hidden_layers == 56
    assert cfg.n_sublayers == 92
    assert len(cfg.block_types) == 56
    assert len(cfg.sublayer_indices) == 56

    counts = Counter(cfg.block_types)
    assert counts == {
        "linear_attention": 16,
        "mlp": 4,
        "shortcut_moe_attn": 12,
        "shortcut_moe_gdp": 24,
    }
    assert cfg.sublayer_indices[:8] == [0, 1, 2, 3, 4, 5, 7, 9]
    assert cfg.sublayer_indices[-3:] == [89, 90, 91]

    # GDP settings
    assert cfg.gdp_num_heads == 40
    assert cfg.gdp_num_groups == 40
    assert cfg.gdp_key_head_dim == 128
    assert cfg.gdp_head_dim == 64
    assert cfg.gdp_num_householder == 3
    assert cfg.gdp_conv_kernel == 4
    assert cfg.gdp_g_clamp_value == pytest.approx(20.0)
    assert cfg.gdp_conv_dim == 28160
    assert (cfg.gdp_conv_dim - 40 * 64) // (2 * 128) == 100

    # Wide residual
    assert cfg.wide_residual_num_streams == 3
    assert cfg.wide_residual_retention_max_forget == pytest.approx(0.1)
    assert cfg.residual_in_fp32 is True

    # DSA sparse MQA and FP8 indexer
    assert cfg.index_topk == 2048
    assert cfg.index_n_heads == 8
    assert cfg.index_head_dim == 128
    assert cfg.dsa_fp8_indexer is True
    assert cfg.dsa_fp8_kv_cache is True
    assert cfg.index_sharing.count("full") == 12
    assert cfg.index_sharing.count("off") == 44
    assert cfg.index_topk_pattern.count("F") == 12
    assert cfg.index_topk_pattern.count("D") == 44

    # Latent shortcut MoE
    assert cfg.n_routed_experts == 512
    assert cfg.num_experts_per_tok == 10
    assert cfg.routed_scaling_factor == pytest.approx(3.16)
    assert cfg.moe_latent_size == 1536
    assert cfg.moe_intermediate_size == 7168
    assert cfg.moe_shared_expert_intermediate_size == 7168
    assert cfg.moe_router_bias_space == "logit"
    assert cfg.activation_clamp_value == pytest.approx(16.0)
    assert cfg.mxfp4_routed_experts is True

    # MTP
    assert cfg.mtp_num_hidden_layers == 1
    assert cfg.mtp_depth == 3
    assert cfg.mtp_use_repeated_layer is True
    assert cfg.moe_shortcut_disable_mtp is True

    # Unembedding logits
    assert cfg.unemb_logits_in_fp32 is True

    # Vision
    assert cfg.has_vision is True
    vision = cfg.vision_config
    assert isinstance(vision, Mistral5FlashVisionConfig)
    assert vision.model_type == "mistral_5_flash_vision"
    assert vision.num_hidden_layers == 30
    assert vision.hidden_size == 2048
    assert vision.intermediate_size == 6144
    assert vision.num_attention_heads == 16
    assert vision.head_dim == 128
    assert vision.image_size == 1540
    assert vision.patch_size == 14
    assert vision.spatial_merge_size == 2
    assert vision.projector_gelu_tanh_approximate is True
    assert cfg.image_token_id == 10
    assert cfg.image_break_token_id == 12
    assert cfg.image_end_token_id == 13
    assert cfg.get_text_config() is cfg


def test_fold_hybrid_layer_pattern_92_to_56() -> None:
    block_types, sublayer_indices, sublayer_to_block = fold_hybrid_layer_pattern(
        DEFAULT_HYBRID_LAYER_PATTERN
    )
    assert len(DEFAULT_HYBRID_LAYER_PATTERN) == 92
    assert len(block_types) == 56
    assert len(sublayer_indices) == 56
    assert set(sublayer_to_block.keys()) == set(range(92))
    assert max(sublayer_to_block.values()) == 55
    for block_idx, sub_idx in enumerate(sublayer_indices):
        assert sublayer_to_block[sub_idx] == block_idx

    with pytest.raises(ValueError, match="must not be empty"):
        fold_hybrid_layer_pattern("")
    with pytest.raises(ValueError, match="Unexpected symbol"):
        fold_hybrid_layer_pattern("M?E")


def test_config_exports_autoconfig_and_validation(tmp_path: Path) -> None:
    assert "Mistral5FlashConfig" in torch_configs.__all__
    assert "Mistral5FlashVisionConfig" in torch_configs.__all__
    assert CONFIG_MAPPING["mistral_5_flash"] is Mistral5FlashConfig
    assert CONFIG_MAPPING["mistral_5_flash_vision"] is Mistral5FlashVisionConfig

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_5_flash"}))
    auto_cfg = AutoConfig.from_pretrained(str(tmp_path))
    assert isinstance(auto_cfg, Mistral5FlashConfig)
    assert auto_cfg.architectures == ["Mistral5FlashForCausalLM"]

    with pytest.raises(ValueError, match="num_key_value_heads"):
        Mistral5FlashConfig(num_attention_heads=32, num_key_value_heads=3)
    with pytest.raises(ValueError, match="gdp_num_groups"):
        Mistral5FlashConfig(gdp_num_heads=40, gdp_num_groups=3)
    with pytest.raises(ValueError, match="num_experts_per_tok"):
        Mistral5FlashConfig(n_routed_experts=8, num_experts_per_tok=9)
    with pytest.raises(ValueError, match="index_topk"):
        Mistral5FlashConfig(index_topk=0)
    with pytest.raises(ValueError, match="gdp_g_clamp_value"):
        Mistral5FlashConfig(gdp_g_clamp_value=0.0)
    with pytest.raises(ValueError, match="moe_router_bias_space"):
        Mistral5FlashConfig(moe_router_bias_space="invalid")

    bad_sharing = Mistral5FlashConfig(
        hybrid_layer_pattern="M*",
        index_sharing=["off", "bad_role"],
    )
    with pytest.raises(ValueError, match="index_sharing entries"):
        _ = bad_sharing.index_topk_pattern


def test_adapt_config_dict_and_loader_precedence(tmp_path: Path) -> None:
    params = _make_mistral_5_flash_params()
    original = deepcopy(params)
    # Includes num_shared_experts > 0 to verify Mistral 5 Flash matches before Mistral Large 3.
    assert _is_mistral_5_flash(params) is True

    cfg = adapt_config_dict(params)
    assert params == original
    _assert_mistral_5_flash_fields(cfg)

    assert is_mistral_5_flash_checkpoint(tmp_path) is False
    (tmp_path / "params.json").write_text(json.dumps(params))
    assert is_mistral_5_flash_checkpoint(tmp_path) is True

    loader = MistralConfigLoader()
    loaded_cfg = loader.load_pretrained_config(str(tmp_path))
    _assert_mistral_5_flash_fields(loaded_cfg)
    assert isinstance(
        load_pretrained_config(str(tmp_path), checkpoint_format="mistral"),
        Mistral5FlashConfig,
    )
    assert isinstance(
        ModelLoader.load_hf_model_config(str(tmp_path), checkpoint_format="mistral"),
        Mistral5FlashConfig,
    )

    model_cfg = loader.load(str(tmp_path))
    assert isinstance(model_cfg.pretrained_config, Mistral5FlashConfig)
    assert model_cfg.quant_config.quant_algo == QuantAlgo.W4A16_MXFP4
    assert model_cfg.quant_config.group_size == 32
    assert model_cfg._frozen is True

    # Non-MXFP4 checkpoints leave QuantConfig unquantized.
    bf16_dir = tmp_path / "bf16"
    bf16_dir.mkdir()
    bf16_params = _make_mistral_5_flash_params()
    bf16_params.pop("converted")
    bf16_params["moe"]["experts_fake_quant"] = None
    (bf16_dir / "params.json").write_text(json.dumps(bf16_params))
    bf16_model_cfg = loader.load(str(bf16_dir))
    assert bf16_model_cfg.pretrained_config.mxfp4_routed_experts is False
    assert bf16_model_cfg.quant_config.quant_algo is None


def test_text_only_and_multimodal_fallback_adaptation() -> None:
    params = _make_mistral_5_flash_params()
    vision = params.pop("vision_encoder")
    text_cfg = adapt_config_dict(params)
    assert isinstance(text_cfg, Mistral5FlashConfig)
    assert text_cfg.architectures == ["Mistral5FlashForCausalLM"]
    assert text_cfg.has_vision is False
    assert text_cfg.image_token_id is None
    assert text_cfg.image_break_token_id is None
    assert text_cfg.image_end_token_id is None

    mm_params = _make_mistral_5_flash_params()
    mm_params.pop("vision_encoder")
    mm_params["multimodal"] = {
        "vision_encoder_args": {
            "hidden_size": vision["hidden_size"],
            "intermediate_size": vision["intermediate_size"],
            "num_hidden_layers": vision["num_hidden_layers"],
            "num_attention_heads": vision["num_attention_heads"],
            "image_size": vision["image_size"],
            "patch_size": vision["patch_size"],
        },
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "spatial_merge_size": 2,
        "use_mlp_bias": True,
    }
    mm_cfg = adapt_config_dict(mm_params)
    assert isinstance(mm_cfg, Mistral5FlashConfig)
    assert mm_cfg.has_vision is True
    assert mm_cfg.vision_config is not None
    assert mm_cfg.vision_config.adapter_bias is True


def test_adapt_config_dict_rejects_invalid_mistral_5_flash_params() -> None:
    bad_pattern = _make_mistral_5_flash_params()
    bad_pattern["hybrid_layer_pattern"] = "M*"
    with pytest.raises(ValueError, match="hybrid_layer_pattern has 2 sublayers"):
        adapt_config_dict(bad_pattern)

    bad_gdp = _make_mistral_5_flash_params()
    bad_gdp["gdp"]["n_v_heads"] = 20
    with pytest.raises(ValueError, match="Mistral 5 Flash GDP"):
        adapt_config_dict(bad_gdp)

    bad_moe_pos = _make_mistral_5_flash_params()
    bad_moe_pos["moe"]["shortcut_moe_pos1"] = False
    with pytest.raises(ValueError, match="shortcut_moe_pos1"):
        adapt_config_dict(bad_moe_pos)

    bad_moe_norm = _make_mistral_5_flash_params()
    bad_moe_norm["moe"]["expert_latent_rms_norm"] = False
    with pytest.raises(ValueError, match="expert_latent_rms_norm"):
        adapt_config_dict(bad_moe_norm)


@pytest.mark.parametrize(
    "checkpoint_format",
    [CheckpointFormat.MISTRAL, CheckpointFormat.MISTRAL_LARGE_3],
)
def test_model_loader_mistral_5_flash_quant_hook(
    tmp_path: Path,
    checkpoint_format: CheckpointFormat,
) -> None:
    params = _make_mistral_5_flash_params()
    (tmp_path / "params.json").write_text(json.dumps(params))

    llm_args = TorchLlmArgs(
        model=str(tmp_path),
        checkpoint_format=checkpoint_format,
        skip_tokenizer_init=True,
    )
    loader = ModelLoader(llm_args)
    assert loader._is_mistral_5_flash_checkpoint() is True
    assert loader._update_from_hf_quant_config() is False

    # HF format must not treat params.json as Mistral-native.
    hf_args = TorchLlmArgs(
        model=str(tmp_path),
        checkpoint_format=CheckpointFormat.HF,
        skip_tokenizer_init=True,
    )
    assert ModelLoader(hf_args)._is_mistral_5_flash_checkpoint() is False

    # ModelLoader reads inline quantization_config from params.json.
    quant_dir = tmp_path / "quantized"
    quant_dir.mkdir()
    quant_params = _make_mistral_5_flash_params()
    quant_params["quantization_config"] = {"quant_method": "mxfp4"}
    (quant_dir / "params.json").write_text(json.dumps(quant_params))
    quant_args = TorchLlmArgs(
        model=str(quant_dir),
        checkpoint_format=checkpoint_format,
        skip_tokenizer_init=True,
    )
    assert ModelLoader(quant_args)._update_from_hf_quant_config() is True
    assert quant_args.quant_config.quant_algo is not None
    assert quant_args.quant_config.group_size == 32


@pytest.mark.parametrize(
    "checkpoint_format",
    [CheckpointFormat.MISTRAL, CheckpointFormat.MISTRAL_LARGE_3],
)
def test_create_input_processor_mistral_v2_dispatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint_format: CheckpointFormat,
) -> None:
    cfg = Mistral5FlashConfig(vision_config=Mistral5FlashVisionConfig())
    created: list[tuple[type, str]] = []

    class _FakeV2Processor:
        def __init__(self, model_path: str, config: Any, tokenizer: Any, **kwargs: Any) -> None:
            del config, tokenizer, kwargs
            created.append((type(self), model_path))

    class _FakeNativeProcessor:
        def __init__(self, model_path: str, config: Any, tokenizer: Any, **kwargs: Any) -> None:
            del config, tokenizer, kwargs
            created.append((type(self), model_path))

    monkeypatch.setattr(
        MistralConfigLoader,
        "load",
        lambda self, path: SimpleNamespace(pretrained_config=cfg),
    )
    monkeypatch.setattr(
        modeling_mistral_mod,
        "MistralNativeInputProcessor",
        _FakeNativeProcessor,
    )

    # Dispatches to the Modeling V2 processor when registered.
    monkeypatch.setattr(
        router_index_mod,
        "modeling_v2_input_processor",
        lambda config: _FakeV2Processor if config is cfg else None,
    )
    proc_v2 = create_input_processor("/fake/m5f", None, checkpoint_format)
    assert isinstance(proc_v2, _FakeV2Processor)

    # Falls back to MistralNativeInputProcessor when no V2 processor matches.
    monkeypatch.setattr(router_index_mod, "modeling_v2_input_processor", lambda config: None)
    proc_native = create_input_processor("/fake/m5f", None, checkpoint_format)
    assert isinstance(proc_native, _FakeNativeProcessor)
    assert created == [
        (_FakeV2Processor, "/fake/m5f"),
        (_FakeNativeProcessor, "/fake/m5f"),
    ]


def test_native_mistral_model_types_includes_mistral_5_flash() -> None:
    assert "mistral_5_flash" in NATIVE_MISTRAL_MODEL_TYPES
    assert renders_from_loaded_media("mistral_5_flash") is True


def test_auto_detection_reuses_mistral_large_4_parsers(tmp_path: Path) -> None:
    """Auto-detect ``mistral_large_4`` tool and reasoning parsers for ``mistral_5_flash``."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_5_flash"}))

    assert resolve_auto_tool_parser(str(tmp_path)) == "mistral_large_4"
    assert resolve_auto_reasoning_parser(str(tmp_path)) == "mistral_large_4"
    assert MODEL_TYPE_TO_TOOL_PARSER["mistral_5_flash"] == "mistral_large_4"
    assert MODEL_TYPE_TO_REASONING_PARSER["mistral_5_flash"] == "mistral_large_4"


def test_mistral_5_flash_serving_extension_contracts() -> None:
    """Verify serving extension properties and forced ``llguidance`` tool grammar rules."""
    ext = get_serving_extension("mistral_5_flash")
    assert isinstance(ext, Mistral5FlashServingExtension)
    assert ext.tool_call_id_type == "mistral"
    assert ext.ignores_server_chat_template is True
    assert ext.required_tool_choice_mode() == "native"
    assert required_tool_choice_mode("mistral_5_flash") == "native"

    tool_schema = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    recorded_calls: list[tuple[list[dict[str, Any]], Any, bool]] = []

    class _FakeMistralTokenizer:
        def llguidance_tool_grammar(
            self,
            tools: list[dict[str, Any]],
            choice: Any,
            parallel_tool_calls: bool,
        ) -> str:
            recorded_calls.append((tools, choice, parallel_tool_calls))
            return "start: /[a-z]+/"

    tokenizer = _FakeMistralTokenizer()
    req_required = ChatCompletionRequest(
        model="mistral-5-flash",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=[tool_schema],
        tool_choice="required",
    )
    guided = ext.forced_tool_call_decoding(
        req_required,
        tokenizer,
        tool_parser="mistral_large_4",
        guided_decoding_backend="llguidance",
    )
    assert isinstance(guided, GuidedDecodingParams)
    assert guided.grammar == "start: /[a-z]+/"
    assert recorded_calls[-1][1] == "required"
    assert recorded_calls[-1][2] is True

    req_named = ChatCompletionRequest(
        model="mistral-5-flash",
        messages=[{"role": "user", "content": "Weather in Paris?"}],
        tools=[tool_schema],
        tool_choice=ChatCompletionNamedToolChoiceParam(
            type="function", function={"name": "get_weather"}
        ),
    )
    guided_named = ext.forced_tool_call_decoding(
        req_named,
        tokenizer,
        tool_parser="mistral_large_4",
        guided_decoding_backend="llguidance",
    )
    assert isinstance(guided_named, GuidedDecodingParams)
    assert recorded_calls[-1][2] is False

    for backend in ("xgrammar", None):
        with pytest.raises(ValueError, match="llguidance"):
            ext.forced_tool_call_decoding(
                req_required,
                tokenizer,
                tool_parser="mistral_large_4",
                guided_decoding_backend=backend,
            )

    req_auto = ChatCompletionRequest(
        model="mistral-5-flash",
        messages=[{"role": "user", "content": "Hello"}],
        tools=[tool_schema],
        tool_choice="auto",
    )
    assert (
        ext.forced_tool_call_decoding(
            req_auto,
            tokenizer,
            tool_parser="mistral_large_4",
            guided_decoding_backend="llguidance",
        )
        is None
    )
    assert (
        ext.forced_tool_call_decoding(
            req_required,
            tokenizer,
            tool_parser="qwen3",
            guided_decoding_backend="llguidance",
        )
        is None
    )


def _sample_tools() -> list[ChatCompletionToolsParam]:
    return [
        ChatCompletionToolsParam.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    },
                },
            }
        ),
        ChatCompletionToolsParam.model_validate(
            {
                "type": "function",
                "function": {
                    "name": "record_key",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                    },
                },
            }
        ),
    ]


def test_reasoning_and_tool_parsers_single_parallel_and_combined() -> None:
    """Verify one-shot parsing for single, parallel, and combined reasoning + tool outputs."""
    tools = _sample_tools()
    reasoning_name = MODEL_TYPE_TO_REASONING_PARSER["mistral_5_flash"]
    tool_name = MODEL_TYPE_TO_TOOL_PARSER["mistral_5_flash"]
    reasoning_parser = ReasoningParserFactory.create_reasoning_parser(reasoning_name)
    tool_parser = ToolParserFactory.parsers[tool_name]()

    single = tool_parser.detect_and_parse(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "unit": "c"}</s>',
        tools,
    )
    assert single.normal_text == ""
    assert [(c.name, json.loads(c.parameters)) for c in single.calls] == [
        ("get_weather", {"city": "Paris", "unit": "c"})
    ]

    parallel = tool_parser.detect_and_parse(
        '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        '[TOOL_CALLS]record_key[ARGS]{"key": "zq-7f3k"}</s>',
        tools,
    )
    assert [(c.name, json.loads(c.parameters)) for c in parallel.calls] == [
        ("get_weather", {"city": "Paris"}),
        ("record_key", {"key": "zq-7f3k"}),
    ]

    combined_raw = (
        "[THINK]Check weather first.[/THINK]"
        'Checking now.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "unit": "c"}</s>'
    )
    reasoned = reasoning_parser.parse(combined_raw)
    assert reasoned.reasoning_content == "Check weather first."
    parsed = tool_parser.detect_and_parse(reasoned.content or "", tools)
    assert parsed.normal_text == "Checking now."
    assert [(c.name, json.loads(c.parameters)) for c in parsed.calls] == [
        ("get_weather", {"city": "Paris", "unit": "c"})
    ]


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 11])
def test_reasoning_and_tool_parsers_streaming_across_chunk_boundaries(chunk_size: int) -> None:
    """Confirm streamed reasoning + parallel tool parsing matches one-shot parsing."""
    tools = _sample_tools()
    reasoning_name = MODEL_TYPE_TO_REASONING_PARSER["mistral_5_flash"]
    tool_name = MODEL_TYPE_TO_TOOL_PARSER["mistral_5_flash"]
    raw = (
        "[THINK]Plan both calls carefully.[/THINK]"
        'Calling tools.[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "unit": "c"}'
        '[TOOL_CALLS]record_key[ARGS]{"key": "zq-7f3k"}</s>'
    )
    expected_reasoning = ReasoningParserFactory.create_reasoning_parser(reasoning_name).parse(raw)
    expected_tools = ToolParserFactory.parsers[tool_name]().detect_and_parse(
        expected_reasoning.content or "", tools
    )

    r_parser = ReasoningParserFactory.create_reasoning_parser(reasoning_name)
    t_parser = ToolParserFactory.parsers[tool_name]()
    streamed_reasoning: list[str] = []
    streamed_normal: list[str] = []
    assembled_calls: dict[int, list[str]] = {}
    call_names: dict[int, str] = {}

    def _consume_tool_res(res: Any) -> None:
        if res.normal_text:
            streamed_normal.append(res.normal_text)
        for item in res.calls:
            if item.name is not None:
                call_names[item.tool_index] = item.name
            assembled_calls.setdefault(item.tool_index, []).append(item.parameters)

    for pos in range(0, len(raw), chunk_size):
        r_res = r_parser.parse_delta(raw[pos : pos + chunk_size])
        if r_res.reasoning_content:
            streamed_reasoning.append(r_res.reasoning_content)
        if r_res.content:
            _consume_tool_res(t_parser.parse_streaming_increment(r_res.content, tools))

    r_final = r_parser.finish()
    if r_final.reasoning_content:
        streamed_reasoning.append(r_final.reasoning_content)
    if r_final.content:
        _consume_tool_res(t_parser.parse_streaming_increment(r_final.content, tools))
    _consume_tool_res(t_parser.finish(tools))

    assert "".join(streamed_reasoning) == expected_reasoning.reasoning_content
    assert "".join(streamed_normal).strip() == expected_tools.normal_text
    streamed_pairs = [
        (call_names[idx], json.loads("".join(assembled_calls[idx]))) for idx in sorted(call_names)
    ]
    expected_pairs = [(c.name, json.loads(c.parameters)) for c in expected_tools.calls]
    assert streamed_pairs == expected_pairs
