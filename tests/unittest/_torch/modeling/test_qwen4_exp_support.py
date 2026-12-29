# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
from torch import nn

from tensorrt_llm._errors import UnsupportedError
from tensorrt_llm.llmapi.llm_args import (
    DecodingBaseConfig,
    DFlashDecodingConfig,
    Eagle3DecodingConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    SADecodingConfig,
    SAEnhancerConfig,
    SaveHiddenStatesDecodingConfig,
)


def _text_config_dict() -> dict:
    return {
        "model_type": "qwen4_exp_text",
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": 128,
        "num_hidden_layers": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "full_attention_interval": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "vocab_size": 1024,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "mamba_ssm_dtype": "float32",
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "hidden_act": "silu",
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [2],
        "ple_embed_dim": 128,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 2048,
        "make_ngram_vocab_size_divisible_by": 128,
        "split_ngram_parts": 128,
        "output_gate_type": "sigmoid",
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 32,
        "indexer_budget": 64,
        "indexer_compress_ratio": 4,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [3, 3, 2],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000,
            "rope_type": "default",
        },
    }


@pytest.mark.cpu_only
def test_config_types_are_registered_with_transformers() -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.qwen4_exp import configuration_qwen4_exp as native

    from tensorrt_llm._torch.configs import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig

    assert CONFIG_MAPPING["qwen4_exp"] is native.Qwen4ExpConfig
    assert CONFIG_MAPPING["qwen4_exp_text"] is native.Qwen4ExpTextConfig
    assert CONFIG_MAPPING["qwen4_exp_vision"] is native.Qwen4ExpVisionConfig
    assert CONFIG_MAPPING["qwen4_moe"] is Qwen4ExpConfig
    assert CONFIG_MAPPING["qwen4_moe_text"] is Qwen4ExpTextConfig
    assert CONFIG_MAPPING["qwen4_moe_vision"] is Qwen4ExpVisionConfig


def test_vision_config_default_matches_text_projection_width() -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpVisionConfig

    assert Qwen4ExpVisionConfig().out_hidden_size == 2560


@pytest.mark.cpu_only
def test_config_normalizes_hf_qsa_layer_alias() -> None:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpTextConfig as HFQwen4ExpTextConfig,
    )

    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import get_qwen3_hybrid_layer_types

    layers = (["linear_attention"] * 3 + ["full_attention"]) * 12
    native = HFQwen4ExpTextConfig(num_hidden_layers=len(layers), layer_types=layers)
    config = Qwen4ExpTextConfig.from_dict(native.to_dict())
    assert get_qwen3_hybrid_layer_types(config) == layers

    fields = _text_config_dict()
    fields["layer_types"][-2:] = ["qwen_sparse_attention", "deepseek_sparse_attention"]
    config = Qwen4ExpTextConfig.from_dict(fields)
    assert config.layer_types[-2:] == ["full_attention", "full_attention"]


@pytest.mark.cpu_only
def test_native_qwen4_exp_schedule_overrides(tmp_path) -> None:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import (
        Qwen4ExpConfig as HFQwen4ExpConfig,
    )

    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.bindings import DataType

    native = HFQwen4ExpConfig(
        architectures=["Qwen4ExpForCausalLM"],
        text_config={"num_hidden_layers": 48, "num_attention_heads": 24},
        dtype="float16",
    )
    native.save_pretrained(tmp_path)

    def load(**overrides):
        return ModelConfig.from_pretrained(
            str(tmp_path), model_kwargs=overrides, moe_backend="CUTLASS"
        )

    schedule = native.to_dict()["text_config"]["layer_types"]
    model = load(layer_types=schedule)
    assert isinstance(model.pretrained_config, Qwen4ExpTextConfig)
    assert model.pretrained_config.layer_types.count("full_attention") == 12
    assert schedule.count("indexed_attention") == 12
    binding = model.get_bindings_model_config(tokens_per_block=32)
    assert binding.num_heads == 24
    assert binding.data_type == DataType.HALF

    short = load(num_hidden_layers=4, layer_types=schedule[:4], dtype="bfloat16")
    assert short.pretrained_config.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    assert short.pretrained_config.dtype == torch.bfloat16
    short = load(text_config={"num_hidden_layers": 4, "full_attention_interval": 2})
    assert short.pretrained_config.layer_types == ["linear_attention", "full_attention"] * 2

    flat = HFQwen4ExpConfig.from_dict(
        {"language_model_only": True, "num_hidden_layers": 48, "num_attention_heads": 24}
    )
    flat.save_pretrained(tmp_path)
    config = load().pretrained_config
    assert isinstance(config, Qwen4ExpTextConfig)
    assert (config.num_hidden_layers, config.num_attention_heads) == (48, 24)


@pytest.mark.cpu_only
def test_language_only_config_flattens_to_text_without_remote_code(tmp_path) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config

    config_dict = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "language_model_only": True,
        "text_config": _text_config_dict(),
        "vision_config": {
            "model_type": "qwen4_exp_vision",
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "out_hidden_size": 128,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config_dict))

    config = load_pretrained_config(str(tmp_path))

    assert isinstance(config, Qwen4ExpTextConfig)
    assert config.architectures == ["Qwen4ExpForCausalLM"]


@pytest.mark.cpu_only
def test_composite_config_preserves_vision_without_remote_code(tmp_path) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm.bindings import DataType

    config_dict = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": _text_config_dict(),
        "vision_config": {
            # Match the early checkpoint spelling normalized by the adapter.
            "model_type": "qwen4_exp",
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 128,
            "deepstack_visual_indexes": [],
        },
    }
    config_dict["text_config"].pop("torch_dtype")
    (tmp_path / "config.json").write_text(json.dumps(config_dict))

    model = ModelConfig.from_pretrained(str(tmp_path), moe_backend="CUTLASS")
    config = model.pretrained_config

    assert isinstance(config, Qwen4ExpConfig)
    assert isinstance(config.text_config, Qwen4ExpTextConfig)
    assert isinstance(config.vision_config, Qwen4ExpVisionConfig)
    assert config.architectures == ["Qwen4ExpForConditionalGeneration"]
    assert config.text_config.architectures == ["Qwen4ExpForCausalLM"]
    assert config.vision_config.model_type == "qwen4_exp_vision"
    assert config.vision_config.out_hidden_size == config.text_config.hidden_size
    binding = model.get_bindings_model_config(tokens_per_block=32)
    assert binding.num_heads == config.text_config.num_attention_heads
    assert binding.data_type == DataType.BF16


@pytest.mark.cpu_only
@pytest.mark.parametrize("language_model_only", [False, True])
def test_qwen4_moe_release_config_loads_as_qwen4_exp(tmp_path, language_model_only) -> None:
    """Resolve qwen4_moe release checkpoints through AutoConfig and load_pretrained_config."""
    from transformers import AutoConfig

    from tensorrt_llm._torch.configs import Qwen4ExpConfig, Qwen4ExpTextConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config
    from tensorrt_llm.inputs.model_config import resolve_top_level_model_type

    text_config = {**_text_config_dict(), "model_type": "qwen4_moe_text"}
    text_config.pop("architectures")
    config_dict = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "language_model_only": language_model_only,
        "text_config": text_config,
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "out_hidden_size": text_config["hidden_size"],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config_dict))

    auto_config = AutoConfig.from_pretrained(str(tmp_path))
    assert isinstance(auto_config, Qwen4ExpConfig)
    assert resolve_top_level_model_type(auto_config) == "qwen4_exp"

    config = load_pretrained_config(str(tmp_path))

    if language_model_only:
        assert isinstance(config, Qwen4ExpTextConfig)
        assert config.model_type == "qwen4_exp_text"
        assert config.architectures == ["Qwen4ExpForCausalLM"]
        assert resolve_top_level_model_type(config) == "qwen4_exp_text"
    else:
        assert isinstance(config, Qwen4ExpConfig)
        assert config.model_type == "qwen4_exp"
        assert config.text_config.model_type == "qwen4_exp_text"
        assert config.architectures == ["Qwen4ExpForConditionalGeneration"]
        assert config.vision_config.model_type == "qwen4_exp_vision"
        assert resolve_top_level_model_type(config) == "qwen4_exp"


@pytest.mark.cpu_only
def test_qwen4_moe_model_type_resolves_the_multimodal_placeholders() -> None:
    """Resolve qwen4_moe to the same multimodal placeholders and STRING format as qwen4_exp."""
    from tensorrt_llm.inputs import ContentFormat
    from tensorrt_llm.inputs.registry import MULTIMODAL_PLACEHOLDER_REGISTRY as registry

    for modality in ("image", "video"):
        assert registry.is_valid("qwen4_moe", modality)
        assert registry.get_placeholder("qwen4_moe", modality) == registry.get_placeholder(
            "qwen4_exp", modality
        )
    assert registry.get_registered_modalities("qwen4_moe") == registry.get_registered_modalities(
        "qwen4_exp"
    )
    assert registry.get_content_format("qwen4_exp") == ContentFormat.STRING
    assert registry.get_content_format("qwen4_moe") == ContentFormat.STRING


@pytest.mark.cpu_only
def test_qwen4_exp_input_processor_expands_native_token_ids(monkeypatch) -> None:
    """Detect input_ids support in __init__, expand native IDs, and keep embedding detokenization."""
    from tensorrt_llm._torch.models.modeling_qwen2vl import Qwen2VLInputProcessorBase
    from tensorrt_llm._torch.models.modeling_qwen3vl import Qwen3VLInputProcessorBase
    from tensorrt_llm._torch.models.modeling_qwen4_exp import (
        Qwen4ExpInputProcessor,
        _processor_process_videos,
    )

    vision_start, image_pad, vision_end = 248053, 248056, 248054
    captured: dict[str, object] = {}

    class _FakeProcessor:
        def __call__(self, images=None, text=None, videos=None, input_ids=None, **kwargs):
            captured.update(text=text, input_ids=input_ids)
            expanded = [
                tok for t in input_ids[0] for tok in ([image_pad] * 4 if t == image_pad else [t])
            ]
            ids = torch.tensor([expanded], dtype=torch.long)
            return {
                "input_ids": ids,
                "attention_mask": torch.ones_like(ids),
                "pixel_values": torch.zeros((16, 8)),
                "image_grid_thw": torch.tensor([[1, 4, 4]]),
            }

    class _TextOnlyProcessor:
        def __call__(self, images=None, text=None, videos=None, **kwargs):
            return {"text": text}

    def _build_processor(hf_processor):
        def _fake_super_init(self, *args, **kwargs):
            self._config = SimpleNamespace(
                image_token_id=image_pad,
                video_token_id=248057,
                vision_start_token_id=vision_start,
                vision_end_token_id=vision_end,
                vision_config=SimpleNamespace(spatial_merge_size=2),
            )
            self._dtype = torch.bfloat16
            self._processor = hf_processor
            self._vision_gpu_normalize = False

        monkeypatch.setattr(Qwen3VLInputProcessorBase, "__init__", _fake_super_init)
        return Qwen4ExpInputProcessor("unused", None, None)

    proc = _build_processor(_FakeProcessor())
    assert proc.supports_token_id_mm_expansion is True
    assert proc.prefers_native_mm_token_ids is True
    proc.get_mrope_config = lambda ids, *_: {
        "mrope_position_ids": torch.zeros((3, 1, ids.shape[1]))
    }

    prompt_ids = [10, 11, vision_start, image_pad, vision_end, 12, 13]
    expected_ids = [10, 11, vision_start, *([image_pad] * 4), vision_end, 12, 13]
    for image_payload, proc_kwargs in (
        ([torch.zeros((3, 16, 16))], {}),
        # Single CHW tensor payload must not fail with ambiguous tensor truthiness.
        (torch.zeros((3, 16, 16)), {"do_rescale": False}),
    ):
        expanded_ids, extra = proc(
            {
                "prompt_token_ids": prompt_ids,
                "multi_modal_data": {"image": image_payload},
                "mm_processor_kwargs": proc_kwargs,
            },
            sampling_params=None,
        )
        assert captured == {"text": None, "input_ids": [prompt_ids]}
        assert expanded_ids == expected_ids
        assert extra is not None and "image" in extra["multimodal_data"]

    # Caller-supplied mm_processor_kwargs must not smuggle reserved prompt keys.
    for bad_key in ("text", "input_ids"):
        with pytest.raises(ValueError, match="reserved key"):
            proc(
                {
                    "prompt_token_ids": prompt_ids,
                    "multi_modal_data": {"image": [torch.zeros((3, 16, 16))]},
                    "mm_processor_kwargs": {bad_key: "injected"},
                },
                sampling_params=None,
            )

    # Empty media: returns prompt_token_ids (honoring truncation), rejects stray media pads.
    assert proc({"prompt_token_ids": [10, 11, 12], "multi_modal_data": {}}, None) == (
        [10, 11, 12],
        None,
    )
    assert proc(
        {"prompt_token_ids": [10, 11, 12], "multi_modal_data": {}},
        SimpleNamespace(truncate_prompt_tokens=2),
    ) == ([11, 12], None)
    with pytest.raises(ValueError, match="got 0 image"):
        proc({"prompt_token_ids": prompt_ids, "multi_modal_data": {"image": []}}, None)

    # Processors without an input_ids parameter stay on the detokenization text path.
    unsupported = _build_processor(_TextOnlyProcessor())
    assert unsupported.supports_token_id_mm_expansion is False
    assert unsupported.prefers_native_mm_token_ids is False
    seen_text: list[str] = []
    unsupported._detokenize_to_text_prompt = lambda inp, sp: {**inp, "prompt": "decoded"}
    unsupported.call_with_text_prompt = lambda inp, sp: (
        seen_text.append(inp["prompt"]) or [1],
        None,
    )
    assert unsupported(
        {"prompt_token_ids": [1], "multi_modal_data": {"image": [object()]}}, None
    ) == ([1], None)
    assert seen_text == ["decoded"]

    # Public attach_multimodal_embeddings wrapper detokenizes prompt_token_ids before Qwen2VL base.
    seen_embed_prompts: list[str | None] = []
    proc._detokenize_to_text_prompt = lambda inp, sp: {**inp, "prompt": "decoded_embed"}
    monkeypatch.setattr(
        Qwen2VLInputProcessorBase,
        "_attach_multimodal_embeddings_impl",
        lambda self, inp, emb, sp: (seen_embed_prompts.append(inp.get("prompt")) or [1], None),
    )
    proc.attach_multimodal_embeddings({"prompt_token_ids": [1]}, {"image": []}, None)
    assert seen_embed_prompts == ["decoded_embed"]

    seen: dict[str, object] = {}

    class _FakeVideoProcessor:
        video_token = "<|video_pad|>"

        def video_processor(self, videos, **kwargs):
            seen.update(kwargs)
            return {"video_metadata": [{"fps": 2.0}] * len(videos)}

        def replace_video_token(self, processed, *, video_idx, **kwargs):
            return f"v{video_idx}:{processed['video_metadata'][video_idx]['fps']}"

    _, replacements = _processor_process_videos(
        _FakeVideoProcessor(), [torch.zeros((2, 3, 4, 4))], return_metadata=False
    )
    assert seen["return_metadata"] is True and replacements == ["v0:2.0"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("language_model_only", [False, True])
def test_fp8_config_preserves_mtp_exclusions(tmp_path: Path, language_model_only: bool) -> None:
    """Preserve layer and top-level MTP exclusions in both checkpoint loader modes.

    Args:
        tmp_path: Directory for the synthetic checkpoint configuration.
        language_model_only: Whether to load only the checkpoint's text model.
    """
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen3_5 import _normalize_qwen35_exclude_modules
    from tensorrt_llm.quantization.mode import QuantAlgo

    text_config = _text_config_dict()
    if language_model_only:
        text_config["layer_types"][-1] = "indexed_attention"
    config_dict = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "language_model_only": language_model_only,
        "text_config": text_config,
        "vision_config": {
            "model_type": "qwen4_exp_vision",
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "out_hidden_size": text_config["hidden_size"],
        },
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": [
                "model.language_model.layers.0.mlp.shared_expert.down_proj",
                "model.language_model.layers.1.ple.ngram_embedding",
                "model.visual.blocks.0.attn.qkv",
                "mtp.layers.0.mlp.shared_expert.down_proj",
                "mtp.layers.0.self_attn.q_proj",
                "mtp.fc_embedding",
                "mtp.fc_hidden",
                "mtp.hyper_connection_mixer.input_mix_weight_down",
                "mtp.hyper_connection_mixer.input_mix_weight_up",
            ],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config_dict))

    model_config = ModelConfig.from_pretrained(str(tmp_path), moe_backend="CUTLASS")
    _normalize_qwen35_exclude_modules(model_config)

    quant_config = model_config.quant_config
    assert quant_config.is_module_excluded_from_quantization(
        "model.layers.0.linear_attn.in_proj_qkvz"
    )
    mtp_layer = text_config["num_hidden_layers"]
    assert quant_config.quant_algo == QuantAlgo.FP8_BLOCK_SCALES
    assert quant_config.is_module_excluded_from_quantization(
        "model.layers.0.mlp.shared_expert.down_proj"
    )
    assert not quant_config.is_module_excluded_from_quantization("model.visual.blocks.0.attn.qkv")
    assert not quant_config.is_module_excluded_from_quantization("model.layers.0.mlp.experts")
    assert not quant_config.is_module_excluded_from_quantization(
        f"model.layers.{mtp_layer}.mlp.experts"
    )
    assert quant_config.is_module_excluded_from_quantization(
        f"model.layers.{mtp_layer}.mlp.shared_expert.down_proj"
    )
    assert quant_config.is_module_excluded_from_quantization(
        f"model.layers.{mtp_layer}.self_attn.q_proj"
    )
    for module_name in (
        "fc_embedding",
        "fc_hidden",
        "shared_head.hyper_connection_mixer.input_mix_weight_down",
        "shared_head.hyper_connection_mixer.input_mix_weight_up",
    ):
        assert quant_config.is_module_excluded_from_quantization(
            f"model.layers.{mtp_layer}.{module_name}"
        )

    model_config.pretrained_config.save_pretrained(tmp_path)
    swap = {"layer_types": ["indexed_attention"] + ["linear_attention"] * 3}
    reloaded = ModelConfig.from_pretrained(str(tmp_path), model_kwargs=swap, moe_backend="CUTLASS")
    assert reloaded.pretrained_config.layer_types == ["full_attention"] + ["linear_attention"] * 3
    excluded = reloaded.quant_config.is_module_excluded_from_quantization
    assert excluded("model.layers.1.ple.ngram_embedding")
    assert not excluded("model.layers.0.linear_attn.in_proj_qkvz")
    projection = "model.layers.3.linear_attn.in_proj_qkvz"
    assert excluded(projection)

    sidecar = {
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {projection: {"quant_algo": "FP8"}},
    }
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quantization": sidecar}))
    model = ModelConfig.from_pretrained(str(tmp_path), model_kwargs=swap, moe_backend="CUTLASS")
    assert model.get_quant_config(projection).quant_algo == QuantAlgo.FP8
    assert not model.quant_config.is_module_excluded_from_quantization(projection)


def test_vision_attention_does_not_inherit_text_sparse_config(monkeypatch) -> None:
    from tensorrt_llm._torch.models import modeling_qwen3vl
    from tensorrt_llm._torch.models.modeling_utils import ModelConfig

    captured = {}

    def mock_parent_init(
        self: nn.Module,
        model_config: ModelConfig,
        *,
        layer_idx: int,
        reduce_output: bool,
    ) -> None:
        captured["model_config"] = model_config
        captured["layer_idx"] = layer_idx
        captured["reduce_output"] = reduce_output

    monkeypatch.setattr(
        modeling_qwen3vl.Qwen2_5_VLVisionAttention,
        "__init__",
        mock_parent_init,
    )

    class SparseConfigStub:
        def _resolve_checkpoint_defaults(self, pretrained_config):
            return self

    sparse_config = SparseConfigStub()
    pretrained_config = SimpleNamespace(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=SimpleNamespace(
            max_position_embeddings=4096,
            dtype=torch.bfloat16,
        ),
        vision_config=SimpleNamespace(),
    )
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        sparse_attention_config=sparse_config,
    )

    modeling_qwen3vl.Qwen3VLVisionAttention(model_config, layer_idx=3)

    assert captured["model_config"] is not model_config
    assert captured["model_config"].sparse_attention_config is None
    assert model_config.sparse_attention_config is sparse_config
    assert captured["layer_idx"] == 3
    assert captured["reduce_output"] is False


def test_text_model_registration_and_defaults() -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )
    from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class

    assert get_registered_model_class("Qwen4ExpForCausalLM") is Qwen4ExpForCausalLM
    assert (
        get_registered_model_class("Qwen4ExpForConditionalGeneration")
        is Qwen4ExpForConditionalGeneration
    )
    defaults = Qwen4ExpForCausalLM.get_model_defaults(None)
    assert defaults["sparse_attention_config"] == {"algorithm": "qsa"}
    assert defaults["kv_cache_config"]["enable_block_reuse"] is False
    assert "moe_config" not in defaults
    assert "allreduce_strategy" not in defaults
    assert Qwen4ExpForCausalLM.get_preferred_kv_cache_manager_version() == "V2"


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="requires CUDA with bfloat16 support",
)
@torch.inference_mode()
@pytest.mark.parametrize("ple", [False, True], ids=["no_ple", "ple"])
def test_conditional_generation_text_forward(ple: bool, monkeypatch) -> None:
    from tensorrt_llm._torch.attention.backends import TrtllmAttentionMetadata
    from tensorrt_llm._torch.configs import Qwen4ExpConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen4_exp import (
        Qwen4ExpForConditionalGeneration,
        Qwen4ExpGatedDeltaNet,
    )
    from tensorrt_llm._torch.models.modeling_utils import get_registered_model_class
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import DecoderRunner

    assert (
        get_registered_model_class("Qwen4ExpForConditionalGeneration")
        is Qwen4ExpForConditionalGeneration
    )
    fields = _text_config_dict()
    fields.update(
        num_hidden_layers=1,
        # PLE sits on a linear-attention layer; without PLE, keep full attention.
        layer_types=["linear_attention" if ple else "full_attention"],
        ple_layer_ids=[1] if ple else [],
        max_position_embeddings=32,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
    )
    config = Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=fields,
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": fields["hidden_size"],
            "deepstack_visual_indexes": [],
        },
        image_token_id=1000,
        video_token_id=1001,
        vision_start_token_id=1002,
        vision_end_token_id=1003,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        torch_dtype=torch.bfloat16,
        tie_word_embeddings=False,
    )
    model_config = ModelConfig(
        pretrained_config=config,
        disable_mm_encoder=True,
        attn_backend="TRTLLM",
        moe_backend="CUTLASS",
        max_num_tokens=4,
        max_seq_len=32,
    )
    if ple:
        # The Gated DeltaNet needs a cache manager's recurrent state; PLE reads only the ids.
        monkeypatch.setattr(
            Qwen4ExpGatedDeltaNet,
            "forward",
            lambda self, hidden_states, *args, **kwargs: torch.zeros_like(hidden_states),
        )
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(141)
        with torch.device("cuda"):
            model = Qwen4ExpForConditionalGeneration(model_config, disable_fuse_rope=True).eval()
        model.cuda()
        for name, parameter in model.named_parameters():
            if parameter.is_floating_point():
                if name.endswith("norm.weight"):
                    parameter.fill_(1)
                else:
                    parameter.normal_(mean=0, std=0.02)

    assert len(model.llm.model.layers) == 1
    input_ids = torch.tensor([10, 11, 12, 13], device="cuda", dtype=torch.long)
    position_ids = torch.arange(4, device="cuda").view(1, 1, 4).repeat(3, 1, 1)

    def prepare_metadata():
        metadata = TrtllmAttentionMetadata(
            max_num_requests=1,
            max_num_tokens=4,
            seq_lens=torch.tensor([4], dtype=torch.int32, device="cpu"),
            num_contexts=1,
            request_ids=[0],
        )
        metadata.max_seq_len = 4
        metadata.prepare()
        return metadata

    context_logits = model(
        attn_metadata=prepare_metadata(),
        input_ids=input_ids,
        position_ids=position_ids,
        return_context_logits=True,
    )
    assert context_logits.shape == (4, fields["vocab_size"])
    assert context_logits.dtype == torch.float32
    assert torch.isfinite(context_logits).all()

    embeddings = model.llm.model.embed_tokens(input_ids)
    # Different raw IDs: the logits must come from the supplied embeddings
    # rather than from re-embedding input_ids; only PLE reads the raw IDs.
    embedded_logits = model(
        attn_metadata=prepare_metadata(),
        input_ids=input_ids + 100,
        position_ids=position_ids,
        inputs_embeds=embeddings,
        return_context_logits=True,
    )
    assert torch.isfinite(embedded_logits).all()
    assert torch.allclose(context_logits, embedded_logits, rtol=1.6e-2, atol=1e-5) != ple

    def overlay_logits(target: nn.Module, ids: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        # The runner's prompt_embeds overlay at positions 1 and 2, for the text
        # model and for the wrapper that writes the rows after multimodal fusion.
        inputs = DecoderRunner._apply_prompt_embeds_overlay(
            SimpleNamespace(_model=target),
            {
                "attn_metadata": prepare_metadata(),
                "input_ids": ids,
                "position_ids": position_ids,
                "return_context_logits": True,
            },
            torch.tensor([1, 2], device="cuda"),
            rows,
        )
        return target(**inputs)

    placeholder_ids = input_ids.clone()
    placeholder_ids[1:3] = 0
    for target in (model.llm, model):
        # Rows matching the ids' embeddings reproduce the plain-id logits.
        torch.testing.assert_close(
            overlay_logits(target, input_ids, embeddings[1:3]),
            context_logits,
            rtol=1.6e-2,
            atol=1e-5,
        )
        changed_rows = overlay_logits(target, input_ids, embeddings[1:3] * 4)
        assert torch.isfinite(changed_rows).all()
        assert not torch.allclose(changed_rows, context_logits, rtol=1.6e-2, atol=1e-5)
        # The scheduled placeholder ids reach PLE alone.
        placeholders = overlay_logits(target, placeholder_ids, embeddings[1:3])
        assert torch.isfinite(placeholders).all()
        assert torch.allclose(placeholders, context_logits, rtol=1.6e-2, atol=1e-5) != ple
    last_logits = model(
        attn_metadata=prepare_metadata(),
        input_ids=input_ids,
        position_ids=position_ids,
        return_context_logits=False,
    )
    torch.testing.assert_close(last_logits, context_logits[-1:], rtol=1.6e-2, atol=1e-5)

    # Keep the final mixer and head, but compute this baseline without the decoder.
    bundle = torch.cat([embeddings] * fields["hc_count"], dim=-1)
    collapsed, _ = model.llm.model.hyper_connection_mixer.mix(bundle)
    bypass_logits = model.llm.lm_head(collapsed).float()
    assert not torch.allclose(context_logits, bypass_logits, rtol=1.6e-2, atol=1e-5)

    changed_ids = input_ids.clone()
    changed_ids[:3] = torch.tensor([20, 21, 22], device="cuda")
    changed_logits = model(
        attn_metadata=prepare_metadata(),
        input_ids=changed_ids,
        position_ids=position_ids,
        return_context_logits=False,
    )
    assert torch.isfinite(changed_logits).all()
    assert (changed_logits - last_logits).abs().max().item() > 1e-5


def test_empty_architecture_list_is_not_qwen4_exp() -> None:
    from tensorrt_llm._torch.pyexecutor.config_utils import is_qwen4_exp

    assert not is_qwen4_exp(SimpleNamespace(architectures=[]))


def test_local_multimodal_embedding_is_not_treated_as_encoder_handoff() -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    from tensorrt_llm.inputs.multimodal import MultimodalParams

    model = object.__new__(Qwen4ExpForConditionalGeneration)
    nn.Module.__init__(model)
    model.mm_encoder = nn.Identity()
    param = MultimodalParams(multimodal_data={"multimodal_embedding": torch.empty(1, 128)})

    assert model.select_multimodal_params([param], 1) == [param]


def test_multimodal_embedding_without_local_encoder_requires_handoff_support() -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    from tensorrt_llm.inputs.multimodal import MultimodalParams

    model = object.__new__(Qwen4ExpForConditionalGeneration)
    nn.Module.__init__(model)
    model.mm_encoder = None
    param = MultimodalParams(multimodal_data={"multimodal_embedding": torch.empty(1, 128)})

    with pytest.raises(NotImplementedError, match="does not support disaggregated inference"):
        model.select_multimodal_params([param], 1)


def test_multimodal_forward_uses_original_token_ids_for_ple(monkeypatch) -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpModel

    model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(
        mapping=SimpleNamespace(has_pp=lambda: False),
    )
    model.layers = nn.ModuleList()
    model.num_hidden_layers = 0
    model.ple_layer_mask = []
    model.ple_layer_index = None
    model.has_ple = False
    model.defer_combine_mask = []
    captured = {}

    def capture_ple_ids(
        self: nn.Module,
        attn_metadata: object,
        input_ids: Optional[torch.Tensor],
        mamba_metadata: object,
        spec_metadata: object,
    ) -> None:
        del self, attn_metadata, mamba_metadata, spec_metadata
        captured["input_ids"] = input_ids
        return None

    monkeypatch.setattr(Qwen4ExpModel, "_prepare_ple_state", capture_ple_ids)
    orig_input_ids = torch.tensor([10, 11, 12])
    inputs_embeds = torch.randn(3, 8)
    attn_metadata = SimpleNamespace(mamba_metadata=None, max_num_requests=1)

    output = model(
        attn_metadata=attn_metadata,
        inputs_embeds=inputs_embeds,
        orig_input_ids=orig_input_ids,
    )

    assert captured["input_ids"] is orig_input_ids
    assert output is inputs_embeds


def test_multimodal_forward_requires_original_token_ids_on_a_ple_rank() -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpModel

    model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(mapping=SimpleNamespace(has_pp=lambda: False))
    model.has_ple = True
    model.ple_layer_index = 0
    attn_metadata = SimpleNamespace(mamba_metadata=None, max_num_requests=1)

    with pytest.raises(ValueError, match="requires original token IDs"):
        model(
            attn_metadata=attn_metadata,
            inputs_embeds=torch.randn(3, 8),
        )


def test_model_forward_aborts_unconsumed_ple_prefetch(monkeypatch) -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpModel

    class _PrefetchState(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.started = False
            self.aborted = False

        def start_prefetch(self, metadata, ngram_context) -> None:
            del metadata, ngram_context
            self.started = True

        def abort_prefetch(self) -> None:
            self.aborted = True

    class _FailingLayer(nn.Module):
        def __init__(self, ple) -> None:
            super().__init__()
            self.ple = ple

        def forward(self, **kwargs: object) -> None:
            del kwargs
            raise RuntimeError("simulated layer failure")

    ple = _PrefetchState()
    model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(model)
    model.model_config = SimpleNamespace(mapping=SimpleNamespace(has_pp=lambda: False))
    model.layers = nn.ModuleList((_FailingLayer(ple),))
    model.num_hidden_layers = 1
    model.ple_layer_mask = [True]
    model.ple_layer_index = 0
    model.has_ple = True
    model.defer_combine_mask = [False]
    monkeypatch.setattr(
        Qwen4ExpModel,
        "_prepare_ple_state",
        lambda *args, **kwargs: (object(), object(), object(), object()),
    )

    with pytest.raises(RuntimeError, match="simulated layer failure"):
        model(
            attn_metadata=SimpleNamespace(mamba_metadata=None, max_num_requests=1),
            inputs_embeds=torch.randn(1, 8),
            orig_input_ids=torch.ones(1, dtype=torch.long),
        )

    assert ple.started
    assert ple.aborted


def test_text_model_is_eligible_for_online_eplb() -> None:
    from tensorrt_llm._torch.moe.fused_moe.moe_load_balancer import moe_model_arch_list

    assert "Qwen4ExpForCausalLM" in moe_model_arch_list
    assert "Qwen4ExpForConditionalGeneration" in moe_model_arch_list


def test_shared_expert_finalize_defers_only_when_no_collective_follows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.models import modeling_qwen3_next
    from tensorrt_llm._torch.models.modeling_qwen3_next import (
        Qwen3NextSparseMoeBlock,
        _DeferredSharedExpertFinalize,
    )
    from tensorrt_llm._torch.utils import EventType

    block = object.__new__(Qwen3NextSparseMoeBlock)
    nn.Module.__init__(block)
    block.hidden_dim = 4
    block.enable_attention_dp = False
    block.mapping = SimpleNamespace(tp_size=1)
    block.event_dict = {EventType.Main: None, EventType.MoeShared: None}
    block.aux_stream = None

    hidden_states = torch.randn(2, 4, dtype=torch.bfloat16)
    routed_output = torch.randn_like(hidden_states)
    shared_output = torch.randn_like(hidden_states)
    shared_gate_logits = torch.randn(2, 1, dtype=torch.bfloat16)
    monkeypatch.setattr(
        modeling_qwen3_next,
        "maybe_execute_in_parallel",
        lambda *args, **kwargs: (routed_output, (shared_output, shared_gate_logits)),
    )
    finalize_calls = 0

    def finalize(
        routed: torch.Tensor,
        gate: torch.Tensor,
        shared: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        nonlocal finalize_calls
        finalize_calls += 1
        result = routed + torch.sigmoid(gate) * shared
        if output is not None:
            output.copy_(result)
            return output
        return result

    monkeypatch.setattr(modeling_qwen3_next, "fused_sigmoid_gate_mul_add", finalize)
    metadata = SimpleNamespace(all_rank_num_tokens=[2])

    deferred = block(
        hidden_states,
        metadata,
        defer_shared_expert_finalize=True,
    )
    assert isinstance(deferred, _DeferredSharedExpertFinalize)
    assert deferred.routed_output is routed_output
    assert deferred.shared_output is shared_output
    assert deferred.shared_gate_logits is shared_gate_logits
    assert finalize_calls == 0

    materialized = block(hidden_states, metadata)
    torch.testing.assert_close(
        materialized,
        routed_output + torch.sigmoid(shared_gate_logits) * shared_output,
    )
    assert finalize_calls == 1

    # Attention DP reduces inside the MoE, so nothing follows the finalize and
    # deferring stays sound above TP1.
    block.mapping.tp_size = 2
    block.enable_attention_dp = True
    monkeypatch.setattr(modeling_qwen3_next, "is_sm_120f", lambda: False)
    deferred_adp = block(
        hidden_states,
        metadata,
        defer_shared_expert_finalize=True,
    )
    assert isinstance(deferred_adp, _DeferredSharedExpertFinalize)
    assert finalize_calls == 1

    # Plain TP all-reduces the finalized result, so the gate must be applied
    # before the collective and the request has to be refused.
    class _AllReduce:
        output_buffer_kind = 0

        def __call__(self, tensor, all_reduce_params=None):
            return tensor

    block.enable_attention_dp = False
    block.allreduce = _AllReduce()
    block.mapping = SimpleNamespace(tp_size=2, tp_group=[0, 1])
    monkeypatch.setattr(
        torch.ops.trtllm,
        "allocate_output",
        lambda tensor, kind, group: (torch.empty_like(tensor), None),
    )
    materialized_tp2 = block(
        hidden_states,
        metadata,
        defer_shared_expert_finalize=True,
    )
    torch.testing.assert_close(materialized_tp2, materialized)
    assert finalize_calls == 2


def test_hybrid_and_ple_layout_is_derived_from_config() -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import (
        extract_mamba_kv_cache_params,
        get_qwen3_hybrid_layer_types,
    )

    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    assert get_qwen3_hybrid_layer_types(config) == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    mamba = extract_mamba_kv_cache_params(config)
    assert mamba.num_mamba_layers == 3
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
        extract_qwen4_exp_ple_cache_params,
    )

    ple = extract_qwen4_exp_ple_cache_params(config)
    assert ple.ple_layer_mask == [False, True, False, False]
    assert ple.short_conv_channels == 4 * 128
    assert ple.short_conv_state_len == 9
    assert ple.ngram_context_len == 2


@pytest.mark.parametrize("ple_layer_ids", [[2, 2], [0], [5], [True], [[2]], [1, 2]])
def test_ple_layer_ids_reject_ambiguous_or_out_of_range_values(ple_layer_ids) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import get_qwen4_exp_ple_layer_mask

    fields = _text_config_dict()
    fields["ple_layer_ids"] = ple_layer_ids
    config = Qwen4ExpTextConfig.from_dict(fields)

    with pytest.raises(ValueError, match="ple_layer_ids"):
        get_qwen4_exp_ple_layer_mask(config)


def test_ple_cache_layout_excludes_separate_mtp_draft() -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
        get_qwen4_exp_ple_cache_params as _get_qwen4_exp_ple_cache_params,
    )

    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())

    target = _get_qwen4_exp_ple_cache_params(config, total_layers=4, is_draft=False)
    unified = _get_qwen4_exp_ple_cache_params(config, total_layers=5, is_draft=False)
    draft = _get_qwen4_exp_ple_cache_params(config, total_layers=5, is_draft=True)

    assert target.ple_layer_mask == [False, True, False, False]
    assert unified.ple_layer_mask == [False, True, False, False, False]
    assert unified.num_ple_layers == 1
    assert draft is None


@pytest.mark.parametrize(
    "offsets_from_start,offsets_from_end,expected_state_slots",
    [
        # Two live request slots plus one non-speculative CUDA-graph dummy slot.
        ([], [], 3),
        # Each snapshot rule reserves one more slot per resident sequence, and
        # the PLE state is part of every one of those slots.
        ([256], [0], 7),
    ],
    ids=["no_reuse", "snapshot_offsets"],
)
def test_v2_cache_estimator_counts_ple_lifecycle_state(
    offsets_from_start, offsets_from_end, expected_state_slots
) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
        Qwen4ExpHybridCacheManager,
        extract_qwen4_exp_ple_cache_params,
    )
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, MambaStateConfig
    from tensorrt_llm.mapping import Mapping

    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    no_ple_config = deepcopy(config)
    no_ple_config.ple_layer_ids = []
    common = {
        "mapping": Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        "max_batch_size": 2,
        "kv_cache_config": KvCacheConfig(
            enable_block_reuse=bool(offsets_from_start or offsets_from_end),
            mamba_state_config=MambaStateConfig(
                additional_snapshot_offsets_from_start=offsets_from_start,
                additional_snapshot_offsets_from_end=offsets_from_end,
            ),
        ),
    }
    with_ple = Qwen4ExpHybridCacheManager.get_cache_size_per_token(
        SimpleNamespace(pretrained_config=config, quant_config=None), **common
    )
    without_ple = Qwen4ExpHybridCacheManager.get_cache_size_per_token(
        SimpleNamespace(pretrained_config=no_ple_config, quant_config=None), **common
    )

    ple = extract_qwen4_exp_ple_cache_params(config)
    bytes_per_slot = (
        ple.short_conv_channels * ple.short_conv_state_len * ple.conv_state_dtype.itemsize
        + ple.ngram_context_len * torch.int64.itemsize
    )
    assert with_ple[0] == without_ple[0]
    assert with_ple[1] - without_ple[1] == expected_state_slots * bytes_per_slot

    # ngram_size=1 yields ngram_context_len=0, which must not fail when no PLE layer is enabled.
    no_ple_unigram_config = deepcopy(no_ple_config)
    no_ple_unigram_config.ngram_size = 1
    without_ple_unigram = Qwen4ExpHybridCacheManager.get_cache_size_per_token(
        SimpleNamespace(pretrained_config=no_ple_unigram_config, quant_config=None), **common
    )
    assert without_ple_unigram == without_ple


@pytest.mark.parametrize(
    "is_draft,payload",
    [(False, 2 * 64 + 12), (True, 64 + 12)],
    ids=["target", "separate-mtp-draft"],
)
def test_v2_cache_estimator_charges_the_qsa_pages(is_draft: bool, payload: int) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import Qwen4ExpHybridCacheManager
    from tensorrt_llm.llmapi import QSASparseAttentionConfig
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    fields = _text_config_dict()
    fields["layer_types"] *= 2
    fields["num_hidden_layers"] = len(fields["layer_types"])
    config = Qwen4ExpTextConfig.from_dict(fields)

    def slope(sparse: QSASparseAttentionConfig | None) -> int:
        model_config = SimpleNamespace(
            pretrained_config=config, quant_config=None, sparse_attention_config=sparse
        )
        return Qwen4ExpHybridCacheManager.get_cache_size_per_token(
            model_config,
            Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
            max_batch_size=2,
            tokens_per_block=32,
            kv_cache_config=KvCacheConfig(),
            spec_config=MTPDecodingConfig(max_draft_len=3),
            is_draft=is_draft,
            use_separate_draft_kv_cache=True,
        )[0]

    delta = slope(QSASparseAttentionConfig()) - slope(None)
    assert payload <= delta <= payload + 1


def test_ple_states_use_v2_lifecycle_buffers(monkeypatch) -> None:
    from tensorrt_llm._torch.modules.qwen4_exp.cache_manager import (
        PLE_CONV_STATE,
        PLE_NGRAM_CONTEXT,
        Qwen4ExpHybridCacheManager,
    )

    ngram_context = torch.full((12, 2), 11, dtype=torch.int64)
    conv_state = torch.zeros((12, 16, 6), dtype=torch.bfloat16)
    requested = []

    def fake_get_state_buffer(
        self: object,
        local_layer_idx: int,
        role: object,
        dtype: torch.dtype,
        state_shape: list[int],
    ) -> torch.Tensor:
        del self
        requested.append((local_layer_idx, role, dtype, state_shape))
        if role == PLE_NGRAM_CONTEXT:
            return ngram_context
        if role == PLE_CONV_STATE:
            return conv_state
        raise AssertionError(f"unexpected role {role}")

    monkeypatch.setattr(Qwen4ExpHybridCacheManager, "_get_state_buffer", fake_get_state_buffer)
    manager = object.__new__(Qwen4ExpHybridCacheManager)
    manager._ple_layer_ids = [1]
    manager._ple_ngram_context_shape = [2]
    manager._ple_conv_state_shape = [16, 6]
    manager._ple_conv_state_dtype = torch.bfloat16
    manager._ple_ngram_contexts = {}
    manager._ple_conv_states = {}
    manager._ple_speculative_records = {}
    manager.layer_offsets = {1: 0}

    manager._setup_ple_states(num_state_slots=12)

    actual_conv, actual_context = manager.ple_layer_cache(1)
    assert actual_conv is conv_state
    assert actual_context is ngram_context
    assert requested == [
        (0, PLE_CONV_STATE, torch.bfloat16, [16, 6]),
        (0, PLE_NGRAM_CONTEXT, torch.int64, [2]),
    ]


def test_ple_pool_resolution_rejects_a_cache_manager_without_ple_state() -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpModel

    model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(model)
    metadata = SimpleNamespace(kv_cache_manager=object())

    with pytest.raises(RuntimeError, match="cache-manager-owned recurrent pools"):
        model._resolve_ple_pools(
            metadata,
            ple_module=SimpleNamespace(),
            ple_layer_idx=1,
            num_seq=1,
            device=torch.device("cpu"),
        )


def test_attention_dp_does_not_enable_tp_output_reduction() -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import _qwen4_exp_tp_output_reduction_enabled

    assert not _qwen4_exp_tp_output_reduction_enabled(
        SimpleNamespace(tp_size=1, enable_attention_dp=False)
    )
    assert _qwen4_exp_tp_output_reduction_enabled(
        SimpleNamespace(tp_size=4, enable_attention_dp=False)
    )
    assert not _qwen4_exp_tp_output_reduction_enabled(
        SimpleNamespace(tp_size=4, enable_attention_dp=True)
    )


@pytest.mark.parametrize(
    "updates,layer_types,ple_mask,match",
    [
        ({"output_gate_type": "silu"}, ["linear_attention"], [False], "sigmoid"),
        ({"tie_word_embeddings": True}, ["linear_attention"], [False], "untied"),
        ({}, ["full_attention"], [True], "linear-attention"),
    ],
)
def test_runtime_config_rejects_unsupported_semantics(
    updates, layer_types, ple_mask, match
) -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import _validate_qwen4_exp_runtime_config

    config_values = {
        "output_gate_type": "sigmoid",
        "tie_word_embeddings": False,
        **updates,
    }
    config = SimpleNamespace(**config_values)
    with pytest.raises(ValueError, match=match):
        _validate_qwen4_exp_runtime_config(config, layer_types, ple_mask)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config,reason",
    [
        (
            MTPDecodingConfig(max_draft_len=2, use_dynamic_tree=True, dynamic_tree_max_topK=2),
            "cannot roll back PLE and QSA state with MTP-Eagle.*use_dynamic_tree=True",
        ),
        (
            MTPDecodingConfig(
                max_draft_len=1,
                use_mtp_vanilla=True,
                use_dynamic_tree=True,
                dynamic_tree_max_topK=2,
            ),
            "does not support dynamic trees with vanilla MTP.*use_dynamic_tree=True",
        ),
        (NGramDecodingConfig(max_draft_len=2), "with NGram"),
        (Eagle3DecodingConfig(max_draft_len=2, speculative_model="draft"), "with Eagle3"),
        (SADecodingConfig(max_draft_len=2), "with SA"),
        (DFlashDecodingConfig(max_draft_len=2), "with DFlash"),
    ],
)
def test_rejects_unsupported_speculative_decoding(
    spec_config: DecodingBaseConfig, reason: str
) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForCausalLM

    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    model_config = ModelConfig(pretrained_config=config, spec_config=spec_config)
    with pytest.raises(
        UnsupportedError, match=rf"Qwen4-Exp.*{reason}.*vanilla MTP.*linear MTP-Eagle"
    ):
        Qwen4ExpForCausalLM(model_config)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "spec_config,expected_mtp_layers",
    [
        pytest.param(MTPDecodingConfig(max_draft_len=1, use_mtp_vanilla=True), 1, id="vanilla-mtp"),
        pytest.param(MTPDecodingConfig(max_draft_len=3), 1, id="linear-mtp-eagle"),
        pytest.param(
            MTPDecodingConfig(max_draft_len=3, sa_config=SAEnhancerConfig()), 1, id="mtp-with-sa"
        ),
        pytest.param(SaveHiddenStatesDecodingConfig(output_directory="."), 0, id="save-state"),
    ],
)
def test_accepts_linear_mtp_and_hidden_state_capture(
    monkeypatch: pytest.MonkeyPatch, spec_config: DecodingBaseConfig, expected_mtp_layers: int
) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models import modeling_qwen4_exp

    class DecoderReached(Exception):
        pass

    def stop_before_gpu_init(model_config: ModelConfig) -> None:
        assert model_config.pretrained_config.num_nextn_predict_layers == expected_mtp_layers
        raise DecoderReached

    monkeypatch.setattr(modeling_qwen4_exp, "Qwen4ExpModel", stop_before_gpu_init)
    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    config.num_nextn_predict_layers = 0
    model_config = ModelConfig(pretrained_config=config, spec_config=spec_config)
    with pytest.raises(DecoderReached):
        modeling_qwen4_exp.Qwen4ExpForCausalLM(model_config)


def test_mapper_normalizes_bf16_and_per_expert_fp8_weights() -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        _normalize_moe_module_weights,
    )
    from tensorrt_llm._torch.models.modeling_utils import concatenate_weights_by_tp_rank
    from tensorrt_llm._torch.moe.fused_moe.interface import MoEWeightLoadingMode

    q = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    z = torch.arange(8, 16, dtype=torch.float32).reshape(4, 2)
    blocked = concatenate_weights_by_tp_rank([q, z], tp_size=2)
    expected = torch.cat((q[:2], z[:2], q[2:], z[2:]))
    torch.testing.assert_close(blocked, expected)
    with pytest.raises(ValueError, match="not divisible"):
        concatenate_weights_by_tp_rank([torch.empty(3, 2)], tp_size=2)

    config = SimpleNamespace(hidden_size=4, moe_intermediate_size=3, num_experts=2)
    fused, mode = _normalize_moe_module_weights(
        {
            "gate_up_proj": torch.randn(2, 6, 4),
            "down_proj": torch.randn(2, 4, 3),
        },
        config,
    )
    assert mode == MoEWeightLoadingMode.FUSED_GATE_UP_PROJ
    assert fused["gate_up_proj"].shape == (2, 4, 6)
    assert fused["down_proj"].shape == (2, 3, 4)
    with pytest.raises(ValueError, match="gate_up_proj has shape"):
        _normalize_moe_module_weights(
            {"gate_up_proj": torch.empty(2, 5, 4)},
            config,
        )

    per_expert, mode = _normalize_moe_module_weights(
        {
            "0.gate_proj.weight": torch.empty(1),
            "0.gate_proj.weight_scale_inv": torch.empty(1),
            "0.up_proj.weight": torch.empty(1),
            "0.down_proj.weight": torch.empty(1),
        },
        config,
    )
    assert mode == MoEWeightLoadingMode.VANILLA
    assert set(per_expert) == {
        "0.w1.weight",
        "0.w1.weight_scale_inv",
        "0.w3.weight",
        "0.w2.weight",
    }


def test_mapper_streams_only_local_ple_row_overlap(monkeypatch) -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    module = nn.Module()
    module.padded_vocab_size = 10
    module.vocab_start_index = 3
    module.vocab_end_index = 8
    module.ngram_embedding = nn.Embedding(5, 2)
    with torch.no_grad():
        module.ngram_embedding.weight.fill_(-1)

    mapper = Qwen4ExpHfWeightMapper()
    monkeypatch.setattr(mapper, "_ngram_module_for_prefix", lambda _prefix: module)
    full_table = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    leaves = {
        "ngram_embedding.shard_0.weight": full_table[:4],
        "ngram_embedding.shard_1.weight": full_table[4:],
    }

    table_ptr = module.ngram_embedding.weight.data_ptr()
    mapper._load_ngram_tables({"model.layers.1.ple": leaves})

    assert module.ngram_embedding.weight.data_ptr() == table_ptr
    torch.testing.assert_close(module.ngram_embedding.weight, full_table[3:8])


def test_mapper_rejects_nonconsecutive_ple_shards(monkeypatch) -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    module = nn.Module()
    module.padded_vocab_size = 4
    module.vocab_start_index = 0
    module.vocab_end_index = 4
    module.ngram_embedding = nn.Embedding(4, 2)
    mapper = Qwen4ExpHfWeightMapper()
    monkeypatch.setattr(mapper, "_ngram_module_for_prefix", lambda _prefix: module)

    with pytest.raises(ValueError, match="consecutively numbered"):
        mapper._load_ngram_tables(
            {
                "model.layers.1.ple": {
                    "ngram_embedding.shard_0.weight": torch.empty(2, 2),
                    "ngram_embedding.shard_2.weight": torch.empty(2, 2),
                }
            }
        )


def test_mapper_rejects_wrong_ple_shard_count(monkeypatch) -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    module = nn.Module()
    module.padded_vocab_size = 4
    module.vocab_start_index = 0
    module.vocab_end_index = 4
    module.ngram_embedding = nn.Embedding(4, 2)
    mapper = Qwen4ExpHfWeightMapper()
    mapper._config = SimpleNamespace(pretrained_config=SimpleNamespace(split_ngram_parts=2))
    monkeypatch.setattr(mapper, "_ngram_module_for_prefix", lambda _prefix: module)

    with pytest.raises(ValueError, match="split_ngram_parts=2"):
        mapper._load_ngram_tables(
            {
                "model.layers.1.ple": {
                    "ngram_embedding.shard_0.weight": torch.empty(4, 2),
                }
            }
        )


def test_mapper_rejects_fp8_scale_for_bf16_ple_table(monkeypatch) -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    module = nn.Module()
    module.padded_vocab_size = 4
    module.vocab_start_index = 0
    module.vocab_end_index = 4
    module.ngram_embedding = nn.Embedding(4, 2, dtype=torch.bfloat16)
    mapper = Qwen4ExpHfWeightMapper()
    monkeypatch.setattr(mapper, "_ngram_module_for_prefix", lambda _prefix: module)

    with pytest.raises(ValueError, match="requires float8_e4m3fn"):
        mapper._load_ngram_tables(
            {
                "model.layers.1.ple": {
                    "ngram_embedding.shard_0.weight": torch.empty(4, 2, dtype=torch.bfloat16),
                    "ngram_embedding.weight_scale": torch.ones(1, dtype=torch.bfloat16),
                }
            }
        )


def test_mapper_keeps_fp8_ple_table_quantized(monkeypatch) -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )
    from tensorrt_llm._torch.modules.qwen4_exp.ple import Qwen4ExpNGramEmbedding

    config = SimpleNamespace(
        ngram_size=2,
        heads_per_ngram=1,
        vocab_size=16,
        eos_token_id=2,
        seed=1234,
        ngram_vocab_size_base=3,
        make_ngram_vocab_size_divisible_by=4,
        quantization_config={
            "quant_method": "fp8",
            "modules_to_not_convert": ["model.language_model.layers.1.ple.key_proj"],
        },
    )
    module = Qwen4ExpNGramEmbedding(
        config,
        embedding_dim=2,
        dtype=torch.bfloat16,
    )
    assert module.ngram_embedding.weight.dtype == torch.float8_e4m3fn
    excluded_config = SimpleNamespace(**vars(config))
    excluded_config.quantization_config = {
        "quant_method": "fp8",
        "modules_to_not_convert": [
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0"
        ],
    }
    excluded_module = Qwen4ExpNGramEmbedding(
        excluded_config,
        embedding_dim=2,
        dtype=torch.bfloat16,
    )
    assert excluded_module.ngram_embedding.weight.dtype == torch.bfloat16

    mapper = Qwen4ExpHfWeightMapper()
    monkeypatch.setattr(mapper, "_ngram_module_for_prefix", lambda _prefix: module)
    fp8_table = torch.tensor(
        [[-48.0, 72.0], [-80.0, 64.0], [-36.0, 36.0], [-26.0, 30.0]],
        dtype=torch.float8_e4m3fn,
    )
    scale = torch.tensor([0.0002], dtype=torch.bfloat16)
    leaves = {
        "ngram_embedding.shard_0.weight": fp8_table[:2],
        "ngram_embedding.shard_1.weight": fp8_table[2:],
        "ngram_embedding.weight_scale": scale,
    }

    mapper._load_ngram_tables({"model.layers.1.ple": leaves})

    assert module.ngram_embedding.weight.dtype == torch.float8_e4m3fn
    assert module.ngram_embedding.weight.element_size() == 1
    torch.testing.assert_close(module.ngram_embedding.weight, fp8_table)
    expected = (fp8_table.float() * scale.item()).to(torch.bfloat16).unsqueeze(1)
    torch.testing.assert_close(module.embed(torch.arange(4).unsqueeze(1)), expected)


def test_pipeline_mapper_drops_nonlocal_layer_weights() -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    local_layer = nn.Linear(1, 1, bias=False)
    remote_layer = nn.Linear(1, 1, bias=False)
    remote_layer._weights_removed = True
    fake_model = nn.Module()
    fake_model.model = nn.Module()
    fake_model.model.layers = nn.ModuleList((local_layer, remote_layer))

    mapper = Qwen4ExpHfWeightMapper()
    mapper._model = fake_model
    mapper._config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_hidden_layers=2,
            linear_key_head_dim=4,
            linear_num_key_heads=1,
            linear_value_head_dim=4,
            linear_num_value_heads=1,
        ),
        mapping=SimpleNamespace(
            enable_attention_dp=False,
            tp_size=1,
            tp_rank=0,
            has_pp=lambda: True,
        ),
        spec_config=None,
    )
    weights = {
        "model.language_model.layers.0.marker.weight": torch.ones(1),
        "model.language_model.layers.1.marker.weight": torch.full((1,), 2.0),
        "lm_head.weight": torch.full((1,), 3.0),
    }

    mapped = mapper.preprocess_weights(weights)

    assert set(mapped) == {"model.layers.0.marker.weight", "lm_head.weight"}


def test_mapper_packs_hc_down_and_injection_with_alignment() -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    mapper = Qwen4ExpHfWeightMapper()
    fake_model = nn.Module()
    fake_model.model = nn.Module()
    layer = nn.Module()
    layer.attn_hyper_connection = nn.Module()
    layer.attn_hyper_connection.input_mix_weight_down_block_inject = nn.Linear(4, 16, bias=False)
    # The runtime module carries the offsets the mapper validates against.
    layer.attn_hyper_connection.input_mix_injection_offset = 6
    layer.attn_hyper_connection.hc_count = 2
    fake_model.model.layers = nn.ModuleList((layer,))
    fake_model.model.hyper_connection_mixer = nn.Module()
    fake_model.model.hyper_connection_mixer.input_mix_weight_down = nn.Linear(4, 6, bias=False)
    mapper._model = fake_model
    mapper._config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_hidden_layers=1,
            linear_key_head_dim=4,
            linear_num_key_heads=1,
            linear_value_head_dim=4,
            linear_num_value_heads=1,
        ),
        mapping=SimpleNamespace(
            enable_attention_dp=False,
            tp_size=1,
            tp_rank=0,
            has_pp=lambda: False,
        ),
        spec_config=None,
    )
    down = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    inject = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 100
    final_down = torch.full((6, 4), 7.0)
    weights = {
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": down,
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": inject,
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": final_down,
    }

    mapped = mapper.preprocess_weights(weights)

    packed_name = "model.layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"
    assert mapped[packed_name].shape == (16, 4)
    torch.testing.assert_close(mapped[packed_name][:6], down)
    torch.testing.assert_close(mapped[packed_name][6:8], inject)
    torch.testing.assert_close(mapped[packed_name][8:], torch.zeros(8, 4))
    torch.testing.assert_close(
        mapped["model.hyper_connection_mixer.input_mix_weight_down.weight"],
        final_down,
    )


def test_mapper_rejects_partial_packed_hc_projection() -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    mapper = Qwen4ExpHfWeightMapper()
    fake_model = nn.Module()
    fake_model.model = nn.Module()
    layer = nn.Module()
    layer.attn_hyper_connection = nn.Module()
    layer.attn_hyper_connection.input_mix_weight_down_block_inject = nn.Linear(4, 16, bias=False)
    # The runtime module carries the offsets the mapper validates against.
    layer.attn_hyper_connection.input_mix_injection_offset = 6
    layer.attn_hyper_connection.hc_count = 2
    fake_model.model.layers = nn.ModuleList((layer,))
    mapper._model = fake_model
    mapper._config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_hidden_layers=1,
            linear_key_head_dim=4,
            linear_num_key_heads=1,
            linear_value_head_dim=4,
            linear_num_value_heads=1,
        ),
        mapping=SimpleNamespace(
            enable_attention_dp=False,
            tp_size=1,
            tp_rank=0,
            has_pp=lambda: False,
        ),
        spec_config=None,
    )
    down = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    weights = {
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": down,
    }

    with pytest.raises(ValueError, match="requires both"):
        mapper.preprocess_weights(weights, allow_partial_loading=True)


def test_mtp_checkpoint_names_map_to_recurrent_runtime_layer() -> None:
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    class _MTPMode:
        @staticmethod
        def is_mtp_one_model() -> bool:
            return True

    mapper = Qwen4ExpHfWeightMapper()
    mapper._config = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            num_hidden_layers=48,
            linear_key_head_dim=4,
            linear_num_key_heads=2,
            linear_value_head_dim=4,
            linear_num_value_heads=2,
        ),
        mapping=SimpleNamespace(
            enable_attention_dp=False,
            tp_size=1,
            tp_rank=0,
            has_pp=lambda: False,
        ),
        spec_config=SimpleNamespace(spec_dec_mode=_MTPMode()),
    )
    weights = {
        "mtp.fc_embedding.weight": torch.ones(4, 4),
        "mtp.pre_fc_norm_hidden.weight": torch.ones(16),
        "mtp.hyper_connection_mixer.hc_norm.weight": torch.ones(16),
        "mtp.layers.0.self_attn.o_proj.weight": torch.ones(4, 4),
    }

    mapped = mapper.preprocess_weights(weights)

    assert set(mapped) == {
        "model.layers.48.fc_embedding.weight",
        "model.layers.48.pre_fc_norm_hidden.weight",
        "model.layers.48.shared_head.hyper_connection_mixer.hc_norm.weight",
        "model.layers.48.self_attn.o_proj.weight",
    }


@pytest.mark.cpu_only
@pytest.mark.parametrize("wrapped", [False, True])
def test_mtp_resource_hidden_size_includes_all_hc_streams(wrapped) -> None:
    from tensorrt_llm._torch.speculative.utils import get_mtp_hidden_size

    text_config = SimpleNamespace(
        architectures=["Qwen4ExpForCausalLM"],
        model_type="qwen4_exp_text",
        hidden_size=2560,
        hc_count=4,
    )
    pretrained_config = (
        SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            model_type="qwen4_exp",
            text_config=text_config,
        )
        if wrapped
        else text_config
    )
    model_config = SimpleNamespace(pretrained_config=pretrained_config)

    assert get_mtp_hidden_size(model_config) == 10240


@pytest.mark.cpu_only
def test_mtp_hidden_size_uses_architecture_specific_hc_field() -> None:
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
    from tensorrt_llm._torch.speculative.utils import get_mtp_hidden_size

    class _V2TargetStub(DecoderModelForCausalLM):
        pass

    deepseek = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v4",
            hidden_size=128,
            hc_mult=3,
            hc_count=99,
        )
    )
    glm5_next = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["Glm5NextForCausalLM"],
            model_type="glm5_next_text",
            hidden_size=128,
            hc_mult=4,
        )
    )
    qwen4_text = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["Qwen4ExpForCausalLM"],
            model_type="qwen4_exp_text",
            hidden_size=128,
            hc_count=4,
        )
    )
    generic = SimpleNamespace(
        pretrained_config=SimpleNamespace(
            model_type="unrelated",
            hidden_size=128,
            hc_count=4,
        )
    )

    assert get_mtp_hidden_size(deepseek) == 384
    assert get_mtp_hidden_size(glm5_next) == 128
    assert get_mtp_hidden_size(qwen4_text, model_cls=_V2TargetStub) == 512
    assert get_mtp_hidden_size(generic) == 128


@pytest.mark.cpu_only
@pytest.mark.parametrize("compiled", [False, True], ids=["registered_arch", "compiled_model_cls"])
def test_dynamic_tree_resource_uses_full_qwen_hc_width(
    monkeypatch: pytest.MonkeyPatch, compiled: bool
) -> None:
    from tensorrt_llm._torch.speculative import utils

    class _DeclaredMtpModel:
        @staticmethod
        def get_mtp_hidden_size(pretrained_config: SimpleNamespace) -> int:
            return pretrained_config.hidden_size * 4

    captured: dict[str, object] = {}

    def make_manager(
        config: object,
        dtype: torch.dtype,
        hidden_size: int,
        max_num_requests: int,
        sa_manager: object = None,
        num_seq_slots: Optional[int] = None,
    ) -> object:
        captured.update(
            config=config,
            dtype=dtype,
            hidden_size=hidden_size,
            max_num_requests=max_num_requests,
            sa_manager=sa_manager,
            num_seq_slots=num_seq_slots,
        )
        return captured

    monkeypatch.setattr(utils, "MTPEagleDynamicTreeResourceManager", make_manager)
    spec_mode = SimpleNamespace(is_mtp_eagle_one_model=lambda: True)
    spec_config = SimpleNamespace(
        spec_dec_mode=spec_mode,
        use_dynamic_tree=True,
        sa_config=None,
    )
    if compiled:
        model_config = SimpleNamespace(
            torch_dtype=torch.bfloat16,
            pretrained_config=SimpleNamespace(
                architectures=["UnregisteredArch"],
                hidden_size=128,
            ),
        )
        model = SimpleNamespace(_orig_mod=_DeclaredMtpModel(), config=model_config)
    else:
        model_config = SimpleNamespace(
            torch_dtype=torch.bfloat16,
            pretrained_config=SimpleNamespace(
                architectures=["Qwen4ExpForCausalLM"],
                model_type="qwen4_exp_text",
                hidden_size=128,
                hc_count=4,
            ),
        )
        model = SimpleNamespace(config=model_config)
    model_engine = SimpleNamespace(
        spec_config=spec_config,
        model=model,
        batch_size=16,
        max_seq_len=1024,
        max_num_tokens=256,
    )

    assert utils.get_spec_resource_manager(model_engine) is captured
    assert captured["hidden_size"] == 512
    assert captured["max_num_requests"] == 16
    assert captured["num_seq_slots"] is None


def test_logits_processor_borrows_target_mixer_but_mtp_head_owns_one() -> None:
    """The target head must not re-register the decoder's mixer as a child.

    Both heads reach their mixer through the same attribute name, but only the
    MTP head owns checkpoint tensors for it. If the target head registered the
    borrowed module, its parameters would show up twice in `named_parameters()`
    and the weight loader would visit them under two different names.
    """
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen4_exp import (
        Qwen4ExpHyperConnection,
        Qwen4ExpLogitsProcessor,
        Qwen4ExpMTPHead,
    )
    from tensorrt_llm.mapping import Mapping

    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    model_config = ModelConfig(pretrained_config=config, mapping=Mapping())

    borrowed = Qwen4ExpHyperConnection.from_config(
        config,
        use_mix=True,
        use_combine=False,
        dtype=config.torch_dtype,
        mapping=model_config.mapping,
        use_cute_dsl_bf16_gemm=model_config.use_cute_dsl_bf16_gemm,
    )
    target_head = Qwen4ExpLogitsProcessor(model_config, borrowed)
    assert target_head.hyper_connection_mixer is borrowed
    assert "hyper_connection_mixer" not in dict(target_head.named_children())
    assert list(target_head.parameters()) == []

    mtp_head = Qwen4ExpMTPHead(model_config)
    assert "hyper_connection_mixer" in dict(mtp_head.named_children())
    assert any(
        name.startswith("hyper_connection_mixer.") for name, _ in mtp_head.named_parameters()
    )


def test_mtp_local_full_vocab_head_collapses_hc_streams(monkeypatch) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models import modeling_qwen4_exp
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpMTPHead
    from tensorrt_llm.mapping import Mapping

    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(
            world_size=4,
            rank=0,
            tp_size=4,
            enable_attention_dp=True,
            enable_lm_head_tp_in_adp=True,
        ),
    )
    head = Qwen4ExpMTPHead(model_config)

    def unexpected_allgather(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("local full-vocabulary MTP logits must not all-gather")

    monkeypatch.setattr(modeling_qwen4_exp, "allgather", unexpected_allgather)

    class CaptureLMHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_shape = None

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            self.input_shape = hidden_states.shape
            return hidden_states

    lm_head = CaptureLMHead()
    hidden_states = torch.zeros(
        2,
        config.hc_count * config.hidden_size,
        dtype=config.torch_dtype,
    )

    logits = head.forward_local_full_vocab(
        hidden_states, lm_head, attn_metadata=None, return_context_logits=True
    )

    assert lm_head.input_shape == (2, config.hidden_size)
    assert logits.shape == (2, config.hidden_size)


@pytest.mark.parametrize(
    ("initial_gather_output", "fail"),
    [(True, False), (False, False), (True, True)],
)
def test_mtp_head_restores_lm_head_gather_output(initial_gather_output: bool, fail: bool) -> None:
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpMTPHead

    head = object.__new__(Qwen4ExpMTPHead)
    nn.Module.__init__(head)
    head.model_config = SimpleNamespace(
        mapping=SimpleNamespace(
            enable_attention_dp=False,
            enable_lm_head_tp_in_adp=False,
        )
    )
    head.mapping_lm_head_tp = None
    head._prepare_hidden_states = lambda hidden_states, *args: hidden_states

    class _FailingLMHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gather_output = initial_gather_output

        def forward(self, hidden_states: torch.Tensor, **kwargs: object) -> torch.Tensor:
            del kwargs
            assert not self.gather_output
            if fail:
                raise RuntimeError("simulated LM-head failure")
            return hidden_states

    lm_head = _FailingLMHead()
    if fail:
        with pytest.raises(RuntimeError, match="simulated LM-head failure"):
            head(
                torch.empty(1, 4),
                lm_head,
                attn_metadata=None,
                return_context_logits=True,
            )
    else:
        head(
            torch.empty(1, 4),
            lm_head,
            attn_metadata=None,
            return_context_logits=True,
        )

    assert lm_head.gather_output is initial_gather_output


def test_mtp3_reuses_one_checkpoint_layer(monkeypatch) -> None:
    from tensorrt_llm._torch.models import modeling_qwen4_exp
    from tensorrt_llm._torch.models.modeling_speculative import MTPForCausalLM

    created = []

    class _FakeQwen4ExpMTP(nn.Module):
        def __init__(self, model_config, layer_idx, aux_stream_dict):
            super().__init__()
            del model_config, aux_stream_dict
            self.layer_idx = layer_idx
            created.append(layer_idx)

    monkeypatch.setattr(modeling_qwen4_exp, "Qwen4ExpMTP", _FakeQwen4ExpMTP)
    spec_config = MTPDecodingConfig(max_draft_len=3)
    config = SimpleNamespace(
        model_type="qwen4_exp_text",
        num_hidden_layers=48,
        num_nextn_predict_layers=1,
    )
    model_config = SimpleNamespace(
        pretrained_config=config,
        spec_config=spec_config,
    )
    model = SimpleNamespace(aux_stream_dict={}, embed_tokens=nn.Identity())

    draft_model = MTPForCausalLM(
        model_config,
        start_layer_idx=config.num_hidden_layers,
        lm_head=nn.Identity(),
        model=model,
    )

    assert spec_config.spec_dec_mode.is_mtp_eagle_one_model()
    assert len(draft_model.mtp_layers) == 1
    assert created == [config.num_hidden_layers]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ple_prefill_reuses_prepared_device_metadata(monkeypatch) -> None:
    from tensorrt_llm._torch.models import modeling_qwen4_exp
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpModel

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    model = object.__new__(Qwen4ExpModel)
    nn.Module.__init__(model)
    model.has_ple = True
    model.ple_layer_mask = [True]
    model.ple_layer_index = 0
    model.layers = [SimpleNamespace(ple=SimpleNamespace())]
    model.eos_token_id = 2

    captured = {}

    def fake_build(
        input_ids: torch.Tensor,
        seq_lens: object,
        state_indices: object,
        **kwargs: object,
    ) -> SimpleNamespace:
        captured["input_ids"] = input_ids
        captured["seq_lens"] = seq_lens
        captured["state_indices"] = state_indices
        captured["kwargs"] = kwargs
        return SimpleNamespace()

    monkeypatch.setattr(modeling_qwen4_exp.PLEMetadata, "build", staticmethod(fake_build))
    conv_state = torch.tensor([1.0, 2.0], device=device).view(2, 1, 1)
    ngram_context = torch.tensor([[11], [12]], dtype=torch.long, device=device)
    monkeypatch.setattr(
        Qwen4ExpModel,
        "_resolve_ple_pools",
        lambda self, *args: (conv_state, ngram_context, None),
    )

    seq_lens = torch.tensor([2, 3], dtype=torch.int32)
    seq_lens_cuda = seq_lens.to(device)
    attn_metadata = SimpleNamespace(
        num_contexts=2,
        num_seqs=2,
        num_tokens=5,
        seq_lens=seq_lens,
        seq_lens_cuda=seq_lens_cuda,
        all_rank_num_tokens=None,
        is_cuda_graph=False,
    )
    state_indices = torch.arange(2, dtype=torch.int32, device=device)
    state_indices_long = state_indices.to(dtype=torch.long)
    mamba_metadata = SimpleNamespace(
        state_indices=state_indices,
        state_indices_long=state_indices_long,
        has_initial_states=torch.tensor([True, False], dtype=torch.bool, device=device),
    )

    model._prepare_ple_state(
        attn_metadata,
        torch.arange(5, dtype=torch.long, device=device),
        mamba_metadata,
        spec_metadata=None,
    )

    assert captured["seq_lens"].data_ptr() == seq_lens_cuda.data_ptr()
    assert captured["seq_lens"].dtype == torch.int32
    assert captured["state_indices"].data_ptr() == state_indices_long.data_ptr()
    assert captured["state_indices"].dtype == torch.long
    assert captured["kwargs"]["host_seq_lens"] == [2, 3]
    assert captured["input_ids"].shape == (5,)
    torch.testing.assert_close(conv_state.flatten(), torch.tensor([1.0, 0.0], device=device))
    torch.testing.assert_close(
        ngram_context.flatten(), torch.tensor([11, 2], dtype=torch.long, device=device)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PP construct smoke requires CUDA")
@pytest.mark.parametrize(
    "rank,owned_layers,owns_embedding,owns_epilogue",
    [
        (0, {0, 1}, True, False),
        (1, {2, 3}, False, True),
    ],
)
def test_pp2_stage_ownership_and_handoff_width(
    rank,
    owned_layers,
    owns_embedding,
    owns_epilogue,
) -> None:
    from tensorrt_llm._torch.configs import Qwen4ExpTextConfig
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.models.modeling_qwen4_exp import Qwen4ExpForCausalLM
    from tensorrt_llm.mapping import Mapping

    torch.cuda.set_device(0)
    config = Qwen4ExpTextConfig.from_dict(_text_config_dict())
    model_config = ModelConfig(
        pretrained_config=config,
        mapping=Mapping(world_size=2, rank=rank, tp_size=1, pp_size=2),
        attn_backend="TRTLLM",
        moe_backend="CUTLASS",
    )
    with torch.device("cuda:0"):
        model = Qwen4ExpForCausalLM(model_config)

    assert bool(model.model.embed_tokens._parameters) is owns_embedding
    assert any(True for _ in model.model.hyper_connection_mixer.parameters()) is owns_epilogue
    assert bool(model.lm_head._parameters) is owns_epilogue
    assert model.model.has_ple is (rank == 0)
    for layer_index, layer in enumerate(model.model.layers[: config.num_hidden_layers]):
        has_parameters = any(True for _ in layer.parameters())
        assert has_parameters is (layer_index in owned_layers)

    if not model_config.mapping.is_last_pp_rank():
        # A non-last stage hands the widened bundle to the next stage instead of
        # collapsing it, and `__pp_init__` has already swapped `lm_head.forward`
        # for `skip_forward`, which returns a placeholder of logits shape without
        # reading the input width. So passing the bundle through cannot raise.
        assert model.lm_head.forward.__name__ == "skip_forward"
        wide = torch.zeros(3, model.model.hc_dim, dtype=config.torch_dtype, device="cuda:0")
        placeholder = model.logits_processor.forward(wide, model.lm_head, None, False)
        assert placeholder.shape == (3, config.vocab_size)

    if rank == 1:
        skipped_embedding = model.model.embed_tokens.skip_forward(torch.arange(3, device="cuda:0"))
        handoff = skipped_embedding.new_empty(skipped_embedding.shape[0], model.model.hc_dim)
        assert handoff.shape == (3, config.hc_count * config.hidden_size)
