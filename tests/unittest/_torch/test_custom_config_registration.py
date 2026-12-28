# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the transformers AutoConfig / AutoTokenizer dispatch
for TRT-LLM-only model_types (cosmos3, deepseek_v32, kimi_k2, deepseek_v41).

Before this registration, transformers >= 5.5 falls back to a bare
PreTrainedConfig that lacks `max_position_embeddings`, and
AutoTokenizer.from_pretrained then raises AttributeError on it. The
broken test that motivated this — perf/test_perf_sanity.py disagg gen_only
on GB200 — only runs in L0_PostMerge because it needs 12 GB200 GPUs across
3 nodes, so a cheap pre-merge unit test is the right place to catch
regressions.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers
from transformers import AutoConfig

import tensorrt_llm  # noqa: F401  triggers AutoConfig registration
from tensorrt_llm._torch.configs import (
    Cosmos3Config,
    Cosmos3EdgeConfig,
    Cosmos3EdgeProjectorConfig,
    Cosmos3EdgeTextConfig,
    Cosmos3EdgeVisionConfig,
    DeepseekV3Config,
    DeepseekV4Config,
    DeepseekV41Config,
    DeepseekV41TextConfig,
    DeepseekV41VisionConfig,
    Inkling2Config,
    Inkling2TextConfig,
    Inkling2VisionConfig,
    KimiK31TextConfig,
    KimiLinearConfig,
    MistralLarge4Config,
)

pytestmark = pytest.mark.cpu_only


def _expected_autoconfig_class(model_type: str, local_class: type) -> type:
    native_names = {
        "cosmos3_omni": "Cosmos3OmniConfig",
        "deepseek_v32": "DeepseekV32Config",
    }
    native_name = native_names.get(model_type)
    return getattr(transformers, native_name, local_class) if native_name else local_class


_COSMOS3_EDGE_MIN_CONFIG = {
    "architectures": ["Cosmos3EdgeForConditionalGeneration"],
    "model_type": "cosmos3_edge",
    "image_token_id": 19,
    "video_token_id": 18,
    "vision_start_token_id": 20,
    "vision_end_token_id": 21,
    "tie_word_embeddings": False,
    "projector_config": {
        "model_type": "cosmos3_edge_projector",
        "input_hidden_size": 1152,
        "merger_intermediate_size": 11520,
        "out_hidden_size": 2048,
        "spatial_merge_size": 2,
        "use_postshuffle_norm": False,
    },
    "text_config": {
        "model_type": "cosmos3_edge_text",
        "hidden_size": 2048,
        "intermediate_size": 9216,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_act": "relu2",
        "max_position_embeddings": 131072,
        "vocab_size": 131072,
        "rms_norm_eps": 1e-5,
        "dtype": "bfloat16",
        "rope_parameters": {
            "mrope_section": [24, 20, 20],
            "rope_theta": 100000000,
            "rope_type": "default",
        },
    },
    "vision_config": {
        "model_type": "cosmos3_edge_vision",
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "num_hidden_layers": 27,
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_patches": 256,
        "patch_size": 16,
        "hidden_act": "gelu_pytorch_tanh",
        "layer_norm_eps": 1e-6,
    },
}


_COSMOS3_MIN_CONFIG = {
    "architectures": ["Cosmos3ForConditionalGeneration"],
    "model_type": "cosmos3",
    "model": {"_target": "omni_mot_model"},
    "text_config": {
        "model_type": "qwen3_vl_text",
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "max_position_embeddings": 8192,
        "vocab_size": 151936,
    },
    "vision_config": {
        "model_type": "qwen3_vl",
        "depth": 2,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_heads": 4,
        "out_hidden_size": 1024,
    },
}


def _deepseek_min_config(model_type: str) -> dict:
    return {
        "model_type": model_type,
        "max_position_embeddings": 16384,
    }


# DeepSeek-V4.1 nests its text tower, so `max_position_embeddings` lives one level down
# and the shared assertion below reads it off the composite. That is deliberate: it makes
# this test also cover the composite's attribute forwarding, which is the mechanism
# `modeling_deepseekv4.py`'s `config.<field>` read sites depend on.
_DEEPSEEK_V41_MIN_CONFIG = {
    "architectures": ["DeepseekV41ForCausalLM"],
    "model_type": "deepseek_v41",
    "text_config": {
        "model_type": "deepseek_v41_text",
        "max_position_embeddings": 16384,
    },
    "vision_config": {"model_type": "deepseek_v41_vision"},
}


# The layout of thinkingmachines/Inkling-2-Small's config.json, shrunk to 12 layers. Its
# text_config carries no model_type, and the checkpoint ships no auto_map.
_INKLING2_MIN_CONFIG = {
    "architectures": ["Inkling2ForConditionalGeneration"],
    "model_type": "inkling2",
    "eos_token_id": 200006,
    "text_config": {
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": 4608,
        "num_hidden_layers": 12,
        "vocab_size": 201024,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10],
        "sliding_window_size": 1024,
        "log_scaling_n_floor": 8192,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "intermediate_size": 2304,
    },
    "vision_config": {"hidden_size": 1024, "num_hidden_layers": 23, "native_patch_size": 20},
    "mtp_config": {"num_hidden_layers": 5, "block_size": 8, "markov_head_type": "rnn_hidden"},
    "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
}


@pytest.mark.parametrize("config_type", [dict, KimiLinearConfig])
def test_kimi_k31_dsa_indexer_config(config_type: type[dict] | type[KimiLinearConfig]) -> None:
    dsa = {
        "dsa_layers": [2],
        "index_k_norm_type": "layernorm",
        "index_num_heads": 8,
        "index_head_dim": 64,
        "index_topk": 128,
        "index_rope_dim": 32,
    }
    text_config = config_type(dsa_config=dsa, rms_norm_eps=1e-5)
    config = AutoConfig.for_model("kimi_k31", text_config=text_config)
    indexer = config.text_config
    assert isinstance(indexer, KimiK31TextConfig)
    assert indexer.model_type == "kimi_linear"
    assert not indexer.is_dsa_layer(0)
    assert indexer.is_dsa_layer(1)
    assert indexer.index_n_heads == 8
    assert indexer.index_head_dim == 64
    assert indexer.index_topk == 128
    assert indexer.index_rope_dim == 32
    assert indexer.index_k_norm_eps == 1e-5


def test_kimi_k31_mla_layers_build_their_own_indexers() -> None:
    from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig

    # The first MLA layer has no earlier indexer from which to reuse top-k results.
    dsa = {
        "dsa_layers": [4, 8],
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 4,
        "index_skip_topk_offset": 2,
    }
    text = KimiK31TextConfig(num_hidden_layers=8, dsa_config=dsa)
    sparse = DeepSeekSparseAttentionConfig(index_n_heads=32, index_head_dim=128, index_topk=2048)
    for layer in dsa["dsa_layers"]:
        params = sparse.to_sparse_params(pretrained_config=text, layer_idx=layer - 1)
        assert params.is_full_indexer_layer


@pytest.mark.parametrize("config_type", [dict, KimiLinearConfig])
def test_kimi_k31_without_dsa(config_type: type[dict] | type[KimiLinearConfig]) -> None:
    config = AutoConfig.for_model("kimi_k31", text_config=config_type())
    text = config.text_config
    assert isinstance(text, KimiK31TextConfig)
    assert not text.is_dsa_layer(0)
    assert text.index_n_heads is None
    assert text.index_head_dim is None
    assert text.index_topk is None
    assert text.index_rope_dim is None
    assert text.index_k_norm_eps is None


def test_kimi_k31_rejects_null_dsa_layers() -> None:
    with pytest.raises(ValueError, match=r"dsa_config\.dsa_layers"):
        KimiK31TextConfig(dsa_config={"dsa_layers": None})


def test_kimi_k31_index_override_names_checkpoint_field() -> None:
    text = AutoConfig.for_model("kimi_k31", text_config={}).text_config
    with pytest.raises(ValueError, match=r"dsa_config\.index_topk"):
        text.update({"index_topk": 128})


@pytest.mark.parametrize("norm", [{}, {"index_k_norm_type": "rmsnorm"}], ids=["omitted", "rmsnorm"])
def test_kimi_k31_rejects_unsupported_index_key_norm(norm: dict[str, str]) -> None:
    with pytest.raises(NotImplementedError, match="index_k_norm_type='rmsnorm'"):
        AutoConfig.for_model("kimi_k31", text_config={"dsa_config": {"dsa_layers": [1], **norm}})


@pytest.mark.parametrize(
    "arch", [{}, {"architectures": ["KimiLinearForCausalLM"]}], ids=["omitted", "text_architecture"]
)
def test_kimi_k31_normalizes_checkpoint_architecture_for_processor(
    tmp_path: Path, arch: dict[str, list[str]]
) -> None:
    from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_input_processor
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.input_processor import K31InputProcessor

    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "kimi_k31", "text_config": {}, **arch})
    )
    config = AutoConfig.from_pretrained(tmp_path)
    assert config.architectures == ["KimiK31ForConditionalGeneration"]
    assert modeling_v2_input_processor(config) is K31InputProcessor


def _verify_autoconfig_from_pretrained(cfg, model_type: str, config_cls) -> None:
    assert isinstance(cfg, _expected_autoconfig_class(model_type, config_cls))
    assert cfg.model_type == model_type

    if model_type == "cosmos3":
        assert not isinstance(cfg.text_config, dict)
        assert not isinstance(cfg.vision_config, dict)
        assert cfg.text_config.hidden_size == 1024
        assert cfg.text_config.max_position_embeddings == 8192
        assert cfg.vision_config.hidden_size == 256
        assert cfg.vision_config.out_hidden_size == 1024
    elif model_type == "cosmos3_edge":
        assert cfg.text_config.hidden_act == "relu2"
        assert cfg.text_config.rope_scaling["mrope_interleaved"] is True
        assert cfg.text_config.rope_scaling["type"] == "mrope"
        assert cfg.text_config.rope_scaling["mrope_section"] == [24, 20, 20]
        assert cfg.projector_config.merger_intermediate_size == 11520
        assert cfg.vision_config.out_hidden_size == 2048
        assert cfg.vision_config.temporal_patch_size == 1
        assert cfg.vision_config.num_heads == 16
    elif model_type == "inkling2":
        assert isinstance(cfg.text_config, Inkling2TextConfig)
        assert isinstance(cfg.vision_config, Inkling2VisionConfig)
        assert cfg.text_config.global_layer_ids == [5, 11]
        assert cfg.text_config.sliding_window == 1024
        assert cfg.text_config.max_position_embeddings == 1048576
        assert cfg.text_config.log_scaling_n_floor == 8192
        assert cfg.vision_config.native_patch_size == 20
        assert cfg.mtp_config["markov_head_type"] == "rnn_hidden"
        assert cfg.eos_token_id == 200006
        assert cfg.quantization_config["quant_algo"] == "NVFP4"
    elif model_type == "deepseek_v41":
        assert not isinstance(cfg.text_config, dict)
        assert not isinstance(cfg.vision_config, dict)
        assert cfg.text_config.model_type == "deepseek_v41_text"
        assert cfg.text_config.max_position_embeddings == 16384
        # Read off the *composite*: the field only exists on the text tower, so this
        # passes only if attribute forwarding is wired.
        assert cfg.max_position_embeddings == 16384
    else:
        assert cfg.max_position_embeddings == 16384


@pytest.mark.parametrize(
    ("model_type", "config_cls"),
    [
        ("cosmos3", Cosmos3Config),
        ("cosmos3_omni", Cosmos3Config),  # backward-compat alias
        ("cosmos3_edge", Cosmos3EdgeConfig),
        ("cosmos3_edge_text", Cosmos3EdgeTextConfig),
        ("cosmos3_edge_vision", Cosmos3EdgeVisionConfig),
        ("cosmos3_edge_projector", Cosmos3EdgeProjectorConfig),
        ("deepseek_v32", DeepseekV3Config),
        ("kimi_k2", DeepseekV3Config),
        # The composite is covered by from_pretrained below; check subtypes directly.
        ("deepseek_v41_text", DeepseekV41TextConfig),
        ("deepseek_v41_vision", DeepseekV41VisionConfig),
        ("inkling2_text", Inkling2TextConfig),
        ("inkling2_vision", Inkling2VisionConfig),
    ],
)
def test_custom_model_type_registered_with_autoconfig(model_type, config_cls):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    assert model_type in CONFIG_MAPPING
    assert CONFIG_MAPPING[model_type] is _expected_autoconfig_class(model_type, config_cls)


@pytest.mark.parametrize(
    ("model_type", "config_cls", "config_dict"),
    [
        ("cosmos3", Cosmos3Config, _COSMOS3_MIN_CONFIG),
        ("cosmos3_edge", Cosmos3EdgeConfig, _COSMOS3_EDGE_MIN_CONFIG),
        ("deepseek_v32", DeepseekV3Config, _deepseek_min_config("deepseek_v32")),
        ("kimi_k2", DeepseekV3Config, _deepseek_min_config("kimi_k2")),
        ("deepseek_v41", DeepseekV41Config, _DEEPSEEK_V41_MIN_CONFIG),
        ("inkling2", Inkling2Config, _INKLING2_MIN_CONFIG),
    ],
)
def test_autoconfig_from_pretrained_resolves_to_registered_config(
    tmp_path, model_type, config_cls, config_dict
):
    # Mirrors what the benchmark_serving subprocess does under the hood:
    # AutoTokenizer.from_pretrained -> AutoConfig.from_pretrained. Without
    # the registration this fails through to a bare PreTrainedConfig that
    # lacks expected fields (e.g. `max_position_embeddings`, nested
    # `text_config` for Cosmos3).
    model_dir = tmp_path / model_type
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(config_dict))

    cfg = AutoConfig.from_pretrained(str(model_dir))
    _verify_autoconfig_from_pretrained(cfg, model_type, config_cls)
    if model_type in ("cosmos3", "cosmos3_edge"):
        assert cfg._name_or_path == str(model_dir)


def test_inkling2_text_config_publishes_kv_cache_layout():
    # The engine sizes sliding-window and full-attention KV pools from layer_types and
    # sliding_window; Inkling 2 states the same layout as local_layer_ids.
    from tensorrt_llm._torch.pyexecutor.config_utils import get_layer_attention_window

    cfg = Inkling2Config(**_INKLING2_MIN_CONFIG)
    text = cfg.text_config
    assert text.layer_types == [
        "full_attention" if i in (5, 11) else "sliding_attention" for i in range(12)
    ]
    assert [get_layer_attention_window(text, i) for i in range(12)] == [
        None if i in (5, 11) else 1024 for i in range(12)
    ]


def test_inkling2_preserves_the_native_sequence_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers.models.inkling2.configuration_inkling2 import (
        Inkling2TextConfig as HFInkling2TextConfig,
    )

    from tensorrt_llm._torch.pyexecutor.engine.model_setup import resolve_max_seq_len

    monkeypatch.delenv("TLLM_ALLOW_LONG_MAX_MODEL_LEN", raising=False)
    fields = HFInkling2TextConfig.from_dict({"model_max_length": 32768}).to_dict()
    for config in (Inkling2TextConfig(**fields), Inkling2Config(text_config=fields)):
        model = torch.nn.Module()
        model.model_config = SimpleNamespace(pretrained_config=config)
        assert resolve_max_seq_len(model, 65536) == 32768
    assert Inkling2TextConfig(**fields, model_max_length=4096).max_position_embeddings == 4096


def test_inkling2_text_config_derives_layout_from_local_layer_ids():
    # A stale serialized layout must not override local_layer_ids.
    text = Inkling2TextConfig(
        num_hidden_layers=4,
        local_layer_ids=[0, 2],
        layer_types=["full_attention"] * 4,
        sliding_window=7,
        sliding_window_size=512,
    )
    assert text.layer_types == [
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "full_attention",
    ]
    assert text.sliding_window == 512
    assert text.global_layer_ids == [1, 3]
    # Without local_layer_ids, every sixth layer is global, as in the release.
    assert Inkling2TextConfig(num_hidden_layers=12).global_layer_ids == [5, 11]
    with pytest.raises(ValueError, match="outside the 4 decoder layers"):
        Inkling2TextConfig(num_hidden_layers=4, local_layer_ids=[0, 4])


def test_inkling2_text_config_derives_layout_after_from_dict_overrides():
    # from_dict sets keyword overrides after construction; the layout follows the final values.
    from tensorrt_llm._torch.pyexecutor.config_utils import get_layer_attention_window

    text, unused = Inkling2TextConfig.from_dict(
        {"num_hidden_layers": 4, "local_layer_ids": [0, 2]},
        local_layer_ids=[3, 1],
        sliding_window_size=512,
        not_a_field=1,
        return_unused_kwargs=True,
    )
    assert unused == {"not_a_field": 1}
    assert text.local_layer_ids == [1, 3]
    assert text.layer_types == [
        "full_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
    ]
    assert [get_layer_attention_window(text, i) for i in range(4)] == [None, 512, None, 512]
    with pytest.raises(ValueError, match="outside the 4 decoder layers"):
        Inkling2TextConfig.from_dict({"num_hidden_layers": 4}, local_layer_ids=[1, 4])


def test_inkling2_text_config_keeps_layout_in_step_with_later_assignments():
    # model_kwargs assign fields of an existing config the same way.
    text = Inkling2TextConfig(num_hidden_layers=4, local_layer_ids=[0, 2])
    text.sliding_window_size = 2048
    text.model_max_length = 4096
    assert (text.sliding_window, text.max_position_embeddings) == (2048, 4096)
    text.num_hidden_layers = 6
    assert text.layer_types[4:] == ["full_attention", "full_attention"]
    # A rejected value leaves the config as it was.
    with pytest.raises(ValueError, match="outside the 6 decoder layers"):
        text.local_layer_ids = [0, 6]
    assert text.local_layer_ids == [0, 2]
    assert text.layer_types[:3] == ["sliding_attention", "full_attention", "sliding_attention"]
    # Shrinking the model keeps the explicit sliding-window layers it still has, and growing it
    # back restores the others.
    text.num_hidden_layers = 2
    assert text.local_layer_ids == [0, 2]
    assert text.layer_types == ["sliding_attention", "full_attention"]
    text.num_hidden_layers = 4
    assert text.global_layer_ids == [1, 3]
    # Ids given after a shrink are checked against the smaller model.
    text.num_hidden_layers = 2
    with pytest.raises(ValueError, match="outside the 2 decoder layers"):
        text.local_layer_ids = [0, 2]


def test_inkling2_text_config_shrinks_with_the_checkpoints_explicit_layout():
    # The released config lists its 40 sliding-window layers; the usual dev shrink sets only
    # num_hidden_layers (model_kwargs, or a from_dict keyword override) and must not fail.
    released = [i for i in range(48) if i % 6 != 5]
    text = Inkling2TextConfig(num_hidden_layers=48, local_layer_ids=released)
    text.num_hidden_layers = 2
    assert text.layer_types == ["sliding_attention", "sliding_attention"]
    # Growing it back restores the released split, 40 sliding-window and 8 global layers.
    text.num_hidden_layers = 48
    assert text.local_layer_ids == released
    assert text.global_layer_ids == [i for i in range(48) if i % 6 == 5]
    shrunk = Inkling2TextConfig.from_dict(
        {"num_hidden_layers": 48, "local_layer_ids": released}, num_hidden_layers=6
    )
    assert shrunk.global_layer_ids == [5]


@pytest.mark.parametrize("before, after", [(6, 12), (12, 6), (48, 2)])
def test_inkling2_text_config_keeps_the_released_pattern_when_the_layer_count_changes(
    before, after
):
    # Without local_layer_ids the release's pattern applies to any layer count: every sixth layer
    # is global. Explicit local_layer_ids are kept as given (see the tests above).
    expected = ["full_attention" if i % 6 == 5 else "sliding_attention" for i in range(after)]
    text = Inkling2TextConfig(num_hidden_layers=before)
    text.num_hidden_layers = after
    assert text.local_layer_ids is None
    assert text.layer_types == expected
    assert text.global_layer_ids == [i for i in range(after) if i % 6 == 5]
    # The same through from_dict's keyword override.
    overridden = Inkling2TextConfig.from_dict(
        {"num_hidden_layers": before}, num_hidden_layers=after
    )
    assert overridden.layer_types == expected


def test_edge_text_config_keeps_legacy_torch_dtype():
    cfg = Cosmos3EdgeTextConfig(torch_dtype="float16")
    assert cfg.dtype == torch.float16


def test_edge_rope_parameters_keep_checkpoint_keys():
    cfg = Cosmos3EdgeTextConfig(
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 1e8,
            "factor": 2.0,
            "original_max_position_embeddings": 32768,
        }
    )
    assert cfg.rope_parameters["rope_type"] == "yarn"
    assert cfg.rope_parameters["factor"] == 2.0
    assert cfg.rope_parameters["original_max_position_embeddings"] == 32768
    assert cfg.rope_parameters["type"] == "mrope"
    assert cfg.rope_parameters["mrope_interleaved"] is True


def test_edge_rope_parameters_reject_unknown_type():
    with pytest.raises(ValueError, match="not supported"):
        Cosmos3EdgeTextConfig(rope_parameters={"rope_type": "custom_rope"})


def test_edge_vision_merge_must_match_projector():
    with pytest.raises(ValueError, match="spatial_merge_size"):
        Cosmos3EdgeConfig(
            vision_config={"spatial_merge_size": 4},
            projector_config={"spatial_merge_size": 2},
        )


def test_edge_from_dict_returns_unused_kwargs():
    config, unused = Cosmos3EdgeConfig.from_dict(
        {"model_type": "cosmos3_edge", "text_config": {"torch_dtype": "float16"}},
        return_unused_kwargs=True,
        _name_or_path="/tmp/cosmos3-edge",
        not_a_config_field="kept",
    )
    assert config.text_config.dtype == torch.float16
    assert config._name_or_path == "/tmp/cosmos3-edge"
    assert unused["not_a_config_field"] == "kept"


def test_edge_attn_implementation_reaches_sub_configs():
    cfg = Cosmos3EdgeConfig(attn_implementation="sdpa")
    assert cfg.text_config._attn_implementation == "sdpa"
    assert cfg.vision_config._attn_implementation == "sdpa"
    assert cfg.projector_config._attn_implementation == "sdpa"


def test_legacy_cosmos3_omni_model_type_still_resolves(tmp_path):
    # "cosmos3_omni" is the pre-rename model_type. Checkpoints created before
    # the rename to "cosmos3" must keep loading via the backward-compat alias.
    legacy_config = {**_COSMOS3_MIN_CONFIG, "model_type": "cosmos3_omni"}
    model_dir = tmp_path / "cosmos3_omni_legacy"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(legacy_config))

    cfg = AutoConfig.from_pretrained(str(model_dir))
    assert isinstance(cfg, _expected_autoconfig_class("cosmos3_omni", Cosmos3Config))
    assert not isinstance(cfg.text_config, dict)
    assert cfg.text_config.hidden_size == 1024
    assert cfg.text_config.max_position_embeddings == 8192
    assert not isinstance(cfg.vision_config, dict)
    assert cfg.vision_config.hidden_size == 256
    assert cfg.vision_config.out_hidden_size == 1024
    assert cfg._name_or_path == str(model_dir)


@pytest.mark.parametrize("model_type", ["deepseek_v32", "kimi_k2"])
def test_load_hf_model_config_uses_autoconfig_dispatch(tmp_path, model_type):
    # ModelLoader.load_hf_model_config is the llmapi/llm_utils entry point used
    # by trtllm-serve to pre-load HF model configs. On transformers 5.5.x it
    # must dispatch via AutoConfig (which CONFIG_MAPPING.register affects), not
    # directly via PretrainedConfig.from_pretrained — the latter bypasses the
    # mapping and returns a bare PretrainedConfig without
    # `max_position_embeddings`, causing downstream AttributeError on the V3.2
    # disagg gen_only GB200 post-merge perf-sanity test.
    from tensorrt_llm.llmapi.llm_utils import ModelLoader

    model_dir = tmp_path / model_type
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "max_position_embeddings": 16384,
            }
        )
    )

    cfg = ModelLoader.load_hf_model_config(str(model_dir))
    assert cfg is not None
    assert isinstance(cfg, DeepseekV3Config)
    assert cfg.max_position_embeddings == 16384


def test_load_pretrained_config_uses_trtllm_deepseek_v4_config(tmp_path: Path) -> None:
    """load_pretrained_config must preserve DeepSeek-V4 compress_ratios, n_hash_layers, and kv_lora_rank."""
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config

    model_dir = _write_config(
        tmp_path,
        "deepseek_v4",
        {
            "model_type": "deepseek_v4",
            "num_hidden_layers": 4,
            "compress_ratios": [0, 4, 128, 4],
            "num_hash_layers": 2,
            "kv_lora_rank": 512,
        },
    )

    cfg = load_pretrained_config(model_dir)
    assert isinstance(cfg, DeepseekV4Config)
    assert cfg.compress_ratios == [0, 4, 128, 4]
    assert cfg.n_hash_layers == 2
    assert cfg.kv_lora_rank == 512


# The published nvidia/NVIDIA-Nemotron-Nano-9B-v2 pattern: "-" marks MLP layers.
_NEMOTRON_H_DENSE_PATTERN = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"


def _nemotron_h_min_config(pattern: str) -> dict:
    return {
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "hybrid_override_pattern": pattern,
        "num_hidden_layers": len(pattern),
        "hidden_size": 4480,
        "intermediate_size": 15680,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 131072,
        "vocab_size": 131072,
        "ssm_state_size": 128,
        "conv_kernel": 4,
        "chunk_size": 128,
        "n_groups": 8,
        "mamba_num_heads": 128,
        "mamba_head_dim": 80,
        "rms_norm_eps": 1e-5,
    }


def _write_config(tmp_path, name: str, config_dict: dict) -> str:
    model_dir = tmp_path / name
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(config_dict))
    return str(model_dir)


def test_nemotron_h_dense_pattern_survives_autoconfig(tmp_path):
    # transformers 5.5.x NemotronHConfig converts hybrid_override_pattern to
    # layers_block_type with a mapping that only knows "M"/"E"/"*", so every
    # dense Nemotron-H checkpoint raises `KeyError: '-'` inside
    # AutoConfig.from_pretrained (and therefore AutoTokenizer.from_pretrained).
    # TRT-LLM builds the model by iterating hybrid_override_pattern, so the
    # literal string has to survive config loading intact.
    from tensorrt_llm._torch.configs import NemotronHConfig

    model_dir = _write_config(
        tmp_path, "nemotron_h_dense", _nemotron_h_min_config(_NEMOTRON_H_DENSE_PATTERN)
    )

    cfg = AutoConfig.from_pretrained(model_dir)

    assert isinstance(cfg, NemotronHConfig)
    assert cfg.hybrid_override_pattern == _NEMOTRON_H_DENSE_PATTERN
    assert cfg.num_hidden_layers == len(_NEMOTRON_H_DENSE_PATTERN)
    # Layer routing in modeling_nemotron_h / model_config counts these chars.
    assert cfg.hybrid_override_pattern.count("*") == 4
    assert cfg.hybrid_override_pattern.count("M") == 27
    assert cfg.hybrid_override_pattern.count("-") == 25
    assert cfg.layers_block_type.count("mlp") == 25
    # Attributes modeling_nemotron_h reads off the pretrained config.
    assert cfg.ssm_state_size == 128
    assert cfg.mamba_head_dim == 80
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.num_nextn_predict_layers == 0


@pytest.mark.parametrize(
    "declared_dtype, expected_dtype",
    [
        (None, torch.bfloat16),
        ("float32", torch.float32),
    ],
)
def test_nemotron_h_dense_ssm_cache_dtype_follows_checkpoint(
    tmp_path, declared_dtype, expected_dtype
):
    # NemotronHConfig must not invent an SSM cache dtype: without a declared one
    # the recurrent-state cache is sized in the model dtype, as with the
    # checkpoint's own remote-code config.
    from tensorrt_llm._torch.configs import NemotronHConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import resolve_auto_ssm_cache_dtype

    config_dict = _nemotron_h_min_config(_NEMOTRON_H_DENSE_PATTERN)
    config_dict["torch_dtype"] = "bfloat16"
    if declared_dtype is not None:
        config_dict["mamba_ssm_cache_dtype"] = declared_dtype

    cfg = AutoConfig.from_pretrained(_write_config(tmp_path, "nemotron_h_ssm", config_dict))

    assert isinstance(cfg, NemotronHConfig)
    assert cfg.mamba_ssm_cache_dtype == declared_dtype
    assert resolve_auto_ssm_cache_dtype(cfg, torch.float16) == expected_dtype


def test_nemotron_h_representable_pattern_uses_native_config(tmp_path):
    # Patterns the installed transformers can express must keep loading through
    # the native class, so this shim cannot regress checkpoints that work today.
    from transformers.models.nemotron_h.configuration_nemotron_h import (
        NemotronHConfig as HFNemotronHConfig,
    )

    model_dir = _write_config(tmp_path, "nemotron_h_moe", _nemotron_h_min_config("M*E" * 4))

    cfg = AutoConfig.from_pretrained(model_dir)

    assert type(cfg) is HFNemotronHConfig
    assert cfg.hybrid_override_pattern == "M*E" * 4


def test_nemotron_h_invalid_pattern_rejected():
    from tensorrt_llm._torch.configs import NemotronHConfig

    with pytest.raises(ValueError, match="hybrid_override_pattern"):
        NemotronHConfig(
            hybrid_override_pattern="M*XZ-",
            layers_block_type=["mamba", "attention", "moe", "mlp", "mlp"],
        )


@pytest.mark.parametrize(
    "layers_block_type",
    [
        ["moe", "moe", "moe"],
        ["mamba"],
    ],
)
def test_nemotron_h_pattern_overrides_explicit_block_types(layers_block_type):
    from tensorrt_llm._torch.configs import NemotronHConfig

    config = NemotronHConfig(hybrid_override_pattern="M-*", layers_block_type=layers_block_type)

    assert config.layers_block_type == ["mamba", "mlp", "attention"]
    assert len(config.layers_block_type) == config.num_hidden_layers


def test_nemotron_h_mtp_pattern_follows_block_types():
    # speculative/utils.py overlays a draft checkpoint's mtp_layers_block_type
    # onto the target config; the pattern modeling_nemotron_h builds MTP layers
    # from must follow it, as it does on the native config.
    from tensorrt_llm._torch.configs import NemotronHConfig

    config = NemotronHConfig(hybrid_override_pattern="M-*", mtp_hybrid_override_pattern="*E*")
    assert config.mtp_layers_block_type == ["attention", "moe", "attention"]

    # An explicit pattern wins over a block-type list left at its default.
    config = NemotronHConfig(
        hybrid_override_pattern="M-*",
        mtp_hybrid_override_pattern="*E*",
        mtp_layers_block_type=["attention", "moe"],
    )
    assert config.mtp_hybrid_override_pattern == "*E*"

    config.mtp_layers_block_type = ["moe"]
    assert config.mtp_hybrid_override_pattern == "E"
    with pytest.raises(AttributeError):
        config.mtp_hybrid_override_pattern = "*E"


def test_nemotron_h_keeps_use_cache():
    from tensorrt_llm._torch.configs import NemotronHConfig

    assert NemotronHConfig(hybrid_override_pattern="-").use_cache is True
    assert NemotronHConfig(hybrid_override_pattern="-", use_cache=False).use_cache is False


def test_nemotron_h_block_types_only_dense_checkpoint(tmp_path):
    # transformers >= 5.13 re-saves only layers_block_type; "mlp" entries there
    # are as unrepresentable natively as "-" in the pattern.
    from tensorrt_llm._torch.configs import NemotronHConfig

    config_dict = _nemotron_h_min_config("M-M*")
    del config_dict["hybrid_override_pattern"]
    config_dict["layers_block_type"] = ["mamba", "mlp", "mamba", "attention"]

    cfg = AutoConfig.from_pretrained(_write_config(tmp_path, "nemotron_h_list", config_dict))

    assert isinstance(cfg, NemotronHConfig)
    assert cfg.hybrid_override_pattern == "M-M*"


def test_nemotron_h_missing_pattern_rejected():
    from tensorrt_llm._torch.configs import NemotronHConfig

    with pytest.raises(ValueError, match="hybrid_override_pattern"):
        NemotronHConfig(hybrid_override_pattern=None)


def test_nemotron_h_invalid_block_type_rejected():
    from tensorrt_llm._torch.configs import NemotronHConfig

    with pytest.raises(ValueError, match="layers_block_type"):
        NemotronHConfig(hybrid_override_pattern=None, layers_block_type=["unknown"])


def test_transformers_tokenizer_registers_dense_nemotron_h_in_clean_process(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    config_dict = _nemotron_h_min_config(_NEMOTRON_H_DENSE_PATTERN)
    config_dict["tokenizer_class"] = "PreTrainedTokenizerFast"
    model_dir = Path(_write_config(tmp_path, "nemotron_h_tokenizer", config_dict))

    backend = Tokenizer(WordLevel({"<unk>": 0, "hello": 1}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.save(str(model_dir / "tokenizer.json"))

    script = """
import sys

from tensorrt_llm.tokenizer.tokenizer import TransformersTokenizer

assert "tensorrt_llm._torch.configs" not in sys.modules
tokenizer = TransformersTokenizer.from_pretrained(sys.argv[1])
assert tokenizer.encode("hello") == [1]
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(model_dir)],
        # Do not put the source checkout first on sys.path: CPU L0 runs this
        # test against the built wheel, while the checkout has no compiled
        # tensorrt_llm.bindings extension for a fresh interpreter to import.
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr


def test_load_hf_model_config_handles_dense_nemotron_h(tmp_path):
    # ModelLoader.load_hf_model_config swallows exceptions and returns None,
    # which is how the KeyError surfaced as a confusing downstream failure.
    from tensorrt_llm.llmapi.llm_utils import ModelLoader

    model_dir = _write_config(
        tmp_path, "nemotron_h_loader", _nemotron_h_min_config(_NEMOTRON_H_DENSE_PATTERN)
    )

    cfg = ModelLoader.load_hf_model_config(model_dir)

    assert cfg is not None
    assert cfg.hybrid_override_pattern == _NEMOTRON_H_DENSE_PATTERN


@pytest.mark.parametrize("tokenizer_metadata", [False, True])
def test_beam_standard_config_and_tokenizer_loading(tmp_path, tokenizer_metadata: bool) -> None:
    import pickle

    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    from tensorrt_llm._torch.configs import BeamConfig, TrtllmBeamConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import _CONFIG_REGISTRY, load_pretrained_config
    from tensorrt_llm.tokenizer import load_hf_tokenizer

    assert BeamConfig is TrtllmBeamConfig
    config = TrtllmBeamConfig().to_dict()
    # The full-attention NoPE entry must survive both config-loading paths.
    assert config["rope_parameters"]["full_attention"] is None
    (tmp_path / "config.json").write_text(json.dumps(config))
    words = ["<unk>", "old", "prompt", "latest", "user", "turn"]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    if tokenizer_metadata:
        PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>").save_pretrained(
            tmp_path
        )
    else:
        backend.save(str(tmp_path / "tokenizer.json"))

    assert _CONFIG_REGISTRY["beam"] is TrtllmBeamConfig
    for loaded in (AutoConfig.from_pretrained(tmp_path), load_pretrained_config(str(tmp_path))):
        assert isinstance(loaded, TrtllmBeamConfig)
        assert loaded.name_or_path == str(tmp_path)
        assert loaded.rope_parameters == config["rope_parameters"]
    automatic = AutoTokenizer.from_pretrained(tmp_path, trust_remote_code=False)
    assert isinstance(automatic, PreTrainedTokenizerFast)
    # This is also the standard loader called by PostprocWorker.__init__.
    worker_tokenizer = load_hf_tokenizer(str(tmp_path), trust_remote_code=False)
    assert worker_tokenizer is not None
    prompt = "old prompt latest user turn"
    assert automatic.encode(prompt) == worker_tokenizer.encode(prompt) == [1, 2, 3, 4, 5]
    assert worker_tokenizer.tokenizer.padding_side == "left"
    assert worker_tokenizer.tokenizer.truncation_side == "left"
    assert worker_tokenizer.encode(prompt, truncation=True, max_length=3) == [3, 4, 5]
    assert worker_tokenizer.decode([3, 4, 5]) == "latest user turn"
    restored = pickle.loads(pickle.dumps(worker_tokenizer))
    assert type(restored) is type(worker_tokenizer)
    assert restored.encode(prompt) == [1, 2, 3, 4, 5]

    # A worker starts in a fresh interpreter and loads the tokenizer without a
    # Beam-specific class or prior model construction.
    script = """
import sys
from tensorrt_llm.tokenizer import load_hf_tokenizer
worker = load_hf_tokenizer(sys.argv[1], trust_remote_code=False)
assert worker.encode("old prompt latest user turn", truncation=True, max_length=3) == [3, 4, 5]
assert worker.decode([3, 4, 5]) == "latest user turn"
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_mistral_large4_index_sharing_rejects_unknown_role():
    cfg = MistralLarge4Config(index_sharing=["full", "partial"])
    with pytest.raises(ValueError, match="'full' or 'shared'"):
        _ = cfg.index_topk_pattern


def test_explicit_cosmos3_edge_registration_is_preserved_in_fresh_process(tmp_path: Path) -> None:
    """Application AutoConfig.register providers are not overwritten by TRT-LLM imports."""
    script = """
from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

class AppCosmos3EdgeConfig(PretrainedConfig):
    model_type = "cosmos3_edge"

AutoConfig.register("cosmos3_edge", AppCosmos3EdgeConfig, exist_ok=True)
import tensorrt_llm._torch.configs  # noqa: F401
assert CONFIG_MAPPING["cosmos3_edge"] is AppCosmos3EdgeConfig
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
        check=True,
    )


def test_exaone4_5_trailing_mtp_config_loads_in_fresh_process(tmp_path: Path) -> None:
    """EXAONE 4.5 trailing MTP normalization works before modeling_exaone4_5 is imported."""
    config = {
        "model_type": "exaone4_5",
        "text_config": {
            "model_type": "exaone4",
            "num_hidden_layers": 4,
            "_num_mtp_layers": 1,
            "num_nextn_predict_layers": 1,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
            ],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    script = f"""
import sys
import tensorrt_llm  # noqa: F401
from transformers import AutoConfig
from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config

assert "tensorrt_llm._torch.models.modeling_exaone4_5" not in sys.modules
cfg = AutoConfig.from_pretrained({str(tmp_path)!r})
assert len(cfg.text_config.layer_types) == 4
loaded = load_pretrained_config({str(tmp_path)!r})
assert len(loaded.text_config.layer_types) == 4
assert "tensorrt_llm._torch.models.modeling_exaone4_5" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
        check=True,
    )
