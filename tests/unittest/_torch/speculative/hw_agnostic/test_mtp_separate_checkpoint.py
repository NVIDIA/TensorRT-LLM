# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import PretrainedConfig

from tensorrt_llm._torch.configs.nemotron_shortcut import NemotronShortcutTextConfig
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.models import modeling_speculative
from tensorrt_llm._torch.models.checkpoints.hf.nemotron_h_weight_mapper import (
    NemotronHHfWeightMapper,
)
from tensorrt_llm._torch.speculative.utils import (
    filter_mtp_checkpoint_weights,
    resolve_mtp_checkpoint_source,
    select_mtp_checkpoint_weights,
    skip_modules_for_separate_mtp_checkpoint,
    update_spec_config_from_model_config,
    uses_mtp_head_checkpoint,
)
from tensorrt_llm.llmapi.llm_args import Eagle3DecodingConfig, MTPDecodingConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig


class _ExternalDraftModelTarget:
    build_mtp_draft_model_from_config = True


class _EmbeddedOrHeadReplacementTarget:
    pass


def _resolve_as_head_checkpoint(spec_config):
    pretrained_config = PretrainedConfig(architectures=["TargetModel"], num_nextn_predict_layers=1)
    update_spec_config_from_model_config(
        spec_config, pretrained_config, _EmbeddedOrHeadReplacementTarget
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("head_algo", [QuantAlgo.FP8, QuantAlgo.W4A16_NVFP4])
def test_replacement_mtp_loads_quantized_lm_head(monkeypatch, head_algo):
    from tensorrt_llm._torch.models import modeling_utils

    loaded = {}
    monkeypatch.setattr(
        modeling_utils,
        "_load_weights_impl_v2",
        lambda model, weights, mapper, **kwargs: loaded.update(weights=weights, **kwargs),
    )
    model = _make_one_engine_stub(
        MTPDecodingConfig(max_draft_len=1, speculative_model="/path/to/mtp"), num_hidden_layers=52
    )
    model.draft_model.owns_lm_head = True
    model.draft_model.lm_head = SimpleNamespace(quant_config=QuantConfig(quant_algo=head_algo))
    mapper = _PassthroughMtpMapper(52)
    head_weights = {"lm_head.weight": torch.ones(4, 4), "lm_head.weight_scale": torch.ones(1)}
    if head_algo == QuantAlgo.W4A16_NVFP4:
        head_weights["lm_head.weight_scale_2"] = torch.ones(1)
    weights = {
        **_nemotron_style_mtp_weights(include_shared_head=False),
        **head_weights,
        "model.embed_tokens.weight": torch.zeros(4, 4),
    }

    model.load_draft_weights(weights, mapper)

    assert loaded["allow_partial_loading"] is False
    assert loaded["skip_modules"] == ["shared_head"]
    assert "mtp_layers.0.layers.0.enorm.weight" in loaded["weights"]
    assert "model.embed_tokens.weight" not in loaded["weights"]
    for name, value in head_weights.items():
        assert loaded["weights"][name] is value
        with pytest.raises(ValueError, match="missing " + name):
            model.load_draft_weights({k: v for k, v in weights.items() if k != name}, mapper)

    model.draft_model.owns_lm_head = False
    model.load_draft_weights(weights, mapper)
    assert not any(name.startswith("lm_head.") for name in loaded["weights"])


@pytest.mark.cpu_only
@pytest.mark.parametrize("head_algo", [QuantAlgo.FP8, QuantAlgo.W4A16_NVFP4])
@pytest.mark.parametrize(
    "target_has_scale,draft_has_scale,exclude_head",
    [(False, True, False), (True, False, False), (True, True, True)],
)
def test_homogeneous_replacement_head_uses_its_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    head_algo: QuantAlgo,
    target_has_scale: bool,
    draft_has_scale: bool,
    exclude_head: bool,
) -> None:
    from tensorrt_llm._torch.models import modeling_utils

    monkeypatch.setattr(
        "tensorrt_llm._torch.models.modeling_nemotron_h.NemotronHMTP", lambda *args: nn.Identity()
    )
    monkeypatch.setattr("tensorrt_llm._torch.modules.linear.get_sm_version", lambda: 100)
    target_dir, draft_dir = tmp_path / "target", tmp_path / "draft"
    head_weights = {}
    for directory, has_scale in ((target_dir, target_has_scale), (draft_dir, draft_has_scale)):
        directory.mkdir()
        tensors = {"lm_head.weight": torch.ones(32, 16, dtype=torch.bfloat16)}
        if has_scale:
            tensors["lm_head.weight_scale"] = torch.ones(1)
            if head_algo == QuantAlgo.W4A16_NVFP4:
                tensors["lm_head.weight_scale_2"] = torch.ones(1)
        save_file(tensors, str(directory / "model.safetensors"))
        if directory == draft_dir:
            head_weights = tensors
    (draft_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "quantization": {
                    "quant_algo": head_algo,
                    "group_size": 16,
                    "exclude_modules": ["lm_head"] if exclude_head else [],
                }
            }
        )
    )
    model = _make_one_engine_stub(
        MTPDecodingConfig(max_draft_len=1, speculative_model=str(draft_dir)), num_hidden_layers=2
    )
    pretrained = PretrainedConfig(
        architectures=["NemotronHForCausalLM"],
        num_hidden_layers=2,
        num_nextn_predict_layers=1,
        hidden_size=16,
        vocab_size=32,
        torch_dtype=torch.bfloat16,
        tie_word_embeddings=False,
        _name_or_path=str(target_dir),
    )
    pretrained.model_type = "nemotron_h"
    target_config = ModelConfig(
        pretrained_config=pretrained,
        spec_config=model.spec_config,
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
    )
    draft_config = modeling_speculative._replacement_mtp_model_config(target_config)
    with torch.device("cpu"):
        target_head = nn.Linear(16, 32, bias=False)
        target = SimpleNamespace(aux_stream_dict={}, embed_tokens=nn.Embedding(32, 16))
        draft = modeling_speculative.MTPForCausalLM(draft_config, 2, target_head, target)
    owns_head = draft_has_scale and not exclude_head
    assert draft.owns_lm_head == owns_head
    assert (draft.lm_head is target_head) == (not owns_head)
    if owns_head:
        assert isinstance(draft.lm_head.quant_config, QuantConfig)
        assert draft.lm_head.quant_config.quant_algo == head_algo
        packed = head_algo == QuantAlgo.W4A16_NVFP4
        assert draft.lm_head.weight.shape == (32, 8 if packed else 16)
        assert draft.lm_head.weight.dtype == (torch.uint8 if packed else torch.float8_e4m3fn)
    assert draft_config.quant_config_dict is None
    assert draft_config.quant_config.kv_cache_quant_algo == QuantAlgo.FP8
    assert draft_config.spec_config is target_config.spec_config
    assert target_config.quant_config.quant_algo is None
    assert pretrained._name_or_path == str(target_dir)

    loaded = {}
    monkeypatch.setattr(
        modeling_utils,
        "_load_weights_impl_v2",
        lambda model, weights, mapper, **kwargs: loaded.update(weights=weights, **kwargs),
    )
    model.draft_model = draft
    model.load_draft_weights(
        {**_nemotron_style_mtp_weights(include_shared_head=False), **head_weights},
        _PassthroughMtpMapper(2),
    )
    assert loaded["allow_partial_loading"] is False
    assert any(name.startswith("lm_head.") for name in loaded["weights"]) == owns_head
    if owns_head:
        for name, tensor in head_weights.items():
            assert loaded["weights"][name] is tensor


def test_needs_separate_draft_weights_for_mtp_with_speculative_model():
    cfg = MTPDecodingConfig(max_draft_len=3, speculative_model="/path/to/mtp")
    _resolve_as_head_checkpoint(cfg)
    assert cfg.needs_separate_draft_weights is True

    cfg_no_draft = MTPDecodingConfig(max_draft_len=3)
    assert cfg_no_draft.needs_separate_draft_weights is False


def test_needs_separate_draft_weights_still_true_for_eagle3():
    cfg = Eagle3DecodingConfig(max_draft_len=3, speculative_model="/path/to/eagle3")
    assert cfg.needs_separate_draft_weights is True


def test_uses_mtp_head_checkpoint_helper():
    spec_config = MTPDecodingConfig(max_draft_len=3, speculative_model="/path/to/mtp")
    _resolve_as_head_checkpoint(spec_config)
    assert uses_mtp_head_checkpoint(spec_config) is True
    assert uses_mtp_head_checkpoint(MTPDecodingConfig(max_draft_len=3)) is False
    assert uses_mtp_head_checkpoint(None) is False


@pytest.mark.parametrize(
    ("speculative_model", "target_model_cls", "expected_checkpoint_type"),
    [
        (None, _EmbeddedOrHeadReplacementTarget, "embedded"),
        ("/path/to/mtp", _EmbeddedOrHeadReplacementTarget, "head_replacement"),
        ("/path/to/assistant", _ExternalDraftModelTarget, "external_draft_model"),
    ],
)
def test_mtp_checkpoint_type_selects_draft_model_constructor(
    monkeypatch, speculative_model, target_model_cls, expected_checkpoint_type
):
    spec_config = MTPDecodingConfig(max_draft_len=3, speculative_model=speculative_model)
    pretrained_config = PretrainedConfig(architectures=["TargetModel"], num_hidden_layers=52)
    model_config = ModelConfig(
        spec_config=spec_config,
        moe_backend="MEGAMOE_CUTEDSL",
        pretrained_config=pretrained_config,
    )
    update_spec_config_from_model_config(spec_config, pretrained_config, target_model_cls)

    external_draft_model = object()
    monkeypatch.setattr(
        modeling_speculative.AutoModelForCausalLM,
        "from_config",
        lambda draft_config: external_draft_model,
    )
    monkeypatch.setattr(
        modeling_speculative,
        "MTPForCausalLM",
        lambda cfg, *_: cfg,
    )

    draft_config = object() if expected_checkpoint_type == "external_draft_model" else None
    draft_model = modeling_speculative.get_draft_model(
        model_config, draft_config, object(), object()
    )

    if expected_checkpoint_type == "external_draft_model":
        assert spec_config.uses_external_draft_model
        assert not spec_config.uses_replacement_heads
        assert draft_model is external_draft_model
    else:
        assert not spec_config.uses_external_draft_model
        assert spec_config.uses_replacement_heads is (
            expected_checkpoint_type == "head_replacement"
        )
        assert draft_model.is_speculative_draft and not model_config.is_speculative_draft


@pytest.mark.cpu_only
@pytest.mark.parametrize("arch", ["llama3", "mistral_large3", "mtp"])
def test_draft_loader_marks_speculative_config(arch, monkeypatch):
    from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import MistralConfigLoader

    config = PretrainedConfig(architectures=["TargetModel"], num_hidden_layers=52)
    if arch == "mtp":
        spec = MTPDecodingConfig(max_draft_len=1, speculative_model="draft")
        update_spec_config_from_model_config(spec, config, _ExternalDraftModelTarget)
    else:
        spec = Eagle3DecodingConfig(
            max_draft_len=1, speculative_model="draft", eagle3_model_arch=arch
        )
    target = ModelConfig(spec_config=spec, pretrained_config=config, mapping=Mapping())
    base = modeling_speculative.DecoderModelForCausalLM
    monkeypatch.setattr(base, "__init__", lambda self, *a, **kw: nn.Module.__init__(self))

    def load(*args, **kwargs):
        assert kwargs["is_speculative_draft"] is True
        raise StopIteration

    monkeypatch.setattr(MistralConfigLoader, "load", load)
    monkeypatch.setattr(ModelConfig, "from_pretrained", load)
    with pytest.raises(StopIteration):
        modeling_speculative.SpecDecOneEngineForCausalLM(nn.Module(), target, 16, 32)


def test_speculative_model_equal_to_target_keeps_embedded_mtp(tmp_path):
    """speculative_model == the target checkpoint is the pre-feature API usage."""
    target_dir = tmp_path / "target"
    target_dir.mkdir()

    cfg = MTPDecodingConfig(max_draft_len=3, speculative_model=str(target_dir))

    resolve_mtp_checkpoint_source(cfg, str(target_dir))
    assert uses_mtp_head_checkpoint(cfg) is False
    assert cfg.needs_separate_draft_weights is False
    # The user-provided value is left untouched.
    assert cfg.speculative_model == str(target_dir)


def test_speculative_model_equal_to_target_matches_equivalent_paths(tmp_path):
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    link_dir = tmp_path / "target_link"
    link_dir.symlink_to(target_dir, target_is_directory=True)

    cfg = MTPDecodingConfig(max_draft_len=3, speculative_model=str(link_dir))
    resolve_mtp_checkpoint_source(cfg, str(target_dir) + "/")
    assert uses_mtp_head_checkpoint(cfg) is False


def test_separate_mtp_checkpoint_survives_resolution(tmp_path):
    target_dir = tmp_path / "target"
    target_dir.mkdir()
    mtp_dir = tmp_path / "mtp_heads"
    mtp_dir.mkdir()

    cfg = MTPDecodingConfig(max_draft_len=3, speculative_model=str(mtp_dir))
    resolve_mtp_checkpoint_source(cfg, str(target_dir))
    _resolve_as_head_checkpoint(cfg)
    assert uses_mtp_head_checkpoint(cfg) is True
    assert cfg.needs_separate_draft_weights is True


def test_resolution_does_not_affect_eagle3(tmp_path):
    """Eagle3 always loads its draft from speculative_model, same dir or not."""
    target_dir = tmp_path / "target"
    target_dir.mkdir()

    cfg = Eagle3DecodingConfig(max_draft_len=3, speculative_model=str(target_dir))
    resolve_mtp_checkpoint_source(cfg, str(target_dir))
    assert cfg.needs_separate_draft_weights is True


def test_filter_and_select_mtp_checkpoint_weights():
    weights = {
        "backbone.layers.0.mixer.weight": torch.ones(2),
        "mtp.layers.0.enorm.weight": torch.ones(4),
        "mtp.layers.1.norm.weight": torch.ones(4),
        "lm_head.weight": torch.ones(3),
    }
    filtered = filter_mtp_checkpoint_weights(weights)
    assert "backbone.layers.0.mixer.weight" in filtered
    assert "lm_head.weight" in filtered
    assert "mtp.layers.0.enorm.weight" not in filtered
    assert "mtp.layers.1.norm.weight" not in filtered

    selected = select_mtp_checkpoint_weights(weights)
    assert set(selected) == {
        "mtp.layers.0.enorm.weight",
        "mtp.layers.1.norm.weight",
    }


def test_update_spec_config_prefers_speculative_model_mtp_fields(tmp_path):
    mtp_dir = tmp_path / "mtp_heads"
    mtp_dir.mkdir()
    (mtp_dir / "config.json").write_text(
        json.dumps(
            {
                "num_nextn_predict_layers": 1,
                "mtp_hybrid_override_pattern": "*E",
                "mtp_block_configs": [{"block_type": "moe", "num_experts": 8}],
            }
        )
    )

    # Target has no MTP (or stale MTP metadata).
    model_config = SimpleNamespace(
        architectures=["NemotronHForCausalLM"],
        num_nextn_predict_layers=0,
        mtp_layers_block_type=None,
        mtp_block_configs=None,
    )
    spec_config = MTPDecodingConfig(max_draft_len=5, speculative_model=str(mtp_dir))

    update_spec_config_from_model_config(spec_config, model_config)

    assert spec_config.num_nextn_predict_layers == 1
    assert model_config.num_nextn_predict_layers == 1
    # Legacy pattern string is converted to the writable HF field.
    assert model_config.mtp_layers_block_type == ["attention", "moe"]
    assert model_config.mtp_block_configs == [{"block_type": "moe", "num_experts": 8}]
    # User-set max_draft_len is preserved for Eagle-style replay.
    assert spec_config.max_draft_len == 5


def test_update_spec_config_uses_mtp_layers_block_type_when_present(tmp_path):
    mtp_dir = tmp_path / "mtp_heads"
    mtp_dir.mkdir()
    (mtp_dir / "config.json").write_text(
        json.dumps(
            {
                "num_nextn_predict_layers": 1,
                "mtp_layers_block_type": ["attention", "moe"],
            }
        )
    )

    model_config = SimpleNamespace(
        architectures=["NemotronHForCausalLM"],
        num_nextn_predict_layers=0,
        mtp_layers_block_type=None,
    )
    spec_config = MTPDecodingConfig(max_draft_len=3, speculative_model=str(mtp_dir))
    update_spec_config_from_model_config(spec_config, model_config)
    assert model_config.mtp_layers_block_type == ["attention", "moe"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("architecture", ["NemotronHForCausalLM", "Qwen3NextForCausalLM"])
def test_replacement_without_head_count_uses_shared_head(tmp_path, architecture):
    (tmp_path / "config.json").write_text(json.dumps({"mtp_hybrid_override_pattern": "*E"}))
    language_config = SimpleNamespace(
        architectures=[architecture],
        hybrid_override_pattern="*E",
        num_nextn_predict_layers=0,
        mtp_layers_block_type=None,
    )
    spec_config = MTPDecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))

    update_spec_config_from_model_config(spec_config, language_config)

    assert language_config.num_nextn_predict_layers == 1
    assert spec_config.num_nextn_predict_layers == 1
    assert spec_config.spec_dec_mode.is_mtp_eagle_one_model()
    assert spec_config.max_draft_len == 3
    assert language_config.mtp_layers_block_type == ["attention", "moe"]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "architecture",
    [
        "NemotronH_Nano_VL_V2",
        "NemotronH_Nano_Omni_Reasoning_V3",
        "NemotronH_Omni_Reasoning_V3",
    ],
)
def test_nemotron_embedded_multimodal_mtp_uses_language_config(architecture: str) -> None:
    language_config = SimpleNamespace(
        architectures=["NemotronHForCausalLM"],
        num_nextn_predict_layers=2,
        hybrid_override_pattern="*E",
        mtp_layers_block_type=["attention", "moe"],
    )
    config = SimpleNamespace(architectures=[architecture], llm_config=language_config)
    spec_config = MTPDecodingConfig(max_draft_len=3)

    update_spec_config_from_model_config(spec_config, config)

    assert spec_config.num_nextn_predict_layers == 2
    assert spec_config.spec_dec_mode.is_mtp_vanilla()
    assert spec_config.max_draft_len == 2
    assert not spec_config.uses_replacement_heads


@pytest.mark.cpu_only
def test_update_spec_config_from_loaded_model_unwraps_compiled_model() -> None:
    from tensorrt_llm._torch.speculative.utils import update_spec_config_from_loaded_model

    config = PretrainedConfig(architectures=["TargetModel"], num_nextn_predict_layers=1)
    spec_config = MTPDecodingConfig(max_draft_len=3, speculative_model="/path/to/assistant")
    update_spec_config_from_model_config(spec_config, config, _ExternalDraftModelTarget)
    assert spec_config.uses_external_draft_model

    compiled_stub = SimpleNamespace(_orig_mod=_ExternalDraftModelTarget(), config=config)
    update_spec_config_from_loaded_model(spec_config, compiled_stub)

    assert spec_config.uses_external_draft_model
    assert not spec_config.uses_replacement_heads


@pytest.mark.cpu_only
def test_mtp_two_draft_tokens_share_one_checkpoint_layer() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.decoder import ShortcutForCausalLM

    # This checkpoint records draft depth even though it stores a single set of weights.
    text = NemotronShortcutTextConfig(num_nextn_predict_layers=2, mtp_use_repeated_layer=True)
    spec = MTPDecodingConfig(max_draft_len=2)
    update_spec_config_from_model_config(spec, text, ShortcutForCausalLM)
    assert spec.spec_dec_mode.is_mtp_eagle_one_model()
    assert spec.num_nextn_predict_layers == 1
    assert spec.max_draft_len == spec.max_total_draft_tokens == text.num_nextn_predict_layers == 2


@pytest.mark.cpu_only
def test_model_loader_passes_v2_target_cls_for_replacement_mtp_heads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from unittest.mock import Mock

    from tensorrt_llm._torch.pyexecutor import model_loader
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    draft_dir = tmp_path / "draft"
    draft_dir.mkdir()
    (draft_dir / "config.json").write_text("{}")

    class _RepeatedMtpTarget:
        @staticmethod
        def get_num_mtp_layers(pretrained_config: object) -> int:
            return 1

    pretrained = PretrainedConfig(
        architectures=["UnregisteredV2Arch"],
        num_nextn_predict_layers=2,
    )
    spec = MTPDecodingConfig(max_draft_len=2, speculative_model=str(draft_dir))
    update_spec_config_from_model_config(spec, pretrained, _RepeatedMtpTarget)
    assert spec.uses_replacement_heads
    assert spec.num_nextn_predict_layers == 1

    config = ModelConfig(pretrained_config=pretrained, mapping=Mapping(), spec_config=spec)
    llm_args = TorchLlmArgs(model="/tmp/dummy_model", speculative_config=spec)
    monkeypatch.setattr(
        model_loader, "modeling_v2_resolve_on_all_ranks", lambda *_args: _RepeatedMtpTarget
    )
    checkpoint_loader = Mock(load_config=Mock(return_value=config))
    loader = model_loader.ModelLoader(llm_args, config.mapping, spec, None, 128, 128)
    loader._load_and_validate_config("/tmp/dummy_model", checkpoint_loader)

    assert spec.num_nextn_predict_layers == 1
    assert spec.spec_dec_mode.is_mtp_eagle_one_model()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "moe_selection",
    [{"moe_backend": "CUTLASS"}, {"moe_tactic": "cutlass"}],
    ids=["moe_backend", "moe_tactic"],
)
def test_mtp_moe_selection_allowed_for_shared_kv_replacement_heads(tmp_path, moe_selection) -> None:
    """Replacement heads load through their own weight mapper, so they select for themselves."""
    spec_config = MTPDecodingConfig(
        max_draft_len=1,
        speculative_model=str(tmp_path),
        **moe_selection,
    )
    model_config = SimpleNamespace(
        architectures=["Gemma4ForCausalLM"],
        num_nextn_predict_layers=1,
    )

    update_spec_config_from_model_config(
        spec_config, model_config, _EmbeddedOrHeadReplacementTarget
    )

    assert spec_config.uses_replacement_heads
    assert spec_config._use_shared_kv_cache
    for field, value in moe_selection.items():
        assert getattr(spec_config, field) == value


def test_remap_preprocessed_mtp_weights_for_draft_model():
    from tensorrt_llm._torch.speculative.utils import remap_preprocessed_mtp_weights_for_draft_model

    weights = {
        "model.layers.52.layers.0.enorm.weight": torch.ones(4),
        "model.layers.52.layers.1.norm.weight": torch.ones(4),
    }
    remapped = remap_preprocessed_mtp_weights_for_draft_model(
        weights, num_hidden_layers=52, num_mtp_layers=1
    )
    assert remapped == {
        "mtp_layers.0.layers.0.enorm.weight": weights["model.layers.52.layers.0.enorm.weight"],
        "mtp_layers.0.layers.1.norm.weight": weights["model.layers.52.layers.1.norm.weight"],
    }


def test_skip_modules_for_separate_mtp_checkpoint_shared_head():
    # Nemotron-style: no shared_head tensors -> skip so strict load does not
    # demand an absent module.
    nemotron_keys = {
        "mtp_layers.0.layers.0.enorm.weight": torch.ones(4),
        "mtp_layers.0.layers.1.final_layernorm.weight": torch.ones(4),
    }
    assert skip_modules_for_separate_mtp_checkpoint(nemotron_keys) == ["shared_head"]

    # DeepSeek / Qwen / Exaone: shared_head.norm is present -> load it.
    deepseek_keys = {
        "mtp_layers.0.enorm.weight": torch.ones(4),
        "mtp_layers.0.shared_head.norm.weight": torch.ones(4),
    }
    assert skip_modules_for_separate_mtp_checkpoint(deepseek_keys) == []

    # Step3: shared_head also owns an output projection -> still load.
    step3_keys = {
        "mtp_layers.0.shared_head.norm.weight": torch.ones(4),
        "mtp_layers.0.shared_head.output.weight": torch.ones(4, 4),
    }
    assert skip_modules_for_separate_mtp_checkpoint(step3_keys) == []


def _make_one_engine_stub(spec_config, num_hidden_layers: int = 52):
    """A bare SpecDecOneEngineForCausalLM with just the module tree we need.

    ``__init__`` builds a whole target model, so construct the instance
    directly and register only the two aliases of a single MTP head: the
    target's ``model.layers[N]`` and ``draft_model.mtp_layers[0]``.
    """
    from tensorrt_llm._torch.models.modeling_speculative import SpecDecOneEngineForCausalLM

    _resolve_as_head_checkpoint(spec_config)

    class _OneEngineStub(SpecDecOneEngineForCausalLM):
        # The real ``config`` is a read-only property over
        # ``model_config.pretrained_config``, which this stub never builds.
        config = SimpleNamespace(num_hidden_layers=num_hidden_layers)

    model = object.__new__(_OneEngineStub)
    torch.nn.Module.__init__(model)

    head = torch.nn.Module()
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([torch.nn.Module(), head])
    model.model = inner
    draft = torch.nn.Module()
    draft.mtp_layers = torch.nn.ModuleList([head])
    model.draft_model = draft
    model.spec_config = spec_config
    return model


def _capture_parent_load_weights(monkeypatch) -> dict:
    """Intercept the base-class load to inspect the dispatch arguments."""
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM

    captured = {}

    def fake_load_weights(
        self,
        weights,
        weight_mapper=None,
        skip_modules=(),
        params_map=None,
        allow_partial_loading=False,
    ):
        captured["skip_modules"] = list(skip_modules)
        captured["allow_partial_loading"] = allow_partial_loading
        captured["weights"] = weights

    monkeypatch.setattr(DecoderModelForCausalLM, "load_weights", fake_load_weights)
    return captured


def _load_separate_draft_checkpoint(
    model, weights: dict, *, load_format: str, target_config: ModelConfig
) -> object:
    """Load ``weights`` as the separate draft checkpoint of ``model``.

    ``load_format`` "auto" reads like `load_model_from_auto_load_format`;
    "gms" reads like the GMS writer. Returns the target weight mapper.
    """
    from tensorrt_llm._torch.models.checkpoints.gms import model_loading as gms_loading
    from tensorrt_llm._torch.models.checkpoints.hf.checkpoint_loader import HfCheckpointLoader
    from tensorrt_llm._torch.pyexecutor import model_loader

    checkpoint_loader = HfCheckpointLoader()
    checkpoint_loader.load_weights = lambda *args, **kwargs: weights
    target_weight_mapper = object()
    speculative_model = model.spec_config.speculative_model
    if load_format == "auto":
        model_loader._load_checkpoint_into_model(
            checkpoint_loader,
            speculative_model,
            model=model,
            is_draft_model=True,
            mapping=target_config.mapping,
            weight_mapper=checkpoint_loader.get_initialized_draft_weight_mapper(
                model, target_weight_mapper
            ),
            extra_load_weights_kwargs=None,
            metrics={},
        )
    else:
        gms_loading._load_gms_writer_draft_weights(
            model,
            checkpoint_loader,
            speculative_model=speculative_model,
            mapping=target_config.mapping,
            target_weight_mapper=target_weight_mapper,
            metrics={},
        )
    return target_weight_mapper


def test_mtp_head_module_names_covers_both_aliases():
    model = _make_one_engine_stub(
        MTPDecodingConfig(max_draft_len=3, speculative_model="/path/to/mtp")
    )
    assert set(model.mtp_head_module_names()) == {
        "model.layers.1",
        "draft_model.mtp_layers.0",
    }


def test_separate_mtp_target_load_skips_heads_without_partial_loading(monkeypatch):
    """The target load must never fall back to partial loading.

    ``allow_partial_loading=True`` suppresses ``process_weights_after_loading``
    on every quantized Linear/MoE it touches, which silently leaves the whole
    target model's quant scales uninitialized (garbage output). The MTP heads
    have to be excluded by module instead.
    """
    captured = _capture_parent_load_weights(monkeypatch)

    model = _make_one_engine_stub(
        MTPDecodingConfig(max_draft_len=3, speculative_model="/path/to/mtp")
    )
    model.load_weights(
        weights={
            "backbone.layers.0.norm.weight": torch.ones(4),
            "mtp.layers.0.enorm.weight": torch.ones(4),
        }
    )

    assert captured["allow_partial_loading"] is False
    assert set(captured["skip_modules"]) == {
        "draft_model",
        "model.layers.1",
        "draft_model.mtp_layers.0",
    }
    assert "mtp.layers.0.enorm.weight" not in captured["weights"]
    assert "backbone.layers.0.norm.weight" in captured["weights"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("load_format", ["gms", "auto"])
@pytest.mark.parametrize("pp_size,owns_layer", [(1, True), (2, True), (2, False)])
def test_qwen4_replacement_loads_mtp_and_hyper_connection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    load_format: str,
    pp_size: int,
    owns_layer: bool,
) -> None:
    from tensorrt_llm._torch.models import modeling_utils
    from tensorrt_llm._torch.models.checkpoints.hf.qwen4_exp_weight_mapper import (
        Qwen4ExpHfWeightMapper,
    )

    captured = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def capture_load(model, weights, mapper, **kwargs) -> None:
        captured.update(model=model, weights=weights, mapper=mapper, **kwargs)

    monkeypatch.setattr(modeling_utils, "_load_weights_impl_v2", capture_load)
    model = _make_one_engine_stub(
        MTPDecodingConfig(max_draft_len=1, speculative_model=str(tmp_path)), num_hidden_layers=2
    )
    target_config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["Qwen4ExpForCausalLM"],
            num_hidden_layers=2,
            num_nextn_predict_layers=1,
            linear_key_head_dim=4,
            linear_num_key_heads=1,
            linear_value_head_dim=4,
            linear_num_value_heads=1,
            tie_word_embeddings=False,
        ),
        spec_config=model.spec_config,
        mapping=Mapping(world_size=pp_size, rank=pp_size - 1, tp_size=1, pp_size=pp_size),
    )
    config = modeling_speculative._replacement_mtp_model_config(target_config)
    model.draft_config = config
    model.draft_model.model_config = config
    model.draft_model.config = config.pretrained_config
    model.draft_model.owns_lm_head = False
    layer = model.draft_model.mtp_layers[0]
    layer._weights_removed = not owns_layer
    with torch.device("cpu"):
        layer.attn_hyper_connection = nn.Module()
        hc = layer.attn_hyper_connection
        hc.input_mix_weight_down_block_inject = nn.Linear(4, 16, bias=False)
        hc.input_mix_injection_offset = 6
        hc.hc_count = 2
        layer.shared_head = nn.Module()
        layer.shared_head.hyper_connection_mixer = nn.Module()
        layer.shared_head.hyper_connection_mixer.input_mix_weight_down = nn.Linear(4, 6, bias=False)

    down = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    inject = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 100
    final_down = torch.full((6, 4), 7.0)
    weights = {
        "mtp.fc_embedding.weight": torch.ones(4, 4),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": down,
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": inject,
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": final_down,
    }

    _load_separate_draft_checkpoint(
        model, weights, load_format=load_format, target_config=target_config
    )

    assert isinstance(captured["mapper"], Qwen4ExpHfWeightMapper)
    assert captured["mapper"].config is config
    assert captured["mapper"].config.spec_config is model.spec_config
    assert captured["mapper"].model is model.draft_model
    assert captured["model"] is model.draft_model
    assert captured["allow_partial_loading"] is False
    mapped = captured["weights"]
    if owns_layer:
        assert mapped["mtp_layers.0.fc_embedding.weight"] is weights["mtp.fc_embedding.weight"]
        packed = mapped[
            "mtp_layers.0.attn_hyper_connection.input_mix_weight_down_block_inject.weight"
        ]
        torch.testing.assert_close(packed[:6], down)
        torch.testing.assert_close(packed[6:8], inject)
        torch.testing.assert_close(packed[8:], torch.zeros(8, 4))
        assert (
            mapped["mtp_layers.0.shared_head.hyper_connection_mixer.input_mix_weight_down.weight"]
            is final_down
        )
    else:
        assert mapped == {}


def test_embedded_mtp_target_load_is_unchanged(monkeypatch):
    captured = _capture_parent_load_weights(monkeypatch)

    model = _make_one_engine_stub(MTPDecodingConfig(max_draft_len=3))
    model.load_weights(weights={"mtp.layers.0.enorm.weight": torch.ones(4)})

    assert captured["skip_modules"] == ["draft_model"]
    assert captured["allow_partial_loading"] is False
    # Embedded heads still load from the target checkpoint.
    assert "mtp.layers.0.enorm.weight" in captured["weights"]


def test_target_load_keeps_heads_when_speculative_model_is_target(monkeypatch, tmp_path):
    captured = _capture_parent_load_weights(monkeypatch)

    target_dir = tmp_path / "target"
    target_dir.mkdir()
    spec_config = MTPDecodingConfig(max_draft_len=3, speculative_model=str(target_dir))
    resolve_mtp_checkpoint_source(spec_config, str(target_dir))

    model = _make_one_engine_stub(spec_config)
    model.load_weights(weights={"mtp.layers.0.enorm.weight": torch.ones(4)})

    assert captured["skip_modules"] == ["draft_model"]
    assert "mtp.layers.0.enorm.weight" in captured["weights"]


def test_nemotron_mapper_remaps_mtp_layers_keys():
    mapper = NemotronHHfWeightMapper()
    pretrained = SimpleNamespace(
        num_hidden_layers=52,
        mamba_head_dim=64,
        mamba_num_heads=8,
        n_groups=8,
        ssm_state_size=128,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    mapping = SimpleNamespace(enable_attention_dp=False, tp_size=1, tp_rank=0)
    model_config = SimpleNamespace(
        pretrained_config=pretrained, mapping=mapping, moe_backend="TRTLLM"
    )
    mapper._config = model_config
    mapper._model = SimpleNamespace(model_config=model_config, config=pretrained)
    mapper._tp_size = 1

    weights = {
        "mtp.layers.0.enorm.weight": torch.ones(4),
        "mtp.layers.1.norm.weight": torch.ones(4),
        "backbone.layers.0.norm.weight": torch.ones(4),
    }
    remapped = mapper.preprocess_weights(weights)
    assert "model.layers.52.layers.0.enorm.weight" in remapped
    assert "model.layers.52.layers.1.norm.weight" in remapped
    assert "model.layers.0.norm.weight" in remapped
    assert "mtp.layers.0.enorm.weight" not in remapped


def _nemotron_style_mtp_weights(*, include_shared_head: bool) -> dict:
    """Minimal remappable mtp.* tensors that satisfy the Nemotron required-suffix check."""
    weights = {
        "mtp.layers.0.enorm.weight": torch.ones(4),
        "mtp.layers.0.hnorm.weight": torch.ones(4),
        "mtp.layers.0.eh_proj.weight": torch.ones(4, 4),
        "mtp.layers.1.final_layernorm.weight": torch.ones(4),
    }
    if include_shared_head:
        weights["mtp.shared_head.norm.weight"] = torch.ones(4)
    return weights


class _PassthroughMtpMapper:
    """Nemotron-like remap: ``mtp.layers.{{i}}.*`` -> ``model.layers.{{N}}.layers.{{i}}.*``."""

    def __init__(self, num_hidden_layers: int):
        self._num_hidden_layers = num_hidden_layers

    def preprocess_weights(self, weights: dict) -> dict:
        out = {}
        for key, value in weights.items():
            if key.startswith("mtp.layers."):
                _, _, sublayer_idx, rest = key.split(".", 3)
                out[f"model.layers.{self._num_hidden_layers}.layers.{sublayer_idx}.{rest}"] = value
            elif key.startswith("mtp."):
                out[f"model.layers.{self._num_hidden_layers}.{key[len('mtp.') :]}"] = value
            else:
                out[key] = value
        return out


def test_separate_mtp_draft_load_skip_shared_head_scales(monkeypatch):
    """Draft load skips shared_head only when the remapped checkpoint omits it."""
    from tensorrt_llm._torch.models import modeling_utils

    captured = {}

    def fake_load_weights_impl_v2(
        model, weights, weight_mapper, skip_modules=(), allow_partial_loading=False, **kwargs
    ):
        captured["skip_modules"] = list(skip_modules)
        captured["allow_partial_loading"] = allow_partial_loading
        captured["weight_keys"] = set(weights)

    monkeypatch.setattr(modeling_utils, "_load_weights_impl_v2", fake_load_weights_impl_v2)

    spec_config = MTPDecodingConfig(max_draft_len=1, speculative_model="/path/to/mtp")
    model = _make_one_engine_stub(spec_config, num_hidden_layers=52)
    mapper = _PassthroughMtpMapper(num_hidden_layers=52)

    model.load_draft_weights(
        weights=_nemotron_style_mtp_weights(include_shared_head=False),
        weight_mapper=mapper,
    )
    assert captured["skip_modules"] == ["shared_head"]
    assert captured["allow_partial_loading"] is False
    assert not any("shared_head" in k for k in captured["weight_keys"])

    model.load_draft_weights(
        weights=_nemotron_style_mtp_weights(include_shared_head=True),
        weight_mapper=mapper,
    )
    assert captured["skip_modules"] == []
    assert "mtp_layers.0.shared_head.norm.weight" in captured["weight_keys"]


@pytest.mark.cpu_only
@pytest.mark.parametrize("draft_count", [0, 2])
def test_replacement_explicit_head_count_is_authoritative(tmp_path, draft_count):
    (tmp_path / "config.json").write_text(json.dumps({"num_nextn_predict_layers": draft_count}))
    config = PretrainedConfig(architectures=["TargetModel"], num_nextn_predict_layers=0)
    spec_config = MTPDecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))
    if draft_count == 0:
        with pytest.raises(ValueError, match="at least one head"):
            update_spec_config_from_model_config(
                spec_config, config, _EmbeddedOrHeadReplacementTarget
            )
    else:
        update_spec_config_from_model_config(spec_config, config, _EmbeddedOrHeadReplacementTarget)
        assert spec_config.num_nextn_predict_layers == draft_count
        assert spec_config.max_draft_len == draft_count


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "architecture,checkpoint_name,runtime_name",
    [
        (
            "NemotronHForCausalLM",
            "mtp.layers.1.mixer.q_proj",
            "model.layers.2.layers.1.mixer.q_proj",
        ),
        (
            "Qwen3NextForCausalLM",
            "mtp.layers.1.self_attn.q_proj",
            "model.layers.3.self_attn.q_proj",
        ),
        ("Qwen3NextForCausalLM", "mtp.fc", "model.layers.2.fc"),
    ],
)
def test_replacement_quantization_uses_architecture_name_mapping(
    tmp_path, architecture, checkpoint_name, runtime_name
):
    from tensorrt_llm._torch.models.checkpoints.auto_mapper import AutoCheckpointMapper

    (tmp_path / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {checkpoint_name: {"quant_algo": "FP8"}},
                    "exclude_modules": ["mtp.norm"],
                }
            }
        )
    )
    target = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=[architecture], num_hidden_layers=2, num_nextn_predict_layers=1
        ),
        spec_config=SimpleNamespace(speculative_model=tmp_path),
        quant_config=QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8),
    )
    draft = modeling_speculative._replacement_mtp_model_config(target)
    mapper = AutoCheckpointMapper.get("HF", architecture)
    assert list(draft.quant_config_dict) == [runtime_name]
    assert mapper.map_mtp_module_name(checkpoint_name + ".weight", 2) == runtime_name + ".weight"
    assert draft.quant_config.exclude_modules == [mapper.map_mtp_module_name("mtp.norm", 2)]
    assert draft.quant_config_dict[runtime_name].kv_cache_quant_algo == QuantAlgo.FP8
    assert target.quant_config_dict is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("owns_head", [False, True])
def test_replacement_post_init_isolates_quantization_across_module_aliases(monkeypatch, owns_head):
    from torch import nn

    from tensorrt_llm._torch.modules.linear import Linear
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

    monkeypatch.setattr("tensorrt_llm._torch.modules.linear.get_sm_version", lambda: 100)

    def linear():
        return Linear(
            16,
            16,
            bias=False,
            dtype=torch.bfloat16,
            quant_config=QuantConfig(),
            skip_create_weights_in_init=True,
        )

    def mtp_layer(config, layer_idx, aux):
        layer = nn.Module()
        layer.proj = linear()
        layer.unquantized_proj = linear()
        assert config.spec_config.max_draft_len == 3
        return layer

    monkeypatch.setattr("tensorrt_llm._torch.models.modeling_qwen3_next.Qwen3NextMTP", mtp_layer)
    spec_config = SimpleNamespace(
        uses_replacement_heads=True,
        max_draft_len=3,
        spec_dec_mode=SpeculativeDecodingMode.MTP_EAGLE_ONE_MODEL,
    )
    pretrained = PretrainedConfig(
        model_type="qwen3_next",
        num_hidden_layers=1,
        num_nextn_predict_layers=1,
        hidden_size=16,
        vocab_size=16,
        torch_dtype=torch.bfloat16,
        tie_word_embeddings=False,
    )
    pretrained.model_type = "qwen3_next"
    target_config = ModelConfig(
        pretrained_config=pretrained,
        spec_config=spec_config,
        quant_config=QuantConfig(exclude_modules=["model.layers.1*", "draft_model*"]),
        quant_config_dict={"model.layers.0": QuantConfig(quant_algo=QuantAlgo.FP8)},
    )
    draft_entries = {"model.layers.1.proj": QuantConfig(quant_algo=QuantAlgo.FP8)}
    if owns_head:
        draft_entries["lm_head"] = QuantConfig(quant_algo=QuantAlgo.FP8)
    draft_config = ModelConfig(
        pretrained_config=pretrained,
        spec_config=spec_config,
        quant_config_dict=draft_entries,
        quant_config=QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION),
        skip_create_weights_in_init=True,
    )
    with torch.device("cpu"):
        target = nn.Module()
        target.layers = nn.ModuleList([linear()])
        target.embed_tokens = nn.Embedding(16, 16)
        target.aux_stream_dict = {}
        head = linear()
        draft = modeling_speculative.MTPForCausalLM(draft_config, 1, head, target)
        model = object.__new__(modeling_speculative.SpecDecOneEngineForCausalLM)
        nn.Module.__init__(model)
        model.model_config = target_config
        model.model = target
        model.lm_head = head
        model.spec_config = spec_config
        model.draft_model = draft
        target.layers.extend(draft.mtp_layers)
        model.__post_init__()

    assert target.layers[1] is draft.mtp_layers[0]
    assert target.layers[0].quant_config.quant_algo == QuantAlgo.FP8
    assert draft.mtp_layers[0].proj.quant_config.quant_algo == QuantAlgo.FP8
    assert draft.mtp_layers[0].proj.weight.dtype == torch.float8_e4m3fn
    assert draft.mtp_layers[0].unquantized_proj.weight.dtype == torch.bfloat16
    assert head.quant_config.quant_algo is None
    assert head.weight.dtype == torch.bfloat16
    assert draft.embed_tokens is target.embed_tokens
    assert (draft.lm_head is head) == (not owns_head)
    if owns_head:
        assert draft.lm_head.weight.dtype == torch.float8_e4m3fn
    assert draft.model_config.spec_config is spec_config
    assert target_config.quant_config_dict.keys() == {"model.layers.0"}


@pytest.mark.cpu_only
@pytest.mark.parametrize("load_format", ["gms", "auto"])
def test_replacement_loader_initializes_independent_architecture_mapper(monkeypatch, load_format):
    from tensorrt_llm._torch.models import modeling_utils

    captured = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def capture_load(model, weights, mapper, **kwargs):
        captured.update(model=model, weights=weights, mapper=mapper, **kwargs)

    monkeypatch.setattr(modeling_utils, "_load_weights_impl_v2", capture_load)
    config = ModelConfig(
        pretrained_config=PretrainedConfig(
            architectures=["NemotronHForCausalLM"],
            num_hidden_layers=52,
            mamba_head_dim=64,
            mamba_num_heads=8,
            n_groups=8,
            ssm_state_size=128,
            num_key_value_heads=2,
            tie_word_embeddings=False,
        )
    )
    model = _make_one_engine_stub(MTPDecodingConfig(max_draft_len=1, speculative_model="/draft"))
    model.draft_config = config
    model.draft_model.model_config = config
    model.draft_model.config = config.pretrained_config
    model.draft_model.owns_lm_head = False

    # A replacement head uses the target architecture, so this config also
    # serves as the target config.
    target_weight_mapper = _load_separate_draft_checkpoint(
        model,
        _nemotron_style_mtp_weights(include_shared_head=False),
        load_format=load_format,
        target_config=config,
    )

    assert isinstance(captured["mapper"], NemotronHHfWeightMapper)
    assert captured["mapper"].config is config
    assert captured["mapper"].model is model.draft_model
    assert captured["mapper"] is not target_weight_mapper
    assert captured["model"] is model.draft_model
    assert "mtp_layers.0.layers.0.enorm.weight" in captured["weights"]
    assert captured["allow_partial_loading"] is False
