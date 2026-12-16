# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Beam checkpoint routing, configuration loading and sampler row selection."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.beam import routing
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (
    layout,
    weights,
)
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.layout import (
    check_drafter_config,
)
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.weights import (
    read_kv_cache_scales,
)
from tensorrt_llm.quantization.mode import QuantAlgo

__extra_import_path__ = [".."]
from _routing_support import route as _route  # noqa: E402

pytestmark = pytest.mark.cpu_only


#: Generated checkpoint directories (config files only) the routing tests point at.
_FILES = {}


def test_beam_config_equality_includes_model_fields():
    from tensorrt_llm._torch.configs.beam import BeamConfig

    assert BeamConfig() == BeamConfig()
    assert BeamConfig() != BeamConfig(hidden_size=1024)


@pytest.mark.parametrize(
    "sliding", [None, {"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0}]
)
def test_save_pretrained_preserves_beam_rope(tmp_path, sliding):
    from tensorrt_llm._torch.configs.beam import BeamConfig

    config = (
        BeamConfig()
        if sliding is None
        else BeamConfig(rope_parameters={"sliding_attention": sliding, "full_attention": None})
    )
    config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["rope_parameters"]["full_attention"] is None
    assert BeamConfig.from_pretrained(tmp_path).rope_parameters == config.rope_parameters


@pytest.mark.parametrize("kv_heads", [0, -8, 5])
def test_beam_requires_positive_kv_heads_dividing_attention_heads(kv_heads):
    from tensorrt_llm._torch.configs.beam import BeamConfig

    with pytest.raises(ValueError, match="must be divisible by a positive num_key_value_heads"):
        BeamConfig(num_key_value_heads=kv_heads)


def test_default_config_matches_supported_layout():
    from tensorrt_llm._torch.configs.beam import BeamConfig
    from tensorrt_llm._torch.modeling_v2.models.beam._constants import SUPPORTED_CONFIG

    config = BeamConfig()
    assert {key: getattr(config, key) for key in SUPPORTED_CONFIG} == SUPPORTED_CONFIG


def checkpoint_config() -> dict:
    """The supported checkpoint's config.json, as the target's layout states it."""
    from tensorrt_llm._torch.modeling_v2.models.beam._tp4.layout_bf16 import (  # noqa: E501
        SUPPORTED_CONFIG,
    )

    full = {5, 11, 17, 23, 29, 35, 41, 47, 51}
    config = dict(SUPPORTED_CONFIG, architectures=["BeamForCausalLM"])
    config["layer_types"] = [
        "full_attention" if i in full else "sliding_attention" for i in range(52)
    ]
    config["mlp_layer_types"] = ["dense"] * 3 + ["sparse"] * 49
    config["rope_parameters"] = {
        "full_attention": None,
        "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    }
    return config


def quant_config() -> dict:
    """A ModelOpt NVFP4 recipe excluding every higher-precision Linear module."""
    patterns = ["lm_head", "model.embed_tokens", "model.layers.0*", "model.layers.1.*"]
    patterns.append("model.layers.2.*")
    for layer in range(3, 52):
        patterns += [f"model.layers.{layer}.mlp.gate", f"model.layers.{layer}.self_attn*"]
    return {
        "quantization": {
            "quant_algo": "NVFP4",
            "kv_cache_quant_algo": None,
            "group_size": 16,
            "exclude_modules": patterns,
        }
    }


def drafter_config(**dflash_overrides) -> dict:
    """The final DFlash 2 drafter's config.json fields the target's contract reads."""
    dflash = dict(
        target_layer_ids=[4, 16, 28, 40, 46],
        use_swa=True,
        swa_window_size=512,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        final_logit_softcapping=30,
    )
    dflash.update(dflash_overrides)
    return dict(
        hidden_size=5120,
        vocab_size=151936,
        draft_vocab_size=151936,
        num_hidden_layers=5,
        is_causal=False,
        dflash_config=dflash,
    )


def write_checkpoint(directory, config=None, quant=None) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(checkpoint_config() if config is None else config)
    )
    if quant is not False:
        (directory / "hf_quant_config.json").write_text(
            json.dumps(quant_config() if quant is None else quant)
        )
    return str(directory)


@pytest.fixture(autouse=True, scope="module")
def _checkpoint_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("beam_checkpoint")
    _FILES["target"] = write_checkpoint(root / "target")
    (root / "drafter").mkdir()
    (root / "drafter" / "config.json").write_text(json.dumps(drafter_config()))
    _FILES["drafter"] = str(root / "drafter")
    yield
    _FILES.clear()


def _beam_config(**overrides):
    fields = dict(
        architectures=["BeamForCausalLM"],
        num_hidden_layers=52,
        hidden_size=5120,
        num_experts=256,
        quantization_config={"quant_algo": "NVFP4"},
        name_or_path=_FILES["target"],
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _mapping(**overrides):
    fields = dict(
        world_size=4, tp_size=4, pp_size=1, moe_tp_size=4, moe_ep_size=1, enable_attention_dp=False
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "fp8,dflash,tokens",
    [(False, False, 8192), (False, True, 1), (True, False, 1), (True, True, 8192)],
)
def test_supported_routes(tmp_path, monkeypatch, fp8, dflash, tokens):
    if fp8:
        monkeypatch.setenv(
            "TRTLLM_MODELING_V2_KV_CACHE_SCALES", _scale_table(tmp_path / "scales.json")
        )
    config, spec = _beam_config(), _dflash() if dflash else None
    check = Mock(wraps=routing.checkpoint_refusal)
    monkeypatch.setattr(routing, "checkpoint_refusal", check)
    args = SimpleNamespace(max_num_tokens=tokens, disable_overlap_scheduler=True)
    target = _route(
        config, _mapping(), (10, 3), spec, QuantAlgo.FP8 if fp8 else None, llm_args=args
    )
    assert target.__name__ == "ModelingV2BeamFullModelNvfp4Sm103Tp4"
    expected = read_kv_cache_scales(str(tmp_path / "scales.json")) if fp8 else None
    check.assert_called_once_with(config, spec, scales=expected)


def test_unsupported_deployments():
    declined = [
        (_beam_config(), _mapping(), (10, 0), None, None),
        (_beam_config(num_hidden_layers=6), _mapping(), (10, 3), None, None),
        (_beam_config(quantization_config=None), _mapping(), (10, 3), None, None),
        (_beam_config(), _mapping(tp_size=2, pp_size=2, moe_tp_size=2), (10, 3), None, None),
        (_beam_config(), _mapping(moe_tp_size=1, moe_ep_size=4), (10, 3), None, None),
        (_beam_config(), _mapping(enable_attention_dp=True), (10, 3), None, None),
        (_beam_config(), _mapping(), (10, 3), object(), None),
        (_beam_config(), _mapping(), (10, 3), None, QuantAlgo.NVFP4),
        (_beam_config(), _mapping(), (10, 3), None, "NVFP4"),
        (_beam_config(), _mapping(), (10, 3), None, "INT8"),
    ]
    for args in declined:
        with pytest.raises(NoTarget, match="KV cache|compute capability"):
            _route(*args)


def _resolver_config(checkpoint_kv: str | None = None, **overrides) -> SimpleNamespace:
    return SimpleNamespace(
        mm_encoder_only=False,
        moe_load_balancer=None,
        moe_tactic=None,
        modeling_v2_target=None,
        extra_attrs={},
        pretrained_config=_beam_config(**overrides),
        mapping=_mapping(),
        spec_config=None,
        quant_config=SimpleNamespace(kv_cache_quant_algo=checkpoint_kv),
    )


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize(
    "checkpoint_kv,runtime_kv,supported",
    [
        (None, "auto", True),
        (None, "fp8", True),
        (None, "nvfp4", False),
        ("FP8", "auto", True),
        (None, "fp8_ds_mla", False),
    ],
)
def test_engine_resolver_honors_effective_kv_format(
    monkeypatch, tmp_path, mode, checkpoint_kv, runtime_kv, supported
):
    """The engine's complete routing call accepts BF16 and FP8 KV and refuses other formats."""
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs

    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 3))
    config = _resolver_config(checkpoint_kv)
    fp8 = checkpoint_kv == "FP8" or runtime_kv == "fp8"
    if fp8:
        monkeypatch.setenv(weights.KV_CACHE_SCALES_ENV, _scale_table(tmp_path / "scales.json"))
    args = TorchLlmArgs(
        model=_FILES["target"],
        modeling_v2="require",
        cuda_graph_config=None,
        disable_overlap_scheduler=True,
        max_num_tokens=8192,
        kv_cache_config=KvCacheConfig(dtype=runtime_kv, tokens_per_block=32),
    )
    if mode == "auto":
        args = args.model_copy(update={"modeling_v2": mode})
    if supported:
        target = _router_index.modeling_v2_resolve(config, args)
        assert target.__name__ == "ModelingV2BeamFullModelNvfp4Sm103Tp4"
        table = config.extra_attrs["beam_kv_cache_scales"]
        if fp8:
            assert table["target"] == (1.0,) * 52
        else:
            assert table is None
    else:
        with pytest.raises(NoTarget if mode == "auto" else ValueError, match="KV cache"):
            _router_index.modeling_v2_resolve(config, args)


@pytest.mark.parametrize(
    "fp8,has_draft,table,reason",
    [
        (True, False, None, "needs the FP8"),
        (True, True, {"target": (1.0,) * 52}, "no 'draft' section"),
        (False, False, {"target": (1.0,) * 52}, "KV cache is BF16"),
    ],
)
def test_route_rejects_scale_selection_before_checkpoint_reads(
    monkeypatch, fp8, has_draft, table, reason
):
    monkeypatch.setattr(routing, "checkpoint_refusal", lambda *a, **kw: pytest.fail("late refusal"))
    monkeypatch.setattr(weights, "resolve_kv_cache_scales", lambda path: table)
    args = SimpleNamespace()
    with pytest.raises(NoTarget, match=reason):
        _route(
            _beam_config(),
            _mapping(),
            (10, 3),
            _dflash() if has_draft else None,
            QuantAlgo.FP8 if fp8 else None,
            llm_args=args,
        )


@pytest.mark.parametrize(("section", "count", "expected"), [("target", 51, 52), ("draft", 4, 5)])
def test_route_checks_scale_counts_against_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: str, count: int, expected: int
) -> None:
    # Read both configs without enumerating the target's expert tensors.
    monkeypatch.setattr(layout, "check_checkpoint", layout.read_config)
    section_map = {"layers": count, "scales": {str(i): 1.0 for i in range(count)}}
    path = _scale_table(tmp_path / "scales.json", **{section: section_map})
    args = SimpleNamespace(beam_kv_cache_scale_file=path)
    with pytest.raises(NoTarget, match=rf"{section}.*{expected}.*got {count}"):
        _route(_beam_config(), _mapping(), (10, 3), _dflash(), QuantAlgo.FP8, llm_args=args)


def test_fp8_drafter_window_is_refused_during_routing(tmp_path):
    config = drafter_config()
    config["is_causal"] = True
    (tmp_path / "config.json").write_text(json.dumps(config))
    spec = _dflash(speculative_model=str(tmp_path))
    args = SimpleNamespace(beam_kv_cache_scale_file=_scale_table(tmp_path / "scales.json"))
    with pytest.raises(NoTarget, match="draft layer 0 is not a non-causal windowed layer"):
        _route(_beam_config(), _mapping(), (10, 3), spec, QuantAlgo.FP8, llm_args=args)


@pytest.mark.parametrize("max_num_tokens", [0, -1, 8193])
def test_route_refuses_an_unsupported_token_budget_before_reading_the_checkpoint(
    monkeypatch, max_num_tokens
):
    monkeypatch.setattr(routing, "checkpoint_refusal", lambda *a, **kw: pytest.fail("late refusal"))
    args = SimpleNamespace(disable_overlap_scheduler=True, max_num_tokens=max_num_tokens)
    reason = rf"max_num_tokens {max_num_tokens} is outside \[1, 8192\]"
    with pytest.raises(NoTarget, match=reason):
        _route(_beam_config(), _mapping(), (10, 3), _dflash(), None, llm_args=args)
    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 3))
    config = _resolver_config()
    args = SimpleNamespace(
        modeling_v2="require",
        checkpoint_format="HF",
        kv_cache_config=SimpleNamespace(dtype="fp8"),
        max_num_tokens=max_num_tokens,
    )
    with pytest.raises(ValueError, match=reason):
        _router_index.modeling_v2_resolve(config, args)


def test_load_pretrained_config_preserves_beam_rope(tmp_path):
    from tensorrt_llm._torch.configs.beam import BeamConfig
    from tensorrt_llm._torch.pyexecutor.config_utils import load_pretrained_config

    rope = {
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
        "full_attention": None,
    }
    config = {
        "model_type": "beam",
        "num_hidden_layers": 6,
        "torch_dtype": "bfloat16",
        "rope_parameters": rope,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = load_pretrained_config(str(tmp_path))
    assert isinstance(loaded, BeamConfig)
    assert loaded.name_or_path == str(tmp_path)
    assert loaded.torch_dtype == torch.bfloat16
    assert loaded.rope_parameters == rope


def _dflash(**overrides):
    from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig

    fields = dict(max_draft_len=7, attention_backend="TRTLLM", speculative_model=_FILES["drafter"])
    fields.update(overrides)
    return DFlashDecodingConfig(**fields)


def _mtp():
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    return MTPDecodingConfig(max_draft_len=3)


@pytest.mark.parametrize(
    "spec,args,reason",
    [
        (lambda: _dflash(attention_backend="VANILLA"), None, "only the TRTLLM backend reads"),
        (lambda: _dflash(attention_backend="FA4"), None, "only the TRTLLM backend reads"),
        (lambda: _dflash(max_draft_len=15), None, "max_draft_len 15, not 7"),
        (lambda: _dflash(max_draft_len=3), None, "max_draft_len 3, not 7"),
        (lambda: _dflash(draft_len_schedule={1: 7, 4: 3}), None, "draft_len_schedule"),
        (lambda: _dflash(use_rejection_sampling=True), None, "rejection sampling"),
        (lambda: _dflash(speculative_model=None), None, "drafter checkpoint"),
        (
            lambda: _dflash(),
            SimpleNamespace(disable_overlap_scheduler=False),
            "overlap scheduler",
        ),
        (lambda: _mtp(), None, "is not DFlash"),
    ],
    ids=["vanilla", "fa4", "k15", "k3", "schedule", "rejection", "no-drafter", "overlap", "mtp"],
)
def test_route_refuses_other_speculation_clearly(spec, args, reason):
    with pytest.raises(NoTarget, match=reason):
        _route(_beam_config(), _mapping(), (10, 3), spec(), None, llm_args=args)


_TARGET_CONFIG = {"hidden_size": 5120, "vocab_size": 151936}


def test_drafter_contract_accepts_the_dflash2_drafter():
    check_drafter_config(drafter_config(), _TARGET_CONFIG, [4, 16, 28, 40, 46])


@pytest.mark.parametrize(
    "config,layers,reason",
    [
        (drafter_config(), [3, 15, 27, 39, 45], "target_layer_ids"),
        (drafter_config(target_layer_ids=[4, 16, 28, 40, 52]), [4, 16, 28, 40, 52], "0..51"),
        (drafter_config(target_layer_ids=[16, 4]), [16, 4], "ascending"),
        (drafter_config(final_logit_softcapping=None), [4, 16, 28, 40, 46], "softcapping"),
        (drafter_config(selector_rank=0), [4, 16, 28, 40, 46], "selector_rank"),
    ],
    ids=["shifted", "out-of-range", "unordered", "no-softcap", "no-selector"],
)
def test_drafter_contract_refuses_a_mismatch(config, layers, reason):
    with pytest.raises(ValueError, match=reason):
        check_drafter_config(config, _TARGET_CONFIG, layers)


@pytest.mark.parametrize("cap", [0, -1, "30", True, float("inf"), float("nan")])
def test_beam_drafter_requires_a_finite_positive_softcap(cap):
    with pytest.raises(ValueError, match="final_logit_softcapping"):
        check_drafter_config(
            drafter_config(final_logit_softcapping=cap), _TARGET_CONFIG, [4, 16, 28, 40, 46]
        )


def test_drafter_contract_refuses_another_vocabulary_or_width():
    with pytest.raises(ValueError, match="draft_vocab_size 32000"):
        check_drafter_config(
            {**drafter_config(), "draft_vocab_size": 32000}, _TARGET_CONFIG, [4, 16, 28, 40, 46]
        )
    with pytest.raises(ValueError, match="hidden_size 4096"):
        check_drafter_config(
            {**drafter_config(), "hidden_size": 4096}, _TARGET_CONFIG, [4, 16, 28, 40, 46]
        )


def _refused_checkpoints() -> list:
    """(id, config.json, hf_quant_config.json or False for none) the target cannot compute."""
    out = []
    for field, value in (
        ("head_dim", 64),
        ("sliding_window", 1024),
        ("num_key_value_heads", 4),
        ("rms_norm_eps", 1e-5),
        ("final_logit_softcapping", None),
        ("vocab_size", 152064),
        ("intermediate_size", 16384),
    ):
        out.append((field, {**checkpoint_config(), field: value}, None))
    config = checkpoint_config()
    config["layer_types"] = config["layer_types"][:51]
    out.append(("layer_types", config, None))
    config = checkpoint_config()
    config["rope_parameters"] = {"sliding_attention": {"rope_type": "yarn", "rope_theta": 1e6}}
    out.append(("rope", config, None))
    recipe = quant_config()
    recipe["quantization"]["group_size"] = 32
    out.append(("group_size", checkpoint_config(), recipe))
    recipe = quant_config()
    recipe["quantization"]["kv_cache_quant_algo"] = "FP8"
    out.append(("recipe_kv", checkpoint_config(), recipe))
    recipe = quant_config()
    recipe["quantization"]["exclude_modules"].remove("lm_head")
    out.append(("head_quantized", checkpoint_config(), recipe))
    out.append(("no_recipe", checkpoint_config(), False))
    return out


_REFUSED = _refused_checkpoints()


@pytest.mark.parametrize(
    "config,quant", [(c, q) for _, c, q in _REFUSED], ids=[i for i, _, _ in _REFUSED]
)
def test_selection_and_construction_refuse_the_same_checkpoint(tmp_path, config, quant):
    """Fields the route's quick checks do not read still decide selection, exactly as they
    decide construction: auto falls back (NoTarget), require fails with the same reason, and
    the target's own configuration step raises it too."""
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (  # noqa: E501
        modeling,
    )

    directory = write_checkpoint(tmp_path / "ckpt", config=config, quant=quant)
    with pytest.raises(ValueError) as built:
        modeling._checkpoint_config(SimpleNamespace(name_or_path=directory))
    reason = str(built.value)
    with pytest.raises(NoTarget) as declined:
        _route(_beam_config(name_or_path=directory), _mapping(), (10, 3), None, None)
    assert reason in str(declined.value)


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_resolver_reports_the_checkpoint_refusal(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 3))
    directory = write_checkpoint(tmp_path / "ckpt", config={**checkpoint_config(), "head_dim": 64})
    config = _resolver_config(name_or_path=directory)
    args = SimpleNamespace(
        modeling_v2=mode,
        checkpoint_format="HF",
        kv_cache_config=SimpleNamespace(dtype="auto"),
    )
    with pytest.raises(NoTarget if mode == "auto" else ValueError, match="unsupported head_dim=64"):
        _router_index.modeling_v2_resolve(config, args)


@pytest.mark.parametrize(
    "drafter,reason",
    [
        ({**drafter_config(), "hidden_size": 4096}, "hidden_size 4096"),
        (drafter_config(selector_top_k=0), "selector_top_k"),
        (drafter_config(final_logit_softcapping=None), "softcapping"),
        (None, "not a readable JSON file"),
    ],
    ids=["width", "selector", "softcap", "no-config"],
)
def test_selection_refuses_a_drafter_the_target_would_refuse(tmp_path, drafter, reason):
    directory = tmp_path / "drafter"
    directory.mkdir()
    if drafter is not None:
        (directory / "config.json").write_text(json.dumps(drafter))
    with pytest.raises(NoTarget, match=reason):
        _route(_beam_config(), _mapping(), (10, 3), _dflash(speculative_model=str(directory)), None)


def test_target_reads_the_supported_checkpoint_config():
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (  # noqa: E501
        modeling,
    )

    directory, config = modeling._checkpoint_config(SimpleNamespace(name_or_path=_FILES["target"]))
    assert directory == _FILES["target"] and config == checkpoint_config()


def _scale_table(path, target=None, draft=None, **extra):
    table = {
        "target": {"layers": 52, "scales": {str(i): 1.0 for i in range(52)}}
        if target is None
        else target,
        **({} if draft is False else {"draft": draft or _DRAFT_SECTION}),
        **extra,
    }
    path.write_text(json.dumps(table))
    return str(path)


_DRAFT_SECTION = {"layers": 5, "scales": {"0": 2.0, "1": 2.0, "2": 2.0, "3": 8.0, "4": 4.0}}


def test_read_kv_cache_scales_returns_validated_per_layer_scales(tmp_path):
    import hashlib

    path = _scale_table(tmp_path / "scales.json", format="note")
    table = read_kv_cache_scales(path)
    assert table["target"] == (1.0,) * 52
    uniform = _scale_table(tmp_path / "uniform.json", target={"layers": 52, "scale": 0.5})
    assert read_kv_cache_scales(uniform)["target"] == (0.5,) * 52
    assert table["draft"] == (2.0, 2.0, 2.0, 8.0, 4.0)
    assert table["sha256"] == hashlib.sha256((tmp_path / "scales.json").read_bytes()).hexdigest()
    assert read_kv_cache_scales(_scale_table(tmp_path / "t.json", draft=False))["draft"] is None


@pytest.mark.parametrize(
    "target,draft,reason",
    [
        ({"layers": 52, "scales": {str(i): 1.0 for i in range(51)}}, None, "0..51"),
        ({"layers": 52, "scales": {str(i): 1.0 for i in range(1, 53)}}, None, "0..51"),
        (None, {"layers": 5, "scales": {"0": 2.0, "1": 2.0, "2": 0.0, "3": 8.0, "4": 4.0}}, "> 0"),
        (None, {"layers": 5, "scales": {"0": 2, "1": -2, "2": 2, "3": 8, "4": 4}}, "> 0"),
        (None, {"layers": 5, "scales": {"0": True, "1": 2, "2": 2, "3": 8, "4": 4}}, "> 0"),
        (None, {"layers": 5, "scales": {"0": "2", "1": 2, "2": 2, "3": 8, "4": 4}}, "> 0"),
        (None, {"scales": {"0": 2.0}}, "'layers'"),
        ({}, None, "no 'target'"),
        ({"layers": 52, "scale": 1.0, "scales": {}}, None, "cannot specify both"),
        ({"layers": 51, "scale": 1.0}, None, "52 layers"),
        ({"layers": 52, "scale": 1e-40}, None, "unusable in FP32"),
        (None, {"layers": 5, "scale": 1.0}, "only 'target'"),
    ],
    ids=[
        "missing",
        "shifted",
        "zero",
        "negative",
        "bool",
        "string",
        "no-layers",
        "no-target",
        "ambiguous",
        "wrong-count",
        "uniform-underflow",
        "uniform-draft",
    ],
)
def test_read_kv_cache_scales_refuses_unusable_tables(tmp_path, target, draft, reason):
    path = tmp_path / "scales.json"
    if target == {}:
        path.write_text(json.dumps({"draft": _DRAFT_SECTION}))
    else:
        _scale_table(path, target=target, draft=draft)
    with pytest.raises(ValueError, match=reason):
        read_kv_cache_scales(str(path))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_read_nonfinite_scale(tmp_path, bad):
    path = _scale_table(tmp_path / "scales.json", target={"layers": 1, "scales": {"0": bad}})
    with pytest.raises(ValueError, match="> 0"):
        read_kv_cache_scales(path)


# Finite positive Python floats whose FP32 scale or reciprocal is zero, subnormal or infinite:
# 1e-300 -> s = 0; 1e300 -> s = inf, 1/s = 0; 1e-40 -> subnormal s, 1/s = inf.
_UNUSABLE_FP32_SCALES = [1e-300, 1e300, 1e-40]


@pytest.mark.parametrize("bad", _UNUSABLE_FP32_SCALES)
@pytest.mark.parametrize("section", ["target", "draft"])
def test_read_kv_cache_scales_refuses_scales_unusable_in_fp32(tmp_path, section, bad):
    target = {"layers": 52, "scales": {str(i): 1.0 for i in range(52)}}
    draft = json.loads(json.dumps(_DRAFT_SECTION))
    (target if section == "target" else draft)["scales"]["3"] = bad
    path = _scale_table(tmp_path / "scales.json", target=target, draft=draft)
    with pytest.raises(ValueError, match=f"{section}: layer 3 scale .* unusable in FP32"):
        read_kv_cache_scales(path)


def test_fp8_kv_scale_pairs_are_the_ops_fp32_factors():
    import torch

    from tensorrt_llm._torch.modeling_v2.models.beam._attention import fp8_kv_scale_pairs

    approved = [1.0, 2.0, 2.0, 2.0, 8.0, 4.0, 0.5, 1.5]
    s, inv = fp8_kv_scale_pairs(approved, "scales")
    assert s.dtype == inv.dtype == torch.float32
    assert s.tolist() == approved
    assert inv.tolist() == [1.0, 0.5, 0.5, 0.5, 0.125, 0.25, 2.0, float(torch.tensor(1 / 1.5))]
    for bad in _UNUSABLE_FP32_SCALES + [0.0, -1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match=r"scales: layer 1 scale .* unusable in FP32"):
            fp8_kv_scale_pairs([1.0, bad, 2.0], "scales")


def test_target_kv_cache_fp8_refuses_scales_unusable_in_fp32():
    import torch

    from tensorrt_llm._torch.modeling_v2.models.beam._tp4.component_bf16 import (  # noqa: E501
        BeamCheckpointLayoutBf16Sm103Tp4,
    )

    def component():
        layout = BeamCheckpointLayoutBf16Sm103Tp4.__new__(BeamCheckpointLayoutBf16Sm103Tp4)
        layout.__dict__.update(schedule=SimpleNamespace(num_layers=3), device=torch.device("cpu"))
        layout._init_kv_cache_mode()
        return layout

    for bad in _UNUSABLE_FP32_SCALES:
        layout = component()
        with pytest.raises(ValueError, match="target KV-cache scales: layer 2 .* unusable in FP32"):
            layout.set_kv_cache_fp8([1.0, 2.0, bad])
        assert layout.kv_cache_scales is None and layout.kv_scale_args(0) is None
    layout = component()
    layout.set_kv_cache_fp8([1.0, 2.0, 8.0])
    orig_quant, quant_orig = layout.kv_scale_args(2)
    assert quant_orig.tolist() == [8.0] and orig_quant.tolist() == [0.125]


def test_target_kv_cache_mode():
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.modeling import (
        kv_cache_quant_algo,
    )

    def config(algo):
        return SimpleNamespace(quant_config=SimpleNamespace(kv_cache_quant_algo=algo))

    assert kv_cache_quant_algo(config(None)) is None
    assert kv_cache_quant_algo(config(QuantAlgo.FP8)) == QuantAlgo.FP8
    assert kv_cache_quant_algo(config("FP8")) == QuantAlgo.FP8
    with pytest.raises(ValueError, match="BF16 or FP8"):
        kv_cache_quant_algo(config(QuantAlgo.NVFP4))


@pytest.mark.parametrize(
    "spans,expected",
    [
        ([(0, 40)], [39]),
        ([(0, 40), (64, 20), (100, 1), (7, 1)], [39, 59, 60, 61]),
        ([(5, 1), (9, 1), (2, 1)], [0, 1, 2]),
    ],
)
def test_default_rows_are_each_requests_last_row(spans, expected):
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.model import (  # noqa: E501
        BeamFullModelNvfp4Sm103Tp4,
    )

    select = BeamFullModelNvfp4Sm103Tp4._select_rows
    assert select(None, None, spans) == expected
    assert select(None, "all", spans) == list(range(sum(n for _, n in spans)))
