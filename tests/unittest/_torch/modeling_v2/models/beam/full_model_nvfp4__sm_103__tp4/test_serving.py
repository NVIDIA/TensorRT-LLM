# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Beam checkpoint routing, configuration loading and sampler row selection."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.beam import routing
from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import weights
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
    from tensorrt_llm._torch.modeling_v2.models.beam._tp4.layout_bf16 import (
        SUPPORTED_CONFIG,  # noqa: E501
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


@pytest.fixture(autouse=True)
def _no_inherited_scale_table(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(weights.KV_CACHE_SCALES_ENV, raising=False)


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
            weights.KV_CACHE_SCALES_ENV,
            _scale_table(tmp_path / "scales.json"),
        )
    config, spec = _beam_config(), _dflash() if dflash else None
    check = Mock(wraps=routing.checkpoint_refusal)
    monkeypatch.setattr(routing, "checkpoint_refusal", check)
    graphs = fp8 and dflash
    args = SimpleNamespace(
        max_num_tokens=tokens,
        disable_overlap_scheduler=not graphs,
        cuda_graph_config=object() if graphs else None,
    )
    target = _route(
        config, _mapping(), (10, 3), spec, QuantAlgo.FP8 if fp8 else None, llm_args=args
    )
    assert target.__name__ == "ModelingV2BeamFullModelNvfp4Sm103Tp4"
    check.assert_called_once_with(config, spec)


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
    monkeypatch, mode, checkpoint_kv, runtime_kv, supported
):
    """The engine's complete routing call accepts BF16 and FP8 KV and refuses other formats."""
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs

    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 3))
    config = _resolver_config(checkpoint_kv)
    fp8 = checkpoint_kv == "FP8" or runtime_kv == "fp8"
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
        (True, True, {"draft": (1.0,) * 5}, "no 'target' section"),
        (False, False, {"target": (1.0,) * 52}, "KV cache is BF16"),
    ],
)
def test_route_rejects_scale_selection_before_checkpoint_reads(
    monkeypatch, fp8, has_draft, table, reason
):
    monkeypatch.setattr(routing, "checkpoint_refusal", lambda *a, **kw: pytest.fail("late refusal"))
    monkeypatch.setattr(weights, "resolve_kv_cache_scales", lambda **kwargs: table)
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


@pytest.mark.parametrize(
    "target,reason",
    [
        ({"layers": 51, "scales": {str(i): 1.0 for i in range(51)}}, "target.*52.*got 51"),
        ({"layers": 52, "scale": 10**400}, "target layer 0 scale"),
    ],
    ids=["wrong-layer-count", "integer-overflow"],
)
def test_route_checks_target_scales(tmp_path, target, reason):
    path = _scale_table(tmp_path / "scales.json", target=target)
    args = SimpleNamespace(env_overrides={weights.KV_CACHE_SCALES_ENV: path})
    with pytest.raises(NoTarget, match=reason):
        _route(_beam_config(), _mapping(), (10, 3), _dflash(), QuantAlgo.FP8, llm_args=args)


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
        (lambda: _dflash(max_concurrency=4), None, "draft_len_schedule"),
        (lambda: _dflash(use_rejection_sampling=True), None, "rejection sampling"),
        (lambda: _dflash(speculative_model=None), None, "drafter checkpoint"),
        (lambda: _mtp(), None, "is not DFlash"),
    ],
    ids=[
        "vanilla",
        "fa4",
        "k15",
        "k3",
        "schedule",
        "max-concurrency",
        "rejection",
        "no-drafter",
        "mtp",
    ],
)
def test_route_refuses_other_speculation_clearly(spec, args, reason):
    with pytest.raises(NoTarget, match=reason):
        _route(_beam_config(), _mapping(), (10, 3), spec(), None, llm_args=args)


def test_dflash_zero_drafts_verifies_one_row_per_request():
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import modeling
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker
    from tensorrt_llm._torch.speculative.interface import SpecMetadata
    from tensorrt_llm.mapping import Mapping

    # The acceptance-rate gate can reduce K to zero. One-engine DFlash keeps
    # speculative metadata and still samples the pending row of each request.
    spec = _dflash(acceptance_rate_window_size=4, acceptance_rate_threshold=0.5)
    assert routing.speculation_refusal(spec) is None
    assert spec.spec_dec_mode.use_one_engine()
    metadata = SpecMetadata(
        max_num_requests=2,
        max_draft_len=spec.max_draft_len,
        max_total_draft_tokens=spec.max_total_draft_tokens,
        spec_dec_mode=spec.spec_dec_mode,
        runtime_draft_len=0,
        runtime_tokens_per_gen_step=spec.get_runtime_tokens_per_gen_step(0),
        gather_ids=torch.arange(2),
    )
    attention = SimpleNamespace(
        num_seqs=2,
        num_contexts=0,
        num_tokens=2,
        kv_cache_manager=None,
        has_spec_dec_saved_state=False,
    )
    target = SimpleNamespace(
        spec_worker=DFlashWorker(spec, Mapping()),
        _verify=modeling.VerifyTarget(Mock()),
        extra_kv_tokens=0,
        draft_model=Mock(),
    )
    logits = torch.tensor([[1.0, 4.0], [3.0, 2.0]])
    with patch.object(target._verify, "_run", return_value=(logits, torch.zeros(2, 4))) as run:
        result = modeling.ModelingV2BeamFullModelNvfp4Sm103Tp4.forward(
            target, attention, torch.tensor([11, 22]), torch.tensor([5, 8]), spec_metadata=metadata
        )
    assert run.call_args.kwargs["generation_rows"] == 1
    assert run.call_args.kwargs["gather_ids"] is metadata.gather_ids
    assert result["new_tokens"].tolist() == [[1], [0]]
    assert result["new_tokens_lens"].tolist() == [1, 1]
    assert result["next_draft_tokens"].shape == (2, 0)
    target.draft_model.assert_not_called()


def test_dflash_missing_metadata_fails_before_verification():
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.modeling import (
        ModelingV2BeamFullModelNvfp4Sm103Tp4 as Target,
    )

    target = SimpleNamespace(spec_worker=Mock(), _verify=Mock())
    with pytest.raises(ValueError, match="DFlash.*no speculative metadata"):
        Target.forward(target, Mock(), torch.tensor([11]), spec_metadata=None)
    target._verify.forward.assert_not_called()
    target.spec_worker.assert_not_called()


_TARGET_CONFIG = {"hidden_size": 5120, "vocab_size": 151936}


def test_drafter_contract_accepts_the_dflash2_drafter():
    check_drafter_config(drafter_config(), _TARGET_CONFIG, [4, 16, 28, 40, 46])
    check_drafter_config(drafter_config(), _TARGET_CONFIG, None)


@pytest.mark.parametrize(
    "config,layers,reason",
    [
        (drafter_config(), [3, 15, 27, 39, 45], "target_layer_ids"),
        (drafter_config(), [4.0, 16, 28, 40, 46], "target_layer_ids"),
        (drafter_config(target_layer_ids=[4, 16, 28, 40, 52]), [4, 16, 28, 40, 52], "0..51"),
        (drafter_config(target_layer_ids=[16, 4]), [16, 4], "ascending"),
        (drafter_config(final_logit_softcapping=None), [4, 16, 28, 40, 46], "softcapping"),
        (drafter_config(selector_rank=0), [4, 16, 28, 40, 46], "selector_rank"),
    ],
    ids=["shifted", "float-id", "out-of-range", "unordered", "no-softcap", "no-selector"],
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
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (
        modeling,  # noqa: E501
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
        ({**drafter_config(), "dflash_config": [1]}, "dflash_config must be a JSON object"),
        (drafter_config(target_layer_ids=4), "target_layer_ids must be a nonempty list"),
        (drafter_config(target_layer_ids=[4, "16"]), "target_layer_ids must be a nonempty list"),
        (drafter_config(conv_kernel_size=[2]), "conv_kernel_size must be a positive integer"),
        (
            drafter_config(conv_group_size=float("inf")),
            "conv_group_size must be a positive integer",
        ),
        (drafter_config(selector_rank=1.5), "selector_rank must be a positive integer"),
        (drafter_config(selector_top_k=True), "selector_top_k must be a positive integer"),
        (None, "not a readable JSON file"),
    ],
    ids=[
        "width",
        "selector",
        "softcap",
        "non-object",
        "scalar-ids",
        "mixed-ids",
        "list-kernel",
        "infinite-group",
        "fractional-rank",
        "boolean-top-k",
        "no-config",
    ],
)
def test_selection_refuses_a_drafter_the_target_would_refuse(tmp_path, drafter, reason):
    directory = tmp_path / "drafter"
    directory.mkdir()
    if drafter is not None:
        (directory / "config.json").write_text(json.dumps(drafter))
        with pytest.raises(ValueError, match=reason):
            check_drafter_config(drafter, _TARGET_CONFIG, None)
    with pytest.raises(NoTarget, match=reason):
        _route(_beam_config(), _mapping(), (10, 3), _dflash(speculative_model=str(directory)), None)


def test_target_reads_the_supported_checkpoint_config():
    from tensorrt_llm._torch.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4 import (  # noqa: E501
        modeling,
    )

    directory, config = modeling._checkpoint_config(SimpleNamespace(name_or_path=_FILES["target"]))
    assert directory == _FILES["target"] and config == checkpoint_config()


def _scale_table(path, target=None, **extra):
    table = {
        "target": {"layers": 52, "scales": {str(i): 1.0 for i in range(52)}}
        if target is None
        else target,
        **extra,
    }
    path.write_text(json.dumps(table))
    return str(path)


def test_read_kv_cache_scales_returns_validated_per_layer_scales(tmp_path):
    import hashlib

    expected = tuple(float(i + 1) for i in range(52))
    scales = {str(i): expected[i] for i in reversed(range(52))}
    path = _scale_table(
        tmp_path / "scales.json", target={"layers": 52, "scales": scales}, draft={"layers": 5}
    )
    table = read_kv_cache_scales(path)
    assert table["target"] == expected
    uniform = _scale_table(tmp_path / "uniform.json", target={"layers": 52, "scale": 0.5})
    assert read_kv_cache_scales(uniform)["target"] == (0.5,) * 52
    assert "draft" not in table  # Ignore legacy draft scales in staged tables.
    assert table["sha256"] == hashlib.sha256((tmp_path / "scales.json").read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "target,reason",
    [
        ({"layers": 52, "scales": {str(i): 1.0 for i in range(51)}}, "0..51"),
        ({"layers": 52, "scales": {str(i): 1.0 for i in range(1, 53)}}, "0..51"),
        ({"scales": {"0": 2.0}}, "'layers'"),
        (None, "no 'target'"),
        ({"layers": 52, "scale": 1.0, "scales": {}}, "cannot specify both"),
        ({"layers": 51, "scale": 1.0}, "52 layers"),
        ({"layers": 52, "scale": 1e-40}, "unusable in FP32"),
    ],
)
def test_read_kv_cache_scales_refuses_unusable_tables(tmp_path, target, reason):
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({} if target is None else {"target": target}))
    with pytest.raises(ValueError, match=reason):
        read_kv_cache_scales(str(path))


@pytest.mark.parametrize("bad", [0.0, -2, True, "2", float("nan"), float("inf")])
def test_read_invalid_scale(tmp_path, bad):
    path = _scale_table(tmp_path / "scales.json", target={"layers": 1, "scales": {"0": bad}})
    with pytest.raises(ValueError, match="> 0"):
        read_kv_cache_scales(path)


# Finite positive Python floats whose FP32 scale or reciprocal is zero, subnormal or infinite:
# 1e-300 -> s = 0; 1e300 -> s = inf, 1/s = 0; 1e-40 -> subnormal s, 1/s = inf.
_UNUSABLE_FP32_SCALES = [1e-300, 1e300, 1e-40]


@pytest.mark.parametrize("bad", _UNUSABLE_FP32_SCALES)
def test_read_kv_cache_scales_refuses_scales_unusable_in_fp32(tmp_path, bad):
    target = {"layers": 52, "scales": {str(i): 1.0 for i in range(52)}}
    target["scales"]["3"] = bad
    path = _scale_table(tmp_path / "scales.json", target=target)
    with pytest.raises(ValueError, match="target: layer 3 scale .* unusable in FP32"):
        read_kv_cache_scales(path)


def test_fp8_kv_scale_pairs_are_the_ops_fp32_factors():
    import torch

    from tensorrt_llm._torch.modeling_v2.models.beam._kv_cache_scales import fp8_kv_scale_pairs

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
