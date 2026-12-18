# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""qwen3_5_27b_fp8__sm_120__tp4 routing, driven by synthetic configs on CPU.

The target claims exactly one deployment; every other configuration must resolve as it did
before it existed (the NVFP4 tp1 target or the built-in implementation).
"""

import json
from types import SimpleNamespace

import pytest
import torch
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import _llm_args as _nvfp4_llm_args
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import _model_config as _nvfp4_model_config
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import _qwen38_config

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.options import (
    OPTIONS_KEY,
    Sm120Tp4Options,
    options_of,
    parse_options,
)
from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_TARGET = "models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.modeling.ModelingV2Qwen3527BFp8Sm120Tp4"
_NVFP4_TARGET = (
    "models.qwen3_5.qwen3_8_27b_nvfp4__sm_120__tp1.modeling.ModelingV2Qwen3827BNvfp4Sm120Tp1"
)


def _qualified(target) -> str:
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


@pytest.fixture(autouse=True)
def _on_sm120(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (12, 0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: SimpleNamespace(name="sm120", multi_processor_count=84),
    )


_TP4 = dict(world_size=4, tp_size=4, rank=0, gpus_per_node=4)


def _fp8_config(**kwargs):
    """The Qwen3.6-27B-FP8 checkpoint: same text tower, 128x128 block-scale FP8 export, one MTP layer."""
    kwargs.setdefault("mtp_num_hidden_layers", 1)
    return _qwen38_config(**kwargs)


def _config(
    pretrained=None, spec_config=None, mapping_kwargs=None, quant=None, **attrs
) -> ModelConfig:
    pretrained = pretrained if pretrained is not None else _fp8_config()
    for key, value in attrs.items():
        setattr(pretrained, key, value)
    return ModelConfig(
        pretrained_config=pretrained,
        mapping=Mapping(**(_TP4 if mapping_kwargs is None else mapping_kwargs)),
        spec_config=spec_config,
        quant_config=quant or QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=128),
    )


def _args(mode="auto", kv=None, **kwargs) -> TorchLlmArgs:
    kv = dict(mamba_ssm_cache_dtype="float32") if kv is None else kv
    extra = {} if mode is None else dict(modeling_v2=mode)
    # The target serves speculative batches below 16 requests; the default engine batch is far above.
    kwargs.setdefault("max_batch_size", 8)
    return TorchLlmArgs(
        model="/tmp/dummy_model", kv_cache_config=KvCacheConfig(**kv), **extra, **kwargs
    )


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize("spec", [None, 1, 3, 7], ids=["no-spec", "mtp1", "mtp3", "mtp7"])
def test_target_deployment_matches(mode, spec):
    spec_config = None if spec is None else MTPDecodingConfig(max_draft_len=spec)
    config = _config(spec_config=spec_config)
    assert _qualified(modeling_v2_resolve(config, _args(mode))) == _TARGET


def test_default_mode_keeps_the_builtin_implementation():
    """The target is disabled by default: only an explicit modeling_v2 builds it."""
    assert modeling_v2_resolve(_config(), _args(mode=None)) is None


@pytest.mark.parametrize(
    "build, missed",
    [
        (lambda: _config(spec_config=MTPDecodingConfig(max_draft_len=8)), "max_draft_len=8"),
        (lambda: _config(mapping_kwargs=dict(world_size=2, tp_size=2, rank=0)), "world_size=2"),
        (lambda: _config(mapping_kwargs=dict(world_size=1)), "world_size=1"),
        (
            lambda: _config(mapping_kwargs=dict(_TP4, enable_attention_dp=True)),
            "enable_attention_dp",
        ),
        (
            lambda: _config(
                mapping_kwargs=dict(world_size=4, tp_size=2, pp_size=2, rank=0, gpus_per_node=4)
            ),
            "tp=2",
        ),
        (lambda: _config(mapping_kwargs=dict(_TP4, gpus_per_node=2)), "multi-node"),
        (lambda: _config(pretrained=_fp8_config(num_hidden_layers=48)), "text shape"),
        (lambda: _config(pretrained=_fp8_config(tie_word_embeddings=True)), "tie_word_embeddings"),
        (lambda: _config(pretrained=_fp8_config(hidden_act="gelu")), "hidden_act"),
    ],
    ids=[
        "mtp8",
        "tp2",
        "tp1",
        "attention-dp",
        "pp2",
        "multi-node",
        "other-shape",
        "tied-embeddings",
        "gelu",
    ],
)
def test_near_misses_do_not_match(build, missed):
    config = build()
    assert modeling_v2_resolve(config, _args("auto")) is None
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(config, _args("require"))


@pytest.mark.parametrize(
    "args, missed",
    [
        (lambda: _args(kv=dict(dtype="fp8", mamba_ssm_cache_dtype="float32")), "KV cache"),
        (lambda: _args(kv=dict(mamba_ssm_cache_dtype="bfloat16")), "recurrent-state cache"),
        (
            lambda: _args(kv=dict(use_kv_cache_manager_v2=False, mamba_ssm_cache_dtype="float32")),
            "use_kv_cache_manager_v2",
        ),
        (lambda: _args(attn_backend="FLASHINFER"), "attn_backend"),
    ],
    ids=["fp8-kv", "bf16-state", "no-v2-cache-manager", "flashinfer"],
)
def test_engine_choices_the_target_would_refuse_are_declined(args, missed):
    config = _config()
    assert modeling_v2_resolve(config, args()) is None
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(config, args().model_copy(update={"modeling_v2": "require"}))


def test_a_model_dtype_the_target_does_not_run_is_declined():
    config = _config(pretrained=_fp8_config(torch_dtype=torch.float16))
    assert modeling_v2_resolve(config, _args("auto")) is None
    with pytest.raises(ValueError, match="the target is bf16"):
        modeling_v2_resolve(config, _args("require"))


@pytest.mark.parametrize("backend", ["piecewise", "breakable"])
def test_prefill_cuda_graphs_are_declined(backend):
    """The target runs prefill eagerly: an enabled prefill CUDA-graph backend falls back under auto and is
    named under require."""
    args = _args("auto", prefill_cuda_graph_backend=backend)
    assert modeling_v2_resolve(_config(), args) is None
    with pytest.raises(ValueError, match=f"prefill_cuda_graph_backend='{backend}'"):
        modeling_v2_resolve(_config(), args.model_copy(update={"modeling_v2": "require"}))


def test_mtp_needs_the_checkpoints_mtp_layer():
    """A checkpoint with no MTP layer would fail at the first draft weight, after the target weights loaded."""
    spec = MTPDecodingConfig(max_draft_len=3)
    config = _config(pretrained=_fp8_config(mtp_num_hidden_layers=0), spec_config=spec)
    assert modeling_v2_resolve(config, _args("auto")) is None
    with pytest.raises(ValueError, match="no MTP layer"):
        modeling_v2_resolve(config, _args("require"))
    # Without speculation the same checkpoint is served.
    plain = _config(pretrained=_fp8_config(mtp_num_hidden_layers=0))
    assert _qualified(modeling_v2_resolve(plain, _args("auto"))) == _TARGET


@pytest.mark.parametrize(
    "block, draft_len, declined", [(4, 7, True), (8, 7, False), (None, 7, False)]
)
def test_dflash_drafter_block_size_bounds_the_draft_length(tmp_path, block, draft_len, declined):
    """The worker refuses `max_draft_len + 1 > block_size` while it is built, too late to fall back: routing
    reads the drafter's `config.json` (16 when the key is absent) and declines before any weight loads."""
    (tmp_path / "config.json").write_text(
        json.dumps({} if block is None else {"block_size": block})
    )
    spec = DFlashDecodingConfig(max_draft_len=draft_len, speculative_model=str(tmp_path))
    config = _config(spec_config=spec)
    if declined:
        assert modeling_v2_resolve(config, _args("auto")) is None
        with pytest.raises(ValueError, match=f"blocks of {block}"):
            modeling_v2_resolve(config, _args("require"))
    else:
        assert _qualified(modeling_v2_resolve(config, _args("auto"))) == _TARGET + "DFlash"


def test_other_spec_mode_does_not_match():
    spec = MTPDecodingConfig(max_draft_len=3, use_mtp_vanilla=True)
    config = _config(spec_config=spec)
    assert modeling_v2_resolve(config, _args("auto")) is None


@pytest.mark.parametrize(
    "quant",
    [
        QuantConfig(),
        QuantConfig(quant_algo=QuantAlgo.FP8),
        QuantConfig(quant_algo=QuantAlgo.FP8_BLOCK_SCALES, group_size=64),
        QuantConfig(quant_algo=QuantAlgo.MIXED_PRECISION),
    ],
    ids=["bf16", "per-tensor-fp8", "block-64", "mixed"],
)
def test_other_quantization_does_not_match(quant):
    assert modeling_v2_resolve(_config(quant=quant), _args("auto")) is None


def test_other_compute_capability_does_not_match(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    assert modeling_v2_resolve(_config(), _args("auto")) is None


def test_nvfp4_tp1_target_still_resolves():
    """The family's other target is untouched by the new branch."""
    config = _nvfp4_model_config(_qwen38_config())
    assert _qualified(modeling_v2_resolve(config, _nvfp4_llm_args("auto"))) == _NVFP4_TARGET


def test_fp8_tp1_still_falls_back():
    """The new target claims tp4 only: FP8 on one GPU keeps the built-in implementation."""
    config = _config(mapping_kwargs=dict(world_size=1))
    assert modeling_v2_resolve(config, _args("auto")) is None


# --- option channel: model_kwargs -> pretrained_config.sm120_tp4_options --------------------


def test_options_reach_route_through_the_checkpoint_config():
    options = dict(ba_kernel=True, replay_value_tile=32, host_allreduce=True)
    config = _config(spec_config=MTPDecodingConfig(max_draft_len=3), **{OPTIONS_KEY: options})
    assert _qualified(modeling_v2_resolve(config, _args("auto"))) == _TARGET
    assert options_of(config.pretrained_config) == Sm120Tp4Options(**options)


def test_no_options_key_means_the_defaults():
    """No key: the loader reads defaults (all on but the BA kernel and the reduced draft head).

    Route sees no explicit request.
    """
    assert options_of(_fp8_config()) is None
    defaults = Sm120Tp4Options()
    assert defaults.any_enabled and not defaults.ba_kernel
    assert defaults.replay_value_tile == 32 and defaults.host_allreduce
    assert defaults.keep_fp8_qkvz
    assert not defaults.reduced_draft_head and defaults.draft_vocab_file is None


_SPECS = {
    "none": None,
    "mtp3": MTPDecodingConfig(max_draft_len=3),
    "dflash7": DFlashDecodingConfig(max_draft_len=7, speculative_model="dummy_drafter"),
}


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize("spec", list(_SPECS))
def test_default_options_claim_every_deployment_the_target_claimed_before(spec, mode):
    """Default-on options must not change what routes: no key, an empty mapping, or only the BA kernel."""
    expected = _TARGET + ("DFlash" if spec == "dflash7" else "")
    for attrs in ({}, {OPTIONS_KEY: {}}, {OPTIONS_KEY: dict(ba_kernel=True)}):
        config = _config(spec_config=_SPECS[spec], **attrs)
        assert _qualified(modeling_v2_resolve(config, _args(mode))) == expected


@pytest.mark.parametrize("spec", list(_SPECS))
def test_default_options_never_decline_on_a_gpu_below_the_sm_gate(spec, monkeypatch):
    """24 SMs cannot host the 32 spinning blocks: the loader turns the host all-reduce off, route still claims."""
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: SimpleNamespace(name="sm120", multi_processor_count=24),
    )
    assert modeling_v2_resolve(_config(spec_config=_SPECS[spec]), _args("auto")) is not None
    explicit_other = {OPTIONS_KEY: dict(keep_fp8_qkvz=True)}
    config = _config(spec_config=_SPECS[spec], **explicit_other)
    assert modeling_v2_resolve(config, _args("auto")) is not None


def test_an_explicit_host_allreduce_below_the_sm_gate_is_an_error(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: SimpleNamespace(name="sm120", multi_processor_count=24),
    )
    config = _config(**{OPTIONS_KEY: dict(host_allreduce=True)})
    with pytest.raises(ValueError, match="host_allreduce_num_blocks=32 exceeds the 24 SMs"):
        modeling_v2_resolve(config, _args("auto"))


@pytest.mark.parametrize("spec", list(_SPECS))
def test_every_option_can_be_switched_off_explicitly(spec):
    off = dict(
        replay_value_tile=None,
        ba_kernel=False,
        keep_fp8_qkvz=False,
        host_allreduce=False,
        reduced_draft_head=False,
    )
    config = _config(spec_config=_SPECS[spec], **{OPTIONS_KEY: off})
    assert modeling_v2_resolve(config, _args("auto")) is not None
    assert not options_of(config.pretrained_config).any_enabled


@pytest.mark.parametrize(
    "option",
    [
        dict(replay_value_tile=32),
        dict(reduced_draft_head=True),
        dict(reduced_draft_head=True, draft_vocab_size=1024),
    ],
)
def test_explicit_speculative_only_options_without_speculation_are_an_error(option):
    config = _config(**{OPTIONS_KEY: option})
    with pytest.raises(ValueError, match="needs speculative decoding"):
        modeling_v2_resolve(config, _args("auto"))


def test_explicit_off_speculative_only_options_without_speculation_route():
    off = dict(replay_value_tile=None, reduced_draft_head=False)
    assert modeling_v2_resolve(_config(**{OPTIONS_KEY: off}), _args("auto")) is not None


@pytest.mark.parametrize(
    "raw, why",
    [
        (dict(ba_kernal=True), "unknown"),
        (dict(replay_value_tile=64), "replay_value_tile"),
        (dict(ba_kernel="yes"), "ba_kernel must be a bool"),
        (dict(host_allreduce_max_tokens=0), "host_allreduce_max_tokens"),
        (
            dict(reduced_draft_head=True, draft_vocab_file="/nonexistent/ids.json"),
            "does not exist",
        ),
        (dict(draft_vocab_size=1024), "draft_vocab_size is set but reduced_draft_head is false"),
        ([("ba_kernel", True)], "mapping"),
    ],
)
def test_bad_options_fail_loudly(raw, why):
    with pytest.raises(ValueError, match=why):
        parse_options(raw)
    with pytest.raises(ValueError, match=why):
        modeling_v2_resolve(_config(**{OPTIONS_KEY: raw}), _args("auto"))


def test_options_with_a_declined_deployment_raise_instead_of_falling_back():
    config = _config(mapping_kwargs=dict(world_size=1), **{OPTIONS_KEY: dict(ba_kernel=True)})
    with pytest.raises(ValueError, match="does not claim this deployment"):
        modeling_v2_resolve(config, _args("auto"))


def test_options_need_modeling_v2_set_explicitly():
    config = _config(**{OPTIONS_KEY: dict(ba_kernel=True)})
    with pytest.raises(ValueError, match="set explicitly"):
        modeling_v2_resolve(config, _args(mode=None))


def test_host_allreduce_blocks_up_to_sm_count_route():
    options = dict(host_allreduce=True, host_allreduce_num_blocks=64)
    assert modeling_v2_resolve(_config(**{OPTIONS_KEY: options}), _args("auto")) is not None


def test_host_allreduce_blocks_above_sm_count_is_an_error(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: SimpleNamespace(name="sm120", multi_processor_count=48),
    )
    options = dict(host_allreduce=True, host_allreduce_num_blocks=60)
    with pytest.raises(ValueError, match="host_allreduce_num_blocks=60 exceeds the 48 SMs"):
        modeling_v2_resolve(_config(**{OPTIONS_KEY: options}), _args("auto"))
    off = dict(host_allreduce=False, host_allreduce_num_blocks=60)
    assert modeling_v2_resolve(_config(**{OPTIONS_KEY: off}), _args("auto")) is not None


@pytest.mark.parametrize("option", [dict(replay_value_tile=32), "draft_vocab_file"])
def test_speculative_options_without_speculation_are_an_error(option, tmp_path):
    if option == "draft_vocab_file":
        ids = tmp_path / "ids.json"
        ids.write_text("[0, 1, 2, 3]")
        option = dict(reduced_draft_head=True, draft_vocab_file=str(ids))
    config = _config(**{OPTIONS_KEY: option})
    with pytest.raises(ValueError, match="needs speculative decoding"):
        modeling_v2_resolve(config, _args("auto"))


@pytest.mark.parametrize(
    "text, why", [("[0, 1, 248320]", "must lie in"), ("[3, 3]", "unique"), ("{}", "non-empty")]
)
def test_draft_vocab_file_contents_are_checked_at_routing(tmp_path, text, why):
    ids = tmp_path / "ids.json"
    ids.write_text(text)
    config = _config(
        spec_config=MTPDecodingConfig(max_draft_len=3),
        **{OPTIONS_KEY: dict(reduced_draft_head=True, draft_vocab_file=str(ids))},
    )
    with pytest.raises(ValueError, match=why):
        modeling_v2_resolve(config, _args("auto"))


@pytest.mark.parametrize(
    "spec, target",
    [
        (MTPDecodingConfig(max_draft_len=3), _TARGET),
        (
            DFlashDecodingConfig(max_draft_len=7, speculative_model="/tmp/dummy_drafter"),
            _TARGET + "DFlash",
        ),
    ],
    ids=["mtp3", "dflash7"],
)
def test_every_option_is_honored_by_both_speculative_modes(spec, target, tmp_path):
    ids = tmp_path / "ids.json"
    ids.write_text("[0, 1, 2, 3, 4, 5, 6, 7]")
    options = dict(
        replay_value_tile=32,
        ba_kernel=True,
        keep_fp8_qkvz=True,
        host_allreduce=True,
        reduced_draft_head=True,
        draft_vocab_file=str(ids),
    )
    config = _config(spec_config=spec, **{OPTIONS_KEY: options})
    assert _qualified(modeling_v2_resolve(config, _args("require"))) == target


def test_draft_vocab_smaller_than_tp_size_is_an_error(tmp_path):
    """Rank r serves ids[k] for k % tp == r: three ids leave rank 3 with none."""
    spec = MTPDecodingConfig(max_draft_len=3)

    def resolve(text):
        ids = tmp_path / "ids.json"
        ids.write_text(text)
        config = _config(
            spec_config=spec,
            **{OPTIONS_KEY: dict(reduced_draft_head=True, draft_vocab_file=str(ids))},
        )
        return modeling_v2_resolve(config, _args("auto"))

    with pytest.raises(ValueError, match="holds 3 ids; it needs at least 4"):
        resolve("[10, 20, 30]")
    assert _qualified(resolve("[10, 20, 30, 40, 50, 60, 70, 80]")) == _TARGET


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize("kind", ["mtp", "dflash"])
def test_speculative_engine_batch_limit(mode, kind):
    """A verify step of 16 requests takes the partitioned replay, which the target lacks."""
    spec = (
        MTPDecodingConfig(max_draft_len=3)
        if kind == "mtp"
        else DFlashDecodingConfig(max_draft_len=7, speculative_model="/tmp/dummy_drafter")
    )
    config = _config(spec_config=spec)
    assert modeling_v2_resolve(config, _args(mode, max_batch_size=15)) is not None
    if mode == "auto":
        assert modeling_v2_resolve(config, _args(mode, max_batch_size=16)) is None
    else:
        with pytest.raises(Exception, match="15 requests"):
            modeling_v2_resolve(config, _args(mode, max_batch_size=16))


def test_large_batches_without_speculation_still_route():
    assert modeling_v2_resolve(_config(), _args("auto", max_batch_size=256)) is not None


def test_dynamic_tree_mtp_is_declined():
    spec = MTPDecodingConfig(max_draft_len=3, use_dynamic_tree=True, dynamic_tree_max_topK=2)
    assert modeling_v2_resolve(_config(spec_config=spec), _args("auto")) is None
    config = _config(spec_config=spec, **{OPTIONS_KEY: dict(ba_kernel=True)})
    with pytest.raises(ValueError, match="dynamic draft tree"):
        modeling_v2_resolve(config, _args("auto"))


def test_explicit_options_are_not_dropped_on_unclaimed_hardware(monkeypatch):
    """`auto` on another GPU generation must raise for an explicit option, not fall back silently."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    config = _config(**{OPTIONS_KEY: dict(ba_kernel=True)})
    with pytest.raises(ValueError, match="no target claims this deployment"):
        modeling_v2_resolve(config, _args("auto"))
    assert modeling_v2_resolve(_config(), _args("auto")) is None
