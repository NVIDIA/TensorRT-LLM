# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""qwen3_5_27b_fp8__sm_120__tp4 routing, driven by synthetic configs on CPU.

The target claims exactly one deployment; every other configuration must resolve as it did
before it existed (the NVFP4 tp1 target or the built-in implementation).
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import _llm_args as _nvfp4_llm_args
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import _model_config as _nvfp4_model_config
from _torch.modeling_v2.models.qwen3_5._qwen38_configs import _qwen38_config
from _torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.drafter._synthetic import (
    HF_CONFIG,
)

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.options import (
    Sm120Tp4Options,
    env_name,
    options_from_env,
)
from tensorrt_llm.llmapi.llm_args import (
    DFlashDecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    TorchCompileConfig,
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


@pytest.fixture(autouse=True)
def _default_environment(monkeypatch):
    monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY", raising=False)
    monkeypatch.delenv("TLLM_DISABLE_MPI", raising=False)
    for name in [name for name in os.environ if name.startswith("TRTLLM_QWEN36_")]:
        monkeypatch.delenv(name)


def _set_options(monkeypatch, **options):
    """Set the environment variables of `options` (option name -> value)."""
    for name, value in options.items():
        text = ("1" if value else "0") if isinstance(value, bool) else str(value)
        monkeypatch.setenv(env_name(name), text)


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
        (
            lambda: _config(
                spec_config=MTPDecodingConfig(max_draft_len=3, draft_len_schedule={4: 3, 8: 1})
            ),
            "draft_len_schedule",
        ),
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
        "draft-len-schedule",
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
        (lambda: _args(load_format="dummy"), "load_format='dummy'"),
        (lambda: _args(torch_compile_config=TorchCompileConfig()), "torch_compile_config"),
    ],
    ids=[
        "fp8-kv",
        "bf16-state",
        "no-v2-cache-manager",
        "flashinfer",
        "dummy-weights",
        "torch-compile",
    ],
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
    cfg = dict(HF_CONFIG, hidden_size=5120)
    if block is None:
        del cfg["block_size"]
    else:
        cfg["block_size"] = block
    (tmp_path / "config.json").write_text(json.dumps(cfg))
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


# --- option channel: TRTLLM_QWEN36_* environment variables ---------------------------------


def test_options_reach_route_through_the_environment(monkeypatch):
    options = dict(ba_kernel=True, host_allreduce=True)
    _set_options(monkeypatch, **options)
    config = _config(spec_config=MTPDecodingConfig(max_draft_len=3))
    assert _qualified(modeling_v2_resolve(config, _args("auto"))) == _TARGET
    assert options_from_env() == Sm120Tp4Options(**options)


def test_no_option_variable_means_the_defaults():
    """No variable: the loader reads defaults (all on but the BA kernel and the reduced draft head).

    Route sees no explicit request.
    """
    assert options_from_env() == Sm120Tp4Options()
    assert not options_from_env().explicit
    defaults = Sm120Tp4Options()
    assert not defaults.ba_kernel and defaults.host_allreduce
    assert not defaults.reduced_draft_head and defaults.draft_vocab_file is None


_SPECS = {
    "none": None,
    "mtp3": MTPDecodingConfig(max_draft_len=3),
    "dflash7": DFlashDecodingConfig(max_draft_len=7, speculative_model="dummy_drafter"),
}


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize("spec", list(_SPECS))
def test_default_options_claim_every_deployment_the_target_claimed_before(spec, mode, monkeypatch):
    """Default-on options must not change what routes: no variable, or only the BA kernel."""
    expected = _TARGET + ("DFlash" if spec == "dflash7" else "")
    for options in ({}, dict(ba_kernel=True)):
        _set_options(monkeypatch, **options)
        config = _config(spec_config=_SPECS[spec])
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
    _set_options(monkeypatch, ba_kernel=True)
    config = _config(spec_config=_SPECS[spec])
    assert modeling_v2_resolve(config, _args("auto")) is not None


def test_an_explicit_host_allreduce_below_the_sm_gate_is_an_error(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: SimpleNamespace(name="sm120", multi_processor_count=24),
    )
    _set_options(monkeypatch, host_allreduce=True)
    config = _config()
    with pytest.raises(ValueError, match="needs 32 SMs and this GPU has 24"):
        modeling_v2_resolve(config, _args("auto"))


@pytest.mark.parametrize("spec", list(_SPECS))
def test_every_option_can_be_switched_off_explicitly(spec, monkeypatch):
    _set_options(monkeypatch, ba_kernel=False, host_allreduce=False, reduced_draft_head=False)
    config = _config(spec_config=_SPECS[spec])
    assert modeling_v2_resolve(config, _args("auto")) is not None


@pytest.mark.parametrize(
    "option",
    [
        dict(reduced_draft_head=True),
        dict(reduced_draft_head=True, draft_vocab_size=1024),
    ],
)
def test_explicit_speculative_only_options_without_speculation_are_an_error(option, monkeypatch):
    _set_options(monkeypatch, **option)
    config = _config()
    with pytest.raises(ValueError, match="needs speculative decoding"):
        modeling_v2_resolve(config, _args("auto"))


def test_explicit_off_speculative_only_options_without_speculation_route(monkeypatch):
    _set_options(monkeypatch, reduced_draft_head=False)
    assert modeling_v2_resolve(_config(), _args("auto")) is not None


@pytest.mark.parametrize(
    "raw, why",
    [
        ({"TRTLLM_QWEN36_BA_KERNAL": "1"}, "unknown"),
        ({"TRTLLM_QWEN36_REPLAY_VALUE_TILE": "32"}, "unknown"),
        ({"TRTLLM_QWEN36_KEEP_FP8_QKVZ": "1"}, "unknown"),
        ({"TRTLLM_QWEN36_HOST_ALLREDUCE_MAX_TOKENS": "8"}, "unknown"),
        ({"TRTLLM_QWEN36_BA_KERNEL": "yes"}, "must be 0 or 1"),
        (
            {
                "TRTLLM_QWEN36_REDUCED_DRAFT_HEAD": "1",
                "TRTLLM_QWEN36_DRAFT_VOCAB_FILE": "/nonexistent/ids.json",
            },
            "does not exist",
        ),
        (
            {"TRTLLM_QWEN36_DRAFT_VOCAB_SIZE": "1024"},
            "TRTLLM_QWEN36_REDUCED_DRAFT_HEAD is not 1",
        ),
        ({"TRTLLM_QWEN36_DRAFT_VOCAB_SIZE": "many"}, "must be an integer"),
    ],
)
def test_bad_options_fail_loudly(raw, why, monkeypatch):
    with pytest.raises(ValueError, match=why):
        options_from_env(raw)
    for name, value in raw.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=why):
        modeling_v2_resolve(_config(), _args("auto"))


def test_option_variables_do_not_change_a_deployment_the_target_does_not_claim(monkeypatch):
    """The variables are read only for a deployment the target claims: a bad one is not seen elsewhere."""
    monkeypatch.setenv("TRTLLM_QWEN36_BA_KERNAL", "1")
    assert modeling_v2_resolve(_config(mapping_kwargs=dict(world_size=1)), _args("auto")) is None


def test_a_draft_vocab_file_without_speculation_is_an_error(tmp_path, monkeypatch):
    ids = tmp_path / "ids.json"
    ids.write_text("[0, 1, 2, 3]")
    _set_options(monkeypatch, reduced_draft_head=True, draft_vocab_file=str(ids))
    config = _config()
    with pytest.raises(ValueError, match="needs speculative decoding"):
        modeling_v2_resolve(config, _args("auto"))


@pytest.mark.parametrize(
    "text, why", [("[0, 1, 248320]", "must lie in"), ("[3, 3]", "unique"), ("{}", "non-empty")]
)
def test_draft_vocab_file_contents_are_checked_at_routing(tmp_path, text, why, monkeypatch):
    ids = tmp_path / "ids.json"
    ids.write_text(text)
    _set_options(monkeypatch, reduced_draft_head=True, draft_vocab_file=str(ids))
    config = _config(spec_config=MTPDecodingConfig(max_draft_len=3))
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
def test_every_option_is_honored_by_both_speculative_modes(spec, target, tmp_path, monkeypatch):
    ids = tmp_path / "ids.json"
    ids.write_text("[0, 1, 2, 3, 4, 5, 6, 7]")
    _set_options(
        monkeypatch,
        ba_kernel=True,
        host_allreduce=True,
        reduced_draft_head=True,
        draft_vocab_file=str(ids),
    )
    config = _config(spec_config=spec)
    assert _qualified(modeling_v2_resolve(config, _args("require"))) == target


def test_draft_vocab_smaller_than_tp_size_is_an_error(tmp_path, monkeypatch):
    """Rank r serves ids[k] for k % tp == r: three ids leave rank 3 with none."""
    spec = MTPDecodingConfig(max_draft_len=3)

    def resolve(text):
        ids = tmp_path / "ids.json"
        ids.write_text(text)
        _set_options(monkeypatch, reduced_draft_head=True, draft_vocab_file=str(ids))
        config = _config(spec_config=spec)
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


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_ray_orchestrator_is_declined(mode):
    """The target's object collectives are MPI collectives: they do nothing on a Ray worker."""
    args = _args(mode, orchestrator_type="ray")
    if mode == "auto":
        assert modeling_v2_resolve(_config(), args) is None
    else:
        with pytest.raises(ValueError, match="orchestrator_type='ray'"):
            modeling_v2_resolve(_config(), args)


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_disabled_mpi_is_declined(mode, monkeypatch):
    config = _config()  # the Mapping is built before the variable is set
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    if mode == "auto":
        assert modeling_v2_resolve(config, _args(mode)) is None
    else:
        with pytest.raises(ValueError, match="TLLM_DISABLE_MPI=1"):
            modeling_v2_resolve(config, _args(mode))


def test_an_acceptance_rate_threshold_without_a_window_still_routes():
    """The executor builds the cutoff only with both settings; the threshold alone changes nothing."""
    spec = MTPDecodingConfig(max_draft_len=3, acceptance_rate_threshold=0.5)
    assert _qualified(modeling_v2_resolve(_config(spec_config=spec), _args("auto"))) == _TARGET
    spec = MTPDecodingConfig(
        max_draft_len=3, acceptance_rate_window_size=16, acceptance_rate_threshold=0.5
    )
    config = _config(spec_config=spec)
    assert modeling_v2_resolve(config, _args("auto")) is None
    with pytest.raises(ValueError, match="acceptance_rate_threshold"):
        modeling_v2_resolve(config, _args("require"))


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_mtp_replacement_heads_are_declined_and_target_heads_claimed(mode, tmp_path):
    """`speculative_model` with replacement heads is declined; one that is the target checkpoint stays claimed.
    Routing tests skip `update_spec_config`, so the resolved checkpoint type is set by hand."""
    from tensorrt_llm.llmapi.llm_args import _MTPDraftCheckpointType

    replaced = MTPDecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))
    replaced._mtp_draft_checkpoint_type = _MTPDraftCheckpointType.HEAD_REPLACEMENT
    own = MTPDecodingConfig(max_draft_len=3, speculative_model=str(tmp_path))
    own._mtp_draft_checkpoint_type = _MTPDraftCheckpointType.TARGET
    assert _qualified(modeling_v2_resolve(_config(spec_config=own), _args(mode))) == _TARGET
    if mode == "auto":
        assert modeling_v2_resolve(_config(spec_config=replaced), _args(mode)) is None
    else:
        with pytest.raises(ValueError, match="replacement heads"):
            modeling_v2_resolve(_config(spec_config=replaced), _args(mode))


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_gdn_replay_off_with_speculation_is_declined(mode, monkeypatch):
    monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "0")
    assert (
        modeling_v2_resolve(_config(), _args(mode)) is not None
    )  # no speculation: no replay history needed
    config = _config(spec_config=MTPDecodingConfig(max_draft_len=3))
    if mode == "auto":
        assert modeling_v2_resolve(config, _args(mode)) is None
    else:
        with pytest.raises(ValueError, match="TRTLLM_USE_GDN_REPLAY=0"):
            modeling_v2_resolve(config, _args(mode))


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_dflash_with_guided_decoding_is_declined(mode):
    spec = DFlashDecodingConfig(max_draft_len=7, speculative_model="/tmp/dummy_drafter")
    config = _config(spec_config=spec)
    args = _args(mode, guided_decoding_backend="xgrammar")
    if mode == "auto":
        assert modeling_v2_resolve(config, args) is None
    else:
        with pytest.raises(ValueError, match="guided_decoding_backend='xgrammar'"):
            modeling_v2_resolve(config, args)
    # MTP serves guided decoding.
    mtp = _config(spec_config=MTPDecodingConfig(max_draft_len=3))
    assert modeling_v2_resolve(mtp, args) is not None


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(hidden_size=4096), "hidden_size=4096"),
        (dict(architectures=["Qwen3DFlash2DraftModel"]), "DFlash 2"),
        (dict(dflash_config=dict(target_layer_ids=[1, 3])), "mask_token_id"),
    ],
    ids=["hidden-mismatch", "dflash2", "no-mask-token"],
)
def test_dflash_drafter_config_declines_reach_routing(tmp_path, overrides, match):
    (tmp_path / "config.json").write_text(
        json.dumps({**HF_CONFIG, "hidden_size": 5120, **overrides})
    )
    spec = DFlashDecodingConfig(max_draft_len=7, speculative_model=str(tmp_path))
    config = _config(spec_config=spec)
    assert modeling_v2_resolve(config, _args("auto")) is None
    with pytest.raises(ValueError, match=match):
        modeling_v2_resolve(config, _args("require"))
