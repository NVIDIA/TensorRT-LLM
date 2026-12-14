# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo ModelCore routing, driven by synthetic configs on CPU.

The family has one ModelCore, ``ergo_mxfp4__sm_103__default``, and no built-in model. The
layouts it admits resolve to its class. Every other deployment is refused with a message
that names the fact that ruled it out: ``auto`` raises ``NoTarget`` because nothing else
can build the architecture, and ``require`` raises ``ValueError``.
"""

import pytest
import torch

from tensorrt_llm._torch.configs import ErgoConfig
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, modeling_v2_resolve
from tensorrt_llm.llmapi.llm_args import (
    DSparkDecodingConfig,
    KvCacheConfig,
    MTPDecodingConfig,
    NGramDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_SM103 = (10, 3)
_DUMMY_MODEL = "/tmp/dummy_model"
_TARGET = "models.ergo.ergo_mxfp4__sm_103__default.modeling.ModelingV2ErgoMxfp4Sm103Default"
# Four ranks of one node: attention TP 4, the experts split over EP 4.
_TEP4 = dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)
# Eight ranks over two four-GPU nodes: attention TP 8, the experts split over EP 8.
_TEP8 = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1, gpus_per_node=4)
# Four ranks of one node under attention DP: every rank its own requests, the experts over EP 4.
_DEP4 = dict(_TEP4, enable_attention_dp=True)
# Attention DP over two and four four-GPU nodes: the experts over EP 8 and EP 16.
_DEP8 = dict(_TEP8, enable_attention_dp=True)
_DEP16 = dict(
    world_size=16,
    tp_size=16,
    moe_ep_size=16,
    moe_tp_size=1,
    gpus_per_node=4,
    enable_attention_dp=True,
)
# Eight ranks of one eight-GPU node (B300): attention TP 8 or attention DP, the experts over EP 8.
_TEP8_ONE_NODE = dict(world_size=8, tp_size=8, moe_ep_size=8, moe_tp_size=1, gpus_per_node=8)
_DEP8_ONE_NODE = dict(_TEP8_ONE_NODE, enable_attention_dp=True)
_NGRAM = NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2)
_MTP = MTPDecodingConfig(max_draft_len=3)
# DSpark with a drafter checkpoint of its own: eight draft tokens a step.
_DSPARK = DSparkDecodingConfig(max_draft_len=8, speculative_model=_DUMMY_MODEL)


def _qualified(target) -> str:
    """``models.<family>.<dir>.modeling.<Class>`` for a resolved ModelCore class."""
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


@pytest.fixture(autouse=True)
def _on_sm103(monkeypatch):
    """Route as if this were a GB300, wherever the test actually runs."""
    monkeypatch.setattr(_router_index, "_RESOLVED_MODES", _router_index._RESOLVED_MODES.copy())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: _SM103)


def _llm_args(mode="auto", **kwargs) -> TorchLlmArgs:
    """The deployment, as the LLM API would have been given it."""
    return TorchLlmArgs(model=_DUMMY_MODEL, modeling_v2=mode, **kwargs)


def _ergo_config(**overrides) -> ErgoConfig:
    """The fields of the checkpoint's config.json that routing and the ModelCore read.

    ``model_type: "ergo"`` is what makes the loader build an ``ErgoConfig``.
    """
    fields = dict(
        architectures=["ErgoForCausalLM"],
        num_hidden_layers=64,
        hidden_size=8192,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        num_dense_blocks=1,
        first_dense_intermediate_size=32768,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=4096,
        shared_intermediate_size=8192,
        vocab_size=262144,
        quantization_config={"quant_method": "mxfp4"},
    )
    fields.update(overrides)
    # A value of None drops the field, as a config.json without it would.
    return ErgoConfig(**{name: value for name, value in fields.items() if value is not None})


def _model_config(pretrained_config, spec_config=None, kv_cache_quant_algo=None, **mapping_kwargs):
    """The loaded config. The checkpoint declares no KV cache algorithm: a bf16 pool."""
    return ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**(mapping_kwargs or _TEP4)),
        spec_config=spec_config,
        quant_config=QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo),
    )


def _assert_declined(config, missed, **llm_kwargs):
    """No ModelCore takes ``config``, and both modes say why with ``missed``."""
    with pytest.raises(NoTarget, match=missed) as refusal:
        modeling_v2_resolve(config, _llm_args("auto", **llm_kwargs))
    assert "no built-in fallback" in str(refusal.value)
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(config, _llm_args("require", **llm_kwargs))


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_tep4_on_sm103_matches(mode):
    config = _model_config(_ergo_config(), **_TEP4)
    assert _qualified(modeling_v2_resolve(config, _llm_args(mode))) == _TARGET


def test_tep4_matches_when_modeling_v2_is_left_at_its_default():
    """Ergo has no built-in model, so the default mode has to build the ModelCore."""
    config = _model_config(_ergo_config())
    assert _qualified(modeling_v2_resolve(config, TorchLlmArgs(model=_DUMMY_MODEL))) == _TARGET


@pytest.mark.parametrize("capability", [(10, 0), (10, 7), (9, 0)], ids=["sm100", "sm107", "sm90"])
def test_another_gpu_does_not_match(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    major, minor = capability
    _assert_declined(_model_config(_ergo_config()), rf"compute capability \({major}, {minor}\)")


def test_a_refusal_states_only_the_requirements_not_met(monkeypatch):
    """A deployment that misses one requirement is told that one, and none of those it meets."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    with pytest.raises(NoTarget) as refusal:
        modeling_v2_resolve(_model_config(_ergo_config()), _llm_args("auto"))
    stated = str(refusal.value).split("does not serve this deployment: ", 1)[1]
    assert stated.startswith("compute capability (10, 0) (sm_103 only)")
    for met in ("config shape", "routed experts", "KV cache", "ranks on"):
        assert met not in stated


@pytest.mark.parametrize(
    "mapping_kwargs, missed",
    [
        (dict(world_size=2, tp_size=2, moe_ep_size=2, moe_tp_size=1), r"\b2 ranks on 1 node"),
        # Sixteen ranks inside two eight-GPU nodes is not a layout the ModelCore has run.
        (
            dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1, gpus_per_node=8),
            r"\b16 ranks on 2 node",
        ),
        # Attention DP with lm_head TP is not implemented.
        (dict(_TEP4, enable_attention_dp=True, enable_lm_head_tp_in_adp=True), "attention_dp=True"),
        (dict(world_size=4, tp_size=4, moe_ep_size=2, moe_tp_size=2), "moe_tp=2 moe_ep=2"),
        (dict(world_size=4, tp_size=4, moe_ep_size=1, moe_tp_size=4), "moe_tp=4 moe_ep=1"),
        (dict(world_size=4, tp_size=2, pp_size=2, moe_ep_size=2, moe_tp_size=1), "pp=2"),
    ],
    ids=[
        "world2",
        "world16-two-nodes",
        "attention-dp-lm-head-tp",
        "moe-tp2",
        "moe-tp4",
        "pipeline-parallel",
    ],
)
def test_another_layout_does_not_match(mapping_kwargs, missed):
    _assert_declined(_model_config(_ergo_config(), **mapping_kwargs), missed)


def test_tep8_over_two_nodes_of_one_nvlink_domain_matches(monkeypatch):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), **_TEP8)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


def test_dep4_matches():
    config = _model_config(_ergo_config(), **_DEP4)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


@pytest.mark.parametrize("layout", [_DEP8, _DEP16], ids=["dep8", "dep16"])
def test_attention_dp_over_several_nodes_matches(monkeypatch, layout):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), **layout)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


@pytest.mark.parametrize("layout", [_TEP8_ONE_NODE, _DEP8_ONE_NODE], ids=["tep8", "dep8"])
def test_eight_ranks_of_one_node_match(monkeypatch, layout):
    """An eight-GPU node needs no multi-node NVLink."""
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: False))
    config = _model_config(_ergo_config(), **layout)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


def test_sixteen_ranks_under_attention_tp_do_not_match(monkeypatch):
    """Sixteen ranks are admitted under attention DP only."""
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), **dict(_DEP16, enable_attention_dp=False))
    _assert_declined(config, r"\b16 ranks on 4 node")


def test_tep8_without_multi_node_nvlink_does_not_match(monkeypatch):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: False))
    _assert_declined(_model_config(_ergo_config(), **_TEP8), "tp_reaches_across_nodes=False")


def test_four_ranks_over_two_nodes_do_not_match(monkeypatch):
    """Four ranks are admitted inside one node only, whatever the NVLink domain."""
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), **dict(_TEP4, gpus_per_node=2))
    _assert_declined(config, r"\b4 ranks on 2 node")


def test_tp_across_nodes_without_multi_node_nvlink_does_not_match(monkeypatch):
    """Four ranks on two-GPU nodes: the TP group cannot reduce without one NVLink domain."""
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: False))
    config = _model_config(_ergo_config(), **dict(_TEP4, gpus_per_node=2))
    _assert_declined(config, "tp_reaches_across_nodes=False")


@pytest.mark.parametrize(
    "checkpoint_algo, dtype",
    [(QuantAlgo.FP8, "auto"), (None, "fp8")],
    ids=["checkpoint-fp8", "dtype-fp8"],
)
def test_an_fp8_kv_cache_matches(checkpoint_algo, dtype):
    """The ModelCore attends over an fp8-e4m3 pool too, whichever side asks for it."""
    config = _model_config(_ergo_config(), kv_cache_quant_algo=checkpoint_algo, **_TEP4)
    llm_args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype=dtype))
    assert _qualified(modeling_v2_resolve(config, llm_args)) == _TARGET


def test_an_nvfp4_kv_cache_does_not_match():
    """The ModelCore attends over a bf16 or an fp8 pool only."""
    config = _model_config(_ergo_config(), **_TEP4)
    _assert_declined(config, r"KV cache \S*NVFP4", kv_cache_config=KvCacheConfig(dtype="nvfp4"))


@pytest.mark.parametrize(
    "spec_config, missed",
    [(_NGRAM, "speculative decoding NGramDecodingConfig"), (_MTP, "MTPDecodingConfig")],
    ids=["ngram", "mtp"],
)
def test_speculative_decoding_other_than_dspark_does_not_match(spec_config, missed):
    """The ModelCore verifies for the engine's standalone DSpark worker and nothing else."""
    config = _model_config(_ergo_config(), spec_config=spec_config, **_TEP4)
    _assert_declined(config, missed)


def _embedded_dspark():
    """DSpark whose drafter is the target checkpoint's own `mtp.*` weights.

    The config resolves the flag from the checkpoint's weight index; this sets the resolved
    value.
    """
    spec_config = DSparkDecodingConfig(max_draft_len=8, speculative_model=_DUMMY_MODEL)
    spec_config.__dict__["draft_is_embedded_in_target"] = True
    return spec_config


def _confidence_scheduled_dspark():
    """DSpark that picks how many draft tokens each step verifies."""
    return DSparkDecodingConfig(
        max_draft_len=8,
        speculative_model=_DUMMY_MODEL,
        enable_confidence_scheduling=True,
        confidence_cost_table_path="/tmp/dummy_cost_table.json",
    )


@pytest.mark.parametrize(
    "spec_config",
    [_embedded_dspark, _confidence_scheduled_dspark],
    ids=["embedded drafter", "confidence scheduling"],
)
def test_dspark_other_than_standalone_at_one_draft_length_does_not_match(spec_config):
    """A drafter inside the target checkpoint and a per-step draft length are not served."""
    spec_config = spec_config()
    assert spec_config.spec_dec_mode.is_dspark()
    config = _model_config(_ergo_config(), spec_config=spec_config, **_TEP4)
    _assert_declined(config, "speculative decoding DSparkDecodingConfig")


def test_standalone_dspark_matches_under_attention_tp():
    config = _model_config(_ergo_config(), spec_config=_DSPARK, **_TEP4)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


def test_standalone_dspark_matches_over_an_fp8_kv_cache():
    config = _model_config(_ergo_config(), spec_config=_DSPARK, **_TEP4)
    llm_args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="fp8"))
    assert _qualified(modeling_v2_resolve(config, llm_args)) == _TARGET


def test_standalone_dspark_matches_under_attention_dp():
    """Under attention DP every rank drafts and verifies its own requests."""
    config = _model_config(_ergo_config(), spec_config=_DSPARK, **_DEP4)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


@pytest.mark.parametrize("backend", ["piecewise", "breakable"])
def test_a_prefill_cuda_graph_does_not_match(backend):
    """The ModelCore does not declare the feature, so the resolve declines it: a replayed
    prefill would attend with the batch arguments of the capture."""
    config = _model_config(_ergo_config(), **_TEP4)
    _assert_declined(
        config,
        f"does not support prefill_cuda_graph_backend='{backend}'",
        prefill_cuda_graph_backend=backend,
    )


@pytest.mark.parametrize(
    "config_kwargs, missed",
    [
        (dict(num_hidden_layers=48), r"config shape \(48, 8192, 256\)"),
        (dict(hidden_size=4096), r"config shape \(64, 4096, 256\)"),
        (dict(num_experts=128), r"config shape \(64, 8192, 128\)"),
        (dict(num_experts=None), r"config shape \(64, 8192, None\)"),
    ],
    ids=["other-depth", "other-width", "other-expert-count", "no-experts"],
)
def test_another_shape_does_not_match(config_kwargs, missed):
    _assert_declined(_model_config(_ergo_config(**config_kwargs)), missed)


@pytest.mark.parametrize(
    "config_kwargs, missed",
    [
        (dict(num_attention_heads=62), "heads 62/8, shared 8192, first dense 32768"),
        (dict(num_key_value_heads=2), "heads 64/2, shared 8192, first dense 32768"),
        (dict(shared_intermediate_size=8190), "heads 64/8, shared 8190, first dense 32768"),
        (dict(first_dense_intermediate_size=32766), "heads 64/8, shared 8192, first dense 32766"),
    ],
    ids=["query-heads", "kv-heads", "shared-expert", "dense-block"],
)
def test_a_size_that_does_not_split_over_attention_tp_does_not_match(config_kwargs, missed):
    """The ModelCore gives each attention TP rank a whole share of the heads and the units."""
    config = _model_config(_ergo_config(**config_kwargs), **_TEP4)
    _assert_declined(config, missed + " over attention TP 4")


@pytest.mark.parametrize(
    "config_kwargs, missed",
    [
        (dict(global_attention_scale=0.5), "'global_attention_scale': 0.5"),
        (dict(moe_load_balance_strategy="sinkhorn"), "'moe_load_balance_strategy': 'sinkhorn'"),
        (dict(moe_expert_output_rms_norm=False), "'moe_expert_output_rms_norm': False"),
    ],
    ids=["global-attention-scale", "load-balance-strategy", "no-expert-output-norm"],
)
def test_an_architecture_option_off_its_default_does_not_match(config_kwargs, missed):
    """The ModelCore asserts these at construction, so the route declines them first."""
    _assert_declined(_model_config(_ergo_config(**config_kwargs)), missed)


def test_another_activation_dtype_does_not_match():
    """The checkpoint's projections are bf16, and the ModelCore declares its weights in the
    engine's dtype: another one would fail at the first weight it loads."""
    config = _model_config(_ergo_config())
    config.pretrained_config.torch_dtype = torch.float16
    _assert_declined(config, r"activation dtype torch\.float16")


def test_moe_cluster_parallelism_does_not_match():
    # A cluster split leaves one EP rank: the Mapping admits no other combination.
    mapping = dict(world_size=4, tp_size=4, moe_cluster_size=4, moe_tp_size=1, moe_ep_size=1)
    _assert_declined(_model_config(_ergo_config(), **mapping), "moe_cluster=4")


@pytest.mark.parametrize(
    "quantization_config, missed",
    [
        ({"quant_method": "mxfp8"}, "routed experts mxfp8"),
        ({"quant_method": "bitsandbytes"}, "routed experts bitsandbytes"),
        ({}, "routed experts unquantized"),
        (None, "routed experts unquantized"),
    ],
    ids=["mxfp8", "another-method", "no-method", "no-quantization-config"],
)
def test_another_expert_format_does_not_match(quantization_config, missed):
    """Only the MXFP4 release routes here; the MXFP8 and bf16 releases share its shape."""
    config = _model_config(_ergo_config(quantization_config=quantization_config))
    _assert_declined(config, missed)
