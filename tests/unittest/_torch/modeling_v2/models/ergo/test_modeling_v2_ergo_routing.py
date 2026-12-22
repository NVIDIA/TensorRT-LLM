# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo ModelCore routing, driven by synthetic configs on CPU.

The family has one ModelCore, ``ergo_mxfp4__sm_103__default``, and no built-in model. The
layouts it admits resolve to its class. Every other deployment is refused with a message
that names the fact that ruled it out: ``auto`` raises ``NoTarget`` because nothing else
can build the architecture, and ``require`` raises ``ValueError``.
"""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.configs import ErgoConfig
from tensorrt_llm._torch.distributed.ops import MNNVLAllReduce
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget, modeling_v2_resolve
from tensorrt_llm._utils import get_hf_rope_theta
from tensorrt_llm.llmapi.llm_args import (
    ColdPageQuantizationCompressionConfig,
    DSparkDecodingConfig,
    KvCacheConfig,
    LoadFormat,
    MoeConfig,
    MoeLoadBalancerConfig,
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


def _qualified(target) -> str:
    """``models.<family>.<dir>.modeling.<Class>`` for a resolved ModelCore class."""
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


@pytest.fixture(autouse=True)
def _on_sm103(monkeypatch):
    """Route as if this were a GB300, wherever the test actually runs."""
    monkeypatch.delenv("TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE", raising=False)
    monkeypatch.delenv("TRTLLM_KV_SWA_WARMUP", raising=False)
    monkeypatch.setattr(_router_index, "_RESOLVED_MODES", _router_index._RESOLVED_MODES.copy())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: _SM103)


@pytest.fixture
def standalone_dspark(tmp_path):
    """DSpark with a drafter checkpoint of its own: eight draft tokens a step.

    The config tells a standalone drafter from an embedded one by the files at the drafter's
    path, so the path is a directory of this test's own.
    """
    return DSparkDecodingConfig(max_draft_len=8, speculative_model=str(tmp_path))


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
        rope_theta=1000000.0,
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


def _model_config(
    pretrained_config,
    spec_config=None,
    kv_cache_quant_algo=None,
    max_num_tokens=8192,
    **mapping_kwargs,
):
    """The loaded config. The checkpoint declares no KV cache algorithm: a bf16 pool."""
    return ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**(mapping_kwargs or _TEP4)),
        spec_config=spec_config,
        quant_config=QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo),
        max_num_tokens=max_num_tokens,
    )


def _assert_declined(config, missed, **llm_kwargs):
    """No ModelCore takes ``config``, and both modes say why with ``missed``."""
    with pytest.raises(NoTarget, match=missed) as refusal:
        modeling_v2_resolve(config, _llm_args("auto", **llm_kwargs))
    assert "no built-in fallback" in str(refusal.value)
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(config, _llm_args("require", **llm_kwargs))


def _assert_setting_declined(config, missed, **settings):
    """As ``_assert_declined``, with ``settings`` placed on the validated arguments: the route
    reads them, and what else the arguments require of them is not under test."""
    for mode, error in (("auto", NoTarget), ("require", ValueError)):
        llm_args = _llm_args(mode).model_copy(update=settings)
        with pytest.raises(error, match=missed):
            modeling_v2_resolve(config, llm_args)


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
    for met in (
        "config shape",
        "routed experts",
        "KV cache",
        "ranks on",
        "max_attention_window",
        "max_num_tokens",
        "attn_backend",
        "lora_config",
    ):
        assert met not in stated


@pytest.mark.parametrize(
    "mapping_kwargs, missed",
    [
        (dict(world_size=2, tp_size=2, moe_ep_size=2, moe_tp_size=1), r"\b2 ranks on 1 node"),
        # Sixteen ranks inside two eight-GPU nodes is not a layout the ModelCore admits.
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
def test_another_layout_does_not_match(monkeypatch, mapping_kwargs, missed):
    # Sixteen ranks over two nodes are attention TP across nodes: without this the route
    # would ask the hardware for its NVLink domain before it gets to the layout.
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    _assert_declined(_model_config(_ergo_config(), **mapping_kwargs), missed)


def test_tep8_over_two_nodes_of_one_nvlink_domain_matches(monkeypatch):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), **_TEP8)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


def test_tep8_over_two_nodes_takes_the_largest_step_its_nvlink_workspace_holds(monkeypatch):
    """A MoE layer sums 2 x max_num_tokens rows, and the workspace states its size in a uint32."""
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), max_num_tokens=65408, **_TEP8)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


def test_tep8_over_two_nodes_with_a_step_past_its_nvlink_workspace_does_not_match(monkeypatch):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), max_num_tokens=65409, **_TEP8)
    _assert_declined(
        config,
        r"max_num_tokens 65409 under attention TP 8 across nodes \(at most 65408: .*"
        "enable_chunked_prefill",
    )


@pytest.mark.parametrize(
    "layout", [_TEP4, _TEP8_ONE_NODE, _DEP8, _DEP16], ids=["tep4", "tep8-one-node", "dep8", "dep16"]
)
def test_a_step_past_the_nvlink_workspace_matches_without_a_sum_across_nodes(monkeypatch, layout):
    """Inside one node and under attention DP no sum crosses the multi-node NVLink workspace."""
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    config = _model_config(_ergo_config(), max_num_tokens=65409, **layout)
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


def _embedded_dspark(drafter_dir):
    """DSpark whose drafter is the target checkpoint's own `mtp.*` weights.

    The config resolves the flag from the checkpoint's weight index; this sets the resolved
    value.
    """
    spec_config = DSparkDecodingConfig(max_draft_len=8, speculative_model=str(drafter_dir))
    spec_config.__dict__["draft_is_embedded_in_target"] = True
    return spec_config


def _confidence_scheduled_dspark(drafter_dir):
    """DSpark that picks how many draft tokens each step verifies."""
    return DSparkDecodingConfig(
        max_draft_len=8,
        speculative_model=str(drafter_dir),
        enable_confidence_scheduling=True,
        confidence_cost_table_path=str(drafter_dir / "cost_table.json"),
    )


@pytest.mark.parametrize(
    "spec_config, missed",
    [
        (_embedded_dspark, "a drafter embedded in the target checkpoint"),
        (_confidence_scheduled_dspark, "confidence scheduling"),
    ],
    ids=["embedded drafter", "confidence scheduling"],
)
def test_dspark_other_than_standalone_at_one_draft_length_does_not_match(
    tmp_path, spec_config, missed
):
    """A drafter inside the target checkpoint and a per-step draft length are not served, and
    the refusal says which of the two the deployment has. The drafter's path is this test's
    own, so what the config reads there is only what the case sets."""
    spec_config = spec_config(tmp_path)
    assert spec_config.spec_dec_mode.is_dspark()
    config = _model_config(_ergo_config(), spec_config=spec_config, **_TEP4)
    _assert_declined(config, f"speculative decoding DSparkDecodingConfig with {missed}")


def test_standalone_dspark_matches_under_attention_tp(standalone_dspark):
    config = _model_config(_ergo_config(), spec_config=standalone_dspark, **_TEP4)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


def test_standalone_dspark_matches_over_an_fp8_kv_cache(standalone_dspark):
    config = _model_config(_ergo_config(), spec_config=standalone_dspark, **_TEP4)
    llm_args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="fp8"))
    assert _qualified(modeling_v2_resolve(config, llm_args)) == _TARGET


def _paged_worker(tmp_path, mapping, *, context, overrides=None):
    spec = DSparkDecodingConfig(
        max_draft_len=8,
        block_size=8,
        speculative_model=str(tmp_path),
        use_rejection_sampling=True,
        rejection_sample_method="block",
        use_ancestral_draft_sampling=True,
    )
    cfg = _model_config(_ergo_config(), spec_config=spec, **({"gpus_per_node": 4} | mapping))
    opts = dict(
        model=_DUMMY_MODEL,
        cache_transceiver_config=dict(backend="NIXL", transceiver_runtime="PYTHON"),
        kv_cache_config=dict(
            tokens_per_block=32, enable_block_reuse=context, enable_partial_reuse=context
        ),
        disable_overlap_scheduler=context,
        prefill_cuda_graph_backend="breakable" if context else "disabled",
    )
    return cfg, TorchLlmArgs(**(opts | (overrides or {})))


@pytest.mark.parametrize("context", [True, False])
def test_paged_attention_dp_worker(tmp_path, monkeypatch, context):
    monkeypatch.setenv("TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE", "fp8")
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context" if context else "generation")
    cfg, args = _paged_worker(
        tmp_path,
        _DEP8 if context else _DEP16,
        context=context,
        overrides=dict(modeling_v2="require", prefill_cuda_graph_backend="disabled"),
    )
    cfg.max_batch_size = 32 if context else 12
    assert modeling_v2_resolve(cfg, args).__name__ == "ModelingV2ErgoPagedAttentionDP"
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation" if context else "context")
    with pytest.raises(ValueError, match="DEP8 context or DEP16 generation"):
        modeling_v2_resolve(cfg, args)


def test_load_policy_selects_only_the_requested_worker(tmp_path, monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__default import modeling

    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *_: True))
    cfg, args = _paged_worker(tmp_path, _TEP4, context=True)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "context")
    monkeypatch.setenv("TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE", "fp8")
    assert modeling_v2_resolve(cfg, args) is modeling.ModelingV2ErgoMxfp4Sm103Paged
    monkeypatch.setenv("TRTLLM_KV_SWA_WARMUP", "1")
    assert modeling_v2_resolve(cfg, args) is modeling.ModelingV2ErgoMxfp4Sm103PagedRecovery
    cfg, args = _paged_worker(tmp_path, _TEP8, context=False, overrides={"modeling_v2": "require"})
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    with pytest.raises(ValueError, match="recovery requires a context worker"):
        modeling_v2_resolve(cfg, args)
    monkeypatch.setenv("TRTLLM_KV_SWA_WARMUP", "0")
    assert modeling_v2_resolve(cfg, args) is modeling.ModelingV2ErgoMxfp4Sm103Paged
    monkeypatch.setenv("TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE", "auto")
    assert modeling_v2_resolve(cfg, args) is modeling.ModelingV2ErgoMxfp4Sm103Default


@pytest.mark.parametrize(
    ("dtype", "warmup", "role", "overrides", "why"),
    [
        ("auto", "1", "context", {}, "requires global-only"),
        ("nvfp4", "0", "context", {}, "GLOBAL_KV_CACHE_DTYPE"),
        (
            "fp8",
            "0",
            "context",
            {"model_kwargs": {"global_kv_cache_dtype": "bf16"}},
            "cannot be combined",
        ),
        (
            "auto",
            "0",
            "context",
            {"model_kwargs": {"global_kv_cache_dtype": "fp8"}},
            "cannot be combined",
        ),
        ("fp8", "2", "context", {}, "KV_SWA_WARMUP"),
        ("fp8", "0", "generation", {}, "TP4 breakable context"),
        ("fp8", "0", "context", {"cache_transceiver_config": None}, "disaggregated Python NIXL"),
        ("fp8", "0", "context", {"kv_cache_config": {"dtype": "fp8"}}, "BF16 queries and KV only"),
        (
            "fp8",
            "1",
            "context",
            {"kv_cache_config": {"enable_block_reuse": False}},
            "partial block reuse",
        ),
    ],
)
def test_explicit_cache_policy_refuses_incompatible_deployment(
    tmp_path, monkeypatch, dtype, warmup, role, overrides, why
):
    monkeypatch.setenv("TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE", dtype)
    monkeypatch.setenv("TRTLLM_KV_SWA_WARMUP", warmup)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", role)
    cfg, args = _paged_worker(tmp_path, _TEP4, context=True, overrides=overrides)
    with pytest.raises(NoTarget, match=why):
        modeling_v2_resolve(cfg, args)


def test_standalone_dspark_matches_under_attention_dp(standalone_dspark):
    """Under attention DP every rank drafts and verifies its own requests."""
    config = _model_config(_ergo_config(), spec_config=standalone_dspark, **_DEP4)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TARGET


def test_breakable_prefill_routes_only_two_tray_dspark(standalone_dspark, monkeypatch) -> None:
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    args = _llm_args("require", prefill_cuda_graph_backend="breakable")
    config = _model_config(_ergo_config(), spec_config=standalone_dspark, **_TEP8)
    assert modeling_v2_resolve(config, args).__name__ == "ModelingV2ErgoBreakablePrefill"
    _assert_declined(
        config,
        "BF16 queries and KV only",
        prefill_cuda_graph_backend="breakable",
        kv_cache_config=KvCacheConfig(dtype="fp8"),
    )
    for layout, spec in (
        (_DEP8, standalone_dspark),
        (_TEP8_ONE_NODE, standalone_dspark),
        (_TEP8, None),
    ):
        _assert_declined(
            _model_config(_ergo_config(), spec_config=spec, **layout),
            "does not support prefill_cuda_graph_backend='breakable'",
            prefill_cuda_graph_backend="breakable",
        )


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
    "windows, max_seq_len",
    [
        (None, 32768),
        ([32768], 32768),
        ([512, 512, 512, 32768], 32768),
        ([65536], 32768),
        ([256], 256),
    ],
    ids=["unset", "every-key", "the-layers-own-windows", "past-the-full-length", "short-context"],
)
def test_attention_windows_that_keep_every_attended_key_match(windows, max_seq_len):
    """Unset, the KV cache keeps what each layer attends over. A list is repeated over the
    layers and clamped to ``max_seq_len``; it is admitted when no layer keeps fewer keys."""
    config = _model_config(_ergo_config(), **_TEP4)
    llm_args = _llm_args(
        "require",
        max_seq_len=max_seq_len,
        kv_cache_config=KvCacheConfig(max_attention_window=windows),
    )
    assert _qualified(modeling_v2_resolve(config, llm_args)) == _TARGET


@pytest.mark.parametrize(
    "windows, max_seq_len",
    [
        # Every fourth layer attends over every key.
        ([8192], 32768),
        # The other layers attend over 512 keys.
        ([256, 256, 256, 32768], 32768),
        # The list starts at layer 0, and the first global layer is layer 3.
        ([32768, 512, 512, 512], 32768),
        # Neither the arguments nor the config state a full length to compare with.
        ([512, 512, 512, 32768], None),
    ],
    ids=["global-layers-short", "local-layers-short", "pattern-shifted", "no-full-length"],
)
def test_attention_windows_that_keep_too_few_keys_do_not_match(windows, max_seq_len):
    """The ModelCore attends over its own windows whatever the list says, so a layer whose
    list entry keeps fewer keys would read released pages."""
    config = _model_config(_ergo_config(), **_TEP4)
    _assert_declined(
        config,
        rf"kv_cache_config\.max_attention_window=\[{', '.join(map(str, windows))}\] "
        rf"with max_seq_len {max_seq_len}",
        max_seq_len=max_seq_len,
        kv_cache_config=KvCacheConfig(max_attention_window=windows),
    )


def test_layer_types_that_keep_fewer_keys_than_the_attention_pattern_do_not_match():
    """Without a list the KV cache keeps the window of each layer's ``layer_types`` entry, and
    the ModelCore attends by ``global_attention_every_n_layers``. A config.json whose own
    ``layer_types`` put the global layer first leaves layer 3, a global layer of the
    ModelCore, 512 keys."""
    shifted = ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention"]
    config = _model_config(_ergo_config(layer_types=shifted * 16, sliding_window=512), **_TEP4)
    _assert_declined(
        config,
        r"max_attention_window unset, the config's layer_types with sliding_window 512 "
        r".*: layer 3 keeps 512 keys",
    )


@pytest.mark.parametrize(
    "settings, missed",
    [
        (dict(attn_backend="FLASHINFER"), "attn_backend FLASHINFER"),
        (
            dict(moe_config=MoeConfig().model_copy(update=dict(backend="TRTLLM"))),
            "moe_config.backend TRTLLM",
        ),
        (
            dict(moe_config=MoeConfig().model_copy(update=dict(max_num_tokens=1024))),
            "moe_config.max_num_tokens 1024",
        ),
        (dict(allreduce_strategy="NCCL"), "allreduce_strategy NCCL"),
        (dict(lora_config=object()), "lora_config"),
        (dict(enable_return_routed_experts=True), "enable_return_routed_experts"),
        (dict(kv_connector_config=object()), "kv_connector_config"),
        (
            dict(
                kv_cache_compression_config=ColdPageQuantizationCompressionConfig(
                    quant="turboquant", mixed_precision_last_n=256
                )
            ),
            r"mixed_precision_first_n/last_n=\(0, 256\)",
        ),
        (dict(load_format=LoadFormat.DUMMY), "load_format DUMMY"),
        (
            dict(sparse_attention_config=SimpleNamespace(algorithm="skip_softmax")),
            "sparse_attention_config skip_softmax",
        ),
        (
            dict(moe_config=MoeConfig().model_copy(update=dict(load_balancer=object()))),
            r"moe_config.load_balancer \(unset",
        ),
    ],
    ids=[
        "attention-backend",
        "moe-backend",
        "moe-max-num-tokens",
        "allreduce-strategy",
        "lora",
        "routed-experts",
        "kv-connector",
        "mixed-precision-kv",
        "dummy-weights",
        "sparse-attention",
        "expert-load-balancer",
    ],
)
def test_an_engine_setting_the_modelcore_does_not_read_does_not_match(settings, missed):
    """The ModelCore runs its own attention, routed experts and sums: a setting that asks for
    another, or for a feature it has no code for, is declined instead of ignored."""
    _assert_setting_declined(_model_config(_ergo_config()), missed, **settings)


@pytest.mark.parametrize(
    "config_kwargs, missed",
    [
        (dict(num_hidden_layers=48), r"config shape \(48, 8192, 256\)"),
        (dict(hidden_size=4096), r"config shape \(64, 4096, 256\)"),
        (dict(num_experts=128), r"config shape \(64, 8192, 128\)"),
        (dict(num_experts=None), r"config shape \(64, 8192, None\)"),
        # The router kernel ranks 256 experts and writes at most 256 picks.
        (dict(num_experts_per_tok=257), r"num_experts_per_tok 257 \(8 only\)"),
        (dict(num_experts_per_tok=0), r"num_experts_per_tok 0 \(8 only\)"),
        # Within the kernel's range, but not a size the ops are certified at.
        (dict(num_experts_per_tok=16), r"num_experts_per_tok 16 \(8 only\)"),
        (dict(num_experts_per_tok=None), r"num_experts_per_tok None \(8 only\)"),
        # The q/k norm kernel takes a power-of-two head width.
        (dict(head_dim=96), r"head_dim 96 \(64, 128 or 256\)"),
        # A power of two that `fused_qk_norm_rope` has no kernel for.
        (dict(head_dim=32), r"head_dim 32 \(64, 128 or 256\)"),
        # A float of a served value fails later, where a tensor is sized by it.
        (dict(num_experts_per_tok=8.0), r"num_experts_per_tok 8\.0 \(8 only\)"),
        (dict(head_dim=128.0), r"head_dim 128\.0 \(64, 128 or 256\)"),
        (dict(hidden_size=8192.0), r"config shape \(64, 8192\.0, 256\)"),
        # The ModelCore rotates by `rope_theta` alone. The config mirrors either field into the
        # other, so the refusal names both.
        (
            dict(rope_scaling=dict(rope_type="linear", factor=2.0)),
            r"rope \{.*'linear'.*\(no scaling",
        ),
        (
            dict(rope_parameters=dict(rope_type="linear", factor=2.0)),
            r"rope \{.*'linear'.*\(no scaling",
        ),
        (dict(rope_parameters=dict(rope_type="default", factor=2.0)), r"rope \{.*'factor': 2\.0"),
        # One base rotates every layer, so the settings of a layer type are checked too.
        (
            dict(rope_parameters=dict(sliding_attention=dict(rope_type="linear", factor=2.0))),
            r"rope \{.*'sliding_attention'.*\(no scaling",
        ),
        (dict(rope_theta=None), r"rope_theta None \(a positive rope_theta"),
    ],
    ids=[
        "other-depth",
        "other-width",
        "other-expert-count",
        "no-experts",
        "more-picks-than-experts",
        "no-picks",
        "other-pick-count",
        "pick-count-unset",
        "head-width-not-a-power-of-two",
        "head-width-without-a-rope-kernel",
        "float-pick-count",
        "float-head-width",
        "float-width",
        "linear-rope-scaling",
        "linear-rope-parameters",
        "default-rope-with-a-factor",
        "linear-rope-for-a-layer-type",
        "no-rope-base",
    ],
)
def test_another_shape_does_not_match(config_kwargs, missed):
    _assert_declined(_model_config(_ergo_config(**config_kwargs)), missed)


@pytest.mark.parametrize(
    "config_kwargs, theta",
    [
        (dict(), 1000000.0),
        # Transformers 5 moves the base into `rope_parameters` once the config holds a rope dict.
        (dict(rope_theta=500000, rope_scaling=dict(rope_type="default", factor=1.0)), 500000.0),
        (
            dict(rope_theta=None, rope_parameters=dict(rope_type="default", rope_theta=500000.0)),
            500000.0,
        ),
    ],
    ids=["rope-theta-alone", "rope-scaling-of-one", "base-in-rope-parameters"],
)
def test_a_rope_field_that_scales_nothing_matches(config_kwargs, theta):
    """The route takes the config, and the base the ModelCore reads from it is the declared one."""
    config = _model_config(_ergo_config(**config_kwargs))
    assert _qualified(modeling_v2_resolve(config, _llm_args())) == _TARGET
    assert get_hf_rope_theta(config.pretrained_config) == theta


@pytest.mark.parametrize(
    "config_kwargs, missed",
    [
        (
            dict(num_attention_heads=62),
            "heads 62/8, shared 8192, first dense 32768 over attention TP 4",
        ),
        (
            dict(num_key_value_heads=2),
            "heads 64/2, shared 8192, first dense 32768 over attention TP 4",
        ),
        (
            dict(shared_intermediate_size=8190),
            "heads 64/8, shared 8190, first dense 32768 over attention TP 4",
        ),
        (
            dict(first_dense_intermediate_size=32766),
            "heads 64/8, shared 8192, first dense 32766 over attention TP 4",
        ),
        # Both counts split over TP 4, but a rank's 6 query heads are not a multiple of its 4
        # KV heads.
        (dict(num_attention_heads=24, num_key_value_heads=16), "query heads 24 on KV heads 16"),
        (dict(num_key_value_heads=0), "query heads 64 on KV heads 0"),
    ],
    ids=[
        "query-heads",
        "kv-heads",
        "shared-expert",
        "dense-block",
        "query-heads-not-a-multiple-of-kv-heads",
        "no-kv-heads",
    ],
)
def test_heads_or_units_a_rank_cannot_hold_whole_do_not_match(config_kwargs, missed):
    """The ModelCore gives each attention TP rank a whole share of the heads and the units,
    and each KV head a whole number of query heads."""
    config = _model_config(_ergo_config(**config_kwargs), **_TEP4)
    _assert_declined(config, missed)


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


@pytest.mark.parametrize(("rank", "breakable"), [(0, False), (7, False), (0, True)])
def test_static_replica_ring_routes_before_loading(standalone_dspark, monkeypatch, rank, breakable):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    cfg = _model_config(
        _ergo_config(),
        spec_config=standalone_dspark if breakable else None,
        **dict(_TEP8, rank=rank),
    )
    slots = [32 * block + n for r in range(8) for block in (r, (r - 1) % 8) for n in range(32)]
    placement = MoeLoadBalancerConfig(
        num_slots=512, initial_global_assignments={i: slots for i in range(1, 64)}
    )
    early = _llm_args("require", moe_config=MoeConfig(load_balancer=placement))
    assert _qualified(modeling_v2_resolve(cfg, early)) == _TARGET
    cfg.moe_load_balancer = placement
    if breakable:
        args = _llm_args("require", prefill_cuda_graph_backend="breakable")
        assert modeling_v2_resolve(cfg, args).__name__ == "ModelingV2ErgoBreakablePrefill"
    else:
        assert _qualified(modeling_v2_resolve(cfg, _llm_args("require"))) == _TARGET


@pytest.mark.parametrize(
    "case,missed",
    [
        ("no-placement", "explicit"),
        ("online", "static"),
        ("wrong-order", "left neighbor"),
        ("missing-layer", "each routed layer"),
        ("attention-dp", "attention TP8"),
    ],
)
def test_static_replica_ring_refuses_unsupported_placement(monkeypatch, case, missed):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    cfg = _model_config(_ergo_config(), **(_DEP8 if case == "attention-dp" else _TEP8))
    slots = [32 * block + n for r in range(8) for block in (r, (r - 1) % 8) for n in range(32)]
    placements = {i: slots for i in range(1, 64)}
    if case == "wrong-order":
        placements[63] = list(reversed(slots))
    if case == "missing-layer":
        placements.pop(63)
    cfg.moe_load_balancer = MoeLoadBalancerConfig(
        num_slots=512,
        initial_global_assignments=None if case == "no-placement" else placements,
        layer_updates_per_iter=int(case == "online"),
    )
    _assert_declined(cfg, missed)


def test_mixed_global_storage_requires_qualified_tep_layout(standalone_dspark, monkeypatch):
    monkeypatch.setattr(MNNVLAllReduce, "is_mnnvl", staticmethod(lambda *a, **k: True))
    spec = standalone_dspark.model_copy(update={"attention_backend": "TRTLLM"})
    config = _model_config(_ergo_config(), spec_config=spec, **_TEP8)
    common = dict(prefill_cuda_graph_backend="breakable", attn_backend="TRTLLM")
    assert (
        modeling_v2_resolve(config, _llm_args("require", **common)).__name__
        == "ModelingV2ErgoBreakablePrefill"
    )
    monkeypatch.setenv("TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE", "fp8")
    args = common
    assert (
        modeling_v2_resolve(config, _llm_args("require", **args)).__name__
        == "ModelingV2ErgoMixedGlobalKV"
    )
    tep16 = _model_config(
        _ergo_config(), spec_config=spec, **dict(_DEP16, enable_attention_dp=False)
    )
    assert (
        modeling_v2_resolve(tep16, _llm_args("require", **args)).__name__
        == "ModelingV2ErgoMixedGlobalKV"
    )
    with monkeypatch.context() as env:
        env.setenv("TRTLLM_KV_SWA_WARMUP", "1")
        _assert_declined(tep16, "recovery requires a context worker", **args)
    _assert_declined(
        config,
        "fixed pool sizes",
        **args,
        kv_cache_config=KvCacheConfig(enable_kv_pool_rebalance=True),
    )
    # First/last token counts select no storage format when the cache dtype is auto.
    auto = KvCacheConfig(dtype="auto", mixed_precision_first_n=32, mixed_precision_last_n=64)
    assert (
        modeling_v2_resolve(config, _llm_args("require", **args, kv_cache_config=auto)).__name__
        == "ModelingV2ErgoMixedGlobalKV"
    )
    _assert_declined(
        config, "global_kv_cache_dtype", **common, model_kwargs={"global_kv_cache_dtype": "fp4"}
    )
    _assert_declined(
        config, "global FP8 KV requires", **args, kv_cache_config=KvCacheConfig(dtype="fp8")
    )
    _assert_declined(
        config, "global FP8 KV requires", **args, kv_cache_config=KvCacheConfig(tokens_per_block=64)
    )
    single_tray = _model_config(_ergo_config(), spec_config=spec, **_TEP4)
    assert (
        modeling_v2_resolve(single_tray, _llm_args("require", **args)).__name__
        == "ModelingV2ErgoMixedGlobalKV"
    )
    _assert_declined(
        _model_config(_ergo_config(), spec_config=spec, **_DEP4), "global FP8 KV requires", **args
    )
