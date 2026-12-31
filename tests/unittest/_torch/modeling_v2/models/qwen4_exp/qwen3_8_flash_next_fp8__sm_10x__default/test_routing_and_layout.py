# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next-FP8 target: routing and deployment checks, each rank's share of the
core (on the meta device) and the per-rank KV / recurrent pool layout."""

from dataclasses import replace
from unittest import mock

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import _router_index
from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs, ple_host_table, routing
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default import (  # noqa: E501
    weights as W,
)
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.llmapi.llm_args import (
    KvCacheConfig,
    MoeConfig,
    MTPDecodingConfig,
    MultimodalConfig,
    MultimodalEncoderCudaGraphConfig,
    NGramDecodingConfig,
    TorchLlmArgs,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


def _vision_graph(patches: int) -> MultimodalConfig:
    return MultimodalConfig(
        encoder_cuda_graph={"vision": MultimodalEncoderCudaGraphConfig(buckets=[(patches, 8)])}
    )


# ------------------------------------------------------------------ the members ---

NUM_LAYERS = 48

#: The seven members; tp2 and tp4 leave the experts to Mapping's default split (the TP size).
MEMBERS = {
    "tp1": dict(world_size=1, tp_size=1),
    "tp2": dict(world_size=2, tp_size=2),
    "tep2": dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2),
    "dep2": dict(world_size=2, tp_size=2, moe_tp_size=1, moe_ep_size=2, enable_attention_dp=True),
    "tp4": dict(world_size=4, tp_size=4),
    "tep4": dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4),
    "dep4": dict(world_size=4, tp_size=4, moe_tp_size=1, moe_ep_size=4, enable_attention_dp=True),
}

# Eight ranks over two nodes of four GPUs at attention DP.
_DEP8 = dict(
    world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8, enable_attention_dp=True, gpus_per_node=4
)

_RANKS = [(m, r) for m, layout in MEMBERS.items() for r in range(layout["world_size"])]
#: The last rank of one member per attention layout: one rank, TP2, TP4, attention DP.
LAYOUT_RANKS = [("tp1", 0), ("tp2", 1), ("tp4", 3), ("dep4", 3)]


def _mapping(member: str, rank: int) -> Mapping:
    return Mapping(rank=rank, gpus_per_node=4, pp_size=1, **MEMBERS[member])


def _world(member: str) -> int:
    return MEMBERS[member]["world_size"]


_needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# --------------------------------------------------------------------- routing ---

_DUMMY_MODEL = "/tmp/dummy_model"
_ARCH = "Qwen4ExpForConditionalGeneration"
_TARGET = (
    "models.qwen4_exp.qwen3_8_flash_next_fp8__sm_10x__default.modeling."
    "Qwen38FlashNextFp8Sm10xDefaultForConditionalGenerationV2"
)
_NVFP4_DEFAULT_TARGET = (
    "models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.modeling."
    "Qwen38FlashNextNvfp4Sm10xDefaultForConditionalGenerationV2"
)

# The quantization the engine resolves for the FP8 (128x128 blocks) and the NVFP4 exports.
_FP8 = QuantAlgo.FP8_BLOCK_SCALES
_NVFP4 = QuantAlgo.MIXED_PRECISION


def _qualified(target) -> str:
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


@pytest.fixture
def on_sm103(monkeypatch):
    """Route as if on a GB300, with the GDN cached replay at its default (on)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY", raising=False)
    for env in (
        "TRTLLM_USE_GDN_FLASHINFER_REPLAY",
        M.MOE_COMM_METHOD_ENV,
        M.ROWTILE_SCRATCH_GROUPS_ENV,
        W.MOE_TPB_ENV,
        ple_host_table.PLE_HOST_TABLE_ENV,
        "FORCE_DETERMINISTIC",
        "FORCE_MOE_KERNEL_DETERMINISTIC",
    ):
        monkeypatch.delenv(env, raising=False)


def _llm_args(mode="auto", **kwargs) -> TorchLlmArgs:
    return TorchLlmArgs(model=_DUMMY_MODEL, modeling_v2=mode, **kwargs)


# The checkpoint's `mtp` block.
_MTP_BLOCK = dict(
    hybrid=True,
    layer_types=["full_attention"],
    mtp_use_hidden_state_from_layer=None,
    num_hidden_layers=1,
    rope_theta=10000000,
)


def _qwen4_exp_config(text_overrides=None, composite_overrides=None, **vision_overrides):
    """Qwen3.8-Flash-Next's normalized composite config (the FP8 and NVFP4 exports alike)."""
    text = dict(
        num_hidden_layers=48,
        hidden_size=2560,
        num_experts=512,
        num_attention_heads=24,
        linear_num_value_heads=48,
        vocab_size=248320,
        # The settings the target pins (`modeling._TEXT_SETTINGS`), as the normalized config
        # carries them: rope theta and partial factor flattened to the top level.
        norm_topk_prob=True,
        num_experts_per_tok=10,
        hidden_act="silu",
        num_key_value_heads=2,
        head_dim=256,
        attention_bias=False,
        output_gate_type="sigmoid",
        tie_word_embeddings=False,
        rope_theta=10000000,
        partial_rotary_factor=0.25,
        rope_scaling=dict(type="mrope", mrope_section=[11, 11, 10], mrope_interleaved=True),
        max_position_embeddings=262144,
        mtp=dict(_MTP_BLOCK),
        mtp_num_hidden_layers=1,
        mtp_use_dedicated_embeddings=False,
    )
    text.update(text_overrides or {})
    vision = dict(
        depth=27,
        hidden_size=1152,
        num_heads=16,
        spatial_merge_size=2,
        out_hidden_size=2560,
        num_position_embeddings=2304,
        deepstack_visual_indexes=[],
        hidden_act="gelu_pytorch_tanh",
    )
    vision.update(vision_overrides)
    return PretrainedConfig(
        architectures=[_ARCH],
        text_config=PretrainedConfig(**text),
        vision_config=PretrainedConfig(**vision),
        **(composite_overrides or {}),
    )


def _routed_config(
    member=None, spec_config=None, pretrained_config=None, quant_algo=_FP8, **mapping_kwargs
) -> ModelConfig:
    if member is not None:
        mapping_kwargs = dict(MEMBERS[member], **mapping_kwargs)
    return ModelConfig(
        pretrained_config=pretrained_config or _qwen4_exp_config(),
        mapping=Mapping(**mapping_kwargs),
        spec_config=spec_config,
        quant_config=QuantConfig(quant_algo=quant_algo, kv_cache_quant_algo=None),
    )


def _admitted(config, **llm_args_kwargs) -> None:
    for mode in ("auto", "require"):
        target = modeling_v2_resolve(config, _llm_args(mode, **llm_args_kwargs))
        assert target is not None and _qualified(target) == _TARGET, mode


def _mtp_with(**attributes):
    """Sets post-load MTP fields directly: the constructor would remap or recompute them."""
    config = MTPDecodingConfig(max_draft_len=3)
    for name, value in attributes.items():
        setattr(config, name, value)
    return config


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "member, parallel",
    [
        ("tp1", dict(tensor_parallel_size=1, moe_expert_parallel_size=1)),
        ("tp2", dict(tensor_parallel_size=2, moe_expert_parallel_size=1)),
        ("tep2", dict(tensor_parallel_size=2, moe_expert_parallel_size=2)),
        (
            "dep2",
            dict(tensor_parallel_size=2, moe_expert_parallel_size=2, enable_attention_dp=True),
        ),
        ("tp4", dict(tensor_parallel_size=4)),
        ("tep4", dict(tensor_parallel_size=4, moe_expert_parallel_size=4)),
        (
            "dep4",
            dict(tensor_parallel_size=4, moe_expert_parallel_size=4, enable_attention_dp=True),
        ),
    ],
)
def test_each_member_is_admitted_as_the_llm_api_spells_it(on_sm103, member, parallel, monkeypatch):
    """Each member's LLM API spelling builds its mapping and is admitted. The node size is pinned:
    inferred from one visible GPU, a multi-rank world would span nodes, which `layout` declines."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    mapping = _llm_args(gpus_per_node=4, **parallel).parallel_config.to_mapping()
    assert routing.layout(mapping) == member
    _admitted(_routed_config(member))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "member, spec_config, llm_args_kwargs",
    [
        ("tp1", MTPDecodingConfig(max_draft_len=1), {}),
        ("tep2", MTPDecodingConfig(max_draft_len=7), dict(prefill_cuda_graph_backend="breakable")),
        (
            "tep4",
            MTPDecodingConfig(max_draft_len=3),
            dict(kv_cache_config=KvCacheConfig(dtype="fp8")),
        ),
        (
            "dep4",
            MTPDecodingConfig(max_draft_len=3),
            dict(kv_cache_config=KvCacheConfig(dtype="nvfp4")),
        ),
        ("tp4", None, dict(kv_cache_config=KvCacheConfig(mamba_ssm_cache_dtype="bfloat16"))),
        # A window of the full length, max_seq_len unset (inferred from max_position_embeddings).
        ("tep4", None, dict(kv_cache_config=KvCacheConfig(max_attention_window=[262144]))),
        ("tep4", None, dict(multimodal_config=_vision_graph(32767))),
        ("tep4", None, dict(multimodal_config=_vision_graph(32768), disable_mm_encoder=True)),
    ],
    ids=[
        "tp1-mtp1",
        "tep2-mtp7-breakable",
        "tep4-mtp3-fp8-kv",
        "dep4-mtp3-nvfp4-kv",
        "tp4-bf16-state",
        "tep4-full-window",
        "vision-graph-at-limit",
        "vision-graph-disabled-encoder",
    ],
)
def test_the_engine_choices_the_target_runs_are_admitted(
    on_sm103, member, spec_config, llm_args_kwargs
):
    config = _routed_config(member, spec_config)
    config.multimodal_config = llm_args_kwargs.get("multimodal_config")
    config.disable_mm_encoder = llm_args_kwargs.get("disable_mm_encoder", False)
    _admitted(config, **llm_args_kwargs)


_MTP3 = MTPDecodingConfig(max_draft_len=3)


@pytest.mark.cpu_only
@pytest.mark.parametrize("gpu", sorted(archs.SERVED))
def test_every_layout_is_admitted_on_every_served_gpu(on_sm103, monkeypatch, gpu):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: gpu)
    for member in MEMBERS:
        _admitted(_routed_config(member))
    for spec_config in (None, _MTP3):
        config = _routed_config(spec_config=spec_config, **_DEP8)
        assert routing.layout(config.mapping) == "dep8"
        _admitted(config, kv_cache_config=KvCacheConfig(mamba_ssm_cache_dtype="bfloat16"))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "config_kwargs, llm_args_kwargs, match",
    [
        (dict(member="dep4"), dict(prefill_cuda_graph_backend="breakable"), "breakable"),
        (dict(member="tep4"), dict(prefill_cuda_graph_backend="piecewise"), "piecewise"),
        (
            dict(member="tep4", spec_config=_MTP3),
            dict(kv_cache_config=KvCacheConfig(mamba_ssm_cache_dtype="float32")),
            "recurrent-state cache",
        ),
        (dict(member="tep4"), dict(kv_cache_config=KvCacheConfig(dtype="fp8_ds_mla")), "KV cache"),
        (
            dict(
                member="tep4",
                spec_config=NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2),
            ),
            {},
            "one-model MTP-Eagle",
        ),
        (
            dict(member="tep4", spec_config=MTPDecodingConfig(max_draft_len=8)),
            {},
            "max_draft_len=8",
        ),
        (
            dict(member="tep4", spec_config=_mtp_with(max_total_draft_tokens=5)),
            {},
            "linear chain",
        ),
        (
            dict(
                member="tp1",
                spec_config=MTPDecodingConfig(max_draft_len=3, draft_len_schedule={4: 3, 8: 0}),
            ),
            {},
            "draft length",
        ),
        (dict(world_size=2, tp_size=1, pp_size=2), {}, "the qwen4_exp targets serve"),
        (dict(MEMBERS["tep4"], gpus_per_node=2), {}, "the qwen4_exp targets serve"),
        (dict(MEMBERS["dep4"], enable_lm_head_tp_in_adp=True), {}, "the qwen4_exp targets serve"),
        (
            dict(world_size=8, tp_size=8, moe_tp_size=1, moe_ep_size=8),
            {},
            "the qwen4_exp targets serve",
        ),
        (
            dict(member="tep4", pretrained_config=_qwen4_exp_config(dict(num_hidden_layers=60))),
            {},
            "text shape",
        ),
        (
            dict(
                member="tep4",
                pretrained_config=_qwen4_exp_config(composite_overrides=dict(dtype="float16")),
            ),
            {},
            "torch.float16",
        ),
        (
            dict(member="tep4", pretrained_config=_qwen4_exp_config(dict(norm_topk_prob=False))),
            {},
            "'norm_topk_prob'",
        ),
        (
            dict(member="tep4", pretrained_config=_qwen4_exp_config(dict(rope_theta=1e6))),
            {},
            "'rope_theta'",
        ),
        (
            dict(
                member="tep4",
                pretrained_config=_qwen4_exp_config(
                    dict(mtp=dict(_MTP_BLOCK, layer_types=["linear_attention"]))
                ),
            ),
            {},
            "'mtp.layer_types'",
        ),
        (
            dict(member="tep4"),
            dict(max_seq_len=8192, kv_cache_config=KvCacheConfig(max_attention_window=[4096])),
            "sliding window",
        ),
        (
            dict(member="tep4"),
            dict(kv_cache_config=KvCacheConfig(max_attention_window=[32768])),
            "sliding window",
        ),
        (
            dict(member="tep4"),
            dict(moe_config=MoeConfig(load_balancer={"num_slots": 512})),
            r"load_balancer \(EPLB\)",
        ),
        (
            dict(member="tep4"),
            dict(
                multimodal_config=MultimodalConfig(encoder_attention_backend={"vision": "VANILLA"})
            ),
            "vision encoder's attention backend cannot be changed",
        ),
        (
            dict(member="tep4"),
            dict(multimodal_config=_vision_graph(32768)),
            r"multimodal_config\.encoder_cuda_graph\.vision\.buckets.*\(32768, 8\).*32767",
        ),
    ],
    ids=[
        "dep4-breakable",
        "piecewise",
        "fp32-state",
        "kv-algorithm",
        "ngram",
        "draft8",
        "max-total-draft",
        "runtime-draft-length",
        "pp2",
        "two-nodes",
        "dep4-lm-head-tp",
        "tep8",
        "text-shape",
        "fp16-model",
        "other-routing-setting",
        "other-rope-theta",
        "other-mtp-layer",
        "sliding-window",
        "sliding-window-inferred-max-seq-len",
        "eplb",
        "fixed-vision-backend",
        "vision-graph-over-limit",
    ],
)
def test_what_the_target_does_not_run_declines(on_sm103, config_kwargs, llm_args_kwargs, match):
    """``auto`` falls back to the built-in model and ``require`` says why, once per reason."""
    args = _llm_args("auto", **llm_args_kwargs)
    config = _routed_config(**config_kwargs)
    config.multimodal_config = args.multimodal_config
    assert modeling_v2_resolve(config, args) is None
    with pytest.raises(ValueError, match=match):
        modeling_v2_resolve(config, _llm_args("require", **llm_args_kwargs))


@pytest.mark.cpu_only
def test_another_moe_backend_or_gpu_or_no_gdn_replay_declines(on_sm103, monkeypatch):
    """The engine choices read off the `ModelConfig` or the process rather than `TorchLlmArgs`."""
    config = replace(_routed_config("tep4"), moe_backend_requested="CUTLASS")
    with pytest.raises(ValueError, match="moe_config.backend"):
        modeling_v2_resolve(config, _llm_args("require"))
    monkeypatch.setenv("TRTLLM_USE_GDN_REPLAY", "0")
    with pytest.raises(ValueError, match="TRTLLM_USE_GDN_REPLAY=0"):
        modeling_v2_resolve(_routed_config("tep4", _MTP3), _llm_args("require"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    with pytest.raises(ValueError, match=r"compute capability \(10, 0\)"):
        modeling_v2_resolve(_routed_config("tep4"), _llm_args("require"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 3))
    monkeypatch.delenv("TRTLLM_USE_GDN_REPLAY")
    monkeypatch.setenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY", "1")
    with pytest.raises(ValueError, match="TRTLLM_USE_GDN_FLASHINFER_REPLAY"):
        modeling_v2_resolve(_routed_config("tep4", _MTP3), _llm_args("require"))
    monkeypatch.delenv("TRTLLM_USE_GDN_FLASHINFER_REPLAY")
    # Attention TP has no MoE round trip: the stock override is ignored there, as the stock
    # factory ignores it.
    for method in ("nvlink_one_sided", "NVLINK_TWO_SIDED"):
        monkeypatch.setenv(M.MOE_COMM_METHOD_ENV, method)
        for member in ("tp2", "tep4"):
            _admitted(_routed_config(member))
    # An attention-DP all-to-all MoE the deployment cannot run: no MNNVL.
    monkeypatch.setenv(M.MOE_COMM_METHOD_ENV, "nvlink_one_sided")
    with mock.patch(
        "tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided.NVLinkOneSided"
        ".is_platform_supported",
        return_value=False,
    ):
        config = _routed_config("dep4")
        assert modeling_v2_resolve(config, _llm_args("auto")) is None
        with pytest.raises(ValueError, match=f"{M.MOE_COMM_METHOD_ENV}=NVLINK_ONE_SIDED at dep4"):
            modeling_v2_resolve(config, _llm_args("require"))
    # A stock method the target does not run declines rather than routing as the default.
    monkeypatch.setenv(M.MOE_COMM_METHOD_ENV, "NVLINK_TWO_SIDED")
    with pytest.raises(ValueError, match=f"{M.MOE_COMM_METHOD_ENV}=NVLINK_TWO_SIDED at dep4"):
        modeling_v2_resolve(_routed_config("dep4"), _llm_args("require"))
    # `ALLGATHER`, in any case, is the default round trip.
    for nvfp4_only in ("dep16", "dep32"):
        with pytest.raises(M.NoTarget, match=f"{nvfp4_only} is served by the NVFP4 target only"):
            M.ModelingV2Qwen38FlashNextFp8Sm10xDefault.check_deployment(
                _routed_config("dep4"), _llm_args("require"), nvfp4_only
            )
    monkeypatch.setenv(M.MOE_COMM_METHOD_ENV, "allgather")
    _admitted(_routed_config("dep4"))
    monkeypatch.delenv(M.MOE_COMM_METHOD_ENV)
    monkeypatch.setenv(W.MOE_TPB_ENV, "1")
    with pytest.raises(ValueError, match=f"{W.MOE_TPB_ENV}='1': expected rr"):
        modeling_v2_resolve(_routed_config("tep4"), _llm_args("auto"))
    monkeypatch.delenv(W.MOE_TPB_ENV)
    monkeypatch.setenv(ple_host_table.PLE_HOST_TABLE_ENV, "nodes")
    with pytest.raises(ValueError, match=f"{ple_host_table.PLE_HOST_TABLE_ENV}='nodes': expected"):
        modeling_v2_resolve(_routed_config("tep4"), _llm_args("auto"))
    monkeypatch.delenv(ple_host_table.PLE_HOST_TABLE_ENV)
    assert ple_host_table.host_table_mode() == ple_host_table.NODE


@pytest.mark.cpu_only
@pytest.mark.parametrize("strategy", ["UB", "LOWPRECISION"])
def test_a_strategy_only_the_stock_module_sets_up_declines(on_sm103, strategy):
    """The target calls the all-reduce op directly: under attention TP a strategy whose buffers
    the stock `AllReduce` module sets up declines; with no TP sum (one rank, attention DP) it is
    admitted."""
    for member in ("tp2", "tep2", "tp4", "tep4"):
        config = replace(_routed_config(member), allreduce_strategy=AllReduceStrategy[strategy])
        assert modeling_v2_resolve(config, _llm_args("auto")) is None
        with pytest.raises(ValueError, match=f"allreduce_strategy={strategy} at {member}"):
            modeling_v2_resolve(config, _llm_args("require"))
    for member in ("tp1", "dep2", "dep4"):
        _admitted(replace(_routed_config(member), allreduce_strategy=AllReduceStrategy[strategy]))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "strategy", ["NCCL", "NCCL_SYMMETRIC", "MIN_LATENCY", "ONESHOT", "TWOSHOT", "MNNVL", "SYMM_MEM"]
)
def test_a_strategy_the_target_runs_is_admitted(on_sm103, strategy):
    """The raw all-reduce op runs these; MNNVL takes the target's MNNVL sum and the raw op at
    AUTO, SYMM_MEM the raw op at AUTO."""
    for member in ("tp2", "tep4"):
        _admitted(replace(_routed_config(member), allreduce_strategy=AllReduceStrategy[strategy]))


@pytest.mark.cpu_only
def test_a_switch_that_would_do_nothing_declines(on_sm103, monkeypatch):
    """`MOE_TPB_ENV=rr` outside tp4 / tep4 and `ROWTILE_SCRATCH_GROUPS_ENV` without an FP8 KV
    cache decline, so a run that sets one never measures the target without it."""
    monkeypatch.setenv(W.MOE_TPB_ENV, "rr")
    for member in ("tp1", "tp2", "tep2", "dep2", "dep4"):
        config = _routed_config(member)
        assert modeling_v2_resolve(config, _llm_args("auto")) is None
        with pytest.raises(ValueError, match=f"{W.MOE_TPB_ENV}=rr at {member}"):
            modeling_v2_resolve(config, _llm_args("require"))
    for member in ("tp4", "tep4"):
        _admitted(_routed_config(member))
    monkeypatch.delenv(W.MOE_TPB_ENV)
    monkeypatch.setenv(M.ROWTILE_SCRATCH_GROUPS_ENV, "1")
    for kv, stored in ((KvCacheConfig(), "bf16"), (KvCacheConfig(dtype="nvfp4"), "NVFP4")):
        config = _routed_config("tep4")
        assert modeling_v2_resolve(config, _llm_args("auto", kv_cache_config=kv)) is None
        with pytest.raises(ValueError, match=f"{M.ROWTILE_SCRATCH_GROUPS_ENV} with a {stored} KV"):
            modeling_v2_resolve(config, _llm_args("require", kv_cache_config=kv))
    _admitted(_routed_config("tep4"), kv_cache_config=KvCacheConfig(dtype="fp8"))


@pytest.mark.cpu_only
def test_the_quantization_picks_the_checkpoint(on_sm103):
    """MIXED_PRECISION routes to the NVFP4 target's vision-language model (its own checks
    mocked), FP8_BLOCK_SCALES here."""
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (  # noqa: E501
        modeling as nvfp4_modeling,
    )

    with mock.patch.object(
        nvfp4_modeling.ModelingV2Qwen38FlashNextNvfp4Sm10xDefault, "check_deployment"
    ):
        target = modeling_v2_resolve(
            _routed_config("tep4", quant_algo=_NVFP4), _llm_args("require")
        )
    assert _qualified(target) == _NVFP4_DEFAULT_TARGET
    _admitted(_routed_config("tep4"))


@pytest.mark.cpu_only
@pytest.mark.parametrize("member", ["tp1", "tp2", "tep2", "tp4", "tep4"])
def test_breakable_prefill_cuda_graph_resolves_without_warnings(on_sm103, monkeypatch, member):
    """Breakable prefill CUDA graphs under attention TP resolve with zero feature warnings;
    piecewise still declines."""
    warnings = []
    monkeypatch.setattr(
        _router_index.logger,
        "warning",
        lambda msg, *a, **k: warnings.append(msg) if msg.startswith("modeling_v2:") else None,
    )
    config = _routed_config(member)
    for mode in ("auto", "require"):
        llm_args = _llm_args(mode, prefill_cuda_graph_backend="breakable")
        target = modeling_v2_resolve(config, llm_args)
        assert _qualified(target) == _TARGET
        assert PrefillCudaGraph.gaps(target, config, llm_args) == []
    assert warnings == []

    assert (
        modeling_v2_resolve(config, _llm_args("auto", prefill_cuda_graph_backend="piecewise"))
        is None
    )
    with pytest.raises(ValueError, match="piecewise"):
        modeling_v2_resolve(config, _llm_args("require", prefill_cuda_graph_backend="piecewise"))


@pytest.mark.cpu_only
def test_deterministic_and_disable_finalize_fusion_decline(on_sm103, monkeypatch):
    """Routing declines deployments that disable MoE finalize fusion or force determinism."""
    config = _routed_config("tp1")
    _admitted(config)

    disabled = replace(config, moe_disable_finalize_fusion=True)
    assert modeling_v2_resolve(disabled, _llm_args("auto")) is None
    with pytest.raises(ValueError, match="moe_disable_finalize_fusion / FORCE_DETERMINISTIC"):
        modeling_v2_resolve(disabled, _llm_args("require"))

    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    det_config = _routed_config("tp1")
    assert modeling_v2_resolve(det_config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match="moe_disable_finalize_fusion / FORCE_DETERMINISTIC"):
        modeling_v2_resolve(det_config, _llm_args("require"))
