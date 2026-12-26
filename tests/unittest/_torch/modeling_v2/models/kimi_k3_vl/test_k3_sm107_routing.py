# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``route`` picks the SM107 Kimi K3 target of each recipe's role, and declines every other layout.

The layouts come from the QA multi-node disaggregated deployments of the SM107 targets
(``tests/scripts/perf/disaggregated/vr200_kimi-k3-nvfp4-dspark_8k1k_*.yaml``): each
worker's parallel fields build a real ``Mapping`` as ``ParallelConfig.to_mapping`` does, and the
fields ``route`` reads off ``llm_args`` (MoE backend, DWDP, KV cache dtype) come from the same
worker config. No model is loaded. The ULL generation server (Helix CP16, MoE TP16) also needs
DSpark with 7 draft tokens and at most 4 requests per step.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tensorrt_llm._torch.modeling_v2._features import AdvancedFeature
from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl import routing
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[6]
_RECIPES = _REPO / "tests/scripts/perf/disaggregated"
_SM107 = (10, 7)
_FAMILY = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl"

_DEP16_RECIPE = (
    "vr200_kimi-k3-nvfp4-dspark_8k1k_con256_ctx16_dwdp16_gen1_dep16_eplb0_dspark5_ccb-NIXL"
)
_HELIX8_TP2EP4_RECIPE = (
    "vr200_kimi-k3-nvfp4-dspark_8k1k_con20_ctx16_dwdp16_"
    "gen1_helix8_moetp2ep4_eplb0_dspark5_ccb-NIXL"
)
_HELIX8_EP8_RECIPE = (
    "vr200_kimi-k3-nvfp4-dspark_8k1k_con8_ctx16_dwdp16_gen1_helix8_moeep8_eplb0_dspark7_ccb-NIXL"
)
_ULL_RECIPE = (
    "vr200_kimi-k3-nvfp4-dspark_8k1k_con4_ctx12_dwdp12_"
    "gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL"
)
_ULL_GSM8K_RECIPE = (
    "vr200_kimi-k3-nvfp4-dspark_accuracy_gsm8k_ctx12_dwdp12_"
    "gen1_helix16_moetp16ep1_eplb0_dspark7_ccb-NIXL"
)

# Recipe file stem -> (context target, generation target).
_RECIPE_TARGETS = {
    _DEP16_RECIPE: (
        "kimi_k3_nvfp4__sm_107__tp1",
        "kimi_k3_nvfp4__sm_107__dep16",
    ),
    _HELIX8_TP2EP4_RECIPE: (
        "kimi_k3_nvfp4__sm_107__tp1",
        "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4",
    ),
    _HELIX8_EP8_RECIPE: (
        "kimi_k3_nvfp4__sm_107__tp1",
        "kimi_k3_nvfp4__sm_107__helix8_moeep8",
    ),
    _ULL_RECIPE: (
        "kimi_k3_nvfp4__sm_107__tp1",
        "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1",
    ),
    _ULL_GSM8K_RECIPE: (
        "kimi_k3_nvfp4__sm_107__tp1",
        "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1",
    ),
}

_TARGET_CLASSES = {
    "kimi_k3_nvfp4__sm_107__tp1": "ModelingV2KimiK3Nvfp4Sm107Tp1",
    "kimi_k3_nvfp4__sm_107__helix8_moeep8": "ModelingV2KimiK3Nvfp4Sm107Helix8Moeep8",
    "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4": "ModelingV2KimiK3Nvfp4Sm107Helix8Moetp2ep4",
    "kimi_k3_nvfp4__sm_107__dep16": "ModelingV2KimiK3Nvfp4Sm107Dep16",
    "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1": "ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1",
}


_MLA_LAYERS = (*range(3, 91, 4), 91, 92)


@pytest.fixture
def _rubin_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the deployment in routing without enabling Rubin kernel imports on the CPU host."""
    monkeypatch.setattr(routing, "_rubin_helpers_available", lambda: True)


@pytest.fixture(autouse=True)
def _assume_ull_mnnvl_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default CPU routing tests to MNNVL multicast-capable Rubin hosts unless overridden."""
    monkeypatch.setattr(
        "tensorrt_llm._torch.distributed.ops.platform.machine",
        lambda: "aarch64",
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.distributed.mnnvl_memory.MnnvlMemory.supports_mnnvl",
        staticmethod(lambda: True),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.distributed.ops.mcast_device_supported",
        lambda *a, **k: True,
    )


def _text_config():
    return SimpleNamespace(
        model_type="kimi_k3",
        routed_expert_hidden_size=3584,
        moe_intermediate_size=3072,
        mla_use_output_gate=True,
        attn_res_block_size=12,
        linear_attn_config={"full_attn_layers": [i + 1 for i in _MLA_LAYERS]},
        **dict(zip(routing._SM107_SHAPE_FIELDS, routing._SM107_SHAPE)),
    )


def _model_config(mapping: Mapping, *, spec: str = "DSPARK", expert_algo: str = "NVFP4"):
    is_dspark = spec == "DSPARK"
    spec_config = (
        None
        if spec is None
        else SimpleNamespace(
            spec_dec_mode=SimpleNamespace(name=spec, is_dspark=lambda: is_dspark),
        )
    )
    return SimpleNamespace(
        pretrained_config=SimpleNamespace(
            architectures=["KimiK3ForConditionalGeneration"],
            text_config=_text_config(),
            quantization_config={
                "quantized_layers": {
                    "language_model.model.layers.1.mlp.experts": {"quant_algo": expert_algo}
                }
            },
        ),
        mapping=mapping,
        spec_config=spec_config,
        moe_load_balancer=None,
        quant_config=SimpleNamespace(kv_cache_quant_algo=None),
        extra_attrs={},
    )


def _worker(stem: str, role: str) -> dict:
    return yaml.safe_load((_RECIPES / f"{stem}.yaml").read_text())["worker_config"][role]


def _recipe_env(stem: str) -> dict[str, str]:
    env_text = (
        yaml.safe_load((_RECIPES / f"{stem}.yaml").read_text())
        .get("environment", {})
        .get("worker_env_var", "")
    )
    return dict(item.split("=", 1) for item in shlex.split(env_text) if "=" in item)


def _mapping(worker: dict) -> Mapping:
    """``ParallelConfig.to_mapping`` of a worker config (rank 0)."""
    tp = worker.get("tensor_parallel_size", 1)
    pp = worker.get("pipeline_parallel_size", 1)
    cp = worker.get("context_parallel_size", 1)
    cp_config = dict(worker.get("cp_config") or {}) if cp > 1 else {}
    return Mapping(
        world_size=tp * pp * cp,
        rank=0,
        tp_size=tp,
        pp_size=pp,
        cp_size=cp,
        cp_config=cp_config,
        enable_attention_dp=worker.get("enable_attention_dp", False),
        moe_tp_size=worker.get("moe_tensor_parallel_size", -1),
        moe_ep_size=worker.get("moe_expert_parallel_size", -1),
    )


def _llm_args(worker: dict, **overrides):
    transceiver = worker.get("cache_transceiver_config")
    fields = {
        "moe_config": SimpleNamespace(backend=worker["moe_config"]["backend"]),
        "dwdp_config": worker.get("dwdp_config"),
        "kv_cache_config": SimpleNamespace(dtype=worker["kv_cache_config"]["dtype"]),
        "speculative_config": SimpleNamespace(
            max_draft_len=worker["speculative_config"]["max_draft_len"]
        ),
        "max_batch_size": worker["max_batch_size"],
        "cache_transceiver_config": SimpleNamespace(**transceiver) if transceiver else None,
        "guided_decoding_backend": worker.get("guided_decoding_backend"),
        "disable_overlap_scheduler": worker.get("disable_overlap_scheduler", False),
        "cuda_graph_config": worker.get("cuda_graph_config"),
        "prefill_cuda_graph_backend": "disabled",
        "env_overrides": None,
        "sleep_config": None,
        "enable_return_routed_experts": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _route_name(model_config, llm_args) -> str:
    return routing._check_sm107(model_config, llm_args)


@pytest.mark.usefixtures("_rubin_helpers")
@pytest.mark.parametrize("stem", sorted(_RECIPE_TARGETS))
@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_each_recipe_role_routes_to_its_target(stem, role):
    worker = _worker(stem, role)
    expected = _RECIPE_TARGETS[stem][0 if role == "ctx" else 1]
    args = _llm_args(worker, env_overrides={**_recipe_env(stem), "TRTLLM_DISAGG_ROLE": role})
    assert _route_name(_model_config(_mapping(worker)), args) == expected


@pytest.mark.usefixtures("_rubin_helpers")
def test_context_servers_of_a_dwdp12_recipe_route_to_tp1():
    """A recipe with 12 context servers (DWDP12): the layout of each is still one rank."""
    worker = _worker(_HELIX8_TP2EP4_RECIPE, "ctx")
    worker = {**worker, "dwdp_config": {**worker["dwdp_config"], "dwdp_size": 12}}
    assert (
        _route_name(_model_config(_mapping(worker)), _llm_args(worker))
        == "kimi_k3_nvfp4__sm_107__tp1"
    )


def _helix8(moe_tp: int, moe_ep: int, **cp_config) -> Mapping:
    return Mapping(
        world_size=8,
        rank=0,
        tp_size=1,
        cp_size=8,
        cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False, **cp_config},
        moe_tp_size=moe_tp,
        moe_ep_size=moe_ep,
    )


_FC12 = SimpleNamespace(
    moe_config=SimpleNamespace(backend="CUTEDSL_FC12"),
    dwdp_config=None,
    kv_cache_config=SimpleNamespace(dtype="nvfp4"),
)


@pytest.mark.usefixtures("_rubin_helpers")
@pytest.mark.parametrize(
    "tp, hidden, intermediate, reason",
    [
        (2, 3584, 3056, "16 .* MoE TP"),
        (2, 3584, 3200, "padded intermediate=1600"),
        (1, 3456, 3072, "hidden_size=3456"),
        (2, 3584, 448, None),
        (1, 3584, 3056, None),
    ],
)
def test_helix8_cutedsl_expert_widths(
    tp: int, hidden: int, intermediate: int, reason: str | None
) -> None:
    config = _model_config(_helix8(tp, 8 // tp))
    text = config.pretrained_config.text_config
    text.routed_expert_hidden_size = hidden
    text.moe_intermediate_size = intermediate
    if reason:
        with pytest.raises(NoTarget, match=reason):
            _route_name(config, _FC12)
    else:
        recipe = _HELIX8_TP2EP4_RECIPE if tp == 2 else _HELIX8_EP8_RECIPE
        assert _route_name(config, _FC12) == _RECIPE_TARGETS[recipe][1]


@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_cutedsl_declines_missing_rubin_helpers(role: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same recipe uses grouped GEMM on TP1 and fused FC12 on Helix8."""
    from tensorrt_llm._torch import cute_dsl_utils

    worker = _worker(_HELIX8_TP2EP4_RECIPE, role)
    config, args = _model_config(_mapping(worker)), _llm_args(worker)
    expected = _RECIPE_TARGETS[_HELIX8_TP2EP4_RECIPE][0 if role == "ctx" else 1]

    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", True)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", False)
    with pytest.raises(NoTarget, match="Rubin CuTe DSL helpers"):
        _route_name(config, args)

    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", True)
    assert _route_name(config, args) == expected


@pytest.mark.usefixtures("_rubin_helpers")
def test_tp1_declines_partial_rubin_activation_scale_rows() -> None:
    worker = _worker(_HELIX8_TP2EP4_RECIPE, "ctx")
    config = _model_config(_mapping(worker))
    config.pretrained_config.text_config.routed_expert_hidden_size = 3456
    with pytest.raises(NoTarget, match="256-aligned hidden_size"):
        _route_name(config, _llm_args(worker))


@pytest.mark.parametrize(
    "case, model_config, llm_args, says",
    [
        (
            "helix8 moe 4x2",
            lambda: _model_config(_helix8(4, 2)),
            _FC12,
            "moe_tp=4 moe_ep=2",
        ),
        (
            "helix8 with NCCL all-to-all",
            lambda: _model_config(_helix8(1, 8, use_nccl_for_alltoall=True)),
            _FC12,
            "cp_nccl_alltoall=True",
        ),
        (
            "helix8 on CUTEDSL",
            lambda: _model_config(_helix8(2, 4)),
            SimpleNamespace(**{**vars(_FC12), "moe_config": SimpleNamespace(backend="CUTEDSL")}),
            "moe_backend=CUTEDSL",
        ),
        (
            "helix16 moe 4x4 (ULL)",
            lambda: _model_config(
                Mapping(
                    world_size=16,
                    rank=0,
                    tp_size=1,
                    cp_size=16,
                    cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False},
                    moe_tp_size=4,
                    moe_ep_size=4,
                )
            ),
            _FC12,
            "cp=16",
        ),
        (
            "attention DP over 8 ranks",
            lambda: _model_config(
                Mapping(world_size=8, rank=0, tp_size=8, enable_attention_dp=True, moe_ep_size=8)
            ),
            SimpleNamespace(
                **{**vars(_FC12), "moe_config": SimpleNamespace(backend="MEGAMOE_CUTEDSL")}
            ),
            "world_size=8",
        ),
        (
            "one rank without DWDP",
            lambda: _model_config(Mapping(world_size=1, rank=0, tp_size=1)),
            SimpleNamespace(**{**vars(_FC12), "moe_config": SimpleNamespace(backend="CUTEDSL")}),
            "dwdp=False",
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_other_layouts_get_no_target(case, model_config, llm_args, says):
    with pytest.raises(NoTarget) as error:
        _route_name(model_config(), llm_args)
    message = str(error.value)
    assert says in message
    for target in _TARGET_CLASSES:
        assert target in message


def test_fp8_kv_no_spec_and_non_nvfp4_experts_get_no_target():
    worker = _worker(_DEP16_RECIPE, "gen")
    mapping = _mapping(worker)
    with pytest.raises(NoTarget, match="NVFP4 KV cache"):
        _route_name(
            _model_config(mapping),
            _llm_args(worker, kv_cache_config=SimpleNamespace(dtype="fp8")),
        )
    with pytest.raises(NoTarget, match="DSpark"):
        _route_name(_model_config(mapping, spec=None), _llm_args(worker))
    with pytest.raises(NoTarget, match="DSpark"):
        _route_name(_model_config(mapping, spec="MTP"), _llm_args(worker))
    with pytest.raises(NoTarget, match="NVFP4 routed experts"):
        _route_name(_model_config(mapping, expert_algo="FP8"), _llm_args(worker))


@pytest.mark.parametrize(
    "model_fields,llm_fields,message",
    [
        (
            {"attn_backend": "FLASHINFER"},
            {},
            "attn_backend='TRTLLM'",
        ),
        (
            {"sparse_attention_config": SimpleNamespace()},
            {},
            "sparse attention",
        ),
        (
            {"moe_load_balancer": SimpleNamespace(mode="standard")},
            {},
            "EPLB",
        ),
        (
            {"moe_disable_finalize_fusion": True},
            {},
            "FORCE_DETERMINISTIC",
        ),
        (
            {},
            {"enable_locality_domains": True},
            "locality domains",
        ),
    ],
    ids=("attention", "sparse", "eplb", "deterministic", "locality"),
)
def test_constructor_unsupported_configs_get_no_target(model_fields, llm_fields, message):
    """The constructor's rejections happen at route time, so modeling_v2=auto can fall back to V1."""
    worker = _worker(_DEP16_RECIPE, "gen")
    model_config = _model_config(_mapping(worker))
    for name, value in model_fields.items():
        setattr(model_config, name, value)
    llm_args = _llm_args(worker, **llm_fields)
    with pytest.raises(NoTarget, match=message):
        _route_name(model_config, llm_args)


@pytest.mark.usefixtures("_rubin_helpers")
def test_route_returns_the_target_class_only_on_sm107():
    worker = _worker(_HELIX8_EP8_RECIPE, "gen")
    model_config, llm_args = _model_config(_mapping(worker)), _llm_args(worker)
    cls = routing.route(model_config, llm_args, _SM107)
    assert cls.__name__ == _TARGET_CLASSES["kimi_k3_nvfp4__sm_107__helix8_moeep8"]
    assert cls.__module__ == f"{_FAMILY}.kimi_k3_nvfp4__sm_107__helix8_moeep8.modeling"
    with pytest.raises(NoTarget):
        routing.route(model_config, llm_args, (10, 3))


def test_dep16_advanced_features(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _worker(_DEP16_RECIPE, "gen")
    config = _model_config(_mapping(worker))
    monkeypatch.delenv("ENABLE_PERFECT_ROUTER", raising=False)
    args = _llm_args(worker, sleep_config={}, enable_return_routed_experts=True)
    target = routing.route(config, args, _SM107)
    assert target.__name__ == _TARGET_CLASSES[_RECIPE_TARGETS[_DEP16_RECIPE][1]]
    refusals, warnings = AdvancedFeature.partition_gaps(target, config, args)
    assert not warnings
    assert len(refusals) == 2
    assert any("enable_return_routed_experts" in why for why in refusals)
    assert any("sleep_config" in why and "MegaMoE symmetric workspace" in why for why in refusals)
    assert AdvancedFeature.partition_gaps(target, config, _llm_args(worker)) == ([], [])


def test_dep16_declines_perfect_router_on_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _worker(_DEP16_RECIPE, "gen")
    config = _model_config(_mapping(worker))
    name = "ENABLE_PERFECT_ROUTER"
    monkeypatch.setenv(name, "0")
    with pytest.raises(NoTarget, match="ENABLE_PERFECT_ROUTER='expert_ids'"):
        _route_name(config, _llm_args(worker, env_overrides={name: "expert_ids"}))
    monkeypatch.setenv(name, "1")
    with pytest.raises(NoTarget, match="ENABLE_PERFECT_ROUTER='1'"):
        _route_name(config, _llm_args(worker))
    args = _llm_args(worker, env_overrides={name: "0"})
    assert _route_name(config, args) == "kimi_k3_nvfp4__sm_107__dep16"


def test_pdl_off_gets_no_target(monkeypatch):
    """The targets' kernels launch with PDL as a constant, so PDL turned off declines them, read
    from ``env_overrides`` first (what every rank applies), then the environment."""
    worker = _worker(_DEP16_RECIPE, "gen")
    model_config = _model_config(_mapping(worker))
    monkeypatch.delenv("TRTLLM_ENABLE_PDL", raising=False)
    assert _route_name(model_config, _llm_args(worker)) == "kimi_k3_nvfp4__sm_107__dep16"
    with pytest.raises(NoTarget, match="TRTLLM_ENABLE_PDL='0'"):
        _route_name(model_config, _llm_args(worker, env_overrides={"TRTLLM_ENABLE_PDL": "0"}))
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "0")
    with pytest.raises(NoTarget, match="PDL"):
        _route_name(model_config, _llm_args(worker))
    assert (
        _route_name(model_config, _llm_args(worker, env_overrides={"TRTLLM_ENABLE_PDL": "1"}))
        == "kimi_k3_nvfp4__sm_107__dep16"
    )


def _helix16_moetp16(*, moe_tp_size: int = 16, moe_ep_size: int = 1, **cp_config) -> Mapping:
    return Mapping(
        world_size=16,
        rank=0,
        tp_size=1,
        cp_size=16,
        cp_config={"cp_type": "HELIX", "use_nccl_for_alltoall": False, **cp_config},
        moe_tp_size=moe_tp_size,
        moe_ep_size=moe_ep_size,
    )


def _ull_env(**extra: str) -> dict[str, str]:
    return {
        "TRTLLM_DISAGG_ROLE": "generation",
        "TRTLLM_DISAGG_SHARED_DRAFT_KV": "1",
        **extra,
    }


def _ull_args(**overrides):
    fields = {
        **vars(_FC12),
        "speculative_config": SimpleNamespace(max_draft_len=7),
        "max_batch_size": 4,
        "cache_transceiver_config": SimpleNamespace(backend="NIXL"),
        "guided_decoding_backend": None,
        "disable_overlap_scheduler": False,
        "cuda_graph_config": SimpleNamespace(batch_sizes=[1, 2, 3, 4], enable_padding=True),
        "env_overrides": _ull_env(),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize("max_batch_size", [1, 4])
def test_ull_generation_server_routes_to_the_ull_target(max_batch_size):
    assert (
        _route_name(_model_config(_helix16_moetp16()), _ull_args(max_batch_size=max_batch_size))
        == "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1"
    )


def test_ull_declines_the_implicit_moe_split() -> None:
    mapping = _helix16_moetp16(moe_tp_size=-1, moe_ep_size=-1)
    assert (mapping.moe_tp_size, mapping.moe_ep_size) == (16, 1)
    with pytest.raises(NoTarget, match="explicit MoE TP16"):
        _route_name(_model_config(mapping), _ull_args())


@pytest.mark.parametrize(
    "llm_args, match",
    [
        (_ull_args(speculative_config=SimpleNamespace(max_draft_len=3)), "max_draft_len 3"),
        (_ull_args(max_batch_size=8), "max_batch_size 8"),
        (_ull_args(max_batch_size=None), "max_batch_size None"),
        (_ull_args(kv_cache_config=SimpleNamespace(dtype="fp8")), "NVFP4 KV cache"),
        (
            _ull_args(
                kv_cache_config=SimpleNamespace(dtype="nvfp4", enable_kv_pool_rebalance=True)
            ),
            "enable_kv_pool_rebalance=False",
        ),
        (_ull_args(env_overrides={"TRTLLM_ENABLE_PDL": "0"}), "TRTLLM_ENABLE_PDL='0'"),
        (_ull_args(cache_transceiver_config=None), "cache_transceiver_config.backend"),
        (
            _ull_args(cache_transceiver_config=SimpleNamespace(backend=None)),
            "cache_transceiver_config.backend",
        ),
        (
            _ull_args(env_overrides={"TRTLLM_DISAGG_ROLE": "context"}),
            "disaggregated generation server",
        ),
        (_ull_args(disable_overlap_scheduler=True), "disable_overlap_scheduler=False"),
        (_ull_args(cuda_graph_config=None), "cuda_graph_config"),
        (_ull_args(guided_decoding_backend="xgrammar"), "guided_decoding_backend"),
        (
            _ull_args(moe_config=SimpleNamespace(backend="CUTLASS")),
            "moe_config.backend CUTEDSL_FC12",
        ),
        (_ull_args(allreduce_strategy="NCCL"), "allreduce_strategy AUTO or MNNVL"),
        (
            _ull_args(
                speculative_config=SimpleNamespace(
                    max_draft_len=7, draft_is_embedded_in_target=True
                )
            ),
            "standalone MLA DSpark drafter",
        ),
        (
            _ull_args(
                scheduler_config=SimpleNamespace(gen_preemption=SimpleNamespace(enabled=True))
            ),
            "GEN slot preemption",
        ),
    ],
)
def test_ull_declines_other_generation_steps(llm_args, match):
    with pytest.raises(NoTarget, match=match):
        _route_name(_model_config(_helix16_moetp16()), llm_args)


def test_ull_accepts_a_transceiver_when_the_launcher_does_not_forward_the_role(monkeypatch):
    monkeypatch.delenv("TRTLLM_DISAGG_ROLE", raising=False)
    args = _ull_args(env_overrides={"TRTLLM_DISAGG_SHARED_DRAFT_KV": "1"})
    assert _route_name(_model_config(_helix16_moetp16()), args).endswith("__helix16_moetp16ep1")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("acceptance_rate_window_size", 10),
        ("acceptance_rate_threshold", 0.3),
        ("max_concurrency", 4),
        ("draft_len_schedule", [(4, 7)]),
        ("enable_confidence_scheduling", True),
    ],
)
def test_ull_declines_dynamic_draft_length(field, value):
    spec = SimpleNamespace(max_draft_len=7, **{field: value})
    with pytest.raises(NoTarget, match=field):
        _route_name(_model_config(_helix16_moetp16()), _ull_args(speculative_config=spec))


def test_ull_declines_the_nccl_all_to_all():
    with pytest.raises(NoTarget, match="cp_nccl_alltoall=True"):
        _route_name(_model_config(_helix16_moetp16(use_nccl_for_alltoall=True)), _ull_args())


def test_ull_requires_helix_fifo_v2():
    with pytest.raises(NoTarget, match="cp_fifo_version=1"):
        _route_name(_model_config(_helix16_moetp16(fifo_version=1)), _ull_args())
    assert _route_name(_model_config(_helix16_moetp16(fifo_version=2)), _ull_args()).endswith(
        "__helix16_moetp16ep1"
    )


def test_ull_declines_use_cute_dsl_bf16_bmm():
    model_config = _model_config(_helix16_moetp16())
    assert _route_name(model_config, _ull_args(use_cute_dsl_bf16_bmm=False)).endswith(
        "__helix16_moetp16ep1"
    )
    with pytest.raises(NoTarget, match="use_cute_dsl_bf16_bmm"):
        _route_name(model_config, _ull_args(use_cute_dsl_bf16_bmm=True))
    model_config.use_cute_dsl_bf16_bmm = True
    with pytest.raises(NoTarget, match="use_cute_dsl_bf16_bmm"):
        _route_name(model_config, _ull_args())


def test_ull_declines_cute_dsl_mla_projection_options():
    # Unmodified ULL recipe remains the positive control.
    assert _route_name(_model_config(_helix16_moetp16()), _ull_args()).endswith(
        "__helix16_moetp16ep1"
    )
    for flag in ("use_cute_dsl_bf16_gemm", "use_cute_dsl_blockscaling_bmm"):
        with pytest.raises(NoTarget, match=flag):
            _route_name(_model_config(_helix16_moetp16()), _ull_args(**{flag: True}))
        mc = _model_config(_helix16_moetp16())
        setattr(mc, flag, True)
        with pytest.raises(NoTarget, match=flag):
            _route_name(mc, _ull_args())
    # Both options enabled together with bf16_bmm off must also fall back.
    with pytest.raises(NoTarget, match="use_cute_dsl_bf16_gemm|use_cute_dsl_blockscaling_bmm"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(
                use_cute_dsl_bf16_bmm=False,
                use_cute_dsl_bf16_gemm=True,
                use_cute_dsl_blockscaling_bmm=True,
            ),
        )
    mc = _model_config(_helix16_moetp16())
    mc.pretrained_config.llama_4_scaling = True
    with pytest.raises(NoTarget, match="llama_4_scaling"):
        _route_name(mc, _ull_args())
    mc_nested = _model_config(_helix16_moetp16())
    mc_nested.pretrained_config.text_config.llama_4_scaling = {}
    with pytest.raises(NoTarget, match="llama_4_scaling"):
        _route_name(mc_nested, _ull_args())


def test_ull_declines_runtime_and_checkpoint_mismatches(tmp_path):
    # Positive control: unmodified ULL recipe routes cleanly.
    assert _route_name(_model_config(_helix16_moetp16()), _ull_args()).endswith(
        "__helix16_moetp16ep1"
    )
    # F1: fused V transpose omits the packed-V pool required by ULL FP4 append.
    with pytest.raises(NoTarget, match="TRTLLM_FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(env_overrides=_ull_env(TRTLLM_FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE="1")),
        )
    # F2: non-CUTEDSL drafter backend or non-MLA / incompatible Markov drafter checkpoint.
    with pytest.raises(NoTarget, match="attention_backend='VANILLA'"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(
                speculative_config=SimpleNamespace(max_draft_len=7, attention_backend="VANILLA")
            ),
        )
    with pytest.raises(NoTarget, match="markov_rank=8"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(speculative_config=SimpleNamespace(max_draft_len=7, markov_rank=8)),
        )
    bad_gqa = tmp_path / "gqa_drafter"
    bad_gqa.mkdir()
    (bad_gqa / "config.json").write_text('{"model_type": "dspark"}', encoding="utf-8")
    with pytest.raises(NoTarget, match="kv_lora_rank and qk_rope_head_dim"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(
                speculative_config=SimpleNamespace(max_draft_len=7, speculative_model=str(bad_gqa))
            ),
        )
    missing_rope = tmp_path / "missing_rope_drafter"
    missing_rope.mkdir()
    (missing_rope / "config.json").write_text(
        '{"kv_lora_rank": 512, "dspark_config": {"markov_rank": 64}}', encoding="utf-8"
    )
    with pytest.raises(NoTarget, match="qk_rope_head_dim"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(
                speculative_config=SimpleNamespace(
                    max_draft_len=7, speculative_model=str(missing_rope)
                )
            ),
        )
    for bad_name, bad_dspark, match in (
        ("no_markov", {"markov_rank": 0}, "markov_rank=0"),
        ("rank8", {"markov_rank": 8}, "markov_rank=8"),
        ("rank320", {"markov_rank": 320}, "markov_rank=320"),
        (
            "ws_head",
            {"markov_rank": 64, "markov_head_type": " vanilla "},
            "markov_head_type=' vanilla '",
        ),
        (
            "gated_head",
            {"markov_rank": 64, "markov_head_type": "gated"},
            "markov_head_type='gated'",
        ),
    ):
        d_dir = tmp_path / bad_name
        d_dir.mkdir()
        (d_dir / "config.json").write_text(
            json.dumps({"kv_lora_rank": 512, "qk_rope_head_dim": 64, "dspark_config": bad_dspark}),
            encoding="utf-8",
        )
        with pytest.raises(NoTarget, match=match):
            _route_name(
                _model_config(_helix16_moetp16()),
                _ull_args(
                    speculative_config=SimpleNamespace(
                        max_draft_len=7,
                        markov_rank=64,
                        markov_head_type="vanilla",
                        speculative_model=str(d_dir),
                    )
                ),
            )
    good_drafter = tmp_path / "good_drafter"
    good_drafter.mkdir()
    (good_drafter / "config.json").write_text(
        '{"kv_lora_rank": 512, "qk_rope_head_dim": 64, "dspark_config": {"markov_rank": 64}}',
        encoding="utf-8",
    )
    assert _route_name(
        _model_config(_helix16_moetp16()),
        _ull_args(
            speculative_config=SimpleNamespace(
                max_draft_len=7, attention_backend="CUTEDSL", speculative_model=str(good_drafter)
            )
        ),
    ).endswith("__helix16_moetp16ep1")
    # F3: Ray orchestrator and prefill CUDA graphs are unsupported on generation-only ULL.
    with pytest.raises(NoTarget, match="orchestrator_type='ray'"):
        _route_name(_model_config(_helix16_moetp16()), _ull_args(orchestrator_type="ray"))
    for bad_pcg in ("breakable", "piecewise"):
        with pytest.raises(NoTarget, match="prefill_cuda_graph_backend"):
            _route_name(
                _model_config(_helix16_moetp16()),
                _ull_args(prefill_cuda_graph_backend=bad_pcg),
            )
    assert _route_name(
        _model_config(_helix16_moetp16()),
        _ull_args(prefill_cuda_graph_backend="disabled"),
    ).endswith("__helix16_moetp16ep1")
    # F5: TLLM_OVERRIDE_LAYER_NUM must parse as int (0 or 93) matching model_loader.
    for bad_override in ("91", "", "   ", "invalid"):
        with pytest.raises(NoTarget, match="TLLM_OVERRIDE_LAYER_NUM"):
            _route_name(
                _model_config(_helix16_moetp16()),
                _ull_args(env_overrides=_ull_env(TLLM_OVERRIDE_LAYER_NUM=bad_override)),
            )
    for ok_override in ("0", "93", "+93", "093"):
        assert _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(env_overrides=_ull_env(TLLM_OVERRIDE_LAYER_NUM=ok_override)),
        ).endswith("__helix16_moetp16ep1")
    # F6 / attn_res_block_size: MLA output gate, block size 12, and FP8 o_proj checks.
    for bad_gate in (False, None):
        mc_nogate = _model_config(_helix16_moetp16())
        mc_nogate.pretrained_config.text_config.mla_use_output_gate = bad_gate
        with pytest.raises(NoTarget, match="mla_use_output_gate"):
            _route_name(mc_nogate, _ull_args())
    for bad_block in (16, None):
        mc_bad_res = _model_config(_helix16_moetp16())
        mc_bad_res.pretrained_config.text_config.attn_res_block_size = bad_block
        with pytest.raises(NoTarget, match="attn_res_block_size"):
            _route_name(mc_bad_res, _ull_args())

    # Official ModelOpt Kimi-K3-NVFP4 metadata: raw FP8_PB_WO alias in quantized_layers
    # alongside canonicalized FP8_BLOCK_SCALES in quant_config_dict must select ULL.
    raw_fp8_layers = {
        "language_model.model.layers.1.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
        **{
            f"language_model.model.layers.0.self_attn.{proj}": {"quant_algo": "FP8_PB_WO"}
            for proj in ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj")
        },
        **{
            f"language_model.model.layers.{idx}.self_attn.o_proj": {"quant_algo": "FP8_PB_WO"}
            for idx in _MLA_LAYERS
        },
    }
    norm_fp8_layers = {
        k: SimpleNamespace(
            quant_algo=(
                QuantAlgo.NVFP4 if v["quant_algo"] == "NVFP4" else QuantAlgo.FP8_BLOCK_SCALES
            ),
            group_size=v.get("group_size", 128),
        )
        for k, v in raw_fp8_layers.items()
    }
    mc_official_raw = _model_config(_helix16_moetp16())
    mc_official_raw.pretrained_config.quantization_config = {"quantized_layers": raw_fp8_layers}
    assert _route_name(mc_official_raw, _ull_args()).endswith("__helix16_moetp16ep1")

    mc_official_both = _model_config(_helix16_moetp16())
    mc_official_both.pretrained_config.quantization_config = {"quantized_layers": raw_fp8_layers}
    mc_official_both.quant_config = SimpleNamespace(
        quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=None
    )
    mc_official_both.quant_config_dict = dict(norm_fp8_layers)
    assert _route_name(mc_official_both, _ull_args()).endswith("__helix16_moetp16ep1")

    # Layer-0 Q/K/V/G in BF16 (absent from quantized_layers) is supported by k3_ull_chain.
    mc_bf16_kda_inproj = _model_config(_helix16_moetp16())
    mc_bf16_kda_inproj.pretrained_config.quantization_config = {
        "quantized_layers": {
            k: v
            for k, v in raw_fp8_layers.items()
            if not k.startswith("language_model.model.layers.0.self_attn.") or k.endswith(".o_proj")
        }
    }
    assert _route_name(mc_bf16_kda_inproj, _ull_args()).endswith("__helix16_moetp16ep1")

    # BF16 layer-0 o_proj or MLA o_proj must be declined (both resolved and raw configs).
    mc_bf16_kda = _model_config(_helix16_moetp16())
    mc_bf16_kda.quant_config_dict = {
        **norm_fp8_layers,
        "language_model.model.layers.0.self_attn.o_proj": SimpleNamespace(quant_algo=None),
    }
    with pytest.raises(NoTarget, match="layer 0 o_proj"):
        _route_name(mc_bf16_kda, _ull_args())

    mc_bf16_mla = _model_config(_helix16_moetp16())
    mc_bf16_mla.quant_config = SimpleNamespace(
        quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=None
    )
    mc_bf16_mla.quant_config_dict = {
        k: v
        for k, v in norm_fp8_layers.items()
        if k != "language_model.model.layers.3.self_attn.o_proj"
    }
    with pytest.raises(NoTarget, match="layer 3 o_proj"):
        _route_name(mc_bf16_mla, _ull_args())

    mc_excluded_mla = _model_config(_helix16_moetp16())
    mc_excluded_mla.quant_config = SimpleNamespace(
        quant_algo=QuantAlgo.MIXED_PRECISION,
        kv_cache_quant_algo=None,
        is_module_excluded_from_quantization=lambda name: name.endswith(
            "layers.3.self_attn.o_proj"
        ),
    )
    mc_excluded_mla.quant_config_dict = dict(norm_fp8_layers)
    with pytest.raises(NoTarget, match="layer 3 o_proj is excluded"):
        _route_name(mc_excluded_mla, _ull_args())

    mc_raw_missing_mla = _model_config(_helix16_moetp16())
    mc_raw_missing_mla.pretrained_config.quantization_config = {
        "quantized_layers": {
            k: v
            for k, v in raw_fp8_layers.items()
            if k != "language_model.model.layers.3.self_attn.o_proj"
        }
    }
    with pytest.raises(NoTarget, match="layer 3 o_proj"):
        _route_name(mc_raw_missing_mla, _ull_args())

    # Empty resolved MIXED_PRECISION quant_config_dict must not fall back to raw FP8_PB_WO.
    mc_empty_mixed = _model_config(_helix16_moetp16())
    mc_empty_mixed.pretrained_config.quantization_config = {"quantized_layers": raw_fp8_layers}
    mc_empty_mixed.quant_config = SimpleNamespace(
        quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=None
    )
    mc_empty_mixed.quant_config_dict = {}
    with pytest.raises(NoTarget, match="layer 0 o_proj"):
        _route_name(mc_empty_mixed, _ull_args())


def test_ull_declines_disabled_shared_draft_kv(monkeypatch):
    monkeypatch.delenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", raising=False)
    model_config = _model_config(_helix16_moetp16())
    with pytest.raises(NoTarget, match="TRTLLM_DISAGG_SHARED_DRAFT_KV=None"):
        _route_name(model_config, _ull_args(env_overrides={"TRTLLM_DISAGG_ROLE": "generation"}))
    assert _route_name(
        model_config, _ull_args(env_overrides=_ull_env(TRTLLM_DISAGG_SHARED_DRAFT_KV="1"))
    ).endswith("__helix16_moetp16ep1")
    assert _route_name(
        model_config, _ull_args(env_overrides=_ull_env(TRTLLM_DISAGG_SHARED_DRAFT_KV="auto"))
    ).endswith("__helix16_moetp16ep1")
    with pytest.raises(NoTarget, match="TRTLLM_DISAGG_SHARED_DRAFT_KV='0'"):
        _route_name(
            model_config, _ull_args(env_overrides=_ull_env(TRTLLM_DISAGG_SHARED_DRAFT_KV="0"))
        )
    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "0")
    with pytest.raises(NoTarget, match="TRTLLM_DISAGG_SHARED_DRAFT_KV='0'"):
        _route_name(model_config, _ull_args(env_overrides={"TRTLLM_DISAGG_ROLE": "generation"}))
    assert _route_name(
        model_config, _ull_args(env_overrides=_ull_env(TRTLLM_DISAGG_SHARED_DRAFT_KV="1"))
    ).endswith("__helix16_moetp16ep1")


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("91", r"got \[91\]"),
        ("", r"got \[\]"),
        ("   ", r"got \[\]"),
        ("invalid", "got 'invalid'"),
    ],
)
def test_ull_declines_mismatched_fp8_kv_layers(monkeypatch, raw, match):
    monkeypatch.delenv("TLLM_KIMI_K3_FP8_KV_LAYERS", raising=False)
    monkeypatch.delenv("TLLM_KIMI_K3_BF16_KV_LAYERS", raising=False)
    model_config = _model_config(_helix16_moetp16())
    with pytest.raises(NoTarget, match=match):
        _route_name(model_config, _ull_args(env_overrides=_ull_env(TLLM_KIMI_K3_FP8_KV_LAYERS=raw)))
    monkeypatch.setenv("TLLM_KIMI_K3_FP8_KV_LAYERS", raw)
    with pytest.raises(NoTarget, match=match):
        _route_name(model_config, _ull_args())


def test_ull_accepts_default_and_matching_fp8_kv_layers(monkeypatch):
    monkeypatch.delenv("TLLM_KIMI_K3_FP8_KV_LAYERS", raising=False)
    monkeypatch.delenv("TLLM_KIMI_K3_BF16_KV_LAYERS", raising=False)
    model_config = _model_config(_helix16_moetp16())
    assert _route_name(model_config, _ull_args()).endswith("__helix16_moetp16ep1")
    assert _route_name(
        model_config, _ull_args(env_overrides=_ull_env(TLLM_KIMI_K3_FP8_KV_LAYERS="91,92"))
    ).endswith("__helix16_moetp16ep1")
    monkeypatch.setenv("TLLM_KIMI_K3_FP8_KV_LAYERS", "91")
    assert _route_name(
        model_config, _ull_args(env_overrides=_ull_env(TLLM_KIMI_K3_FP8_KV_LAYERS="92, 91"))
    ).endswith("__helix16_moetp16ep1")
    monkeypatch.delenv("TLLM_KIMI_K3_FP8_KV_LAYERS", raising=False)
    monkeypatch.setenv("TLLM_KIMI_K3_BF16_KV_LAYERS", "91")
    with pytest.raises(NoTarget, match=r"got \[91\]"):
        _route_name(model_config, _ull_args())
    assert _route_name(
        model_config, _ull_args(env_overrides=_ull_env(TLLM_KIMI_K3_FP8_KV_LAYERS="91,92"))
    ).endswith("__helix16_moetp16ep1")


def test_route_declines_a_non_ull_helix16_moetp16ep1_before_importing_the_target():
    with pytest.raises(NoTarget, match="max_batch_size 8"):
        routing.route(_model_config(_helix16_moetp16()), _ull_args(max_batch_size=8), _SM107)


def test_route_returns_the_ull_target(monkeypatch):
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "1")
    model_config = _model_config(_helix16_moetp16())
    args = _ull_args(env_overrides=_ull_env(TLLM_NUMA_AWARE_WORKER_AFFINITY="0"))
    cls = routing.route(model_config, args, _SM107)
    assert cls.__name__ == _TARGET_CLASSES["kimi_k3_nvfp4__sm_107__helix16_moetp16ep1"]
    assert cls.__module__ == f"{_FAMILY}.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1.modeling"
    assert model_config.extra_attrs["kimi_k3_ull_pin_executor"] is False


def test_ull_gsm8k_recipe_runs_natural_acceptance_accuracy_only():
    cfg = yaml.safe_load((_RECIPES / f"{_ULL_GSM8K_RECIPE}.yaml").read_text())
    assert cfg["benchmark"]["only_run_accuracy"] is True
    assert cfg["accuracy"]["enable_accuracy_test"] is True
    env = cfg["environment"]
    for key in ("worker_env_var", "ctx_worker_env_var", "gen_worker_env_var"):
        assert "TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS" not in str(env.get(key, ""))


def test_ull_declines_without_multicast_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    """Helix16 ULL gates on rank-local MNNVL eligibility only on opt-in and reconciles across ranks."""
    import builtins
    import sys
    import threading

    import pynvml
    import torch
    from test_common.rank_barrier import BoundedGroupComm, FullWorldMpiParent, run_ranks

    from tensorrt_llm._torch.distributed import ops as dist_ops
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.distributed.mnnvl_memory import MnnvlMemory
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve_on_all_ranks
    from tensorrt_llm.llmapi.llm_args import (
        CacheTransceiverConfig,
        CudaGraphConfig,
        DSparkDecodingConfig,
        KvCacheConfig,
        MoeConfig,
        TorchLlmArgs,
    )
    from tensorrt_llm.models.modeling_utils import QuantConfig

    monkeypatch.delenv("TLLM_TEST_MNNVL", raising=False)
    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: _SM107)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)

    recipe_gen = _worker(_ULL_RECIPE, "gen")
    recipe_env = {**_recipe_env(_ULL_RECIPE), "TRTLLM_DISAGG_ROLE": "generation"}
    ull_mod_name = f"{_FAMILY}.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1.modeling"
    ull_cls_name = _TARGET_CLASSES["kimi_k3_nvfp4__sm_107__helix16_moetp16ep1"]
    orig_import = builtins.__import__
    _OMIT = object()

    def _build_ull_args(
        *,
        modeling_v2: str | None = "auto",
        allreduce_strategy: object = _OMIT,
        draft_moe_tactic: str | None = None,
    ) -> TorchLlmArgs:
        spec_kwargs: dict[str, object] = {
            "max_draft_len": recipe_gen["speculative_config"]["max_draft_len"],
            "block_size": recipe_gen["speculative_config"]["block_size"],
            "attention_backend": recipe_gen["speculative_config"]["attention_backend"],
            "speculative_model": recipe_gen["speculative_config"]["speculative_model"],
        }
        if draft_moe_tactic is not None:
            spec_kwargs["moe_tactic"] = draft_moe_tactic
        args_kwargs: dict[str, object] = {
            "model": "Kimi-K3-NVFP4",
            "moe_config": MoeConfig(backend=recipe_gen["moe_config"]["backend"]),
            "kv_cache_config": KvCacheConfig(
                dtype=recipe_gen["kv_cache_config"]["dtype"],
                enable_kv_pool_rebalance=False,
            ),
            "speculative_config": DSparkDecodingConfig(**spec_kwargs),
            "max_batch_size": recipe_gen["max_batch_size"],
            "cache_transceiver_config": CacheTransceiverConfig(
                backend=recipe_gen["cache_transceiver_config"]["backend"],
            ),
            "cuda_graph_config": CudaGraphConfig(
                batch_sizes=recipe_gen["cuda_graph_config"]["batch_sizes"],
                enable_padding=True,
            ),
            "env_overrides": recipe_env,
        }
        if allreduce_strategy is not _OMIT:
            args_kwargs["allreduce_strategy"] = allreduce_strategy
        if modeling_v2 is not None:
            args_kwargs["modeling_v2"] = modeling_v2
        return TorchLlmArgs(**args_kwargs)

    def _build_ull_model_config(
        rank: int, *, gpus_per_node: int, llm_args: TorchLlmArgs
    ) -> ModelConfig:
        mapping = Mapping(
            world_size=16,
            rank=rank,
            gpus_per_node=gpus_per_node,
            tp_size=1,
            cp_size=16,
            cp_config=dict(recipe_gen["cp_config"]),
            moe_tp_size=recipe_gen["moe_tensor_parallel_size"],
            moe_ep_size=recipe_gen["moe_expert_parallel_size"],
        )
        return ModelConfig(
            pretrained_config=_model_config(mapping).pretrained_config,
            mapping=mapping,
            spec_config=llm_args.speculative_config,
            quant_config=QuantConfig(quant_algo=QuantAlgo.NVFP4),
            allreduce_strategy=llm_args.allreduce_strategy,
        )

    def _forbid_ull_import(name, globals=None, locals=None, fromlist=(), level=0):
        if "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1" in name:
            raise AssertionError(f"declined Helix16 ULL route imported target: {name}")
        return orig_import(name, globals, locals, fromlist, level)

    world = BoundedGroupComm(16)
    parent = FullWorldMpiParent(16)
    monkeypatch.setattr(dist_ops, "mpi_comm", lambda: parent)
    monkeypatch.setattr(
        Distributed,
        "get",
        classmethod(
            lambda cls, m: SimpleNamespace(
                allgather=lambda obj: world.allgather_ordered(parent.Get_rank(), obj)
            )
        ),
    )

    def _resolve_16(
        *,
        modeling_v2: str | None = "auto",
        gpus_per_node: int = 4,
        allreduce_strategy: object = _OMIT,
        draft_moe_tactic: str | None = None,
        allow_errors: bool = False,
    ):
        llm_args = _build_ull_args(
            modeling_v2=modeling_v2,
            allreduce_strategy=allreduce_strategy,
            draft_moe_tactic=draft_moe_tactic,
        )

        def _rank(r: int):
            parent.set_rank(r)
            mc = _build_ull_model_config(r, gpus_per_node=gpus_per_node, llm_args=llm_args)
            with _router_index.without_feature_checks():
                return modeling_v2_resolve_on_all_ranks(mc, llm_args)

        return run_ranks(
            [lambda r=r: _rank(r) for r in range(16)],
            on_error=lambda: (world.abort(), parent.abort()),
            allow_errors=allow_errors,
        )

    nvml_calls: list[int] = []
    probes: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        MnnvlMemory,
        "supports_mnnvl",
        staticmethod(lambda: (nvml_calls.append(parent.Get_rank()), True)[1]),
    )
    monkeypatch.setattr(
        dist_ops,
        "mcast_device_supported",
        lambda dev, use_fabric_handle=False: (probes.append((dev, use_fabric_handle)), True)[1],
    )

    # 1. Omitted modeling_v2 (@disable_v2_by_default): no Helix16 MNNVL eligibility probes,
    # falls back to built-in even if rank 0's CUDA attribute probe would raise.
    with monkeypatch.context() as mp_default:
        mp_default.setattr(
            dist_ops,
            "mcast_device_supported",
            lambda dev, use_fabric_handle=False: (
                probes.append((dev, use_fabric_handle)),
                (_ for _ in ()).throw(RuntimeError("CUDA driver probe failed")),
            )[1],
        )
        assert _resolve_16(modeling_v2=None) == [None] * 16
        assert nvml_calls == []
        assert probes == []
        assert parent.allreduce_calls == 0

    # 2. Healthy 4-node AUTO deployment selects ULL across all 16 ranks with zero TP votes.
    res = _resolve_16(modeling_v2="auto", gpus_per_node=4)
    assert all(cls is not None and cls.__name__ == ull_cls_name for cls in res)
    assert len(nvml_calls) == 16
    assert len(probes) == 16 and all(fabric is True for _, fabric in probes)
    assert parent.allreduce_calls == 0

    # 2b. Explicitly null allreduce_strategy declines before probing or importing the target.
    with monkeypatch.context() as mp_null_ar:
        nvml_calls.clear()
        probes.clear()
        mp_null_ar.delitem(sys.modules, ull_mod_name, raising=False)
        mp_null_ar.setattr(builtins, "__import__", _forbid_ull_import)
        assert (
            _resolve_16(modeling_v2="auto", gpus_per_node=4, allreduce_strategy=None) == [None] * 16
        )
        _, null_req_errs = _resolve_16(
            modeling_v2="require",
            gpus_per_node=4,
            allreduce_strategy=None,
            allow_errors=True,
        )
        assert all(
            isinstance(e, ValueError) and "allreduce_strategy AUTO or MNNVL" in str(e)
            for e in null_req_errs
        ), null_req_errs
        assert nvml_calls == []
        assert probes == []
        assert parent.allreduce_calls == 0

    # 3. Missing CUDA multicast on 4-node layout declines before importing the target.
    with monkeypatch.context() as mp_no_mcast:
        probes.clear()
        mp_no_mcast.delitem(sys.modules, ull_mod_name, raising=False)
        mp_no_mcast.setattr(builtins, "__import__", _forbid_ull_import)
        mp_no_mcast.setattr(
            dist_ops,
            "mcast_device_supported",
            lambda dev, use_fabric_handle=False: (probes.append((dev, use_fabric_handle)), False)[
                1
            ],
        )
        assert _resolve_16(modeling_v2="auto", gpus_per_node=4) == [None] * 16
        assert len(probes) == 16 and all(fabric is True for _, fabric in probes)
        _, req_errs = _resolve_16(modeling_v2="require", gpus_per_node=4, allow_errors=True)
        assert all(
            isinstance(e, ValueError)
            and not isinstance(e, threading.BrokenBarrierError)
            and "CUDA NVLink multicast" in str(e)
            for e in req_errs
        ), req_errs
        assert parent.allreduce_calls == 0

    # 4. Positive CUDA multicast with unavailable NVLinks declines before importing the target.
    with monkeypatch.context() as mp_no_nvlink:
        mp_no_nvlink.delitem(sys.modules, ull_mod_name, raising=False)
        mp_no_nvlink.setattr(builtins, "__import__", _forbid_ull_import)
        mp_no_nvlink.setattr(MnnvlMemory, "supports_mnnvl", staticmethod(lambda: False))
        assert _resolve_16(modeling_v2="auto", gpus_per_node=4) == [None] * 16
        _, req_errs = _resolve_16(modeling_v2="require", gpus_per_node=4, allow_errors=True)
        assert all(
            isinstance(e, ValueError) and "CUDA NVLink multicast" in str(e) for e in req_errs
        ), req_errs

    # 5. Single-node (gpus_per_node=16) preserves AUTO vs explicit MNNVL distinction.
    with monkeypatch.context() as mp_sn:
        mp_sn.delitem(sys.modules, ull_mod_name, raising=False)
        mp_sn.setattr(builtins, "__import__", _forbid_ull_import)
        # Healthy links + positive CUDA attributes still decline under single-node AUTO.
        assert (
            _resolve_16(modeling_v2="auto", gpus_per_node=16, allreduce_strategy="AUTO")
            == [None] * 16
        )
        # Explicit MNNVL declines without multicast and uses POSIX FD (fabric=False) unless forced.
        for force_env, expected_fabric in ((None, False), ("1", True)):
            probes.clear()
            if force_env is None:
                mp_sn.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
            else:
                mp_sn.setenv("TRTLLM_FORCE_MNNVL_AR", force_env)
            mp_sn.setattr(
                dist_ops,
                "mcast_device_supported",
                lambda dev, use_fabric_handle=False: (
                    probes.append((dev, use_fabric_handle)),
                    False,
                )[1],
            )
            assert (
                _resolve_16(modeling_v2="auto", gpus_per_node=16, allreduce_strategy="MNNVL")
                == [None] * 16
            )
            assert len(probes) == 16 and all(fabric is expected_fabric for _, fabric in probes)
    # Capable single-node explicit MNNVL routes to ULL.
    res_sn = _resolve_16(modeling_v2="auto", gpus_per_node=16, allreduce_strategy="MNNVL")
    assert all(cls is not None and cls.__name__ == ull_cls_name for cls in res_sn)

    # 6. Rank-0 CUDA or NVML probe error under explicit opt-in: a legal pinned DSpark draft
    # tactic lets the resolver refuse before probing, while an eligible deployment propagates it.
    with monkeypatch.context() as mp_err:
        nvml_calls.clear()
        probes.clear()
        mp_err.setattr(
            dist_ops,
            "mcast_device_supported",
            lambda dev, use_fabric_handle=False: (
                probes.append((dev, use_fabric_handle)),
                (_ for _ in ()).throw(RuntimeError("CUDA driver probe failed"))
                if parent.Get_rank() == 0
                else True,
            )[1],
        )
        assert (
            _resolve_16(modeling_v2="auto", gpus_per_node=4, draft_moe_tactic="cutlass")
            == [None] * 16
        )
        _, draft_req_errs = _resolve_16(
            modeling_v2="require",
            gpus_per_node=4,
            draft_moe_tactic="cutlass",
            allow_errors=True,
        )
        assert all(isinstance(e, ValueError) and "cutlass" in str(e) for e in draft_req_errs), (
            draft_req_errs
        )
        assert nvml_calls == []
        assert probes == []
        _, eligible_errs = _resolve_16(modeling_v2="auto", gpus_per_node=4, allow_errors=True)
        assert isinstance(eligible_errs[0], RuntimeError) and "CUDA driver probe failed" in str(
            eligible_errs[0]
        )
        assert all(
            isinstance(e, RuntimeError)
            and not isinstance(e, threading.BrokenBarrierError)
            and "other ranks failed to resolve" in str(e)
            for e in eligible_errs[1:]
        ), eligible_errs
        assert len(nvml_calls) == 16
        assert len(probes) == 16
        assert parent.allreduce_calls == 0

    with monkeypatch.context() as mp_nvml_err:
        nvml_calls.clear()
        probes.clear()
        nvml_err = pynvml.NVMLError(pynvml.NVML_ERROR_UNKNOWN)
        mp_nvml_err.setattr(
            MnnvlMemory,
            "supports_mnnvl",
            staticmethod(
                lambda: (
                    nvml_calls.append(parent.Get_rank()),
                    (_ for _ in ()).throw(nvml_err) if parent.Get_rank() == 0 else True,
                )[1]
            ),
        )
        assert (
            _resolve_16(modeling_v2="auto", gpus_per_node=4, draft_moe_tactic="cutlass")
            == [None] * 16
        )
        _, nvml_draft_req_errs = _resolve_16(
            modeling_v2="require",
            gpus_per_node=4,
            draft_moe_tactic="cutlass",
            allow_errors=True,
        )
        assert all(
            isinstance(e, ValueError) and "cutlass" in str(e) for e in nvml_draft_req_errs
        ), nvml_draft_req_errs
        assert nvml_calls == []
        assert probes == []
        _, nvml_eligible_errs = _resolve_16(modeling_v2="auto", gpus_per_node=4, allow_errors=True)
        assert isinstance(nvml_eligible_errs[0], pynvml.NVMLError)
        assert all(
            isinstance(e, RuntimeError)
            and not isinstance(e, threading.BrokenBarrierError)
            and "other ranks failed to resolve" in str(e)
            for e in nvml_eligible_errs[1:]
        ), nvml_eligible_errs
        assert len(nvml_calls) == 16
        assert parent.allreduce_calls == 0
