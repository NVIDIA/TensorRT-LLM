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

import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl import routing
from tensorrt_llm.mapping import Mapping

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
}

_TARGET_CLASSES = {
    "kimi_k3_nvfp4__sm_107__tp1": "ModelingV2KimiK3Nvfp4Sm107Tp1",
    "kimi_k3_nvfp4__sm_107__helix8_moeep8": "ModelingV2KimiK3Nvfp4Sm107Helix8Moeep8",
    "kimi_k3_nvfp4__sm_107__helix8_moetp2ep4": "ModelingV2KimiK3Nvfp4Sm107Helix8Moetp2ep4",
    "kimi_k3_nvfp4__sm_107__dep16": "ModelingV2KimiK3Nvfp4Sm107Dep16",
    "kimi_k3_nvfp4__sm_107__helix16_moetp16ep1": "ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1",
}


_MLA_LAYERS = (*range(3, 91, 4), 91, 92)


def _text_config():
    return SimpleNamespace(
        model_type="kimi_k3",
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
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _route_name(model_config, llm_args) -> str:
    return routing._check_sm107(model_config, llm_args)


@pytest.mark.parametrize("stem", sorted(_RECIPE_TARGETS))
@pytest.mark.parametrize("role", ["ctx", "gen"])
def test_each_recipe_role_routes_to_its_target(stem, role):
    worker = _worker(stem, role)
    expected = _RECIPE_TARGETS[stem][0 if role == "ctx" else 1]
    args = _llm_args(worker, env_overrides={**_recipe_env(stem), "TRTLLM_DISAGG_ROLE": role})
    assert _route_name(_model_config(_mapping(worker)), args) == expected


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


def test_route_returns_the_target_class_only_on_sm107():
    worker = _worker(_HELIX8_EP8_RECIPE, "gen")
    model_config, llm_args = _model_config(_mapping(worker)), _llm_args(worker)
    cls = routing.route(model_config, llm_args, _SM107)
    assert cls.__name__ == _TARGET_CLASSES["kimi_k3_nvfp4__sm_107__helix8_moeep8"]
    assert cls.__module__ == f"{_FAMILY}.kimi_k3_nvfp4__sm_107__helix8_moeep8.modeling"
    with pytest.raises(NoTarget):
        routing.route(model_config, llm_args, (10, 3))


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
    # F2: non-CUTEDSL drafter backend or non-MLA / markov_rank=0 drafter checkpoint.
    with pytest.raises(NoTarget, match="attention_backend='VANILLA'"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(
                speculative_config=SimpleNamespace(max_draft_len=7, attention_backend="VANILLA")
            ),
        )
    bad_gqa = tmp_path / "gqa_drafter"
    bad_gqa.mkdir()
    (bad_gqa / "config.json").write_text('{"model_type": "dspark"}', encoding="utf-8")
    with pytest.raises(NoTarget, match="kv_lora_rank"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(
                speculative_config=SimpleNamespace(max_draft_len=7, speculative_model=str(bad_gqa))
            ),
        )
    no_markov = tmp_path / "no_markov_drafter"
    no_markov.mkdir()
    (no_markov / "config.json").write_text(
        '{"kv_lora_rank": 512, "dspark_config": {"markov_rank": 0}}', encoding="utf-8"
    )
    with pytest.raises(NoTarget, match="markov_rank=0"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(
                speculative_config=SimpleNamespace(
                    max_draft_len=7, speculative_model=str(no_markov)
                )
            ),
        )
    good_drafter = tmp_path / "good_drafter"
    good_drafter.mkdir()
    (good_drafter / "config.json").write_text(
        '{"kv_lora_rank": 512, "dspark_config": {"markov_rank": 64}}', encoding="utf-8"
    )
    assert _route_name(
        _model_config(_helix16_moetp16()),
        _ull_args(
            speculative_config=SimpleNamespace(
                max_draft_len=7, attention_backend="CUTEDSL", speculative_model=str(good_drafter)
            )
        ),
    ).endswith("__helix16_moetp16ep1")
    # F3: Ray orchestrator is unsupported by ULL repurposed collectives.
    with pytest.raises(NoTarget, match="orchestrator_type='ray'"):
        _route_name(_model_config(_helix16_moetp16()), _ull_args(orchestrator_type="ray"))
    # F5: TLLM_OVERRIDE_LAYER_NUM truncates past the fixed 93-layer K3 schedule.
    with pytest.raises(NoTarget, match="TLLM_OVERRIDE_LAYER_NUM='91'"):
        _route_name(
            _model_config(_helix16_moetp16()),
            _ull_args(env_overrides=_ull_env(TLLM_OVERRIDE_LAYER_NUM="91")),
        )
    assert _route_name(
        _model_config(_helix16_moetp16()),
        _ull_args(env_overrides=_ull_env(TLLM_OVERRIDE_LAYER_NUM="93")),
    ).endswith("__helix16_moetp16ep1")
    # F6: disabled MLA output gate or BF16 layer-0 KDA projections.
    mc_nogate = _model_config(_helix16_moetp16())
    mc_nogate.pretrained_config.text_config.mla_use_output_gate = False
    with pytest.raises(NoTarget, match="mla_use_output_gate"):
        _route_name(mc_nogate, _ull_args())
    mc_bf16_kda = _model_config(_helix16_moetp16())
    mc_bf16_kda.quant_config_dict = {
        "language_model.model.layers.0.self_attn.o_proj": SimpleNamespace(quant_algo=None)
    }
    with pytest.raises(NoTarget, match="layer-0 KDA projections"):
        _route_name(mc_bf16_kda, _ull_args())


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
