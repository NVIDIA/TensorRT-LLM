# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra ADP4 routing and replicated weight geometry, without allocating GPU memory."""

import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.nemotron_h import routing
from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.weights import (  # noqa: E501
    MODEL_WEIGHTS,
    _expert_w,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_FAMILY = "tensorrt_llm._torch.modeling_v2.models.nemotron_h"
_GEOMETRY = dict(
    hidden_size=8192,
    vocab_size=131072,
    mamba_num_heads=256,
    mamba_head_dim=64,
    n_groups=8,
    ssm_state_size=128,
    conv_kernel=4,
    num_attention_heads=64,
    num_key_value_heads=2,
    head_dim=128,
    n_routed_experts=512,
    num_experts_per_tok=22,
    moe_intermediate_size=5120,
    moe_latent_size=2048,
    moe_shared_expert_intermediate_size=10240,
    routed_scaling_factor=5.0,
    layer_norm_epsilon=1e-5,
    layers_block_type=["mamba", "attention", "moe"],
)


def _mapping(rank: int = 0, **overrides) -> Mapping:
    fields = dict(
        world_size=4,
        tp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
        enable_attention_dp=True,
        rank=rank,
    )
    fields.update(overrides)
    return Mapping(**fields)


@pytest.mark.parametrize(
    "layout,suffix,main_tactic",
    [
        ("dep4", "Dep4", "trtllm.trtllm_gen.fused_moe.nvfp4"),
        ("dep4", "Dep4CuteDsl", "trtllm.cutedsl.grouped_gemm.nvfp4"),
        ("tep4", "Tep4", "trtllm.trtllm_gen.fused_moe.nvfp4"),
    ],
)
def test_target_recurrent_state_and_moe_tactics(layout, suffix, main_tactic):
    from tensorrt_llm._torch.modeling_v2._router_index import _refuse_unhonored_moe_tactic

    module = import_module(f"{_FAMILY}.nemotron3_ultra_nvfp4__sm_100__{layout}.modeling")
    target = getattr(module, f"ModelingV2Nemotron3UltraNvfp4Sm100{suffix}")
    assert target.resets_recurrent_state_in_context is True
    draft_tactic = "trtllm.cutlass.grouped_gemm.none"
    for tactic, honored in (
        (main_tactic, target.moe_impls_honored),
        (draft_tactic, target.draft_moe_impls_honored),
    ):
        _refuse_unhonored_moe_tactic("tactic", tactic, None, target, honored, "experts")
    with pytest.raises(NoTarget):
        _refuse_unhonored_moe_tactic(
            "tactic", main_tactic, None, target, target.draft_moe_impls_honored, "draft experts"
        )


def _model_config(mapping: Mapping) -> SimpleNamespace:
    return SimpleNamespace(
        pretrained_config=SimpleNamespace(**_GEOMETRY),
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        quant_config=SimpleNamespace(quant_algo=QuantAlgo.MIXED_PRECISION),
        quant_config_dict={
            "backbone.layers.2.mixer.experts": SimpleNamespace(quant_algo=QuantAlgo.NVFP4),
        },
        spec_config=None,
        moe_backend_requested="TRTLLM",
    )


def _llm_args() -> SimpleNamespace:
    return SimpleNamespace(
        lora_config=None,
        max_beam_width=1,
        ray_worker_extension_cls=None,
        prefill_cuda_graph_backend=SimpleNamespace(value="disabled"),
        attn_backend="TRTLLM",
        moe_config=SimpleNamespace(load_balancer=None),
        kv_cache_config=SimpleNamespace(
            dtype="fp8",
            use_kv_cache_manager_v2=True,
            mamba_ssm_cache_dtype="float16",
            mamba_ssm_stochastic_rounding=True,
        ),
        kv_cache_compression_config=None,
    )


@pytest.fixture
def targets(monkeypatch: pytest.MonkeyPatch) -> dict[str, type]:
    """Exercise the route without importing either target's GPU execution kernels."""
    resolved = {}
    for layout, suffix in (("dep4", "Dep4"), ("tep4", "Tep4")):
        name = f"{_FAMILY}.nemotron3_ultra_nvfp4__sm_100__{layout}.modeling"
        module = ModuleType(name)
        class_name = f"ModelingV2Nemotron3UltraNvfp4Sm100{suffix}"
        target = type(class_name, (), {"__module__": name})
        setattr(module, class_name, target)
        monkeypatch.setitem(sys.modules, name, module)
        resolved[layout] = target
        if layout == "dep4":
            cute_name = f"{class_name}CuteDsl"
            cute_target = type(cute_name, (), {"__module__": name})
            setattr(module, cute_name, cute_target)
            resolved["cutedsl"] = cute_target
    return resolved


@pytest.mark.parametrize(
    "attention_dp, backend, layout",
    [
        (True, "TRTLLM", "dep4"),
        (True, "AUTO", "dep4"),
        (True, "CUTEDSL", "cutedsl"),
        (False, "TRTLLM", "tep4"),
    ],
)
def test_real_mapping_selects_attention_layout(
    targets, attention_dp: bool, backend: str, layout: str
) -> None:
    mapping = _mapping(enable_attention_dp=attention_dp)
    # The engine's Mapping retains raw TP4 even when attention executes locally.
    assert mapping.attn_tp_size == 4
    config = _model_config(mapping)
    config.moe_backend_requested = backend
    assert routing.route(config, _llm_args(), (10, 0)) is targets[layout]


def test_routed_expert_quantization(targets) -> None:
    config = _model_config(_mapping())
    experts = "backbone.layers.2.mixer.experts"
    nvfp4 = config.quant_config_dict.pop(experts)
    config.quant_config_dict = {
        f"{experts}.{expert}.{projection}": nvfp4
        for expert in range(config.pretrained_config.n_routed_experts)
        for projection in ("up_proj", "down_proj")
    }
    bf16 = SimpleNamespace(quant_algo=None)
    config.pretrained_config.num_nextn_predict_layers = 1
    config.pretrained_config.mtp_layers_block_type = ["attention", "moe"]
    config.spec_config = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_mtp_eagle_one_model=lambda: True),
        use_dynamic_tree=False,
        uses_replacement_heads=False,
        sa_config=None,
        max_draft_len=5,
        draft_moe_dtype="auto",
    )
    config.quant_config_dict["mtp.layers.1.mixer.experts.0.up_proj"] = bf16
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]

    last = f"{experts}.511.down_proj"
    del config.quant_config_dict[last]
    with pytest.raises(NoTarget, match="511.down_proj"):
        routing.route(config, _llm_args(), (10, 0))
    config.quant_config_dict[experts] = nvfp4
    config.quant_config_dict[last] = bf16
    with pytest.raises(NoTarget, match="511.down_proj"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize(
    "attention_dp,backend,expected_target",
    [(False, "TRTLLM", None), (True, "TRTLLM", "Dep4"), (True, "CUTEDSL", "Dep4CuteDsl")],
)
def test_breakable_prefill_requires_attention_dp(
    monkeypatch: pytest.MonkeyPatch, attention_dp: bool, backend: str, expected_target: str | None
) -> None:
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs

    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 0))
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2="require",
        prefill_cuda_graph_backend="breakable",
        kv_cache_config=KvCacheConfig(
            dtype="fp8", use_kv_cache_manager_v2=True, mamba_ssm_cache_dtype="float16"
        ),
    )
    config = _model_config(_mapping(enable_attention_dp=attention_dp))
    config.pretrained_config.architectures = ["NemotronHForCausalLM"]
    config.moe_backend_requested = backend
    config.moe_tactic = config.moe_load_balancer = None
    if expected_target is None:
        with pytest.raises(ValueError, match="TEP4.*breakable"):
            _router_index.modeling_v2_resolve(config, args)
    else:
        target = _router_index.modeling_v2_resolve(config, args)
        assert target is not None
        assert target.__name__ == f"ModelingV2Nemotron3UltraNvfp4Sm100{expected_target}"


def test_cutedsl_refuses_unvalidated_tep4() -> None:
    config = _model_config(_mapping(enable_attention_dp=False))
    config.moe_backend_requested = "CUTEDSL"
    with pytest.raises(NoTarget, match="CuteDSL with ADP4"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize(
    "attention_dp, backend, compact",
    [
        (True, "TRTLLM", "1"),
        (True, "CUTEDSL", "0"),
        (False, "TRTLLM", "1"),
    ],
)
def test_unpadded_prefill_requires_compact_cutedsl_adp4(
    monkeypatch, attention_dp: bool, backend: str, compact: str
) -> None:
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_UNPAD_MOE", "1")
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", compact)
    config = _model_config(_mapping(enable_attention_dp=attention_dp))
    config.moe_backend_requested = backend
    with pytest.raises(NoTarget, match="unpadded prefill MoE requires"):
        routing.route(config, _llm_args(), (10, 0))


def test_unpadded_prefill_selects_cutedsl_adp4(targets, monkeypatch) -> None:
    monkeypatch.setattr(routing, "mpi_disabled", lambda: False)
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_UNPAD_MOE", "1")
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", "1")
    config = _model_config(_mapping())
    config.moe_backend_requested = "CUTEDSL"
    assert routing.route(config, _llm_args(), (10, 0)) is targets["cutedsl"]


def test_unpadded_prefill_refuses_breakable_prefill_graphs(monkeypatch) -> None:
    monkeypatch.setattr(routing, "mpi_disabled", lambda: False)
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_UNPAD_MOE", "1")
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", "1")
    config = _model_config(_mapping())
    config.moe_backend_requested = "CUTEDSL"
    args = _llm_args()
    args.prefill_cuda_graph_backend.value = "breakable"
    with pytest.raises(NoTarget, match="eager prefill"):
        routing.route(config, args, (10, 0))


def test_unpadded_prefill_refuses_unvalidated_pg_mode(monkeypatch) -> None:
    monkeypatch.setattr(routing, "mpi_disabled", lambda: True)
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_UNPAD_MOE", "1")
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", "1")
    config = _model_config(_mapping())
    config.moe_backend_requested = "CUTEDSL"
    with pytest.raises(NoTarget, match="MPI ADP4"):
        routing.route(config, _llm_args(), (10, 0))


def test_expert_weight_rows_match_backend_layout() -> None:
    rows = torch.arange(128, dtype=torch.uint8)[:, None].expand(128, 16).contiguous()
    cute = _expert_w(rows, SimpleNamespace(moe_backend="CUTEDSL"))
    gen = _expert_w(rows, SimpleNamespace(moe_backend="TRTLLM"))
    assert torch.equal(cute, rows)
    assert not torch.equal(gen, rows)
    assert torch.equal(gen.sort(dim=0).values, rows)


@pytest.mark.parametrize(
    "mapping_overrides, reason",
    [
        ({"enable_lm_head_tp_in_adp": True}, "full-vocabulary LM head"),
        ({"world_size": 8, "tp_size": 8, "moe_ep_size": 8}, "single-node attention"),
    ],
    ids=["head-tp", "wrong-world-size"],
)
def test_adp4_refuses_unsupported_layout(mapping_overrides: dict, reason: str) -> None:
    with pytest.raises(NoTarget, match=reason):
        routing.route(_model_config(_mapping(**mapping_overrides)), _llm_args(), (10, 0))


@pytest.mark.parametrize("rank", range(4))
def test_adp4_replicates_attention_and_ssm_but_splits_experts(rank: int) -> None:
    core = SimpleNamespace(model_config=_model_config(_mapping(rank)))
    dims = MODEL_WEIGHTS.dims(core)
    assert (dims.tp, dims.tp_rank) == (1, 0)
    assert (dims.q_heads_r, dims.kv_heads, dims.qkv_r) == (64, 2, 8704)
    assert (dims.heads_r, dims.groups_r, dims.d_inner_r, dims.gn_r) == (256, 8, 16384, 1024)
    assert (dims.conv_r, dims.in_proj_r, dims.shared_r) == (18432, 35072, 10240)
    assert (dims.local_experts, dims.expert_offset) == (128, 128 * rank)
    sources = MODEL_WEIGHTS.manifest(core)["l2_ex_fc1_w"]
    assert len(sources) == 128
    assert sources[0][0][0] == f"backbone.layers.2.mixer.experts.{128 * rank}.up_proj.weight"
    assert sources[-1][0][0] == f"backbone.layers.2.mixer.experts.{128 * rank + 127}.up_proj.weight"


def test_adp4_trunk_and_mtp_declare_full_attention_shapes_on_meta() -> None:
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.nemotron3_ultra_nvfp4__sm_100__dep4.mtp import (  # noqa: E501
        UltraMtpLayer,
    )

    config = _model_config(_mapping(rank=3))
    core = SimpleNamespace(model_config=config)
    with torch.device("meta"):
        trunk = MODEL_WEIGHTS.declare(MODEL_WEIGHTS.dims(core))
        draft = UltraMtpLayer(config, layer_idx=3)

    assert trunk["embed"].shape == (131072, 8192)
    assert trunk["l0_in_proj_w"].shape == (35072, 8192)
    assert trunk["l0_conv_w"].shape == (18432, 4)
    assert trunk["l1_qkv_w"].shape == (8704, 8192)
    assert trunk["l1_o_w"].shape == (8192, 8192)
    assert trunk["l2_ex_fc1_w"].shape == (128, 5120, 1024)
    assert trunk["l2_sh_up_w"].shape == (10240, 8192)
    assert (draft.q_heads, draft.kv_heads, draft.num_local_experts) == (64, 2, 128)
    assert draft.w["qkv"].shape == (8704, 8192)
    assert draft.w["o_proj"].shape == (8192, 8192)
    assert draft.w["shared_up"].shape == (10240, 8192)
    assert draft.w["expert_up"].shape == (128, 5120, 2048)
    assert all(param.device.type == "meta" for param in (*trunk.values(), *draft.parameters()))
