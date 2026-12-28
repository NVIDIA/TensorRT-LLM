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
    n_group=1,
    topk_group=1,
    n_shared_experts=1,
    ssm_state_size=128,
    conv_kernel=4,
    num_attention_heads=64,
    num_key_value_heads=2,
    head_dim=128,
    attention_bias=False,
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
    config = SimpleNamespace(chunk_size=128)
    shell = SimpleNamespace(
        model=SimpleNamespace(cake_d={}), model_config=SimpleNamespace(pretrained_config=config)
    )
    assert target.mamba_prefill_fallback_tokens(shell) == 0
    shell.model.cake_d = {0: torch.empty(1, dtype=torch.bfloat16)}
    assert target.mamba_prefill_fallback_tokens(shell) == 16385
    config.chunk_size = 256
    assert target.mamba_prefill_fallback_tokens(shell) == 0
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
    fp8 = SimpleNamespace(quant_algo=QuantAlgo.FP8)
    return SimpleNamespace(
        pretrained_config=SimpleNamespace(**_GEOMETRY, architectures=["NemotronHForCausalLM"]),
        mm_encoder_only=False,
        modeling_v2_target=None,
        extra_attrs={},
        mapping=mapping,
        torch_dtype=torch.bfloat16,
        force_dynamic_quantization=False,
        quant_config=SimpleNamespace(
            quant_algo=QuantAlgo.MIXED_PRECISION,
            kv_cache_quant_algo=QuantAlgo.FP8,
            exclude_modules=[],
        ),
        quant_config_dict={
            "backbone.layers.0.mixer.in_proj": fp8,
            "backbone.layers.0.mixer.out_proj": fp8,
            "backbone.layers.2.mixer.shared_experts.up_proj": fp8,
            "backbone.layers.2.mixer.shared_experts.down_proj": fp8,
            "backbone.layers.2.mixer.experts": SimpleNamespace(quant_algo=QuantAlgo.NVFP4),
        },
        spec_config=None,
        sparse_attention_config=None,
        max_num_tokens=4096,
        max_seq_len=8192,
        max_batch_size=16,
        moe_backend_requested="TRTLLM",
        moe_backend="TRTLLM",
        moe_tactic=None,
        moe_max_num_tokens=None,
        moe_disable_finalize_fusion=False,
        moe_load_balancer=None,
    )


def _llm_args() -> SimpleNamespace:
    return SimpleNamespace(
        lora_config=None,
        model_fields_set={"modeling_v2"},
        enable_return_routed_experts=False,
        max_batch_size=16,
        max_seq_len=8192,
        disable_overlap_scheduler=False,
        max_beam_width=1,
        ray_worker_extension_cls=None,
        prefill_cuda_graph_backend=SimpleNamespace(value="disabled"),
        attn_backend="TRTLLM",
        moe_config=SimpleNamespace(load_balancer=None),
        kv_cache_config=SimpleNamespace(
            dtype="fp8",
            max_tokens=None,
            max_attention_window=None,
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


def _enable_mtp(config: SimpleNamespace, **options) -> None:
    from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

    config.pretrained_config.num_nextn_predict_layers = 1
    config.pretrained_config.mtp_layers_block_type = ["attention", "moe"]
    options.setdefault("max_draft_len", 5)
    if "moe_tactic" not in options:
        options.setdefault("moe_backend", "CUTLASS")
    config.spec_config = MTPDecodingConfig(**options)


def test_routed_expert_quantization(targets) -> None:
    config = _model_config(_mapping())
    experts = "backbone.layers.2.mixer.experts"
    nvfp4 = config.quant_config_dict.pop(experts)
    config.quant_config_dict.update(
        {
            f"{experts}.{expert}.{projection}": nvfp4
            for expert in range(config.pretrained_config.n_routed_experts)
            for projection in ("up_proj", "down_proj")
        }
    )
    bf16 = SimpleNamespace(quant_algo=None)
    _enable_mtp(config)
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
    [(False, "TRTLLM", "Tep4"), (True, "TRTLLM", "Dep4"), (True, "CUTEDSL", "Dep4CuteDsl")],
)
def test_breakable_prefill_selects_matching_target(
    monkeypatch: pytest.MonkeyPatch, attention_dp: bool, backend: str, expected_target: str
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
    config.moe_backend_requested = backend
    target = _router_index.modeling_v2_resolve(config, args)
    assert target is not None
    assert target.__name__ == f"ModelingV2Nemotron3UltraNvfp4Sm100{expected_target}"


@pytest.mark.parametrize(
    "mode,attention_dp,backend,supported",
    [
        ("require", False, "TRTLLM", True),
        ("auto", True, "TRTLLM", True),
        ("require", True, "CUTEDSL", True),
        ("off", False, "TRTLLM", False),
        ("auto", False, "TRTLLM", False),
    ],
)
def test_ultra_periodic_conversation_snapshots(monkeypatch, mode, attention_dp, backend, supported):
    from unittest.mock import Mock

    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm._torch.pyexecutor import model_loader
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs
    from tensorrt_llm.models.modeling_utils import QuantConfig

    # An unsupported GPU exercises the built-in fallback after the defaults pass.
    capability = (9, 0) if mode == "auto" and not supported else (10, 0)
    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: capability)
    monkeypatch.setattr(
        model_loader, "modeling_v2_resolve_on_all_ranks", _router_index.modeling_v2_resolve
    )
    base = _model_config(_mapping(enable_attention_dp=attention_dp))
    base.pretrained_config.hybrid_override_pattern = "M*E"
    base.pretrained_config.torch_dtype = torch.bfloat16
    base.pretrained_config.num_hidden_layers = 3
    config = ModelConfig(
        pretrained_config=base.pretrained_config,
        mapping=base.mapping,
        moe_backend=backend,
        moe_backend_requested=backend,
        quant_config=QuantConfig(
            quant_algo=QuantAlgo.MIXED_PRECISION, kv_cache_quant_algo=QuantAlgo.FP8
        ),
        quant_config_dict=base.quant_config_dict,
    )
    kv = KvCacheConfig(
        dtype="fp8",
        use_kv_cache_manager_v2=True,
        enable_block_reuse=True,
        mamba_ssm_cache_dtype="float16",
        block_reuse_config={"policy": "per_conversation"},
        mamba_state_config={"periodic_snapshot_interval": 64},
    )
    args = TorchLlmArgs(model="/tmp/dummy_model", modeling_v2=mode, kv_cache_config=kv)
    loader = Mock()
    loader.load_config.return_value = config
    args = model_loader.ModelLoader.load_config_and_apply_defaults("/tmp/dummy_model", args, loader)
    assert args.kv_cache_config.mamba_state_config.periodic_snapshot_interval == (
        0 if mode == "off" else 64
    )
    worker = model_loader.ModelLoader(args, config.mapping, None, None, 128, 128)
    resolved = worker._load_and_validate_config("/tmp/dummy_model", loader)
    assert (resolved.modeling_v2_target is not None) is supported
    assert args.kv_cache_config.mamba_state_config.periodic_snapshot_interval == (
        64 if supported else 0
    )
    assert args.kv_cache_config.enable_block_reuse is supported
    assert kv.mamba_state_config.periodic_snapshot_interval == 64


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_resolver_dispatches_pinned_trunk_and_rejects_incompatible_options(mode, monkeypatch):
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, SkipSoftmaxAttentionConfig, TorchLlmArgs

    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 0))
    config = _model_config(_mapping())
    _enable_mtp(config)
    config.moe_backend_requested = "AUTO"
    config.moe_tactic = "trtllm.cutedsl.grouped_gemm.nvfp4"
    config.moe_backend = ModelConfig.pinned_moe_backend(
        config.moe_tactic,
        config.quant_config,
        config.quant_config_dict,
        architecture=config.pretrained_config.architectures[0],
    )
    args = TorchLlmArgs(
        model="/tmp/dummy_model",
        modeling_v2=mode,
        max_seq_len=8192,
        max_batch_size=16,
        prefill_cuda_graph_backend="disabled",
        kv_cache_config=KvCacheConfig(
            dtype="fp8", use_kv_cache_manager_v2=True, mamba_ssm_cache_dtype="float16"
        ),
    )
    target = _router_index.modeling_v2_resolve(config, args)
    assert target.__name__ == "ModelingV2Nemotron3UltraNvfp4Sm100Dep4CuteDsl"

    config.sparse_attention_config = SkipSoftmaxAttentionConfig(threshold_scale_factor=0.5)
    if mode == "auto":
        assert _router_index.modeling_v2_resolve(config, args) is None
    else:
        with pytest.raises(ValueError, match="skip_softmax"):
            _router_index.modeling_v2_resolve(config, args)


@pytest.fixture
def resolve_ultra(monkeypatch):
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig, TorchLlmArgs

    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 0))

    def resolve(config, mode="require", **kwargs):
        args = TorchLlmArgs(
            model="/tmp/dummy_model",
            max_batch_size=2,
            max_seq_len=8192,
            prefill_cuda_graph_backend="disabled",
            kv_cache_config=KvCacheConfig(
                dtype="fp8", use_kv_cache_manager_v2=True, mamba_ssm_cache_dtype="float16"
            ),
            **({"modeling_v2": mode} if mode else {}),
            **kwargs,
        )
        return _router_index.modeling_v2_resolve(config, args)

    return resolve


@pytest.mark.parametrize("attention_dp", [True, False])
def test_positive_variable_width_fallback(resolve_ultra, attention_dp):
    from tensorrt_llm._torch.pyexecutor.model_loader import _validate_mtp_schedule

    config = _model_config(_mapping(enable_attention_dp=attention_dp))
    _enable_mtp(
        config, max_draft_len=2, draft_len_schedule={1: 2, 2: 1}, use_rejection_sampling=False
    )
    assert resolve_ultra(config, "auto") is None
    with pytest.raises(ValueError, match="fixed draft width"):
        resolve_ultra(config)
    # V1 can vary widths on TEP4. Its draft MoE still needs lockstep on ADP4.
    args = _llm_args()
    args.max_batch_size = 2
    if attention_dp:
        with pytest.raises(ValueError, match="collectives"):
            _validate_mtp_schedule(config, args, config.max_num_tokens)
    else:
        _validate_mtp_schedule(config, args, config.max_num_tokens)


@pytest.mark.parametrize("trunk,draft", [(True, False), (False, True), (True, True)])
def test_partial_tactics_use_independent_expert_formats(resolve_ultra, trunk, draft):
    config = _model_config(_mapping())
    config.moe_backend_requested = "AUTO"
    if trunk:
        config.moe_tactic = "trtllm.trtllm_gen.fused_moe"
    _enable_mtp(config, **({"moe_tactic": "trtllm.cutlass.grouped_gemm"} if draft else {}))
    config.quant_config_dict["mtp.layers.1.mixer.experts"] = SimpleNamespace(
        quant_algo=QuantAlgo.NO_QUANT
    )
    assert resolve_ultra(config).__name__ == "ModelingV2Nemotron3UltraNvfp4Sm100Dep4"
    if draft:
        config.spec_config.moe_tactic = "trtllm.cutlass.grouped_gemm.fp8"
        with pytest.raises(ValueError, match="moe_tactic"):
            resolve_ultra(config)


@pytest.mark.parametrize("attention_dp", [True, False])
def test_static_scales_and_route_capture_requirements(resolve_ultra, attention_dp):
    config = _model_config(_mapping(enable_attention_dp=attention_dp))
    assert resolve_ultra(config) is not None
    for mode in ("auto", "require"):
        with pytest.raises(ValueError, match="enable_return_routed_experts"):
            resolve_ultra(config, mode, enable_return_routed_experts=True)
    assert resolve_ultra(config, None, enable_return_routed_experts=True) is None
    config.force_dynamic_quantization = True
    for mode in ("auto", "require"):
        with pytest.raises(ValueError, match="force_dynamic_quantization"):
            resolve_ultra(config, mode)
    assert resolve_ultra(config, None) is None


@pytest.mark.parametrize("attention_dp", [True, False])
@pytest.mark.parametrize(
    "flag,value",
    [
        ("ENABLE_PERFECT_ROUTER", "1"),
        ("ENABLE_PERFECT_ROUTER", "expert_ids"),
        ("EXPERT_STATISTIC_ITER_RANGE", "30-40"),
    ],
)
def test_router_diagnostics(monkeypatch, resolve_ultra, attention_dp, flag, value):
    config = _model_config(_mapping(enable_attention_dp=attention_dp))
    monkeypatch.setenv(flag, value)
    with pytest.raises(ValueError, match=flag):
        resolve_ultra(config)
    assert resolve_ultra(config, "auto") is None


@pytest.mark.parametrize("attention_dp", [True, False])
def test_attention_bias_and_per_layer_top_k(resolve_ultra, attention_dp):
    config = _model_config(_mapping(enable_attention_dp=attention_dp))
    cfg = config.pretrained_config
    cfg.attention_bias = True
    assert resolve_ultra(config, "auto") is None
    with pytest.raises(ValueError, match="attention_bias"):
        resolve_ultra(config)
    cfg.attention_bias = False
    cfg.block_configs = [{}, {}, {"num_experts_per_tok": None}]
    assert resolve_ultra(config) is not None
    cfg.block_configs[2] = SimpleNamespace(num_experts_per_tok=8)
    with pytest.raises(ValueError, match="layer 2 num_experts_per_tok=8"):
        resolve_ultra(config)
    assert resolve_ultra(config, "auto") is None
    cfg.n_group = 32
    config.max_num_tokens = 65537
    _enable_mtp(config)
    with pytest.raises(ValueError, match="draft num_experts_per_tok=22"):
        resolve_ultra(config, "auto")


def test_cutedsl_refuses_unvalidated_tep4() -> None:
    config = _model_config(_mapping(enable_attention_dp=False))
    config.moe_backend_requested = "CUTEDSL"
    with pytest.raises(NoTarget, match="CuteDSL with ADP4"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize(
    "projection",
    [
        "backbone.layers.0.mixer.in_proj",
        "backbone.layers.0.mixer.out_proj",
        "backbone.layers.0.mixer.norm",
        "backbone.layers.1.mixer.q_proj",
        "backbone.layers.1.mixer.o_proj",
        "backbone.layers.2.mixer.shared_experts.up_proj",
        "backbone.layers.2.mixer.fc1_latent_proj",
        "mtp.layers.0.eh_proj",
        "mtp.layers.0.mixer.v_proj",
        "mtp.layers.1.final_layernorm",
        "mtp.layers.1.mixer.shared_experts.down_proj",
        "mtp.layers.1.mixer.experts.511.up_proj",
    ],
)
def test_projection_quantization(targets, projection):
    config = _model_config(_mapping())
    config.quant_config_dict[projection] = SimpleNamespace(quant_algo=QuantAlgo.NVFP4)
    if projection.startswith("mtp."):
        assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
        _enable_mtp(config)
    with pytest.raises(NoTarget, match=projection):
        routing.route(config, _llm_args(), (10, 0))


def test_source_kv_and_untied_head_required(targets):
    config = _model_config(_mapping())
    args = _llm_args()
    assert args.kv_cache_config.dtype == "fp8"
    config.quant_config.kv_cache_quant_algo = None
    with pytest.raises(NoTarget, match="source checkpoint"):
        routing.route(config, args, (10, 0))
    config.quant_config.kv_cache_quant_algo = QuantAlgo.FP8
    config.pretrained_config.tie_word_embeddings = True
    with pytest.raises(NoTarget, match="lm_head"):
        routing.route(config, args, (10, 0))


@pytest.mark.parametrize(
    "excluded",
    [
        "backbone.layers.2.mixer.experts",
        "model.layers.2.mixer.experts.511.*",
        "*.experts.511.down_proj",
        r"re:model[.]layers[.]2[.]mixer[.]experts[.]511",
    ],
)
def test_excluded_remote_expert_refused(targets, excluded):
    config = _model_config(_mapping())
    config.quant_config.exclude_modules = [excluded]
    with pytest.raises(NoTarget, match="excluded projection"):
        routing.route(config, _llm_args(), (10, 0))


def test_dense_no_quant_and_mapped_aliases(targets):
    config = _model_config(_mapping())
    dense = SimpleNamespace(quant_algo=QuantAlgo.NO_QUANT)
    quants = config.quant_config_dict
    quants["lm_head"] = dense
    quants["backbone.layers.0.mixer.conv1d"] = dense
    quants["model.layers.0.mixer.in_proj"] = quants.pop("backbone.layers.0.mixer.in_proj")
    quants["model.layers.3.layers.1.mixer.experts.511.down_proj"] = SimpleNamespace(
        quant_algo=QuantAlgo.NVFP4
    )
    config.quant_config.exclude_modules = ["lm_head", "mtp*", "*.mixer.conv1d"]
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    _enable_mtp(config)
    with pytest.raises(NoTarget, match="mtp.layers.1.mixer.experts.511"):
        routing.route(config, _llm_args(), (10, 0))
    quants["model.layers.3.layers.1.mixer.experts.511.down_proj"] = dense
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    quants["backbone.layers.0.mixer.in_proj.weight"] = dense
    with pytest.raises(NoTarget, match="in_proj.weight"):
        routing.route(config, _llm_args(), (10, 0))


def test_cutedsl_tactic_and_finalize(targets, monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.adp_moe_config import compact_moe_enabled

    monkeypatch.delenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", raising=False)
    config = _model_config(_mapping())
    config.moe_backend_requested = "AUTO"
    config.moe_backend = "CUTEDSL"
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    config.moe_tactic = "trtllm.cutedsl.grouped_gemm.nvfp4"
    assert routing.route(config, _llm_args(), (10, 0)) is targets["cutedsl"]
    assert compact_moe_enabled("CUTEDSL")
    assert not compact_moe_enabled("TRTLLM")
    config.moe_disable_finalize_fusion = True
    with pytest.raises(NoTarget, match="fused MoE"):
        routing.route(config, _llm_args(), (10, 0))


def test_force_compact_trtllm_refused_before_construction(targets, monkeypatch):
    monkeypatch.setenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", "1")
    config = _model_config(_mapping())
    with pytest.raises(NoTarget, match="compact MoE"):
        routing.route(config, _llm_args(), (10, 0))
    config.mapping = _mapping(enable_attention_dp=False)
    assert routing.route(config, _llm_args(), (10, 0)) is targets["tep4"]


@pytest.mark.parametrize("flag", ["TRTLLM_ULTRA_ADP4_UNPAD_MOE", "TRTLLM_ULTRA_MTP_LAST_QUERY"])
def test_retired_experiments_refused(monkeypatch, flag):
    monkeypatch.setenv(flag, "1")
    with pytest.raises(NoTarget, match=flag):
        routing.route(_model_config(_mapping()), _llm_args(), (10, 0))


def test_expert_and_step_token_limits(targets):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.adp_moe_config import moe_token_cap

    config = _model_config(_mapping())
    for cap, expected in ((None, 8192), (512, 512), (16384, 8192)):
        config.moe_max_num_tokens = cap
        assert moe_token_cap(config) == expected
        assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    config.moe_max_num_tokens = 0
    with pytest.raises(ValueError, match="moe_config.max_num_tokens"):
        routing.route(config, _llm_args(), (10, 0))
    config.moe_max_num_tokens = None
    config.max_num_tokens = 65537
    with pytest.raises(NoTarget, match="max_num_tokens"):
        routing.route(config, _llm_args(), (10, 0))


def test_vocab_partition_required_only_for_tep4(targets):
    config = _model_config(_mapping())
    config.pretrained_config.vocab_size += 1
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    config.mapping = _mapping(enable_attention_dp=False)
    with pytest.raises(NoTarget, match="vocab_size"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize("groups, selected", [(3, 3), (0, 0), (8, 9), (256, 1)])
def test_invalid_group_geometry(groups, selected):
    config = _model_config(_mapping())
    config.pretrained_config.n_group = groups
    config.pretrained_config.topk_group = selected
    with pytest.raises(ValueError, match="n_group"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize("selected", [1, 2])
def test_moe_pruning_is_distinct_from_mamba_groups(targets, selected):
    config = _model_config(_mapping())
    config.pretrained_config.n_group = config.pretrained_config.topk_group = 2
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    config.pretrained_config.n_group = 8
    config.pretrained_config.topk_group = selected
    with pytest.raises(ValueError, match="top-22"):
        routing.route(config, _llm_args(), (10, 0))
    config.moe_backend_requested = config.moe_backend = "CUTEDSL"
    with pytest.raises(NoTarget, match="group pruning"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize("attention_dp", [True, False])
@pytest.mark.parametrize(
    "options",
    [
        {"draft_len_schedule": {1: 5}},
        {"draft_len_schedule": {1: 5, 2: 1}},
        {"max_concurrency": 1},
        {"acceptance_rate_window_size": 16, "acceptance_rate_threshold": 0.5},
    ],
)
def test_variable_mtp_width_refused(attention_dp, options):
    config = _model_config(_mapping(enable_attention_dp=attention_dp))
    _enable_mtp(config, **options)
    with pytest.raises(NoTarget, match="fixed draft width"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize("backend", [None, "TRTLLM", "CUTEDSL"])
def test_incompatible_draft_backend(backend):
    config = _model_config(_mapping())
    _enable_mtp(config)
    config.spec_config.moe_backend = backend
    with pytest.raises(NoTarget, match="CUTLASS draft"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize("separate", [True, False])
def test_fixed_mtp_width_full_history_and_token_clamp(targets, separate):
    config = _model_config(_mapping())
    _enable_mtp(config, draft_len_schedule={16: 5})
    config.spec_config._allow_separate_draft_kv_cache = separate
    args = _llm_args()
    cache = args.kv_cache_config
    cache.max_attention_window = [8192]
    assert routing.route(config, args, (10, 0)) is targets["dep4"]
    assert cache.max_attention_window == [8192]
    cache.max_tokens = 2048
    cache.max_attention_window = [2044]  # Four extra slots for a five-token draft.
    assert routing.route(config, args, (10, 0)) is targets["dep4"]
    cache.max_attention_window = [2043]
    with pytest.raises(NoTarget, match="max_attention_window"):
        routing.route(config, args, (10, 0))


def test_window_restriction_only_affects_attention_layers(targets):
    config = _model_config(_mapping())
    args = _llm_args()
    args.kv_cache_config.max_attention_window = [4096]
    with pytest.raises(NoTarget, match="max_attention_window"):
        routing.route(config, args, (10, 0))
    args.kv_cache_config.max_tokens = 2048
    assert routing.route(config, args, (10, 0)) is targets["dep4"]
    args.kv_cache_config.max_tokens = None
    args.kv_cache_config.max_attention_window = [512, 8192, 256]
    assert routing.route(config, args, (10, 0)) is targets["dep4"]
    _enable_mtp(config)
    config.spec_config._allow_separate_draft_kv_cache = False
    with pytest.raises(NoTarget, match="max_attention_window"):
        routing.route(config, args, (10, 0))


def test_effective_skip_softmax_thresholds(targets):
    from tensorrt_llm.llmapi.llm_args import SkipSoftmaxAttentionConfig

    config = _model_config(_mapping())
    config.sparse_attention_config = SkipSoftmaxAttentionConfig(
        threshold_scale_factor=0.0, uses_spcompress=True
    )
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    config.sparse_attention_config = SkipSoftmaxAttentionConfig(
        threshold_scale_factor={"prefill": 1000.0, "decode": 500.0}
    )
    with pytest.raises(NoTarget, match="skip_softmax"):
        routing.route(config, _llm_args(), (10, 0))
    config.pretrained_config.sparse_attention_config = {"ignore": ["model.layers.1.self_attn"]}
    assert routing.route(config, _llm_args(), (10, 0)) is targets["dep4"]
    _enable_mtp(config)
    with pytest.raises(NoTarget, match="skip_softmax"):
        routing.route(config, _llm_args(), (10, 0))


def test_skip_softmax_exclusion_cannot_hide_missing_calibration():
    from tensorrt_llm.llmapi.llm_args import SkipSoftmaxAttentionConfig

    config = _model_config(_mapping())
    config.sparse_attention_config = SkipSoftmaxAttentionConfig(target_sparsity=0.5)
    config.pretrained_config.sparse_attention_config = {"ignore": ["*"]}
    with pytest.raises(NoTarget, match="calibration"):
        routing.route(config, _llm_args(), (10, 0))


@pytest.mark.parametrize("layout", ["dep4", "tep4"])
def test_expert_weight_rows_match_backend_layout(layout: str) -> None:
    loader = import_module(f"{_FAMILY}.nemotron3_ultra_nvfp4__sm_100__{layout}.weights")
    rows = torch.arange(128, dtype=torch.uint8)[:, None].expand(128, 16).contiguous()
    if layout == "dep4":
        assert torch.equal(loader._expert_w(rows, SimpleNamespace(moe_backend="CUTEDSL")), rows)
    # In each 32-row tile source row 4*u + v is stored at 8*v + u.
    dst = torch.arange(len(rows))
    src = dst // 32 * 32 + dst % 8 * 4 + dst % 32 // 8
    assert torch.equal(loader._expert_w(rows, SimpleNamespace(moe_backend="TRTLLM")), rows[src])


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


@pytest.mark.parametrize("layout", ["dep4", "tep4"])
@pytest.mark.parametrize("epsilon", [None, 1e-3], ids=["legacy", "rms-precedence"])
def test_trunk_and_draft_rms_epsilon(layout, epsilon):
    package = f"{_FAMILY}.nemotron3_ultra_nvfp4__sm_100__{layout}"
    module = import_module(f"{package}.modeling")
    table = import_module(f"{package}.weights").MODEL_WEIGHTS
    config = _model_config(_mapping(enable_attention_dp=layout == "dep4"))
    cfg = config.pretrained_config
    cfg.layers_block_type = ["attention"]
    if epsilon is not None:
        cfg.rms_norm_eps = epsilon
    core = SimpleNamespace(model_config=config)
    core.dims = table.dims(core)
    with torch.device("meta"):
        core.w = table.declare(core.dims)
        draft = import_module(f"{package}.mtp").UltraMtpLayer(config, layer_idx=1)
    expected = cfg.layer_norm_epsilon if epsilon is None else epsilon
    assert draft.eps == expected
    for target in (module.PrefillTarget, module.BreakablePrefillTarget, module.DecodeTarget):
        assert target(core)._eps == expected


@pytest.mark.parametrize("layout", ["dep4", "tep4"])
def test_embedding_aliases_are_dense_and_unambiguous(monkeypatch, layout):
    table = import_module(
        f"{_FAMILY}.nemotron3_ultra_nvfp4__sm_100__{layout}.weights"
    ).MODEL_WEIGHTS
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    shell = torch.nn.Module()
    shell.model = core = torch.nn.Module()
    shell.draft_model = None
    core.model_config = _model_config(_mapping(rank=1, enable_attention_dp=layout == "dep4"))
    cfg = core.model_config.pretrained_config
    cfg.layers_block_type = []
    cfg.hidden_size, cfg.vocab_size = 8, 16
    dims = table.dims(core)
    core.w = table.declare(dims)
    shell.lm_head = torch.nn.Linear(
        dims.hidden, dims.vocab // dims.tp, bias=False, dtype=dims.dtype
    )
    dense = torch.randn(dims.vocab, dims.hidden, dtype=dims.dtype)
    weights = {
        "lm_head.weight": dense,
        "backbone.norm_f.weight": torch.ones(dims.hidden, dtype=dims.dtype),
    }
    plural, singular = "backbone.embeddings.weight", "backbone.embedding.weight"
    assert table.manifest(core)["embed"][0][0][0] == plural
    for key in (plural, singular):
        table.load(shell, {**weights, key: dense})
        torch.testing.assert_close(core.w["embed"], dense)
    for extra in ({}, {plural: dense, singular: dense}):
        with pytest.raises(ValueError, match="exactly one embedding"):
            table.load(shell, {**weights, **extra})
    for dtype in (torch.float8_e4m3fn, torch.int8):
        with pytest.raises(ValueError, match="expected dtype"):
            table.load(
                shell,
                {
                    **weights,
                    singular: dense.to(dtype),
                    "backbone.embedding.weight_scale": torch.ones(1),
                },
            )


def _small_ultra_config(layout: str) -> SimpleNamespace:
    config = _model_config(_mapping(enable_attention_dp=layout == "dep4"))
    # Keep all three layer kinds and two experts per rank in a CPU-sized model.
    cfg = config.pretrained_config
    cfg.torch_dtype = config.torch_dtype
    cfg.vocab_size = cfg.hidden_size = cfg.moe_shared_expert_intermediate_size = 32
    cfg.moe_latent_size = cfg.moe_intermediate_size = 16
    cfg.mamba_num_heads = cfg.n_groups = cfg.num_attention_heads = 4
    cfg.head_dim = cfg.mamba_head_dim = cfg.ssm_state_size = 8
    cfg.n_routed_experts, cfg.num_experts_per_tok = 8, 2
    return config


@pytest.mark.parametrize("read_only", [False, True], ids=["full", "gms-reader"])
@pytest.mark.parametrize("draft_count", [0, 2], ids=["target-only", "with-drafts"])
def test_tep4_load_binds_targets_and_mtp_once(
    monkeypatch: pytest.MonkeyPatch, read_only: bool, draft_count: int
) -> None:
    from unittest.mock import Mock

    from tensorrt_llm._torch.models.checkpoints import model_hooks

    package = f"{_FAMILY}.nemotron3_ultra_nvfp4__sm_100__tep4"
    module = import_module(f"{package}.modeling")
    mtp = import_module(f"{package}.mtp")
    config = _small_ultra_config("tep4")
    config.pretrained_config.layers_block_type = ["attention"]
    # Exercise both module walks through the real shell without CUDA initialization.
    cls = module.ModelingV2Nemotron3UltraNvfp4Sm100Tep4
    shell = cls.__new__(cls)
    torch.nn.Module.__init__(shell)
    shell.spec_config = shell.spec_worker = None
    shell.model = module.NemotronUltraTep4ModelingV2(config)
    drafts = torch.nn.ModuleList(
        mtp.UltraMtpLayer(config, layer_idx=i + 1) for i in range(draft_count)
    )
    shell.draft_model = None
    if drafts:
        shell.draft_model = torch.nn.Module()
        shell.draft_model.mtp_layers = drafts
    group_args = Mock(return_value={"workspace": object()})
    stream = Mock()
    monkeypatch.setattr(module, "allreduce_group_args", group_args)
    monkeypatch.setattr(torch.cuda, "Stream", stream)
    monkeypatch.setattr(
        module, "bind_cache_manager", lambda md, *args: SimpleNamespace(cm=md.kv_cache_manager)
    )
    monkeypatch.setattr(module.PrefillTarget, "forward", lambda self, md: "prefill")
    monkeypatch.setattr(module.DecodeTarget, "forward", lambda self, md: "decode")

    walk = model_hooks.walk_cache_state if read_only else model_hooks.walk_full_post_load
    walk(shell)
    stream.assert_called_once_with()
    group_args.assert_not_called()
    shell.finalize_collective_load()
    group_args.assert_called_once_with(config.mapping, int(module.AllReduceStrategy.AUTO))
    assert shell.model.ar_args is group_args.return_value
    assert shell.model.kv_unit_scale.item() == 1.0
    for draft in drafts:
        assert draft.ar_args is shell.model.ar_args
        assert draft.kv_scale.item() == 1.0
    md = SimpleNamespace(num_contexts=1, kv_cache_manager=object())
    assert shell.model(md) == "prefill"
    md.num_contexts = 0
    assert shell.model(md) == "decode"

    # Local weight refreshes rebind views and scales without reentering IPC.
    shell.model.kv_unit_scale.zero_()
    for draft in drafts:
        draft.kv_scale.zero_()
    walk(shell)
    group_args.assert_called_once()
    assert shell.model.kv_unit_scale.item() == 1.0
    for draft in drafts:
        assert draft.ar_args is group_args.return_value
        assert draft.kv_scale.item() == 1.0


@pytest.mark.parametrize("layout,compact", [("dep4", True), ("dep4", False), ("tep4", False)])
def test_dummy_weights_preserve_ultra_calibration(
    monkeypatch: pytest.MonkeyPatch, layout: str, compact: bool
) -> None:
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.pyexecutor.model_loader import initialize_dummy_weights

    module = import_module(f"{_FAMILY}.nemotron3_ultra_nvfp4__sm_100__{layout}.modeling")
    config = _small_ultra_config(layout)
    if layout == "dep4":
        monkeypatch.setattr(module, "mpi_disabled", lambda: False)
        monkeypatch.setenv("TRTLLM_ULTRA_ADP4_COMPACT_MOE", str(int(compact)))
        config.moe_backend_requested = "CUTEDSL" if compact else "TRTLLM"
        core = module.NemotronUltraDep4ModelingV2(config)
    else:
        core = module.NemotronUltraTep4ModelingV2(config)
    draft = core.mtp_layer_cls(config, layer_idx=3)
    initialize_dummy_weights(torch.nn.ModuleList([core, draft]))

    if layout == "dep4":
        comm = SimpleNamespace(allgather=lambda status: [status] * 4)
        monkeypatch.setattr(Distributed, "get", lambda _: comm)
        shell = SimpleNamespace(model=core, draft_model=SimpleNamespace(mtp_layers=[draft]))
        module.ModelingV2Nemotron3UltraNvfp4Sm100Dep4.finalize_collective_load(shell)
        assert core.compact_moe == draft.compact_moe == compact

    for key in ("l1_k_scale", "l1_v_scale", "l0_in_proj_is", "l0_out_proj_ws", "l2_sh_down_is"):
        assert torch.all(core.w[key] == 1)
    for projection in ("fc1", "fc2"):
        prefix = f"l2_ex_{projection}"
        assert torch.all(core.w[f"{prefix}_is"] == 1)
        assert torch.all(core.w[f"{prefix}_ws2"] == 1)
        assert torch.all(core.w[f"{prefix}_s"].view(torch.float8_e4m3fn).float() == 1)
    assert torch.all(core.w["l0_A"] < 0)
    assert torch.equal(core.w["l0_D"], core.w["l0_D"].bfloat16().float())
    assert torch.all(draft.w["gate_bias"].abs() <= 1e-3)


def test_hybrid_pool_binding_checks_each_layer_and_capture(monkeypatch):
    from tensorrt_llm._torch.modeling_v2.models.nemotron_h.cache import bind_cache_manager

    dims = SimpleNamespace(
        attn_layers=[1],
        mamba_layers=[0, 2],
        conv_r=2,
        conv_kernel=3,
        heads_r=1,
        head_dim_ssm=2,
        ssm_state=3,
    )
    config = _model_config(_mapping())
    quant = config.quant_config
    quant.mamba_ssm_cache_dtype = torch.float16
    quant.mamba_ssm_stochastic_rounding = False
    quant.mamba_ssm_philox_rounds = 0
    states = {i: torch.empty(4, 1, 2, 3, dtype=torch.float16) for i in dims.mamba_layers}
    manager = SimpleNamespace(
        get_conv_states=lambda _: torch.empty(4, 2, 2),
        get_ssm_states=states.__getitem__,
        layer_offsets={1: 7},
    )
    md = SimpleNamespace(
        kv_cache_manager=manager, effective_beam_width=1, cache_indirection=None, is_cross=False
    )
    bound = bind_cache_manager(md, dims, config, None)
    assert bound.pool_row == {1: 7} and bound.ssm[2] is states[2]

    config.spec_config = SimpleNamespace(max_draft_len=2)
    manager.is_context_only_cache = True
    bound = bind_cache_manager(md, dims, config, None)
    assert bound.pool_row == {1: 7} and bound.ssm[2] is states[2]
    assert set(bound.conv) == {0, 2} and not bound.verify_states

    # An aggregated worker must bind the verify views even on its first prefill.
    manager.is_context_only_cache = False
    verify = SimpleNamespace(intermediate_conv_window=None, intermediate_ssm=states[0])
    manager.mamba_layer_cache = lambda _: verify
    with pytest.raises(RuntimeError, match="intermediate convolution cache"):
        bind_cache_manager(md, dims, config, None)
    verify.intermediate_conv_window = torch.empty(4, 3, 2, 2)
    assert bind_cache_manager(md, dims, config, None).verify_states == {0: verify, 2: verify}

    states[2] = states[2].float()
    with pytest.raises(RuntimeError, match="Layer 2 SSM"):
        bind_cache_manager(md, dims, config, None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    md.kv_cache_manager = SimpleNamespace()
    with pytest.raises(RuntimeError, match="during CUDA graph capture"):
        bind_cache_manager(md, dims, config, bound)
