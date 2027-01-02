# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``route`` sends the Kimi K3 MXFP4 checkpoint on sm107 to ``kimi_k3_mxfp4__sm_107__dep16``, declines every
deployment that ModelCore does not serve, and passes it the ``TRTLLM_KIMI_K3_FGS`` switch.

The config is the shape of ``moonshotai/Kimi-K3``'s ``config.json`` (its ``text_config`` and the compressed-tensors
``mxfp4-pack-quantized`` quantization, read as the engine reads it). No model is loaded.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl import routing
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo

pytestmark = pytest.mark.cpu_only

_SM107 = (10, 7)
_FAMILY = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl"
_TARGET = "kimi_k3_mxfp4__sm_107__dep16"
_MLA_LAYERS = (*range(4, 93, 4), 93)
# The checkpoint's compressed-tensors ``ignore`` list, which the engine reads as ``exclude_modules``.
_IGNORE = [
    "re:.*self_attn.*",
    "re:.*shared_experts.*",
    r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
    "re:.*lm_head.*",
    "re:.*vision_tower.*",
    "re:.*mm_projector.*",
]


def _text_config(**overrides) -> SimpleNamespace:
    fields = dict(
        model_type="kimi_linear",
        num_hidden_layers=93,
        hidden_size=7168,
        num_experts=896,
        num_experts_per_token=16,
        num_attention_heads=96,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        vocab_size=163840,
        routed_expert_hidden_size=3584,
        moe_intermediate_size=3072,
        attn_res_block_size=12,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        mla_use_output_gate=True,
        latent_moe_use_norm=True,
        activation_situ_beta=4.0,
        activation_situ_linear_beta=25.0,
        moe_router_activation_func="sigmoid",
        moe_renormalize=True,
        num_expert_group=1,
        topk_group=1,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
            "gate_lower_bound": -5.0,
            "full_attn_layers": list(_MLA_LAYERS),
            "kda_layers": [i for i in range(1, 94) if i not in _MLA_LAYERS],
        },
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _model_config(text=None, mapping=None, **overrides) -> SimpleNamespace:
    fields = dict(
        pretrained_config=SimpleNamespace(
            architectures=["KimiK3ForConditionalGeneration"],
            text_config=text or _text_config(),
            quantization_config={
                "quant_method": "compressed-tensors",
                "format": "mxfp4-pack-quantized",
                "ignore": list(_IGNORE),
            },
        ),
        mapping=mapping
        or Mapping(
            world_size=16,
            rank=3,
            tp_size=16,
            enable_attention_dp=True,
            moe_tp_size=1,
            moe_ep_size=16,
        ),
        spec_config=None,
        quant_config=QuantConfig(quant_algo=QuantAlgo.W4A16_MXFP4, exclude_modules=list(_IGNORE)),
        quant_config_dict=None,
        attn_backend="TRTLLM",
        sparse_attention_config=None,
        extra_attrs={},
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _llm_args(**overrides) -> SimpleNamespace:
    fields = dict(
        moe_config=SimpleNamespace(backend="AUTO", model_fields_set=set(), load_balancer=None),
        kv_cache_config=SimpleNamespace(
            dtype="auto",
            use_kv_cache_manager_v2=None,
            enable_kv_pool_rebalance=False,
            tokens_per_block=64,
            mamba_ssm_cache_dtype="auto",
        ),
        cache_transceiver_config=None,
        max_beam_width=1,
        env_overrides={},
        torch_compile_config=None,
        enable_return_routed_experts=False,
        enable_chunked_prefill=False,
        orchestrator_type=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("TRTLLM_ENABLE_PDL", routing.KIMI_K3_FGS_ENV):
        monkeypatch.delenv(name, raising=False)
    # The GPU probes of the MoE all-to-all's requirements; the fabric tests below override them.
    monkeypatch.setattr(routing, "_nvlink_fabric", lambda: True)
    monkeypatch.setattr(routing, "_logical_endpoint_api_missing", lambda: None)


def test_route_returns_the_dep16_core_with_fgs_on():
    model_config = _model_config()
    cls = routing.route(model_config, _llm_args(), _SM107)
    assert cls.__name__ == "ModelingV2KimiK3Mxfp4Sm107Dep16"
    assert cls.__module__ == f"{_FAMILY}.{_TARGET}.modeling"
    assert model_config.extra_attrs[routing.KIMI_K3_FGS_EXTRA_ATTR] is True


def test_route_keeps_the_nvfp4_and_sm100_paths():
    """The MXFP4 checkpoint on sm100 is not this ModelCore's; an NVFP4 checkpoint on sm107 keeps the NVFP4 checks."""
    with pytest.raises(NoTarget):
        routing.route(_model_config(), _llm_args(), (10, 3))
    nvfp4 = _model_config()
    nvfp4.pretrained_config.quantization_config = {
        "quantized_layers": {"language_model.model.layers.1.mlp.experts": {"quant_algo": "NVFP4"}}
    }
    with pytest.raises(NoTarget, match="DSpark"):
        routing.route(nvfp4, _llm_args(), _SM107)


@pytest.mark.parametrize(
    "value, enabled",
    [(None, True), ("1", True), ("0", False)],
    ids=["unset", "on", "off"],
)
def test_fgs_switch(monkeypatch, value, enabled):
    if value is not None:
        monkeypatch.setenv(routing.KIMI_K3_FGS_ENV, value)
    model_config = _model_config()
    routing.route(model_config, _llm_args(), _SM107)
    assert model_config.extra_attrs[routing.KIMI_K3_FGS_EXTRA_ATTR] is enabled


def test_fgs_switch_reads_env_overrides_first(monkeypatch):
    """``env_overrides`` is what every rank applies; it wins over this process's environment."""
    monkeypatch.setenv(routing.KIMI_K3_FGS_ENV, "1")
    model_config = _model_config()
    args = _llm_args(env_overrides={routing.KIMI_K3_FGS_ENV: "0"})
    routing.route(model_config, args, _SM107)
    assert model_config.extra_attrs[routing.KIMI_K3_FGS_EXTRA_ATTR] is False


def test_fgs_switch_rejects_other_values(monkeypatch):
    monkeypatch.setenv(routing.KIMI_K3_FGS_ENV, "true")
    with pytest.raises(NoTarget, match="TRTLLM_KIMI_K3_FGS must be 0 or 1"):
        routing.route(_model_config(), _llm_args(), _SM107)


def _text(**overrides):
    return _model_config(text=_text_config(**overrides))


def _without_layer_kind(kind: str, layer: int):
    text = _text_config()
    text.linear_attn_config = copy.deepcopy(text.linear_attn_config)
    text.linear_attn_config[kind].remove(layer)
    return _model_config(text=text)


def _kda(**overrides):
    text = _text_config()
    text.linear_attn_config = {**text.linear_attn_config, **overrides}
    return _model_config(text=text)


def _quantized_attention():
    model_config = _model_config()
    model_config.quant_config = QuantConfig(
        quant_algo=QuantAlgo.W4A16_MXFP4,
        exclude_modules=[e for e in _IGNORE if "self_attn" not in e],
    )
    return model_config


def _excluded_experts():
    model_config = _model_config()
    model_config.quant_config = QuantConfig(
        quant_algo=QuantAlgo.W4A16_MXFP4, exclude_modules=[*_IGNORE, "re:.*experts.*"]
    )
    return model_config


def _mapping(**overrides) -> Mapping:
    fields = dict(
        world_size=16, tp_size=16, enable_attention_dp=True, moe_tp_size=1, moe_ep_size=16
    )
    fields.update(overrides)
    return Mapping(**fields)


def _kv(**overrides):
    kv = dict(
        dtype="auto",
        use_kv_cache_manager_v2=None,
        enable_kv_pool_rebalance=False,
        tokens_per_block=64,
        mamba_ssm_cache_dtype="auto",
    )
    kv.update(overrides)
    return _llm_args(kv_cache_config=SimpleNamespace(**kv))


def _transceiver(backend: str, runtime: str):
    return _llm_args(
        cache_transceiver_config=SimpleNamespace(
            backend=backend,
            transceiver_runtime=runtime,
            _resolve_default_backend=lambda: (backend, None),
        )
    )


_DECLINES = {
    "text shape": (_text(num_attention_heads=64), _llm_args(), "is not Kimi K3's"),
    "routed expert width": (
        _text(moe_intermediate_size=2048),
        _llm_args(),
        "moe_intermediate_size",
    ),
    "attention-residual block": (_text(attn_res_block_size=6), _llm_args(), "attn_res_block_size"),
    "MLA head dims": (_text(qk_rope_head_dim=128), _llm_args(), "qk_rope_head_dim"),
    "DSA": (_text(dsa_config={"dsa_layers": [4]}), _llm_args(), "dense MLA"),
    "KDA heads": (_kda(head_dim=64), _llm_args(), "KDA layer"),
    "KDA gate bound": (_kda(gate_lower_bound=None), _llm_args(), "gate_lower_bound"),
    "layer kinds": (_without_layer_kind("kda_layers", 1), _llm_args(), "exactly one of"),
    "no layer kinds": (_text(linear_attn_config=None), _llm_args(), "no linear_attn_config"),
    "output gate": (_text(mla_use_output_gate=False), _llm_args(), "output gate"),
    "SiTU betas": (_text(activation_situ_linear_beta=None), _llm_args(), "SiTU"),
    "routing": (_text(moe_router_activation_func="softmax"), _llm_args(), "sigmoid"),
    "quantized attention": (_quantized_attention(), _llm_args(), "BF16 attention projections"),
    "unquantized experts": (_excluded_experts(), _llm_args(), "MXFP4 routed experts only"),
    "attention TP": (
        _model_config(mapping=_mapping(enable_attention_dp=False)),
        _llm_args(),
        "attention DP",
    ),
    "MoE TP": (
        _model_config(mapping=_mapping(moe_tp_size=2, moe_ep_size=8)),
        _llm_args(),
        "MoE EP16",
    ),
    "world 8": (
        _model_config(mapping=_mapping(world_size=8, tp_size=8, moe_ep_size=8)),
        _llm_args(),
        "16 ranks",
    ),
    "ray": (_model_config(), _llm_args(orchestrator_type="ray"), "MPI"),
    "speculative decoding": (
        _model_config(spec_config=SimpleNamespace(spec_dec_mode=SimpleNamespace(name="DSPARK"))),
        _llm_args(),
        "one token per step",
    ),
    "FP8 KV cache": (_model_config(), _kv(dtype="fp8"), "BF16 latent KV"),
    "attention backend": (_model_config(attn_backend="FLASHINFER"), _llm_args(), "attn_backend"),
    "sparse attention": (
        _model_config(sparse_attention_config=SimpleNamespace(algorithm="dsa")),
        _llm_args(),
        "sparse_attention_config",
    ),
    "MoE backend": (
        _model_config(),
        _llm_args(
            moe_config=SimpleNamespace(
                backend="CUTLASS", model_fields_set={"backend"}, load_balancer=None
            )
        ),
        "moe_config.backend",
    ),
    "EPLB": (
        _model_config(),
        _llm_args(
            moe_config=SimpleNamespace(
                backend="AUTO", model_fields_set=set(), load_balancer=SimpleNamespace()
            )
        ),
        "load_balancer",
    ),
    "unfused finalize": (
        _model_config(),
        _llm_args(
            moe_config=SimpleNamespace(
                backend="AUTO",
                model_fields_set=set(),
                load_balancer=None,
                disable_finalize_fusion=True,
            )
        ),
        "disable_finalize_fusion",
    ),
    "deterministic MoE": (
        _model_config(moe_disable_finalize_fusion=True),
        _llm_args(),
        "disable_finalize_fusion",
    ),
    "locality domains": (
        _model_config(),
        _llm_args(enable_locality_domains=True),
        "enable_locality_domains",
    ),
    "routed experts recorded": (
        _model_config(),
        _llm_args(enable_return_routed_experts=True),
        "routed experts",
    ),
    "torch.compile": (_model_config(), _llm_args(torch_compile_config=object()), "torch.compile"),
    "prefill CUDA graph": (
        _model_config(),
        _llm_args(prefill_cuda_graph_backend="breakable"),
        "prefill_cuda_graph_backend",
    ),
    "beam search": (_model_config(), _llm_args(max_beam_width=4), "beam width 1"),
    "KV cache manager V1": (_model_config(), _kv(use_kv_cache_manager_v2=False), "V2"),
    "KV pool rebalance": (_model_config(), _kv(enable_kv_pool_rebalance=True), "rebalance"),
    "page size": (_model_config(), _kv(tokens_per_block=32), "64-token pages"),
    "cold-page window": (
        _model_config(),
        _llm_args(kv_cache_compression_config=SimpleNamespace(mixed_precision_high_window=(4, 4))),
        "mixed_precision_first_n/last_n",
    ),
    "FP16 KDA state": (_model_config(), _kv(mamba_ssm_cache_dtype="float16"), "FP32"),
    "chunked prefill": (_model_config(), _llm_args(enable_chunked_prefill=True), "cached prefix"),
    "C++ transceiver": (_model_config(), _transceiver("NIXL", "CPP"), "Python NIXL"),
    "UCX transceiver": (_model_config(), _transceiver("UCX", "PYTHON"), "Python NIXL"),
    "PDL off": (_model_config(), _llm_args(env_overrides={"TRTLLM_ENABLE_PDL": "0"}), "PDL"),
}


@pytest.mark.parametrize("case", list(_DECLINES))
def test_declines_with_the_reason(case):
    model_config, llm_args, reason = _DECLINES[case]
    with pytest.raises(NoTarget, match=reason):
        routing.route(model_config, llm_args, _SM107)
    assert routing.KIMI_K3_FGS_EXTRA_ATTR not in model_config.extra_attrs


def test_accepts_the_python_nixl_transceiver():
    routing.route(_model_config(), _transceiver("NIXL", "PYTHON"), _SM107)
    routing.route(_model_config(), _transceiver("NIXL", "auto"), _SM107)


@pytest.mark.parametrize(
    "fabric, endpoints, reason",
    [
        (False, None, "NVLink fabric"),
        (True, "cuLogicalEndpointCreate is not exported by the driver", "logical endpoint API"),
    ],
    ids=["no_shared_fabric", "no_endpoint_api"],
)
def test_declines_without_the_all_to_all_hardware(monkeypatch, fabric, endpoints, reason):
    monkeypatch.setattr(routing, "_nvlink_fabric", lambda: fabric)
    monkeypatch.setattr(routing, "_logical_endpoint_api_missing", lambda: endpoints)
    with pytest.raises(NoTarget, match=reason):
        routing.route(_model_config(), _llm_args(), _SM107)
