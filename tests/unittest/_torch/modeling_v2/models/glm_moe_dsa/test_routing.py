# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 target routing, driven by synthetic configs on CPU."""

import json
import re
import sys
from importlib.util import find_spec, module_from_spec
from pathlib import Path
from types import ModuleType
from typing import Literal

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.attention import mla_rope_hadamard
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2 import _features, _router_index
from tensorrt_llm._torch.modeling_v2._features import ReturnRoutedExperts, Sleep
from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve
from tensorrt_llm._torch.moe.core.mega_moe.workspace import SymmWorkspace
from tensorrt_llm._torch.peft.lora.config import LoraConfig
from tensorrt_llm.llmapi.llm_args import (
    DeepSeekSparseAttentionConfig,
    KvCacheConfig,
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
_NGRAM = NGramDecodingConfig(max_draft_len=3, max_matching_ngram_size=2)


def _qualified(target) -> str:
    """``models.<family>.<dir>.modeling.<Class>`` for a resolved target class."""
    return f"{target.__module__.split('.modeling_v2.')[1]}.{target.__name__}"


@pytest.fixture(autouse=True)
def _on_sm103(monkeypatch):
    """Route as if this were a GB300, wherever the test actually runs."""
    monkeypatch.setattr(_router_index, "_RESOLVED_MODES", _router_index._RESOLVED_MODES.copy())
    # Routing selects a class; these synthetic CPU configs do not construct it.
    module = ModuleType(
        "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa."
        "glm_5_2_nvfp4__sm_107__low_latency.modeling"
    )
    module.ModelingV2Glm52Nvfp4Sm107LowLatency = type(
        "ModelingV2Glm52Nvfp4Sm107LowLatency", (), {"__module__": module.__name__}
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: _SM103)


@pytest.fixture(autouse=True)
def _mla_rope_mixing_off(monkeypatch):
    """Route with ``TRTLLM_MLA_ROPE_HADAMARD`` off, as the kernels of this process read it once;
    a test sets the value the route asks for, not the environment."""
    _set_mla_rope_mixing(monkeypatch, False)


@pytest.fixture(autouse=True)
def _determinism_env_off(monkeypatch):
    """Isolate routing tests from inherited deterministic-mode environment variables."""
    for name in (
        "FORCE_DETERMINISTIC",
        "FORCE_ATTENTION_KERNEL_DETERMINISTIC",
        "FORCE_MOE_KERNEL_DETERMINISTIC",
    ):
        monkeypatch.delenv(name, raising=False)


def _set_mla_rope_mixing(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(mla_rope_hadamard, "mla_rope_hadamard_enabled", lambda: on)


def _llm_args(mode="auto", **kwargs) -> TorchLlmArgs:
    """The deployment, as the LLM API would have been given it.

    The switch is an LLM API argument, so the tests set one too -- that is the
    surface under test.
    """
    return TorchLlmArgs(model=_DUMMY_MODEL, modeling_v2=mode, **kwargs)


def _model_config(
    pretrained_config, spec_config=None, kv_cache_quant_algo=QuantAlgo.FP8, **mapping_kwargs
):
    mapping = Mapping(**mapping_kwargs) if mapping_kwargs else Mapping()
    return ModelConfig(
        pretrained_config=pretrained_config,
        mapping=mapping,
        spec_config=spec_config,
        quant_config=QuantConfig(kv_cache_quant_algo=kv_cache_quant_algo),
    )


_GLM52_TARGET = (
    "models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__low_latency.modeling."
    "ModelingV2Glm52Nvfp4Sm107LowLatency"
)
_TP16 = dict(world_size=16, tp_size=16, moe_ep_size=1, moe_tp_size=16)
_TEP4_TARGET = (
    "models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4.modeling.ModelingV2Glm52Nvfp4Sm103Tep4"
)
_TEP4 = dict(world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1)


@pytest.fixture
def _on_sm107(monkeypatch):
    """Route as if this were a Rubin GPU."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    monkeypatch.setattr(
        "tensorrt_llm._torch.distributed.ops.mcast_device_supported",
        lambda *a, **k: True,
    )


def _glm52_config(**overrides):
    """The shape GLM-5.2-NVFP4's own config.json declares."""
    fields = dict(
        architectures=["GlmMoeDsaForCausalLM"],
        model_type="glm_moe_dsa",
        num_hidden_layers=78,
        hidden_size=6144,
        n_routed_experts=256,
        q_lora_rank=2048,
        index_n_heads=32,
    )
    fields.update(overrides)
    return PretrainedConfig(**fields)


@pytest.mark.parametrize("tp", [4, 8, 16])
@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize(
    "spec_config",
    [None, MTPDecodingConfig(max_draft_len=7), MTPDecodingConfig(max_draft_len=3)],
    ids=["no-spec", "mtp7", "mtp3"],
)
def test_glm52_supported_tp_matches(_on_sm107, spec_config, mode, tp):
    """Any draft length: the draft loop replays the one MTP module per step."""
    config = _model_config(
        _glm52_config(),
        spec_config=spec_config,
        world_size=tp,
        tp_size=tp,
        moe_ep_size=1,
        moe_tp_size=tp,
    )
    assert _qualified(modeling_v2_resolve(config, _llm_args(mode))) == _GLM52_TARGET


@pytest.mark.parametrize(
    "config_kwargs, mapping_kwargs, spec_config, missed",
    [
        (dict(num_hidden_layers=92), _TP16, None, r"shape \(92, 6144, 256, 2048\)"),
        (dict(index_n_heads=64), _TP16, None, "index_n_heads=64"),
        (dict(), dict(_TP16, enable_attention_dp=True), None, "attention_dp=True"),
        (dict(), dict(_TP16, moe_ep_size=16, moe_tp_size=1), None, "moe_ep=16"),
        (dict(), dict(world_size=2, tp_size=2, moe_tp_size=2), None, "world_size=2"),
        (dict(), _TP16, MTPDecodingConfig(max_draft_len=3, use_mtp_vanilla=True), "MTP"),
        (dict(), _TP16, _NGRAM, "NGRAM"),
    ],
    ids=["other-shape", "heads", "attention-dp", "expert-parallel", "tp2", "vanilla-mtp", "ngram"],
)
def test_glm52_near_misses_do_not_match(
    _on_sm107, config_kwargs, mapping_kwargs, spec_config, missed
):
    config = _model_config(
        _glm52_config(**config_kwargs), spec_config=spec_config, **mapping_kwargs
    )
    assert modeling_v2_resolve(config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(config, _llm_args("require"))


def test_glm52_on_sm103_does_not_match():
    """The target's kernels are built for sm107; a GB300 falls back."""
    config = _model_config(_glm52_config(), **_TP16)
    assert modeling_v2_resolve(config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match=r"compute capability \(10, 3\)"):
        modeling_v2_resolve(config, _llm_args("require"))


@pytest.mark.parametrize("tp", [4, 8, 16])
@pytest.mark.parametrize(
    "env_var",
    ["FORCE_DETERMINISTIC", "FORCE_ATTENTION_KERNEL_DETERMINISTIC"],
)
def test_glm52_sm107_low_latency_declines_deterministic_mode(_on_sm107, monkeypatch, tp, env_var):
    """Deterministic mode falls back to the built-in model across all sm107 TP sizes."""
    mapping_kwargs = dict(world_size=tp, tp_size=tp, moe_ep_size=1, moe_tp_size=tp)
    monkeypatch.setenv(env_var, "1")
    config = _model_config(_glm52_config(), **mapping_kwargs)
    assert modeling_v2_resolve(config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match=rf"{env_var}=1"):
        modeling_v2_resolve(config, _llm_args("require"))

    monkeypatch.delenv(env_var, raising=False)
    config = _model_config(_glm52_config(), **mapping_kwargs)
    override = dict(env_overrides={env_var: "1"})
    assert modeling_v2_resolve(config, _llm_args("auto", **override)) is None
    with pytest.raises(ValueError, match=rf"{env_var}=1"):
        modeling_v2_resolve(config, _llm_args("require", **override))

    monkeypatch.setenv(env_var, "1")
    config = _model_config(_glm52_config(), **mapping_kwargs)
    cleared = dict(env_overrides={env_var: "0"})
    assert _qualified(modeling_v2_resolve(config, _llm_args("require", **cleared))) == _GLM52_TARGET


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize("checkpoint_algo", [None, QuantAlgo.NVFP4])
def test_glm52_fp8_kv_cache_override_matches(_on_sm107, mode, checkpoint_algo):
    config = _model_config(_glm52_config(), kv_cache_quant_algo=checkpoint_algo, **_TP16)
    args = _llm_args(mode, kv_cache_config=KvCacheConfig(dtype="fp8"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_TARGET


@pytest.mark.parametrize(
    "checkpoint_algo, dtype",
    [
        (None, "auto"),
        (QuantAlgo.NVFP4, "auto"),
        (QuantAlgo.FP8, "nvfp4"),
        (QuantAlgo.FP8, "fp8_ds_mla"),
    ],
)
def test_glm52_unsupported_kv_cache_does_not_match(_on_sm107, checkpoint_algo, dtype):
    config = _model_config(_glm52_config(), kv_cache_quant_algo=checkpoint_algo, **_TP16)
    args = dict(kv_cache_config=KvCacheConfig(dtype=dtype))
    assert modeling_v2_resolve(config, _llm_args("auto", **args)) is None
    with pytest.raises(ValueError, match="KV cache"):
        modeling_v2_resolve(config, _llm_args("require", **args))


_GLM52_HIGH_THROUGHPUT_TARGET = (
    "models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.modeling."
    "ModelingV2Glm52Nvfp4Sm107HighThroughput"
)
_DEP16 = dict(world_size=16, tp_size=16, moe_ep_size=16, moe_tp_size=1, enable_attention_dp=True)


@pytest.fixture
def _high_throughput_target(_on_sm107, monkeypatch):
    # Import the target's real quantization checks without running the package's
    # native library loader or constructing any GPU modules.
    package = "tensorrt_llm._torch.modeling_v2." + _GLM52_HIGH_THROUGHPUT_TARGET.rsplit(".", 2)[0]
    spec = find_spec(package)
    assert spec is not None
    monkeypatch.setitem(sys.modules, package, module_from_spec(spec))
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput._mtp_config import (  # noqa: E501
        supports_sleep,
    )

    monkeypatch.setattr(_features, "_DECORATED_TARGETS", _features._DECORATED_TARGETS.copy())
    monkeypatch.setattr(Sleep, "_declared", Sleep._declared.copy())

    @Sleep.supported(when=supports_sleep)
    class StepTarget:
        """Prefill and decode share the same workspace requirement."""

    _stub_target(
        monkeypatch,
        _GLM52_HIGH_THROUGHPUT_TARGET,
        step_targets=(StepTarget,),
        opt_in_feature_checks=(ReturnRoutedExperts, Sleep),
        sleep_blocked_reason=SymmWorkspace.CHECKPOINT_BLOCKED_REASON,
    )


def _high_throughput_config(spec_config=None, world_size=16, exclude=("model.layers.78*",)):
    config = _model_config(
        _glm52_config(
            first_k_dense_replace=3,
            moe_layer_freq=1,
            moe_intermediate_size=2048,
            n_group=1,
            topk_group=1,
            num_experts_per_tok=8,
            num_nextn_predict_layers=1,
            torch_dtype=torch.bfloat16,
        ),
        spec_config=spec_config,
        **dict(_DEP16, world_size=world_size, tp_size=world_size, moe_ep_size=world_size),
    )
    config.quant_config = QuantConfig(
        quant_algo=QuantAlgo.NVFP4, kv_cache_quant_algo=QuantAlgo.FP8, exclude_modules=list(exclude)
    )
    config.moe_backend = "MEGAMOE_CUTEDSL"
    return config


@pytest.mark.parametrize("mode", ["auto", "require"])
@pytest.mark.parametrize("draft_len", [None, 5, 7])
@pytest.mark.parametrize("world_size", [4, 16])
def test_glm52_high_throughput_matches(_high_throughput_target, mode, draft_len, world_size):
    spec = MTPDecodingConfig(max_draft_len=draft_len) if draft_len is not None else None
    config = _high_throughput_config(spec, world_size)
    args = _llm_args(mode, kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"enable_return_routed_experts": True}, "does not support enable_return_routed_experts"),
        ({"env_overrides": {"ENABLE_PERFECT_ROUTER": "1"}}, "ENABLE_PERFECT_ROUTER='1'"),
        ({"sleep_config": {}}, "sleep_config.*MegaMoE symmetric workspace"),
        (
            {"moe_config": {"load_balancer": MoeLoadBalancerConfig(num_slots=256)}},
            "does not support static EPLB",
        ),
    ],
)
def test_glm52_high_throughput_declines_unsupported_features(
    _high_throughput_target, options, reason
) -> None:
    config = _high_throughput_config()
    kwargs = dict(kv_cache_config=KvCacheConfig(dtype="nvfp4"), **options)
    args = _llm_args("auto", **kwargs)
    config.moe_load_balancer = args.moe_config.load_balancer
    assert modeling_v2_resolve(config, args) is None
    with pytest.raises(ValueError, match=reason):
        modeling_v2_resolve(config, _llm_args("require", **kwargs))


def test_glm52_high_throughput_compiled_decoder(_high_throughput_target: None) -> None:
    from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM
    from tensorrt_llm._torch.models.modeling_deepseekv3 import GlmMoeDsaForCausalLM

    config = _high_throughput_config(world_size=4)
    kv = KvCacheConfig(dtype="nvfp4")
    for compile_config in ({}, {"enable_fullgraph": False}):
        auto = _llm_args("auto", kv_cache_config=kv, torch_compile_config=compile_config)
        target = modeling_v2_resolve(config, auto)
        assert target is None
        fallback = config.copy_with(modeling_v2_target=target)
        assert AutoModelForCausalLM._resolve_class(fallback) is GlmMoeDsaForCausalLM
        require = _llm_args("require", kv_cache_config=kv, torch_compile_config=compile_config)
        with pytest.raises(ValueError, match="MegaMoE.*torch_compile_config"):
            modeling_v2_resolve(config, require)

    piecewise = _llm_args("require", kv_cache_config=kv, prefill_cuda_graph_backend="piecewise")
    with pytest.raises(ValueError, match="prefill_cuda_graph_backend='piecewise'"):
        modeling_v2_resolve(config, piecewise)

    args = _llm_args("require", kv_cache_config=kv)
    assert args.cuda_graph_config is not None
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET


def test_glm52_high_throughput_combine_format(
    _high_throughput_target: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _high_throughput_config(world_size=4)
    config.use_low_precision_moe_combine = True
    config.max_num_tokens = config.moe_max_num_tokens = 32
    kv = KvCacheConfig(dtype="nvfp4")
    auto = _llm_args("auto", kv_cache_config=kv)
    require = _llm_args("require", kv_cache_config=kv)
    monkeypatch.delenv("MEGAMOE_COMBINE_FORMAT", raising=False)
    assert _qualified(modeling_v2_resolve(config, require)) == _GLM52_HIGH_THROUGHPUT_TARGET
    for combine in ("16e2m1xbf16", "32e4m3xe8m0"):
        monkeypatch.setenv("MEGAMOE_COMBINE_FORMAT", combine)
        assert modeling_v2_resolve(config, auto) is None
        with pytest.raises(ValueError, match=f"MEGAMOE_COMBINE_FORMAT=bf16, got {combine}"):
            modeling_v2_resolve(config, require)
    # The workspace also builds the 32-row kernel below a generic top bucket.
    large = config.copy_with(max_num_tokens=256, moe_max_num_tokens=256)
    with pytest.raises(ValueError, match="MEGAMOE_COMBINE_FORMAT=bf16"):
        modeling_v2_resolve(large, require)
    for field in ("max_num_tokens", "moe_max_num_tokens"):
        small = config.copy_with(**{field: 31})
        assert _qualified(modeling_v2_resolve(small, require)) == _GLM52_HIGH_THROUGHPUT_TARGET
    monkeypatch.setenv("MEGAMOE_COMBINE_FORMAT", "32e5m2xe8m0")
    with pytest.raises(ValueError, match="Unsupported MEGAMOE_COMBINE_FORMAT"):
        modeling_v2_resolve(config.copy_with(max_num_tokens=31), require)


def test_glm52_high_throughput_grouped_routing(_high_throughput_target) -> None:
    config = _high_throughput_config()
    config.pretrained_config.n_group = 8
    config.pretrained_config.topk_group = 4
    args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET


@pytest.mark.parametrize(
    "backend, exclude",
    [
        ("AUTO", ["mtp.layers.0.mlp.experts"]),
        ("CUTLASS", ["model.layers.78*"]),
        (
            "CUTLASS",
            [
                "mtp.layers.0.mlp.experts.*.gate_proj",
                "model.layers.78.mlp.experts.*.up_proj",
                "model.layers.78.mlp.experts.*.down_proj",
            ],
        ),
        ("MEGAMOE_CUTEDSL", ["model.layers.78*"]),
        ("MEGAMOE_CUTEDSL", []),
    ],
)
def test_glm52_high_throughput_draft_selection(_high_throughput_target, backend, exclude):
    spec = MTPDecodingConfig(max_draft_len=5, moe_backend=backend)
    config = _high_throughput_config(spec, exclude=exclude)
    args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET
    assert config.moe_backend == "MEGAMOE_CUTEDSL"


def test_glm52_high_throughput_mixed_precision_bf16_mtp(_high_throughput_target) -> None:
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput._mtp_config import (  # noqa: E501
        resolve_experts_quant_config,
    )

    spec = MTPDecodingConfig(max_draft_len=5, moe_backend="CUTLASS")
    config = _high_throughput_config(spec, world_size=4, exclude=())
    config.quant_config.quant_algo = QuantAlgo.MIXED_PRECISION
    config.quant_config_dict = {
        f"model.layers.{i}.mlp.experts": QuantConfig(quant_algo=QuantAlgo.NVFP4, group_size=16)
        for i in range(3, 78)
    }
    args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET
    implicit = resolve_experts_quant_config(config, 78)
    config.quant_config_dict["model.layers.78.mlp.experts"] = QuantConfig(
        quant_algo=QuantAlgo.NO_QUANT
    )
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET
    assert resolve_experts_quant_config(config, 78) == implicit
    assert implicit.quant_algo is None and implicit.kv_cache_quant_algo == QuantAlgo.FP8
    with pytest.raises(ValueError, match="moe_max_num_tokens >= moe_ep_size"):
        modeling_v2_resolve(config.copy_with(moe_max_num_tokens=3), args)
    projection = "mtp.layers.0.mlp.experts.0.gate_proj"
    config.quant_config_dict[projection] = implicit
    assert resolve_experts_quant_config(config, 78) == implicit
    config.quant_config_dict[projection] = QuantConfig(quant_algo=QuantAlgo.NVFP4)
    with pytest.raises(ValueError, match="layer 78 mixes expert formats"):
        modeling_v2_resolve(config, args)


@pytest.mark.parametrize(
    "layers, draft",
    [(3, None), (3, "bf16"), (3, "nvfp4"), (4, None), (4, "bf16"), (4, "nvfp4"), (78, "bf16")],
)
def test_glm52_high_throughput_benchmark_prefix(
    _high_throughput_target: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layers: int,
    draft: Literal["bf16", "nvfp4"] | None,
) -> None:
    from tensorrt_llm._torch import model_config as model_config_module
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput._mtp_config import (  # noqa: E501
        resolve_experts_quant_config,
    )
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.weights import (  # noqa: E501
        normalize_model_config,
    )
    from tensorrt_llm.tools.layer_wise_benchmarks.runner import Runner

    base = _high_throughput_config(world_size=4)
    pretrained = base.pretrained_config
    if layers == 3:
        # Standalone compilation sees only the three dense decoder layers.
        monkeypatch.setenv("MEGAMOE_COMBINE_FORMAT", "16e2m1xbf16")
        if draft is None:
            pretrained.moe_intermediate_size = 2049
        elif draft == "bf16":
            # Only CUTLASS runs experts here. It does not need NVFP4 gate/up alignment.
            pretrained.moe_intermediate_size = 2064
    pretrained.index_head_dim = 128
    pretrained.index_topk = 2048
    monkeypatch.setattr(model_config_module, "load_pretrained_config", lambda *a, **kw: pretrained)
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 78}))
    spec = None
    if draft is not None:
        spec = MTPDecodingConfig(
            max_draft_len=5, moe_backend="CUTLASS" if draft == "bf16" else "MEGAMOE_CUTEDSL"
        )
    if draft == "nvfp4":
        # The MTP layer takes the index of a removed BF16 layer, not its format.
        quant = {
            "quant_algo": "MIXED_PRECISION",
            "exclude_modules": [f"model.layers.{layers}.mlp.experts"],
            "quantized_layers": {
                f"model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                for i in (*range(3, layers), 78)
            },
        }
    else:
        excluded = [r"re:model\.layers\.78\.mlp\.experts" if layers == 4 else "model.layers.78*"]
        if layers < 78:
            # A removed decoder layer must not affect the benchmark.
            excluded.append("model.layers.64.mlp.experts")
        quant = {"quant_algo": "NVFP4", "group_size": 16, "exclude_modules": excluded}
    (tmp_path / "hf_quant_config.json").write_text(json.dumps({"quantization": quant}))
    args = _llm_args(
        "require",
        kv_cache_config=KvCacheConfig(dtype="nvfp4"),
        torch_compile_config={} if layers == 3 else None,
        sleep_config={} if layers == 3 and draft != "nvfp4" else None,
    )
    prefix = layers if layers < 78 else None
    with Runner.truncate_layers_ctx(str(tmp_path), prefix, reads_checkpoint=False):
        config = ModelConfig.from_pretrained(
            str(tmp_path),
            mapping=base.mapping,
            moe_backend="MEGAMOE_CUTEDSL",
            spec_config=spec,
        )
        if layers == 3 and draft == "nvfp4":
            # Only the draft builds a MegaMoE workspace.
            with pytest.raises(ValueError, match="MEGAMOE_COMBINE_FORMAT=bf16"):
                modeling_v2_resolve(config, args)
            monkeypatch.setenv("MEGAMOE_COMBINE_FORMAT", "bf16")
            with pytest.raises(ValueError, match="sleep_config.*MegaMoE symmetric workspace"):
                modeling_v2_resolve(
                    config,
                    _llm_args("require", kv_cache_config=args.kv_cache_config, sleep_config={}),
                )
        assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET
        assert config.pretrained_config.num_hidden_layers == layers
        if draft == "bf16":
            with pytest.raises(ValueError, match="moe_max_num_tokens >= moe_ep_size"):
                modeling_v2_resolve(config.copy_with(moe_max_num_tokens=3), args)
        if layers == 4:
            excluded_trunk = QuantConfig(
                quant_algo=QuantAlgo.NVFP4, exclude_modules=["model.layers.3.mlp.experts"]
            )
            with pytest.raises(ValueError, match="layer 3 .*BF16"):
                modeling_v2_resolve(config.copy_with(quant_config=excluded_trunk), args)
    assert config.pretrained_config.num_hidden_layers == layers
    if draft is not None:
        # Construction runs after the route has restored the truncated layer count.
        loaded = normalize_model_config(config)
        expected = QuantAlgo.NVFP4 if draft == "nvfp4" else None
        assert resolve_experts_quant_config(loaded, layers).quant_algo == expected


@pytest.mark.parametrize(
    "draft, exclude, reason",
    [
        (None, ["model.layers.3.mlp.experts"], "layer 3 .*BF16"),
        (None, [r"re:model\.layers\.3\.mlp\.experts\.255"], "layer 3 mixes expert formats"),
        (dict(), ["model.layers.78.mlp.experts.0.down_proj"], "layer 78 mixes expert formats"),
        (dict(), ["mtp.layers.0.mlp.experts.1.up_proj"], "layer 78 mixes expert formats"),
        (dict(moe_backend="TRTLLM"), ["model.layers.78*"], "layer 78 .*BF16.*TRTLLM"),
        (dict(moe_backend="CUTLASS"), [], "layer 78 .*NVFP4.*CUTLASS"),
        (dict(moe_tactic="cutlass"), ["model.layers.78*"], "speculative_config.moe_tactic"),
    ],
)
def test_glm52_high_throughput_declines_unsupported_experts(
    _high_throughput_target, draft, exclude, reason
):
    spec = MTPDecodingConfig(max_draft_len=5, **draft) if draft is not None else None
    config = _high_throughput_config(spec, exclude=exclude)
    kwargs = dict(kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert modeling_v2_resolve(config, _llm_args("auto", **kwargs)) is None
    with pytest.raises(ValueError, match=reason):
        modeling_v2_resolve(config, _llm_args("require", **kwargs))


@pytest.mark.parametrize("width", [0, 2049, 2064])
def test_glm52_high_throughput_declines_invalid_nvfp4_width(
    _high_throughput_target: None, width: int
) -> None:
    config = _high_throughput_config(world_size=4)
    config.pretrained_config.moe_intermediate_size = width
    kwargs = dict(kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert modeling_v2_resolve(config, _llm_args("auto", **kwargs)) is None
    with pytest.raises(
        ValueError, match=rf"2 \* moe_intermediate_size divisible by 64, got {width}"
    ):
        modeling_v2_resolve(config, _llm_args("require", **kwargs))


def test_glm52_high_throughput_accepts_aligned_gate_up(_high_throughput_target: None) -> None:
    config = _high_throughput_config(world_size=4)
    # Only the combined gate and up width must be divisible by 64.
    config.pretrained_config.moe_intermediate_size = 2080
    args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET


def test_glm52_high_throughput_declines_routed_lora(_high_throughput_target):
    config = _high_throughput_config(MTPDecodingConfig(max_draft_len=5))
    config.lora_config = LoraConfig(lora_target_modules=["moe_gate"])
    kwargs = dict(kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert modeling_v2_resolve(config, _llm_args("auto", **kwargs)) is None
    with pytest.raises(ValueError, match="LoRA on routed experts"):
        modeling_v2_resolve(config, _llm_args("require", **kwargs))


def test_glm52_high_throughput_only_checks_active_mtp_experts(_high_throughput_target):
    config = _high_throughput_config(exclude=())
    config.quant_config_dict = {
        "mtp.layers.0.mlp.experts.0.gate_proj": QuantConfig(
            quant_algo=QuantAlgo.W4A16_NVFP4, group_size=16
        )
    }
    args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET
    config.spec_config = MTPDecodingConfig(max_draft_len=5)
    with pytest.raises(ValueError, match="layer 78 .*W4A16_NVFP4"):
        modeling_v2_resolve(config, args)
    config.quant_config_dict["model.layers.78.mlp.experts"] = QuantConfig(
        quant_algo=QuantAlgo.NVFP4
    )
    with pytest.raises(ValueError, match="layer 78 mixes expert formats"):
        modeling_v2_resolve(config, args)


def test_glm52_high_throughput_bf16_mtp_receive_limit(_high_throughput_target):
    config = _high_throughput_config(world_size=4)
    args = _llm_args("require", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    config.moe_max_num_tokens = 3
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET
    config.spec_config = MTPDecodingConfig(max_draft_len=5)
    with pytest.raises(ValueError, match=r"moe_max_num_tokens >= moe_ep_size \(4\), got 3"):
        modeling_v2_resolve(config, args)
    config.moe_max_num_tokens = 4
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET


def test_glm52_high_throughput_bf16_mtp_chunk_rows(_high_throughput_target):
    from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput._mtp_config import (  # noqa: E501
        cutlass_rows_per_rank,
        plan_external_comm_dp_chunks,
    )

    config = _high_throughput_config(world_size=4)
    config.moe_max_num_tokens = 11
    capacity = cutlass_rows_per_rank(config)
    # Two chunks would let a sender contribute three rows, requiring 12 receive rows.
    counts = [5, 0, 1, 4]
    for rank, n in enumerate(counts):
        steps = plan_external_comm_dp_chunks(counts, rank, capacity)
        assert [sizes for _, sizes in steps] == [[2, 1, 1, 2], [2, 1, 1, 1], [1, 1, 1, 1]]
        assert [row for s, _ in steps for row in range(s.start, s.stop)] == list(range(n))
    assert not plan_external_comm_dp_chunks([0] * 4, 0, capacity)


@pytest.mark.parametrize(
    "env, value, fields, reason",
    [
        ("MEGAMOE_UGPU_LAYOUT", "expert_half", {}, "MEGAMOE_UGPU_LAYOUT"),
        ("ENABLE_PERFECT_ROUTER", "expert_ids", {}, "ENABLE_PERFECT_ROUTER='expert_ids'"),
        (None, None, dict(n_group=4, topk_group=2, num_experts_per_tok=8), "n_group=4"),
        (None, None, dict(n_group=16, topk_group=4, num_experts_per_tok=8), "n_group=16"),
        (None, None, dict(n_group=8, topk_group=4, num_experts_per_tok=16), "top_k=16"),
    ],
)
def test_glm52_high_throughput_declines_unsupported_routing(
    _high_throughput_target, monkeypatch, env, value, fields, reason
):
    if env:
        monkeypatch.setenv(env, value)
    config = _high_throughput_config()
    config.pretrained_config.update(fields)
    kwargs = dict(kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert modeling_v2_resolve(config, _llm_args("auto", **kwargs)) is None
    with pytest.raises(ValueError, match=reason):
        modeling_v2_resolve(config, _llm_args("require", **kwargs))


@pytest.mark.parametrize(
    "mapping_overrides, kv_dtype, backend, index_n_heads, missed",
    [
        (dict(enable_attention_dp=False), "nvfp4", "MEGAMOE_CUTEDSL", 32, "attention_dp=False"),
        (dict(moe_ep_size=1, moe_tp_size=16), "nvfp4", "MEGAMOE_CUTEDSL", 32, r"moe_ep=1\b"),
        (
            dict(world_size=8, tp_size=8, moe_ep_size=8),
            "nvfp4",
            "MEGAMOE_CUTEDSL",
            32,
            "world_size=8",
        ),
        (dict(), "fp8", "MEGAMOE_CUTEDSL", 32, r"KV cache .*FP8"),
        (dict(), "nvfp4", "CUTLASS", 32, "moe_backend=CUTLASS"),
        (dict(), "nvfp4", "MEGAMOE_CUTEDSL", 64, "index_n_heads=64"),
    ],
    ids=[
        "no-attention-dp",
        "no-expert-parallel",
        "dep8",
        "fp8-kv",
        "other-backend",
        "other-index-heads",
    ],
)
def test_glm52_high_throughput_near_misses(
    _on_sm107,
    mapping_overrides: dict,
    kv_dtype: str,
    backend: str,
    index_n_heads: int,
    missed: str,
) -> None:
    config = _model_config(
        _glm52_config(index_n_heads=index_n_heads), **dict(_DEP16, **mapping_overrides)
    )
    config.moe_backend = backend
    kwargs = dict(kv_cache_config=KvCacheConfig(dtype=kv_dtype))
    assert modeling_v2_resolve(config, _llm_args("auto", **kwargs)) is None
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(config, _llm_args("require", **kwargs))


def test_glm52_high_throughput_declines_sm103() -> None:
    config = _model_config(_glm52_config(index_n_heads=32), **_DEP16)
    config.moe_backend = "MEGAMOE_CUTEDSL"
    args = _llm_args("auto", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert modeling_v2_resolve(config, args) is None
    with pytest.raises(ValueError, match=r"compute capability \(10, 3\)"):
        modeling_v2_resolve(
            config, _llm_args("require", kv_cache_config=KvCacheConfig(dtype="nvfp4"))
        )


def test_glm52_high_throughput_prefill_cuda_graph(_on_sm107, monkeypatch) -> None:
    """High-throughput supports breakable prefill CUDA graphs without warning and refuses piecewise."""
    from tensorrt_llm._torch.modeling_v2._features import PrefillCudaGraph
    from tensorrt_llm._torch.modeling_v2._router_index import NoTarget

    try:
        from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput.modeling import (
            ModelingV2Glm52Nvfp4Sm107HighThroughput,
        )
    except NoTarget:
        pytest.skip("requires libth_modeling_v2_glm_moe_dsa")

    config = _high_throughput_config()
    piecewise_args = dict(
        kv_cache_config=KvCacheConfig(dtype="nvfp4"), prefill_cuda_graph_backend="piecewise"
    )
    assert modeling_v2_resolve(config, _llm_args("auto", **piecewise_args)) is None
    with pytest.raises(ValueError, match="piecewise"):
        modeling_v2_resolve(config, _llm_args("require", **piecewise_args))

    warnings = []
    monkeypatch.setattr(
        _router_index.logger,
        "warning",
        lambda msg, *a, **k: warnings.append(msg) if msg.startswith("modeling_v2:") else None,
    )
    breakable_args = _llm_args(
        "require",
        kv_cache_config=KvCacheConfig(dtype="nvfp4"),
        prefill_cuda_graph_backend="breakable",
    )
    assert modeling_v2_resolve(config, breakable_args) is ModelingV2Glm52Nvfp4Sm107HighThroughput
    assert warnings == []
    assert (
        PrefillCudaGraph.gaps(ModelingV2Glm52Nvfp4Sm107HighThroughput, config, breakable_args) == []
    )


_TEP4_DENSE_PROJECTIONS = [
    f"model.layers.{layer_idx}.mlp.{projection}"
    for layer_idx in range(3)
    for projection in ("gate_proj", "up_proj", "down_proj")
]
_TEP4_SHARED_MODULES = [
    f"model.layers.{layer_idx}.mlp.shared_experts" for layer_idx in range(3, 78)
]


def _load_tep4_quantization(
    tmp_path: Path,
    exclude_modules: list[str],
    linear_overrides: dict[str, str] | None,
    kv_cache_quant_algo: str | None = "FP8",
) -> tuple[QuantConfig, dict[str, QuantConfig] | None]:
    """Parse synthetic checkpoint metadata with the production ModelOpt loader."""
    quant_path = tmp_path / "hf_quant_config.json"
    quantization: dict[str, object] = {
        "quant_algo": "NVFP4",
        "kv_cache_quant_algo": kv_cache_quant_algo,
        "group_size": 16,
        "exclude_modules": exclude_modules,
    }
    if linear_overrides is None:
        quantization["exclude_modules"] = [
            "lm_head",
            "model.embed_tokens",
            "model.layers.*.self_attn",
            "model.layers.*.mlp.gate",
            "model.layers.78",
            *exclude_modules,
        ]
    else:
        quantization["quant_algo"] = "MIXED_PRECISION"
        quantized_layers = {
            f"model.layers.{layer_idx}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
            for layer_idx in range(3, 78)
        }
        quantized_layers.update(
            {
                name: {"quant_algo": algorithm, "group_size": 16}
                for name, algorithm in linear_overrides.items()
            }
        )
        quantization["quantized_layers"] = quantized_layers
    quant_path.write_text(
        json.dumps({"producer": {"name": "modelopt"}, "quantization": quantization})
    )
    return ModelConfig.load_modelopt_quant_config(
        quant_path, tmp_path, "TRTLLM", architecture="GlmMoeDsaForCausalLM"
    )


@pytest.mark.parametrize(
    "exclude_modules,linear_overrides,mtp_enabled,missed",
    [
        pytest.param(
            ["model.layers.[012].mlp", *_TEP4_SHARED_MODULES],
            None,
            True,
            None,
            id="unquantized-dense-and-shared",
        ),
        pytest.param(
            [
                "model.layers.0*",
                "model.layers.1.*",
                "model.layers.2.*",
                *[f"{name}*" for name in _TEP4_SHARED_MODULES],
                "model.layers.78*",
            ],
            None,
            True,
            None,
            id="checkpoint-shaped-wildcards",
        ),
        pytest.param(
            [
                *[
                    name
                    for name in _TEP4_DENSE_PROJECTIONS
                    if name != "model.layers.0.mlp.gate_proj"
                ],
                *_TEP4_SHARED_MODULES,
            ],
            None,
            True,
            "model.layers.0.mlp.gate_proj",
            id="quantized-dense",
        ),
        pytest.param(
            [
                *[
                    name
                    for name in _TEP4_DENSE_PROJECTIONS
                    if name != "model.layers.2.mlp.down_proj"
                ],
                *_TEP4_SHARED_MODULES,
            ],
            None,
            True,
            "model.layers.2.mlp.down_proj",
            id="quantized-last-dense-down",
        ),
        pytest.param([], {}, True, None, id="mixed-routed-only"),
        pytest.param(
            [],
            {"model.layers.2.mlp.down_proj": "NVFP4"},
            True,
            "model.layers.2.mlp.down_proj",
            id="mixed-quantized-dense",
        ),
        pytest.param(
            [],
            {"model.layers.0.mlp.gate_up_proj": "NVFP4"},
            True,
            "model.layers.0.mlp.",
            id="mixed-fused-dense",
        ),
        pytest.param(
            [],
            {"model.layers.3.mlp.shared_experts.down_proj": "NVFP4"},
            True,
            "model.layers.3.mlp.shared_experts.down_proj",
            id="mixed-quantized-shared",
        ),
        pytest.param(
            [
                *_TEP4_DENSE_PROJECTIONS,
                *_TEP4_SHARED_MODULES[1:],
                "model.layers.3.mlp.shared_experts.gate_proj",
                "model.layers.3.mlp.shared_experts.up_proj",
            ],
            None,
            True,
            "model.layers.3.mlp.shared_experts.down_proj",
            id="quantized-shared-down",
        ),
        pytest.param(
            [],
            {"model.layers.78.mlp.shared_experts.down_proj": "NVFP4"},
            True,
            "model.layers.78.mlp.shared_experts.down_proj",
            id="mixed-quantized-mtp-shared",
        ),
        pytest.param(
            [],
            {"model.layers.78.mlp.shared_experts.down_proj": "NVFP4"},
            False,
            None,
            id="inactive-mtp-shared",
        ),
        pytest.param(
            [],
            {"model.layers.2.mlp.down_proj": "NO_QUANT"},
            True,
            None,
            id="explicit-no-quant",
        ),
        pytest.param(
            [
                "model.layers.[012].mlp.gate_up_proj",
                "model.layers.[012].mlp.down_proj",
                *_TEP4_SHARED_MODULES,
            ],
            None,
            True,
            None,
            id="fused-exclusions",
        ),
        pytest.param(
            [
                "model.layers.[012].mlp.gate_proj",
                "model.layers.[012].mlp.up_proj",
                "model.layers.[012].mlp.down_proj",
                *_TEP4_SHARED_MODULES,
            ],
            None,
            True,
            None,
            id="split-exclusions",
        ),
        pytest.param(
            ["model.layers.0.mlp.gate_proj"],
            {"model.layers.0.mlp.up_proj": "NVFP4"},
            True,
            "model.layers.0.mlp.up_proj",
            id="packed-sibling-of-excluded-projection",
        ),
        pytest.param(
            ["model.layers.0.mlp.gate_up_proj"],
            {"model.layers.0.mlp.up_proj": "NVFP4"},
            True,
            "model.layers.0.mlp.up_proj",
            id="packed-projection-behind-fused-exclusion",
        ),
    ],
)
def test_tep4_uses_effective_checkpoint_quantization(
    tmp_path: Path,
    exclude_modules: list[str],
    linear_overrides: dict[str, str] | None,
    mtp_enabled: bool,
    missed: str | None,
) -> None:
    quant_config, quant_config_dict = _load_tep4_quantization(
        tmp_path, exclude_modules, linear_overrides
    )
    if linear_overrides is None:
        assert quant_config.quant_algo == QuantAlgo.NVFP4
        for layer_idx in (10, 20):
            routed_projection = f"model.layers.{layer_idx}.mlp.experts.0.up_proj"
            assert not quant_config.is_module_excluded_from_quantization(routed_projection)
        for unpacked in (
            "model.layers.0.self_attn.q_a_proj",
            "model.layers.3.mlp.gate",
            "model.layers.78.mlp.experts.0.up_proj",
            "lm_head",
        ):
            assert quant_config.is_module_excluded_from_quantization(unpacked)
    model_config = ModelConfig(
        pretrained_config=_glm52_config(
            first_k_dense_replace=3,
            index_topk_freq=4,
            index_skip_topk_offset=3,
            indexer_types=[
                "full" if layer_idx < 3 or (layer_idx - 2) % 4 == 0 else "shared"
                for layer_idx in range(78)
            ],
        ),
        mapping=Mapping(**_TEP4),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_n_heads=32, index_head_dim=128, index_topk=2048
        ),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
        spec_config=MTPDecodingConfig(max_draft_len=3) if mtp_enabled else None,
    )
    resolved = modeling_v2_resolve(model_config, _llm_args("auto"))
    if missed is None:
        assert _qualified(resolved) == _TEP4_TARGET
        assert modeling_v2_resolve(model_config, _llm_args("require")) is resolved
    else:
        assert resolved is None
        with pytest.raises(ValueError, match=re.escape(missed)):
            modeling_v2_resolve(model_config, _llm_args("require"))


@pytest.mark.parametrize(
    "indexer_types,missed",
    [
        pytest.param(None, "indexer_types absent", id="missing"),
        pytest.param(["full"] * 77, "indexer_types covers 77 of 78", id="short"),
        pytest.param(17, "indexer_types is int", id="scalar"),
        pytest.param(["shared"] * 78, "indexer_types[0]='shared'", id="all-shared"),
        pytest.param(
            ["shared"] + ["full"] * 77, "indexer_types[0]='shared'", id="shared-before-owner"
        ),
        pytest.param(["full"] + ["shared"] * 77, None, id="shared-after-owner"),
    ],
)
def test_tep4_requires_indexer_schedule(
    tmp_path: Path, indexer_types: list[str] | int | None, missed: str | None
) -> None:
    pretrained_config = _glm52_config(first_k_dense_replace=3)
    if indexer_types is not None:
        pretrained_config.indexer_types = indexer_types
    quant_config, quant_config_dict = _load_tep4_quantization(tmp_path, [], {})
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**_TEP4),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_n_heads=32, index_head_dim=128, index_topk=2048
        ),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
    )
    if missed is None:
        resolved = modeling_v2_resolve(model_config, _llm_args("auto"))
        assert _qualified(resolved) == _TEP4_TARGET
        assert modeling_v2_resolve(model_config, _llm_args("require")) is resolved
        model_config.moe_disable_finalize_fusion = True
        assert modeling_v2_resolve(model_config, _llm_args("auto")) is None
        return
    assert modeling_v2_resolve(model_config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match=re.escape(missed)):
        modeling_v2_resolve(model_config, _llm_args("require"))


def test_non_tep4_ignores_indexer_schedule(tmp_path: Path) -> None:
    quant_config, quant_config_dict = _load_tep4_quantization(tmp_path, [], {})
    model_config = ModelConfig(
        pretrained_config=_glm52_config(first_k_dense_replace=3, indexer_types=17),
        mapping=Mapping(world_size=2, tp_size=2, moe_ep_size=2, moe_tp_size=1),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
    )
    assert modeling_v2_resolve(model_config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match="tep4 checkpoint not read"):
        modeling_v2_resolve(model_config, _llm_args("require"))


@pytest.mark.parametrize(
    "sharing_config,owns_cache",
    [
        pytest.param(
            dict(index_topk_freq=4, index_skip_topk_offset=3),
            True,
            id="frequency-provides-owner",
        ),
        pytest.param(
            dict(index_topk_freq=8, index_skip_topk_offset=3),
            False,
            id="frequency-omits-owner",
        ),
        pytest.param(
            dict(
                index_topk_freq=4,
                index_skip_topk_offset=3,
                index_topk_pattern=["F"] * 6 + ["S"],
            ),
            False,
            id="pattern-omits-owner",
        ),
        pytest.param(
            dict(
                index_topk_freq=8,
                index_skip_topk_offset=3,
                index_topk_pattern=["F"] * 7,
            ),
            True,
            id="pattern-provides-owner",
        ),
    ],
)
def test_tep4_requires_indexer_cache_pool(
    tmp_path: Path, sharing_config: dict, owns_cache: bool
) -> None:
    pretrained_config = _glm52_config(
        first_k_dense_replace=3,
        indexer_types=["full" if layer_idx in (0, 6) else "shared" for layer_idx in range(78)],
        **sharing_config,
    )
    sparse_config = DeepSeekSparseAttentionConfig(
        index_n_heads=32, index_head_dim=128, index_topk=2048
    )
    assert (
        sparse_config.to_sparse_params(
            pretrained_config=pretrained_config, layer_idx=6
        ).is_full_indexer_layer
        is owns_cache
    )
    assert sparse_config.to_sparse_params(
        pretrained_config=pretrained_config, layer_idx=78
    ).is_full_indexer_layer
    quant_config, quant_config_dict = _load_tep4_quantization(tmp_path, [], {})
    model_config = ModelConfig(
        pretrained_config=pretrained_config,
        mapping=Mapping(**_TEP4),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
        sparse_attention_config=sparse_config,
        spec_config=MTPDecodingConfig(max_draft_len=3),
    )
    resolved = modeling_v2_resolve(model_config, _llm_args("auto"))
    if owns_cache:
        assert _qualified(resolved) == _TEP4_TARGET
        assert modeling_v2_resolve(model_config, _llm_args("require")) is resolved
    else:
        assert resolved is None
        with pytest.raises(
            ValueError,
            match="indexer_types layer 6 has no indexer K-cache.*index_topk_pattern.*index_topk_freq",
        ):
            modeling_v2_resolve(model_config, _llm_args("require"))


@pytest.mark.parametrize(
    "omitted_layer",
    [None, 6, 78],
    ids=["missing-config", "trunk-instance-policy", "mtp-instance-policy"],
)
def test_tep4_uses_deployment_sparse_config(tmp_path: Path, omitted_layer: int | None) -> None:
    class SparseConfigWithoutPool(DeepSeekSparseAttentionConfig):
        @staticmethod
        def _is_full_indexer_layer(pretrained_config: object, layer_idx: int) -> bool:
            return layer_idx != omitted_layer

    quant_config, quant_config_dict = _load_tep4_quantization(tmp_path, [], {})
    model_config = ModelConfig(
        pretrained_config=_glm52_config(first_k_dense_replace=3, indexer_types=["full"] * 78),
        mapping=Mapping(**_TEP4),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
        sparse_attention_config=SparseConfigWithoutPool(
            index_n_heads=32, index_head_dim=128, index_topk=2048
        )
        if omitted_layer is not None
        else None,
        spec_config=MTPDecodingConfig(max_draft_len=3) if omitted_layer == 78 else None,
    )
    missed = (
        f"layer {omitted_layer} has no indexer K-cache"
        if omitted_layer is not None
        else "sparse_attention_config absent"
    )
    assert modeling_v2_resolve(model_config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(model_config, _llm_args("require"))


@pytest.mark.parametrize("mixed_precision", [False, True], ids=["homogeneous", "per-linear"])
def test_tep4_preserves_kv_cache_override(tmp_path: Path, mixed_precision: bool) -> None:
    from tensorrt_llm._torch.pyexecutor.model_loader import validate_and_set_kv_cache_quant

    packed = "model.layers.2.mlp.down_proj"
    excluded = [name for name in _TEP4_DENSE_PROJECTIONS if name != packed]
    quant_config, quant_config_dict = _load_tep4_quantization(
        tmp_path,
        [] if mixed_precision else [*excluded, *_TEP4_SHARED_MODULES],
        {packed: "NVFP4"} if mixed_precision else None,
        kv_cache_quant_algo=None,
    )
    model_config = ModelConfig(
        pretrained_config=_glm52_config(first_k_dense_replace=3, indexer_types=["full"] * 78),
        mapping=Mapping(**_TEP4),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_n_heads=32, index_head_dim=128, index_topk=2048
        ),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
    )
    args = _llm_args("auto", kv_cache_config=KvCacheConfig(dtype="fp8"))
    resolved = modeling_v2_resolve(model_config, args)
    validate_and_set_kv_cache_quant(model_config, args.kv_cache_config.dtype)
    assert model_config.quant_config.layer_quant_mode.has_fp8_kv_cache()
    assert model_config.quant_config.quant_mode.has_fp8_kv_cache()
    if model_config.quant_config_dict is not None:
        assert all(
            config.layer_quant_mode.has_fp8_kv_cache() and config.quant_mode.has_fp8_kv_cache()
            for config in model_config.quant_config_dict.values()
        )
    assert resolved is None


_TP8_TARGET = "models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tp8.modeling.ModelingV2Glm52Nvfp4Sm103Tp8"


def _stub_target(monkeypatch, qualified_name, **attributes):
    """Route to ``qualified_name`` on CPU without loading the target's native ops."""
    module_name, class_name = qualified_name.rsplit(".", 1)
    stub = ModuleType(f"tensorrt_llm._torch.modeling_v2.{module_name}")
    setattr(stub, class_name, type(class_name, (), {"__module__": stub.__name__, **attributes}))
    monkeypatch.setitem(sys.modules, stub.__name__, stub)


def _glm53_tp8_config(**changes):
    """GLM-5.3-NVFP4 on tp8 with MTP5: its MIXED_PRECISION export has NVFP4 routed experts in
    layers 3-77 and FP8 dense MLPs before them. ``changes`` maps a module to an algorithm, or
    to None to drop it."""
    layers = {"model.layers.0.mlp.gate_up_proj": {"quant_algo": "FP8"}}
    layers.update({f"model.layers.{i}.mlp.experts": {"quant_algo": "NVFP4"} for i in range(3, 78)})
    for name, algo in changes.items():
        if algo is None:
            layers.pop(name)
        else:
            layers[name] = {"quant_algo": algo}
    quantization = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt"},
        "ignore": ["model.layers.78*"],
        "quantized_layers": layers,
    }
    pretrained = _glm52_config(
        quantization_config=quantization,
        num_attention_heads=64,
        index_topk=2048,
        first_k_dense_replace=3,
        index_topk_freq=4,
        index_skip_topk_offset=3,
    )
    return _model_config(
        pretrained,
        spec_config=MTPDecodingConfig(max_draft_len=5),
        world_size=8,
        tp_size=8,
        moe_ep_size=1,
        moe_tp_size=8,
    )


def test_tp8_matches_glm53(monkeypatch):
    _stub_target(monkeypatch, _TP8_TARGET)
    config = _glm53_tp8_config()
    assert _qualified(modeling_v2_resolve(config, _llm_args("require"))) == _TP8_TARGET


def test_tp8_declines_deterministic_glm52(monkeypatch):
    _stub_target(monkeypatch, _TP8_TARGET)
    monkeypatch.setenv("FORCE_DETERMINISTIC", "1")
    config = _glm53_tp8_config()
    config.pretrained_config.quantization_config.update(quant_algo="NVFP4", quantized_layers=None)
    assert modeling_v2_resolve(config, _llm_args("auto")) is None
    with pytest.raises(ValueError, match="requires the fused MoE finalize"):
        modeling_v2_resolve(config, _llm_args("require"))


@pytest.mark.parametrize(
    "changes, missed",
    [
        ({"model.layers.10.mlp.shared_experts.gate_up_proj": "NVFP4"}, "shared_experts"),
        ({"model.layers.10.mlp.experts": None}, r"routed experts in layers \[10\]"),
        ({"model.layers.78.mlp.experts": "NVFP4"}, "MTP layer quantized"),
        ({"model.layers.10.mlp.experts": "FP8"}, r"'model\.layers\.10\.mlp\.experts' as FP8"),
        ({"model.layers.10.self_attn.q_a_proj": "FP8"}, "self_attn.q_a_proj"),
        ({"lm_head": "FP8"}, "'lm_head'"),
    ],
    ids=["shared-experts", "missing-experts", "mtp-layer", "fp8-experts", "attention", "lm-head"],
)
def test_tp8_declines_other_mixed_precision(monkeypatch, changes, missed):
    _stub_target(monkeypatch, _TP8_TARGET)
    with pytest.raises(ValueError, match=missed):
        modeling_v2_resolve(_glm53_tp8_config(**changes), _llm_args("require"))


def _sm107_low_latency(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    monkeypatch.setattr(
        "tensorrt_llm._torch.distributed.ops.mcast_device_supported",
        lambda *a, **k: True,
    )
    return _model_config(_glm52_config(), **_TP16), {}, _GLM52_TARGET


def _sm103_tep4(monkeypatch, tmp_path: Path):
    _stub_target(monkeypatch, _TEP4_TARGET)
    quant_config, quant_config_dict = _load_tep4_quantization(tmp_path, [], {})
    config = ModelConfig(
        pretrained_config=_glm52_config(
            first_k_dense_replace=3, indexer_types=["full"] + ["shared"] * 77
        ),
        mapping=Mapping(**_TEP4),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_n_heads=32, index_head_dim=128, index_topk=2048
        ),
        quant_config=quant_config,
        quant_config_dict=quant_config_dict,
    )
    return config, {}, _TEP4_TARGET


def _sm103_tp8(monkeypatch, tmp_path: Path):
    _stub_target(monkeypatch, _TP8_TARGET)
    return _glm53_tp8_config(), {}, _TP8_TARGET


# The targets that also apply the MLA RoPE with kernels of their own, which do not mix it.
_UNMIXED_MLA_ROPE_DEPLOYMENTS = {
    "sm107-low-latency": _sm107_low_latency,
    "sm103-tep4": _sm103_tep4,
    "sm103-tp8": _sm103_tp8,
}


@pytest.mark.parametrize("deployment", list(_UNMIXED_MLA_ROPE_DEPLOYMENTS))
def test_mla_rope_mixing_declines_targets_with_their_own_rope(monkeypatch, tmp_path, deployment):
    """``TRTLLM_MLA_ROPE_HADAMARD=1`` mixes the MLA RoPE in the built-in kernels only, and these
    targets also apply it with kernels of their own, so their KV cache would hold keys in two bases:
    while it is on, ``auto`` builds the built-in model and ``require`` says why."""
    config, kwargs, target = _UNMIXED_MLA_ROPE_DEPLOYMENTS[deployment](monkeypatch, tmp_path)
    assert _qualified(modeling_v2_resolve(config, _llm_args("require", **kwargs))) == target
    _set_mla_rope_mixing(monkeypatch, True)
    assert modeling_v2_resolve(config, _llm_args("auto", **kwargs)) is None
    target_class = target.rsplit(".", 1)[1]
    with pytest.raises(ValueError, match=rf"TRTLLM_MLA_ROPE_HADAMARD=1 .*{target_class}"):
        modeling_v2_resolve(config, _llm_args("require", **kwargs))


@pytest.mark.parametrize("mode", ["auto", "require"])
def test_mla_rope_mixing_keeps_the_high_throughput_target(
    _high_throughput_target, monkeypatch, mode
):
    """The sm107 high-throughput target applies the MLA RoPE only with the built-in kernels, so it
    follows the switch and stays routed."""
    config = _high_throughput_config()
    _set_mla_rope_mixing(monkeypatch, True)
    args = _llm_args(mode, kv_cache_config=KvCacheConfig(dtype="nvfp4"))
    assert _qualified(modeling_v2_resolve(config, args)) == _GLM52_HIGH_THROUGHPUT_TARGET


def test_glm52_sm107_low_latency_routing_multicast_gate(monkeypatch):
    """TP8/TP16 use one rank-local multicast probe before target import; TP4 stays routed."""
    import builtins
    import sys
    import threading
    from dataclasses import replace
    from types import SimpleNamespace

    from test_common.rank_barrier import BoundedGroupComm, FullWorldMpiParent, run_ranks

    from tensorrt_llm._torch.distributed import ops as dist_ops
    from tensorrt_llm._torch.distributed.communicator import Distributed
    from tensorrt_llm._torch.modeling_v2._router_index import modeling_v2_resolve_on_all_ranks
    from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM

    monkeypatch.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 7))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dist_ops, "mpi_disabled", lambda: False)

    orig_import = builtins.__import__
    glm_imports: list[str] = []
    glm_mod_name = (
        "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa."
        "glm_5_2_nvfp4__sm_107__low_latency.modeling"
    )

    def _forbid_glm_import(name, globals=None, locals=None, fromlist=(), level=0):
        if "glm_5_2_nvfp4__sm_107__low_latency" in name:
            glm_imports.append(name)
            raise AssertionError(f"declined GLM route imported target: {name}")
        return orig_import(name, globals, locals, fromlist, level)

    glm_route = _router_index.registered_routes()["GlmMoeDsaForCausalLM"]

    # Direct route and standalone resolve: single rank-local probe with effective handle mode,
    # zero TP votes, zero target imports when declined, and TP4 IPC decode preserved.
    with monkeypatch.context() as mp:
        tp8_parent = FullWorldMpiParent(8)
        tp8_parent.set_rank(0)
        mp.setattr(dist_ops, "mpi_comm", lambda p=tp8_parent: p)
        probes: list[tuple[int, bool]] = []

        def _record_probe(dev, use_fabric_handle=False):
            probes.append((dev, use_fabric_handle))
            return False

        mp.setattr(dist_ops, "mcast_device_supported", _record_probe)
        with monkeypatch.context() as mp_deny:
            mp_deny.delitem(sys.modules, glm_mod_name, raising=False)
            mp_deny.setattr(builtins, "__import__", _forbid_glm_import)
            for tp, gpn, force_env, expected_fabric in (
                (8, 8, None, False),
                (8, 8, "1", True),
                (16, 4, None, True),
            ):
                if force_env is None:
                    mp_deny.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
                else:
                    mp_deny.setenv("TRTLLM_FORCE_MNNVL_AR", force_env)
                cfg = _model_config(
                    _glm52_config(),
                    world_size=tp,
                    gpus_per_node=gpn,
                    tp_size=tp,
                    moe_ep_size=1,
                    moe_tp_size=tp,
                )
                probes.clear()
                with pytest.raises(_router_index.NoTarget, match="CUDA NVLink multicast"):
                    glm_route(cfg, _llm_args("auto"), (10, 7))
                assert probes == [(0, expected_fabric)]
                probes.clear()
                assert modeling_v2_resolve(cfg, _llm_args("auto")) is None
                assert probes == [(0, expected_fabric)]
                with pytest.raises(ValueError, match="CUDA NVLink multicast"):
                    modeling_v2_resolve(cfg, _llm_args("require"))
            assert glm_imports == []
        assert tp8_parent.allreduce_calls == 0

        # TP4 stays routed for IPC decode even when multicast is unsupported.
        tp4_cfg = _model_config(
            _glm52_config(), world_size=4, tp_size=4, moe_ep_size=1, moe_tp_size=4
        )
        assert _qualified(modeling_v2_resolve(tp4_cfg, _llm_args("auto"))) == _GLM52_TARGET
        assert _qualified(modeling_v2_resolve(tp4_cfg, _llm_args("require"))) == _GLM52_TARGET

        # Capable single-node forced-fabric TP8 queries once with use_fabric_handle=True.
        probes.clear()
        mp.setenv("TRTLLM_FORCE_MNNVL_AR", "1")
        mp.setattr(
            dist_ops,
            "mcast_device_supported",
            lambda dev, use_fabric_handle=False: probes.append((dev, use_fabric_handle)) or True,
        )
        tp8_cfg = _model_config(
            _glm52_config(), world_size=8, gpus_per_node=8, tp_size=8, moe_ep_size=1, moe_tp_size=8
        )
        assert _qualified(glm_route(tp8_cfg, _llm_args("auto"), (10, 7))) == _GLM52_TARGET
        assert probes == [(0, True)]
        assert tp8_parent.allreduce_calls == 0

        # Standalone probe error: unhonored pinned cutlass tactic and absent optional native
        # library preserve their independent refusals; otherwise eligible target propagates error.
        mp.delenv("TRTLLM_FORCE_MNNVL_AR", raising=False)
        mp.setattr(
            dist_ops,
            "mcast_device_supported",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA driver probe failed")),
        )
        cutlass_cfg = replace(tp8_cfg, moe_tactic="cutlass")
        with _router_index.without_feature_checks():
            assert modeling_v2_resolve(cutlass_cfg, _llm_args("auto")) is None
            with pytest.raises(ValueError, match="cutlass"):
                modeling_v2_resolve(cutlass_cfg, _llm_args("require"))
            with pytest.raises(RuntimeError, match="CUDA driver probe failed"):
                modeling_v2_resolve(tp8_cfg, _llm_args("auto"))
        with monkeypatch.context() as mp_absent:
            mp_absent.delitem(sys.modules, glm_mod_name, raising=False)
            mp_absent.setattr(
                builtins,
                "__import__",
                lambda name, globals=None, locals=None, fromlist=(), level=0: (
                    (_ for _ in ()).throw(
                        _router_index.NoTarget("missing optional GLM native library")
                    )
                    if "glm_5_2_nvfp4__sm_107__low_latency" in name
                    else orig_import(name, globals, locals, fromlist, level)
                ),
            )
            with _router_index.without_feature_checks():
                assert modeling_v2_resolve(tp8_cfg, _llm_args("auto")) is None
                with pytest.raises(ValueError, match="missing optional GLM native library"):
                    modeling_v2_resolve(tp8_cfg, _llm_args("require"))
        assert tp8_parent.allreduce_calls == 0

    # Multi-rank modeling_v2_resolve_on_all_ranks: single outcome exchange, 0 TP votes.
    for tp, gpus_per_node in ((8, 8), (16, 4)):
        world = BoundedGroupComm(tp)
        parent = FullWorldMpiParent(tp)
        exchanges: list[int] = []
        monkeypatch.setattr(dist_ops, "mpi_comm", lambda p=parent: p)
        monkeypatch.setattr(
            Distributed,
            "get",
            classmethod(
                lambda cls, m, w=world, ex=exchanges, p=parent: SimpleNamespace(
                    allgather=lambda obj: (
                        ex.append(p.Get_rank()),
                        w.allgather_ordered(p.Get_rank(), obj),
                    )[1]
                )
            ),
        )

        def _run_tp(
            r: int,
            n=tp,
            gpn=gpus_per_node,
            p=parent,
            mode: str = "auto",
            moe_tactic: str | None = None,
        ):
            p.set_rank(r)
            cfg = _model_config(
                _glm52_config(),
                world_size=n,
                rank=r,
                gpus_per_node=gpn,
                tp_size=n,
                moe_ep_size=1,
                moe_tp_size=n,
            )
            if moe_tactic is not None:
                cfg = replace(cfg, moe_tactic=moe_tactic)
            with _router_index.without_feature_checks():
                return modeling_v2_resolve_on_all_ranks(cfg, _llm_args(mode))

        # Uniformly incapable: AUTO falls back to built-in, REQUIRE raises ValueError, 0 imports.
        with monkeypatch.context() as mp:
            mp.setattr(
                dist_ops, "mcast_device_supported", lambda dev, use_fabric_handle=False: False
            )
            mp.delitem(sys.modules, glm_mod_name, raising=False)
            mp.setattr(builtins, "__import__", _forbid_glm_import)
            exchanges.clear()
            assert (
                run_ranks(
                    [lambda r=r: _run_tp(r) for r in range(tp)],
                    on_error=lambda: (world.abort(), parent.abort()),
                )
                == [None] * tp
            )
            assert len(exchanges) == tp
            assert parent.allreduce_calls == 0
            _, req_errs = run_ranks(
                [lambda r=r: _run_tp(r, mode="require") for r in range(tp)],
                on_error=lambda: (world.abort(), parent.abort()),
                allow_errors=True,
            )
            assert all(
                isinstance(e, ValueError)
                and not isinstance(e, threading.BrokenBarrierError)
                and "CUDA NVLink multicast" in str(e)
                for e in req_errs
            ), req_errs
            assert glm_imports == []

        # Uniformly capable: all ranks select the V2 target in one exchange with 0 TP votes.
        with monkeypatch.context() as mp:
            mp.setattr(
                dist_ops, "mcast_device_supported", lambda dev, use_fabric_handle=False: True
            )
            exchanges.clear()
            res = run_ranks(
                [lambda r=r: _run_tp(r) for r in range(tp)],
                on_error=lambda: (world.abort(), parent.abort()),
            )
            assert all(_qualified(t) == _GLM52_TARGET for t in res)
            assert len(exchanges) == tp
            assert parent.allreduce_calls == 0

        if tp == 8:
            # Mixed multicast capability reports rank disagreement cleanly without hanging.
            with monkeypatch.context() as mp:
                mp.setattr(
                    dist_ops,
                    "mcast_device_supported",
                    lambda dev, use_fabric_handle=False, p=parent: p.Get_rank() != 7,
                )
                _, auto_errs = run_ranks(
                    [lambda r=r: _run_tp(r, mode="auto") for r in range(8)],
                    on_error=lambda: (world.abort(), parent.abort()),
                    allow_errors=True,
                )
                assert all(
                    isinstance(e, RuntimeError)
                    and not isinstance(e, threading.BrokenBarrierError)
                    and "ranks disagree" in str(e)
                    for e in auto_errs
                ), auto_errs
                _, req_errs = run_ranks(
                    [lambda r=r: _run_tp(r, mode="require") for r in range(8)],
                    on_error=lambda: (world.abort(), parent.abort()),
                    allow_errors=True,
                )
                assert isinstance(req_errs[7], ValueError) and "CUDA NVLink multicast" in str(
                    req_errs[7]
                )
                assert all(
                    isinstance(e, RuntimeError)
                    and not isinstance(e, threading.BrokenBarrierError)
                    and "other ranks failed to resolve" in str(e)
                    for e in req_errs[:7]
                ), req_errs
                assert parent.allreduce_calls == 0

            # Rank-0 probe error distinction: independent refusals (pinned cutlass tactic or
            # absent optional native library) win in both AUTO and REQUIRE, while an otherwise
            # eligible deployment propagates the driver error to all ranks.
            with monkeypatch.context() as mp:
                mp.setattr(
                    dist_ops,
                    "mcast_device_supported",
                    lambda dev, use_fabric_handle=False, p=parent: (
                        (_ for _ in ()).throw(RuntimeError("CUDA driver probe failed"))
                        if p.Get_rank() == 0
                        else True
                    ),
                )
                assert (
                    run_ranks(
                        [
                            lambda r=r: _run_tp(r, mode="auto", moe_tactic="cutlass")
                            for r in range(8)
                        ],
                        on_error=lambda: (world.abort(), parent.abort()),
                    )
                    == [None] * 8
                )
                _, cutlass_req_errs = run_ranks(
                    [
                        lambda r=r: _run_tp(r, mode="require", moe_tactic="cutlass")
                        for r in range(8)
                    ],
                    on_error=lambda: (world.abort(), parent.abort()),
                    allow_errors=True,
                )
                assert all(
                    isinstance(e, ValueError) and "cutlass" in str(e) for e in cutlass_req_errs
                ), cutlass_req_errs
                _, eligible_errs = run_ranks(
                    [lambda r=r: _run_tp(r, mode="auto") for r in range(8)],
                    on_error=lambda: (world.abort(), parent.abort()),
                    allow_errors=True,
                )
                assert isinstance(
                    eligible_errs[0], RuntimeError
                ) and "CUDA driver probe failed" in str(eligible_errs[0])
                assert all(
                    isinstance(e, RuntimeError)
                    and not isinstance(e, threading.BrokenBarrierError)
                    and "other ranks failed to resolve" in str(e)
                    for e in eligible_errs[1:]
                ), eligible_errs
                with monkeypatch.context() as mp_absent:
                    mp_absent.delitem(sys.modules, glm_mod_name, raising=False)
                    mp_absent.setattr(
                        builtins,
                        "__import__",
                        lambda name, globals=None, locals=None, fromlist=(), level=0: (
                            (_ for _ in ()).throw(
                                _router_index.NoTarget("missing optional GLM native library")
                            )
                            if "glm_5_2_nvfp4__sm_107__low_latency" in name
                            else orig_import(name, globals, locals, fromlist, level)
                        ),
                    )
                    assert (
                        run_ranks(
                            [lambda r=r: _run_tp(r, mode="auto") for r in range(8)],
                            on_error=lambda: (world.abort(), parent.abort()),
                        )
                        == [None] * 8
                    )
                    _, absent_req_errs = run_ranks(
                        [lambda r=r: _run_tp(r, mode="require") for r in range(8)],
                        on_error=lambda: (world.abort(), parent.abort()),
                        allow_errors=True,
                    )
                    assert all(
                        isinstance(e, ValueError)
                        and "missing optional GLM native library" in str(e)
                        for e in absent_req_errs
                    ), absent_req_errs
                assert parent.allreduce_calls == 0

            # Broken built-in provider on rank 0 during AUTO decline propagates to all peers.
            with monkeypatch.context() as mp:
                orig_resolve_class = AutoModelForCausalLM._resolve_class
                mp.setattr(
                    dist_ops, "mcast_device_supported", lambda dev, use_fabric_handle=False: False
                )
                mp.setattr(
                    AutoModelForCausalLM,
                    "_resolve_class",
                    classmethod(
                        lambda cls, cfg, p=parent: (
                            (_ for _ in ()).throw(
                                ModuleNotFoundError("missing built-in provider dependency")
                            )
                            if p.Get_rank() == 0
                            else orig_resolve_class(cfg)
                        )
                    ),
                )
                _, builtin_errs = run_ranks(
                    [lambda r=r: _run_tp(r, mode="auto") for r in range(8)],
                    on_error=lambda: (world.abort(), parent.abort()),
                    allow_errors=True,
                )
                assert isinstance(builtin_errs[0], ModuleNotFoundError)
                assert all(
                    isinstance(e, RuntimeError)
                    and not isinstance(e, threading.BrokenBarrierError)
                    and "other ranks failed to resolve" in str(e)
                    for e in builtin_errs[1:]
                ), builtin_errs
                assert parent.allreduce_calls == 0
