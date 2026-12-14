# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the engine's switch to the Kimi K3 Helix16 generation target (``TRTLLM_K3_ULL_GEN``)
and of the target's deployment checks.

The three switch points (model class, KV cache manager class, speculative metadata class) run in
their own interpreter per switch state, since this test process imports the target itself: with
the switch off they return this tree's classes and no module of the target is loaded; with it on
they return the target's.
"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608 import hooks, validation
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608.spec import K3UllSpecMetadata
from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM
from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig
from tensorrt_llm.mapping import CpType, Mapping

K = validation.DRAFT_LEN
TARGET = "tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl"

# The three switch points on minimal configs: the Kimi K3 vision-language architecture, its
# KDA + MLA text config with an NVFP4 KV cache, and a standalone DSpark drafter.
_PROBE = r"""
import json
import sys
from types import SimpleNamespace

import torch

from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM
from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
from tensorrt_llm._torch.speculative.utils import get_spec_metadata
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, KvCacheConfig


def name(obj):
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


model_config = SimpleNamespace(
    pretrained_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"]),
    mm_encoder_only=False,
    spec_config=None,
)
text_config = SimpleNamespace(
    pretrained_config=SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        linear_attn_config={"kda_layers": [1, 3], "full_attn_layers": [2, 4]},
    ),
    quant_config=SimpleNamespace(quant_mode=SimpleNamespace(has_fp4_kv_cache=lambda: True)),
    mapping=None,
    spec_config=None,
    sparse_attention_config=None,
    get_num_mamba_layers=lambda: 2,
)
kv_cache_config = KvCacheConfig(dtype="nvfp4", tokens_per_block=128, use_kv_cache_manager_v2=True)
hf_config = SimpleNamespace(hidden_size=64, torch_dtype=torch.bfloat16, vocab_size=1024)
dspark = DSparkDecodingConfig(max_draft_len=7, speculative_model="unused")
result = {
    "model": name(AutoModelForCausalLM._resolve_class(model_config)),
    "kv_cache_manager": name(get_kv_cache_manager_cls(text_config, kv_cache_config)),
    "spec_metadata": name(
        get_spec_metadata(dspark, hf_config, max_num_requests=4, max_num_tokens=32)
    ),
    "target_modules": sorted(m for m in sys.modules if m.startswith("tensorrt_llm._torch.modeling_v2")),
}
print("PROBE " + json.dumps(result))
"""


def _probe(switch):
    env = dict(os.environ)
    env.pop(hooks.ULL_GEN_ENV, None)
    if switch is not None:
        env[hooks.ULL_GEN_ENV] = switch
    result = subprocess.run(
        [sys.executable, "-c", _PROBE], env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stderr[-4000:]
    line = [ln for ln in result.stdout.splitlines() if ln.startswith("PROBE ")][-1]
    return json.loads(line[len("PROBE ") :])


@pytest.mark.parametrize("switch", [None, "0"], ids=["unset", "off"])
def test_switch_off_keeps_this_trees_classes(switch):
    result = _probe(switch)
    assert result == {
        "model": "tensorrt_llm._torch.models.modeling_kimi_k3_vl.KimiK3ForConditionalGeneration",
        "kv_cache_manager": (
            "tensorrt_llm._torch.pyexecutor.mamba_cache_manager.KDAHybridCacheManagerV2"
        ),
        "spec_metadata": "tensorrt_llm._torch.speculative.dflash.DFlashSpecMetadata",
        "target_modules": [],
    }


def test_switch_on_selects_the_target():
    result = _probe("1")
    assert result["model"] == (
        f"{TARGET}.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1.modeling."
        "ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1"
    )
    assert result["kv_cache_manager"] == (
        f"{TARGET}.ops.cache.k3_ull_cache_manager.K3UllCacheManager"
    )
    assert result["spec_metadata"] == f"{TARGET}.g2608.spec.K3UllSpecMetadata"
    assert f"{TARGET}.g2608.hooks" in result["target_modules"]


def test_switch_value_is_strict(monkeypatch):
    monkeypatch.setenv(hooks.ULL_GEN_ENV, "maybe")
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=[hooks.ARCHITECTURE]),
        mm_encoder_only=False,
        spec_config=None,
    )
    with pytest.raises(ValueError, match=hooks.ULL_GEN_ENV):
        AutoModelForCausalLM._resolve_class(config)


def test_spec_metadata_switch_passes_this_trees_arguments(monkeypatch):
    """With the switch on, the speculative metadata is the target's class built with exactly the
    arguments this tree's DFlash metadata gets with the switch off."""
    from tensorrt_llm._torch.speculative import utils as spec_utils

    calls = {}

    def recorder(name):
        def record(**kwargs):
            calls[name] = kwargs
            return name

        return record

    monkeypatch.setattr(spec_utils, "DFlashSpecMetadata", recorder("off"))
    monkeypatch.setattr(hooks, "spec_metadata_class", lambda: recorder("on"))
    dspark = DSparkDecodingConfig(max_draft_len=K, speculative_model="unused")
    model_config = SimpleNamespace(hidden_size=64, torch_dtype=torch.bfloat16, vocab_size=1024)
    kwargs = dict(max_num_requests=4, max_num_tokens=32)
    monkeypatch.delenv(hooks.ULL_GEN_ENV, raising=False)
    assert spec_utils.get_spec_metadata(dspark, model_config, **kwargs) == "off"
    monkeypatch.setenv(hooks.ULL_GEN_ENV, "1")
    assert spec_utils.get_spec_metadata(dspark, model_config, **kwargs) == "on"
    assert calls["on"] == calls["off"]
    assert calls["off"]["max_draft_len"] == K


def test_switch_serves_only_the_kimi_k3_checkpoint():
    with pytest.raises(ValueError, match="KimiK3ForConditionalGeneration"):
        hooks.model_class("DeepseekV3ForCausalLM")


# ---------------------------------------------------------------------------- deployment


def _helix16() -> Mapping:
    return Mapping(
        world_size=16,
        rank=0,
        tp_size=1,
        pp_size=1,
        cp_size=16,
        cp_config={"cp_type": CpType.HELIX},
        moe_tp_size=16,
        moe_ep_size=1,
    )


def _mapping_like(mapping: Mapping, **changes) -> SimpleNamespace:
    fields = {
        name: getattr(mapping, name)
        for name in ("cp_size", "tp_size", "pp_size", "moe_tp_size", "moe_ep_size")
    }
    fields["enable_attention_dp"] = mapping.enable_attention_dp
    helix = changes.pop("helix", mapping.has_cp_helix())
    fields.update(changes)
    return SimpleNamespace(has_cp_helix=lambda: helix, **fields)


def _model_config(mapping=None, *, fp4_kv=True, spec_config="dspark"):
    if spec_config == "dspark":
        spec_config = DSparkDecodingConfig(max_draft_len=K, speculative_model="unused")
    return SimpleNamespace(
        mapping=_helix16() if mapping is None else mapping,
        quant_config=SimpleNamespace(quant_mode=SimpleNamespace(has_fp4_kv_cache=lambda: fp4_kv)),
        spec_config=spec_config,
    )


@pytest.fixture
def deployment(monkeypatch):
    """The target deployment's environment: an SM107 GPU with the Rubin CuTe DSL, data-free scales,
    the unified MLA draft cache, a generation server."""
    monkeypatch.setattr(validation, "_device_sm_version", lambda: validation.SM_VERSION)
    monkeypatch.setattr(validation, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", True)
    monkeypatch.setattr(validation, "FP4_MLA_DATA_FREE_SCALES", True)
    monkeypatch.setenv("TLLM_DSPARK_UNIFIED_MLA_DRAFT_CACHE", "1")
    monkeypatch.delenv("TLLM_DSPARK_DISABLE_UNIFIED_DRAFT_CACHE", raising=False)
    monkeypatch.setenv("TRTLLM_DISAGG_ROLE", "generation")
    return monkeypatch


def test_constants_are_the_chains():
    assert (validation.CP_SIZE, validation.MOE_TP_SIZE, validation.MOE_EP_SIZE) == (16, 16, 1)
    assert (validation.DRAFT_LEN, validation.MAX_BATCH_SIZE) == (7, 4)
    assert validation.SM_VERSION == 107


def test_the_target_deployment_passes(deployment):
    assert validation.deployment_errors(_model_config()) == []
    validation.validate_generation_deployment(_model_config())


@pytest.mark.parametrize(
    "case, expected",
    [
        ("sm100", "an SM107 GPU with a Rubin-capable CuTe DSL (got SM100"),
        ("no_rubin_dsl", "Rubin CuTe DSL unavailable"),
        ("cp8", "Helix context parallelism over 16 ranks"),
        ("no_helix", "Helix context parallelism over 16 ranks"),
        ("tp2", "tensor and pipeline parallel size 1"),
        ("pp2", "tensor and pipeline parallel size 1"),
        ("attention_dp", "no attention data parallelism"),
        ("moe_ep", "routed experts MoE TP16 EP1"),
        ("fp8_kv", "NVFP4 KV cache"),
        ("static_scales", "TRTLLM_FP4_MLA_DATA_FREE_SCALES=1"),
        ("no_spec", "standalone DSpark drafter"),
        ("draft_len", "DSpark draft length 7"),
        ("no_unified_cache", "TLLM_DSPARK_UNIFIED_MLA_DRAFT_CACHE=1"),
        ("unified_cache_disabled", "TLLM_DSPARK_UNIFIED_MLA_DRAFT_CACHE=1"),
        ("context_server", "a generation server"),
    ],
)
def test_other_deployments_are_refused(deployment, case, expected):
    helix16 = _helix16()
    mapping = {
        "cp8": _mapping_like(helix16, cp_size=8),
        "no_helix": _mapping_like(helix16, helix=False),
        "tp2": _mapping_like(helix16, tp_size=2),
        "pp2": _mapping_like(helix16, pp_size=2),
        "attention_dp": _mapping_like(helix16, enable_attention_dp=True),
        "moe_ep": _mapping_like(helix16, moe_tp_size=4, moe_ep_size=4),
    }.get(case)
    kwargs = {}
    if case == "sm100":
        deployment.setattr(validation, "_device_sm_version", lambda: 100)
    elif case == "no_rubin_dsl":
        deployment.setattr(validation, "IS_CUTLASS_DSL_RUBIN_AVAILABLE", False)
    elif case == "fp8_kv":
        kwargs["fp4_kv"] = False
    elif case == "static_scales":
        deployment.setattr(validation, "FP4_MLA_DATA_FREE_SCALES", False)
    elif case == "no_spec":
        kwargs["spec_config"] = None
    elif case == "draft_len":
        kwargs["spec_config"] = DSparkDecodingConfig(
            max_draft_len=K - 1, speculative_model="unused"
        )
    elif case == "no_unified_cache":
        deployment.delenv("TLLM_DSPARK_UNIFIED_MLA_DRAFT_CACHE")
    elif case == "unified_cache_disabled":
        deployment.setenv("TLLM_DSPARK_DISABLE_UNIFIED_DRAFT_CACHE", "1")
    elif case == "context_server":
        deployment.setenv("TRTLLM_DISAGG_ROLE", "context")
    errors = validation.deployment_errors(_model_config(mapping, **kwargs))
    assert len(errors) == 1 and expected in errors[0], errors
    with pytest.raises(ValueError, match="TRTLLM_K3_ULL_GEN=1"):
        validation.validate_generation_deployment(_model_config(mapping, **kwargs))


def test_every_missed_requirement_is_listed(deployment):
    deployment.setattr(validation, "FP4_MLA_DATA_FREE_SCALES", False)
    with pytest.raises(ValueError) as error:
        validation.validate_generation_deployment(_model_config(fp4_kv=False))
    assert "NVFP4 KV cache" in str(error.value)
    assert "TRTLLM_FP4_MLA_DATA_FREE_SCALES=1" in str(error.value)


# ---------------------------------------------------------------------------- per request


def test_guided_decoding_is_refused():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1.modeling import (  # noqa: E501
        K3DSparkWorker,
    )

    worker = object.__new__(K3DSparkWorker)
    with pytest.raises(ValueError, match="guided decoding"):
        worker.set_guided_decoder(object())


def test_logits_post_processors_are_refused(monkeypatch):
    calls = []
    monkeypatch.setattr(
        DFlashSpecMetadata,
        "populate_sampling_params_for_one_model",
        lambda self, requests: calls.append(len(requests)),
    )
    md = K3UllSpecMetadata(max_num_requests=4, max_draft_len=K, max_total_draft_tokens=K)
    plain = SimpleNamespace(py_request_id=1, py_logits_post_processors=None)
    md.populate_sampling_params_for_one_model([plain])
    assert calls == [1]
    processed = SimpleNamespace(py_request_id=2, py_logits_post_processors=[lambda *args: None])
    with pytest.raises(ValueError, match="logits post-processors"):
        md.populate_sampling_params_for_one_model([plain, processed])
    assert calls == [1]
