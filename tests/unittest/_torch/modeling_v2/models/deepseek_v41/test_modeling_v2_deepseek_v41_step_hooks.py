# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-loop hooks of the DeepSeek-V4.1 targets, on CPU: every target declares the built-in model's hooks
(``DeepseekV41ForCausalLM.runtime_hooks``), the speculative set exactly when a speculative config is present."""

import dataclasses
import importlib
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import (
    SPEC_STEP_HOOKS,
    STEP_HOOKS,
    step_hooks,
)
from tensorrt_llm._torch.models import modeling_deepseekv4 as builtin
from tensorrt_llm._torch.models import modeling_deepseekv41 as v41
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of

pytestmark = pytest.mark.cpu_only

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
_TARGETS = {
    "tp4": (
        "flash_mxfp4__sm_120__tp4_moe_tp2_ep2",
        "ModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2",
    ),
    "dep2": ("flash_nvfp4__sm_103__dep2", "ModelingV2DeepseekV41FlashNvfp4Sm103Dep2"),
    "cep2": ("flash_nvfp4__sm_103__cep2", "ModelingV2DeepseekV41FlashNvfp4Sm103Cep2"),
    "dep": ("flash_nvfp4__sm_103__dep", "ModelingV2DeepseekV41FlashNvfp4Sm103Dep"),
    "tep8": (
        "flash_nvfp4__sm_103__tep8_moe_tp4_ep2",
        "ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2",
    ),
    "default": ("flash_nvfp4__sm_103__default", "ModelingV2DeepseekV41FlashNvfp4Sm103Default"),
}


@pytest.fixture(autouse=True)
def _clear_multistep_env(monkeypatch):
    monkeypatch.delenv("TRTLLM_DSPARK_MULTISTEP_GRAPH", raising=False)


def test_multistep_requires_opted_in_embedded_dspark(monkeypatch):
    module = importlib.import_module(f"{_PKG}.step_hooks")
    monkeypatch.setattr(module, "get_sm_version", lambda: 103)
    config = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(is_dspark=lambda: True),
        draft_is_embedded_in_target=True,
    )
    assert step_hooks(config).multistep_decode_graph is False
    monkeypatch.setenv("TRTLLM_DSPARK_MULTISTEP_GRAPH", "True")
    assert step_hooks(config).multistep_decode_graph
    config.draft_is_embedded_in_target = False
    assert step_hooks(config).multistep_decode_graph is False
    config.draft_is_embedded_in_target = True
    monkeypatch.setattr(module, "get_sm_version", lambda: 100)
    assert step_hooks(config).multistep_decode_graph is False
    monkeypatch.setenv("TRTLLM_DSPARK_MULTISTEP_GRAPH", "invalid")
    with pytest.raises(ValueError, match="TRTLLM_DSPARK_MULTISTEP_GRAPH"):
        step_hooks(config)


@pytest.mark.parametrize("blackwell", [False, True])
def test_hooks_are_the_builtin_models(monkeypatch: pytest.MonkeyPatch, blackwell: bool):
    module = importlib.import_module(f"{_PKG}.step_hooks")
    monkeypatch.setattr(module, "is_blackwell_datacenter", lambda: blackwell)
    monkeypatch.setattr(v41, "is_blackwell_datacenter", lambda: blackwell)
    assert STEP_HOOKS == dataclasses.replace(
        builtin._DEEPSEEK_V4_RUNTIME_HOOKS, merge_tuned_tactics_across_ranks=True
    )
    assert SPEC_STEP_HOOKS == dataclasses.replace(
        builtin._DEEPSEEK_V4_SPEC_RUNTIME_HOOKS, merge_tuned_tactics_across_ranks=True
    )
    for spec_config in (None, object()):
        model = object.__new__(v41.DeepseekV41ForCausalLM)
        model.spec_config = spec_config
        assert step_hooks(spec_config) == runtime_hooks_of(model)


@pytest.mark.parametrize("spec", [False, True])
def test_builtin_native_generation_admission_defaults_off(
    monkeypatch: pytest.MonkeyPatch, spec: bool
) -> None:
    monkeypatch.setattr(v41, "is_blackwell_datacenter", lambda: True)
    model = object.__new__(v41.DeepseekV41ForCausalLM)
    model.spec_config = object() if spec else None
    assert not runtime_hooks_of(model).native_generation_admission


@pytest.mark.parametrize("name", sorted(_TARGETS))
@pytest.mark.parametrize("spec", [False, True])
@pytest.mark.parametrize("blackwell", [False, True])
def test_target_declares_the_builtin_hooks(
    monkeypatch: pytest.MonkeyPatch, name: str, spec: bool, blackwell: bool
):
    step_hooks_mod = importlib.import_module(f"{_PKG}.step_hooks")
    monkeypatch.setattr(step_hooks_mod, "is_blackwell_datacenter", lambda: blackwell)
    monkeypatch.setattr(v41, "is_blackwell_datacenter", lambda: blackwell)
    module, cls_name = _TARGETS[name]
    if name == "tp4":
        # The SM120 package loads native ops that single-architecture SM103 builds omit.
        try:
            importlib.import_module(f"{_PKG}.{module}")
        except NoTarget as error:
            pytest.skip(str(error))
    cls = getattr(importlib.import_module(f"{_PKG}.{module}.modeling"), cls_name)
    # The property reads only `spec_config`; a bare stand-in avoids building the model.
    stub = SimpleNamespace(spec_config=object() if spec else None)
    hooks = cls.runtime_hooks.fget(stub)
    builtin_model = object.__new__(v41.DeepseekV41ForCausalLM)
    builtin_model.spec_config = stub.spec_config if name not in ("dep2", "cep2", "tp4") else None
    assert hooks == runtime_hooks_of(builtin_model)
    assert hooks.merge_tuned_tactics_across_ranks is True
    assert hooks.steady_decode_prepare is blackwell
    assert not hooks.native_generation_admission
    assert runtime_hooks_of(SimpleNamespace(runtime_hooks=hooks)) is hooks
