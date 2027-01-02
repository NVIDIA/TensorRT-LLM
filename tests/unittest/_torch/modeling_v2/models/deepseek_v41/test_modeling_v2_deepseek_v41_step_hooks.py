# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step-loop hooks of the DeepSeek-V4.1 targets, on CPU: every target declares the built-in model's hooks
(``DeepseekV4ForCausalLM.runtime_hooks``), the speculative set exactly when a speculative config is present; the tep8
and tep16 targets add the latency-bound decode step's host hooks (``decode_host_hooks``). The SM107 dep16 target adds
the steady decode staging (``steady_decode_hooks``), the decode batch at the largest CUDA graph
(``decode_batch_at_graph_cap``) and its other generation-server fields, and the SM107 dep2 target its context-server
fields."""

import dataclasses
import importlib
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2._router_index import NoTarget
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41 import step_hooks as step_hooks_module
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.step_hooks import (
    DECODE_COPY_PLAN,
    SPEC_STEP_HOOKS,
    STEP_HOOKS,
    decode_host_hooks,
    steady_decode_hooks,
    step_hooks,
)
from tensorrt_llm._torch.models import modeling_deepseekv4 as builtin
from tensorrt_llm._torch.models import modeling_deepseekv41 as v41
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, copy_plan_of
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.runner import check_one_copy_path
from tensorrt_llm._torch.pyexecutor.runtime_hooks import runtime_hooks_of

pytestmark = pytest.mark.cpu_only

_PKG = "tensorrt_llm._torch.modeling_v2.models.deepseek_v41"
_TARGETS = {
    "tp4": (
        "flash_mxfp4__sm_120__tp4_moe_tp2_ep2",
        "ModelingV2DeepseekV41FlashMxfp4Sm120Tp4MoeTp2Ep2",
    ),
    "dep2": ("flash_nvfp4__sm_103__dep2", "ModelingV2DeepseekV41FlashNvfp4Sm103Dep2"),
    "sm107_dep2": ("flash_nvfp4__sm_107__dep2", "ModelingV2DeepseekV41FlashNvfp4Sm107Dep2"),
    "cep2": ("flash_nvfp4__sm_103__cep2", "ModelingV2DeepseekV41FlashNvfp4Sm103Cep2"),
    "dep": ("flash_nvfp4__sm_103__dep", "ModelingV2DeepseekV41FlashNvfp4Sm103Dep"),
    "dep16": ("flash_nvfp4__sm_107__dep16", "ModelingV2DeepseekV41FlashNvfp4Sm107Dep16"),
    "tep8": (
        "flash_nvfp4__sm_103__tep8_moe_tp4_ep2",
        "ModelingV2DeepseekV41FlashNvfp4Sm103Tep8MoeTp4Ep2",
    ),
    "tep16": (
        "flash_nvfp4__sm_107__tep16_moe_tp4_ep4",
        "ModelingV2DeepseekV41FlashNvfp4Sm107Tep16MoeTp4Ep4",
    ),
    "default": ("flash_nvfp4__sm_103__default", "ModelingV2DeepseekV41FlashNvfp4Sm103Default"),
}


@pytest.fixture(autouse=True)
def _clear_multistep_env(monkeypatch):
    monkeypatch.delenv("TRTLLM_DSPARK_MULTISTEP_GRAPH", raising=False)


@pytest.fixture(params=[103, 107, 120], ids=lambda sm: f"sm{sm}")
def sm(request, monkeypatch):
    """The GPU the hooks are built for, without one: the SM version and the SM100-family check read at load."""
    monkeypatch.setattr(step_hooks_module, "get_sm_version", lambda: request.param)
    monkeypatch.setattr(step_hooks_module, "is_sm_100f", lambda: 100 <= request.param < 110)
    return request.param


def _expected(name, spec, sm):
    hooks = SPEC_STEP_HOOKS if spec and name not in ("cep2", "tp4") else STEP_HOOKS
    if name in ("tep8", "tep16"):
        hooks = dataclasses.replace(hooks, **decode_host_hooks(object() if spec else None))
        if name == "tep16":
            hooks = dataclasses.replace(hooks, merge_tuned_tactics_across_ranks=True)
    elif name == "dep2":
        hooks = STEP_HOOKS  # main's: the context role without speculation
    elif name == "dep16":
        hooks = dataclasses.replace(
            hooks,
            decode_batch_at_graph_cap=True,
            disagg_gen_join_every=4,
            executor_thread_pin_cores=1,
            iteration_stats_mem_refresh_s=60.0,
            iteration_timing_one_event=True,
            merge_tuned_tactics_across_ranks=True,
            **steady_decode_hooks(object() if spec else None),
            lean_request_loops=True,
            postproc_frozen_heap_gc=True,
            warmup_placement_side_upload=True,
        )
    elif name == "sm107_dep2":
        hooks = dataclasses.replace(
            hooks,
            iteration_timing_one_event=True,
            merge_tuned_tactics_across_ranks=True,
            lean_request_loops=True,
        )
    return hooks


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


def test_hooks_are_the_builtin_models():
    assert STEP_HOOKS == builtin._DEEPSEEK_V4_RUNTIME_HOOKS
    assert SPEC_STEP_HOOKS == builtin._DEEPSEEK_V4_SPEC_RUNTIME_HOOKS
    assert step_hooks(None) is STEP_HOOKS
    assert step_hooks(object()) is SPEC_STEP_HOOKS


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
def test_target_declares_the_builtin_hooks(name, spec, sm, monkeypatch):
    module, cls_name = _TARGETS[name]
    if name == "tp4":
        # The SM120 package loads native ops that single-architecture SM103 builds omit.
        try:
            importlib.import_module(f"{_PKG}.{module}")
        except NoTarget as error:
            pytest.skip(str(error))
    target = importlib.import_module(f"{_PKG}.{module}.modeling")
    cls = getattr(target, cls_name)
    # The property reads `spec_config` and the class's defaults; an unconstructed instance avoids building the model.
    stub = object.__new__(cls)
    stub.spec_config = object() if spec else None
    hooks = stub.runtime_hooks
    assert hooks == _expected(name, spec, sm)
    assert not hooks.native_generation_admission
    assert runtime_hooks_of(SimpleNamespace(runtime_hooks=hooks)) is hooks
    # Per-step copies go through the copy plan only (tep8's and tep16's), never the step-input pack.
    plan = copy_plan_of(cls)
    assert plan == (DECODE_COPY_PLAN if name in ("tep8", "tep16") else CopyPlan())
    assert not (hooks.pack_step_inputs or hooks.skip_unchanged_h2d or hooks.pack_spec_rng_uploads)
    check_one_copy_path(cls, plan, hooks)
