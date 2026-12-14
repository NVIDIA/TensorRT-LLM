# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the model engine's use of the Kimi K3 Helix16 generation target's Helix-step check.

The engine's batched input commit (``TRTLLM_GEN_HOST_BUNDLE=1``) skips every Helix step. With
``TRTLLM_K3_ULL_GEN=1`` the engine reads the target's check once at construction, and
``PyTorchModelEngine._input_commit_for_step`` replaces the "helix" reason, and only that one, with
the check's answer: the engine's checks that follow its Helix one, without the FP4 MLA pool one.
With the switch off the engine's reasons are its own.

The steps run on an engine built without its constructor, as this tree's other engine tests do.
"""

import ast
import inspect
import textwrap
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.attention_backend.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608 import hooks
from tensorrt_llm._torch.pyexecutor import model_engine as model_engine_module
from tensorrt_llm._torch.pyexecutor.model_engine import PyTorchModelEngine

SWITCH = hooks.ULL_GEN_ENV
COMMIT = object()


class _Census:
    def __init__(self):
        self.steps = []

    def begin_step(self, live, skipped=None):
        self.steps.append((live, skipped))


@pytest.fixture
def census(monkeypatch):
    census = _Census()
    monkeypatch.setattr(model_engine_module, "bundle_census", lambda: census)
    return census


def _metadata(flash_mla=False, fp4_pools=True):
    """This tree's attention metadata class (the engine compares the type) without its
    constructor; FP4 MLA pools as the target's metadata has them."""
    md = object.__new__(TrtllmAttentionMetadata)
    md.__dict__["enable_flash_mla"] = flash_mla
    md.__dict__["high_precision_kv_pool"] = torch.empty(1) if fp4_pools else None
    return md


def _step(num_context=0, dummy=False):
    generation = [SimpleNamespace(is_dummy=False), SimpleNamespace(is_dummy=dummy)]
    return SimpleNamespace(
        num_context_requests=num_context,
        num_generation_requests=len(generation),
        generation_requests=generation,
    )


def _engine(helix=True, warmup=False, check=None):
    engine = object.__new__(PyTorchModelEngine)
    engine._input_commit = COMMIT
    engine._is_warmup = warmup  # read by the is_warmup property
    engine.max_beam_width = 1  # use_beam_search; use_mrope reads the model's config (no mrope)
    engine.is_draft_model = False
    engine.enable_attention_dp = False
    engine.lora_model_config = None
    engine.guided_decoder = None
    engine.model = SimpleNamespace(model_config=SimpleNamespace(is_encoder_decoder=False))
    engine.enable_spec_decode = True
    engine.spec_config = SimpleNamespace(
        spec_dec_mode=SimpleNamespace(has_draft_model=lambda: False)
    )
    engine.mapping = SimpleNamespace(cp_config={}, has_cp_helix=lambda: helix)
    if check is not None:
        engine._k3_ull_helix_input_commit = check
    return engine


def _commit_for(engine, step=None, md=None, can_run_graph=True, kv_cache_manager=None):
    return engine._input_commit_for_step(
        step if step is not None else _step(),
        kv_cache_manager if kv_cache_manager is not None else object(),
        md if md is not None else _metadata(),
        can_run_graph,
        frozenset(),
    )


def _target_check():
    return hooks.helix_input_commit(_Declaring(pack_step_inputs=True))


class _Declaring:
    """A model that declares a packed step-input upload (or not)."""

    def __init__(self, pack_step_inputs):
        self._hooks = SimpleNamespace(pack_step_inputs=pack_step_inputs)

    @property
    def runtime_hooks(self):
        return self._hooks


# ---------------------------------------------------------------------------- the step


def test_helix_step_with_switch_off_keeps_the_engines_reason(census):
    assert PyTorchModelEngine._k3_ull_helix_input_commit is None
    assert _commit_for(_engine()) is None
    assert census.steps == [(True, "helix")]


def test_helix_step_with_switch_on_uses_the_commit(census):
    assert _commit_for(_engine(check=_target_check())) is COMMIT
    assert census.steps == [(True, None)]


@pytest.mark.parametrize(
    "case, expected",
    [
        ("dummy_requests", "dummy_requests"),
        ("flash_mla", "flash_mla"),
        ("attn_backend", "attn_backend"),
    ],
)
def test_helix_step_with_switch_on_keeps_the_checks_that_follow(census, case, expected):
    step, md = _step(), _metadata()
    if case == "dummy_requests":
        step = _step(dummy=True)
    elif case == "flash_mla":
        md = _metadata(flash_mla=True)
    else:
        md = SimpleNamespace(enable_flash_mla=False, high_precision_kv_pool=None)
    assert _commit_for(_engine(check=_target_check()), step=step, md=md) is None
    assert census.steps == [(True, expected)]


def test_helix_step_with_switch_on_keeps_the_ugpu_check(census, monkeypatch):
    manager = object()
    monkeypatch.setattr(
        model_engine_module,
        "_ugpu_forkjoin_enabled",
        lambda kv_cache_manager: kv_cache_manager is manager,
    )
    check = _target_check()  # binds the engine's uGPU check now
    assert _commit_for(_engine(check=check), kv_cache_manager=manager) is None
    assert _commit_for(_engine(check=check)) is COMMIT
    assert census.steps == [(True, "ugpu_forkjoin"), (True, None)]


@pytest.mark.parametrize(
    "kwargs, engine_kwargs, expected",
    [
        (dict(can_run_graph=False), {}, "no_graph"),
        (dict(step=_step(num_context=1)), {}, "context"),
        ({}, dict(warmup=True), "warmup"),
        # Without Helix the FP4 MLA pools keep their reason: the check replaces "helix" only.
        ({}, dict(helix=False), "high_precision_kv"),
    ],
    ids=["no_graph", "context", "warmup", "no_helix"],
)
def test_other_reasons_are_the_engines_with_switch_on(census, kwargs, engine_kwargs, expected):
    check = mock.Mock()
    assert _commit_for(_engine(check=check, **engine_kwargs), **kwargs) is None
    check.assert_not_called()
    assert census.steps == [(expected != "warmup", expected)]


def test_check_runs_once_per_helix_step(census):
    check = mock.Mock(return_value=None)
    step, md, manager = _step(), _metadata(), object()
    assert _commit_for(_engine(check=check), step=step, md=md, kv_cache_manager=manager) is COMMIT
    check.assert_called_once_with(step, manager, md)


# ---------------------------------------------------------------------------- the constructor


def _is_switch(test) -> bool:
    return (
        isinstance(test, ast.Call)
        and getattr(test.func, "id", None) == "get_env_flag"
        and isinstance(test.args[0], ast.Constant)
        and test.args[0].value == SWITCH
    )


def _init_switch_block():
    """The switch block of ``PyTorchModelEngine.__init__`` as ``block(self)``."""
    source = textwrap.dedent(inspect.getsource(PyTorchModelEngine.__init__))
    blocks = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If) and _is_switch(node.test)
    ]
    assert len(blocks) == 1, "the constructor reads the switch in exactly one place"
    function = ast.parse("def block(self):\n    pass\n")
    function.body[0].body = blocks
    ast.fix_missing_locations(function)
    namespace = dict(vars(model_engine_module))
    exec(compile(function, model_engine_module.__file__, "exec"), namespace)
    return namespace["block"]


class _RecordingModel:
    """A model whose hooks record every read."""

    def __init__(self):
        self.reads = 0

    @property
    def runtime_hooks(self):
        self.reads += 1
        return mock.Mock(pack_step_inputs=True)


@pytest.mark.parametrize("value", [None, "0"], ids=["unset", "off"])
def test_constructor_with_switch_off_reads_no_check(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    engine = object.__new__(PyTorchModelEngine)
    engine.model = _RecordingModel()

    _init_switch_block()(engine)

    assert engine.model.reads == 0
    assert "_k3_ull_helix_input_commit" not in vars(engine)


def test_constructor_with_switch_on_reads_the_check_once(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    engine = object.__new__(PyTorchModelEngine)
    engine.model = _RecordingModel()

    _init_switch_block()(engine)

    assert callable(vars(engine)["_k3_ull_helix_input_commit"])
    assert callable(vars(engine)["_k3_ull_decode_prologue"])
    assert engine.model.reads == 2  # one field per hook the engine takes


def test_check_of_a_model_without_a_packed_upload_raises():
    with pytest.raises(ValueError, match="declares none"):
        hooks.helix_input_commit(object())
    with pytest.raises(ValueError, match="declares none"):
        hooks.helix_input_commit(_Declaring(pack_step_inputs=False))


def test_target_declares_a_packed_step_input_upload():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling,
    )

    text = object.__new__(modeling.KimiK3Helix16UllForCausalLM)
    torch.nn.Module.__init__(text)
    outer = object.__new__(modeling.ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1)
    torch.nn.Module.__init__(outer)
    outer.llm = text
    assert outer.runtime_hooks.pack_step_inputs is True
    assert callable(hooks.helix_input_commit(outer))
