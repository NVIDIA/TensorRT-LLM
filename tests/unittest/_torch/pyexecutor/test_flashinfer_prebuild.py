# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FlashInfer JIT module builds that the model loader runs while a checkpoint loads."""

import ast
import pathlib
import sys
import threading
import types

import pytest
import torch

from tensorrt_llm._torch import flashinfer_utils
from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader

pytestmark = pytest.mark.cpu_only

_FAKE_JIT_MODULE = "fake_flashinfer_jit_for_prebuild_tests"
_NAMES = ("alpha", "beta", "gamma")


class _FakeSpec:
    """A FlashInfer JitSpec stand-in that records its builds."""

    def __init__(self, *, aot=False, compiled=False, error=None, gate=None):
        self.is_aot = aot
        self.is_compiled = compiled
        self._error = error
        self._gate = gate
        self.builds = []

    def build(self, need_lock=False):
        if self._gate is not None:
            assert self._gate.wait(timeout=60), "the test never opened the gate"
        self.builds.append((need_lock, threading.current_thread().name))
        if self._error is not None:
            raise self._error


@pytest.fixture
def specs(monkeypatch):
    """Point the registry at fake module descriptions; the test fills in their specs."""
    by_name = {}
    module = types.ModuleType(_FAKE_JIT_MODULE)
    for name in _NAMES:

        def describe(name=name):
            spec = by_name[name]
            if isinstance(spec, Exception):
                raise spec
            return spec

        setattr(module, f"gen_{name}", describe)
    monkeypatch.setitem(sys.modules, _FAKE_JIT_MODULE, module)
    monkeypatch.setattr(
        flashinfer_utils,
        "PREBUILDABLE_FLASHINFER_MODULES",
        {name: (_FAKE_JIT_MODULE, f"gen_{name}") for name in _NAMES},
    )
    monkeypatch.setattr(flashinfer_utils, "IS_FLASHINFER_AVAILABLE", True)
    monkeypatch.setattr(flashinfer_utils, "_current_cuda_device", lambda: None)
    monkeypatch.delenv("FLASHINFER_DISABLE_JIT", raising=False)
    return by_name


@pytest.fixture
def warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(flashinfer_utils.logger, "warning", messages.append)
    return messages


def test_builds_run_in_the_background_one_thread_per_module(specs):
    gate = threading.Event()
    specs.update(alpha=_FakeSpec(gate=gate), beta=_FakeSpec(gate=gate))
    # A repeated name builds once.
    prebuild = flashinfer_utils.start_flashinfer_module_builds(["alpha", "beta", "alpha"])
    # Both builds are still blocked on the gate, so the start did not wait for them.
    assert prebuild.modules == ("alpha", "beta")
    assert specs["alpha"].builds == [] and specs["beta"].builds == []
    gate.set()
    prebuild.join()
    # Each module builds under FlashInfer's lock, which its first use waits on.
    assert specs["alpha"].builds == [(True, "flashinfer-prebuild-alpha")]
    assert specs["beta"].builds == [(True, "flashinfer-prebuild-beta")]


def test_aot_and_already_built_modules_are_not_built(specs):
    specs.update(alpha=_FakeSpec(aot=True), beta=_FakeSpec(compiled=True), gamma=_FakeSpec())
    prebuild = flashinfer_utils.start_flashinfer_module_builds(_NAMES)
    prebuild.join()
    assert specs["alpha"].builds == [] and specs["beta"].builds == []
    assert specs["gamma"].builds == [(True, "flashinfer-prebuild-gamma")]


@pytest.mark.parametrize("fails_in", ["description", "build"])
def test_a_failed_build_is_left_to_the_first_use(specs, warnings, fails_in):
    error = RuntimeError("nvcc exited with 1")
    specs["alpha"] = error if fails_in == "description" else _FakeSpec(error=error)
    specs["beta"] = _FakeSpec()
    prebuild = flashinfer_utils.start_flashinfer_module_builds(["alpha", "beta"])
    prebuild.join()  # does not raise
    assert specs["beta"].builds == [(True, "flashinfer-prebuild-beta")]
    assert len(warnings) == 1
    assert "alpha" in warnings[0] and "nvcc exited with 1" in warnings[0]


def test_unknown_and_missing_descriptions_are_skipped(specs, warnings, monkeypatch):
    registry = dict(flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES)
    registry["beta"] = (_FAKE_JIT_MODULE, "gen_not_in_this_flashinfer")
    monkeypatch.setattr(flashinfer_utils, "PREBUILDABLE_FLASHINFER_MODULES", registry)
    specs["alpha"] = _FakeSpec()
    prebuild = flashinfer_utils.start_flashinfer_module_builds(["alpha", "beta", "unknown"])
    assert prebuild.modules == ("alpha",)
    prebuild.join()
    assert specs["alpha"].builds
    assert len(warnings) == 2
    assert "gen_not_in_this_flashinfer" in warnings[0]
    assert "'unknown'" in warnings[1]


@pytest.mark.parametrize("case", ["no_names", "no_flashinfer", "jit_disabled", "only_unknown"])
def test_nothing_starts(specs, warnings, monkeypatch, case):
    specs["alpha"] = _FakeSpec()
    names = ["alpha"]
    if case == "no_names":
        names = []
    elif case == "no_flashinfer":
        monkeypatch.setattr(flashinfer_utils, "IS_FLASHINFER_AVAILABLE", False)
    elif case == "jit_disabled":
        monkeypatch.setenv("FLASHINFER_DISABLE_JIT", "1")
    else:
        names = ["unknown"]
    assert flashinfer_utils.start_flashinfer_module_builds(names) is None
    assert specs["alpha"].builds == []


def test_a_build_thread_uses_the_ranks_device(specs, monkeypatch):
    devices = []
    monkeypatch.setattr(flashinfer_utils, "_current_cuda_device", lambda: 3)
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)
    specs["alpha"] = _FakeSpec()
    flashinfer_utils.start_flashinfer_module_builds(["alpha"]).join()
    assert devices == [3]


def test_the_model_loader_joins_its_builds_once(specs):
    specs["alpha"] = _FakeSpec()
    # A loader built without __init__ has nothing to join.
    loader = ModelLoader.__new__(ModelLoader)
    assert not loader.has_flashinfer_prebuild
    loader.join_flashinfer_prebuild()
    loader._flashinfer_prebuild = flashinfer_utils.start_flashinfer_module_builds(["alpha"])
    assert loader.has_flashinfer_prebuild
    loader.join_flashinfer_prebuild()
    assert not loader.has_flashinfer_prebuild
    assert specs["alpha"].builds == [(True, "flashinfer-prebuild-alpha")]


def _listed_modules():
    """Every ``flashinfer_modules_to_prebuild`` class attribute in the model packages."""
    torch_root = pathlib.Path(flashinfer_utils.__file__).parent
    paths = sorted((torch_root / "modeling_v2" / "models").rglob("modeling.py"))
    paths += sorted((torch_root / "models").glob("*.py"))
    listed = {}
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if not isinstance(node, ast.ClassDef):
                continue
            for statement in node.body:
                if (
                    isinstance(statement, ast.Assign)
                    and any(
                        isinstance(target, ast.Name)
                        and target.id == "flashinfer_modules_to_prebuild"
                        for target in statement.targets
                    )
                    and isinstance(statement.value, ast.Tuple)
                ):
                    listed[node.name] = tuple(
                        element.value
                        for element in statement.value.elts
                        if isinstance(element, ast.Constant)
                    )
    return listed


def test_model_classes_list_known_modules():
    listed = _listed_modules()
    assert "ModelingV2MiniMaxM3Nvfp4Sm103Tp4" in listed
    for class_name, names in listed.items():
        assert names, class_name
        unknown = set(names) - set(flashinfer_utils.PREBUILDABLE_FLASHINFER_MODULES)
        assert not unknown, f"{class_name} lists unknown modules {sorted(unknown)}"
