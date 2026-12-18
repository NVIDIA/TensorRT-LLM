# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The KV pool hooks loader (pyexecutor/kv_hooks.py): off by default, presets, <module>:<factory>, checks."""

import ast
import importlib.util
import os
import sys
import types

import pytest

pytestmark = pytest.mark.cpu_only

PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "..",
    "tensorrt_llm",
    "_torch",
    "pyexecutor",
    "kv_hooks.py",
)


@pytest.fixture
def kv_hooks(monkeypatch):
    """The module loaded on its own (it imports nothing of tensorrt_llm), with a clean environment."""
    for k in ("TRTLLM_KV_HOOKS", "TRTLLM_ATRIUM"):
        monkeypatch.delenv(k, raising=False)
    spec = importlib.util.spec_from_file_location("kv_hooks_under_test", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _factory_module(monkeypatch, hooks_obj, name="fake_kv_pool"):
    mod = types.ModuleType(name)
    mod.calls = []

    def make(executor):
        mod.calls.append(executor)
        return hooks_obj

    mod.make = make
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_off_by_default(kv_hooks):
    assert kv_hooks.load(object()) is None and kv_hooks.active() is None


def test_module_factory_and_shutdown(kv_hooks, monkeypatch):
    class Hooks(kv_hooks.KvPoolHooks):
        down = 0

        def shutdown(self):
            Hooks.down += 1

    h = Hooks()
    mod = _factory_module(monkeypatch, h)
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "fake_kv_pool:make")
    ex = object()
    assert kv_hooks.load(ex) is h and kv_hooks.active() is h and mod.calls == [ex]
    assert h.filter_schedulable([1, 2], kv_cache_manager=None, context_init_state=0, wait=True) == [
        1,
        2,
    ]
    assert h.take_over(None, None, kv_cache_manager=None) is False
    # a second executor's hooks replace the first's
    h2 = Hooks()
    _factory_module(monkeypatch, h2)
    assert kv_hooks.load(object()) is h2 and Hooks.down == 1
    kv_hooks.shutdown()
    assert kv_hooks.active() is None and Hooks.down == 2


def test_factory_may_decline(kv_hooks, monkeypatch):
    _factory_module(monkeypatch, None)
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "fake_kv_pool:make")
    assert kv_hooks.load(object()) is None and kv_hooks.active() is None


def test_incomplete_hooks_are_refused(kv_hooks, monkeypatch):
    _factory_module(monkeypatch, types.SimpleNamespace(on_enqueue=lambda r: None))
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "fake_kv_pool:make")
    with pytest.raises(TypeError, match="missing"):
        kv_hooks.load(object())


def test_atrium_preset_and_alias(kv_hooks, monkeypatch):
    module = kv_hooks.PRESETS["atrium"].partition(":")[0]
    tr = types.ModuleType(module)
    h = kv_hooks.KvPoolHooks()
    tr.make_hooks = lambda executor: h
    monkeypatch.setitem(sys.modules, module, tr)
    monkeypatch.setenv("TRTLLM_ATRIUM", "1")
    assert kv_hooks.load(object()) is h
    monkeypatch.delenv("TRTLLM_ATRIUM")
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "atrium")
    assert kv_hooks.load(object()) is h
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "nonsense")
    with pytest.raises(ValueError):
        kv_hooks.load(object())


def test_atrium_preset_is_the_vendored_adapter(kv_hooks):
    module, _, factory = kv_hooks.PRESETS["atrium"].partition(":")
    assert module == "tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.adapters.trtllm"
    init = os.path.join(os.path.dirname(PATH), "..", "..", "..", *module.split("."), "__init__.py")
    tree = ast.parse(open(init).read())
    assert factory in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def _engine(hooks, settings=None):
    """An executor whose engine configuration has a kv_hooks_config."""
    cfg = types.SimpleNamespace(hooks=hooks, settings=dict(settings or {}))
    return types.SimpleNamespace(llm_args=types.SimpleNamespace(kv_hooks_config=cfg))


def test_kv_hooks_config_names_the_hooks_and_the_environment_wins(kv_hooks, monkeypatch):
    h = kv_hooks.KvPoolHooks()
    mod = _factory_module(monkeypatch, h)
    ex = _engine("fake_kv_pool:make", {"role": "ctx"})
    assert kv_hooks.load(ex) is h and mod.calls == [ex]
    assert (
        kv_hooks.load(types.SimpleNamespace(llm_args=types.SimpleNamespace(kv_hooks_config=None)))
        is None
    )
    other = _factory_module(monkeypatch, None, name="other_kv_pool")
    monkeypatch.setenv("TRTLLM_KV_HOOKS", "other_kv_pool:make")
    assert kv_hooks.load(ex) is None and other.calls == [
        ex
    ]  # (the environment's implementation, not the config's)


def test_kv_hooks_config_is_an_llm_api_option():
    from tensorrt_llm.llmapi.llm_args import KvHooksConfig, TorchLlmArgs

    assert "kv_hooks_config" in TorchLlmArgs.model_fields
    cfg = KvHooksConfig(
        hooks="atrium",
        settings={"role": "ctx", "stage_gib": "16.5", "chunk_tokens": 16384, "host_unified": True},
    )
    assert cfg.settings == {
        "role": "ctx",
        "stage_gib": "16.5",
        "chunk_tokens": 16384,
        "host_unified": True,
    }
    assert [type(v) for v in cfg.settings.values()] == [
        str,
        str,
        int,
        bool,
    ]  # (as written: '16.5' stays text)
    lists = KvHooksConfig(
        hooks="atrium", settings={"host_numa_reserve_gib": [73, 71]}
    )  # (written as 73,71)
    assert lists.settings == {"host_numa_reserve_gib": [73, 71]}


def test_no_tensorrt_llm_module_reads_an_atrium_variable():
    """The vendored atrium's settings reach its readers through kv_hooks_config, applied when its factory runs: a
    TensorRT-LLM module that read a TRTLLM_ATRIUM_* / ATRIUM_* variable itself (at import or before the hooks load)
    would see the environment without them. Only kv_hooks.py reads TRTLLM_ATRIUM, the switch that selects atrium."""
    root = os.path.normpath(os.path.join(os.path.dirname(PATH), "..", ".."))
    vendored = os.path.join(root, "_torch", "pyexecutor", "kv_cache", "experimental")
    found = []
    for d, _dirs, files in os.walk(root):
        if d.startswith(vendored):
            continue
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(d, f)
            for n in ast.walk(ast.parse(open(p, encoding="utf-8").read())):
                if (
                    isinstance(n, ast.Constant)
                    and isinstance(n.value, str)
                    and (
                        n.value.startswith(("TRTLLM_ATRIUM_", "ATRIUM_"))
                        or n.value == "TRTLLM_ATRIUM"
                    )
                ):
                    found.append((os.path.relpath(p, root), n.value))
    assert found == [(os.path.join("_torch", "pyexecutor", "kv_hooks.py"), "TRTLLM_ATRIUM")], found
