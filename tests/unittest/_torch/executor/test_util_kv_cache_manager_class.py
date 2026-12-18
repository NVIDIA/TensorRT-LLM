# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where the executor asks a model which KV cache manager class to build
(``RuntimeHooks.kv_cache_manager_class``).

``KvCacheCreator._get_model_kv_cache_manager_cls`` runs as written on a partially built creator,
with the class resolution it calls first (``get_kv_cache_manager_cls`` and the V2 fallback rules)
replaced by stubs that return a fixed class, so the test sees only the hook's call site:

* without hooks the resolved class is returned unchanged (the image's behaviour);
* with the hook, it is called exactly once per resolution with the resolved class and the KV
  cache config the creator resolved with (an override included), and its answer is returned when
  it is the resolved class or a subclass of it;
* any other answer (an unrelated class, an instance, None) raises ``TypeError`` naming the model;
* the hook sits after the V2 fallback rules and before the method returns, and both managers the
  creator builds (estimation and serving) are resolved through this method.
"""

import ast
import inspect
import textwrap
import types

import pytest

from tensorrt_llm._torch.pyexecutor import _util
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.runtime_hooks import DEFAULT_RUNTIME_HOOKS, RuntimeHooks

pytestmark = pytest.mark.cpu_only


class _Subclass(KVCacheManagerV2):
    pass


class _Unrelated:
    pass


class _Hook:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, resolved, kv_cache_config):
        self.calls.append((resolved, kv_cache_config))
        return (
            self.answer(resolved)
            if callable(self.answer) and not isinstance(self.answer, type)
            else self.answer
        )


def _creator(monkeypatch, resolved=KVCacheManagerV2):
    seen = []

    def fake_get(model_config, kv_cache_config, is_disagg=False, cache_transceiver_config=None):
        seen.append(("get", kv_cache_config))
        return resolved

    monkeypatch.setattr(_util, "get_kv_cache_manager_cls", fake_get)
    monkeypatch.setattr(_util, "is_hybrid_linear", lambda config: False)
    creator = object.__new__(_util.KvCacheCreator)
    creator._kv_cache_config = types.SimpleNamespace(name="default")
    creator._is_disagg = False
    creator._cache_transceiver_config = None
    creator._speculative_config = None
    monkeypatch.setattr(
        creator,
        "_validate_or_fallback_kv_cache_manager_v2",
        lambda cls, model_config, kv_cache_config: (seen.append(("fallback", cls)), cls)[1],
        raising=False,
    )
    return creator, seen


def _engine(hooks):
    model = types.SimpleNamespace(
        model_config=types.SimpleNamespace(pretrained_config=object()), runtime_hooks=hooks
    )
    return types.SimpleNamespace(model=model)


def test_the_default_hooks_leave_the_class_alone():
    assert DEFAULT_RUNTIME_HOOKS.kv_cache_manager_class is None
    assert RuntimeHooks().kv_cache_manager_class is None


@pytest.mark.parametrize(
    "hooks", [None, RuntimeHooks()], ids=["no-hooks", "hooks-without-the-field"]
)
def test_without_the_hook_the_resolved_class_is_returned(monkeypatch, hooks):
    creator, _ = _creator(monkeypatch)
    assert creator._get_model_kv_cache_manager_cls(_engine(hooks)) is KVCacheManagerV2


@pytest.mark.parametrize("override", [False, True], ids=["creator-config", "override-config"])
def test_the_hook_is_asked_once_with_the_resolved_class_and_config(monkeypatch, override):
    creator, seen = _creator(monkeypatch)
    hook = _Hook(_Subclass)
    config = types.SimpleNamespace(name="override") if override else None
    got = creator._get_model_kv_cache_manager_cls(
        _engine(RuntimeHooks(kv_cache_manager_class=hook)), config
    )
    assert got is _Subclass
    expected = config if override else creator._kv_cache_config
    assert hook.calls == [(KVCacheManagerV2, expected)]
    assert [kind for kind, _ in seen] == ["get", "fallback"]


def test_the_hook_may_keep_the_resolved_class(monkeypatch):
    creator, _ = _creator(monkeypatch)
    hook = _Hook(KVCacheManagerV2)
    assert (
        creator._get_model_kv_cache_manager_cls(_engine(RuntimeHooks(kv_cache_manager_class=hook)))
        is KVCacheManagerV2
    )


@pytest.mark.parametrize(
    "answer", [_Unrelated, None, "KVCacheManagerV2"], ids=["unrelated-class", "none", "a-string"]
)
def test_an_answer_that_is_not_the_resolved_class_or_a_subclass_raises(monkeypatch, answer):
    creator, _ = _creator(monkeypatch)
    hook = _Hook(lambda resolved, a=answer: a)
    with pytest.raises(TypeError, match="kv_cache_manager_class hook"):
        creator._get_model_kv_cache_manager_cls(_engine(RuntimeHooks(kv_cache_manager_class=hook)))


def test_a_subclass_of_the_resolved_class_only(monkeypatch):
    """A V2 subclass is refused when the resolution is not V2 (here the V1 manager)."""
    creator, _ = _creator(monkeypatch, resolved=_util.KVCacheManager)
    hook = _Hook(_Subclass)
    with pytest.raises(TypeError):
        creator._get_model_kv_cache_manager_cls(_engine(RuntimeHooks(kv_cache_manager_class=hook)))


def test_the_call_site_follows_the_fallback_rules_and_serves_every_manager():
    source = textwrap.dedent(
        inspect.getsource(_util.KvCacheCreator._get_model_kv_cache_manager_cls)
    )
    fallback = source.index("_validate_or_fallback_kv_cache_manager_v2(")
    hook = source.index(".kv_cache_manager_class")
    assert fallback < hook < source.rindex("return cls")
    assert source.count("kv_cache_manager_class") == 1 + source.count("kv_cache_manager_class hook")
    tree = ast.parse(textwrap.dedent(inspect.getsource(_util.KvCacheCreator)))
    calls = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        for inner in ast.walk(node)
        if isinstance(inner, ast.Attribute) and inner.attr == "_get_model_kv_cache_manager_cls"
    }
    # __init__ (the creator's own class, used for sizing) and _create_kv_cache_manager (every manager built:
    # the estimation manager and the serving manager) both resolve through the hooked method.
    assert {"__init__", "_create_kv_cache_manager"} <= calls
