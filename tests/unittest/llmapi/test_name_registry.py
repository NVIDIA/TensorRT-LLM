# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for shared registration, import order and isolation."""

from unittest.mock import Mock

import pytest

from tensorrt_llm.llmapi import _name_registry
from tensorrt_llm.llmapi._name_registry import NameRegistry

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def registry() -> NameRegistry[int]:
    return NameRegistry("parser", builtin_package="builtin", builtin_modules=())


def test_duplicate_builtin_is_atomic(registry: NameRegistry[int]) -> None:
    registry.register("x", 1, origin="builtin.A", model_types=("m",))
    with pytest.raises(ValueError, match="builtin.A.*builtin.B"):
        registry.register("x", 2, origin="builtin.B")
    assert registry.get("x") == 1
    assert registry.resolve("m", "") == "x"
    with pytest.raises(ValueError, match="model type 'm'.*builtin.A.*builtin.B"):
        registry.register("y", 2, origin="builtin.B", model_types=("n", "m"))
    assert registry.names() == ["x"]
    assert registry.model_types() == ["m"]
    assert registry.get("x") == 1
    assert registry.resolve("m", "") == "x"


def test_stacked_decorators(registry: NameRegistry[int]) -> None:
    resolver = Mock(return_value="y")
    registry.register("x", 1, origin="builtin.A", model_types=("b", "c"), resolver=resolver)
    registry.register("y", 2, origin="builtin.B")
    registry.register("x", 1, origin="builtin.A", model_types=("a",))
    assert registry.names() == ["x", "y"]
    assert registry.model_types() == ["a", "b", "c"]
    assert registry.is_builtin("x")
    assert registry.resolve("unknown", "") is None
    assert not registry.has_resolver("a")
    assert registry.resolve("a", "path") == "x"
    resolver.assert_not_called()
    assert registry.has_resolver("c")
    assert registry.resolve("b", "path") == "y"
    resolver.assert_called_once_with("path")


@pytest.mark.parametrize("external_first", [False, True])
def test_external_precedence(
    registry: NameRegistry[int], monkeypatch: pytest.MonkeyPatch, external_first: bool
) -> None:
    warning = Mock()
    monkeypatch.setattr(_name_registry.logger, "warning", warning)
    entries = [(1, "builtin.A"), (2, "outside.B")]
    for number, origin in entries[::-1] if external_first else entries:
        registry.register("x", number, origin=origin, model_types=("m",))
    assert registry.get("x") == 2
    assert "outside.B" in str(warning.call_args)
    with registry.isolated({"extra": 3}):
        registry.register("y", 4, origin="outside.C", model_types=("m",))
        registry.register("x", 5, origin="outside.D")
        assert registry.resolve("m", "") == "y"
        assert registry.get("x") == 5
        assert "outside.D" in str(warning.call_args)
    assert registry.resolve("m", "") == "x"
    assert registry.table == {"x": 2}


def test_failed_load_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = NameRegistry[int](
        "parser", builtin_package="builtin", builtin_modules=("one", "two")
    )
    imports = []

    def load(module: str) -> None:
        imports.append(module)
        if len(imports) == 2:
            raise ImportError("test")
        registry.names()  # A lookup during an import must not recurse.

    monkeypatch.setattr(_name_registry, "import_module", load)
    with pytest.raises(ImportError, match="test"):
        registry.get("x")
    registry.load_builtins()
    registry.load_builtins()
    assert imports == ["one", "two", "one", "two"]


def test_preloaded_nested_class_keeps_module_order(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = NameRegistry[int](
        "parser", builtin_package="builtin", builtin_modules=("builtin.first", "builtin.second")
    )
    registry.register("second", 2, origin="builtin.second.Outer.Inner")

    def load(module: str) -> None:
        if module == "builtin.first":
            registry.register("first", 1, origin="builtin.first.Outer.Inner")

    monkeypatch.setattr(_name_registry, "import_module", load)
    assert registry.names() == ["first", "second"]
