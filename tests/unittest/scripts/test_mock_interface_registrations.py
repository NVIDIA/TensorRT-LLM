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
"""Exercise the static checker against source files that it never imports."""

import ast
import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent, indent

import pytest

pytestmark = pytest.mark.cpu_only
CHECKER = Path(__file__).resolve().parents[3] / "scripts/check_mock_interfaces.py"


def _checkout(tmp_path: Path, production: str, test: str) -> Path:
    checkout = tmp_path / "checkout"
    tests = checkout / "tests"
    tests.mkdir(parents=True)
    (checkout / "production.py").write_text(dedent(production))
    (tests / "test_fixture.py").write_text(dedent(test))
    return checkout


def _check(tmp_path: Path, production: str, test: str) -> list[dict]:
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(CHECKER.parent))
        from check_mock_interfaces import check

    checkout = _checkout(tmp_path, production, test)
    report = check(checkout, [checkout / "tests/test_fixture.py"])
    assert not report["analysis_errors"], report["analysis_errors"]
    return report["results"]


@pytest.mark.parametrize(
    ("fixture", "status"),
    [("SimpleNamespace(x=1)", 0), ("SimpleNamespace()", 1), ("factory()", 2)],
)
def test_cli_reports_exit_status(tmp_path: Path, fixture: str, status: int) -> None:
    checkout = _checkout(
        tmp_path,
        "class Real:\n    x: int\n",
        f"""
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        verify_instance({fixture}, "production:Real")
        """,
    )
    report_path = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(CHECKER),
            "--root",
            checkout.name,
            "--report",
            str(report_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert report_path.is_file(), result.stdout + result.stderr
    report = json.loads(report_path.read_text())
    assert not report["analysis_errors"], report["analysis_errors"]
    assert result.returncode == report["check_exit_code"] == status, result.stdout + result.stderr


def test_namespace_respects_constructor_scope(tmp_path: Path):
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        def local_fixture():
            verify_instance(SimpleNamespace(x=1), "production:Real", members=("x",))

        def shadowed_constructor(SimpleNamespace):
            verify_instance(SimpleNamespace(x=1), "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["matched", "unverified"]


def test_selected_members_skip_only_unknown_compiled_base_members(tmp_path: Path):
    results = _check(
        tmp_path,
        """
        from tensorrt_llm.bindings import NativeBase

        class Real(NativeBase):
            x = 1
        """,
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        verify_instance(SimpleNamespace(x=1), "production:Real", members=("x", "native_field"))
        verify_instance(SimpleNamespace(), "production:Real", members=("x", "native_field"))
        """,
    )
    assert [result["status"] for result in results] == ["skipped", "mismatched"]
    for result in results:
        assert result["skipped_checks"][0]["member"] == "tensorrt_llm.bindings.NativeBase"
    assert [error["code"] for error in results[1]["diagnostics"]] == ["missing-initialization"]


def test_instance_scope_skips_unknown_fields_of_compiled_bases(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from tensorrt_llm.bindings import NativeBase

        class Real(NativeBase):
            x: int
        """,
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        verify_instance(SimpleNamespace(x=1, native_field=2), "production:Real")
        verify_instance(SimpleNamespace(native_field=2), "production:Real")
        """,
    )
    assert [result["status"] for result in results] == ["skipped", "mismatched"]
    assert [error["code"] for error in results[1]["diagnostics"]] == ["missing-initialization"]
    assert results[0]["skipped_checks"][0]["member"] == "tensorrt_llm.bindings.NativeBase"


def test_instance_requires_fields_initialized_on_every_branch(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            def __init__(self, enabled):
                if enabled:
                    self.optional = 1
                    self.required = 2
                else:
                    self.required = 3

            def fill_cache(self):
                self.cache = {}
        """,
        """
        from production import Real
        from test_common.interface_checks import verify_instance

        fixture = object.__new__(Real)
        verify_instance(fixture, "production:Real")
        fixture.required = 3
        verify_instance(fixture, "production:Real")
        """,
    )
    assert [result["status"] for result in results] == ["mismatched", "matched"]
    assert [(error["code"], error["message"]) for error in results[0]["diagnostics"]] == [
        ("missing-initialization", "required")
    ]


def test_initializer_requires_fields_on_successful_exits(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            backend = None

            def __init__(self, kind):
                if kind == 1:
                    self.backend = 1
                elif kind == 2:
                    self.backend = 2
                else:
                    raise ValueError()
                with monitor.region():
                    self.impl = make_impl()

        class Validated:
            def __init__(self, ok):
                if ok:
                    self.value = 1
                else:
                    assert False, "invalid"
        """,
        """
        from production import Real, Validated
        from test_common.interface_checks import verify_instance

        obj = object.__new__(Real)
        verify_instance(obj, "production:Real")
        obj.backend = 1
        verify_instance(obj, "production:Real")
        obj.impl = None
        verify_instance(obj, "production:Real")
        verify_instance(object.__new__(Validated), "production:Validated")
        """,
    )
    assert [r["status"] for r in results] == ["mismatched", "unverified", "matched", "mismatched"]
    assert {d["message"] for d in results[0]["diagnostics"]} == {"backend", "impl"}
    assert results[1]["diagnostics"][0]["message"] == "impl"
    assert results[3]["diagnostics"][0]["message"] == "value"


def test_initializer_writes_through_a_setter(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from functools import cached_property
        class Base:
            def __init__(self, rank):
                self.rank = rank

        class Mapping(Base):
            @property
            def rank(self): return self._rank
            @rank.setter
            def rank(self, value): self._rank = value

        class Cached(Base):
            @cached_property
            def rank(self): return 0
        """,
        """
        from types import SimpleNamespace
        from production import Mapping, Cached
        from test_common.interface_checks import verify_instance

        obj = object.__new__(Mapping)
        obj._rank = 1
        verify_instance(obj, "production:Mapping")
        verify_instance(obj, "production:Mapping", members_only=True)
        verify_instance(SimpleNamespace(_rank=1), "production:Mapping", members_only=True)
        verify_instance(object.__new__(Cached), "production:Cached")
        """,
    )
    assert [r["status"] for r in results] == ["unverified"] * 2 + ["mismatched"] * 2
    assert [r["diagnostics"][0]["code"] for r in results] == [
        "unverified-initialization",
        "unverified-initialization",
        "missing-initialization",
        "missing-initialization",
    ]
    assert all(r["diagnostics"][0]["message"] == "rank" for r in results)


def test_base_initializer_guarantees_conditional_field(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Base:
            def __init__(self):
                self.data = 1

        class Real(Base):
            def __init__(self, enabled):
                if enabled:
                    self.data = 2
                super().__init__()

        class Deleted(Real):
            def __init__(self):
                super().__init__(True)
                del self.data
        """,
        """
        from production import Base, Real, Deleted
        from test_common.interface_checks import verify_instance

        obj = object.__new__(Real)
        verify_instance(obj, "production:Real")
        obj.data = 3
        verify_instance(obj, "production:Real")
        verify_instance(object.__new__(Deleted), "production:Deleted")

        def patched(monkeypatch):
            monkeypatch.setattr(Base, "__init__", lambda self: None)
            verify_instance(object.__new__(Real), "production:Real")
        """,
    )
    assert [r["status"] for r in results] == ["mismatched", "matched", "unverified", "unverified"]
    assert results[0]["diagnostics"][0]["message"] == "data"


def test_dataclass_uses_the_active_post_init(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from dataclasses import dataclass

        @dataclass
        class Batch:
            value: int

            def __post_init__(self):
                self._kv_lens = self.value

        @dataclass
        class Deleted:
            temporary: int
            def __post_init__(self): del self.temporary
            def reset(self): self.temporary = 1

        @dataclass
        class Base:
            value: int

        class Child(Base):
            def __post_init__(self):
                self.extra = 1

        @dataclass
        class Generator:
            def __post_init__(self):
                self.extra = 1
                yield

        @dataclass
        class Manual:
            def __init__(self):
                pass
            def __post_init__(self):
                self.extra = 1

        @dataclass
        class Conditional:
            value: int
            def __post_init__(self):
                if self.value:
                    return
                del self.value

        @dataclass
        class Unresolved:
            def __post_init__(self):
                setup(self)
        """,
        """
        from production import Batch, Child, Deleted, Generator, Manual, Conditional, Unresolved
        from test_common.interface_checks import verify_instance

        obj = object.__new__(Batch)
        obj.value = 1
        verify_instance(obj, "production:Batch", members_only=True)
        obj._kv_lens = 1
        verify_instance(obj, "production:Batch", members_only=True)
        restored = object.__new__(Deleted)
        restored.temporary = 1
        verify_instance(restored, "production:Deleted", members_only=True)
        child = object.__new__(Child)
        child.value = 1
        verify_instance(child, "production:Child", members_only=True)
        verify_instance(object.__new__(Generator), "production:Generator", members_only=True)
        verify_instance(object.__new__(Manual), "production:Manual", members_only=True)
        verify_instance(object.__new__(Conditional), "production:Conditional", members_only=True)
        verify_instance(object.__new__(Unresolved), "production:Unresolved", members_only=True)

        def replaced(monkeypatch):
            monkeypatch.setattr(Batch, "__post_init__", lambda self: None)
            other = object.__new__(Batch)
            other.value = 1
            verify_instance(other, "production:Batch", members_only=True)
        """,
    )
    assert [r["status"] for r in results] == [
        "mismatched",
        "matched",
        "unverified",
        "matched",
        "matched",
        "matched",
        "unverified",
        "unverified",
        "unverified",
    ]
    assert [d["message"] for d in results[0]["diagnostics"]] == ["_kv_lens"]
    assert [d["code"] for d in results[2]["diagnostics"]] == ["unverified-state"]


@pytest.mark.parametrize(
    "action",
    [
        "super().__post_init__()",
        "self.__dict__['extra'] = 1",
        "alias = self",
        "register(lambda: self.setup())",
        "self.ready",
        "register(self.setup)",
        "self.setup()",
    ],
)
def test_unresolved_post_init_effects(tmp_path: Path, action: str) -> None:
    results = _check(
        tmp_path,
        f"""
        from dataclasses import dataclass
        @dataclass
        class Base:
            def __post_init__(self): self.extra = 1
            def setup(self): self.extra = 2
            @property
            def ready(self): return True
        @dataclass
        class Child(Base):
            def __post_init__(self): {action}
        """,
        """
        from production import Child
        from test_common.interface_checks import verify_instance
        verify_instance(object.__new__(Child), "production:Child", members_only=True)
        """,
    )
    assert results[0]["status"] == "unverified"
    assert "__post_init__" in results[0]["diagnostics"][0]["message"]


def test_post_init_defaults_and_module_replacement(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from dataclasses import dataclass
        @dataclass
        class Config:
            scale: float = 1.0
            def __post_init__(self): self.scale = float(self.scale)

        @dataclass
        class Replaced:
            def __post_init__(self): self.extra = 1
        Replaced.__post_init__ = lambda self: None
        """,
        """
        from types import SimpleNamespace
        from production import Config, Replaced
        from test_common.interface_checks import verify_instance

        obj = object.__new__(Config)
        verify_instance(obj, "production:Config", members_only=True)
        obj.scale = 0.5
        verify_instance(obj, "production:Config", members_only=True)
        verify_instance(SimpleNamespace(__post_init__=None), "production:Config", members_only=True)
        verify_instance(object.__new__(Replaced), "production:Replaced", members_only=True)
        """,
    )
    assert [r["status"] for r in results] == ["unverified", "matched", "mismatched", "unverified"]
    assert [d["message"] for d in results[2]["diagnostics"]] == ["scale"]


def test_initializer_with_early_return_or_deletion_is_unverified(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class EarlyReturn:
            def __init__(self, stop):
                if stop:
                    return
                self.x = 1

        class Deleted:
            def __init__(self):
                self.x = 0
                del self.x
        """,
        """
        from production import EarlyReturn, Deleted
        from test_common.interface_checks import verify_instance

        verify_instance(object.__new__(EarlyReturn), "production:EarlyReturn")
        verify_instance(object.__new__(Deleted), "production:Deleted")
        """,
    )
    assert [result["status"] for result in results] == ["unverified", "unverified"]
    for result in results:
        assert [error["message"] for error in result["diagnostics"]] == [
            "Initializer has early exit or deleted fields"
        ]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("self.x = 0\nif stop:\n    return\nself.y = 1", {"x"}),
        ("self.x = 0\nself.y = 1\ndel self.x", {"y"}),
        ("self.x = 0\ndel self.x\nself.x = 1", {"x"}),
    ],
)
def test_initialized_fields_follow_statement_order(
    monkeypatch: pytest.MonkeyPatch, body: str, expected: set[str]
) -> None:
    monkeypatch.syspath_prepend(str(CHECKER.parent))
    from check_mock_interfaces import initialized_fields

    assert initialized_fields(ast.parse(body).body, "self") == expected


@pytest.mark.parametrize("dataclass_options", ["", "(kw_only=True)"])
def test_instance_requires_dataclass_factories_when_bypassing_init(
    tmp_path: Path, dataclass_options: str
) -> None:
    results = _check(
        tmp_path,
        f"""
        from dataclasses import dataclass, field

        @dataclass{dataclass_options}
        class Batch:
            count: int = 0
            failures: list = field(default_factory=list)

            def count_failures(self):
                return len(self.failures)
        """,
        """
        from production import Batch
        from test_common.interface_checks import verify_instance

        batch = object.__new__(Batch)
        verify_instance(batch, "production:Batch", members_only=True)
        batch.failures = []
        verify_instance(batch, "production:Batch", members_only=True)
        """,
    )
    assert [result["status"] for result in results] == ["mismatched", "matched"]
    assert [
        error["message"]
        for error in results[0]["diagnostics"]
        if error["code"] == "missing-initialization"
    ] == ["failures"]


@pytest.mark.parametrize("options", ["", "(kw_only=True)"])
def test_dataclass_pseudo_fields_are_not_instance_storage(tmp_path: Path, options: str) -> None:
    results = _check(
        tmp_path,
        f"""
        from dataclasses import dataclass, InitVar, KW_ONLY

        @dataclass{options}
        class Batch:
            value: int
            _: KW_ONLY
            seed: InitVar[int]
            label: InitVar[str] = "default"
        """,
        """
        from production import Batch
        from test_common.interface_checks import verify_instance

        first = object.__new__(Batch)
        first.value = 1
        verify_instance(first, "production:Batch", members_only=True)
        first._ = None
        first.seed = 2
        verify_instance(first, "production:Batch", members_only=True)

        second = Batch.__new__(Batch)
        second.value = 1
        verify_instance(second, "production:Batch", members_only=True)
        second.__match_args__ = Batch.__match_args__
        second._ = None
        second.seed = 2
        verify_instance(second, "production:Batch", members_only=True)

        def conditional(flag):
            batch = object.__new__(Batch)
            batch.value = 1
            if flag is True:
                batch.seed = 2
            else:
                batch._ = None
            verify_instance(batch, "production:Batch", members_only=True)
        """,
    )
    assert [result["status"] for result in results] == ["matched", "mismatched"] * 2 + [
        "unverified"
    ]
    for result in results[1:4:2]:
        assert {(e["code"], e["message"]) for e in result["diagnostics"]} == {
            ("extra-member", "_"),
            ("extra-member", "seed"),
        }
    assert [e["code"] for e in results[-1]["diagnostics"]] == ["unverified-extra-member"] * 2


def test_dataclass_pseudo_fields_preserve_bindings_and_writes(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from dataclasses import dataclass, InitVar

        @dataclass
        class Stored:
            seed: InitVar[int]
            def __init__(self, seed):
                self.seed = seed

        @dataclass
        class Shadowed:
            InitVar = list
            seed: InitVar[int]
        """,
        """
        from production import Stored, Shadowed
        from test_common.interface_checks import verify_instance

        batch = object.__new__(Stored)
        verify_instance(batch, "production:Stored", members_only=True)
        batch.seed = 1
        verify_instance(batch, "production:Stored", members_only=True)
        verify_instance(object.__new__(Shadowed), "production:Shadowed", members_only=True)
        """,
    )
    assert [result["status"] for result in results] == ["mismatched", "matched", "unverified"]
    assert results[0]["diagnostics"][0]["message"] == "seed"


def test_dataclass_annotation_rewrite_leaves_storage_unverified(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from dataclasses import dataclass, InitVar, KW_ONLY

        @dataclass
        class Batch:
            value: int
            _: KW_ONLY
            seed: InitVar[int]
            __annotations__["seed"] = int
        """,
        """
        from production import Batch
        from test_common.interface_checks import verify_instance

        batch = object.__new__(Batch)
        batch.value = 1
        verify_instance(batch, "production:Batch", members_only=True)
        batch.seed = 2
        verify_instance(batch, "production:Batch", members_only=True)
        batch._ = None
        verify_instance(batch, "production:Batch", members_only=True)
        """,
    )
    assert [result["status"] for result in results] == ["unverified", "unverified", "mismatched"]
    assert any(
        error["code"] == "extra-member" and error["message"] == "_"
        for error in results[-1]["diagnostics"]
    )


def test_mock_keywords_establish_only_explicit_fields(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            ready: bool
            count: int
            name: str

            def read(self):
                return self.ready, self.count
        """,
        """
        from unittest.mock import Mock
        from test_common.interface_checks import verify_instance

        fixture = Mock(ready=True, name="fixture", return_value=1)
        verify_instance(fixture, "production:Real", members=("ready", "count"))
        fixture.count = 0
        verify_instance(fixture, "production:Real", members=("ready", "count"))
        verify_instance(fixture, "production:Real", members=("name",))
        """,
    )
    assert [result["status"] for result in results] == ["mismatched", "matched", "mismatched"]
    assert [(d["code"], d["message"]) for d in results[2]["diagnostics"]] == [
        ("missing-initialization", "name")
    ]
    assert [
        error["message"]
        for error in results[0]["diagnostics"]
        if error["code"].endswith("initialization")
    ] == ["count"]


def test_selected_mock_fields_require_valid_construction(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    ready: bool\n",
        """
        from unittest.mock import AsyncMock, MagicMock, Mock, NonCallableMagicMock, NonCallableMock
        from test_common.interface_checks import verify_instance

        def fixture(spec):
            verify_instance(Mock(spec_set=["ready"], ready=True), "production:Real", members=("ready",))
            verify_instance(MagicMock(ready=True), "production:Real", members=("ready",))
            verify_instance(AsyncMock(ready=True), "production:Real", members=("ready",))
            verify_instance(NonCallableMock(ready=True), "production:Real", members=("ready",))
            verify_instance(NonCallableMagicMock(ready=True), "production:Real", members=("ready",))
            verify_instance(AsyncMock(), "production:Real", members=("ready",))
            rejected = Mock(spec_set=["other"], ready=True)
            verify_instance(rejected, "production:Real", members=("ready",))
            other = Mock(spec_set=["ready"], ready=True, unexpected=1)
            verify_instance(other, "production:Real", members=("ready",))
            verify_instance(Mock(spec_set=spec, ready=True), "production:Real", members=("ready",))
            verify_instance(Mock(ready=True, __dict__={}), "production:Real", members=("ready",))
            verify_instance(Mock(**{"ready": True}), "production:Real", members=("ready",))

        def shadowed(AsyncMock):
            verify_instance(AsyncMock(ready=True), "production:Real", members=("ready",))
        """,
    )
    assert [result["status"] for result in results] == (
        ["matched"] * 5 + ["mismatched"] + ["unverified"] * 6
    )
    assert results[5]["diagnostics"][0]["code"] == "missing-initialization"
    for result in results[6:9]:
        assert "spec_set" in result["diagnostics"][0]["message"]


def test_instance_accepts_inherited_fields_with_an_unresolved_initializer(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Base:
            def __init__(self):
                self.count = 0

        class Real(Base):
            def __init__(self):
                initialize(self)
        """,
        """
        from production import Real
        from test_common.interface_checks import verify_instance

        fixture = object.__new__(Real)
        fixture.count = 0
        verify_instance(fixture, "production:Real")
        """,
    )
    assert [result["status"] for result in results] == ["unverified"]
    assert [error["code"] for error in results[0]["diagnostics"]] == ["unverified-state"]


def test_signature_reports_unresolved_http_status_defaults(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from http import HTTPStatus

        def emit(status=HTTPStatus.BAD_REQUEST):
            pass
        """,
        """
        from http import HTTPStatus as Status
        from test_common.interface_checks import mock_target

        @mock_target("production:emit")
        def same(status=Status.BAD_REQUEST):
            pass

        @mock_target("production:emit")
        def different(status=Status.NOT_FOUND):
            pass

        def shadow(Status):
            @mock_target("production:emit")
            def replacement(status=Status.BAD_REQUEST):
                pass
        """,
    )
    assert [result["status"] for result in results] == ["unverified"] * 3
    for result in results:
        assert [error["code"] for error in result["diagnostics"]] == ["unverified-signature"]
        assert result["diagnostics"][0]["message"].endswith("unresolved defaults")


def test_selected_members_account_for_custom_lookup(tmp_path: Path):
    results = _check(
        tmp_path,
        """
        class Real:
            x = 1

        class CustomLookup(Real):
            def __getattribute__(self, name):
                raise AttributeError(name)
        """,
        """
        from production import CustomLookup, Real
        from test_common.interface_checks import verify_instance

        verify_instance(object.__new__(Real), "production:Real", members=("x",))
        verify_instance(object.__new__(CustomLookup), "production:CustomLookup", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["matched", "unverified"]


def test_deferred_and_rebound_fixtures_are_unverified(tmp_path: Path):
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        global_fixture = SimpleNamespace(x=1)

        def captured_fixture():
            verify_instance(global_fixture, "production:Real", members=("x",))

        del global_fixture.x

        def rebound_fixture():
            fixture = SimpleNamespace(x=1)
            if (fixture := None) is None:
                pass
            verify_instance(fixture, "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["unverified", "unverified"]


def test_nested_mutations_update_tracked_instance(tmp_path: Path):
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        inner = SimpleNamespace(x=1)
        outer = SimpleNamespace(inner=inner)
        verify_instance(inner, "production:Real", members=("x",))
        del outer.inner.x
        verify_instance(inner, "production:Real", members=("x",))
        outer.inner.x = 1
        verify_instance(inner, "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["matched", "mismatched", "matched"]


def test_checkpoint_uses_reachable_branches(tmp_path: Path):
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        def one_path(skip):
            fixture = SimpleNamespace()
            if skip:
                return
            else:
                fixture.x = 1
            verify_instance(fixture, "production:Real", members=("x",))

        def two_paths(skip):
            fixture = SimpleNamespace()
            if not skip:
                fixture.x = 1
            verify_instance(fixture, "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["matched", "mismatched"]
    assert results[1]["diagnostics"][0]["code"] == "possibly-uninitialized"


def test_method_replacement_requires_compatible_binding(tmp_path: Path):
    results = _check(
        tmp_path,
        """
        class Real:
            def send(self, *, key):
                pass

            def send_many(*args, key):
                pass

            @staticmethod
            def encode(key):
                pass
        """,
        """
        from test_common.interface_checks import mock_target

        @mock_target("production:Real")
        class MissingReceiver:
            def send(*, key):
                pass

            def send_many(*args, key):
                pass

            @staticmethod
            def encode(key):
                pass

        mock_target("production:Real.send")(staticmethod(lambda self, *, key: None))
        mock_target("production:Real.send")(lambda self, *, key: None)
        mock_target("production:Real.encode")(staticmethod(lambda key: None))
        """,
    )
    assert [result["status"] for result in results] == [
        "mismatched",
        "mismatched",
        "matched",
        "matched",
    ]
    for result in results[:2]:
        assert [error["code"] for error in result["diagnostics"]] == ["signature"]


@pytest.mark.parametrize(
    ("setup", "status", "code"),
    [
        ("stub.send = send", "matched", None),
        ("stub.send = send\nif flag is True:\n    unused = 1", "matched", None),
        ("stub.send = send\nif flag:\n    unused = 1", "unverified", "unverified-callable"),
        (
            "stub.send = send\nif flag is True:\n    send.__kwdefaults__ = {}",
            "unverified",
            "unverified-callable",
        ),
        ("stub.send = Mock(side_effect=send)", "matched", None),
        ("stub.send = Mock(side_effect=send, return_value=1)", "matched", None),
        (
            'stub.send = Mock(side_effect=send, name="send")',
            "unverified",
            "unverified-callable",
        ),
        (
            "stub.send = Mock(side_effect=send)\nsend.__kwdefaults__ = {}",
            "unverified",
            "unverified-callable",
        ),
        (
            'stub.send = mock_target("production:Real.send", bound=True)(lambda *, key=1: None)',
            "matched",
            None,
        ),
        (
            'stub.send = mock_target("production:Real.other", bound=True)(lambda: None)',
            "mismatched",
            "signature",
        ),
        (
            'stub.send = Mock(side_effect=mock_target("production:Real.send", bound=True)'
            "(lambda *, key=1: None))",
            "matched",
            None,
        ),
        (
            'stub.send = Mock(side_effect=mock_target("production:Real.other", bound=True)'
            "(lambda: None))",
            "mismatched",
            "signature",
        ),
        (
            'stub.send = Mock(side_effect=mock_target("production:Real.send", bound=True)'
            "(lambda *, key=1: None))\nstub.send.side_effect = factory()",
            "unverified",
            "unverified-callable",
        ),
        (
            "stub.send = send\nsend.__kwdefaults__ = {}",
            "unverified",
            "unverified-callable",
        ),
        (
            "stub.send = send\nif flag:\n    stub.send = factory()",
            "unverified",
            "unverified-callable",
        ),
    ],
)
def test_instance_checks_registered_callable_signature(
    tmp_path: Path, setup: str, status: str, code: str | None
) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            def send(self, *, key=1):
                pass

            def other(self):
                pass
        """,
        dedent(
            """
            from production import Real
            from test_common.interface_checks import mock_target, verify_instance
            from unittest.mock import Mock

            def test_stub(flag, factory):
                @mock_target("production:Real.send", bound=True)
                def send(*, key=1):
                    pass

                stub = object.__new__(Real)
            """
        )
        + indent(setup, " " * 4)
        + '\n    verify_instance(stub, "production:Real")\n',
    )
    result = next(result for result in results if result["kind"] == "instance")
    assert result["status"] == status
    assert [diagnostic["code"] for diagnostic in result["diagnostics"]] == (
        [] if code is None else [code]
    )


def test_dynamic_mock_still_checks_explicit_callbacks(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            def send(self, item): pass

        class Other:
            def send(self): pass
        """,
        """
        from unittest.mock import Mock
        from test_common.interface_checks import mock_target, verify_instance

        @mock_target("production:Other.send", bound=True)
        def send(): pass

        stub = Mock()
        stub.send = send
        verify_instance(stub, "production:Real")
        verify_instance(stub, "production:Other")
        """,
    )
    assert [result["status"] for result in results] == ["matched", "mismatched", "unverified"]
    assert [d["code"] for d in results[1]["diagnostics"]] == ["unverified-state", "signature"]
    assert [d["code"] for d in results[2]["diagnostics"]] == ["unverified-state"]


def test_mock_side_effect_tracks_wrapper_and_callback_separately(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    def read(self, count): pass\n",
        """
        from types import SimpleNamespace
        from unittest.mock import Mock
        from test_common.interface_checks import mock_target, verify_instance

        @mock_target("production:Real.read", bound=True)
        def cb(count): pass

        left = Mock(side_effect=cb)
        right = Mock(side_effect=cb)
        stub = SimpleNamespace(read=right)
        same = left
        alias = SimpleNamespace(read=same)
        left.side_effect = None
        verify_instance(stub, "production:Real")
        verify_instance(alias, "production:Real")
        cb.__defaults__ = (0,)
        verify_instance(stub, "production:Real")

        def rebound(Mock):
            @mock_target("production:Real.read", bound=True)
            def read(count): pass

            stub = SimpleNamespace(read=read)
            Mock(side_effect=read)
            verify_instance(stub, "production:Real")
        """,
    )
    instances = [r for r in results if r["kind"] == "instance"]
    assert [r["status"] for r in instances] == ["matched", "unverified", "unverified", "unverified"]
    for instance in instances[1:]:
        assert instance["diagnostics"][0]["code"] == "unverified-callable"


def test_instance_checks_registered_async_mock_callback(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            async def send(self, *, key=1):
                pass
        """,
        """
        from types import SimpleNamespace
        from unittest.mock import DEFAULT, AsyncMock
        from test_common.interface_checks import mock_target, verify_instance

        @mock_target("production:Real.send", bound=True)
        async def send(*, key=1):
            return DEFAULT

        def test_stub():
            stub = SimpleNamespace(send=AsyncMock(side_effect=send))
            verify_instance(stub, "production:Real")

            @mock_target("production:Real.send", bound=True)
            async def local_send(*, key=1):
                return DEFAULT

            stub.send = AsyncMock(side_effect=local_send)
            verify_instance(stub, "production:Real")
        """,
    )
    assert [result["status"] for result in results] == [
        "matched",
        "unverified",
        "matched",
        "matched",
    ]
    # A function body cannot borrow a module-level callback's tracked state.
    assert [error["code"] for error in results[1]["diagnostics"]] == ["unverified-callable"]


def test_context_manager_call_signatures(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from contextlib import asynccontextmanager, contextmanager, nullcontext

        class Real:
            @contextmanager
            def scope(self, *, limit=None):
                yield

        class Profiler:
            def profile(self): return nullcontext()
            @asynccontextmanager
            async def trace(self): yield
        """,
        """
        from contextlib import asynccontextmanager, contextmanager
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from test_common.interface_checks import mock_target, verify_instance

        @mock_target("production:Real.scope", bound=True)
        def scope(*, limit=None):
            yield

        @mock_target("production:Real.scope", bound=True)
        def wrong_scope(*, limit=None):
            pass

        @mock_target("production:Real.scope", bound=True)
        @contextmanager
        def wrapped(*, limit=None):
            yield

        verify_instance(SimpleNamespace(scope=wrapped), "production:Real")

        @mock_target("production:Profiler.profile", bound=True)
        @contextmanager
        def profile(): yield

        @mock_target("production:Profiler.profile", bound=True)
        @contextmanager
        def wrong_parameters(key): yield

        @mock_target("production:Profiler.trace", bound=True)
        @contextmanager
        def sync_trace(): yield

        @mock_target("production:Real.scope", bound=True)
        async def async_scope(*, limit=None): pass

        @mock_target("production:Profiler.trace", bound=True)
        @asynccontextmanager
        async def trace(): yield

        verify_instance(SimpleNamespace(profile=profile, trace=AsyncMock(side_effect=trace)),
                        "production:Profiler")
        """,
    )
    assert [result["status"] for result in results] == [
        "mismatched",
        "unverified",
        "matched",
        "matched",
        "unverified",
        "mismatched",
        "mismatched",
        "mismatched",
        "matched",
        "unverified",
    ]
    for index in (0, 5, 6, 7):
        assert [d["code"] for d in results[index]["diagnostics"]] == ["signature"]
    for index in (1, 4):
        assert results[index]["diagnostics"][0]["code"] == "unverified-signature"
    assert any(d["code"] == "unverified-callable" for d in results[-1]["diagnostics"])


def test_context_manager_descriptor_order(tmp_path: Path) -> None:
    methods = """
            @staticmethod
            @contextmanager
            def scope(): yield

            @classmethod
            @asynccontextmanager
            async def trace(cls): yield
    """
    results = _check(
        tmp_path,
        f"""
        from contextlib import asynccontextmanager, contextmanager
        class Real:
            {methods}
        """,
        f"""
        from contextlib import asynccontextmanager, contextmanager
        from test_common.interface_checks import mock_target

        @mock_target("production:Real")
        class Mirror:
            {methods}

        @mock_target("production:Real")
        class Reversed:
            @contextmanager
            @staticmethod
            def scope(): yield
            @asynccontextmanager
            @classmethod
            async def trace(cls): yield
        """,
    )
    assert [r["status"] for r in results] == ["matched", "unverified"]
    assert [d["code"] for d in results[1]["diagnostics"]] == ["unverified-signature"] * 2


def test_computed_field_is_a_property(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from pydantic import computed_field
        class Real:
            @computed_field
            def count(self): return 1
        """,
        """
        from test_common.interface_checks import mock_target
        @mock_target("production:Real")
        class Wrong:
            def count(self): return 1
        @mock_target("production:Real")
        class Correct:
            @property
            def count(self): return 1
        """,
    )
    assert [r["status"] for r in results] == ["mismatched", "matched"]
    assert results[0]["diagnostics"][0]["code"] == "member-kind"


def test_ignores_wrapper_decorators_on_methods(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from tracing import trace

        class Real:
            @trace("schedule")
            def schedule(self):
                return 7

        @trace("schedule")
        def schedule():
            pass
        """,
        """
        from test_common.interface_checks import mock_target

        mock_target("production:Real.schedule", bound=True)(lambda: None)
        mock_target("production:Real.schedule", bound=True)(lambda request: None)
        mock_target("production:schedule")(lambda: None)
        """,
    )
    assert [result["status"] for result in results] == ["matched", "mismatched", "unverified"]
    assert [error["code"] for error in results[1]["diagnostics"]] == ["signature"]
    assert [error["code"] for error in results[2]["diagnostics"]] == ["unverified-signature"]


def test_instance_checks_explicitly_bound_method(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        from tracing import trace

        class Real:
            data: int

            @trace("read")
            def read(self, *, count):
                return self.data * count

            def reset(self):
                self.data = 0
        """,
        """
        from production import Real
        from test_common.interface_checks import verify_instance
        from types import MethodType

        stub = object.__new__(Real)
        stub.data = 3
        stub.read = MethodType(Real.read, stub)
        verify_instance(stub, "production:Real")
        stub.read = MethodType(Real.reset, stub)
        verify_instance(stub, "production:Real")
        stub.read = MethodType(Real.read, None)
        verify_instance(stub, "production:Real")
        """,
    )
    assert [result["status"] for result in results] == ["unverified"] * 3
    for result in results:
        assert any(d["code"] == "unverified-callable" for d in result["diagnostics"])


def test_dynamic_method_bindings_are_unverified(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            data: int
            def read(self, count): pass
        class Source:
            def read(self, count): pass
        """,
        """
        from types import MethodType, SimpleNamespace
        from unittest.mock import patch
        from production import Source
        from test_common.interface_checks import verify_instance

        def fixture(monkeypatch):
            stub = SimpleNamespace()
            saved = MethodType(Source.read, stub)
            stub.read = saved
            stub.data = 3
            verify_instance(stub, "production:Real")
            monkeypatch.setattr(Source, "read", lambda self: 0)
            verify_instance(stub, "production:Real")
            stub.read = MethodType(Source.read, stub)
            verify_instance(stub, "production:Real")
            saved(1)
            verify_instance(stub, "production:Real", members=("data",))

        def alias_patch(monkeypatch):
            alias = Source
            monkeypatch.setattr(alias, "read", lambda self: 0)
            stub = SimpleNamespace(data=3)
            stub.read = MethodType(Source.read, stub)
            verify_instance(stub, "production:Real")

        def string_patch(monkeypatch):
            monkeypatch.setattr("production.Source.read", lambda self: 0)
            stub = SimpleNamespace(data=3)
            stub.read = MethodType(Source.read, stub)
            verify_instance(stub, "production:Real")

        @patch.object(Source, "read", new=lambda self: 0)
        def decorator_patch():
            stub = SimpleNamespace(data=3)
            stub.read = MethodType(Source.read, stub)
            verify_instance(stub, "production:Real")
        """,
    )
    assert [r["status"] for r in results] == ["unverified"] * 7
    assert any(d["code"] == "unverified-callable" for d in results[-1]["diagnostics"])


def test_saved_method_after_branch_keeps_receiver_uncertain(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            ready: bool
            def read(self, count): del self.ready
        """,
        """
        from types import MethodType
        from production import Real
        from test_common.interface_checks import verify_instance

        def fixture(flag):
            real = object.__new__(Real)
            real.ready = True
            saved = MethodType(Real.read, real)
            if flag:
                unused = 1
            saved(1)
            verify_instance(real, "production:Real", members=("ready",))
        """,
    )
    assert results[0]["status"] == "unverified"


def test_cached_methods_keep_receiver_bindings_independent(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    def send(self, item): pass\n",
        """
        from test_common.interface_checks import mock_target

        @mock_target("production:Real.send", bound=True)
        def send(item): pass

        @mock_target("production:Real.send")
        def unbound(self, item): pass

        @mock_target("production:Real.send", bound=True)
        def again(item): pass
        """,
    )
    assert [result["status"] for result in results] == ["matched"] * 3


def test_bound_receiver_keyword_collision(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            def send(self, **kwargs): pass

        class Source:
            def send(context, **kwargs): pass
            def positional(context, /, **kwargs): pass
            def conditional(self, **kwargs): pass
            if flag:
                def conditional(context, **kwargs): pass
        """,
        """
        from types import MethodType, SimpleNamespace
        from production import Real, Source
        from test_common.interface_checks import mock_target, verify_instance

        @mock_target("production:Real")
        class Collision:
            def send(context, **kwargs): pass

        @mock_target("production:Real")
        class Positional:
            def send(context, /, **kwargs): pass

        stub = SimpleNamespace()
        stub.send = MethodType(Source.send, stub)
        verify_instance(stub, "production:Real")
        stub.send = MethodType(Source.positional, stub)
        verify_instance(stub, "production:Real")
        stub.send = MethodType(Real.send, stub)
        verify_instance(stub, "production:Real")
        stub.send = MethodType(Source.conditional, stub)
        verify_instance(stub, "production:Real")
        """,
    )
    assert [r["status"] for r in results] == ["mismatched", "matched"] + ["unverified"] * 4
    assert results[0]["diagnostics"][0]["code"] == "signature"
    assert "context" in results[0]["diagnostics"][0]["message"]


def test_implicit_protocol_requires_a_class_method(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Real:
            def __len__(self): return 1

        class Display:
            def __repr__(self): return "display"
            def __str__(self): return "display"
            def __eq__(self, other): return True
            def __ne__(self, other): return False
            def __dir__(self): return []
        """,
        """
        from types import SimpleNamespace
        from unittest.mock import Mock
        from production import Real
        from test_common.interface_checks import mock_target, verify_instance

        @mock_target("production:Real.__len__", bound=True)
        def size(): return 1

        stub = SimpleNamespace(__len__=size)
        verify_instance(stub, "production:Real")
        verify_instance(stub, "production:Real", members_only=True)
        real = object.__new__(Real)
        real.__len__ = size
        verify_instance(real, "production:Real")

        def conditional(flag):
            other = object.__new__(Real)
            if flag is True:
                other.__len__ = None
            verify_instance(other, "production:Real")

        verify_instance(SimpleNamespace(), "production:Display")
        verify_instance(SimpleNamespace(), "production:Display", members=("__repr__",))

        @mock_target("production:Display.__repr__", bound=True)
        def display(): return "fixture"
        verify_instance(SimpleNamespace(__repr__=display), "production:Display")

        @mock_target("production:Real.__len__")
        def length(self): return 1
        mock = Mock()
        mock.__len__ = length
        verify_instance(mock, "production:Real")
        mock.__len__ = Mock(side_effect=size)
        verify_instance(mock, "production:Real")
        """,
    )
    assert [result["status"] for result in results] == [
        "matched",
        "mismatched",
        "matched",
        "matched",
        "unverified",
        "matched",
        "matched",
        "matched",
        "matched",
        "matched",
        "unverified",
        "unverified",
    ]
    assert results[1]["diagnostics"][0]["code"] == "missing-special-method"
    assert results[4]["diagnostics"][0]["code"] == "unverified-callable"
    assert {d["code"] for d in results[-2]["diagnostics"]} == {
        "unverified-state",
        "unverified-callable",
    }
    assert all(d["code"] != "signature" for d in results[-1]["diagnostics"])


@pytest.mark.parametrize(("binding", "receiver"), [("staticmethod", ""), ("classmethod", "cls, ")])
def test_replacements_preserve_descriptor_binding(
    tmp_path: Path, binding: str, receiver: str
) -> None:
    results = _check(
        tmp_path,
        f"""
        from tracing import trace

        class Factory:
            @{binding}
            @trace("make")
            def make({receiver}key):
                pass
        """,
        f"""
        from test_common.interface_checks import mock_target

        @mock_target("production:Factory.make")
        def plain(key):
            pass

        @mock_target("production:Factory.make")
        @{binding}
        def wrapped({receiver}key):
            pass

        mock_target("production:Factory.make")(lambda key: None)
        mock_target("production:Factory.make")({binding}(lambda {receiver}key: None))
        """,
    )
    assert [result["status"] for result in results] == [
        "mismatched",
        "matched",
        "mismatched",
        "matched",
    ]


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("def clear():\n    del fixture.x\nclear()", id="closure"),
        pytest.param('clear = lambda: delattr(fixture, "x")\nclear()', id="lambda"),
        pytest.param(
            'def invoke(callback):\n    callback()\ninvoke(lambda: delattr(fixture, "x"))',
            id="inline-callback",
        ),
        pytest.param(
            "alias = fixture\ndef clear(value=alias):\n    del value.x\nalias = None\nclear()",
            id="function-default",
        ),
        pytest.param(
            'alias = fixture\nclear = lambda value=alias: delattr(value, "x")\n'
            "alias = None\nclear()",
            id="lambda-default",
        ),
        pytest.param(
            "alias = fixture\ndef clear():\n    nonlocal alias\n    del alias.x\n"
            "    alias = None\nclear()",
            id="nonlocal-alias",
        ),
        pytest.param(
            "def clear():\n    def inner():\n        del fixture.x\n    inner()\nclear()",
            id="nested-closure",
        ),
        pytest.param(
            "alias = None\ndef clear():\n    del alias.x\n"
            "callbacks = [clear]\nalias = fixture\ncallbacks[0]()",
            id="container-callback",
        ),
        pytest.param("holder = [fixture]\ndel holder[0].x", id="container"),
        pytest.param(
            "alias = fixture if flag else other\ndel alias.x", id="conditional-expression"
        ),
        pytest.param(
            "if flag:\n    alias = fixture\nelse:\n    alias = other\ndel alias.x", id="branch"
        ),
        pytest.param("class Clear:\n    del fixture.x", id="class-body"),
        pytest.param(
            "def clear(value):\n    del value.x\n"
            "holder = SimpleNamespace(inner=fixture)\nclear(holder.inner)",
            id="nested-argument",
        ),
        pytest.param(
            "def clear_inner(value):\n    del value.inner.x\n"
            "holder = SimpleNamespace(inner=fixture)\nclear_inner(holder)",
            id="reachable-field",
        ),
        pytest.param(
            "holder = SimpleNamespace()\nalias = [holder]\nholder.inner = fixture\n"
            "def clear_inner(value):\n    del value.inner.x\nclear_inner(alias[0])",
            id="reachable-through-container",
        ),
        pytest.param(
            'holder = SimpleNamespace(inner=fixture)\nalias = getattr(holder, "inner")\ndel alias.x',
            id="getattr-alias",
        ),
        pytest.param(
            'holder = SimpleNamespace(inner=fixture)\nalias = vars(holder)["inner"]\ndel alias.x',
            id="vars-alias",
        ),
        pytest.param(
            "holder = SimpleNamespace(items=[fixture])\nalias = holder.items[0]\ndel alias.x",
            id="nested-container",
        ),
        pytest.param("if flag and (alias := fixture):\n    del alias.x", id="short-circuit-walrus"),
        pytest.param(
            "items = [(alias := item) for item in (fixture,)]\ndel alias.x",
            id="comprehension-walrus",
        ),
        pytest.param(
            "def drop():\n    del fixture.x\n"
            "def decorate(fn):\n    drop()\n    return fn\n"
            "@decorate\ndef decorated():\n    pass",
            id="decorator-calls-closure",
        ),
        pytest.param(
            "def invoke(fn):\n    fn()\n    return fn\n@invoke\ndef drop():\n    del fixture.x",
            id="decorator-calls-decorated-function",
        ),
        pytest.param(
            "def drop():\n    del fixture.x\nhooks = SimpleNamespace(drop=drop)\nhooks.drop()",
            id="namespace-calls-closure",
        ),
        pytest.param(
            "hooks = SimpleNamespace()\n"
            "def drop():\n    del fixture.x\n"
            "if flag:\n    hooks.drop = drop\n"
            "drop = None\nif flag:\n    hooks.drop()",
            id="conditional-callback",
        ),
        pytest.param(
            "left, right = SimpleNamespace(), SimpleNamespace()\n"
            "hooks = left if flag else right\n"
            "def drop():\n    del fixture.x\n"
            "hooks.drop = drop\ndrop = None\nhooks.drop()",
            id="uncertain-callback-owner",
        ),
        pytest.param(
            "class Hooks:\n    def __setattr__(self, name, value): value()\n"
            "hooks = Hooks()\n"
            "setattr(hooks, 'drop', lambda: delattr(fixture, 'x'))",
            id="callback-setter",
        ),
        pytest.param(
            "hooks = SimpleNamespace(drop=(saved := lambda: delattr(fixture, 'x')))\n"
            "saved = None\nhooks.drop()",
            id="walrus-callback",
        ),
        pytest.param(
            "from unittest.mock import Mock\n"
            "class Actions:\n    def __iter__(self):\n        del fixture.x\n        return iter(())\n"
            "Mock(side_effect=Actions())",
            id="side-effect-iterator",
        ),
        pytest.param(
            "from unittest.mock import Mock\n"
            "class Actions:\n    @property\n    def callback(self):\n        del fixture.x\n"
            "actions = Actions()\nMock(side_effect=actions.callback)",
            id="side-effect-property",
        ),
    ],
)
def test_indirect_mutation_invalidates_instance_evidence(tmp_path: Path, mutation: str) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        "from types import SimpleNamespace\n"
        "from test_common.interface_checks import verify_instance\n\n"
        "def test_fixture(flag):\n"
        "    fixture = SimpleNamespace(x=1)\n"
        "    other = SimpleNamespace(x=1)\n"
        '    verify_instance(fixture, "production:Real", members=("x",))\n'
        + indent(mutation, "    ")
        + '\n    verify_instance(fixture, "production:Real", members=("x",))\n',
    )
    before, after = results
    assert before["status"] == "matched"
    assert after["status"] == "unverified"


def test_marked_lambda_evaluates_defaults_before_checkpoint(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    ready: bool\ndef consume(arg=None): pass\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import mock_target, verify_instance

        stub = SimpleNamespace(ready=True)
        mock_target("production:consume")(lambda arg=None: delattr(stub, "ready"))
        verify_instance(stub, "production:Real")
        mock_target("production:consume")(lambda arg=delattr(stub, "ready"): None)
        verify_instance(stub, "production:Real")

        other = SimpleNamespace(ready=True)
        def use(cb=mock_target("production:consume")(lambda *, arg=delattr(other, "ready"): None)):
            pass
        verify_instance(other, "production:Real")

        saved = SimpleNamespace(ready=True)
        cb = mock_target("production:consume")(lambda arg=unknown(): delattr(saved, "ready"))
        verify_instance(saved, "production:Real")
        cb()
        verify_instance(saved, "production:Real")
        """,
    )
    assert [r["status"] for r in results if r["kind"] == "instance"] == [
        "matched",
        "unverified",
        "unverified",
        "matched",
        "unverified",
    ]


def test_side_effect_hooks_run_when_the_mock_is_built(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    ready: bool\n",
        """
        from types import SimpleNamespace
        from unittest.mock import Mock
        from test_common.interface_checks import verify_instance

        stub = SimpleNamespace(ready=True)
        class Actions:
            @property
            def callback(self):
                del stub.ready

        actions = Actions()
        verify_instance(stub, "production:Real")
        Mock(side_effect=actions.callback)
        verify_instance(stub, "production:Real")
        """,
    )
    assert [r["status"] for r in results] == ["matched", "unverified"]


def test_callback_default_preserves_the_original_binding(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        fixture = SimpleNamespace(x=1)
        callbacks = [lambda value=fixture: delattr(value, "x")]
        verify_instance(fixture, "production:Real", members=("x",))
        fixture = SimpleNamespace(x=1)
        callbacks[0]()
        verify_instance(fixture, "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["matched", "matched"]


def test_descriptor_preserves_captured_instance_evidence(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        def test_fixture():
            fixture = SimpleNamespace(x=1)

            @staticmethod
            def drop():
                del fixture.x

            verify_instance(fixture, "production:Real", members=("x",))
            drop()
            verify_instance(fixture, "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["matched", "unverified"]


@pytest.mark.parametrize("flag", [False, True])
def test_short_circuit_setattr_marks_conditional_member_unverified(
    tmp_path: Path, flag: bool
) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    limit = 1\n",
        f"""
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        flag = {flag!r}
        always = SimpleNamespace()
        if setattr(always, "limit", 1) or flag:
            pass
        verify_instance(always, "production:Real", members=("limit",))

        state = SimpleNamespace()
        if flag and setattr(state, "limit", 1):
            pass
        verify_instance(state, "production:Real", members=("limit",))
        """,
    )
    assert [result["status"] for result in results] == ["matched", "unverified"]


def test_namespace_reads_preserve_instance_evidence(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        def test_fixture():
            fixture = SimpleNamespace(x=1)
            holder = SimpleNamespace(inner=fixture, items=[fixture])
            alias = getattr(holder, "inner")
            alias = vars(holder)["inner"]
            alias = holder.items[0]
            verify_instance(fixture, "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["matched"]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="except* requires Python 3.11")
def test_exception_group_checkpoints_are_unverified(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        def test_fixture():
            fixture = SimpleNamespace(x=1)
            try:
                del fixture.x
                verify_instance(fixture, "production:Real", members=("x",))
            except* ValueError:
                pass
            verify_instance(fixture, "production:Real", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == ["unverified", "unverified"]


def test_class_allocator_must_be_resolved(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        """
        class Plain:
            x = 1

            def __init__(self):
                initialize(self)

        class Custom:
            x = 1

            def __new__(cls):
                return object()

        class Conditional:
            x = 1

            if True:
                def __new__(cls):
                    return object()

        class Inherited(Conditional):
            pass

        def custom_allocator(cls):
            cls.__new__ = staticmethod(lambda cls: object())
            return cls

        @custom_allocator
        class Decorated:
            x = 1
        """,
        """
        from production import Conditional, Custom, Decorated, Inherited, Plain
        from test_common.interface_checks import verify_instance

        verify_instance(Plain.__new__(Plain), "production:Plain", members=("x",))
        verify_instance(Custom.__new__(Custom), "production:Custom", members=("x",))
        verify_instance(Conditional.__new__(Conditional), "production:Conditional", members=("x",))
        verify_instance(Inherited.__new__(Inherited), "production:Inherited", members=("x",))
        verify_instance(Decorated.__new__(Decorated), "production:Decorated", members=("x",))
        verify_instance(object.__new__(Conditional), "production:Conditional", members=("x",))
        """,
    )
    assert [result["status"] for result in results] == [
        "matched",
        "unverified",
        "unverified",
        "unverified",
        "unverified",
        "matched",
    ]


@pytest.mark.parametrize("in_test", [False, True], ids=["production", "test"])
@pytest.mark.parametrize(
    "assignment",
    [
        pytest.param("Base.__new__ = staticmethod(lambda cls: object())", id="attribute"),
        pytest.param('setattr(Base, "__new__", staticmethod(lambda cls: object()))', id="setattr"),
        pytest.param(
            "alias = Base\nalias.__new__ = staticmethod(lambda cls: object())",
            id="alias",
        ),
    ],
)
def test_allocator_rebound_after_class_definition(
    tmp_path: Path, in_test: bool, assignment: str
) -> None:
    production = "class Base:\n    x = 1\n\nclass Real(Base):\n    pass\n"
    test = "from production import Base, Real\nfrom test_common.interface_checks import verify_instance\n"
    if in_test:
        test += assignment + "\n"
    else:
        production += assignment + "\n"
    test += (
        'verify_instance(Real.__new__(Real), "production:Real", members=("x",))\n'
        'verify_instance(object.__new__(Real), "production:Real", members=("x",))\n'
    )
    results = _check(tmp_path, production, test)
    assert [result["status"] for result in results] == ["unverified", "matched"]


def test_inline_checkpoint_follows_call_argument_order(tmp_path: Path) -> None:
    results = _check(
        tmp_path,
        "class Real:\n    x = 1\n",
        """
        from types import SimpleNamespace
        from test_common.interface_checks import verify_instance

        def clear(value):
            del value.x

        def consume(*args):
            pass

        def check_after_mutation():
            fixture = SimpleNamespace(x=1)
            consume(clear(fixture), verify_instance(fixture, "production:Real", members=("x",)))

        def check_before_mutation():
            fixture = SimpleNamespace(x=1)
            consume(verify_instance(fixture, "production:Real", members=("x",)), clear(fixture))
        """,
    )
    assert [result["status"] for result in results] == ["unverified", "matched"]


@pytest.mark.parametrize("assignment", ["send = None", "send, other = None, None"])
def test_class_assignment_respects_binding_order(tmp_path: Path, assignment: str) -> None:
    results = _check(
        tmp_path,
        f"""
        class Real:
            other = None
            {assignment}

            def send(self, key):
                pass
        """,
        f"""
        from test_common.interface_checks import mock_target

        @mock_target("production:Real")
        class Broken:
            other = None

            def send(self, key):
                pass

            {assignment}

        @mock_target("production:Real")
        class Working:
            other = None
            {assignment}

            def send(self, key):
                pass

        @mock_target("production:Real")
        class MissingMethod:
            other = None
            send = None
        """,
    )
    assert [result["status"] for result in results] == ["mismatched", "matched", "mismatched"]
    assert [issue["code"] for issue in results[0]["diagnostics"]] == ["member-kind"]
    assert [issue["code"] for issue in results[2]["diagnostics"]] == ["member-kind"]


@pytest.mark.parametrize(
    ("body", "status", "diagnostics"),
    [
        ("pass", "matched", []),
        ("def __init__(self, endpoint=1, **kwargs):\n    pass", "mismatched", ["missing-member"]),
        (
            "def __init__(self, endpoint=1, **kwargs):\n    super().__init__(endpoint, **kwargs)",
            "matched",
            [],
        ),
        (
            "def __init__(self, endpoint=1, **kwargs):\n    super().__init__(endpoint, endpoint)",
            "unverified",
            ["unverified-interface"],
        ),
        (
            "def __init__(self, endpoint=1, **kwargs):\n    initialize(self, endpoint)",
            "unverified",
            ["unverified-interface"],
        ),
    ],
)
def test_initializer_members_follow_active_initializer(
    tmp_path: Path, body: str, status: str, diagnostics: list[str]
):
    results = _check(
        tmp_path,
        """
        class Base:
            def __init__(self, endpoint=1, **kwargs):
                self.endpoint = endpoint

        class Real(Base):
            pass
        """,
        "from production import Base\n"
        "from test_common.interface_checks import mock_target\n\n"
        '@mock_target("production:Real")\n'
        "class Fake(Base):\n" + indent(body, "    "),
    )
    (result,) = results
    assert result["status"] == status
    assert [error["code"] for error in result["diagnostics"]] == diagnostics
