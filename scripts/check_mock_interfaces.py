#!/usr/bin/env python3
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
"""Statically compare registered test doubles with current production source.

Compare member declarations, callable signatures, and instance initialization
without importing or executing registered code. Unsupported cases remain incomplete.
"""

from __future__ import annotations

import argparse
import ast
import copy
import inspect
import json
import os
import re
import sys
import sysconfig
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

BINDINGS_MODULE = "tensorrt_llm.bindings"
MARKERS = "test_common.interface_checks"
UNKNOWN = "?"
DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
UNSUPPORTED_BLOCKS = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    getattr(ast, "TryStar", ast.Try),
    ast.With,
    ast.AsyncWith,
    ast.Match,
)
TARGET = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
MOCK_CONSTRUCTORS = {
    f"unittest.mock.{name}"
    for name in ("Mock", "MagicMock", "AsyncMock", "NonCallableMock", "NonCallableMagicMock")
}
MOCK_WITH_CALLBACK = {"unittest.mock.Mock", "unittest.mock.MagicMock", "unittest.mock.AsyncMock"}
# A spec_set limits attributes of the double, but Mock keeps its own controls writable.
MOCK_WRITABLE_FIELDS = {
    "return_value",
    "side_effect",
    "called",
    "call_count",
    "call_args",
    "call_args_list",
    "mock_calls",
    "await_count",
    "await_args",
    "await_args_list",
}
CONTEXT_MANAGERS = {"contextlib.contextmanager", "contextlib.asynccontextmanager"}
# Bound SimpleNamespace methods accept only positional arguments.
NAMESPACE_METHODS = {
    "__repr__": (),
    "__str__": (),
    "__eq__": ("value",),
    "__ne__": ("value",),
    "__dir__": (),
}
MOCK_INSTANCE_METHODS = {"__call__", "__length_hint__", "__bytes__", "__await__"}
# Python looks these operations up on the type, bypassing instance attributes.
IMPLICIT_METHODS = frozenset(
    """
    __len__ __length_hint__ __iter__ __next__ __reversed__ __contains__ __getitem__
    __setitem__ __delitem__ __missing__ __call__ __enter__ __exit__ __await__
    __aiter__ __anext__ __aenter__ __aexit__ __bool__ __hash__ __str__ __repr__
    __bytes__ __format__ __dir__ __fspath__ __index__ __int__ __float__ __complex__ __round__ __trunc__
    __floor__ __ceil__ __eq__ __ne__ __lt__ __le__ __gt__ __ge__ __neg__ __pos__
    __abs__ __invert__ __divmod__ __rdivmod__ __get__ __set__ __delete__
    """.split()
) | {
    f"__{prefix}{op}__"
    for op in "add sub mul matmul truediv floordiv mod pow lshift rshift and xor or".split()
    for prefix in ("", "r", "i")
}
MOCK_OPTIONS = {
    "spec",
    "spec_set",
    "return_value",
    "side_effect",
    "wraps",
    "name",
    "parent",
    "unsafe",
    "_spec_state",
    "_new_name",
    "_new_parent",
    "_spec_as_instance",
    "_eat_self",
}


class Incomplete(ValueError):
    """Available source cannot establish the complete interface."""


def statements(node: ast.AST) -> Iterator[ast.AST]:
    """Visit a lexical scope without borrowing declarations from nested scopes."""
    yield node
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, DEFINITIONS + (ast.Lambda,)):
            yield from statements(child)


def eager_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Visit operands before calls, evaluating defaults when a lambda is created."""
    if isinstance(node, ast.Lambda):
        yield from eager_nodes(node.args)
        return
    if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Constant):
        yield from eager_nodes(node.body if node.test.value else node.orelse)
        return
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, DEFINITIONS):
            yield from eager_nodes(child)
    yield node


def loaded_names(node: ast.AST) -> set[str]:
    return {
        item.id
        for item in statements(node)
        if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
    }


def assignment_leaves(
    target: ast.AST, value: ast.AST | None
) -> Iterator[tuple[ast.AST, ast.AST | None]]:
    """Associate unpacked targets with literal values when their shape is known."""
    if isinstance(target, ast.Starred):
        yield from assignment_leaves(target.value, value)
    elif isinstance(target, (ast.Tuple, ast.List)):
        values: list[ast.AST | None] = [None] * len(target.elts)
        if isinstance(value, (ast.Tuple, ast.List)) and not any(
            isinstance(item, ast.Starred) for item in value.elts
        ):
            stars = [i for i, item in enumerate(target.elts) if isinstance(item, ast.Starred)]
            if not stars and len(target.elts) == len(value.elts):
                values = list(value.elts)
            elif len(stars) == 1 and len(value.elts) >= len(target.elts) - 1:
                index = stars[0]
                tail = len(target.elts) - index - 1
                stop = len(value.elts) - tail
                values = [
                    *value.elts[:index],
                    ast.List(elts=value.elts[index:stop], ctx=ast.Load()),
                    *value.elts[stop:],
                ]
        for child, supplied in zip(target.elts, values):
            yield from assignment_leaves(child, supplied)
    else:
        yield target, value


def directly_initialized_fields(statement: ast.stmt, receiver: str) -> set[str]:
    """Find direct writes to the instance, including unpacking assignments."""
    if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or statement.value is None:
        return set()
    targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
    return {
        leaf.attr
        for target in targets
        for leaf, _ in assignment_leaves(target, statement.value)
        if isinstance(leaf, ast.Attribute)
        and isinstance(leaf.value, ast.Name)
        and leaf.value.id == receiver
    }


def initialized_fields(
    body: list[ast.stmt],
    receiver: str,
    *,
    initial: Iterable[str] = (),
    base_calls: dict[ast.Call, set[str]] | None = None,
    uncertain: set[str] | None = None,
) -> set[str]:
    """Intersect writes on successful exits, keeping early returns separate from fallthrough."""
    exits: list[set[str]] = []

    def walk(block: list[ast.stmt], fields: set[str]) -> set[str] | None:
        for stmt in block:
            if isinstance(stmt, DEFINITIONS):
                continue
            if isinstance(stmt, ast.Raise) or (
                isinstance(stmt, ast.Assert)
                and isinstance(stmt.test, ast.Constant)
                and not stmt.test.value
            ):
                return None
            if isinstance(stmt, ast.Return):
                exits.append(fields)
                return None
            if isinstance(stmt, ast.If):
                arms = [stmt.body, stmt.orelse]
                if isinstance(stmt.test, ast.Constant):
                    arms = [stmt.body if stmt.test.value else stmt.orelse]
                paths = [walk(arm, fields.copy()) for arm in arms]
                continuing = [path for path in paths if path is not None]
                if not continuing:
                    return None
                fields = set.intersection(*continuing)
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and base_calls:
                fields.update(base_calls.get(stmt.value, ()))
            if isinstance(stmt, UNSUPPORTED_BLOCKS) and uncertain is not None:
                # A loop may not run, and a context manager may suppress a failure
                # or change state at exit. Don't certify a missing field as optional.
                for child in statements(stmt):
                    if isinstance(child, ast.stmt):
                        uncertain.update(directly_initialized_fields(child, receiver) - fields)
            fields.difference_update(
                node.attr
                for node in statements(stmt)
                if isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Del)
                and isinstance(node.value, ast.Name)
                and node.value.id == receiver
            )
            fields.update(directly_initialized_fields(stmt, receiver))
        return fields

    final = walk(body, set(initial))
    if final is not None:
        exits.append(final)
    return set.intersection(*exits) if exits else set()


@dataclass
class Source:
    path: Path
    module: str
    tree: ast.Module
    imports: dict[str, str] = field(default_factory=dict)
    star_imports: list[str] = field(default_factory=list)
    scope_bindings: dict[ast.AST, dict[str, set[ast.AST]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def qualified(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return self.imports.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return self.qualified(node.value) + "." + node.attr
        return UNKNOWN

    def import_module(self, node: ast.ImportFrom) -> str:
        module = node.module or ""
        if not node.level:
            return module
        parts = self.module.split(".")
        if not self.path.name.startswith("__init__."):
            parts.pop()
        parts = parts[: len(parts) - node.level + 1]
        if module:
            parts.append(module)
        return ".".join(parts)

    @cached_property
    def replaced_methods(self) -> set[str]:
        """Class attributes rewritten by module-level setup in the defining source."""
        replaced = set()
        for node in statements(self.tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
                replaced.add(self.qualified(node))
            elif (
                isinstance(node, ast.Call)
                and self.qualified(node.func).removeprefix("builtins.") in {"setattr", "delattr"}
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                replaced.add(f"{self.qualified(node.args[0])}.{node.args[1].value}")
        return replaced

    @cached_property
    def allocator_writes(self) -> set[ast.expr]:
        """Find receivers whose allocator is changed outside a class declaration."""
        pending = []
        for node in ast.walk(self.tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "__new__"
                and isinstance(node.ctx, (ast.Store, ast.Del))
            ):
                pending.append(node.value)
            elif (
                isinstance(node, ast.Call)
                and self.qualified(node.func).removeprefix("builtins.") in {"setattr", "delattr"}
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "__new__"
            ):
                pending.append(node.args[0])
        if not pending:
            return set()
        aliases: dict[str, list[ast.expr]] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for leaf, value in assignment_leaves(target, node.value):
                        if isinstance(leaf, ast.Name) and isinstance(
                            value, (ast.Name, ast.Attribute)
                        ):
                            aliases.setdefault(leaf.id, []).append(value)
        owners: set[ast.expr] = set()
        while pending:
            owner = pending.pop()
            if owner in owners:
                continue
            owners.add(owner)
            if isinstance(owner, ast.Name):
                pending.extend(aliases.get(owner.id, ()))
        return owners

    def bindings(self, scope: ast.AST) -> dict[str, set[ast.AST]]:
        """Collect lexical bindings that can shadow module imports and builtins."""
        if scope not in self.scope_bindings:
            bindings: dict[str, set[ast.AST]] = {}
            comprehension_targets: set[ast.AST] = set()
            for node in statements(scope):
                if isinstance(node, ast.comprehension):
                    comprehension_targets.update(
                        target for target, _ in assignment_leaves(node.target, None)
                    )
                elif (
                    isinstance(node, ast.Name)
                    and isinstance(node.ctx, (ast.Store, ast.Del))
                    and node not in comprehension_targets
                ):
                    bindings.setdefault(node.id, set()).add(node)
                elif isinstance(node, ast.arg):
                    bindings.setdefault(node.arg, set()).add(node)
                elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
                    if node.name is not None:
                        bindings.setdefault(node.name, set()).add(node)
                elif isinstance(node, ast.MatchMapping) and node.rest is not None:
                    bindings.setdefault(node.rest, set()).add(node)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    if node not in self.tree.body:
                        for alias in node.names:
                            name = alias.asname or alias.name.split(".")[0]
                            bindings.setdefault(name, set()).add(node)
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, DEFINITIONS):
                        bindings.setdefault(child.name, set()).add(child)
            self.scope_bindings[scope] = bindings
        return self.scope_bindings[scope]


@dataclass
class Definition:
    source: Source
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef

    def __deepcopy__(self, memo: dict) -> Definition:
        # Source trees are immutable; branch state copies only the tracked values.
        return self


@dataclass
class Member:
    kind: str
    signature_issue: str | None = None
    signatures: list[dict] = field(default_factory=list)
    # Defaults accessible through the class do not require per-instance assignment.
    default: bool = False
    conditional: bool = False
    line: int = 1
    origin: tuple[str, int] | None = None
    receiver_keyword: str | None = None


@dataclass
class Shape:
    members: dict[str, Member] = field(default_factory=dict)
    unknown: list[str] = field(default_factory=list)
    skipped_bases: list[str] = field(default_factory=list)
    initializer_fields: dict[str, Member] = field(default_factory=dict)
    inherited_fields: dict[str, Member] = field(default_factory=dict)
    initializer_unknown: list[str] = field(default_factory=list)
    uncertain_fields: set[str] = field(default_factory=set)
    calls_post_init: bool = False
    allocator_unknown: bool = False


@dataclass
class Value:
    state: State | None = None
    kind: str = UNKNOWN
    # Allocation sites survive branch copies and identify possible aliases.
    origins: frozenset[int] = frozenset()
    captures: frozenset[str] = frozenset()
    imported_name: str | None = None
    mock_site: int | None = None


@dataclass
class State:
    fields: dict[str, Value] = field(default_factory=dict)
    spec_set: frozenset[str] | None = None
    possible: set[str] = field(default_factory=set)
    conditional_refs: Value | None = None
    unknown: list[str] = field(default_factory=list)
    definition: Definition | None = None
    callable_member: Member | None = None


def reachable_values(
    roots: Iterable[Value],
    env: dict[str, Value] | None = None,
    aliases: dict[int, list[Value]] | None = None,
) -> Iterator[Value]:
    """Follow tracked fields, captured names, and possible aliases."""
    pending = list(roots)
    seen: set[int] = set()
    seen_origins: set[int] = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        yield value
        if value.state is not None:
            pending.extend(value.state.fields.values())
            if value.state.conditional_refs is not None:
                pending.append(value.state.conditional_refs)
        if env is not None:
            pending.extend(env[name] for name in value.captures if name in env)
        if aliases is not None:
            for origin in value.origins - seen_origins:
                pending.extend(aliases.get(origin, ()))
            seen_origins.update(value.origins)


def _same_callback(left: Value, right: Value) -> bool:
    """Identify an unchanged callback across independent copies of a branch state."""
    return bool(
        left.origins
        and left.origins == right.origins
        and left.kind == right.kind
        and left.captures == right.captures
        and left.state is not None
        and right.state is not None
        and left.state.callable_member is not None
        and left.state.callable_member == right.state.callable_member
        and left.state.unknown == right.state.unknown
    )


DYNAMIC_MOCK_MEMBERS = "Dynamic mock/module members cannot establish exact equality"


class Sources:
    def __init__(self, roots: list[Path]) -> None:
        self.roots = list(dict.fromkeys(path.resolve() for path in roots))
        self.library_roots = list(
            dict.fromkeys(
                Path(path).resolve()
                for key, path in sysconfig.get_paths().items()
                if key in {"stdlib", "platstdlib", "purelib", "platlib"}
            )
        )
        self.cache: dict[Path, Source] = {}
        self.modules: dict[str, Source] = {}
        self.mros: dict[tuple[Path, int], list[Definition]] = {}
        self.shapes: dict[tuple[Path, int, bool, bool], Shape] = {}
        self.class_callables: dict[tuple[ast.ClassDef, bool], dict[str, Member]] = {}
        self.binding_bases: dict[str, Definition] = {}
        # These roots contribute no checked members, but still constrain C3 order.
        tree = ast.parse("class object: pass\nclass ABC: pass\nclass Generic: pass\n")
        source = Source(Path("<mock-interface-roots>"), "", tree)
        self.empty_bases = {
            name: Definition(source, node)
            for name, node in zip(("object", "abc.ABC", "typing.Generic"), tree.body)
            if isinstance(node, ast.ClassDef)
        }
        object_base, abc_base, generic_base = self.empty_bases.values()
        self.mros[(source.path, object_base.node.lineno)] = [object_base]
        self.mros[(source.path, abc_base.node.lineno)] = [abc_base, object_base]
        self.mros[(source.path, generic_base.node.lineno)] = [generic_base, object_base]

    def read(self, path: Path, module: str) -> Source:
        path = path.resolve()
        if path in self.cache:
            return self.cache[path]
        source = Source(path, module, ast.parse(path.read_text(), filename=str(path)))
        for node in statements(source.tree):
            entries = {}
            if isinstance(node, ast.Import):
                entries = {
                    alias.asname or alias.name.split(".")[0]: alias.name
                    if alias.asname
                    else alias.name.split(".")[0]
                    for alias in node.names
                }
            elif isinstance(node, ast.ImportFrom):
                prefix = source.import_module(node)
                if any(alias.name == "*" for alias in node.names):
                    if node not in source.tree.body:
                        source.star_imports.append(UNKNOWN)
                    else:
                        source.star_imports.append(prefix)
                entries = {
                    alias.asname or alias.name: f"{prefix}.{alias.name}"
                    for alias in node.names
                    if alias.name != "*"
                }
            for name, target in entries.items():
                if name in source.imports and source.imports[name] != target:
                    source.imports[name] = UNKNOWN
                else:
                    source.imports[name] = target
        self.cache[path] = source
        return source

    def module(self, name: str) -> Source:
        if name in self.modules:
            return self.modules[name]
        for root in [*self.roots, *self.library_roots]:
            for suffix in (".pyi", ".py", "/__init__.pyi", "/__init__.py"):
                path = root / (name.replace(".", "/") + suffix)
                if path.is_file():
                    self.modules[name] = self.read(path, name)
                    return self.modules[name]
        raise Incomplete(f"Cannot locate source/stub for {name}")

    def definition(self, target: str, seen: frozenset[str] = frozenset()) -> Definition:
        if target in seen:
            raise Incomplete(f"Cyclic definition: {target}")
        module, _, name = target.partition(":")
        source = self.module(module)
        body = source.tree.body
        found = None
        for component in name.split("."):
            found = next(
                (n for n in body if isinstance(n, DEFINITIONS) and n.name == component), None
            )
            if found is None:
                root, _, tail = name.partition(".")
                if root in source.imports:
                    return self.dotted(
                        source.imports[root] + ("." + tail if tail else ""), seen | {target}
                    )
                candidates = []
                for wildcard in source.star_imports:
                    exported = self.module(wildcard)
                    if root in self.literal_exports(exported):
                        candidates.append(wildcard + ":" + name)
                if len(set(candidates)) == 1:
                    return self.definition(candidates[0], seen | {target})
                if candidates:
                    raise Incomplete(f"Ambiguous wildcard exports for {target}")
                raise Incomplete(
                    f"Cannot resolve {target}; runtime/conditional definitions are not assumed"
                )
            body = found.body
        if found is None:
            raise Incomplete(f"Empty definition: {target}")
        return Definition(source, found)

    @staticmethod
    def literal_exports(source: Source) -> set[str]:
        """Resolve only an unconditional literal __all__; never execute export builders."""
        shadowed = set(source.imports)
        shadowed.update(
            node.id
            for node in statements(source.tree)
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
        )
        shadowed.update(node.name for node in source.tree.body if isinstance(node, DEFINITIONS))

        def read_only(node: ast.AST) -> bool:
            if isinstance(node, ast.Name):
                return node.id == "__all__" and isinstance(node.ctx, ast.Load)
            if isinstance(node, ast.Constant):
                return True
            if isinstance(node, (ast.List, ast.Tuple)):
                return all(read_only(element) for element in node.elts)
            if isinstance(node, ast.Compare):
                return (
                    all(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops)
                    and read_only(node.left)
                    and all(read_only(value) for value in node.comparators)
                )
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"sorted", "len"} - shadowed
                and len(node.args) == 1
                and not node.keywords
                and read_only(node.args[0])
            )

        # Validation guards can read __all__ without changing its literal contents.
        guards = {
            id(child)
            for node in statements(source.tree)
            if isinstance(node, (ast.If, ast.Assert)) and read_only(node.test)
            for child in ast.walk(node.test)
        }
        assignments = []
        for node in statements(source.tree):
            if isinstance(node, ast.Name) and node.id == "__all__" and id(node) not in guards:
                assignments.append(node)
        declaration = next(
            (
                node
                for node in source.tree.body
                if isinstance(node, (ast.Assign, ast.AnnAssign))
                and any(
                    isinstance(target, ast.Name) and target.id == "__all__"
                    for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
                )
            ),
            None,
        )
        if len(assignments) != 1 or declaration is None:
            raise Incomplete(f"Non-literal wildcard exports in {source.module}")
        try:
            names = ast.literal_eval(declaration.value)
        except (ValueError, TypeError, SyntaxError) as error:
            raise Incomplete(f"Non-literal wildcard exports in {source.module}") from error
        if not isinstance(names, (list, tuple)) or any(not isinstance(name, str) for name in names):
            raise Incomplete(f"Non-literal wildcard exports in {source.module}")
        return set(names)

    def dotted(self, name: str, seen: frozenset[str] = frozenset()) -> Definition:
        parts = name.split(".")
        for index in range(len(parts) - 1, 0, -1):
            module = ".".join(parts[:index])
            try:
                self.module(module)
            except Incomplete:
                continue
            return self.definition(module + ":" + ".".join(parts[index:]), seen)
        raise Incomplete(f"Cannot resolve definition {name}")

    def reference(self, source: Source, node: ast.AST) -> Definition:
        name = source.qualified(node)
        if "." in name:
            return self.dotted(name)
        return self.definition(source.module + ":" + name)

    def _class_callables(
        self, source: Source, owner: ast.ClassDef, *, keep_receiver: bool = False
    ) -> dict[str, Member]:
        key = (owner, keep_receiver)
        if key not in self.class_callables:
            self.class_callables[key] = callable_members(
                owner.body, source, True, keep_receiver=keep_receiver
            )
        return self.class_callables[key]

    def callable(self, definition: Definition, *, bound: bool = False) -> Member:
        """Read a function or a method as accessed through its class or instance."""
        source, node = definition.source, definition.node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raise Incomplete("Expected a function or method")
        owner = next(
            (
                item
                for item in source.tree.body
                if isinstance(item, ast.ClassDef) and node in item.body
            ),
            None,
        )
        if owner is None:
            if bound or node not in source.tree.body:
                raise Incomplete("Bound replacement requires a statically resolved instance method")
            return callable_members(source.tree.body, source, False)[node.name]
        member = self._class_callables(source, owner).get(node.name)
        if member is None:
            raise Incomplete(f"Class-body assignment replaces {node.name}")
        if member.kind != "callable":
            raise Incomplete("Property replacements require an owning-class registration")
        binding = member.signatures[0]["binding"]
        if bound and binding != "method":
            raise Incomplete("bound=True requires an instance method")
        if bound and f"{owner.name}.{node.name}" in source.replaced_methods:
            raise Incomplete("Bound method was replaced in its defining module")
        if binding == "method" and not bound:
            member = self._class_callables(source, owner, keep_receiver=True)[node.name]
        # Keep the cached class signature intact for other registrations.
        member = copy.deepcopy(member)
        for sig in member.signatures:
            if sig["binding"] == "method":
                # An ordinary function installed on a class binds as an
                # instance method. Static and class methods need descriptors.
                sig["binding"] = "function"
        return member

    def class_mro(
        self, definition: Definition, seen: frozenset[tuple[Path, int]] = frozenset()
    ) -> list[Definition]:
        """Resolve C3 precedence from source without importing or constructing classes."""
        node, source = definition.node, definition.source
        if not isinstance(node, ast.ClassDef):
            raise Incomplete("Expected a class")
        key = (source.path, node.lineno)
        if key in seen:
            raise Incomplete("Cyclic inheritance")
        if key in self.mros:
            return self.mros[key]
        bases = []
        for base in node.bases:
            origin = base.value if isinstance(base, ast.Subscript) else base
            name = source.qualified(origin).removeprefix("builtins.")
            if name.startswith(BINDINGS_MODULE + "."):
                if name not in self.binding_bases:
                    module, _, class_name = name.rpartition(".")
                    tree = ast.parse(f"class {class_name}: pass")
                    opaque = Definition(Source(Path(f"<{name}>"), module, tree), tree.body[0])
                    self.binding_bases[name] = opaque
                    self.mros[(opaque.source.path, opaque.node.lineno)] = [
                        opaque,
                        self.empty_bases["object"],
                    ]
                bases.append(self.binding_bases[name])
                continue
            resolved = (
                self.empty_bases[name]
                if name in self.empty_bases
                else self.reference(source, origin)
            )
            if isinstance(base, ast.Subscript) and name != "typing.Generic":
                origin_mro = self.class_mro(resolved, seen | {key})
                if self.empty_bases["typing.Generic"] not in origin_mro or any(
                    not isinstance(ancestor.node, ast.ClassDef)
                    or ancestor.node.keywords
                    or any(
                        isinstance(member, DEFINITIONS) and member.name == "__class_getitem__"
                        for member in ancestor.node.body
                    )
                    for ancestor in origin_mro
                ):
                    raise Incomplete("Parameterized base has a custom or unresolved runtime origin")
            bases.append(resolved)
        if not bases:
            bases = [self.empty_bases["object"]]

        def identity(item: Definition) -> tuple[Path, int]:
            return item.source.path, item.node.lineno

        if len({identity(base) for base in bases}) != len(bases):
            raise Incomplete("Duplicate base class")
        sequences = [list(self.class_mro(base, seen | {key})) for base in bases] + [bases[:]]
        result = [definition]
        while any(sequences):
            sequences = [sequence for sequence in sequences if sequence]
            candidate = next(
                (
                    sequence[0]
                    for sequence in sequences
                    if not any(
                        identity(sequence[0]) == identity(tail)
                        for other in sequences
                        for tail in other[1:]
                    )
                ),
                None,
            )
            if candidate is None:
                raise Incomplete("Inconsistent C3 inheritance order")
            result.append(candidate)
            for sequence in sequences:
                if identity(sequence[0]) == identity(candidate):
                    sequence.pop(0)
        self.mros[key] = result
        return result


def default_value(node: ast.AST | None) -> str:
    if node is None:
        return "required"
    try:
        value = ast.literal_eval(node)
        return repr(value)
    except (ValueError, TypeError, SyntaxError):
        # Merely sharing an expression cannot prove equal evaluated default values.
        return UNKNOWN


def receiver_keyword(args: ast.arguments) -> str | None:
    """Return the receiver name that can collide with a caller's keyword."""
    return args.args[0].arg if args.args and not args.posonlyargs else None


def signature(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    binding: str,
    *,
    keep_receiver: bool = False,
) -> dict:
    positional = [*node.args.posonlyargs, *node.args.args]
    defaults = [None] * (len(positional) - len(node.args.defaults)) + list(node.args.defaults)
    consumes_receiver = not keep_receiver and binding in {
        "method",
        "classmethod",
        "property-get",
        "property-set",
    }
    parameters = []
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        if index == 0 and consumes_receiver:
            continue
        kind = "positional-only" if index < len(node.args.posonlyargs) else "positional-or-keyword"
        parameters.append((arg.arg, kind, default_value(default)))
    if node.args.vararg:
        parameters.append((node.args.vararg.arg, "var-positional", "required"))
    for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
        parameters.append((arg.arg, "keyword-only", default_value(default)))
    if node.args.kwarg:
        parameters.append((node.args.kwarg.arg, "var-keyword", "required"))
    result = {
        "binding": binding,
        "async": isinstance(node, ast.AsyncFunctionDef),
        "generator": any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in statements(node)),
        "parameters": parameters,
    }
    if consumes_receiver and not (positional or node.args.vararg):
        result["missing_receiver"] = True
    return result


def preserves_call_signature(decorator: ast.AST, source: Source) -> bool:
    """Recognize wrappers whose public call contract follows the wrapped function."""
    call = decorator if isinstance(decorator, ast.Call) else None
    name = source.qualified(call.func if call is not None else decorator)
    if call is None:
        return name in {"functools.cache", "functools.lru_cache", "torch.compiler.disable"}
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    if None in keywords:
        return False
    if name == "functools.lru_cache":
        if len(call.args) > 1 or keywords.keys() - {"maxsize", "typed"}:
            return False
        if call.args and "maxsize" in keywords:
            return False
        size = call.args[0] if call.args else keywords.get("maxsize", ast.Constant(128))
        typed = keywords.get("typed", ast.Constant(False))
        return (
            isinstance(size, ast.Constant)
            and (size.value is None or type(size.value) is int)
            and isinstance(typed, ast.Constant)
            and type(typed.value) is bool
        )
    if name == "torch.compiler.disable":
        if call.args or keywords.keys() - {"recursive", "reason"}:
            return False
        recursive = keywords.get("recursive", ast.Constant(True))
        reason = keywords.get("reason", ast.Constant(None))
        return (
            isinstance(recursive, ast.Constant)
            and type(recursive.value) is bool
            and isinstance(reason, ast.Constant)
            and (reason.value is None or isinstance(reason.value, str))
        )
    if name in {"torch.no_grad", "torch.inference_mode"}:
        return not call.args and not keywords
    if name == "tensorrt_llm._torch.utils.with_model_extra_attrs":
        return len(call.args) == 1 and not keywords
    if name == "tensorrt_llm._utils.nvtx_range":
        return (
            len(call.args) == 1
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
            and not keywords
        )
    if name == "torch.library.custom_op":
        # An explicit dispatcher schema can differ from the Python annotations.
        schema = keywords.get("schema", ast.Constant(None))
        return (
            len(call.args) == 1
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
            and "mutates_args" in keywords
            and not keywords.keys() - {"mutates_args", "device_types", "schema", "tags"}
            and isinstance(schema, ast.Constant)
            and schema.value is None
        )
    return False


def callable_members(
    nodes: list[ast.stmt], source: Source, in_class: bool, *, keep_receiver: bool = False
) -> dict[str, Member]:
    result: dict[str, Member] = {}
    overload_names = set()
    for node in nodes:
        if in_class and isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for leaf, _ in assignment_leaves(target, node.value):
                    if isinstance(leaf, ast.Name):
                        result.pop(leaf.id, None)
                        overload_names.discard(leaf.id)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decorators = [source.qualified(d) for d in node.decorator_list]
        computed = any(
            source.qualified(d.func if isinstance(d, ast.Call) else d) == "pydantic.computed_field"
            for d in node.decorator_list
        )
        managers = CONTEXT_MANAGERS.intersection(decorators)
        binding = "method" if in_class else "function"
        if "staticmethod" in decorators:
            binding = "staticmethod"
        if "classmethod" in decorators:
            binding = "classmethod"
        if computed or "property" in decorators or "functools.cached_property" in decorators:
            binding = "property-get"
        if any(d.endswith(".setter") for d in decorators):
            binding = "property-set"
        overload = any(d in {"typing.overload", "typing_extensions.overload"} for d in decorators)
        if overload:
            overload_names.add(node.name)
        elif node.name in overload_names and binding != "property-set":
            continue
        repeated = node.name in result and not overload and binding != "property-set"
        member = result.setdefault(
            node.name,
            Member(
                "property" if binding.startswith("property-") else "callable",
                line=node.lineno,
                origin=(str(source.path), node.lineno),
            ),
        )
        if repeated:
            member.signature_issue = "Repeated declarations can change the interface"
        if binding == "classmethod" or (binding == "method" and not keep_receiver):
            if overload and node.args.kwarg:
                member.signature_issue = "Overload does not establish the bound receiver keyword"
            member.receiver_keyword = receiver_keyword(node.args)
        sig = signature(node, binding, keep_receiver=keep_receiver and binding == "method")
        member.signatures.append(sig)
        if computed or managers:
            for index, dec in enumerate(node.decorator_list):
                origin = dec.func if isinstance(dec, ast.Call) else dec
                name = source.qualified(origin)
                if name == MARKERS + ".mock_target":
                    continue
                if loaded_names(origin).intersection(source.bindings(source.tree)) or not (
                    (
                        computed
                        and name
                        in {"property", "functools.cached_property", "pydantic.computed_field"}
                    )
                    or (managers and name in CONTEXT_MANAGERS)
                    or (
                        name in {"staticmethod", "classmethod"}
                        and index == len(decorators) - 2
                        and decorators[-1] in CONTEXT_MANAGERS
                    )
                ):
                    member.signature_issue = "Unresolved descriptor or context manager decorator"
            if managers:
                required = (
                    "contextlib.asynccontextmanager"
                    if sig["async"]
                    else "contextlib.contextmanager"
                )
                if not sig["generator"] or managers != {required} or computed:
                    member.signature_issue = "Unresolved context manager signature"
                sig["context_manager"] = required
        # Other method decorators are compared by their declared signature.
        if in_class:
            continue
        allowed = {
            "staticmethod",
            "classmethod",
            "property",
            "functools.cached_property",
            "abc.abstractmethod",
            "typing.overload",
            "typing_extensions.overload",
            MARKERS + ".mock_target",
            *CONTEXT_MANAGERS,
        }
        for dec, name in zip(node.decorator_list, decorators):
            if isinstance(dec, ast.Call) and source.qualified(dec.func) == MARKERS + ".mock_target":
                continue
            if preserves_call_signature(dec, source):
                continue
            if (
                isinstance(dec, ast.Call)
                and source.qualified(dec.func) == "tensorrt_llm.llmapi.utils.set_api_status"
                and len(dec.args) == 1
                and isinstance(dec.args[0], ast.Constant)
                and isinstance(dec.args[0].value, str)
                and not dec.keywords
            ):
                # This metadata decorator returns the original callable, changing
                # only its docstring and the API-status registry.
                continue
            if name not in allowed and not name.endswith(".setter"):
                member.signature_issue = "Decorator can change the interface"
    return result


def class_shape(
    definition: Definition,
    sources: Sources,
    seen: frozenset[tuple[Path, int]] = frozenset(),
    *,
    members_only: bool = False,
    include_type_checking: bool = False,
) -> Shape:
    key = definition.source.path, definition.node.lineno
    if key in seen:
        raise Incomplete("Cyclic inheritance")
    cache_key = (*key, members_only, include_type_checking)
    if cache_key in sources.shapes:
        return copy.deepcopy(sources.shapes[cache_key])
    shape = Shape()
    ancestry = sources.class_mro(definition, seen)
    for base in reversed(ancestry):
        if any(base is empty for empty in sources.empty_bases.values()):
            continue
        if any(base is excluded for excluded in sources.binding_bases.values()):
            shape.skipped_bases.append(base.source.module + "." + base.node.name)
            continue
        _extend_class_shape(
            base, shape, members_only=members_only, include_type_checking=include_type_checking
        )
    if shape.calls_post_init:
        _apply_post_init(shape, ancestry)
    for name, member in shape.initializer_fields.items():
        previous = shape.members.get(name)
        if previous is None or (previous.conditional and not member.conditional):
            shape.members[name] = member
    shape.unknown.extend(shape.initializer_unknown)
    sources.shapes[cache_key] = shape
    return copy.deepcopy(shape)


def _uses_receiver(call: ast.Call, receiver: str) -> bool:
    """A method call or an argument passing the instance can change its fields."""

    def passes_receiver(value: ast.AST) -> bool:
        if isinstance(value, ast.Attribute):
            return False
        return (isinstance(value, ast.Name) and value.id == receiver) or any(
            passes_receiver(child) for child in ast.iter_child_nodes(value)
        )

    return any(
        passes_receiver(value) for value in [*call.args, *(k.value for k in call.keywords)]
    ) or (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == receiver
    )


def _post_init_writes(hook: ast.FunctionDef, receiver: str, shape: Shape) -> set[str] | None:
    """Collect field writes if the hook only uses the receiver for direct field access."""
    accesses = set()
    writes = set()
    for node in statements(hook):
        if isinstance(node, (ast.Return, ast.Delete)):
            return None
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "super":
                return None
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == receiver
            ):
                return None
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == receiver
        ):
            member = shape.members.get(node.attr)
            if node.attr.startswith("__") or (member and member.kind in {"property", "callable"}):
                return None
            accesses.add(node.value)
            if isinstance(node.ctx, ast.Store):
                writes.add(node.attr)
    # Include nested scopes here to catch closures that capture the receiver.
    if any(
        isinstance(node, ast.Name) and node.id == receiver and node not in accesses
        for node in ast.walk(hook)
    ):
        return None
    return writes


def _apply_post_init(shape: Shape, ancestry: list[Definition]) -> None:
    """Apply the hook dispatched by a generated dataclass initializer."""
    member = shape.members.get("__post_init__")
    hook = next(
        (
            item
            for base in ancestry
            for item in base.node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            and item.name == "__post_init__"
            and member is not None
            and member.origin == (str(base.source.path), item.lineno)
        ),
        None,
    )
    if (
        member is None
        or hook is None
        or member.signature_issue
        or hook.decorator_list
        or any(
            f"{base.node.name}.__post_init__" in base.source.replaced_methods for base in ancestry
        )
    ):
        shape.initializer_unknown.append("Unresolved dataclass __post_init__")
        return
    if isinstance(hook, ast.AsyncFunctionDef) or member.signatures[0]["generator"]:
        return
    args = hook.args.posonlyargs + hook.args.args
    if not args:
        shape.initializer_unknown.append("Missing __post_init__ receiver")
        return
    receiver = args[0].arg
    writes = _post_init_writes(hook, receiver, shape)
    if writes is None:
        shape.initializer_unknown.append("Unresolved dataclass __post_init__ effects")
        return
    defaults = {name for name in writes if name in shape.members and shape.members[name].default}
    shape.uncertain_fields.update(defaults)
    initial = {
        name
        for name, field in shape.members.items()
        if field.kind == "attribute" and not field.conditional and not field.default
    }
    final = initialized_fields(
        hook.body, receiver, initial=initial, uncertain=shape.uncertain_fields
    )
    for name in final - initial - defaults:
        shape.initializer_fields[name] = Member("attribute", line=hook.lineno)


def forwards_unchanged_kwargs(
    caller: ast.FunctionDef | ast.AsyncFunctionDef, call: ast.Call, name: str
) -> bool:
    """Allow reads and copies of the caller's keyword mapping before forwarding it."""
    for statement in caller.body:
        nodes = list(ast.walk(statement))
        safe_uses = {
            node.value
            for node in nodes
            if (isinstance(node, ast.keyword) and node.arg is None)
            or (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load))
        }
        safe_uses.update(
            node.func.value
            for node in nodes
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get", "copy", "keys", "items", "values"}
        )
        if any(
            isinstance(node, ast.Name) and node.id == name and node not in safe_uses
            for node in nodes
        ):
            return False
        if isinstance(statement, ast.Expr) and statement.value is call:
            return True
    return False


def matches_initializer_call(
    call: ast.Call,
    initializer: Member | None,
    caller: ast.FunctionDef | ast.AsyncFunctionDef,
    source: Source,
) -> bool:
    """Check the arguments of a direct call against a known inherited initializer."""
    if (
        initializer is None
        or initializer.signature_issue
        or len(initializer.signatures) != 1
        or any(isinstance(arg, ast.Starred) for arg in call.args)
    ):
        return False
    signature = initializer.signatures[0]
    if (
        signature["binding"] != "method"
        or signature.get("missing_receiver")
        or signature["async"]
        or signature["generator"]
    ):
        return False
    parameters = [
        inspect.Parameter(
            name,
            getattr(inspect.Parameter, kind.replace("-", "_").upper()),
            default=inspect.Parameter.empty if default == "required" else None,
        )
        for name, kind, default in signature["parameters"]
    ]
    keywords = {kw.arg: None for kw in call.keywords if kw.arg is not None}
    receiver = initializer.receiver_keyword
    if receiver in keywords:
        return False
    try:
        inspect.Signature(parameters).bind(*([None] * len(call.args)), **keywords)
    except TypeError:
        return False
    unpacked = [kw.value for kw in call.keywords if kw.arg is None]
    if not unpacked:
        return True
    # An untouched **kwargs mapping excludes the caller's named parameters.
    named_parameters = {arg.arg for arg in (*caller.args.args, *caller.args.kwonlyargs)}
    explicitly_bound = keywords.keys() | {
        param.name
        for param in parameters[: len(call.args)]
        if param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    }
    if receiver is not None:
        explicitly_bound.add(receiver)
    return (
        len(unpacked) == 1
        and isinstance(unpacked[0], ast.Name)
        and caller.args.kwarg is not None
        and unpacked[0].id == caller.args.kwarg.arg
        and source.bindings(caller).get(unpacked[0].id) == {caller.args.kwarg}
        and explicitly_bound <= named_parameters
        and any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters)
        and forwards_unchanged_kwargs(caller, call, unpacked[0].id)
    )


def _dataclass_annotation_writes(node: ast.ClassDef) -> set[str] | None:
    """Return rewritten annotation keys, or None if a write can affect any key."""
    keys: set[str] = set()
    for item in statements(node):
        if isinstance(item, ast.Subscript) and isinstance(item.ctx, (ast.Store, ast.Del)):
            if not isinstance(item.value, ast.Name) or item.value.id != "__annotations__":
                continue
            if not isinstance(item.slice, ast.Constant) or not isinstance(item.slice.value, str):
                return None
            keys.add(item.slice.value)
        elif isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute):
            owner = item.func.value
            if (
                isinstance(owner, ast.Name)
                and owner.id == "__annotations__"
                and item.func.attr
                in {"update", "clear", "pop", "popitem", "setdefault", "__setitem__", "__delitem__"}
            ):
                return None
    return keys


def _extend_class_shape(
    definition: Definition,
    shape: Shape,
    *,
    members_only: bool,
    include_type_checking: bool,
) -> None:
    node, source = definition.node, definition.source
    if not isinstance(node, ast.ClassDef):
        raise Incomplete("Expected a class")
    generated_initializer = False
    plain_dataclass = False
    for dec in node.decorator_list:
        decorator = dec.func if isinstance(dec, ast.Call) else dec
        if source.qualified(decorator) == "dataclasses.dataclass":
            # Changing the generated constructor's argument kinds leaves the
            # declared fields and their defaults intact.
            plain_dataclass = not isinstance(dec, ast.Call) or (
                not dec.args
                and len(dec.keywords) <= 1
                and all(
                    kw.arg == "kw_only"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, bool)
                    for kw in dec.keywords
                )
            )
            init = (
                next(
                    (kw.value for kw in dec.keywords if kw.arg == "init"),
                    ast.Constant(value=True),
                )
                if isinstance(dec, ast.Call)
                else ast.Constant(value=True)
            )
            generated_initializer = not (isinstance(init, ast.Constant) and init.value is False)
        if not (
            (isinstance(dec, ast.Call) and source.qualified(dec.func) == MARKERS + ".mock_target")
            or (
                members_only
                and plain_dataclass
                and source.qualified(decorator) == "dataclasses.dataclass"
            )
        ):
            shape.unknown.append("Generated/decorated class interface: " + ast.unparse(dec))
            shape.allocator_unknown = True
    if node.keywords:
        shape.unknown.append("Metaclass/class keywords can generate members")
        shape.allocator_unknown = True
    runtime_body = []
    type_checking_properties = {}
    for item in node.body:
        if isinstance(item, ast.If) and source.qualified(item.test) == "typing.TYPE_CHECKING":
            runtime_body.extend(item.orelse)
            if include_type_checking:
                type_checking_properties.update(
                    (name, member)
                    for name, member in callable_members(item.body, source, True).items()
                    if member.kind == "property"
                )
        else:
            runtime_body.append(item)
    declared_callables = callable_members(runtime_body, source, True)
    inherited_initializer = shape.members.get("__init__")
    inherited_fields = shape.initializer_fields
    inherited_unknown = shape.initializer_unknown
    inherited_uncertain = shape.uncertain_fields
    if "__init__" in declared_callables or generated_initializer:
        shape.inherited_fields.update(inherited_fields)
        shape.initializer_fields = {}
        shape.initializer_unknown = []
        shape.uncertain_fields = set()
        shape.calls_post_init = False
    if f"{node.name}.__init__" in source.replaced_methods:
        shape.initializer_unknown.append("Initializer was replaced in its defining module")
    shape.members.update(declared_callables)
    annotation_writes = None
    if plain_dataclass and "__annotations__" not in source.bindings(node):
        annotation_writes = _dataclass_annotation_writes(node)
    if members_only and plain_dataclass:
        # Dataclasses provide this class attribute. A namespace can omit it.
        shape.members.setdefault(
            "__match_args__",
            Member("class-attribute", default=True, conditional=True, line=node.lineno),
        )
    if generated_initializer and "__init__" not in declared_callables:
        # Only a constructor generated with a hook dispatches to it on subclasses.
        shape.calls_post_init = "__post_init__" in shape.members
        shape.members["__init__"] = Member(
            "callable", "Generated initializer cannot be verified", line=node.lineno
        )
    initializer = shape.members.get("__init__")
    if initializer is not None and initializer.signature_issue and "__init__" in declared_callables:
        shape.initializer_unknown.append("Unresolved initializer declaration")
    if "__init__" not in shape.members:
        shape.members["__init__"] = Member(
            "callable",
            signatures=[
                {
                    "binding": "method",
                    "async": False,
                    "generator": False,
                    "parameters": [],
                }
            ],
        )
    for item in runtime_body:
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            targets = item.targets if isinstance(item, ast.Assign) else [item.target]
            assignments = (
                pair for target in targets for pair in assignment_leaves(target, item.value)
            )
            for target, value in assignments:
                if isinstance(target, ast.Name):
                    if target.id in declared_callables:
                        # The last binding for this name is a callable.
                        continue
                    if target.id == "__init__" and item.value is not None:
                        shape.inherited_fields.update(shape.initializer_fields)
                        shape.initializer_fields = {}
                        shape.calls_post_init = False
                        shape.initializer_unknown = [
                            "Initializer binding requires source resolution"
                        ]
                    declared_member = shape.members.get(target.id)
                    if (
                        isinstance(item, ast.AnnAssign)
                        and item.value is None
                        and declared_member is not None
                        and declared_member.kind in {"callable", "property"}
                    ):
                        # An annotation without a value does not replace the descriptor.
                        continue
                    annotation = item.annotation if isinstance(item, ast.AnnAssign) else None
                    if plain_dataclass and annotation is not None and item.value is None:
                        # Only skip pseudo-fields when the dataclass decorator
                        # sees the original annotation.
                        origin = (
                            annotation.value
                            if isinstance(annotation, ast.Subscript)
                            else annotation
                        )
                        pseudo_field = (
                            source.qualified(annotation) == "dataclasses.KW_ONLY"
                            or source.qualified(origin) == "dataclasses.InitVar"
                        )
                        rewritten = annotation_writes is None or target.id in annotation_writes
                        if pseudo_field or rewritten:
                            names = loaded_names(origin)
                            if (
                                rewritten
                                or names.intersection(source.bindings(source.tree))
                                or names.intersection(source.bindings(node))
                            ):
                                shape.unknown.append(
                                    f"Unresolved dataclass annotation: {target.id}"
                                )
                                shape.members.setdefault(
                                    target.id,
                                    Member("attribute", conditional=True, line=item.lineno),
                                )
                            continue
                    classvar = isinstance(annotation, ast.Subscript) and source.qualified(
                        annotation.value
                    ) in {"typing.ClassVar", "typing_extensions.ClassVar"}
                    has_default = item.value is not None
                    if (
                        members_only
                        and plain_dataclass
                        and not classvar
                        and isinstance(value, ast.Call)
                        and source.qualified(value.func) == "dataclasses.field"
                    ):
                        # A factory runs in __init__; object.__new__ does not run it.
                        has_default = any(
                            k.arg == "default"
                            and source.qualified(k.value) != "dataclasses.MISSING"
                            for k in value.keywords
                        )
                        if value.args or any(k.arg is None for k in value.keywords):
                            shape.unknown.append("Dynamic dataclass field options")
                    shape.members[target.id] = Member(
                        "class-attribute" if classvar else "attribute",
                        default=has_default,
                        line=item.lineno,
                    )
                    if target.id == "__slots__":
                        shape.unknown.append("Slot descriptors require separate resolution")
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            member = declared_callables.get(item.name)
            if member is None or item.lineno < member.line:
                continue
            args = [*item.args.posonlyargs, *item.args.args]
            if not args or any(
                source.qualified(d) in {"staticmethod", "classmethod"} for d in item.decorator_list
            ):
                continue
            receiver = args[0].arg
            is_initializer = item.name == "__init__"
            fields = shape.initializer_fields if is_initializer else shape.members
            unknown = shape.initializer_unknown if is_initializer else shape.unknown
            base_calls: dict[ast.Call, set[str]] = {}
            direct_calls = {
                stmt.value
                for stmt in item.body
                if is_initializer
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
            }
            for assignment in statements(item):
                if isinstance(assignment, (ast.Assign, ast.AnnAssign)):
                    targets = (
                        assignment.targets
                        if isinstance(assignment, ast.Assign)
                        else [assignment.target]
                    )
                    assigned = [
                        pair
                        for target in targets
                        for pair in assignment_leaves(target, assignment.value)
                    ]
                    for target, _ in assigned:
                        if (
                            isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == receiver
                        ):
                            name = target.attr
                            if (
                                item.name == "__post_init__"
                                and name.startswith("__")
                                and not name.endswith("__")
                                and (owner := node.name.lstrip("_"))
                            ):
                                # Python mangles private fields using the class that defines the hook.
                                name = f"_{owner}{name}"
                            if name not in fields:
                                fields[name] = Member(
                                    "attribute", conditional=True, line=assignment.lineno
                                )
                if (
                    isinstance(assignment, ast.Call)
                    and source.qualified(assignment.func) == "setattr"
                ):
                    unknown.append("Dynamic setattr in target class")
                if is_initializer and isinstance(assignment, ast.Call):
                    super_call = (
                        assignment.func.value
                        if isinstance(assignment.func, ast.Attribute)
                        and isinstance(assignment.func.value, ast.Call)
                        and source.qualified(assignment.func.value.func) == "super"
                        else None
                    )
                    if (
                        isinstance(assignment.func, ast.Attribute)
                        and super_call is not None
                        and assignment.func.attr == "__init__"
                        and not super_call.args
                        and not super_call.keywords
                        and assignment in direct_calls
                        and not shape.skipped_bases
                        and "super" not in source.imports
                        and "super" not in source.bindings(source.tree)
                        and "super" not in source.bindings(item)
                        and matches_initializer_call(
                            assignment, inherited_initializer, item, source
                        )
                    ):
                        for name, member in inherited_fields.items():
                            fields.setdefault(name, member)
                        base_calls[assignment] = {
                            name
                            for name, field in inherited_fields.items()
                            if not field.conditional
                        }
                        shape.uncertain_fields.update(inherited_uncertain)
                        unknown.extend(inherited_unknown)
                    elif _uses_receiver(assignment, receiver) or super_call is not None:
                        unknown.append("Initializer helper effects require source resolution")
            if is_initializer:
                required = initialized_fields(
                    item.body, receiver, base_calls=base_calls, uncertain=shape.uncertain_fields
                )
                if item.decorator_list or source.bindings(item).get(receiver, set()) - {args[0]}:
                    unknown.append("Wrapped initializer or rebound receiver")
                    required.clear()
                for name, field in fields.items():
                    fields[name] = replace(field, conditional=name not in required)
                shape.uncertain_fields.difference_update(required)
            if is_initializer and any(
                isinstance(n, (ast.Return, ast.Delete)) for n in statements(item)
            ):
                unknown.append("Initializer has early exit or deleted fields")
        elif not (isinstance(item, (ast.Pass, ast.Expr))):
            shape.unknown.append("Conditional/dynamic class body")
            shape.allocator_unknown = True
    # A guarded property may describe an inherited native descriptor.
    for name, member in type_checking_properties.items():
        shape.members.setdefault(name, member)
    if {
        "__getattr__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__new__",
    } & shape.members.keys():
        shape.unknown.append("Dynamic attributes or custom __new__")


def issue(code: str, message: str, line: int, uncertain: bool = False) -> dict:
    return {
        "code": code,
        "message": message,
        "line": line,
        "unverified": uncertain,
        "engine": "ast",
    }


def compare_member(name: str, expected: Member, actual: Member, line: int) -> list[dict]:
    if expected.kind != actual.kind:
        if reason := expected.signature_issue or actual.signature_issue:
            return [issue("unverified-signature", f"{name}: {reason}", line, True)]
        return [issue("member-kind", f"{name}: expected {expected.kind}, got {actual.kind}", line)]
    if expected.kind in {"attribute", "class-attribute"}:
        errors = []
        if expected.default != actual.default:
            errors.append(
                issue("member-storage", f"{name}: class default availability differs", line)
            )
        if expected.conditional or actual.conditional:
            errors.append(
                issue(
                    "unverified-member",
                    f"{name}: conditional or lazy member declaration",
                    line,
                    True,
                )
            )
        return errors
    for label, member in (("target", expected), ("replacement", actual)):
        if any(sig.get("missing_receiver") for sig in member.signatures):
            return [issue("signature", f"{name}: {label} cannot accept a bound receiver", line)]
    if reason := expected.signature_issue or actual.signature_issue:
        return [issue("unverified-signature", f"{name}: {reason}", line, True)]
    if expected.origin is not None and expected.origin == actual.origin:
        if expected.signatures == actual.signatures:
            return []

    def structure(sig: dict) -> dict:
        # Both context manager decorators expose an ordinary factory function.
        result = sig.copy()
        if result.pop("context_manager", None):
            result["async"] = result["generator"] = False
        result["parameters"] = [
            (None if kind == "positional-only" else n, kind, default == "required")
            for n, kind, default in sig["parameters"]
        ]
        return result

    different = len(expected.signatures) != len(actual.signatures)
    unknown_manager = False
    for es, ac in zip(expected.signatures, actual.signatures):
        if es.get("context_manager") != ac.get("context_manager"):
            if "context_manager" in es and "context_manager" in ac:
                different = True
            else:
                unknown_manager = True
        if structure(es) != structure(ac) or any(
            ep[2] != ap[2] and UNKNOWN not in (ep[2], ap[2])
            for ep, ap in zip(es["parameters"], ac["parameters"])
        ):
            different = True
            break
    if different:
        return [
            issue(
                "signature",
                f"{name}: expected {expected.signatures}, got {actual.signatures}",
                line,
            )
        ]
    # Binding consumes a positional-or-keyword receiver. A caller passing that
    # name through **kwargs would supply the same argument twice.
    if (
        actual.receiver_keyword is not None
        and actual.receiver_keyword != expected.receiver_keyword
        and any(
            kind == "var-keyword" for sig in expected.signatures for _, kind, _ in sig["parameters"]
        )
    ):
        return [
            issue(
                "signature",
                f"{name}: bound receiver rejects keyword {actual.receiver_keyword!r}",
                line,
            )
        ]
    if unknown_manager:
        return [
            issue("unverified-signature", f"{name}: unknown context manager return", line, True)
        ]
    if any(
        default == UNKNOWN
        for sig in expected.signatures + actual.signatures
        for _, _, default in sig["parameters"]
    ):
        return [issue("unverified-signature", f"{name}: unresolved defaults", line, True)]
    return []


def compare_shapes(expected: Shape, actual: Shape, line: int) -> list[dict]:
    errors = [
        issue("unverified-interface", message, line, True)
        for message in dict.fromkeys(expected.unknown + actual.unknown)
    ]
    for name in sorted(expected.members.keys() - actual.members.keys()):
        if name in expected.initializer_fields and actual.initializer_unknown:
            continue
        errors.append(issue("missing-member", name, line))
    for name in sorted(actual.members.keys() - expected.members.keys()):
        errors.append(issue("extra-member", name, actual.members[name].line or line))
    for name in sorted(expected.members.keys() & actual.members.keys()):
        errors.extend(
            compare_member(
                name,
                expected.members[name],
                actual.members[name],
                actual.members[name].line or line,
            )
        )
    return errors


def skip_binding_check(result: dict, member: str, line: int) -> None:
    result.setdefault("skipped_checks", []).append(
        {
            "member": member,
            "line": line,
            "reason": "Compiled tensorrt_llm.bindings interfaces are excluded from test mock checks",
        }
    )


class Analyzer:
    def __init__(self, source: Source, sources: Sources) -> None:
        self.source = source
        self.sources = sources
        self.results: list[dict] = []
        self.handled: set[int] = set()
        self.context: list[str] = []
        self.skipped_bases: set[str] = set()
        self.replaced_members: set[str] = set()
        self.parents = {
            child: node for node in ast.walk(source.tree) for child in ast.iter_child_nodes(node)
        }

    def shape(
        self,
        definition: Definition,
        *,
        members_only: bool = False,
        include_type_checking: bool = False,
    ) -> Shape:
        shape = class_shape(
            definition,
            self.sources,
            members_only=members_only,
            include_type_checking=include_type_checking,
        )
        if any(name.endswith((".__init__", ".__post_init__")) for name in self.replaced_members):
            for base in self.sources.class_mro(definition):
                owner = f"{base.source.module}.{base.node.name}"
                if f"{owner}.__init__" in self.replaced_members or (
                    shape.calls_post_init and f"{owner}.__post_init__" in self.replaced_members
                ):
                    raise Incomplete("Initializer was replaced during fixture setup")
        self.skipped_bases.update(shape.skipped_bases)
        return shape

    def result(self, target: str, line: int, kind: str, diagnostics: list[dict]) -> None:
        if kind == "instance":
            diagnostics = diagnostics + [
                issue("unverified-control-flow", message, line, True) for message in self.context
            ]
        status = (
            "mismatched"
            if any(not e["unverified"] for e in diagnostics)
            else "unverified"
            if diagnostics
            else "matched"
        )
        self.results.append(
            {
                "path": str(self.source.path),
                "line": line,
                "target": target,
                "kind": kind,
                "status": status,
                "complete": not any(e["unverified"] for e in diagnostics),
                "diagnostics": diagnostics,
            }
        )
        for base in sorted(self.skipped_bases):
            skip_binding_check(self.results[-1], base, line)
        if self.skipped_bases and status == "matched":
            self.results[-1]["status"] = "skipped"
        self.skipped_bases.clear()
        module = target.partition(":")[0]
        if module == BINDINGS_MODULE or module.startswith(BINDINGS_MODULE + "."):
            result = self.results[-1]
            result.update(status="skipped", complete=True, diagnostics=[])
            skip_binding_check(result, target, line)

    def target(self, call: ast.Call, index: int) -> str:
        self.handled.add(id(call))
        allowed_keywords = (
            {"target", "allow_extra", "members_only", "members"}
            if index == 1
            else {"target", "bound"}
        )
        if (
            len(call.args) > index + 1
            or any(k.arg not in allowed_keywords for k in call.keywords)
            or (len(call.args) > index and any(k.arg == "target" for k in call.keywords))
        ):
            raise Incomplete("Invalid marker arguments")
        if index == 0:
            self.bound_replacement(call)
        value = (
            call.args[index]
            if len(call.args) > index
            else next((k.value for k in call.keywords if k.arg == "target"), None)
        )
        if (
            not isinstance(value, ast.Constant)
            or not isinstance(value.value, str)
            or not TARGET.fullmatch(value.value)
        ):
            raise Incomplete("Target must be a literal 'module:ClassOrFunction' string")
        return value.value

    @staticmethod
    def bound_replacement(marker: ast.Call) -> bool:
        value = next(
            (keyword.value for keyword in marker.keywords if keyword.arg == "bound"),
            ast.Constant(value=False),
        )
        if not isinstance(value, ast.Constant) or not isinstance(value.value, bool):
            raise Incomplete("bound must be a literal boolean")
        return value.value

    def deferred_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
        env: dict[str, Value],
    ) -> Value:
        # A nested callable can use a cell from outside this function. Global
        # and nonlocal declarations can also refer to an object despite a store.
        body = [node.body] if isinstance(node, ast.Lambda) else node.body
        captures = {
            child.id
            for statement in body
            for child in ast.walk(statement)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }.difference(self.source.bindings(node))
        for child in statements(node):
            if isinstance(child, (ast.Global, ast.Nonlocal)):
                captures.update(child.names)
        # Defaults hold definition-time values even if a captured name is rebound.
        defaults = [
            self.referenced_value(default, env)
            for default in [*node.args.defaults, *node.args.kw_defaults]
            if default is not None
        ]
        return Value(
            origins=frozenset(origin for value in defaults for origin in value.origins),
            captures=frozenset(captures).union(*(value.captures for value in defaults)),
        )

    def referenced_value(
        self, node: ast.AST, env: dict[str, Value], *, argument: Value | None = None
    ) -> Value:
        """Collect possible aliases and callbacks reachable from an expression."""
        if isinstance(node, ast.Lambda):
            roots = [self.deferred_function(node, env)]
        else:
            roots = [env[name] for name in loaded_names(node) if name in env]
            roots.extend(
                self.deferred_function(child, env)
                for item in statements(node)
                for child in ast.iter_child_nodes(item)
                if isinstance(child, ast.Lambda)
            )
        if argument is not None:
            roots.append(argument)
        return self.combine_references(roots, env)

    @staticmethod
    def combine_references(roots: Iterable[Value], env: dict[str, Value]) -> Value:
        values = list(reachable_values(roots, env))
        return Value(
            origins=frozenset(origin for value in values for origin in value.origins),
            captures=frozenset(name for value in values for name in value.captures),
        )

    def implicit_captures(self, cls: ast.ClassDef, env: dict[str, Value]) -> frozenset[str]:
        """Local properties and iterators can run when Mock looks up a side effect."""
        captures = set()
        for method in cls.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            decorators = {self.source.qualified(d) for d in method.decorator_list}
            if method.name == "__iter__" or decorators & {"property", "builtins.property"}:
                captures.update(self.deferred_function(method, env).captures)
        return frozenset(captures)

    @staticmethod
    def invalidate_origins(
        origins: frozenset[int],
        env: dict[str, Value],
        reason: str,
        *,
        except_state: State | None = None,
    ) -> None:
        if not origins:
            return
        aliases: dict[int, list[Value]] = {}
        for value in reachable_values(env.values()):
            if value.state is not None:
                for origin in value.origins:
                    aliases.setdefault(origin, []).append(value)
        roots = (value for origin in origins for value in aliases.get(origin, ()))
        # Unknown effects may reach an object's fields and stored callbacks.
        # A modeled field write only needs to invalidate possible alternate owners.
        values = reachable_values(roots, env, aliases) if except_state is None else roots
        for value in values:
            state = value.state
            if state is not None and state is not except_state and reason not in state.unknown:
                state.unknown.append(reason)

    def mutation_owner(self, value: Value, env: dict[str, Value], line: int) -> State | None:
        self.invalidate_origins(
            value.origins,
            env,
            f"Mutation through a possible alias at line {line}",
            except_state=value.state,
        )
        if value.state is not None and value.state.callable_member is not None:
            value.state.unknown.append(f"Callable attributes changed at line {line}")
        return value.state

    def marked_lambda(self, call: ast.Call) -> ast.Lambda | None:
        """Recognize an inline identity registration with a concrete function."""
        if (
            isinstance(call.func, ast.Call)
            and self.source.qualified(call.func.func) == MARKERS + ".mock_target"
            and len(call.args) == 1
            and isinstance(call.args[0], ast.Lambda)
            and not call.keywords
            and not self.uses_rebound_names(call, [call.func.func])
        ):
            return call.args[0]
        return None

    def constructor_rebound(self, call: ast.Call) -> bool:
        return self.source.qualified(call.func) in self.replaced_members or self.uses_rebound_names(
            call, [call.func]
        )

    def mock_callback(self, call: ast.Call, env: dict[str, Value]) -> Value | None:
        """Resolve a Mock whose side effect is a registered callable."""
        name = self.source.qualified(call.func)
        if (
            name not in MOCK_WITH_CALLBACK
            or call.args
            or any(kw.arg not in {"side_effect", "return_value"} for kw in call.keywords)
            or self.constructor_rebound(call)
        ):
            return None
        callback = next((kw.value for kw in call.keywords if kw.arg == "side_effect"), None)
        if not (
            isinstance(callback, ast.Name)
            or isinstance(callback, ast.Call)
            and self.marked_lambda(callback) is not None
        ):
            return None
        replacement = self.expression(callback, env)
        state = replacement.state
        if replacement.kind != "function" or state is None or state.unknown:
            return None
        member = state.callable_member
        if member and len(member.signatures) == 1:
            declared = member.signatures[0]
            if not declared["generator"] and declared["async"] == (
                name == "unittest.mock.AsyncMock"
            ):
                return replacement
        return None

    def is_namespace_read(self, call: ast.Call, env: dict[str, Value]) -> bool:
        name = self.source.qualified(call.func).removeprefix("builtins.")
        if (
            name not in {"getattr", "vars"}
            or len(call.args) != (2 if name == "getattr" else 1)
            or call.keywords
            or self.uses_rebound_names(call, [call.func])
        ):
            return False
        owner = self.expression(call.args[0], env)
        if owner.kind != "types.SimpleNamespace" or owner.state is None or owner.state.unknown:
            return False
        if name == "vars":
            return True
        key = call.args[1]
        return (
            isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and key.value in owner.state.fields
        )

    def has_rebound_allocator(self, definition: Definition) -> bool:
        ancestry = self.sources.class_mro(definition)
        modules = {item.source.path: item.source for item in ancestry}
        modules[self.source.path] = self.source
        for source in modules.values():
            for owner in source.allocator_writes:
                try:
                    if self.sources.reference(source, owner) in ancestry:
                        return True
                except Incomplete:
                    continue
        return False

    def expression(self, node: ast.AST | None, env: dict[str, Value]) -> Value:
        if isinstance(node, ast.Name):
            return env.get(node.id, Value(imported_name=self.source.imports.get(node.id)))
        if isinstance(node, ast.NamedExpr):
            return self.expression(node.target, env)
        if isinstance(node, ast.Attribute):
            owner = self.expression(node.value, env)
            if owner.state is not None and node.attr in owner.state.fields:
                return owner.state.fields[node.attr]
            return Value(
                origins=owner.origins,
                captures=owner.captures,
                imported_name=f"{owner.imported_name}.{node.attr}" if owner.imported_name else None,
            )
        if isinstance(node, ast.Lambda):
            return self.deferred_function(node, env)
        if isinstance(
            node,
            (ast.IfExp, ast.BoolOp, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Subscript),
        ):
            # These expressions can carry an instance without defining its exact identity.
            return self.referenced_value(node, env)
        if isinstance(node, ast.Call):
            name = self.source.qualified(node.func)
            origin = frozenset({id(node)})
            if replacement := self.marked_lambda(node):
                value = self.deferred_function(replacement, env)
                value.state = State(
                    callable_member=Member(
                        "callable", signatures=[signature(replacement, "function")]
                    )
                )
                value.kind = "function"
                value.origins |= origin
                return value
            if name == MARKERS + ".verify_instance" and node.args:
                if id(node) not in self.handled:
                    self.instance_registration(node, env)
                return self.expression(node.args[0], env)
            if name == "types.SimpleNamespace":
                if self.uses_rebound_names(node, [node.func]):
                    return Value(State(unknown=["Namespace constructor has an unresolved binding"]))
                state = State()
                if node.args:
                    state.unknown.append("Namespace positional arguments are not supported")
                for keyword in node.keywords:
                    if keyword.arg is None:
                        state.unknown.append("Dynamic namespace unpacking")
                    else:
                        state.fields[keyword.arg] = self.expression(keyword.value, env)
                return Value(state, name, origin)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "__new__" and node.args:
                try:
                    owner = self.source.qualified(node.func.value)
                    if (
                        owner not in {"object", self.source.qualified(node.args[0])}
                        or len(node.args) != 1
                        or node.keywords
                    ):
                        raise Incomplete(
                            "Only object.__new__(Real) or Real.__new__(Real) is supported"
                        )
                    definition = self.sources.reference(self.source, node.args[0])
                    if self.uses_rebound_names(
                        node, [node.func.value, node.args[0]], allowed=definition.node
                    ):
                        raise Incomplete("Allocator has an unresolved binding")
                    if owner != "object":
                        shape = class_shape(definition, self.sources, members_only=True)
                        allocator = shape.members.get("__new__")
                        if (
                            shape.allocator_unknown
                            or shape.skipped_bases
                            or self.has_rebound_allocator(definition)
                            or (
                                allocator is not None
                                and (
                                    allocator.kind in {"callable", "property"} or allocator.default
                                )
                            )
                        ):
                            raise Incomplete(f"Cannot establish the return type of {owner}.__new__")
                    return Value(
                        State(definition=definition), self.source.qualified(node.args[0]), origin
                    )
                except Incomplete as error:
                    return Value(State(unknown=[str(error)]))
            if name.startswith("unittest.mock.") or name == "types.ModuleType":
                if self.constructor_rebound(node):
                    return replace(
                        self.referenced_value(node, env),
                        state=State(unknown=["Mock constructor has an unresolved binding"]),
                    )
                state = State(unknown=[DYNAMIC_MOCK_MEMBERS])
                if name in MOCK_CONSTRUCTORS:
                    self.mock_fields(node, state, env)
                callback = self.mock_callback(node, env)
                if callback is not None and callback.state is not None:
                    state.callable_member = callback.state.callable_member
                    return Value(
                        state,
                        name,
                        origin | callback.origins,
                        callback.captures,
                        mock_site=id(node),
                    )
                return Value(state, name, origin)
            # An unresolved result may alias a value reachable from the call.
            return self.referenced_value(node, env)
        return Value()

    def mock_fields(self, call: ast.Call, state: State, env: dict[str, Value]) -> None:
        """Record explicit fields only when the whole Mock setup is supported."""
        keywords = {kw.arg: kw.value for kw in call.keywords}
        if (
            None in keywords
            or "__dict__" in keywords
            or len(call.args) > 1
            or any(isinstance(arg, ast.Starred) for arg in call.args)
        ):
            state.unknown.append("Mock constructor arguments can change the initialized fields")
            return
        fields = {k: v for k, v in keywords.items() if k is not None and k not in MOCK_OPTIONS}
        spec = keywords.get("spec_set")
        if spec is not None and not (isinstance(spec, ast.Constant) and spec.value is None):
            if not isinstance(spec, (ast.List, ast.Tuple)) or not all(
                isinstance(item, ast.Constant) and isinstance(item.value, str) for item in spec.elts
            ):
                state.unknown.append("Cannot resolve Mock spec_set restrictions")
                return
            state.spec_set = frozenset(ast.literal_eval(spec)) | MOCK_WRITABLE_FIELDS
            rejected = fields.keys() - state.spec_set
            if rejected:
                state.unknown.append(
                    f"Mock spec_set excludes fields: {', '.join(sorted(rejected))}"
                )
                return
        for name, value in fields.items():
            state.fields[name] = self.expression(value, env)

    def instance_registration(self, call: ast.Call, env: dict[str, Value]) -> None:
        """Check an instance marker at its source evaluation point."""
        target = "<unresolved>"
        try:
            target = self.target(call, 1)
            if not call.args:
                raise Incomplete(
                    "verify_instance requires the instance as its first positional argument"
                )
            allow_extra = next(
                (k.value for k in call.keywords if k.arg == "allow_extra"),
                ast.Constant(value=False),
            )
            if not isinstance(allow_extra, ast.Constant) or not isinstance(allow_extra.value, bool):
                raise Incomplete("allow_extra must be a literal boolean")
            members_only = next(
                (k.value for k in call.keywords if k.arg == "members_only"),
                ast.Constant(value=False),
            )
            if not isinstance(members_only, ast.Constant) or not isinstance(
                members_only.value, bool
            ):
                raise Incomplete("members_only must be a literal boolean")
            members = next((k.value for k in call.keywords if k.arg == "members"), None)
            selected = None
            if members is not None and not (
                isinstance(members, ast.Constant) and members.value is None
            ):
                if (
                    not isinstance(members, ast.Tuple)
                    or not members.elts
                    or not all(
                        isinstance(item, ast.Constant)
                        and isinstance(item.value, str)
                        and item.value.isidentifier()
                        and item.value != "__init__"
                        for item in members.elts
                    )
                ):
                    raise Incomplete("members must be a non-empty tuple of literal member names")
                selected = ast.literal_eval(members)
                if len(selected) != len(set(selected)):
                    raise Incomplete("members must name each selected member once")
            errors = self.instance(
                self.expression(call.args[0], env),
                target,
                call.lineno,
                allow_extra=allow_extra.value,
                members_only=members_only.value,
                selected=selected,
            )
            self.result(target, call.lineno, "instance", errors)
            self.results[-1]["scope"] = "direct-members" if members_only.value else "structure"
            if selected is not None:
                self.results[-1].update(scope="selected-members", members=selected)
        except (Incomplete, OSError, SyntaxError, UnicodeError) as error:
            self.result(
                target,
                call.lineno,
                "instance",
                [issue("unverified-state", str(error), call.lineno, True)],
            )

    def uses_rebound_names(
        self, node: ast.AST, references: list[ast.expr], *, allowed: ast.AST | None = None
    ) -> bool:
        names = set()
        for ref in references:
            while isinstance(ref, ast.Attribute):
                ref = ref.value
            if not isinstance(ref, ast.Name):
                return True
            names.add(ref.id)

        scopes = [self.source.tree]
        parent = self.parents.get(node)
        while parent is not None:
            if isinstance(parent, DEFINITIONS + (ast.Lambda,)):
                scopes.append(parent)
            parent = self.parents.get(parent)
        for scope in scopes:
            bindings = self.source.bindings(scope)
            if any(bindings.get(name, set()) - {allowed} for name in names):
                return True
        return False

    def autospecced_patch(self, patch_call: ast.Call, target: str, *, bound: bool) -> list[dict]:
        """Verify a callable patch whose signature is copied by unittest.mock."""
        keywords = {kw.arg: kw.value for kw in patch_call.keywords}
        autospec = keywords.get("autospec")
        if (
            bound
            or not isinstance(autospec, ast.Constant)
            or autospec.value is not True
            or keywords.keys() - {"autospec", "return_value", "side_effect"}
        ):
            raise Incomplete(
                "patch creates a dynamic replacement; use a concrete callable or autospec=True "
                "on the registered callable"
            )
        args = patch_call.args
        patch_name = self.source.qualified(patch_call.func)
        referenced = [patch_call.func]
        if patch_name == "unittest.mock.patch.object" and len(args) == 2:
            referenced.append(args[0])
        if self.uses_rebound_names(patch_call, referenced):
            raise Incomplete("Cannot verify an autospec patch that uses a rebound name")
        if patch_name == "unittest.mock.patch" and len(args) == 1:
            if not isinstance(args[0], ast.Constant) or not isinstance(args[0].value, str):
                raise Incomplete("Autospec requires a literal patch target")
            patched = self.sources.dotted(args[0].value)
        elif patch_name == "unittest.mock.patch.object" and len(args) == 2:
            owner = self.sources.reference(self.source, args[0])
            if (
                not isinstance(owner.node, ast.ClassDef)
                or not isinstance(args[1], ast.Constant)
                or not isinstance(args[1].value, str)
                or not args[1].value.isidentifier()
            ):
                raise Incomplete("Autospec requires a resolved class and a literal method name")
            patched = self.sources.definition(
                f"{owner.source.module}:{owner.node.name}.{args[1].value}"
            )
        else:
            raise Incomplete("Autospec patch uses unsupported target or replacement arguments")
        expected = self.sources.definition(target)
        if patched != expected:
            return [
                issue("patch-target", f"Autospec patch does not patch {target}", patch_call.lineno)
            ]
        member = self.sources.callable(expected)
        if (
            member.signature_issue
            or len(member.signatures) != 1
            or member.signatures[0]["generator"]
            or member.signatures[0].get("missing_receiver")
        ):
            raise Incomplete("Cannot establish the autospecced callable's signature from source")
        return []

    def inline_registration(self, call: ast.Call) -> bool:
        """Discover identity markers embedded in patch arguments without executing them."""
        if not isinstance(call.func, ast.Call):
            return False
        marker = call.func
        if self.source.qualified(marker.func) != MARKERS + ".mock_target":
            return False
        target = "<unresolved>"
        try:
            target = self.target(marker, 0)
            if len(call.args) != 1 or call.keywords:
                raise Incomplete("Apply mock_target to exactly one replacement")
            replacement = call.args[0]
            if isinstance(replacement, ast.Call) and self.source.qualified(replacement.func) in {
                "unittest.mock.patch",
                "unittest.mock.patch.object",
            }:
                errors = self.autospecced_patch(
                    replacement, target, bound=self.bound_replacement(marker)
                )
                self.result(target, call.lineno, "replacement", errors)
                return True
            real = self.sources.definition(target)
            binding = "function"
            if isinstance(replacement, ast.Call):
                descriptor = self.source.qualified(replacement.func).removeprefix("builtins.")
                if (
                    descriptor in {"staticmethod", "classmethod"}
                    and len(replacement.args) == 1
                    and not replacement.keywords
                ):
                    if self.uses_rebound_names(replacement, [replacement.func]):
                        raise Incomplete("Descriptor constructor has an unresolved binding")
                    binding = descriptor
                    replacement = replacement.args[0]
            if not isinstance(replacement, ast.Lambda):
                raise Incomplete(
                    "Dynamic replacement needs a separately registered named definition; "
                    "its interface is not inferred from Mock/spec or its target"
                )
            if isinstance(real.node, ast.ClassDef):
                errors = [issue("target-kind", "Lambda mock targets a class", call.lineno)]
            else:
                bound = self.bound_replacement(marker)
                expected = self.sources.callable(real, bound=bound)
                actual = Member("callable", signatures=[signature(replacement, binding)])
                if binding == "classmethod":
                    actual.receiver_keyword = receiver_keyword(replacement.args)
                errors = compare_member("_mock_lambda", expected, actual, call.lineno)
            self.result(target, call.lineno, "replacement", errors)
        except (Incomplete, OSError, SyntaxError, UnicodeError) as error:
            self.result(
                target,
                call.lineno,
                "replacement",
                [issue("unverified-interface", str(error), call.lineno, True)],
            )
        return True

    @staticmethod
    def namespace_methods(value: Value, expected: Shape) -> dict[str, Member]:
        """Return the requested operations that SimpleNamespace provides on its type."""
        if value.kind != "types.SimpleNamespace":
            return {}
        return {
            name: Member(
                "callable",
                signatures=[
                    {
                        "binding": "method",
                        "async": False,
                        "generator": False,
                        "parameters": [(arg, "positional-only", "required") for arg in parameters],
                    }
                ],
            )
            for name, parameters in NAMESPACE_METHODS.items()
            if name in expected.members and expected.members[name].kind == "callable"
        }

    def instance(
        self,
        value: Value,
        target: str,
        line: int,
        *,
        allow_extra: bool = False,
        members_only: bool = False,
        selected: tuple[str, ...] | None = None,
    ) -> list[dict]:
        expected_definition = self.sources.definition(target)
        if selected is not None and value.state is not None:
            return self.selected_members(value, expected_definition, selected, line)
        expected = self.shape(
            expected_definition, members_only=members_only, include_type_checking=True
        )
        if value.state is None or value.kind == "function":
            return [
                issue(
                    "unverified-state",
                    "No statically tracked namespace or bypassed-constructor instance",
                    line,
                    True,
                )
            ]
        state = value.state
        errors = [
            issue("unverified-state", msg, line, True)
            for msg in dict.fromkeys(state.unknown + expected.unknown)
        ]
        available = self.namespace_methods(value, expected)
        if not members_only:
            for name, actual in available.items():
                errors.extend(compare_member(name, expected.members[name], actual, line))
        if state.definition:
            actual_shape = self.shape(state.definition, members_only=members_only)
            if not members_only and (
                state.definition.source.path,
                state.definition.node.lineno,
            ) != (
                expected_definition.source.path,
                expected_definition.node.lineno,
            ):
                errors.extend(compare_shapes(expected, actual_shape, line))
            available = {
                name: member
                for name, member in actual_shape.members.items()
                if member.default or member.kind in {"callable", "property"}
            }
            if members_only:
                errors.extend(
                    issue("unverified-state", msg, line, True)
                    for msg in actual_shape.unknown
                    if msg not in expected.unknown
                )
                if not allow_extra:
                    errors.extend(
                        issue("extra-member", name, line)
                        for name in available.keys() - expected.members.keys() - state.fields.keys()
                    )
        if members_only and not allow_extra and not expected.skipped_bases:
            for name in sorted(state.possible - state.fields.keys() - expected.members.keys()):
                errors.append(issue("unverified-extra-member", name, line, True))
        for name, member in expected.members.items():
            if (
                not members_only
                and name in IMPLICIT_METHODS
                and member.kind == "callable"
                and name in available
                and name in state.possible
                and name not in state.fields
            ):
                errors.append(
                    issue("unverified-callable", f"{name}: possible instance override", line, True)
                )
            written = expected.initializer_fields.get(name)
            requires_storage = written is not None and not written.conditional
            uncertain = name in expected.uncertain_fields and (
                name in available or not member.default
            )
            provided = available.get(name)
            if (
                requires_storage
                and provided is not None
                and provided.kind == "property"
                and any(sig["binding"] == "property-set" for sig in provided.signatures)
            ):
                # The setter can store the value under a different name.
                requires_storage = False
                uncertain = True
            if name == "__init__" or (
                not requires_storage and not uncertain and (name in available or member.conditional)
            ):
                continue
            if name not in state.fields:
                code = (
                    "possibly-uninitialized" if name in state.possible else "missing-initialization"
                )
                if state.unknown or uncertain or expected.initializer_unknown:
                    code = "unverified-initialization"
                errors.append(issue(code, name, line, code == "unverified-initialization"))
        for name, supplied in state.fields.items():
            if name not in expected.members:
                if (
                    not allow_extra
                    and not expected.skipped_bases
                    and not (expected.initializer_unknown and name in expected.inherited_fields)
                ):
                    if members_only and (state.unknown or expected.initializer_unknown):
                        errors.append(issue("unverified-extra-member", name, line, True))
                    else:
                        errors.append(issue("extra-member", name, line))
                continue
            if members_only:
                continue
            member = expected.members[name]
            if (
                name in IMPLICIT_METHODS
                and member.kind == "callable"
                and (name not in available or available[name].kind != "callable")
            ):
                if (
                    value.kind in MOCK_CONSTRUCTORS
                    and name not in MOCK_INSTANCE_METHODS
                    and supplied.kind not in MOCK_CONSTRUCTORS
                ):
                    # Mock can bind a function to its dynamic class and supply the receiver.
                    errors.append(
                        issue("unverified-callable", f"{name}: dynamic Mock binding", line, True)
                    )
                    continue
                errors.append(
                    issue(
                        "missing-special-method",
                        f"{name}: implicit calls require a method on the type",
                        line,
                        bool(state.unknown),
                    )
                )
            supplied_state = supplied.state
            if (
                member.kind == "callable"
                and member.signatures
                and all(sig["binding"] == "method" for sig in member.signatures)
                and (
                    not state.unknown
                    or (value.kind in MOCK_CONSTRUCTORS and state.unknown == [DYNAMIC_MOCK_MEMBERS])
                )
                and supplied_state is not None
                and supplied_state.callable_member is not None
                and set(supplied_state.unknown) <= {DYNAMIC_MOCK_MEMBERS}
            ):
                # Functions installed on an instance receive only the caller's
                # arguments. The declared method signature already omits self.
                bound = replace(
                    member,
                    signatures=[{**sig, "binding": "function"} for sig in member.signatures],
                )
                errors.extend(compare_member(name, bound, supplied_state.callable_member, line))
                continue
            if member.kind not in {"attribute", "class-attribute"}:
                errors.append(
                    issue(
                        "unverified-callable",
                        f"{name}: supplied callable/descriptor needs a named definition",
                        line,
                        True,
                    )
                )
                continue
        return errors

    def selected_members(
        self, value: Value, definition: Definition, selected: tuple[str, ...], line: int
    ) -> list[dict]:
        expected = class_shape(
            definition, self.sources, members_only=True, include_type_checking=True
        )
        state = value.state
        assert state is not None
        unknown = set(state.unknown)
        if value.kind in MOCK_CONSTRUCTORS:
            unknown.discard(DYNAMIC_MOCK_MEMBERS)
        available = state.fields.keys() | self.namespace_methods(value, expected).keys()
        if state.definition:
            actual = class_shape(state.definition, self.sources, members_only=True)
            available = available | {
                name
                for name, member in actual.members.items()
                if member.default or member.kind in {"callable", "property"}
            }
            if "__getattribute__" in actual.members or (
                "__getattr__" in actual.members and any(name not in available for name in selected)
            ):
                unknown.add("Custom attribute lookup on the supplied instance")
        errors = [issue("unverified-state", message, line, True) for message in sorted(unknown)]
        for name in selected:
            if name not in expected.members:
                if expected.skipped_bases:
                    self.skipped_bases.update(expected.skipped_bases)
                elif expected.initializer_unknown:
                    errors.append(issue("unverified-target-member", name, line, True))
                else:
                    errors.append(issue("unknown-target-member", name, line))
            elif name not in available:
                code = (
                    "possibly-uninitialized" if name in state.possible else "missing-initialization"
                )
                if unknown:
                    code = "unverified-initialization"
                errors.append(issue(code, name, line, bool(unknown)))
        return errors

    def record_replacement(self, owner: ast.expr, name: str, env: dict[str, Value]) -> None:
        alias = env.get(owner.id) if isinstance(owner, ast.Name) else None
        root = (
            alias.imported_name if alias and alias.imported_name else self.source.qualified(owner)
        )
        self.replaced_members.add(f"{root}.{name}")

    def store_attribute(
        self, instance: Value, name: str, value: Value, env: dict[str, Value], line: int
    ) -> None:
        owner = self.mutation_owner(instance, env, line)
        if owner is not None:
            if owner.spec_set is not None and name not in owner.spec_set:
                owner.unknown.append(f"Mock spec_set excludes field {name!r} at line {line}")
                return
            owner.fields[name] = value
        elif value.captures or value.origins:
            # A setter can invoke or retain a callback even if its local name
            # is rebound before the checkpoint.
            origins = self.combine_references([value], env).origins
            self.invalidate_origins(origins, env, f"Unresolved setter at line {line}")

    def assignment(
        self, target: ast.AST, value: Value, env: dict[str, Value], source: ast.AST | None = None
    ) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, ast.Attribute):
            self.record_replacement(target.value, target.attr, env)
            instance = self.expression(target.value, env)
            if (
                target.attr == "side_effect"
                and isinstance(source, ast.Constant)
                and source.value is None
                and instance.mock_site is not None
                and instance.state is not None
                and instance.state.unknown == [DYNAMIC_MOCK_MEMBERS]
            ):
                # Clearing a standard wrapper affects its aliases, but leaves the
                # shared function and independently constructed wrappers intact.
                instance = replace(instance, origins=frozenset({instance.mock_site}))
            self.store_attribute(instance, target.attr, value, env, target.lineno)
        elif isinstance(target, ast.Subscript):
            self.invalidate_origins(
                self.expression(target.value, env).origins,
                env,
                f"Unresolved subscript assignment at line {target.lineno}",
            )

    def effects(self, expression: ast.AST, env: dict[str, Value]) -> None:
        """Apply effects and checkpoints in evaluation order within an expression."""
        nodes = list(eager_nodes(expression))
        # Short-circuiting and conditional expressions can skip calls.
        conditional_calls = {
            call
            for operator in nodes
            if isinstance(operator, (ast.BoolOp, ast.IfExp))
            for operand in (
                operator.values[1:]
                if isinstance(operator, ast.BoolOp)
                else (operator.body, operator.orelse)
            )
            for call in eager_nodes(operand)
            if isinstance(call, ast.Call)
        }
        assignments = [node for node in nodes if isinstance(node, ast.NamedExpr)]
        # Track a single alias in an eager expression with a known source value.
        track_alias = len(assignments) == 1 and not any(
            isinstance(node, (ast.Assert, ast.BoolOp, ast.Call, ast.IfExp, ast.comprehension))
            or (isinstance(node, ast.Compare) and len(node.comparators) > 1)
            for node in nodes
        )
        possible_alias = (
            self.referenced_value(expression, env) if assignments and not track_alias else Value()
        )
        for node in nodes:
            if isinstance(node, ast.NamedExpr):
                if track_alias:
                    value = self.expression(node.value, env)
                else:
                    # Short-circuiting or a comprehension can leave the old
                    # binding in place or take an alias from an enclosing iterable.
                    previous = env.get(node.target.id, Value())
                    value = Value(
                        origins=possible_alias.origins | previous.origins,
                        captures=possible_alias.captures | previous.captures,
                    )
                self.assignment(node.target, value, env)
            if not isinstance(node, ast.Call):
                continue
            name = self.source.qualified(node.func)
            if name.rpartition(".")[2] in {"setattr", "delattr"} and node.args:
                owner = node.args[0]
                if isinstance(owner, ast.Constant) and isinstance(owner.value, str):
                    self.replaced_members.add(owner.value)
                elif len(node.args) >= 2:
                    attr = node.args[1]
                    if isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                        self.record_replacement(owner, attr.value, env)
            if name == MARKERS + ".verify_instance":
                if id(node) not in self.handled:
                    self.instance_registration(node, env)
            elif (
                isinstance(node.func, ast.Name)
                and node.func.id in env
                and env[node.func.id].kind == "local-class"
                and not node.args
                and not node.keywords
            ):
                # Calling a constructor alone does not read a property or
                # iterate the result. Keep its captures for later uses.
                continue
            elif self.mock_callback(node, env) is not None:
                # Constructing the mock stores the side effect for a later
                # invocation. It does not call or modify that function.
                for keyword in node.keywords:
                    if keyword.arg == "return_value":
                        self.invalidate_origins(
                            self.referenced_value(keyword.value, env).origins,
                            env,
                            f"Unresolved call effects at line {node.lineno}",
                        )
            elif (
                name == MARKERS + ".mock_target"
                or self.marked_lambda(node) is not None
                or (
                    name == "types.SimpleNamespace"
                    and not self.uses_rebound_names(node, [node.func])
                )
                or self.is_namespace_read(node, env)
            ):
                continue
            elif (
                name == "setattr"
                and node not in conditional_calls
                and len(node.args) == 3
                and not node.keywords
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and not self.uses_rebound_names(node, [node.func])
            ):
                self.store_attribute(
                    self.expression(node.args[0], env),
                    node.args[1].value,
                    self.expression(node.args[2], env),
                    env,
                    node.lineno,
                )
            else:
                self.invalidate_origins(
                    self.referenced_value(node, env).origins,
                    env,
                    f"Unresolved call effects at line {node.lineno}",
                )

    def block(self, body: list[ast.stmt], env: dict[str, Value]) -> bool:
        """Track statements and report whether execution can reach the end of the block."""
        for statement in body:
            if isinstance(statement, DEFINITIONS):
                registered_callable = None
                for decorator in statement.decorator_list:
                    self.effects(decorator, env)
                    if (
                        isinstance(decorator, ast.Call)
                        and self.source.qualified(decorator.func) == MARKERS + ".mock_target"
                    ):
                        target = "<unresolved>"
                        try:
                            target = self.target(decorator, 0)
                            real = self.sources.definition(target)
                            if isinstance(statement, ast.ClassDef):
                                if self.bound_replacement(decorator):
                                    raise Incomplete("bound=True requires an instance method")
                                errors = compare_shapes(
                                    self.shape(real, include_type_checking=True),
                                    self.shape(Definition(self.source, statement)),
                                    statement.lineno,
                                )
                            elif isinstance(real.node, ast.ClassDef):
                                errors = [
                                    issue(
                                        "target-kind",
                                        "Function mock targets a class",
                                        statement.lineno,
                                    )
                                ]
                            else:
                                expected = self.sources.callable(
                                    real, bound=self.bound_replacement(decorator)
                                )
                                actual = callable_members(body, self.source, False).get(
                                    statement.name
                                )
                                if expected is None or actual is None:
                                    raise Incomplete(
                                        "Register the owning class for method comparison"
                                    )
                                if not self.uses_rebound_names(statement, [decorator.func]):
                                    registered_callable = actual
                                errors = compare_member(
                                    statement.name,
                                    expected,
                                    actual,
                                    statement.lineno,
                                )
                            self.result(target, decorator.lineno, "definition", errors)
                        except (Incomplete, OSError, SyntaxError, UnicodeError) as error:
                            self.result(
                                target,
                                decorator.lineno,
                                "definition",
                                [issue("unverified-interface", str(error), decorator.lineno, True)],
                            )
                if isinstance(statement, ast.ClassDef):
                    # Class bodies execute eagerly in their own namespace and
                    # can mutate objects from the enclosing scope.
                    self.invalidate_origins(
                        self.referenced_value(statement, env).origins,
                        env,
                        f"Unresolved class-body effects at line {statement.lineno}",
                    )
                    self.block(statement.body, copy.deepcopy(env))
                    value = Value(
                        kind="local-class", captures=self.implicit_captures(statement, env)
                    )
                else:
                    for default in (*statement.args.defaults, *statement.args.kw_defaults):
                        if default is not None:
                            self.effects(default, env)
                    # A deferred body cannot use instance state from definition time.
                    outer_members = self.replaced_members
                    self.replaced_members = outer_members.copy()
                    self.block(statement.body, {})
                    self.replaced_members = outer_members
                    value = self.deferred_function(statement, env)
                    if registered_callable is not None:
                        value.state = State(callable_member=registered_callable)
                        value.kind = "function"
                        value.origins |= {id(statement)}
                for decorator in reversed(statement.decorator_list):
                    if isinstance(decorator, ast.Call):
                        reference = decorator.func
                        only_wraps = self.source.qualified(reference) == MARKERS + ".mock_target"
                    else:
                        reference = decorator
                        only_wraps = self.source.qualified(reference).removeprefix("builtins.") in {
                            "staticmethod",
                            "classmethod",
                            "property",
                            *CONTEXT_MANAGERS,
                        }
                    if only_wraps and not self.uses_rebound_names(statement, [reference]):
                        continue
                    self.invalidate_origins(
                        self.referenced_value(decorator, env, argument=value).origins,
                        env,
                        f"Unresolved decorator effects at line {decorator.lineno}",
                    )
                env[statement.name] = value
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                if isinstance(statement, ast.AnnAssign) and statement.value is None:
                    continue
                if statement.value is not None:
                    self.effects(statement.value, env)
                value_node = statement.value
                if isinstance(value_node, ast.NamedExpr):
                    value_node = value_node.target
                value = self.expression(value_node, env)
                targets = (
                    statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                )
                values = {id(statement.value): value}
                assignments = []
                for target in targets:
                    for leaf, supplied in assignment_leaves(target, statement.value):
                        if id(supplied) not in values:
                            values[id(supplied)] = self.expression(supplied, env)
                        assignments.append((leaf, values[id(supplied)], supplied))
                # All RHS values are evaluated before any target is assigned,
                # including swaps and chained assignments to shared objects.
                for target, supplied_value, supplied in assignments:
                    self.assignment(target, supplied_value, env, supplied)
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                self.effects(statement.value, env)
            elif isinstance(statement, ast.If):
                self.effects(statement.test, env)
                # An identity comparison with a literal cannot invoke __bool__
                # or user-defined comparison hooks.
                test = statement.test
                safe_test = isinstance(test, ast.Constant) or (
                    isinstance(test, ast.Compare)
                    and len(test.ops) == 1
                    and isinstance(test.ops[0], (ast.Is, ast.IsNot))
                    and isinstance(test.left, ast.Name)
                    and isinstance(test.comparators[0], ast.Constant)
                )
                left, right = copy.deepcopy(env), copy.deepcopy(env)
                left_continues = self.block(statement.body, left)
                right_continues = self.block(statement.orelse, right)
                if not (left_continues or right_continues):
                    return False
                if left_continues != right_continues:
                    env.clear()
                    env.update(left if left_continues else right)
                    continue
                merged = {}
                for name in env.keys() | left.keys() | right.keys():
                    a, b = left.get(name, Value()), right.get(name, Value())
                    if safe_test and _same_callback(a, b):
                        env[name] = a
                        continue
                    value = Value(origins=a.origins | b.origins, captures=a.captures | b.captures)
                    if a.state is not None and b.state is not None:
                        key = (id(a.state), id(b.state))
                        if key in merged:
                            env[name] = merged[key]
                            continue
                        state = State(definition=a.state.definition)
                        specs = [s.spec_set for s in (a.state, b.state) if s.spec_set is not None]
                        if specs:
                            state.spec_set = frozenset.intersection(*specs)
                        state.possible = (
                            set(a.state.fields)
                            | set(b.state.fields)
                            | a.state.possible
                            | b.state.possible
                        )
                        state.unknown = list(dict.fromkeys(a.state.unknown + b.state.unknown))
                        # A callback stored on only one path is still reachable
                        # through its owner, even after rebinding the callback.
                        conditional = []
                        for branch, other in ((a.state, b.state), (b.state, a.state)):
                            if branch.conditional_refs is not None:
                                conditional.append(branch.conditional_refs)
                            conditional.extend(
                                branch.fields[field]
                                for field in branch.fields.keys() - other.fields.keys()
                            )
                        if conditional:
                            state.conditional_refs = self.combine_references(conditional, env)
                        if a.kind != b.kind or a.state.definition != b.state.definition:
                            state.unknown.append("Branches construct different instance classes")
                        for field_name in a.state.fields.keys() & b.state.fields.keys():
                            av, bv = a.state.fields[field_name], b.state.fields[field_name]
                            state.fields[field_name] = (
                                av
                                if av is bv or (safe_test and _same_callback(av, bv))
                                else Value(
                                    origins=av.origins | bv.origins,
                                    captures=av.captures | bv.captures,
                                )
                            )
                        value.state = state
                        value.kind = a.kind if a.kind == b.kind else UNKNOWN
                        merged[key] = value
                    env[name] = value
            elif isinstance(statement, ast.Delete):
                for target in statement.targets:
                    if isinstance(target, ast.Attribute):
                        self.record_replacement(target.value, target.attr, env)
                        state = self.mutation_owner(
                            self.expression(target.value, env), env, statement.lineno
                        )
                        if state:
                            state.fields.pop(target.attr, None)
                    elif isinstance(target, ast.Name):
                        env.pop(target.id, None)
                    elif isinstance(target, ast.Subscript):
                        self.invalidate_origins(
                            self.expression(target.value, env).origins,
                            env,
                            f"Unresolved subscript deletion at line {statement.lineno}",
                        )
            elif isinstance(statement, UNSUPPORTED_BLOCKS):
                reason = f"Unsupported control flow at line {statement.lineno}"
                for value in reachable_values(env.values()):
                    if value.state is not None and reason not in value.state.unknown:
                        value.state.unknown.append(reason)
                # Discovery still visits markers inside unsupported regions.
                self.context.append(reason)
                for field_name in ("body", "orelse", "finalbody"):
                    self.block(getattr(statement, field_name, []), copy.deepcopy(env))
                for handler in getattr(statement, "handlers", []):
                    self.block(handler.body, copy.deepcopy(env))
                self.context.pop()
            elif isinstance(statement, ast.Assert):
                self.effects(statement, env)
            elif isinstance(statement, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                self.effects(statement, env)
                # Remaining markers are discovered as unsupported, never as successful checks.
                return False
            elif not isinstance(statement, (ast.Import, ast.ImportFrom, ast.Pass)):
                self.effects(statement, env)
                for value in env.values():
                    if value.state:
                        value.state.unknown.append(
                            f"Unsupported statement at line {statement.lineno}"
                        )
        return True

    def analyze(self) -> list[dict]:
        for node in ast.walk(self.source.tree):
            if isinstance(node, ast.Import):
                unsupported = any(
                    alias.name.removeprefix("tests.") == MARKERS
                    and (alias.name != MARKERS or node not in self.source.tree.body)
                    for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                module = self.source.import_module(node)
                prefix = module.removeprefix("tests.")
                imports_markers = prefix == MARKERS or any(
                    f"{prefix}.{alias.name}" == MARKERS for alias in node.names
                )
                unsupported = imports_markers and (
                    node.level
                    or prefix != module
                    or node not in self.source.tree.body
                    or any(alias.name == "*" for alias in node.names)
                )
            else:
                continue
            if unsupported:
                self.result(
                    "<unresolved>",
                    node.lineno,
                    "registration",
                    [
                        issue(
                            "unverified-registration",
                            "Use explicit absolute imports for markers at module scope",
                            node.lineno,
                            True,
                        )
                    ],
                )
        self.block(self.source.tree.body, {})
        for node in ast.walk(self.source.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Call):
                if id(node.func) not in self.handled:
                    self.inline_registration(node)
        for node in ast.walk(self.source.tree):
            if (
                isinstance(node, ast.Call)
                and self.source.qualified(node.func)
                in {MARKERS + ".mock_target", MARKERS + ".verify_instance"}
                and id(node) not in self.handled
            ):
                target = "<unresolved>"
                message = "Registration occurs outside supported eager initialization flow"
                try:
                    target = self.target(
                        node,
                        1
                        if self.source.qualified(node.func) == MARKERS + ".verify_instance"
                        else 0,
                    )
                except Incomplete as error:
                    message = str(error)
                self.result(
                    target,
                    node.lineno,
                    "registration",
                    [
                        issue(
                            "unverified-registration",
                            message,
                            node.lineno,
                            True,
                        )
                    ],
                )
        return self.results


def check(
    root: Path,
    paths: list[Path],
    search_paths: list[Path] | None = None,
) -> dict:
    root = root.resolve()
    sources = Sources([root, root / "tests", *(search_paths or [])])
    results = []
    failures = []
    for path in sorted(set(p.resolve() for p in paths)):
        try:
            text = path.read_text()
            if "interface_checks" not in text:
                continue
            parts = path.relative_to(root).with_suffix("").parts
            module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            results.extend(Analyzer(sources.read(path, module), sources).analyze())
        except (OSError, UnicodeError, SyntaxError, ValueError) as error:
            line = 1
            message = str(error).replace(f"{root}{os.sep}", "")
            if isinstance(error, SyntaxError):
                line = error.lineno or 1
                message = error.msg
            failures.append(
                {
                    "path": Path(os.path.relpath(path, root)).as_posix(),
                    "line": line,
                    "message": message,
                }
            )
    for result in results:
        result["path"] = Path(result["path"]).relative_to(root).as_posix()
    counts = {
        status: sum(r["status"] == status for r in results)
        for status in ("matched", "mismatched", "unverified", "skipped")
    }
    return {
        "tool": "static-mock-interfaces",
        "verification": "ast-only",
        "registrations": len(results),
        "counts": counts,
        "results": results,
        "analysis_errors": failures,
    }


def check_status(report: dict) -> int:
    """Distinguish mismatches from incomplete verification for either entry point."""
    if (
        report["analysis_errors"]
        or report["counts"]["unverified"]
        or any(not r["complete"] for r in report["results"])
    ):
        return 2
    return int(bool(report["counts"]["mismatched"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Test files/directories; default: all tests (also on production-only changes)",
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--search-path", action="append", type=Path, default=[])
    parser.add_argument("--report", type=Path, default=Path("mock_interface_report.json"))
    args = parser.parse_args()
    paths = []
    for entry in args.paths or [Path("tests")]:
        entry = entry if entry.is_absolute() else args.root / entry
        paths.extend(entry.rglob("*.py") if entry.is_dir() else [entry])
    report = check(args.root, paths, args.search_path)
    check_exit_code = check_status(report)
    report["check_exit_code"] = check_exit_code
    report["exit_code"] = check_exit_code
    print(f"Verification: {report['verification']}")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    for result in report["results"]:
        print(f"{result['path']}:{result['line']}: {result['status']} {result['target']}")
        for diagnostic in result["diagnostics"]:
            print(f"  [{diagnostic['code']}] {diagnostic['message']}")
        for skipped in result.get("skipped_checks", []):
            print(f"  [skipped] {skipped['member']}: {skipped['reason']}")
    for error in report["analysis_errors"]:
        print(f"Analysis error: {error['path']}: {error['message']}", file=sys.stderr)
    print(
        f"Checked {report['registrations']} registrations: {report['counts']}. Report: {args.report.resolve()}"
    )
    if not report["registrations"]:
        print("No registered interfaces were verified. Add markers in test code to opt in.")
    return check_exit_code


if __name__ == "__main__":
    raise SystemExit(main())
