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
"""Reject direct MPIPoolExecutor calls in Python unit tests."""

from __future__ import annotations

import ast
import pathlib
import sys
from collections.abc import Callable
from typing import Any

_MPI_FUTURES_MODULES = frozenset({"mpi4py.futures", "mpi4py.futures.pool"})
_IMPORT_KINDS = {
    "mpi4py": "mpi4py",
    "mpi4py.futures": "futures",
    "mpi4py.futures.pool": "pool",
}
_MPI_KINDS = frozenset({"mpi4py", "futures", "pool", "constructor"})
_COMPREHENSION_NODES = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_TRY_STAR: Any = getattr(ast, "TryStar", None)
_MESSAGE = (
    "Use `tensorrt_llm.executor.mpi_session.create_mpi_pool_executor()` "
    "instead of calling `MPIPoolExecutor` directly."
)


class _Scope:
    def __init__(
        self,
        kind: str,
        bindings: dict[str, set[str]] | None = None,
        globals_: set[str] | None = None,
        nonlocals_: set[str] | None = None,
    ) -> None:
        self.kind = kind
        self.bindings: dict[str, set[str]] = {} if bindings is None else bindings
        self.globals_: set[str] = set() if globals_ is None else globals_
        self.nonlocals_: set[str] = set() if nonlocals_ is None else nonlocals_


def _resolve_attr_chain(node: ast.expr) -> tuple[str, ...] | None:
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if not isinstance(cur, ast.Name):
        return None
    attrs.append(cur.id)
    attrs.reverse()
    return tuple(attrs)


def _expr_mpi_kinds(expr: ast.expr, lookup: Callable[[str], set[str]]) -> set[str]:
    chain = _resolve_attr_chain(expr)
    if chain is None:
        return set()
    base = lookup(chain[0])
    if not base:
        return set()
    if len(chain) == 1:
        return base & _MPI_KINDS
    result: set[str] = set()
    if len(chain) == 2:
        if "mpi4py" in base and chain[1] == "futures":
            result.add("futures")
        if "futures" in base and chain[1] == "pool":
            result.add("pool")
        if (base & {"futures", "pool"}) and chain[1] == "MPIPoolExecutor":
            result.add("constructor")
    elif len(chain) == 3:
        if "mpi4py" in base and chain[1:] == ("futures", "pool"):
            result.add("pool")
        if ("mpi4py" in base and chain[1:] == ("futures", "MPIPoolExecutor")) or (
            "futures" in base and chain[1:] == ("pool", "MPIPoolExecutor")
        ):
            result.add("constructor")
    elif len(chain) == 4:
        if "mpi4py" in base and chain[1:] == ("futures", "pool", "MPIPoolExecutor"):
            result.add("constructor")
    return result


def _add_binding(bindings: dict[str, set[str]], name: str, kind: str) -> None:
    bindings.setdefault(name, set()).add(kind)


def _clone_bindings(bindings: dict[str, set[str]]) -> dict[str, set[str]]:
    return {name: set(kinds) for name, kinds in bindings.items()}


def _iter_import_bindings(node: ast.Import | ast.ImportFrom) -> list[tuple[str, str]]:
    if isinstance(node, ast.Import):
        return [
            (alias.asname, _IMPORT_KINDS.get(alias.name, "other"))
            if alias.asname
            else (
                (top := alias.name.split(".", 1)[0]),
                "mpi4py" if top == "mpi4py" else "other",
            )
            for alias in node.names
        ]
    pairs: list[tuple[str, str]] = []
    if node.level == 0 and node.module in _MPI_FUTURES_MODULES:
        for alias in node.names:
            if alias.name == "*":
                pairs.append(("MPIPoolExecutor", "constructor"))
            elif alias.name == "MPIPoolExecutor":
                pairs.append((alias.asname or alias.name, "constructor"))
            elif node.module == "mpi4py.futures" and alias.name == "pool":
                pairs.append((alias.asname or alias.name, "pool"))
            else:
                pairs.append((alias.asname or alias.name, "other"))
    elif node.level == 0 and node.module == "mpi4py":
        for alias in node.names:
            if alias.name == "futures":
                pairs.append((alias.asname or alias.name, "futures"))
            elif alias.name != "*":
                pairs.append((alias.asname or alias.name, "other"))
    else:
        for alias in node.names:
            if alias.name != "*":
                pairs.append((alias.asname or alias.name, "other"))
    return pairs


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)


def _collect_pattern_names(pattern: ast.AST, out: set[str]) -> None:
    if sys.version_info < (3, 10):
        return
    stack: list[ast.AST] = [pattern]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name is not None:
            out.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            out.add(node.rest)
        stack.extend(ast.iter_child_nodes(node))


def _iter_assigned_targets(
    target: ast.expr, value: ast.expr | None
) -> list[tuple[str, ast.expr | None]]:
    if isinstance(target, ast.Name):
        return [(target.id, value)]
    if (
        isinstance(target, (ast.Tuple, ast.List))
        and isinstance(value, (ast.Tuple, ast.List))
        and len(target.elts) == len(value.elts)
        and not any(isinstance(elt, ast.Starred) for elt in (*target.elts, *value.elts))
    ):
        return [
            pair
            for t_elt, v_elt in zip(target.elts, value.elts)
            for pair in _iter_assigned_targets(t_elt, v_elt)
        ]
    names: set[str] = set()
    _collect_target_names(target, names)
    return [(name, None) for name in names]


def _arg_names(args: ast.arguments) -> tuple[str, ...]:
    names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return tuple(names)


def _function_header_exprs(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    exprs: list[ast.AST] = list(node.decorator_list)
    exprs.extend(expr for expr in (*node.args.defaults, *node.args.kw_defaults) if expr is not None)
    for arg in (
        *node.args.posonlyargs,
        *node.args.args,
        *node.args.kwonlyargs,
        node.args.vararg,
        node.args.kwarg,
    ):
        if arg is not None and arg.annotation is not None:
            exprs.append(arg.annotation)
    if node.returns is not None:
        exprs.append(node.returns)
    return exprs


def _collect_scope_info(
    stmts: list[ast.stmt],
    param_names: tuple[str, ...] = (),
) -> tuple[
    dict[str, set[str]],
    set[str],
    set[str],
    list[tuple[str, ast.expr]],
    dict[str, set[str]],
    dict[str, set[str]],
]:
    raw_bindings: dict[str, set[str]] = {name: {"other"} for name in param_names}
    globals_: set[str] = set()
    nonlocals_: set[str] = set()
    assign_exprs: list[tuple[str, ast.expr]] = []

    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Global):
            globals_.update(node.names)
            continue
        if isinstance(node, ast.Nonlocal):
            nonlocals_.update(node.names)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for name, kind in _iter_import_bindings(node):
                _add_binding(raw_bindings, name, kind)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _add_binding(raw_bindings, node.name, "other")
            stack.extend(_function_header_exprs(node))
            continue
        if isinstance(node, ast.ClassDef):
            _add_binding(raw_bindings, node.name, "other")
            stack.extend((*node.decorator_list, *node.bases, *node.keywords))
            continue
        if isinstance(node, ast.Lambda):
            stack.extend(e for e in (*node.args.defaults, *node.args.kw_defaults) if e is not None)
            continue
        if isinstance(node, _COMPREHENSION_NODES):
            walrus_stack: list[ast.AST] = list(ast.iter_child_nodes(node))
            while walrus_stack:
                sub = walrus_stack.pop()
                if isinstance(sub, ast.Lambda):
                    continue
                if isinstance(sub, ast.NamedExpr):
                    _add_binding(raw_bindings, sub.target.id, "other")
                    assign_exprs.append((sub.target.id, sub.value))
                walrus_stack.extend(ast.iter_child_nodes(sub))
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _add_binding(raw_bindings, node.id, "other")
            continue
        if isinstance(node, ast.ExceptHandler) and node.name is not None:
            _add_binding(raw_bindings, node.name, "other")
        elif sys.version_info >= (3, 10) and isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name is not None:
                _add_binding(raw_bindings, node.name, "other")
        elif sys.version_info >= (3, 10) and isinstance(node, ast.MatchMapping):
            if node.rest is not None:
                _add_binding(raw_bindings, node.rest, "other")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name, rhs in _iter_assigned_targets(target, node.value):
                    if rhs is not None:
                        assign_exprs.append((name, rhs))
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.value is not None:
                assign_exprs.append((node.target.id, node.value))
        elif isinstance(node, ast.NamedExpr):
            assign_exprs.append((node.target.id, node.value))
        stack.extend(ast.iter_child_nodes(node))

    local_bindings: dict[str, set[str]] = {}
    global_bindings: dict[str, set[str]] = {}
    nonlocal_bindings: dict[str, set[str]] = {}
    for name, kinds in raw_bindings.items():
        if name in globals_:
            if mpi_kinds := kinds & _MPI_KINDS:
                global_bindings[name] = mpi_kinds
        elif name in nonlocals_:
            if mpi_kinds := kinds & _MPI_KINDS:
                nonlocal_bindings[name] = mpi_kinds
        else:
            local_bindings[name] = kinds
    return local_bindings, globals_, nonlocals_, assign_exprs, global_bindings, nonlocal_bindings


def _collect_nested_global_mpi_imports(
    stmts: list[ast.stmt], module_bindings: dict[str, set[str]]
) -> None:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _, _, _, _, global_bindings, _ = _collect_scope_info(node.body)
            for name, kinds in global_bindings.items():
                module_bindings.setdefault(name, set()).update(kinds)
            stack.extend(node.body)
        elif not isinstance(node, ast.Lambda):
            stack.extend(ast.iter_child_nodes(node))


def _collect_class_declarations(stmts: list[ast.stmt]) -> tuple[set[str], set[str]]:
    globals_: set[str] = set()
    nonlocals_: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Global):
            globals_.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            nonlocals_.update(node.names)
        elif not isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
                *_COMPREHENSION_NODES,
            ),
        ):
            stack.extend(ast.iter_child_nodes(node))
    return globals_, nonlocals_


class _MpiPoolCallVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self._scopes: list[_Scope] = []
        self.violations: list[tuple[int, int, str]] = []

    def _lookup_enclosing(self, name: str) -> set[str]:
        for scope in reversed(self._scopes[:-1]):
            if scope.kind == "class":
                continue
            if name in scope.globals_:
                return self._scopes[0].bindings.get(name, set())
            if name in scope.bindings:
                return scope.bindings[name]
        return set()

    def _lookup(self, name: str) -> set[str]:
        if not self._scopes:
            return set()
        current = self._scopes[-1]
        if name in current.globals_:
            return self._scopes[0].bindings.get(name, set())
        if name in current.bindings:
            return current.bindings[name]
        return self._lookup_enclosing(name)

    def _propagate_nonlocal(self, name: str, kinds: set[str]) -> None:
        for scope in reversed(self._scopes[:-1]):
            if scope.kind == "function" and name in scope.bindings:
                scope.bindings[name].update(kinds)
                return

    def _propagate_assignments(
        self, scope: _Scope, assign_exprs: list[tuple[str, ast.expr]]
    ) -> None:
        if not assign_exprs:
            return

        def resolve(name: str) -> set[str]:
            if name in scope.globals_:
                return self._scopes[0].bindings.get(name, set())
            if name in scope.bindings:
                return scope.bindings[name]
            return set() if scope.kind == "module" else self._lookup_enclosing(name)

        changed = True
        while changed:
            changed = False
            for name, expr in assign_exprs:
                kinds = _expr_mpi_kinds(expr, resolve)
                if not kinds:
                    continue
                if name in scope.globals_:
                    target = self._scopes[0].bindings.setdefault(name, set())
                elif name in scope.nonlocals_:
                    self._propagate_nonlocal(name, kinds)
                    continue
                else:
                    target = scope.bindings.setdefault(name, set())
                if not kinds.issubset(target):
                    target.update(kinds)
                    changed = True

    def _bind_in_class(self, scope: _Scope, name: str, kinds: set[str]) -> None:
        if name in scope.globals_:
            if mpi_kinds := kinds & _MPI_KINDS:
                self._scopes[0].bindings.setdefault(name, set()).update(mpi_kinds)
            return
        if name in scope.nonlocals_:
            if mpi_kinds := kinds & _MPI_KINDS:
                self._propagate_nonlocal(name, mpi_kinds)
            return
        scope.bindings[name] = set(kinds)

    def _bind_class_target_other(self, scope: _Scope, target: ast.AST) -> None:
        names: set[str] = set()
        _collect_target_names(target, names)
        for name in names:
            self._bind_in_class(scope, name, {"other"})

    def _merge_class_states(self, states: list[dict[str, set[str]]]) -> dict[str, set[str]]:
        all_names = set().union(*states)
        merged: dict[str, set[str]] = {}
        for name in all_names:
            kinds: set[str] = set()
            missing = False
            for state in states:
                if name in state:
                    kinds.update(state[name])
                else:
                    missing = True
            if missing:
                kinds.update(self._lookup_enclosing(name))
            merged[name] = kinds
        return merged

    def _run_class_branch(
        self, scope: _Scope, initial: dict[str, set[str]], stmts: list[ast.stmt]
    ) -> dict[str, set[str]]:
        scope.bindings = _clone_bindings(initial)
        for stmt in stmts:
            self._visit_class_stmt(stmt, scope)
        return scope.bindings

    def _visit_class_loop(
        self,
        scope: _Scope,
        body: list[ast.stmt],
        orelse: list[ast.stmt],
        target: ast.AST | None = None,
    ) -> None:
        base = _clone_bindings(scope.bindings)
        scope.bindings = _clone_bindings(base)
        if target is not None:
            self.visit(target)
            self._bind_class_target_other(scope, target)
        for sub in body:
            self._visit_class_stmt(sub, scope)
        after_loop = self._merge_class_states([base, scope.bindings])
        if orelse:
            orelse_state = self._run_class_branch(scope, after_loop, orelse)
            scope.bindings = self._merge_class_states([after_loop, orelse_state])
        else:
            scope.bindings = after_loop

    def _visit_class_stmt(self, stmt: ast.stmt, scope: _Scope) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for name, kind in _iter_import_bindings(stmt):
                self._bind_in_class(scope, name, {kind})
            return
        if isinstance(stmt, ast.Assign):
            self.visit(stmt.value)
            for target in stmt.targets:
                self.visit(target)
            resolved = [
                (
                    name,
                    (_expr_mpi_kinds(rhs, self._lookup) if rhs is not None else set()) or {"other"},
                )
                for target in stmt.targets
                for name, rhs in _iter_assigned_targets(target, stmt.value)
            ]
            for name, kinds in resolved:
                self._bind_in_class(scope, name, kinds)
            return
        if isinstance(stmt, ast.AnnAssign):
            self.visit(stmt.annotation)
            self.visit(stmt.target)
            if stmt.value is not None:
                self.visit(stmt.value)
                kinds = _expr_mpi_kinds(stmt.value, self._lookup) or {"other"}
                if isinstance(stmt.target, ast.Name):
                    self._bind_in_class(scope, stmt.target.id, kinds)
            return
        if isinstance(stmt, ast.AugAssign):
            self.visit(stmt.target)
            self.visit(stmt.value)
            if isinstance(stmt.target, ast.Name):
                self._bind_in_class(scope, stmt.target.id, {"other"})
            return
        if isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                self.visit(target)
                if (
                    isinstance(target, ast.Name)
                    and target.id not in scope.globals_
                    and target.id not in scope.nonlocals_
                ):
                    scope.bindings.pop(target.id, None)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            self.visit(stmt)
            self._bind_in_class(scope, stmt.name, {"other"})
            return
        if isinstance(stmt, ast.If):
            self.visit(stmt.test)
            base = _clone_bindings(scope.bindings)
            then_state = self._run_class_branch(scope, base, stmt.body)
            else_state = self._run_class_branch(scope, base, stmt.orelse) if stmt.orelse else base
            scope.bindings = self._merge_class_states([then_state, else_state])
            return
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self.visit(stmt.iter)
            self._visit_class_loop(scope, stmt.body, stmt.orelse, stmt.target)
            return
        if isinstance(stmt, ast.While):
            self.visit(stmt.test)
            self._visit_class_loop(scope, stmt.body, stmt.orelse)
            return
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self.visit(item.context_expr)
                if item.optional_vars is not None:
                    self.visit(item.optional_vars)
                    self._bind_class_target_other(scope, item.optional_vars)
            for sub in stmt.body:
                self._visit_class_stmt(sub, scope)
            return
        if isinstance(stmt, ast.Try) or (_TRY_STAR is not None and isinstance(stmt, _TRY_STAR)):
            base = _clone_bindings(scope.bindings)
            try_state = self._run_class_branch(scope, base, stmt.body)
            success_state = (
                self._run_class_branch(scope, try_state, stmt.orelse) if stmt.orelse else try_state
            )
            partial_try = self._merge_class_states([base, try_state])
            branch_states = [success_state]
            for handler in stmt.handlers:
                scope.bindings = _clone_bindings(partial_try)
                if handler.type is not None:
                    self.visit(handler.type)
                if handler.name is not None:
                    self._bind_in_class(scope, handler.name, {"other"})
                for sub in handler.body:
                    self._visit_class_stmt(sub, scope)
                branch_states.append(scope.bindings)
            scope.bindings = self._merge_class_states(branch_states)
            for sub in stmt.finalbody:
                self._visit_class_stmt(sub, scope)
            return
        if sys.version_info >= (3, 10) and isinstance(stmt, ast.Match):
            self.visit(stmt.subject)
            base = _clone_bindings(scope.bindings)
            case_states: list[dict[str, set[str]]] = []
            has_irrefutable = False
            for case in stmt.cases:
                scope.bindings = _clone_bindings(base)
                names: set[str] = set()
                _collect_pattern_names(case.pattern, names)
                for name in names:
                    self._bind_in_class(scope, name, {"other"})
                if case.guard is not None:
                    self.visit(case.guard)
                for sub in case.body:
                    self._visit_class_stmt(sub, scope)
                case_states.append(scope.bindings)
                if (
                    case.guard is None
                    and isinstance(case.pattern, ast.MatchAs)
                    and case.pattern.pattern is None
                ):
                    has_irrefutable = True
            if not has_irrefutable:
                case_states.append(base)
            scope.bindings = self._merge_class_states(case_states)
            return
        self.visit(stmt)

    def _visit_deferred_scope(
        self,
        scope_kind: str,
        body: list[ast.stmt],
        param_names: tuple[str, ...] = (),
    ) -> None:
        (
            bindings,
            globals_,
            nonlocals_,
            assign_exprs,
            global_bindings,
            nonlocal_bindings,
        ) = _collect_scope_info(body, param_names)
        if scope_kind == "module":
            _collect_nested_global_mpi_imports(body, bindings)
        scope = _Scope(
            kind=scope_kind,
            bindings=bindings,
            globals_=globals_,
            nonlocals_=nonlocals_,
        )
        self._scopes.append(scope)
        try:
            if scope_kind != "module":
                for name, kinds in global_bindings.items():
                    self._scopes[0].bindings.setdefault(name, set()).update(kinds)
                for name, kinds in nonlocal_bindings.items():
                    self._propagate_nonlocal(name, kinds)
            self._propagate_assignments(scope, assign_exprs)
            for stmt in body:
                self.visit(stmt)
        finally:
            self._scopes.pop()

    def visit_Module(self, node: ast.Module) -> None:
        self._visit_deferred_scope("module", node.body)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expr in _function_header_exprs(node):
            self.visit(expr)
        self._visit_deferred_scope("function", node.body, _arg_names(node.args))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)
        globals_, nonlocals_ = _collect_class_declarations(node.body)
        scope = _Scope(kind="class", globals_=globals_, nonlocals_=nonlocals_)
        self._scopes.append(scope)
        try:
            for stmt in node.body:
                self._visit_class_stmt(stmt, scope)
        finally:
            self._scopes.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expr in (*node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)
        self._scopes.append(
            _Scope(kind="function", bindings={name: {"other"} for name in _arg_names(node.args)})
        )
        try:
            self.visit(node.body)
        finally:
            self._scopes.pop()

    def _visit_comprehension(
        self, generators: list[ast.comprehension], body_nodes: tuple[ast.AST, ...]
    ) -> None:
        if not generators:
            for node in body_nodes:
                self.visit(node)
            return
        self.visit(generators[0].iter)
        target_names: set[str] = set()
        for gen in generators:
            _collect_target_names(gen.target, target_names)
        self._scopes.append(
            _Scope(kind="comprehension", bindings={name: {"other"} for name in target_names})
        )
        try:
            self.visit(generators[0].target)
            for if_expr in generators[0].ifs:
                self.visit(if_expr)
            for gen in generators[1:]:
                self.visit(gen.iter)
                self.visit(gen.target)
                for if_expr in gen.ifs:
                    self.visit(if_expr)
            for node in body_nodes:
                self.visit(node)
        finally:
            self._scopes.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, (node.key, node.value))

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        if self._scopes and self._scopes[-1].kind == "class":
            kinds = _expr_mpi_kinds(node.value, self._lookup) or {"other"}
            self._bind_in_class(self._scopes[-1], node.target.id, kinds)

    def visit_Call(self, node: ast.Call) -> None:
        if "constructor" in _expr_mpi_kinds(node.func, self._lookup):
            self.violations.append((node.lineno, node.col_offset, _MESSAGE))
        self.generic_visit(node)


def _check_file(path: pathlib.Path) -> list[tuple[int, str]]:
    try:
        source = path.read_text(encoding="utf-8")
    except OSError:
        return []

    if "MPIPoolExecutor" not in source:
        return []

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return []

    visitor = _MpiPoolCallVisitor()
    visitor.visit(tree)
    visitor.violations.sort()
    return [(lineno, message) for lineno, _col, message in visitor.violations]


def main(argv: list[str]) -> int:
    if len(argv) <= 1:
        return 0

    has_violations = False
    for file_arg in argv[1:]:
        path = pathlib.Path(file_arg)
        for lineno, message in _check_file(path):
            has_violations = True
            print(f"{path}:{lineno}: {message}")

    if has_violations:
        print("\nDirect MPIPoolExecutor usage check failed.")
        print("Use `tensorrt_llm.executor.mpi_session.create_mpi_pool_executor()`.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
