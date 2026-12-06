# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Concise Python AST reader and receiver-type classifier for CBTS Native."""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache

from cbts.coverage.selection.native_modeling_v2 import module_name
from cbts.coverage.selection.python_change_analysis import (
    bound_by,
    decorator_name,
    method_receiver,
    substatements,
)
from cbts.rules.modeling_v2_source import resolve

HOLE = "\x00"
_MUTATING_METHODS: frozenset[str] = frozenset(
    {
        "append",
        "extend",
        "insert",
        "update",
        "setdefault",
        "pop",
        "remove",
        "clear",
        "add",
        "discard",
        "popitem",
        "difference_update",
        "intersection_update",
        "symmetric_difference_update",
    }
)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_NON_COMP_SCOPES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_SCOPES = (*_NON_COMP_SCOPES, *_COMPREHENSIONS)


def _store_names(node: ast.AST) -> set[str]:
    """Names bound inside `node` without crossing nested lexical scopes."""
    names: set[str] = set()

    def visit(cur: ast.AST) -> None:
        if cur is not node and isinstance(cur, _SCOPES):
            return
        if not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.arg)):
            names.update(bound_by(cur))
        for ch in ast.iter_child_nodes(cur):
            visit(ch)

    visit(node)
    return names


def _named_expr_bindings(node: ast.AST | None) -> list[tuple[str, ast.expr]]:
    """Collect `(name, value)` for `:=` expressions binding in the current non-comprehension scope."""
    if node is None:
        return []
    out: list[tuple[str, ast.expr]] = []

    def visit(cur: ast.AST) -> None:
        if cur is not node and isinstance(
            cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return
        if isinstance(cur, ast.NamedExpr) and isinstance(cur.target, ast.Name):
            out.append((cur.target.id, cur.value))
        for ch in ast.iter_child_nodes(cur):
            visit(ch)

    visit(node)
    return out


def dotted_parts(node: ast.AST | None) -> tuple[str, ...] | None:
    """Return `('a', 'b', 'c')` for `a.b.c`, else None."""
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return tuple(reversed(parts))
    return None


def positional_names(
    func: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
) -> list[str]:
    return [a.arg for a in (*func.args.posonlyargs, *func.args.args)]


def parameter_names(
    func: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
) -> set[str]:
    args = func.args
    names = {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _in_definition_header(node: ast.AST, scope: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """Whether `node` is evaluated in the enclosing scope of `scope` (decorator/default/base/iter)."""
    if not isinstance(
        scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, *_COMPREHENSIONS)
    ):
        return False
    cur: ast.AST | None = node
    while cur is not None and cur is not scope:
        if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if cur in scope.decorator_list or cur is scope.returns or cur is scope.args:
                return True
        elif isinstance(scope, ast.ClassDef):
            if cur in scope.decorator_list or cur in scope.bases or cur in scope.keywords:
                return True
        elif isinstance(scope, ast.Lambda):
            if cur is scope.args:
                return True
        elif isinstance(scope, _COMPREHENSIONS):
            if scope.generators and cur is scope.generators[0].iter:
                return True
        cur = parents.get(id(cur))
    return False


class Module:
    """Parsed Python file with lazy structural and binding indices."""

    def __init__(self, path: str, tree: ast.Module, source: str = "") -> None:
        self.path = path
        self.tree = tree
        self.source = source
        self._bindings_cache: dict[int, dict[str, list[ast.expr | None]]] = {}

    @classmethod
    def parse(cls, path: str, source: str) -> Module | None:
        return _parsed_module(path, source)

    @cached_property
    def package(self) -> str:
        mod = module_name(self.path)
        if self.path.endswith("/__init__.py") or self.path == "__init__.py":
            return mod
        return mod.rpartition(".")[0]

    @cached_property
    def parents(self) -> dict[int, ast.AST]:
        return {
            id(child): parent
            for parent in ast.walk(self.tree)
            for child in ast.iter_child_nodes(parent)
        }

    @cached_property
    def load_names(self) -> dict[str, list[ast.Name]]:
        out: dict[str, list[ast.Name]] = {}
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                out.setdefault(n.id, []).append(n)
        return out

    @cached_property
    def load_attrs(self) -> dict[str, list[ast.Attribute]]:
        out: dict[str, list[ast.Attribute]] = {}
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                out.setdefault(n.attr, []).append(n)
        return out

    @cached_property
    def attrs(self) -> dict[str, list[ast.Attribute]]:
        out: dict[str, list[ast.Attribute]] = {}
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Attribute):
                out.setdefault(n.attr, []).append(n)
        return out

    @cached_property
    def calls(self) -> tuple[ast.Call, ...]:
        return tuple(n for n in ast.walk(self.tree) if isinstance(n, ast.Call))

    @cached_property
    def str_constants(self) -> tuple[ast.Constant, ...]:
        return tuple(
            n
            for n in ast.walk(self.tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        )

    def lookup_scope(self, node: ast.AST) -> ast.AST:
        """Lexical scope in which a name read at `node` is evaluated."""
        cur = self.parents.get(id(node))
        while cur is not None:
            if isinstance(cur, _SCOPES):
                if _in_definition_header(node, cur, self.parents):
                    cur = self.parents.get(id(cur))
                    continue
                return cur
            cur = self.parents.get(id(cur))
        return self.tree

    def code_unit(self, node: ast.AST) -> str:
        """Enclosing qualname (`Class.method`, `func`, or `<module>`) of `node`."""
        parts: list[str] = []
        cur = self.lookup_scope(node)
        while cur is not None and not isinstance(cur, ast.Module):
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                parts.append(cur.name)
            cur = self.parents.get(id(cur))
        return ".".join(reversed(parts)) if parts else "<module>"

    @cached_property
    def classes(self) -> dict[str, ast.ClassDef]:
        counts: dict[str, int] = {}
        found: dict[str, ast.ClassDef] = {}
        for stmt in self.tree.body:
            for b in bound_by(stmt):
                counts[b] = counts.get(b, 0) + 1
            if isinstance(stmt, ast.ClassDef):
                found[stmt.name] = stmt
        return {k: v for k, v in found.items() if counts.get(k, 0) == 1}

    @cached_property
    def import_bindings(self) -> dict[str, str]:
        """Unambiguous imported dotted target for each local alias."""
        counts: dict[str, int] = {}
        for node in ast.walk(self.tree):
            for b in bound_by(node):
                counts[b] = counts.get(b, 0) + 1
        if "*" in counts:
            return {}
        imp_counts: dict[str, int] = {}
        targets: dict[str, set[str]] = {}
        for stmt in ast.walk(self.tree):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.asname:
                        imp_counts[alias.asname] = imp_counts.get(alias.asname, 0) + 1
                        targets.setdefault(alias.asname, set()).add(alias.name)
                    elif "." not in alias.name:
                        imp_counts[alias.name] = imp_counts.get(alias.name, 0) + 1
                        targets.setdefault(alias.name, set()).add(alias.name)
            elif isinstance(stmt, ast.ImportFrom):
                base = resolve(stmt.module or "", stmt.level, self.package)
                if not base:
                    continue
                for alias in stmt.names:
                    if alias.name != "*":
                        local = alias.asname or alias.name
                        imp_counts[local] = imp_counts.get(local, 0) + 1
                        targets.setdefault(local, set()).add(f"{base}.{alias.name}")
        return {
            k: next(iter(tset))
            for k, tset in targets.items()
            if len(tset) == 1
            and imp_counts.get(k, 0) == counts.get(k, 0)
            and k not in self._mutated_names
        }

    def resolved_parts(self, node: ast.AST | None) -> tuple[str, ...] | None:
        """Return `dotted_parts(node)` with any imported root alias expanded."""
        parts = dotted_parts(node)
        if parts and parts[0] in self.import_bindings:
            return (*self.import_bindings[parts[0]].split("."), *parts[1:])
        return parts

    def bindings(self, scope: ast.AST | None = None) -> dict[str, list[ast.expr | None]]:
        """Map each name bound directly in `scope` to its assigned RHS expressions."""
        target_scope = scope or self.tree
        # If passed a non-scope AST node, resolve to its lexical lookup scope (fixing §3.2.1).
        if not isinstance(target_scope, _SCOPES):
            target_scope = self.lookup_scope(target_scope)
        key = id(target_scope)
        if key in self._bindings_cache:
            return self._bindings_cache[key]
        out: dict[str, list[ast.expr | None]] = {}
        bare_annotations: list[str] = []

        def walk_body(stmts: Sequence[ast.stmt]) -> None:
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        out.setdefault(stmt.targets[0].id, []).append(stmt.value)
                    else:
                        for t in stmt.targets:
                            for b in _store_names(t):
                                out.setdefault(b, []).append(None)
                    for nb, nv in _named_expr_bindings(stmt.value):
                        out.setdefault(nb, []).append(nv)
                elif isinstance(stmt, ast.AnnAssign):
                    if isinstance(stmt.target, ast.Name):
                        if stmt.value is not None:
                            out.setdefault(stmt.target.id, []).append(stmt.value)
                        else:
                            bare_annotations.append(stmt.target.id)
                    else:
                        for b in _store_names(stmt.target):
                            out.setdefault(b, []).append(None)
                    for nb, nv in _named_expr_bindings(stmt.value):
                        out.setdefault(nb, []).append(nv)
                elif isinstance(stmt, ast.AugAssign):
                    for b in _store_names(stmt.target):
                        out.setdefault(b, []).append(None)
                    for nb, nv in _named_expr_bindings(stmt.value):
                        out.setdefault(nb, []).append(nv)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.setdefault(stmt.name, []).append(None)
                    # NamedExpr (:=) in a nested definition header binds in `target_scope` (§3.2.1).
                    headers: list[ast.AST] = list(stmt.decorator_list)
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        headers.extend(stmt.args.defaults)
                        headers.extend(d for d in stmt.args.kw_defaults if d is not None)
                        headers.extend(
                            a.annotation
                            for a in (
                                *stmt.args.posonlyargs,
                                *stmt.args.args,
                                *stmt.args.kwonlyargs,
                            )
                            if a.annotation is not None
                        )
                        if stmt.returns:
                            headers.append(stmt.returns)
                    else:
                        headers.extend(stmt.bases)
                        headers.extend(kw.value for kw in stmt.keywords)
                    for h in headers:
                        for nb, nv in _named_expr_bindings(h):
                            out.setdefault(nb, []).append(nv)
                else:
                    sub_list = list(substatements(stmt))
                    body_kids = set(sub_list)
                    for child in ast.iter_child_nodes(stmt):
                        if child not in body_kids:
                            for b in _store_names(child):
                                out.setdefault(b, []).append(None)
                            if not isinstance(child, ast.stmt):
                                for nb, nv in _named_expr_bindings(child):
                                    out.setdefault(nb, []).append(nv)
                    if isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
                        for b in _store_names(stmt):
                            out.setdefault(b, []).append(None)
                    walk_body(sub_list)

        if isinstance(target_scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for p in parameter_names(target_scope):
                out.setdefault(p, []).append(None)
        elif isinstance(target_scope, _COMPREHENSIONS):
            for gen in target_scope.generators:
                for b in _store_names(gen.target):
                    out.setdefault(b, []).append(None)
        if isinstance(
            target_scope,
            (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            walk_body(target_scope.body)
        for ann_name in bare_annotations:
            out.setdefault(ann_name, [None])
        self._bindings_cache[key] = out
        return out

    @cached_property
    def _mutated_names(self) -> frozenset[str]:
        mut: set[str] = set()
        for n in ast.walk(self.tree):
            base: ast.AST | None = None
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, (ast.Store, ast.Del)):
                base = n.value
            elif (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in _MUTATING_METHODS
            ):
                base = n.func.value
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                mut.update(n.names)
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name):
                mut.add(base.id)
        return frozenset(mut)

    def single_binding(self, node: ast.AST, name: str | None = None) -> ast.expr | None:
        """Unique assigned expression for `name` visible at `node`, else None."""
        target = name or (node.id if isinstance(node, ast.Name) else "")
        if not target or target in self._mutated_names:
            return None
        scope = self.lookup_scope(node)
        cur: ast.AST | None = scope
        while cur is not None:
            if cur is scope or not isinstance(cur, ast.ClassDef):
                vals = self.bindings(cur).get(target)
                if vals is not None:
                    return vals[0] if len(vals) == 1 else None
            if cur is self.tree:
                break
            nxt = self.lookup_scope(cur)
            if nxt is cur:
                break
            cur = nxt
        return None

    def expression_text(self, node: ast.AST | None, depth: int = 0) -> str | None:
        """Evaluate string expression to a literal or `HOLE`-wildcard pattern, else None."""
        if node is None or depth > 6:
            return None
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for val in node.values:
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    parts.append(val.value)
                elif isinstance(val, ast.FormattedValue):
                    if val.conversion not in (-1, ord("s")) or val.format_spec is not None:
                        parts.append(HOLE)
                    else:
                        inner = self.expression_text(val.value, depth + 1)
                        parts.append(inner if inner is not None else HOLE)
                else:
                    parts.append(HOLE)
            return "".join(parts)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "replace"
            and len(node.args) == 2
            and not node.keywords
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value
        ):
            base_txt = self.expression_text(node.func.value, depth + 1)
            if base_txt is not None:
                repl_txt = self.expression_text(node.args[1], depth + 1)
                return base_txt.replace(
                    node.args[0].value, repl_txt if repl_txt is not None else HOLE
                )
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self.expression_text(node.left, depth + 1)
            right = self.expression_text(node.right, depth + 1)
            if left is not None or right is not None:
                return f"{left if left is not None else HOLE}{right if right is not None else HOLE}"
        if isinstance(node, ast.Name):
            bound = self.single_binding(node, node.id)
            if bound is not None and bound is not node:
                return self.expression_text(bound, depth + 1)
        return None

    def _subscript_strings(self, container: ast.AST | None, depth: int) -> set[str] | None:
        if container is None or depth > 10:
            return None
        if isinstance(container, ast.Name):
            bound = self.single_binding(container, container.id)
            if bound is not None and bound is not container:
                return self._subscript_strings(bound, depth + 1)
            return None
        if isinstance(container, ast.IfExp):
            a = self._subscript_strings(container.body, depth + 1)
            b = self._subscript_strings(container.orelse, depth + 1)
            return (a | b) if (a is not None and b is not None) else None
        if isinstance(container, ast.Dict):
            out: set[str] = set()
            for k, val in zip(container.keys, container.values):
                sub = (
                    self._subscript_strings(val, depth + 1)
                    if k is None
                    else self.possible_strings(val, depth + 1)
                )
                if sub is None:
                    return None
                out |= sub
            return out or None
        if isinstance(container, (ast.List, ast.Tuple)):
            return self.possible_strings(container, depth + 1)
        return None

    def possible_strings(self, node: ast.AST | None, depth: int = 0) -> set[str] | None:
        """Resolve `node` to a finite set of string literals/HOLE patterns, or None if unbounded."""
        if node is None or depth > 10:
            return None
        txt = self.expression_text(node)
        if txt is not None:
            return {txt}
        if isinstance(node, ast.IfExp):
            a = self.possible_strings(node.body, depth + 1)
            b = self.possible_strings(node.orelse, depth + 1)
            return (a | b) if (a is not None and b is not None) else None
        if isinstance(node, ast.Subscript):
            return self._subscript_strings(node.value, depth)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            out: set[str] = set()
            for elt in node.keys if isinstance(node, ast.Dict) else node.elts:
                sub = self.possible_strings(elt, depth + 1)
                if sub is None:
                    return None
                out |= sub
            return out
        if isinstance(node, ast.Name):
            scope = self.lookup_scope(node)
            name = node.id
            if name in self._mutated_names:
                return None
            bound = self.single_binding(node, name)
            if bound is not None and bound is not node:
                return self.possible_strings(bound, depth + 1)
            local_binds = self.bindings(scope).get(name, [])

            def _is_first_target(t: ast.AST) -> bool:
                return (isinstance(t, ast.Name) and t.id == name) or (
                    isinstance(t, (ast.Tuple, ast.List))
                    and bool(t.elts)
                    and isinstance(t.elts[0], ast.Name)
                    and t.elts[0].id == name
                )

            is_param = isinstance(
                scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            ) and name in parameter_names(scope)
            # 1. Check comprehension or `for name, ... in container:` bindings in `scope`
            if local_binds and not is_param and all(v is None for v in local_binds):
                iters = (
                    [g.iter for g in scope.generators if _is_first_target(g.target)]
                    if isinstance(scope, _COMPREHENSIONS)
                    else [
                        stmt.iter
                        for stmt in ast.walk(scope)
                        if isinstance(stmt, (ast.For, ast.AsyncFor))
                        and self.lookup_scope(stmt) is scope
                        and _is_first_target(stmt.target)
                    ]
                )
                if iters and len(local_binds) == len(iters):
                    iter_vals: set[str] = set()
                    for it in iters:
                        if (
                            isinstance(it, ast.Call)
                            and isinstance(it.func, ast.Attribute)
                            and it.func.attr == "values"
                        ):
                            sub = self._subscript_strings(it.func.value, depth + 1)
                        else:
                            if (
                                isinstance(it, ast.Call)
                                and isinstance(it.func, ast.Attribute)
                                and it.func.attr in ("items", "keys")
                            ):
                                it = it.func.value
                            sub = self.possible_strings(it, depth + 1)
                        if sub is None:
                            return None
                        iter_vals |= sub
                    return iter_vals
            # 2. Check `@pytest.mark.parametrize(...)` decorators and local call sites on `scope`
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(local_binds) <= 1:
                param_vals: set[str] = set()
                matched_param_dec = False
                for dec in scope.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and (dotted_parts(dec.func) or ("",))[-1] == "parametrize"
                    ):
                        kw_map = {kw.arg: kw.value for kw in dec.keywords if kw.arg}
                        first_arg = dec.args[0] if len(dec.args) >= 1 else kw_map.get("argnames")
                        cases_arg = dec.args[1] if len(dec.args) >= 2 else kw_map.get("argvalues")
                        if first_arg is None or cases_arg is None:
                            return None
                        if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                            pnames = [p.strip() for p in first_arg.value.split(",") if p.strip()]
                        elif isinstance(first_arg, (ast.List, ast.Tuple)) and all(
                            isinstance(e, ast.Constant) and isinstance(e.value, str)
                            for e in first_arg.elts
                        ):
                            pnames = [e.value.strip() for e in first_arg.elts]  # type: ignore[union-attr]
                        else:
                            return None
                        if name in pnames:
                            matched_param_dec = True
                            if any(kw.arg is None for kw in dec.keywords) or (
                                "indirect" in kw_map
                                and not (
                                    isinstance(kw_map["indirect"], ast.Constant)
                                    and not kw_map["indirect"].value
                                )
                            ):
                                return None
                            if isinstance(cases_arg, ast.Name):
                                cases_arg = self.single_binding(cases_arg, cases_arg.id)
                            if not isinstance(cases_arg, (ast.List, ast.Tuple, ast.Set)):
                                return None
                            idx = pnames.index(name)
                            for elt in cases_arg.elts:
                                item: ast.AST | None = None
                                if (
                                    isinstance(elt, ast.Call)
                                    and (dotted_parts(elt.func) or ("",))[-1] == "param"
                                ):
                                    if any(isinstance(a, ast.Starred) for a in elt.args):
                                        return None
                                    if idx < len(elt.args):
                                        item = elt.args[idx]
                                elif len(pnames) == 1:
                                    item = elt
                                elif isinstance(elt, (ast.Tuple, ast.List)):
                                    if any(isinstance(a, ast.Starred) for a in elt.elts):
                                        return None
                                    if idx < len(elt.elts):
                                        item = elt.elts[idx]
                                sub = self.possible_strings(item, depth + 1)
                                if sub is None:
                                    return None
                                param_vals |= sub
                if matched_param_dec:
                    return param_vals or None
                pos = positional_names(scope)
                same_name_defs = sum(
                    1
                    for n in ast.walk(self.tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name == scope.name
                )
                if (
                    name in pos
                    and same_name_defs == 1
                    and not scope.decorator_list
                    and not scope.name.startswith("test_")
                    and not isinstance(self.parents.get(id(scope)), ast.ClassDef)
                ):
                    if any(
                        not isinstance(self.parents.get(id(nm)), ast.Call)
                        or getattr(self.parents.get(id(nm)), "func", None) is not nm
                        for nm in self.load_names.get(scope.name, ())
                    ):
                        return None
                    p_idx = pos.index(name)
                    call_vals: set[str] = set()
                    found_call = False
                    for call in ast.walk(self.tree):
                        if (
                            isinstance(call, ast.Call)
                            and isinstance(call.func, ast.Name)
                            and call.func.id == scope.name
                        ):
                            if any(isinstance(a, ast.Starred) for a in call.args) or any(
                                kw.arg is None for kw in call.keywords
                            ):
                                return None
                            found_call = True
                            arg_expr = call.args[p_idx] if p_idx < len(call.args) else None
                            for kw in call.keywords:
                                if kw.arg == name:
                                    arg_expr = kw.value
                            sub = self.possible_strings(arg_expr, depth + 1)
                            if sub is None:
                                return None
                            call_vals |= sub
                    if found_call:
                        return call_vals
        return None

    def only_tested(self, node: ast.AST) -> bool:
        """Whether `node` is only passed to `hasattr`/`isinstance`/`issubclass` or compared to None."""
        parent = self.parents.get(id(node))
        if isinstance(parent, ast.Compare):
            others = [parent.left, *parent.comparators]
            if all(o is node or (isinstance(o, ast.Constant) and o.value is None) for o in others):
                return True
        if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.Not):
            return True
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name):
            if parent.func.id in {"hasattr", "callable"} and parent.args and parent.args[0] is node:
                return True
        return False


@lru_cache(maxsize=512)
def _parsed_module(path: str, source: str) -> Module | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    return Module(path, tree, source)


def _is_plain_python_class(cnode: ast.ClassDef) -> bool:
    if (
        cnode.bases
        or cnode.keywords
        or any(
            decorator_name(d) not in {"dataclass", "dataclasses.dataclass"}
            for d in cnode.decorator_list
        )
    ):
        return False
    return not any(
        isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
        and s.name in {"__new__", "__getattr__", "__getattribute__"}
        for s in cnode.body
    )


@dataclass
class ReceiverIndex:
    """Conservative receiver-type resolver for TorchBind member exclusion and cross-file callers."""

    read_source: Callable[[str], str | None]

    def module(self, path: str) -> Module | None:
        source = self.read_source(path)
        if source is None:
            return None
        return Module.parse(path, source)

    def resolve_import(self, target: str) -> tuple[Module | None, str]:
        """Resolve dotted `pkg.mod.sym` to `(Module, sym)`."""
        mod_part, _, sym = target.rpartition(".")
        if not mod_part:
            return None, ""
        base_rel = mod_part.replace(".", "/")
        mod = self.module(f"{base_rel}.py") or self.module(f"{base_rel}/__init__.py")
        return mod, sym

    def classify(self, path: str, node: ast.AST) -> set[str] | None:
        """Return possible receiver types (`torch:<ns>.<Class>` or `pymethod:<path>:<Class>`), or None."""
        mod = self.module(path)
        if mod is None:
            return None
        return self._classify_expr(mod, node, depth=0)

    def _classify_expr(self, mod: Module, expr: ast.AST | None, depth: int) -> set[str] | None:
        if expr is None or depth > 4:
            return None
        if isinstance(expr, ast.Call):
            parts = dotted_parts(expr.func)
            if parts and len(parts) == 4 and parts[:2] == ("torch", "classes"):
                return {f"torch:{parts[2]}.{parts[3]}"}
            if (
                isinstance(expr.func, ast.Attribute)
                and expr.func.attr == "load_class"
                and len(expr.args) == 2
            ):
                ns = mod.expression_text(expr.args[0])
                cls_name = mod.expression_text(expr.args[1])
                if ns and cls_name and HOLE not in ns and HOLE not in cls_name:
                    return {f"torch:{ns}.{cls_name}"}
            if isinstance(expr.func, ast.Name):
                cname = expr.func.id
                cscope = mod.lookup_scope(expr)
                shadowed = cscope is not mod.tree and cname in mod.bindings(cscope)
                if (
                    not shadowed
                    and cname in mod.classes
                    and _is_plain_python_class(mod.classes[cname])
                ):
                    return {f"pymethod:{mod.path}:{cname}"}
                imp = None if shadowed else mod.import_bindings.get(cname)
                if imp and imp.startswith("tensorrt_llm."):
                    other, target_cls = self.resolve_import(imp)
                    if (
                        other is not None
                        and target_cls in other.classes
                        and _is_plain_python_class(other.classes[target_cls])
                    ):
                        return {f"pymethod:{other.path}:{target_cls}"}
        if isinstance(expr, ast.Name):
            scope = mod.lookup_scope(expr)
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                parent = mod.parents.get(id(scope))
                if isinstance(parent, ast.ClassDef) and mod.classes.get(parent.name) is parent:
                    rec = method_receiver(scope, in_class=True)
                    if (
                        rec == expr.id
                        and len(mod.bindings(scope).get(rec, ())) == 1
                        and expr.id not in mod._mutated_names
                        and _is_plain_python_class(parent)
                    ):
                        return {f"pymethod:{mod.path}:{parent.name}"}
            bound = mod.single_binding(expr, expr.id)
            if bound is not None and bound is not expr:
                return self._classify_expr(mod, bound, depth + 1)
        return None

    def held(self, path: str, target_class: str) -> bool:
        """Heuristic holder check for `enhanced` mode (`exclude_untyped=True`)."""
        mod = self.module(path)
        if mod is None:
            return True
        return target_class.rpartition(".")[2].lower() in mod.source.lower()

    def may_be_called_elsewhere(
        self, path: str, qualname: str, _seen: frozenset[tuple[str, str]] = frozenset()
    ) -> bool:
        """Whether `qualname` in `path` belongs to a class inheriting from an external base/metaclass."""
        if "." not in qualname:
            return False
        cname, _, mname = qualname.partition(".")
        if (path, cname) in _seen:
            return True
        nxt_seen = _seen | {(path, cname)}
        mod = self.module(path)
        if mod is None or cname not in mod.classes:
            return True
        cnode = mod.classes[cname]
        if cnode.keywords or any(
            decorator_name(d) not in {"dataclass", "dataclasses.dataclass"}
            for d in cnode.decorator_list
        ):
            return True
        for base in cnode.bases:
            if not isinstance(base, ast.Name):
                return True
            if base.id in {"object", "ABC"}:
                continue
            if base.id in mod.classes:
                if self.may_be_called_elsewhere(path, f"{base.id}.{mname}", nxt_seen):
                    return True
                continue
            imp = mod.import_bindings.get(base.id, "")
            if not imp.startswith("tensorrt_llm."):
                return True
            other, base_cls = self.resolve_import(imp)
            if other is None or base_cls not in other.classes:
                return True
            if mname and mname in other.load_attrs:
                return True
            if self.may_be_called_elsewhere(other.path, f"{base_cls}.{mname}", nxt_seen):
                return True
        return False
