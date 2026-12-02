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

_SCOPES = (
    ast.Module,
    ast.ClassDef,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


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


def parameter_default(
    func: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, name: str
) -> ast.expr | None:
    args = func.args
    pos = [*args.posonlyargs, *args.args]
    pad = len(pos) - len(args.defaults)
    for idx, arg in enumerate(pos):
        if arg.arg == name and idx >= pad:
            return args.defaults[idx - pad]
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if arg.arg == name:
            return default
    return None


def _in_definition_header(node: ast.AST, scope: ast.AST, parents: dict[int, ast.AST]) -> bool:
    """Whether `node` is evaluated in the enclosing scope of `scope` (decorator/default/base)."""
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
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
        """Unambiguous top-level imported dotted target for each local alias."""
        counts: dict[str, int] = {}
        targets: dict[str, str] = {}
        for node in ast.walk(self.tree):
            for b in bound_by(node):
                counts[b] = counts.get(b, 0) + 1
        if "*" in counts:
            return {}
        for stmt in ast.walk(self.tree):
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.asname:
                        targets[alias.asname] = alias.name
                    elif "." not in alias.name:
                        targets[alias.name] = alias.name
            elif isinstance(stmt, ast.ImportFrom):
                base = resolve(stmt.module or "", stmt.level, self.package)
                if not base:
                    continue
                for alias in stmt.names:
                    if alias.name != "*":
                        local = alias.asname or alias.name
                        targets[local] = f"{base}.{alias.name}"
        return {k: v for k, v in targets.items() if counts.get(k, 0) == 1}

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

        def walk_body(stmts: Sequence[ast.stmt]) -> None:
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        out.setdefault(stmt.targets[0].id, []).append(stmt.value)
                    else:
                        for t in stmt.targets:
                            for b in bound_by(t):
                                out.setdefault(b, []).append(None)
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    out.setdefault(stmt.target.id, []).append(stmt.value)
                elif isinstance(stmt, ast.AugAssign):
                    for b in bound_by(stmt.target):
                        out.setdefault(b, []).append(None)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.setdefault(stmt.name, []).append(None)
                    # NamedExpr (:=) in a nested definition header binds in `target_scope` (§3.2.1).
                    headers: list[ast.AST] = list(stmt.decorator_list)
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        headers.extend(stmt.args.defaults)
                        headers.extend(d for d in stmt.args.kw_defaults if d is not None)
                        if stmt.returns:
                            headers.append(stmt.returns)
                    else:
                        headers.extend(stmt.bases)
                        headers.extend(kw.value for kw in stmt.keywords)
                    for h in headers:
                        for sub in ast.walk(h):
                            if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                                out.setdefault(sub.target.id, []).append(sub.value)
                else:
                    for b in bound_by(stmt):
                        out.setdefault(b, []).append(None)
                    for child in ast.iter_child_nodes(stmt):
                        if not isinstance(child, ast.stmt):
                            for sub in ast.walk(child):
                                if isinstance(sub, ast.NamedExpr) and isinstance(
                                    sub.target, ast.Name
                                ):
                                    out.setdefault(sub.target.id, []).append(sub.value)
                    walk_body(list(substatements(stmt)))

        if isinstance(target_scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for p in parameter_names(target_scope):
                out.setdefault(p, []).append(parameter_default(target_scope, p))
        if isinstance(
            target_scope,
            (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            walk_body(target_scope.body)
        self._bindings_cache[key] = out
        return out

    def single_binding(self, node: ast.AST, name: str | None = None) -> ast.expr | None:
        """Unique assigned expression for `name` visible at `node`, else None."""
        target = name or (node.id if isinstance(node, ast.Name) else "")
        if not target:
            return None
        scope = self.lookup_scope(node)
        local = self.bindings(scope).get(target)
        if local is not None:
            return local[0] if len(local) == 1 else None
        if scope is not self.tree:
            top = self.bindings(self.tree).get(target)
            if top is not None:
                return top[0] if len(top) == 1 else None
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
                    inner = self.expression_text(val.value, depth + 1)
                    parts.append(inner if inner is not None else HOLE)
                else:
                    parts.append(HOLE)
            return "".join(parts)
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

    def possible_strings(self, node: ast.AST | None, depth: int = 0) -> set[str] | None:
        """Resolve `node` to a finite set of string literals/HOLE patterns, or None if unbounded."""
        if node is None or depth > 5:
            return None
        txt = self.expression_text(node)
        if txt is not None:
            return {txt}
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            out: set[str] = set()
            for elt in node.elts:
                sub = self.possible_strings(elt, depth + 1)
                if sub is None:
                    return None
                out |= sub
            return out
        if isinstance(node, ast.Dict):
            out = set()
            for k in node.keys:
                sub = self.possible_strings(k, depth + 1)
                if sub is None:
                    return None
                out |= sub
            return out
        if isinstance(node, ast.Name):
            scope = self.lookup_scope(node)
            name = node.id
            bound = self.single_binding(node, name)
            if bound is not None and bound is not node:
                return self.possible_strings(bound, depth + 1)
            # 1. Check `for name, ... in container.items():` or `for name in container:` in `scope`
            for stmt in ast.walk(scope):
                if isinstance(stmt, ast.For):
                    target = stmt.target
                    is_first = (isinstance(target, ast.Name) and target.id == name) or (
                        isinstance(target, (ast.Tuple, ast.List))
                        and target.elts
                        and isinstance(target.elts[0], ast.Name)
                        and target.elts[0].id == name
                    )
                    if is_first:
                        it = stmt.iter
                        if (
                            isinstance(it, ast.Call)
                            and isinstance(it.func, ast.Attribute)
                            and it.func.attr in ("items", "keys")
                        ):
                            it = it.func.value
                        return self.possible_strings(it, depth + 1)
            # 2. Check if `name` is a parameter of `scope` and resolve across local calls to `scope`
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                pos = positional_names(scope)
                if name in pos:
                    p_idx = pos.index(name)
                    call_vals: set[str] = set()
                    found_call = False
                    for call in ast.walk(self.tree):
                        if (
                            isinstance(call, ast.Call)
                            and isinstance(call.func, ast.Name)
                            and call.func.id == scope.name
                        ):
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


@dataclass
class ReceiverIndex:
    """Conservative receiver-type resolver for TorchBind member exclusion and cross-file callers."""

    read_source: Callable[[str], str | None]

    def module(self, path: str) -> Module | None:
        source = self.read_source(path)
        if source is None:
            return None
        return Module.parse(path, source)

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
                if cname in mod.classes and not mod.classes[cname].bases:
                    return {f"pymethod:{mod.path}:{cname}"}
                imp = mod.import_bindings.get(cname)
                if imp and imp.startswith("tensorrt_llm."):
                    mod_path, _, target_cls = imp.rpartition(".")
                    rel = f"{mod_path.replace('.', '/')}.py"
                    other = self.module(rel)
                    if (
                        other is not None
                        and target_cls in other.classes
                        and not other.classes[target_cls].bases
                    ):
                        return {f"pymethod:{rel}:{target_cls}"}
        if isinstance(expr, ast.Name):
            scope = mod.lookup_scope(expr)
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                parent = mod.parents.get(id(scope))
                if isinstance(parent, ast.ClassDef) and parent.name in mod.classes:
                    rec = method_receiver(scope, in_class=True)
                    if rec == expr.id and not mod.classes[parent.name].bases:
                        return {f"pymethod:{mod.path}:{parent.name}"}
            bound = mod.single_binding(expr, expr.id)
            if bound is not None and bound is not expr:
                return self._classify_expr(mod, bound, depth + 1)
        return None

    def held(self, path: str, node: ast.AST, target_class: str) -> bool:
        """Heuristic holder check for `enhanced` mode (`exclude_untyped=True`)."""
        mod = self.module(path)
        if mod is None:
            return True
        return target_class.rpartition(".")[2].lower() in mod.source.lower()

    def may_be_called_elsewhere(self, path: str, qualname: str) -> bool:
        """Whether `qualname` in `path` belongs to a class inheriting from an external base/metaclass."""
        if "." not in qualname:
            return False
        cname = qualname.partition(".")[0]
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
                if self.may_be_called_elsewhere(path, f"{base.id}._"):
                    return True
                continue
            imp = mod.import_bindings.get(base.id, "")
            if not imp.startswith("tensorrt_llm."):
                return True
        return False
