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
"""Capture torch ops inside `torch.compile` FX graphs without importing torch."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import CodeType, FrameType

COMPILE_BACKEND: tuple[str, str] = (
    "tensorrt_llm/_torch/compilation/backend.py",
    "Backend.__call__",
)
GRAPH_HANDOFF: tuple[str, str] = (
    "torch._dynamo.output_graph",
    "OutputGraph.call_user_compiler",
)
DYNAMO_PACKAGE = "torch._dynamo"
GRAPH_ARGUMENT = 1
GRAPH_MODULE_INIT = "GraphModule.__init__"
COMPILED_OPS_FILE = "<compiled graph ops>"
UNREADABLE_GRAPH = "<unreadable graph>"
ANY_BACKEND = "<any backend>"
COMPILED_OPS_CASE_SUFFIX = "::<compiled graph ops>"


def compiled_ops_case(test: str) -> str:
    """Companion case name holding compiled-graph op rows for `test`."""
    if not test or test.endswith(COMPILED_OPS_CASE_SUFFIX):
        return test
    return f"{test}{COMPILED_OPS_CASE_SUFFIX}"


def compiled_ops_test(case: str) -> str:
    """Original test name for a companion `case`."""
    return case.removesuffix(COMPILED_OPS_CASE_SUFFIX)


def op_name(value: object) -> str | None:
    """Return `<namespace>::<op>` for a torch OpOverload or OpOverloadPacket, else None."""
    schema = getattr(value, "_schema", None)
    name = getattr(schema, "name", None) if schema is not None else None
    if not isinstance(name, str):
        name = getattr(value, "_qualified_op_name", None)
    if isinstance(name, str) and "::" in name:
        ns, _, rest = name.partition("::")
        op = rest.partition(".")[0]
        if ns and op:
            return f"{ns}::{op}"
    return None


def is_graph_module(value: object) -> bool:
    """Whether `value` duck-types as `torch.fx.GraphModule`."""
    graph = getattr(value, "graph", None)
    return graph is not None and hasattr(graph, "nodes")


def graph_argument(frame: FrameType) -> object:
    """Extract positional argument `GRAPH_ARGUMENT` from `frame` and validate it."""
    code = frame.f_code
    if code.co_argcount <= GRAPH_ARGUMENT:
        raise LookupError(f"{code.co_qualname} has fewer than {GRAPH_ARGUMENT + 1} positional args")
    var_name = code.co_varnames[GRAPH_ARGUMENT]
    if var_name not in frame.f_locals:
        raise LookupError(f"argument {var_name!r} missing from frame locals")
    gm = frame.f_locals[var_name]
    if not is_graph_module(gm):
        raise TypeError(f"argument {var_name!r} is not a GraphModule")
    return gm


def _iter_fx_items(val: object) -> list[object]:
    if isinstance(val, (tuple, list, set, frozenset)):
        return [leaf for elt in val for leaf in _iter_fx_items(elt)]
    if isinstance(val, Mapping):
        return [leaf for v in val.values() for leaf in _iter_fx_items(v)]
    return [val]


def graph_ops(graph_module: object) -> set[str]:
    """Return all `<namespace>::<op>` names invoked by `graph_module` and its submodules."""
    if not is_graph_module(graph_module):
        raise TypeError("expected a GraphModule")
    ops: set[str] = set()
    modules = getattr(graph_module, "modules", None)
    submodules = list(modules()) if callable(modules) else [graph_module]
    by_name = dict(getattr(graph_module, "named_modules", lambda: [])())
    for mod in submodules:
        if not is_graph_module(mod):
            continue
        for node in mod.graph.nodes:
            op_kind = getattr(node, "op", None)
            if op_kind == "call_function":
                for root_item in (
                    node.target,
                    *getattr(node, "args", ()),
                    *getattr(node, "kwargs", {}).values(),
                ):
                    for item in _iter_fx_items(root_item):
                        found = op_name(item)
                        if found is not None:
                            ops.add(found)
            elif op_kind == "call_module":
                target = getattr(node, "target", None)
                sub = by_name.get(target) if isinstance(target, str) else None
                if sub is None or not is_graph_module(sub):
                    raise TypeError(f"untraced submodule {target!r}")
    return ops


def _imported(module: object) -> bool:
    if module is None:
        return False
    spec = getattr(module, "__spec__", None)
    return not bool(getattr(spec, "_initializing", False))


def function_code(module: object, qualname: str) -> CodeType | None:
    """Resolve `qualname` on `module` without triggering lazy `__getattr__` on the module."""
    if module is None:
        return None
    parts = qualname.split(".")
    obj = getattr(module, "__dict__", {}).get(parts[0])
    for part in parts[1:]:
        if obj is None:
            return None
        obj = getattr(obj, part, None)
    seen: set[int] = set()
    while hasattr(obj, "__wrapped__") and id(obj) not in seen:
        seen.add(id(obj))
        obj = getattr(obj, "__wrapped__", None)
    code = getattr(obj, "__code__", None)
    return code if isinstance(code, CodeType) else None


class GraphHandoff:
    """Lazy resolution state for `torch._dynamo.output_graph.OutputGraph.call_user_compiler`."""

    def __init__(self) -> None:
        self.pending: bool = True
        self.code: CodeType | None = None
        self.missing: bool = False

    def resolve(self, modules: Mapping[str, object]) -> None:
        if not self.pending:
            return
        if not _imported(modules.get(DYNAMO_PACKAGE)):
            return
        mod_name, qualname = GRAPH_HANDOFF
        mod = modules.get(mod_name)
        if mod is not None and not _imported(mod):
            return
        code = function_code(mod, qualname)
        self.pending = False
        if code is not None and code.co_argcount > GRAPH_ARGUMENT:
            self.code = code
        else:
            self.missing = True


def _find_graph_arg_in_ast(func: ast.FunctionDef) -> int | None:
    """Return the positional parameter index (after `self`) of the `GraphModule` argument."""
    args = [*func.args.posonlyargs, *func.args.args]
    for idx, arg in enumerate(args):
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        if "GraphModule" in ann or arg.arg in ("gm", "graph_module"):
            return idx
    return None


def probe_compile_contract(
    repo_root: Path,
    *,
    handoff_module: object | None = None,
) -> tuple[tuple[str, str], tuple[str, str], tuple[int | None, int | None]]:
    """Probe the checkout's `Backend.__call__` and installed `torch._dynamo` for the graph contract."""
    backend_rel, backend_qual = COMPILE_BACKEND
    cls_name, _, meth_name = backend_qual.partition(".")
    backend_path = repo_root / backend_rel
    backend_arg: int | None = None
    if backend_path.is_file():
        tree = ast.parse(backend_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == meth_name:
                        backend_arg = _find_graph_arg_in_ast(item)
                        break

    mod_name, handoff_qual = GRAPH_HANDOFF
    mod = handoff_module
    if mod is None:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            mod = None

    discovered_handoff = GRAPH_HANDOFF
    handoff_arg: int | None = None
    if mod is not None:
        h_cls_name, _, h_meth_name = handoff_qual.partition(".")
        cls_obj = getattr(mod, h_cls_name, None)
        if cls_obj is not None:
            candidate_names = [h_meth_name] + [
                n for n in dir(cls_obj) if "compiler" in n and not n.startswith("__")
            ]
            for cand in candidate_names:
                fn = getattr(cls_obj, cand, None)
                code = function_code(mod, f"{h_cls_name}.{cand}")
                if fn is None or code is None:
                    continue
                try:
                    sig = inspect.signature(fn)
                except (ValueError, TypeError):
                    continue
                for idx, param in enumerate(sig.parameters.values()):
                    ann = str(param.annotation)
                    if "GraphModule" in ann or param.name in ("gm", "graph_module"):
                        discovered_handoff = (mod_name, f"{h_cls_name}.{cand}")
                        handoff_arg = idx
                        break
                if handoff_arg is not None:
                    break

    return (backend_rel, backend_qual), discovered_handoff, (backend_arg, handoff_arg)


def check_compile_contract(
    repo_root: Path,
    *,
    handoff_module: object | None = None,
    current_backend: tuple[str, str] | None = None,
    current_handoff: tuple[str, str] | None = None,
    current_arg: int | None = None,
) -> str | None:
    """Return a diagnostic with the `--fix` command when the compile contract drifted, else None."""
    cur_backend = current_backend or COMPILE_BACKEND
    cur_handoff = current_handoff or GRAPH_HANDOFF
    cur_arg = GRAPH_ARGUMENT if current_arg is None else current_arg
    exp_backend, exp_handoff, (backend_arg, handoff_arg) = probe_compile_contract(
        repo_root, handoff_module=handoff_module
    )
    mismatches: list[str] = []
    if cur_backend != exp_backend:
        mismatches.append(f"COMPILE_BACKEND: configured {cur_backend!r} != probed {exp_backend!r}")
    if cur_handoff != exp_handoff:
        mismatches.append(f"GRAPH_HANDOFF: configured {cur_handoff!r} != probed {exp_handoff!r}")
    for label, probed_idx in (("Backend.__call__", backend_arg), ("handoff", handoff_arg)):
        if probed_idx is not None and cur_arg != probed_idx:
            mismatches.append(
                f"GRAPH_ARGUMENT ({label}): configured {cur_arg!r} != probed {probed_idx!r}"
            )
    if not mismatches:
        return None
    details = "\n  - ".join(mismatches)
    return (
        f"CBTS compiled-graph contract mismatch:\n  - {details}\n"
        "To auto-fix this contract after a PyTorch or Backend update, run:\n"
        "  PYTHONPATH=jenkins/scripts/cbts python3 -m cbts.coverage.collection.compiled_ops --fix"
    )


def fix_compile_contract(
    repo_root: Path,
    *,
    target_file: Path | None = None,
    handoff_module: object | None = None,
) -> bool:
    """Update `COMPILE_BACKEND`, `GRAPH_HANDOFF`, and `GRAPH_ARGUMENT` in `target_file` in place."""
    path = target_file or Path(__file__).resolve()
    exp_backend, exp_handoff, (backend_arg, handoff_arg) = probe_compile_contract(
        repo_root, handoff_module=handoff_module
    )
    if backend_arg is not None and handoff_arg is not None and backend_arg != handoff_arg:
        raise ValueError(
            f"Backend.__call__ arg index ({backend_arg}) != handoff arg index ({handoff_arg})"
        )
    exp_arg = next((x for x in (handoff_arg, backend_arg) if x is not None), GRAPH_ARGUMENT)
    text = path.read_text(encoding="utf-8")
    new_text = re.sub(
        r"COMPILE_BACKEND:\s*tuple\[str,\s*str\]\s*=\s*\(\s*\"[^\"]*\",\s*\"[^\"]*\",?\s*\)",
        f'COMPILE_BACKEND: tuple[str, str] = (\n    "{exp_backend[0]}",\n    "{exp_backend[1]}",\n)',
        text,
    )
    new_text = re.sub(
        r"GRAPH_HANDOFF:\s*tuple\[str,\s*str\]\s*=\s*\(\s*\"[^\"]*\",\s*\"[^\"]*\",?\s*\)",
        f'GRAPH_HANDOFF: tuple[str, str] = (\n    "{exp_handoff[0]}",\n    "{exp_handoff[1]}",\n)',
        new_text,
    )
    new_text = re.sub(
        r"^GRAPH_ARGUMENT\s*=\s*\d+",
        f"GRAPH_ARGUMENT = {exp_arg}",
        new_text,
        flags=re.MULTILINE,
    )
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[6]
    if "--fix" in sys.argv:
        changed = fix_compile_contract(root)
        print("Updated compiled_ops.py contract." if changed else "Contract already up to date.")
        sys.exit(0)
    err = check_compile_contract(root)
    if err:
        print(err, file=sys.stderr)
        sys.exit(1)
    print("CBTS compiled-graph contract OK.")
