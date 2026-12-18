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
"""What this atrium tree supports, as data: the environment variables it reads (with the code's default of each and the
modules that read it), the opt-in switches and the capabilities each needs, the service's flags and settings with
their defaults, the profile loader and the metrics schema. A launcher or a readout reads ``atrium/manifest.json``
(shipped inside the package) instead of searching the source for a name; a TensorRT-LLM rank reads it for the settings
its hello reports (adapters/trtllm/envreport.py).

    python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.manifest [--write | --check]

prints it (JSON); ``--write`` regenerates atrium/manifest.json; ``--check`` exits 1 when atrium/manifest.json is not
what this tree generates.

tests/tools/test_manifest.py fails when the file lags the code. Nothing here imports an engine.
"""
import ast
import dataclasses
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "manifest.json")
SCHEMA = 1
_VAR = re.compile(r"TRTLLM_ATRIUM(?:_[A-Z0-9_]*[A-Z0-9])?|ATRIUM_[A-Z0-9_]*[A-Z0-9]")
#: the mappings a variable is read from: ``os.environ``, or a parameter or alias named so
_ENVIRON = ("environ", "env")


def _value(v):
    """A setting's default as JSON: tuples as lists, infinities as "inf" / "-inf", everything else as it is."""
    if isinstance(v, float) and math.isinf(v):
        return "inf" if v > 0 else "-inf"
    if isinstance(v, (tuple, list)):
        return [_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _value(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    return v


def _defaults(cls):
    out = {}
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            out[f.name] = _value(f.default)
        elif f.default_factory is not dataclasses.MISSING:  # (a mutable default)
            out[f.name] = _value(f.default_factory())
    return out


def _text(v):
    """A default as the environment would hold it (None: no literal default)."""
    return None if v is None else v if isinstance(v, str) else str(v)


class _Scope:
    """The assignments of one function (or a module's top level) to plain names, in line order: a name read at a line
    takes the value its assignments before that line give it (``var = "X"``, then ``var += "_Y"``)."""

    def __init__(self, node):
        self.sets = {}
        body = node.body if isinstance(node, ast.Module) else [node]
        for n in (x for b in body for x in ast.walk(b)):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                self.sets.setdefault(n.targets[0].id, []).append((n.lineno, "=", n.value))
            elif isinstance(n, ast.AugAssign) and isinstance(n.op, ast.Add) and isinstance(n.target, ast.Name):
                self.sets.setdefault(n.target.id, []).append((n.lineno, "+", n.value))


class _Module:
    def __init__(self, name, tree, is_pkg):
        self.name, self.tree = name, tree
        self.top = _Scope(tree)
        self.consts = {}  # its top-level str constants (the last assignment of each)
        for n in tree.body:
            value = n.value if isinstance(n, (ast.Assign, ast.AnnAssign)) else None
            targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                self.consts.update((t.id, value.value) for t in targets if isinstance(t, ast.Name))
        self.imported = {}  # local name -> (module, name) of `from X import name`
        pkg = name if is_pkg else name.rpartition(".")[0]
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                base = pkg.split(".")[:len(pkg.split(".")) - n.level + 1] if n.level else []
                src = ".".join(base + ([n.module] if n.module else []))
                self.imported.update((a.asname or a.name, (src, a.name)) for a in n.names)


def _resolve(e, mod, scope, line, mods, depth=0):
    """The text of a variable name expression: a str constant, a name assigned one before ``line`` (in ``scope``, else
    the module's or an imported module's top-level constant), or the sum of two; None otherwise."""
    if depth > 8:
        return None
    if isinstance(e, ast.Constant):
        return e.value if isinstance(e.value, str) else None
    if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Add):
        a, b = (_resolve(x, mod, scope, line, mods, depth + 1) for x in (e.left, e.right))
        return a + b if a is not None and b is not None else None
    if not isinstance(e, ast.Name):
        return None
    sets = [s for s in (scope.sets.get(e.id, []) if scope is not None else []) if s[0] < line]
    if sets:
        v = None
        for ln, how, x in sets:
            r = _resolve(x, mod, scope, ln, mods, depth + 1)
            v = r if how == "=" else (v + r if v is not None and r is not None else None)
        return v
    if e.id in mod.consts:
        return mod.consts[e.id]
    src, name = mod.imported.get(e.id, (None, None))
    return mods[src].consts.get(name) if src in mods else None


def _mapping(e):
    """The name an expression reads a mapping by: ``os.environ`` -> "environ", ``env`` -> "env"."""
    return getattr(e, "attr", getattr(e, "id", None))


def _outside_functions(tree):
    """The nodes of a module that no function holds (its top level and its class bodies)."""
    todo = list(tree.body)
    while todo:
        n = todo.pop()
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield n
            todo.extend(ast.iter_child_nodes(n))


def env_reads(root=None) -> dict:
    """{variable: {module: the default its reads give}} for every atrium variable the package reads in a form its
    source states: ``X.get(NAME, DEFAULT)`` or ``getenv(NAME, DEFAULT)``; a function of the same module that reads its
    argument so (``_flag(NAME)``); ``environ[NAME]`` and ``NAME in environ`` (no default); a settings registry's row,
    ``{field: (NAME, DEFAULT, parser)}``. NAME is a constant, a constant of the module or
    of one it imports, or a sum of those (``var + "_WORKER"``). The default is the text the environment would hold
    (``"24"``), None where no read of that module gives a literal one (the code computes it, or the variable is off
    while unset) or two of them give different ones."""
    root = root or HERE
    mods = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", "vendor"))
        for f in sorted(files):
            if f.endswith(".py"):
                path = os.path.join(d, f)
                rel = os.path.relpath(path, os.path.dirname(root))[:-3].split(os.sep)
                name = ".".join(rel[:-1] if rel[-1] == "__init__" else rel)
                with open(path, encoding="utf-8") as fh:
                    mods[name] = _Module(name, ast.parse(fh.read(), path), f == "__init__.py")
    sites = {}  # variable -> [(module, default or None)]

    def read(var, mod, default):
        if var and _VAR.fullmatch(var):
            sites.setdefault(var, []).append((mod.name, _text(default.value) if isinstance(default, ast.Constant)
                                              else None))

    for mod in mods.values():
        scopes = [(mod.top, mod.tree)] + [(_Scope(f), f) for f in ast.walk(mod.tree)
                                          if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
        helpers = {}  # function name -> (the parameter's index, its default) of a function reading its parameter
        for scope, f in scopes[1:]:
            params = [a.arg for a in f.args.args]
            for n in ast.walk(f):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args
                        and isinstance(n.args[0], ast.Name) and n.args[0].id in params):
                    helpers[f.name] = (params.index(n.args[0].id), n.args[1] if len(n.args) > 1 else None)
        for scope, f in scopes:
            for n in ast.walk(f) if f is not mod.tree else _outside_functions(mod.tree):
                if isinstance(n, ast.Call) and n.args:
                    fn = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
                    if fn in ("get", "getenv"):
                        dflt = n.args[1] if len(n.args) > 1 else None
                        read(_resolve(n.args[0], mod, scope, n.lineno, mods), mod, dflt)
                    elif fn in helpers and isinstance(n.func, ast.Name) and len(n.args) > helpers[fn][0]:
                        read(_resolve(n.args[helpers[fn][0]], mod, scope, n.lineno, mods), mod, helpers[fn][1])
                elif isinstance(n, ast.Subscript) and _mapping(n.value) in _ENVIRON:
                    read(_resolve(n.slice, mod, scope, n.lineno, mods), mod, None)
                elif (isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.In, ast.NotIn))
                      and _mapping(n.comparators[0]) in _ENVIRON):
                    read(_resolve(n.left, mod, scope, n.lineno, mods), mod, None)
                elif isinstance(n, ast.Dict):  # (a settings registry: {field: (NAME, DEFAULT, parser)})
                    for row in n.values:
                        if (isinstance(row, ast.Tuple) and len(row.elts) == 3 and isinstance(row.elts[1], ast.Constant)
                                and isinstance(row.elts[2], (ast.Name, ast.Attribute, ast.Lambda))):
                            read(_resolve(row.elts[0], mod, scope, row.lineno, mods), mod, row.elts[1])
    out = {}
    for var, rows in sorted(sites.items()):
        out[var] = {}
        for m in sorted({m for m, _ in rows}):
            found = {d for n, d in rows if n == m and d is not None}
            out[var][m] = found.pop() if len(found) == 1 else None
    return out


def _adapter_caps() -> dict:
    """{engine: its capability module} of every engine adapter (``atrium/adapters/<engine>/caps.py``), by name."""
    import importlib

    base = os.path.join(HERE, "adapters")
    names = sorted(d for d in os.listdir(base) if os.path.isfile(os.path.join(base, d, "caps.py")))
    return {n: importlib.import_module(f".adapters.{n}.caps", __package__) for n in names}


def build() -> dict:
    """The manifest of this tree."""
    from .core.config import ENGINE_SWITCHES, PathConfig, PolicyConfig
    from .metrics import schema
    from .profiles.names import atrium_variables, service_flags
    from .service import protocol

    pol = _defaults(PolicyConfig)
    return {
        "schema": SCHEMA,
        "env": sorted(atrium_variables()),
        # where the source states it: the modules that read each variable and the default each read gives (env_reads)
        "env_reads": env_reads(),
        # every adapter's opt-in switches (its caps.SWITCHES), by engine
        "switches": [{"name": sw.name, "needs": sw.needs, "engine": engine}
                     for engine, caps in _adapter_caps().items() for sw in caps.SWITCHES],
        # core switches (PolicyConfig fields) made for another engine, off in every class the adapters declare
        "engine_switches": [{"name": n, "needs": needs} for n, needs in ENGINE_SWITCHES.items()],
        "service": {
            "flags": sorted("--" + f.replace("_", "-") for f in service_flags()),
            "policy": pol,
            "path": _defaults(PathConfig),
        },
        "profiles": {
            "loader": True,
            # the workload's priors are profile settings, unset in code (core/config.py PRIORS)
            "workload_priors_in_profile": pol.get("hot_window_s") is None,
        },
        "metrics": {"schema": schema.SCHEMA_VERSION, "stages": list(schema.STAGES)},
        # what a participant may declare (hello capabilities) or send that changes the service's behaviour
        "declared": {name: where for name, where in sorted(protocol.DECLARED.items())},
    }


def text() -> str:
    return json.dumps(build(), indent=1, sort_keys=True) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--write"]:
        with open(PATH, "w") as f:
            f.write(text())
        return 0
    if argv == ["--check"]:
        with open(PATH) as f:
            ok = f.read() == text()
        print("manifest: " + ("up to date" if ok else "stale: python3 -m tensorrt_llm._torch.pyexecutor.kv_cache.experimental.atrium.manifest --write"))
        return 0 if ok else 1
    if argv:
        print(__doc__)
        return 2
    sys.stdout.write(text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
