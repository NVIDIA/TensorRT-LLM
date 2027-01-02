# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Code contracts of Modeling V2 ops and their cells.

An entry computes a pure function of its arguments, so its ``CELLS`` cover its
whole input space. These checks keep that true. They read the source and import
nothing, so they run on any CPU machine.
"""

from __future__ import annotations

import ast
import functools
import inspect
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/modeling_v2"
_DEFAULT_ROOT = _ROOT
_UNIT_ROOT = Path(__file__).resolve().parent
_HAS_CLASS = re.compile(r"\bclass\b")
_HAS_DEFAULT = object()

# `ThopAttention` takes 115 arguments and validates only a few keyword-only
# parameters. `test_thop_attention_call_sites_use_keywords_only` checks that
# the direct calls under `modeling_v2/` pass keywords only.
_KEYWORD_ONLY_VALIDATOR_ALLOWLIST = frozenset(
    {
        ("modeling_v2/catalog/attention/thop_attention.py", "ThopAttention"),
    }
)


def _entry_files() -> list[Path]:
    """Find Python modules in the LLM and VisualGen Modeling V2 trees."""
    vg = _ROOT.parent / "visual_gen" / "modeling_v2"
    return sorted(
        p
        for base in (_ROOT, vg)
        if base.is_dir()
        for p in base.rglob("*.py")
        if p.name != "__init__.py" and "__pycache__" not in p.parts
    )


def test_entry_discovery_covers_shared_and_owned_ops(tmp_path, monkeypatch):
    root = tmp_path / "modeling_v2"
    entries = {
        root / "catalog/attention/shared.py",
        root / "eplb/eplb_route.py",
        root / "models/family/ops/shallow.py",
        root / "models/family/ops/attention/family.py",
        root / "models/family/ops/moe/nested/deep.py",
        root / "models/family/target/ops/attention/target.py",
        root / "models/family/target/drafter/ops/block.py",
        root / "models/family/target/modeling.py",
        tmp_path / "visual_gen/modeling_v2/catalog/attention/shared.py",
        tmp_path / "visual_gen/modeling_v2/models/family/ops/family.py",
        tmp_path / "visual_gen/modeling_v2/models/family/target/ops/target.py",
    }
    for path in entries:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        (path.parent / "__init__.py").touch()
    v1_op = tmp_path / "visual_gen/models/family/ops/legacy.py"
    v1_op.parent.mkdir(parents=True)
    v1_op.touch()
    monkeypatch.setattr(sys.modules[__name__], "_ROOT", root)
    assert set(_entry_files()) == entries


def _collect_op_entries() -> list[tuple[Path, ast.ClassDef]]:
    """Parse modules under the V2 trees and collect every OpWrapper subclass."""
    op_wrapper_bases = {"OpWrapper"}
    class_defs: list[tuple[Path, list[ast.ClassDef]]] = []
    for path in _entry_files():
        text = path.read_text()
        if _HAS_CLASS.search(text):
            tree = ast.parse(text)
            class_defs.append((path, [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]))
    changed = True
    while changed:
        changed = False
        for _, classes in class_defs:
            for node in classes:
                if node.name not in op_wrapper_bases and any(
                    isinstance(b, ast.Name) and b.id in op_wrapper_bases for b in node.bases
                ):
                    op_wrapper_bases.add(node.name)
                    changed = True
    found = []
    for path, classes in class_defs:
        if path.name.startswith("_"):
            continue
        for node in classes:
            if any(isinstance(b, ast.Name) and b.id in op_wrapper_bases for b in node.bases):
                found.append((path, node))
    return found


@functools.lru_cache(maxsize=1)
def _default_op_entries() -> tuple[tuple[Path, ast.ClassDef], ...]:
    return tuple(_collect_op_entries())


def _op_entries() -> list[tuple[Path, ast.ClassDef]]:
    """Every OpWrapper subclass, shared or owned, as (path, class node)."""
    if _ROOT == _DEFAULT_ROOT:
        return list(_default_op_entries())
    return _collect_op_entries()


def test_op_entries_discovers_nested_and_indirect_subclasses(tmp_path, monkeypatch):
    root = tmp_path / "modeling_v2"
    files = {
        root / "catalog/_base.py": "class BaseOp(OpWrapper):\n    pass\n",
        root / "models/family/ops/shallow.py": "class ShallowOp(OpWrapper):\n    pass\n",
        root / "models/family/ops/moe/nested/deep.py": "class DeepOp(BaseOp):\n    pass\n",
        root / "models/family/target/drafter/ops/block.py": "class BlockOp(OpWrapper):\n    pass\n",
        root / "models/family/target/modeling.py": "class LoggedOp(ShallowOp):\n    pass\n",
    }
    for path, src in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src)
    monkeypatch.setattr(sys.modules[__name__], "_ROOT", root)
    found = {(p.relative_to(root).as_posix(), cls.name) for p, cls in _op_entries()}
    assert found == {
        ("models/family/ops/shallow.py", "ShallowOp"),
        ("models/family/ops/moe/nested/deep.py", "DeepOp"),
        ("models/family/target/drafter/ops/block.py", "BlockOp"),
        ("models/family/target/modeling.py", "LoggedOp"),
    }


def test_call_reads_no_instance_state():
    """`__call__` takes every argument explicitly.

    Once it reads an attribute of `self`, the arguments a cell drives it with are
    no longer its whole input, and `CELLS` covers only what that instance holds.
    """
    offenders = []
    for path, cls in _op_entries():
        for node in cls.body:
            if not isinstance(node, ast.FunctionDef) or node.name != "__call__":
                continue
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Attribute)
                    and isinstance(inner.value, ast.Name)
                    and inner.value.id == "self"
                ):
                    offenders.append(
                        f"{path.relative_to(_ROOT.parent)}:{inner.lineno} self.{inner.attr}"
                    )
    assert not offenders, (
        "__call__ must take every argument explicitly; these read instance state: "
        + ", ".join(offenders)
    )


def _ast_signature(fn: ast.FunctionDef) -> inspect.Signature:
    """Build an `inspect.Signature` for a method AST without `self`."""
    a = fn.args
    pos_all = [*a.posonlyargs, *a.args]
    n_posonly = len(a.posonlyargs)
    pos_defaults = [inspect.Parameter.empty] * (len(pos_all) - len(a.defaults)) + [
        _HAS_DEFAULT
    ] * len(a.defaults)
    params: list[inspect.Parameter] = []
    for idx, (arg, default) in enumerate(zip(pos_all, pos_defaults)):
        if idx == 0:
            continue
        kind = (
            inspect.Parameter.POSITIONAL_ONLY
            if idx < n_posonly
            else inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
        params.append(inspect.Parameter(arg.arg, kind, default=default))
    if a.vararg is not None:
        params.append(inspect.Parameter(a.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        d = inspect.Parameter.empty if default is None else _HAS_DEFAULT
        params.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY, default=d))
    if a.kwarg is not None:
        params.append(inspect.Parameter(a.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
    return inspect.Signature(params)


def _check_validator(call: inspect.Signature, valid: inspect.Signature, *, keywords_only=False):
    """Probe omitted defaults, keyword calls and the full positional layout without importing ops."""
    params = list(call.parameters.values())
    pos = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    named = [p for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    for kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
        if any(p.kind == kind for p in params) and not any(
            p.kind == kind for p in valid.parameters.values()
        ):
            raise TypeError(f"does not accept {kind.description} arguments")

    for required_only in (True, False):
        args = [
            p.name
            for p in pos
            if p.kind == p.POSITIONAL_ONLY and (not required_only or p.default is p.empty)
        ]
        kwargs = {p.name: p.name for p in named if not required_only or p.default is p.empty}
        valid.bind(*args, **kwargs)
    if keywords_only:
        return

    # Each name is a distinct sentinel. Binding alone misses shifts into a reference-only slot.
    bound = valid.bind(
        *(p.name for p in pos), **{p.name: p.name for p in named if p.kind == p.KEYWORD_ONLY}
    )
    varargs = next((p.name for p in valid.parameters.values() if p.kind == p.VAR_POSITIONAL), None)
    vararg_values = set(bound.arguments.get(varargs, ())) if varargs is not None else set()
    for p in pos:
        target = valid.parameters.get(p.name)
        if target is None or target.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            if p.name not in vararg_values:
                raise TypeError(f"binds positional {p.name} to a different slot")
            continue
        if target.kind == p.KEYWORD_ONLY:
            raise TypeError(f"accepts {p.name} only by keyword")
        if bound.arguments.get(p.name) != p.name:
            raise TypeError(f"binds positional {p.name} to a different slot")


def test_is_valid_accepts_everything_call_accepts():
    """Check the argument layouts that `validating()` forwards to directly declared validators."""
    problems = []
    for path, cls in _op_entries():
        funcs = {
            n.name: n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name in ("__call__", "reference", "is_valid")
        }
        call = funcs.get("__call__")
        if call is None:
            continue
        rel = path.relative_to(_ROOT.parent).as_posix()
        bad_self = False
        for name, fn in funcs.items():
            params = [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]
            if not params or params[0] != "self":
                problems.append(f"{rel}: {cls.name}.{name} first param is not self")
                if name in ("__call__", "is_valid"):
                    bad_self = True
        if bad_self:
            continue

        is_valid = funcs.get("is_valid")
        if is_valid is None:
            continue
        try:
            _check_validator(
                _ast_signature(call),
                _ast_signature(is_valid),
                keywords_only=(rel, cls.name) in _KEYWORD_ONLY_VALIDATOR_ALLOWLIST,
            )
        except TypeError as exc:
            problems.append(f"{rel}: {cls.name}.is_valid {exc}")
    assert not problems, "; ".join(problems)


@pytest.mark.parametrize(
    ("call", "validator", "error"),
    [
        ("x, y, z", "x, **kwargs", "too many positional"),
        ("x, y=1, flag=True", "x, *args, flag=True, **kwargs", "only by keyword"),
        ("x, out=None", "x, scale=None, out=None", "different slot"),
        ("x, out=None", "x, reference_scale=None, **kwargs", "different slot"),
        ("x, y=None", "x, y", "missing a required argument"),
        ("x, *, scale=None", "x", "unexpected keyword"),
        ("x, y=1, *, flag=True", "x, *args, flag=True, **kwargs", None),
        ("x, /, out=None", "x, /, out=None, *, scale=None", None),
    ],
)
def test_is_valid_signature_contract_cases(call, validator, error):
    def signature(params):
        return _ast_signature(ast.parse(f"def f(self, {params}): pass").body[0])

    if error:
        with pytest.raises(TypeError, match=error):
            _check_validator(signature(call), signature(validator))
    else:
        _check_validator(signature(call), signature(validator))


def _thop_attention_call_stats(root: Path) -> tuple[int, list[str]]:
    """Count `thop_attention` call sites under `root` and list any with positional arguments."""
    total = 0
    positional: list[str] = []
    module = "catalog.attention.thop_attention"
    for path in sorted(root.rglob("*.py")):
        text = path.read_text()
        if "thop_attention" not in text or "__pycache__" in path.parts:
            continue
        tree = ast.parse(text)
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith(module):
                names.update(a.asname or a.name for a in node.names if a.name == "thop_attention")
            elif isinstance(node, ast.ImportFrom) and (node.module or "").endswith(
                "catalog.attention"
            ):
                names.update(
                    f"{a.asname or a.name}.thop_attention"
                    for a in node.names
                    if a.name == "thop_attention"
                )
            elif isinstance(node, ast.Import):
                names.update(
                    f"{a.asname or a.name}.thop_attention"
                    for a in node.names
                    if a.name.endswith(module)
                )
        if not names:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(
                node.func, (ast.Name, ast.Attribute)
            ):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else ast.unparse(node.func)
            if name not in names:
                continue
            total += 1
            if node.args:
                positional.append(f"{path.relative_to(root.parent)}:{node.lineno}")
    return total, positional


def test_thop_attention_call_sites_use_keywords_only():
    """Direct calls to the imported `thop_attention` wrapper pass keywords only."""
    total, positional = _thop_attention_call_stats(_ROOT)
    assert total > 0, "expected at least one thop_attention call site under modeling_v2"
    assert not positional, (
        "thop_attention validates keyword-only args; these call sites pass positional args: "
        + ", ".join(positional)
    )


def test_thop_attention_call_site_check_catches_positional_args(tmp_path):
    root = tmp_path / "modeling_v2"
    caller = root / "models/family/modeling.py"
    caller.parent.mkdir(parents=True)
    caller.write_text(
        "from tensorrt_llm._torch.modeling_v2.catalog.attention.thop_attention import (\n"
        "    thop_attention as attn,\n"
        ")\n"
        "attn(q=1, num_heads=8, num_kv_heads=2)\n"
        "attn(1, num_heads=8, num_kv_heads=2)\n"
    )
    total, positional = _thop_attention_call_stats(root)
    assert total == 2
    assert positional == ["modeling_v2/models/family/modeling.py:5"]


# `CELLS = certified_cells(op, TARGET_CELLS)`; the test function's own name
# `test_certified_cells(` does not count as driving the cells.
_DRIVES_TARGET_CELLS = re.compile(r"^CELLS\s*=\s*certified_cells\((\w+),\s*TARGET_CELLS\)", re.M)
# A test of several entries passes each one's cells through `certified_cells(entry,
# <ENTRY>_TARGET_CELLS)` in its table of (entry, cells, check).
_DRIVES_ENTRY_TARGET_CELLS = re.compile(
    r"certified_cells\(\s*[\w.]+,\s*\w*(?:TARGET_CELLS|target_cells)\s*\)"
)


def _visual_gen_test_sources(entry: Path, vg: Path) -> list[str]:
    """Return VisualGen unit test sources that own `entry`."""
    owner = entry.parent.relative_to(vg)
    if owner.parts and owner.parts[0] == "catalog":
        cat_dir = _UNIT_ROOT.parent / "visual_gen" / "modeling_v2" / owner
        candidates = (
            cat_dir / f"test_{entry.name}",
            cat_dir / "multi_gpu" / f"test_{entry.name}",
        )
        return [path.read_text() for path in candidates if path.is_file()]
    if "ops" in owner.parts:
        owner = Path(*owner.parts[: owner.parts.index("ops")])
    test_dir = _UNIT_ROOT.parent / "visual_gen" / "modeling_v2" / owner
    if not test_dir.is_dir():
        return []
    return [t.read_text() for t in test_dir.rglob("test_*.py")]


def test_every_entry_with_cells_has_a_test_that_drives_them():
    """A cell list no test runs reads as coverage that does not exist.

    An entry that declares `Cell(` needs a test that names both the entry and
    `.CELLS`, or assigns `CELLS = certified_cells(op, TARGET_CELLS)` (in a test of
    several entries, `certified_cells(entry, <ENTRY>_TARGET_CELLS)`),
    which drives the entry's cells and its targets'. This reads the source, so it
    shows that some test refers to the cells, not that they ran.
    VisualGen tests live under their catalog category, family or target.
    """
    llm_sources = [t.read_text() for t in _UNIT_ROOT.rglob("*.py")] if _UNIT_ROOT.is_dir() else []
    vg = _ROOT.parent / "visual_gen" / "modeling_v2"
    undriven = []
    for entry in sorted({path for path, _ in _op_entries()}):
        if "Cell(" not in entry.read_text():
            continue
        sources = _visual_gen_test_sources(entry, vg) if entry.is_relative_to(vg) else llm_sources
        if not any(
            entry.stem in src
            and (
                ".CELLS" in src
                or _DRIVES_TARGET_CELLS.search(src)
                or _DRIVES_ENTRY_TARGET_CELLS.search(src)
            )
            for src in sources
        ):
            undriven.append(str(entry.relative_to(_ROOT.parent)))
    assert not undriven, (
        f"{len(undriven)} entry(ies) declare cells that no test drives: "
        f"{', '.join(undriven)}. Parametrize the entry's test off its CELLS."
    )


def test_cells_check_guards_visual_gen_non_ops_paths(tmp_path, monkeypatch):
    """Non-`ops/` VisualGen files mentioning `Cell(` resolve cleanly without `ValueError`."""
    root = tmp_path / "src/modeling_v2"
    unit_root = tmp_path / "tests/modeling_v2"
    root.mkdir(parents=True)
    unit_root.mkdir(parents=True)
    vg_model = tmp_path / "src/visual_gen/modeling_v2/models/family/modeling.py"
    vg_model.parent.mkdir(parents=True)
    vg_model.write_text("# comment mentioning Cell( in a non-entry file\n")
    vg_op = tmp_path / "src/visual_gen/modeling_v2/models/family/inline_op.py"
    vg_op.write_text("class InlineOp(OpWrapper):\n    CELLS = (Cell(why='x', spec={}),)\n")
    vg_test = tmp_path / "tests/visual_gen/modeling_v2/models/family/test_inline_op.py"
    vg_test.parent.mkdir(parents=True)
    vg_test.write_text("import inline_op\nCELLS = inline_op.CELLS\n")
    monkeypatch.setattr(sys.modules[__name__], "_ROOT", root)
    monkeypatch.setattr(sys.modules[__name__], "_UNIT_ROOT", unit_root)
    test_every_entry_with_cells_has_a_test_that_drives_them()


def _target_cells_tests() -> list[Path]:
    return sorted(
        p
        for area in _UNIT_ROOT.iterdir()
        if area.is_dir() and area.name != "models"
        for p in area.rglob("test_modeling_v2_*.py")
        if "TARGET_CELLS" in p.read_text()
    )


def _target_code(target_dir: Path) -> list[Path]:
    """A target's code: the files of its directory, and the modules of its family
    (the parent directory) that those files import, directly or through another
    family module."""
    family_dir = target_dir.parent
    family_package = ".".join(
        (
            "tensorrt_llm",
            "_torch",
            "modeling_v2",
            *family_dir.relative_to(_ROOT).parts,
        )
    )
    code = [p for p in target_dir.rglob("*.py") if "__pycache__" not in p.parts]
    seen = set(code)
    for source in code:  # grows as family modules are found
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = node.module or ""
            if node.level:
                base = source.parents[node.level - 1]
            elif module == family_package or module.startswith(family_package + "."):
                base, module = family_dir, module[len(family_package) + 1 :]
            else:
                continue
            path = base.joinpath(*module.split(".")) if module else base
            for candidate in (
                path.with_suffix(".py"),
                *(path / f"{a.name}.py" for a in node.names),
            ):
                if (
                    candidate.is_file()
                    and family_dir in candidate.parents
                    and candidate not in seen
                ):
                    seen.add(candidate)
                    code.append(candidate)
    return code


def _eplb_imports(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """Map local names to their V2 EPLB module and original name."""
    prefix = "tensorrt_llm._torch.modeling_v2.eplb."
    return {
        alias.asname or alias.name: (node.module.removeprefix(prefix), alias.name)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(prefix)
        for alias in node.names
    }


def _calls_eplb(source: str, module: str, name: str) -> bool:
    tree = ast.parse(source)
    imports = _eplb_imports(tree)
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and imports.get(node.func.id) == (module, name)
        for node in ast.walk(tree)
    )


def test_eplb_call_requires_the_imported_helper():
    source = "from tensorrt_llm._torch.modeling_v2.eplb.eplb import eplb_call as call, eplb_slots\n"
    assert _calls_eplb(source + "call(layer, ids)", "eplb", "eplb_call")
    assert not _calls_eplb(source + "eplb_slots(config, idx, n)", "eplb", "eplb_call")
    assert not _calls_eplb(source + "call(layer, ids)", "adaptive_eplb", "eplb_call")


@pytest.mark.parametrize(
    "test", _target_cells_tests(), ids=lambda p: str(p.relative_to(_UNIT_ROOT))
)
def test_target_cells_feed_entries_the_target_calls(test):
    """An entry test's `TARGET_CELLS` hold the shapes each target calls the entry with.

    An entry test mirrors `catalog/<area>/<entry>.py`. For EPLB, the target
    calls `eplb_call` and the layer calls `eplb_route`. Check both calls:
    using `eplb_slots` during weight loading alone does not exercise routing.
    """
    area = test.relative_to(_UNIT_ROOT).parts[0]
    entry = test.stem.removeprefix("test_modeling_v2_")
    text = test.read_text()
    cells = _DRIVES_TARGET_CELLS.search(text)
    assert cells, f"{test.name}: declares TARGET_CELLS but never passes them to certified_cells"
    assert re.search(r'parametrize\(\s*"cell",\s*CELLS\b', text), (
        f"{test.name}: test_certified_cells does not parametrize over CELLS"
    )
    tree = ast.parse(text)
    is_eplb = (area, entry) == ("moe", "eplb")
    if is_eplb:
        assert _eplb_imports(tree).get(cells[1]) == ("eplb_route", "eplb_route"), (
            f"{test.name}: certified_cells must use eplb_route from eplb/eplb_route.py"
        )
        assert (_ROOT / "eplb" / "eplb_route.py").is_file()
        source = _ROOT / "eplb" / "eplb.py"
        assert _calls_eplb(source.read_text(), "eplb_route", "eplb_route"), (
            f"{source} never calls eplb_route"
        )
    else:
        assert (_ROOT / "catalog" / area / f"{entry}.py").is_file(), (
            f"{test.name}: declares TARGET_CELLS but mirrors no catalog/{area}/{entry}.py"
        )
    targets = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "TARGET_CELLS":
            targets = [ast.literal_eval(k) for k in node.value.keys]
    assert targets, f"{test.name}: TARGET_CELLS is not a dict literal keyed by target directory"
    for target in targets:
        target_dir = _ROOT / "models" / target
        assert target_dir.is_dir(), f"{test.name}: {target!r} is not a directory under models/"
        sources = _target_code(target_dir)
        if is_eplb:
            assert any(_calls_eplb(p.read_text(), "eplb", "eplb_call") for p in sources), (
                f"{test.name}: {target} never calls eplb_call"
            )
            continue
        used = "".join(p.read_text() for p in sources)
        assert re.search(rf"catalog\.{area}\.{entry} import", used), (
            f"{test.name}: declares cells for {target}, which never imports {area}/{entry}"
        )
