# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Code contracts of Modeling V2 ops and their cells.

An entry computes a pure function of its arguments, so its ``CELLS`` cover its
whole input space. These checks keep that true. They read the source and import
nothing, so they run on any CPU machine.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/modeling_v2"
_UNIT_ROOT = Path(__file__).resolve().parent


def _entry_files() -> list[Path]:
    """Find op modules in the catalogs, EPLB, families and targets."""
    shared = (_ROOT / "catalog").glob("*/*.py")
    eplb = (_ROOT / "eplb").glob("*.py")
    vg = _ROOT.parent / "visual_gen" / "modeling_v2"
    vg_catalog = (vg / "catalog").glob("*/*.py")
    vg_family = (vg / "models").glob("*/ops/**/*.py")
    vg_target = (vg / "models").glob("*/*/ops/**/*.py")
    family = (_ROOT / "models").glob("*/ops/*/*.py")
    owned = (_ROOT / "models").glob("*/*/ops/*/*.py")
    return sorted(
        p
        for p in (*shared, *eplb, *vg_catalog, *vg_family, *vg_target, *family, *owned)
        if p.name != "__init__.py"
    )


def test_entry_discovery_covers_shared_and_owned_ops(tmp_path, monkeypatch):
    root = tmp_path / "modeling_v2"
    entries = {
        root / "catalog/attention/shared.py",
        root / "eplb/eplb_route.py",
        root / "models/family/ops/attention/family.py",
        root / "models/family/target/ops/attention/target.py",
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


def _op_entries() -> list[tuple[Path, ast.ClassDef]]:
    """Every OpWrapper subclass, shared or owned, as (path, class node)."""
    op_wrapper_bases = {"OpWrapper"}
    parsed = [(path, ast.parse(path.read_text())) for path in _entry_files()]
    changed = True
    while changed:
        changed = False
        for _, tree in parsed:
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ClassDef)
                    and node.name not in op_wrapper_bases
                    and any(
                        isinstance(b, ast.Name) and b.id in op_wrapper_bases for b in node.bases
                    )
                ):
                    op_wrapper_bases.add(node.name)
                    changed = True
    found = []
    for path, tree in parsed:
        if path.name.startswith("_"):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(
                isinstance(b, ast.Name) and b.id in op_wrapper_bases for b in node.bases
            ):
                found.append((path, node))
    return found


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


def test_is_valid_accepts_everything_call_accepts():
    """`is_valid` accepts every argument `__call__` accepts.

    `validating()` forwards the call's full argument set to `is_valid`, so
    `is_valid` names each of them or absorbs the rest with `**kwargs`. An entry
    without its own `is_valid` inherits the base class's `(*args, **kwargs)`.
    `reference` is not checked: a cell calls it with the cell's own arguments.
    The first parameter of `__call__`, `reference` and `is_valid` is `self`, so
    the comparison does not drop a real argument.
    """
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
        for name, fn in funcs.items():
            params = [a.arg for a in fn.args.args]
            if not params or params[0] != "self":
                problems.append(
                    f"{path.relative_to(_ROOT.parent)}: {cls.name}.{name} first param is not self"
                )

        is_valid = funcs.get("is_valid")
        if is_valid is None or is_valid.args.kwarg is not None:
            continue
        call_names = {a.arg for a in call.args.args + call.args.kwonlyargs} - {"self"}
        valid_names = {a.arg for a in is_valid.args.args + is_valid.args.kwonlyargs} - {"self"}
        missing = sorted(call_names - valid_names)
        if missing:
            problems.append(
                f"{path.relative_to(_ROOT.parent)}: {cls.name}.is_valid does not accept "
                f"{missing} that __call__ accepts, and has no ** absorber"
            )
    assert not problems, "; ".join(problems)


# `CELLS = certified_cells(op, TARGET_CELLS)`; the test function's own name
# `test_certified_cells(` does not count as driving the cells.
_DRIVES_TARGET_CELLS = re.compile(r"^CELLS\s*=\s*certified_cells\((\w+),\s*TARGET_CELLS\)", re.M)
# A test of several entries passes each one's cells through `certified_cells(entry,
# <ENTRY>_TARGET_CELLS)` in its table of (entry, cells, check).
_DRIVES_ENTRY_TARGET_CELLS = re.compile(
    r"certified_cells\(\s*[\w.]+,\s*\w*(?:TARGET_CELLS|target_cells)\s*\)"
)


def test_every_entry_with_cells_has_a_test_that_drives_them():
    """A cell list no test runs reads as coverage that does not exist.

    An entry that declares `Cell(` needs a test that names both the entry and
    `.CELLS`, or assigns `CELLS = certified_cells(op, TARGET_CELLS)` (in a test of
    several entries, `certified_cells(entry, <ENTRY>_TARGET_CELLS)`),
    which drives the entry's cells and its targets'. This reads the source, so it
    shows that some test refers to the cells, not that they ran.
    VisualGen tests live under their catalog category, family or target.
    """
    llm_sources = [t.read_text() for t in _UNIT_ROOT.rglob("*.py")]
    vg = _ROOT.parent / "visual_gen" / "modeling_v2"
    undriven = []
    for entry in _entry_files():
        if "Cell(" not in entry.read_text():
            continue
        sources = llm_sources
        if entry.is_relative_to(vg):
            owner = entry.parent.relative_to(vg)
            if owner.parts[0] == "catalog":
                mirror = (
                    _UNIT_ROOT.parent / "visual_gen" / "modeling_v2" / owner / f"test_{entry.name}"
                )
                sources = [mirror.read_text()] if mirror.is_file() else []
            else:
                owner = Path(*owner.parts[: owner.parts.index("ops")])
                test_dir = _UNIT_ROOT.parent / "visual_gen" / "modeling_v2" / owner
                sources = [t.read_text() for t in test_dir.rglob("test_*.py")]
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
