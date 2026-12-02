# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Code contracts of the catalog entries and their cells.

An entry computes a pure function of its arguments, so its ``CELLS`` cover its
whole input space. These checks keep that true. They read the source and import
nothing, so they run on any CPU machine.
"""

from __future__ import annotations

import ast
import functools
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[4] / "tensorrt_llm/_torch/modeling_v2"
_UNIT_ROOT = Path(__file__).resolve().parent


def _entry_files() -> list[Path]:
    """Entry modules in the shared catalogs, model families and targets, and every other
    module that defines an op (`_op_classes`), such as `ops/*.py` or a target's `modeling.py`."""
    shared = (_ROOT / "catalog").glob("*/*.py")
    vg = _ROOT.parent / "visual_gen" / "modeling_v2"
    vg_catalog = (vg / "catalog").glob("*/*.py")
    vg_family = (vg / "models").glob("*/ops/**/*.py")
    vg_target = (vg / "models").glob("*/*/ops/**/*.py")
    family = (_ROOT / "models").glob("*/ops/*/*.py")
    owned = (_ROOT / "models").glob("*/*/ops/*/*.py")
    discovered = {path for path, _node, _bases in _op_classes().values()}
    return sorted(
        {
            p
            for p in (*shared, *vg_catalog, *vg_family, *vg_target, *family, *owned)
            if p.name != "__init__.py"
        }
        | discovered
    )


def _op_roots() -> tuple[Path, ...]:
    return (_ROOT, _ROOT.parent / "visual_gen" / "modeling_v2")


@functools.lru_cache(maxsize=None)
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def _module_name(path: Path) -> str:
    parts = path.relative_to(_ROOT.parents[2]).with_suffix("").parts
    return ".".join(parts[:-1] if path.name == "__init__.py" else parts)


def _module_path(module: str) -> Path | None:
    """The source file of a dotted module under the op roots, or None."""
    base = _ROOT.parents[2].joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file() and any(root in path.parents for root in _op_roots()):
            return path
    return None


@functools.lru_cache(maxsize=None)
def _imported_names(path: Path) -> dict[str, tuple[str, str | None]]:
    """Local name -> (absolute module, imported name); the name is None for `import m as x`."""
    package = _module_name(path)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]
    names = {}
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                base = package.split(".")[: len(package.split(".")) - node.level + 1]
                module = ".".join([*base, *([module] if module else [])])
            for alias in node.names:
                names[alias.asname or alias.name] = (module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = (alias.name, None)
    return names


def _resolve_class(module: str, name: str, depth: int = 0) -> tuple[Path, str] | None:
    """The (file, class name) that `name` in `module` binds, following re-exports."""
    path = _module_path(module)
    if path is None or depth > 8:
        return None
    if any(isinstance(n, ast.ClassDef) and n.name == name for n in _tree(path).body):
        return path, name
    imported = _imported_names(path).get(name)
    if imported and imported[1] is not None:
        return _resolve_class(imported[0], imported[1], depth + 1)
    return None


def _resolve_base(path: Path, base: ast.expr) -> tuple[Path, str] | None:
    if isinstance(base, ast.Name):
        return _resolve_class(_module_name(path), base.id)
    if isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name):
        imported = _imported_names(path).get(base.value.id)
        if imported:
            module = imported[0] if imported[1] is None else f"{imported[0]}.{imported[1]}"
            return _resolve_class(module, base.attr)
    return None


def _op_wrapper() -> tuple[Path, str]:
    return _ROOT / "catalog" / "_op.py", "OpWrapper"


@functools.lru_cache(maxsize=None)
def _op_classes_under(roots: tuple[Path, ...]) -> dict:
    """(file, class name) -> (file, class node, op bases) for every class whose bases
    resolve, through the imports of its module, to `OpWrapper` or to another op class.

    A file is parsed only once its text names `OpWrapper` or an op class found so far
    in a `class X(...)` line; the import resolution then decides.
    """
    texts = {
        p: p.read_text()
        for root in roots
        for p in sorted(root.rglob("*.py"))
        if "__pycache__" not in p.parts
    }
    wrapper = _op_wrapper()
    ops = {}
    names = {wrapper[1]}
    while True:
        alternatives = "|".join(sorted(map(re.escape, names)))
        candidate = re.compile(rf"^\s*class \w+\([^)]*\b(?:{alternatives})\b", re.M)
        grew = False
        for path, text in texts.items():
            if not candidate.search(text):
                continue
            for node in ast.walk(_tree(path)):
                if not isinstance(node, ast.ClassDef) or (path, node.name) in ops:
                    continue
                bases = [_resolve_base(path, b) for b in node.bases]
                bases = [b for b in bases if b == wrapper or b in ops]
                if bases:
                    ops[(path, node.name)] = (path, node, bases)
                    names.add(node.name)
                    grew = True
        if not grew:
            return ops


def _op_classes() -> dict:
    return _op_classes_under(_op_roots())


def test_op_discovery_follows_subclasses_outside_ops_dirs(tmp_path, monkeypatch):
    """An op is any `OpWrapper` subclass, direct or through another op, wherever it lives."""
    root = tmp_path / "tensorrt_llm/_torch/modeling_v2"
    files = {
        "catalog/_op.py": "class OpWrapper:\n    pass\n",
        "catalog/attention/shared.py": (
            "from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper\n"
            "class Shared(OpWrapper):\n    pass\n"
        ),
        "models/fam/ops/flat.py": "from ....catalog._op import OpWrapper\nclass Flat(OpWrapper):\n    pass\n",
        "models/fam/ops/__init__.py": "from .flat import Flat as Reexported\n",
        "models/fam/tgt/modeling.py": (
            "from ..ops import Reexported\nfrom ..ops import flat\n"
            "class Engaged(Reexported):\n    pass\n"
            "class ViaModule(flat.Flat):\n    pass\n"
            "class Plain:\n    pass\n"
            "class Unrelated(Plain):\n    pass\n"
        ),
    }
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.setattr(sys.modules[__name__], "_ROOT", root)
    found = {(p.relative_to(root).as_posix(), n) for p, n in _op_classes()}
    assert found == {
        ("catalog/attention/shared.py", "Shared"),
        ("models/fam/ops/flat.py", "Flat"),
        ("models/fam/tgt/modeling.py", "Engaged"),
        ("models/fam/tgt/modeling.py", "ViaModule"),
    }


def test_entry_discovery_covers_shared_and_owned_ops(tmp_path, monkeypatch):
    root = tmp_path / "modeling_v2"
    entries = {
        root / "catalog/attention/shared.py",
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


def _catalog_entries() -> list[tuple[Path, ast.ClassDef]]:
    """Every OpWrapper subclass, direct or through another op, as (path, class node)."""
    return [
        (path, node)
        for path, node, _bases in sorted(
            _op_classes().values(), key=lambda v: (str(v[0]), v[1].lineno)
        )
    ]


def test_call_reads_no_instance_state():
    """`__call__` takes every argument explicitly.

    Once it reads an attribute of `self`, the arguments a cell drives it with are
    no longer its whole input, and `CELLS` covers only what that instance holds.
    """
    offenders = []
    for path, cls in _catalog_entries():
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
    for path, cls in _catalog_entries():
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
_DRIVES_TARGET_CELLS = re.compile(r"^CELLS\s*=\s*certified_cells\(\w+,\s*TARGET_CELLS\)", re.M)


def _undriven_entries() -> list[str]:
    """Entry modules with cells that no test names together with `.CELLS`."""
    # This file names entries and `.CELLS` in its own baseline, which drives nothing.
    llm_sources = [t.read_text() for t in _UNIT_ROOT.rglob("*.py") if t != Path(__file__)]
    vg = _ROOT.parent / "visual_gen" / "modeling_v2"
    ops = _op_classes()
    with_cells = {
        path
        for key, (path, node, _bases) in ops.items()
        if _op_key(path, node.name) not in _ABSTRACT_OPS
        and not _is_empty(_op_member(ops, key, "CELLS"))
    }
    undriven = []
    for entry in _entry_files():
        if "Cell(" not in entry.read_text() and entry not in with_cells:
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
                cut = owner.parts.index("ops") if "ops" in owner.parts else len(owner.parts)
                owner = Path(*owner.parts[:cut])
                test_dir = _UNIT_ROOT.parent / "visual_gen" / "modeling_v2" / owner
                sources = [t.read_text() for t in test_dir.rglob("test_*.py")]
        if not any(
            entry.stem in src and (".CELLS" in src or _DRIVES_TARGET_CELLS.search(src))
            for src in sources
        ):
            undriven.append(entry.relative_to(_ROOT.parent).as_posix())
    return undriven


def test_every_entry_with_cells_has_a_test_that_drives_them():
    """A cell list no test runs reads as coverage that does not exist.

    An entry that declares `Cell(`, or holds an op with non-empty CELLS, needs a test
    that names both the entry and `.CELLS`, or assigns
    `CELLS = certified_cells(op, TARGET_CELLS)`, which drives the entry's cells and its
    targets'. This reads the source, so it shows that some test refers to the cells, not
    that they ran. VisualGen tests live under their catalog category, family or target.
    Entries in `_UNVERIFIED_BASELINE` are exempt until fixed.
    """
    undriven = [e for e in _undriven_entries() if f"{e}: {_UNDRIVEN}" not in _UNVERIFIED_BASELINE]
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


@pytest.mark.parametrize(
    "test", _target_cells_tests(), ids=lambda p: str(p.relative_to(_UNIT_ROOT))
)
def test_target_cells_feed_entries_the_target_calls(test):
    """An entry test's `TARGET_CELLS` hold the shapes each target calls the entry with.

    The test sits under `<area>/`, including component subdirectories such as
    `moe/ops/`, and mirrors `catalog/<area>/<entry>.py`. Each key is a target
    directory under `models/`, and that target's code (its directory and the
    family modules it imports) imports the entry: a cell for an entry the target
    never calls certifies nothing it runs.
    """
    area = test.relative_to(_UNIT_ROOT).parts[0]
    entry = test.stem.removeprefix("test_modeling_v2_")
    assert (_ROOT / "catalog" / area / f"{entry}.py").is_file(), (
        f"{test.name}: declares TARGET_CELLS but mirrors no catalog/{area}/{entry}.py"
    )
    text = test.read_text()
    assert _DRIVES_TARGET_CELLS.search(text), (
        f"{test.name}: declares TARGET_CELLS but never passes them to certified_cells"
    )
    assert re.search(r'parametrize\(\s*"cell",\s*CELLS\b', text), (
        f"{test.name}: test_certified_cells does not parametrize over CELLS"
    )
    targets = None
    for node in ast.parse(text).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "TARGET_CELLS":
            targets = [ast.literal_eval(k) for k in node.value.keys]
    assert targets, f"{test.name}: TARGET_CELLS is not a dict literal keyed by target directory"
    for target in targets:
        target_dir = _ROOT / "models" / target
        assert target_dir.is_dir(), f"{test.name}: {target!r} is not a directory under models/"
        used = "".join(p.read_text() for p in _target_code(target_dir))
        assert re.search(rf"catalog\.{area}\.{entry} import", used), (
            f"{test.name}: declares cells for {target}, which never imports {area}/{entry}"
        )


# Op classes that are not ops of their own, as ``<path under _torch>::<Class>``, with why. Each
# is a base its subclasses complete with `__call__`, `reference` or `CELLS`; the subclasses are
# checked. An entry is invalid once the class is no longer an op.
_ABSTRACT_OPS: dict[str, str] = {
    "modeling_v2/models/minimax_m3/ops/attention/draft_attention.py::DraftAttentionBase": (
        "the drafter attention call; each target's M3DraftAttention adds reference and CELLS"
    ),
    "modeling_v2/models/minimax_m3/ops/attention/draft_attention.py::GroupedDraftAttentionBase": (
        "adds the grouped-query reference; each target's M3DraftAttention adds CELLS"
    ),
    "modeling_v2/models/minimax_m3/ops/attention/msa.py::MsaAttentionBase": (
        "the MSA attention call; each target's M3MsaAttention adds reference and CELLS"
    ),
    "modeling_v2/models/minimax_m3/ops/attention/msa.py::GroupedMsaAttentionBase": (
        "adds the grouped-query reference; each target's M3MsaAttention adds CELLS"
    ),
    "modeling_v2/models/minimax_m3/ops/attention/m3_index_score.py::M3IndexScoreBase": (
        "the index-score call and reference; each target's M3IndexScore adds CELLS"
    ),
    "modeling_v2/models/minimax_m3/ops/comm/reference.py::McAllreduceNormReference": (
        "reference arithmetic only; each target's M3McAllreduceNorm adds the native call and CELLS"
    ),
    "modeling_v2/models/minimax_m3/ops/comm/reference.py::McFinalizeAllreduceNormReference": (
        "reference arithmetic only; each target's M3McFinalizeAllreduceNorm adds the native call "
        "and CELLS"
    ),
}

# Ops whose `reference` only raises NotImplementedError because the reference needs data the op
# does not get, as ``<path under _torch>::<Class>`` -> (the test under this directory that builds
# the reference, why the op cannot). An entry is invalid once the reference runs or the test is gone.
_REFERENCE_IN_TEST: dict[str, tuple[str, str]] = {
    "modeling_v2/models/qwen4_exp/ops/attention/verify_step_setup.py::VerifyStepSetup": (
        "models/qwen4_exp/ops/attention/test_modeling_v2_verify_step_setup.py",
        "the setup is checked against the composed ops it replaces, which the test runs",
    ),
    "modeling_v2/models/qwen4_exp/ops/gemm/fp8_gemv.py::Fp8GemvConv1d": (
        "models/qwen4_exp/ops/gemm/test_modeling_v2_fp8_gemv.py",
        "the fp32 reference needs the dequantized weight, which the op receives packed",
    ),
    "modeling_v2/models/qwen4_exp/ops/gemm/nvfp4_gemv.py::Nvfp4SplitGemvConv1d": (
        "models/qwen4_exp/ops/gemm/test_modeling_v2_nvfp4_gemv.py",
        "the fp32 reference needs the dequantized weight, which the op receives packed",
    ),
}

# Shrink-only baseline: ops that already break the verifiability contract, as
# ``<path under _torch>::<Class>: <what is missing>`` (``<path>: ...`` for a whole module).
# Nothing may be added; an entry must be removed once its op is fixed or gone (the test
# fails on a stale entry).
_UNVERIFIED_BASELINE: frozenset[str] = frozenset(
    {
        # kimi_k31
        "modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__tep/ops/norm/"
        "attn_res_mailbox_add_rmsnorm.py: no test drives its CELLS",
        "modeling_v2/models/kimi_k31/ops/spec/flashinfer_sample_from_logits.py: "
        "no test drives its CELLS",
        "modeling_v2/models/kimi_k31/ops/spec/fused_sample_from_logits.py: no test drives its CELLS",
        "modeling_v2/models/kimi_k31/ops/comm/rubin_lamport_push.py::RubinLamportFinish: no CELLS",
        "modeling_v2/models/kimi_k31/ops/comm/rubin_lamport_push.py::RubinLamportPush: no CELLS",
        # kimi_k3_vl
        "modeling_v2/models/kimi_k3_vl/ops/attention/fp4_mla_kv_append.py::Fp4MlaKvAppend: no CELLS",
        "modeling_v2/models/kimi_k3_vl/ops/attention/fp4_mla_kv_append.py::Fp4MlaKvAppend: "
        "reference only raises NotImplementedError",
        "modeling_v2/models/kimi_k3_vl/ops/attention/k3_fp4_mla_decode.py::K3Fp4MlaDecode: no CELLS",
        "modeling_v2/models/kimi_k3_vl/ops/attention/k3_fp4_mla_decode.py::K3Fp4MlaDecode: "
        "reference only raises NotImplementedError",
        "modeling_v2/models/kimi_k3_vl/ops/spec/k3_draft_ar_norm.py::K3DraftArNorm: no CELLS",
        "modeling_v2/models/kimi_k3_vl/ops/spec/k3_draft_embed.py::K3DraftEmbed: no CELLS",
        "modeling_v2/models/kimi_k3_vl/ops/spec/k3_draft_gemm_push.py::K3DraftGemmPush: no CELLS",
        # qwen4_exp
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/attention/"
        "qsa_index_scores_cute__prefill.py::QsaIndexScoresPrefill: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/attention/"
        "qsa_index_scores_groups_cute__decode.py::QsaIndexScoresGroups: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/attention/"
        "qsa_topk_rows_cute__prefill.py::QsaTopkRows: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/attention/"
        "qsa_triton_kernels__stable_jit.py::QsaPagedKvStoreStable: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/attention/"
        "qsa_triton_kernels__stable_jit.py::QsaPagedSparseGqaStable: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/moe/"
        "blockwise_gemm_grouped.py::BlockwiseGemmGrouped: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/moe/"
        "blockwise_gemm_grouped.py::BlockwiseGemmGroupedQuant: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/moe/"
        "moe_prefill_grouped__prefill.py::MoePrefillGrouped: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/ssm/"
        "gdn_inforward_tail.py::GdnInforwardConvSwap: no CELLS",
        "modeling_v2/models/qwen4_exp/qwen3_8_flash_next_fp8__sm_10x__default/ops/ssm/"
        "gdn_inforward_tail.py::GdnInforwardTail: no CELLS",
    }
)


_UNDRIVEN = "no test drives its CELLS"


def _op_key(path: Path, name: str) -> str:
    return f"{path.relative_to(_ROOT.parent).as_posix()}::{name}"


def _class_member(node: ast.ClassDef, name: str) -> ast.AST | None:
    """The method `name`, or the value assigned to `name`, in the class body."""
    for item in node.body:
        if isinstance(item, ast.FunctionDef) and item.name == name:
            return item
        if isinstance(item, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in item.targets
        ):
            return item.value
        if (
            isinstance(item, ast.AnnAssign)
            and isinstance(item.target, ast.Name)
            and item.target.id == name
        ):
            return item.value
    return None


def _op_member(ops: dict, key: tuple[Path, str], name: str) -> ast.AST | None:
    """`name` as the op sees it: its own, set on the class at module level, or inherited
    from its op bases (`OpWrapper`'s own `()` and abstract methods count as absent)."""
    path, node, bases = ops[key]
    found = _class_member(node, name)
    if found is None:
        for item in _tree(path).body:
            if isinstance(item, ast.Assign) and any(
                isinstance(t, ast.Attribute)
                and t.attr == name
                and isinstance(t.value, ast.Name)
                and t.value.id == node.name
                for t in item.targets
            ):
                found = item.value
    for base in bases:
        if found is None and base in ops:
            found = _op_member(ops, base, name)
    return found


def _is_empty(cells: ast.AST | None) -> bool:
    if cells is None:
        return True
    if isinstance(cells, (ast.Tuple, ast.List)):
        return not cells.elts
    return (
        isinstance(cells, ast.Call)
        and isinstance(cells.func, ast.Name)
        and cells.func.id in ("tuple", "list")
        and not cells.args
    )


def _only_raises_not_implemented(fn: ast.AST) -> bool:
    if not isinstance(fn, ast.FunctionDef):
        return False
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Raise):
        return False
    exc = body[0].exc
    if isinstance(exc, ast.Call):
        exc = exc.func
    return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"


def _cells_without_why(path: Path) -> list[int]:
    """Lines of literal `Cell(...)` calls whose `why` is missing or a blank string."""
    lines = []
    for node in ast.walk(_tree(path)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            (isinstance(func, ast.Name) and func.id == "Cell")
            or (isinstance(func, ast.Attribute) and func.attr == "Cell")
        ):
            continue
        why = node.args[0] if node.args else None
        why = next((k.value for k in node.keywords if k.arg == "why"), why)
        blank = isinstance(why, ast.Constant) and not (
            isinstance(why.value, str) and why.value.strip()
        )
        if why is None or blank:
            lines.append(node.lineno)
    return lines


def _unverified_ops() -> set[str]:
    """Every break of the op contract (rule 4): each concrete op has non-empty CELLS, a
    `reference` that does more than raise NotImplementedError (or a `_REFERENCE_IN_TEST`
    entry), each literal `Cell` under the op roots says `why`, and a test drives the cells of
    each module that has them."""
    ops = _op_classes()
    problems = set()
    for key, (path, node, _bases) in ops.items():
        name = _op_key(path, node.name)
        if name in _ABSTRACT_OPS:
            continue
        if _is_empty(_op_member(ops, key, "CELLS")):
            problems.add(f"{name}: no CELLS")
        reference = _op_member(ops, key, "reference")
        if reference is None:
            problems.add(f"{name}: no reference")
        elif _only_raises_not_implemented(reference) and name not in _REFERENCE_IN_TEST:
            problems.add(f"{name}: reference only raises NotImplementedError")
    problems.update(f"{entry}: {_UNDRIVEN}" for entry in _undriven_entries())
    cell_files = (
        p
        for root in _op_roots()
        for p in sorted(root.rglob("*.py"))
        if "__pycache__" not in p.parts and "Cell(" in p.read_text()
    )
    for path in cell_files:
        for line in _cells_without_why(path):
            problems.add(f"{path.relative_to(_ROOT.parent).as_posix()}:{line}: Cell without why")
    return problems


def test_every_op_can_be_verified():
    """Every op has CELLS, a reference that runs, and a `why` on each cell.

    `test_every_entry_with_cells_has_a_test_that_drives_them` covers the third part of
    "verified": a test that runs the cells against the reference.
    """
    problems = _unverified_ops()
    new = sorted(problems - _UNVERIFIED_BASELINE)
    stale = sorted(_UNVERIFIED_BASELINE - problems)
    assert not new, "Ops that cannot be verified (fix them; never extend the baseline):\n" + (
        "\n".join(new)
    )
    assert not stale, "_UNVERIFIED_BASELINE entries that are fixed or gone; remove them:\n" + (
        "\n".join(stale)
    )


def test_op_allowlists_name_current_ops():
    """`_ABSTRACT_OPS` and `_REFERENCE_IN_TEST` name live ops, each with a reason, and a
    reference-in-test entry names a test that exists and still needs the exemption."""
    ops = _op_classes()
    live = {_op_key(path, node.name): key for key, (path, node, _b) in ops.items()}
    problems = []
    for name, why in _ABSTRACT_OPS.items():
        if name not in live:
            problems.append(f"_ABSTRACT_OPS: {name} is not an op")
        if not why.strip():
            problems.append(f"_ABSTRACT_OPS: {name} has no reason")
    for name, (test, why) in _REFERENCE_IN_TEST.items():
        if name not in live:
            problems.append(f"_REFERENCE_IN_TEST: {name} is not an op")
            continue
        if not why.strip():
            problems.append(f"_REFERENCE_IN_TEST: {name} has no reason")
        if not (_UNIT_ROOT / test).is_file():
            problems.append(f"_REFERENCE_IN_TEST: {name} names {test}, which does not exist")
        if not _only_raises_not_implemented(_op_member(ops, live[name], "reference")):
            problems.append(f"_REFERENCE_IN_TEST: {name} has a reference now; remove the entry")
    assert not problems, "\n".join(problems)


_EXCEPTION_LAYERS = frozenset(
    {"routing", "modelcore", "target", "op", "kernel", "unit-test", "accuracy-test"}
)
_EXCEPTION_TAG = "MV2-EXCEPTION" + "("


def _bad_exception_comments(text: str) -> list[str]:
    """`MV2-EXCEPTION(<layer>): <reason>` markers in `text` whose layer is unknown or that
    give no reason after the colon."""
    bad = []
    for line in text.splitlines():
        start = line.find(_EXCEPTION_TAG)
        if start < 0:
            continue
        match = re.match(r"MV2-EXCEPTION\(([^)]*)\):\s*(\S.*)?", line[start:])
        if not match or match.group(1) not in _EXCEPTION_LAYERS or not match.group(2):
            bad.append(line.strip())
    return bad


def test_exception_comment_format():
    assert not _bad_exception_comments("# MV2-EXCEPTION(op): the reference needs the plan")
    assert not _bad_exception_comments("x = 1  # MV2-EXCEPTION(unit-test): two ranks")
    for line in (
        "# MV2-EXCEPTION(ops): wrong layer",
        "# MV2-EXCEPTION(kernel):",
        "# MV2-EXCEPTION(kernel)   ",
        "# MV2-EXCEPTION(kernel) no colon",
    ):
        assert _bad_exception_comments(line) == [line.strip()]


def test_exception_comments_name_a_layer_and_a_reason():
    """An MV2 exception is `MV2-EXCEPTION(<layer>): <reason>` with a known layer; anything
    else does not count as one. This file is skipped: it spells malformed markers on purpose."""
    repo = _ROOT.parents[2]
    roots = (
        *_op_roots(),
        repo / "tests/unittest/_torch/modeling_v2",
        repo / "tests/unittest/_torch/visual_gen/modeling_v2",
        repo / "tests/integration/defs/accuracy/modeling_v2",
    )
    suffixes = {".py", ".cu", ".cuh", ".cpp", ".h", ".yml", ".yaml"}
    bad = []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.suffix not in suffixes or not path.is_file() or path == Path(__file__):
                continue
            text = path.read_text(errors="replace")
            if _EXCEPTION_TAG in text:
                bad += [f"{path.relative_to(repo)}: {c}" for c in _bad_exception_comments(text)]
    assert not bad, "Malformed MV2-EXCEPTION comments:\n" + "\n".join(bad)
