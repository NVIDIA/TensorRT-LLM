# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU check of a source convention: each CuTe DSL kernel of the adaptive route passes its class
name (``KernelClass.__name__``) to a module-level ``set_name_prefix`` call, without the ``cutlass``
marker and the mangled name (AGENTS.md). It does not see the name a profiler receives.

The kernel modules import the CuTe DSL, so the check reads their source.
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

ROOT = Path(__file__).resolve().parents[4]
KERNELS = ROOT / "tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe"
# (source file, class, the class's @cute.kernel method)
NAMED = (
    ("communication/nvlink_domain/one_round_router.py", "_OneRoundRouter", "_kernel"),
    ("communication/nvlink_domain/token_comm.py", "_MetadataPushRouter", "_router_kernel"),
    (
        "kernel_src/rubin/inference/mega/token_comm_gen_specialized.py",
        "GenphaseTokenComm",
        "_kernel",
    ),
)


def _is_cute_kernel(node: ast.FunctionDef) -> bool:
    return any(
        isinstance(d, ast.Attribute) and d.attr == "kernel" and getattr(d.value, "id", "") == "cute"
        for d in node.decorator_list
    )


def _name_prefix_calls(tree: ast.Module) -> dict:
    """``{(class, method): call}`` of the module-level ``<class>.<method>.set_name_prefix(...)``."""
    found = {}
    for node in tree.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        call = node.value
        func = call.func
        if not (isinstance(func, ast.Attribute) and func.attr == "set_name_prefix"):
            continue
        target = func.value
        if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            found[(target.value.id, target.attr)] = call
    return found


@pytest.mark.parametrize("source, cls, method", NAMED, ids=[named[1] for named in NAMED])
def test_the_kernel_is_named_after_its_class(source, cls, method):
    tree = ast.parse((KERNELS / source).read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    assert cls in classes, f"{source} has no class {cls}"
    kernels = [
        n for n in classes[cls].body if isinstance(n, ast.FunctionDef) and _is_cute_kernel(n)
    ]
    assert method in {n.name for n in kernels}, f"{cls}.{method} is not a @cute.kernel method"
    call = _name_prefix_calls(tree).get((cls, method))
    assert call is not None, f"{cls}.{method} never calls set_name_prefix"
    # The prefix comes directly from the class name.
    (prefix,) = call.args
    assert isinstance(prefix, ast.Attribute) and prefix.attr == "__name__"
    assert isinstance(prefix.value, ast.Name) and prefix.value.id == cls
    options = {kw.arg: getattr(kw.value, "value", None) for kw in call.keywords}
    assert options == {"remove_cutlass_symbol": True, "keep_mangled_name": False}
