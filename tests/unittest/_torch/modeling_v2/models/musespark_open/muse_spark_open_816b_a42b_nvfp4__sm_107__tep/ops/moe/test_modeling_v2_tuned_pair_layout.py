# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tuned Rubin MoE pair (``ops/moe/tuned_pair``) carries only its two tuned kernel files.

Every other module comes from ``cute_dsl_kernels/rubin/moe`` (and ``ActivationType`` from ``_torch/utils``); the
kernel files carry no standalone test harness. Source-level checks (no cutlass, no GPU).
"""

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_ROOT = Path(__file__).resolve().parents[9]
_RMOE = (
    _ROOT / "tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/"
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep/ops/moe/tuned_pair/rmoe"
)
_INTREE = "tensorrt_llm._torch.cute_dsl_kernels.rubin.moe"
_KERNELS = (
    "rubin_contiguous_gather_grouped_blockscaled_gemm_act_fusion.py",
    "rubin_contiguous_grouped_blockscaled_gemm_finalize_fusion.py",
)


@pytest.fixture(autouse=True)
def _tree():
    if not _RMOE.is_dir():
        pytest.skip(f"{_RMOE} not in this tree")


def test_only_the_tuned_files_are_carried():
    assert sorted(p.name for p in _RMOE.glob("*.py")) == sorted(
        ["__init__.py", "mtile_handoff.py", *_KERNELS]
    )


@pytest.mark.parametrize("name", _KERNELS)
def test_no_standalone_harness(name):
    tree = ast.parse((_RMOE / name).read_text())
    for node in tree.body:
        assert not (isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)), name
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "argparse" not in ast.unparse(node), name
    assert not any(isinstance(n, ast.FunctionDef) and n.name in ("main", "run") for n in tree.body)
    relative = [ast.unparse(n) for n in tree.body if isinstance(n, ast.ImportFrom) and n.level]
    assert relative == ["from . import mtile_handoff"]


def test_act_fusion_imports_the_in_tree_modules():
    tree = ast.parse((_RMOE / _KERNELS[0]).read_text())
    sources = {n.module for n in tree.body if isinstance(n, ast.ImportFrom) and not n.level}
    assert {
        f"{_INTREE}.custom_pipeline",
        f"{_INTREE}.inline_ptx",
        f"{_INTREE}.utils",
        "tensorrt_llm._torch.utils",
    } <= sources


def test_handoff_reexports_the_in_tree_primitives():
    tree = ast.parse((_RMOE / "mtile_handoff.py").read_text())
    imported = [
        n
        for n in tree.body
        if isinstance(n, ast.ImportFrom) and n.module == f"{_INTREE}.mtile_handoff"
    ]
    assert len(imported) == 1
    local = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    assert local == ["prefetch_l2_bulk"]
