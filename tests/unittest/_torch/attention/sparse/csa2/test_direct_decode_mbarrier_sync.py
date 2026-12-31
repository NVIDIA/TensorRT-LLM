# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check mbarrier initialization fence ordering in CSA2 direct sparse decode kernels.

PTX requires ``fence.mbarrier_init.release.cluster`` after ``mbarrier.init`` and
before ``mbarrier.arrive.expect_tx``. These CPU checks parse the CUDA and CuTe
DSL kernel sources directly.
"""

import ast
import pathlib
import re

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[6]
_H8_CUDA_KERNEL = _REPO_ROOT / "cpp/tensorrt_llm/kernels/csa2Sm103Kernels/csa2H8MlaSm103.cu"
_DIRECT_DECODE_PY = (
    _REPO_ROOT / "tensorrt_llm/_torch/attention/backends/sparse/csa2/direct_decode.py"
)

_PTX_OP_RE = re.compile(
    r"\b(?:mbarrier\.init|fence\.mbarrier_init\.release\.cluster|mbarrier\.arrive\.expect_tx)\b"
)


def _ptx_ops(text: str) -> list[str]:
    """Return mbarrier init, fence, and arrive.expect_tx ops in source order."""
    return _PTX_OP_RE.findall(text)


def _check_init_fence_expect_order(ops: list[str], label: str) -> None:
    """Assert that every init precedes the fence and every expect_tx follows it."""
    fences = [i for i, op in enumerate(ops) if op == "fence.mbarrier_init.release.cluster"]
    assert len(fences) == 1, f"{label}: expected 1 init fence, found ops={ops}"
    fence_idx = fences[0]
    inits = [i for i, op in enumerate(ops) if op == "mbarrier.init"]
    expects = [i for i, op in enumerate(ops) if op == "mbarrier.arrive.expect_tx"]
    assert inits, f"{label}: expected at least one mbarrier.init, found ops={ops}"
    assert expects, f"{label}: expected at least one mbarrier.arrive.expect_tx, found ops={ops}"
    assert all(i < fence_idx for i in inits), (
        f"{label}: every mbarrier.init must precede fence.mbarrier_init.release.cluster; "
        f"ops={ops}"
    )
    assert all(i > fence_idx for i in expects), (
        f"{label}: every mbarrier.arrive.expect_tx must follow "
        f"fence.mbarrier_init.release.cluster; ops={ops}"
    )


def _extract_h8_init_block(source: str) -> str:
    """Extract the tidx == 0 mbarrier init block in h8SparseDecodeKernel."""
    kernel_start = source.index("void h8SparseDecodeKernel(")
    cluster_arrive = source.index("barrier.cluster.arrive.relaxed.aligned;", kernel_start)
    init_start = source.index("if (tidx == 0)", kernel_start)
    assert init_start < cluster_arrive
    return source[init_start:cluster_arrive]


def _extract_asm_template(func: ast.FunctionDef) -> str:
    """Extract the PTX template text from an asm(...) call inside func."""
    parts: list[str] = []
    for node in ast.walk(func):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "asm"
            and len(node.args) >= 3
        ):
            tmpl = node.args[2]
            if isinstance(tmpl, ast.Constant) and isinstance(tmpl.value, str):
                parts.append(tmpl.value)
            elif isinstance(tmpl, ast.JoinedStr):
                parts.append(
                    "".join(
                        v.value
                        for v in tmpl.values
                        if isinstance(v, ast.Constant) and isinstance(v.value, str)
                    )
                )
    assert parts, f"{func.name}: no asm(...) PTX template found"
    return "\n".join(parts)


def test_h8_sm103_mbarrier_init_fence_precedes_expect_tx() -> None:
    """Verify h8SparseDecodeKernel fences all mbarrier inits before expect_tx."""
    block = _extract_h8_init_block(_H8_CUDA_KERNEL.read_text())
    ops = _ptx_ops(block)
    assert ops.count("mbarrier.init") == 3, f"expected 3 mbarrier.init ops, got {ops}"
    assert ops.count("mbarrier.arrive.expect_tx") == 2, (
        f"expected 2 mbarrier.arrive.expect_tx ops, got {ops}"
    )
    _check_init_fence_expect_order(ops, "h8SparseDecodeKernel")


@pytest.mark.parametrize("helper_name", ["mbarrier_init_tx", "mbar_init_expect"])
def test_direct_decode_cute_mbarrier_init_fence_precedes_expect_tx(helper_name: str) -> None:
    """Verify direct_decode.py helpers fence mbarrier.init before expect_tx."""
    tree = ast.parse(_DIRECT_DECODE_PY.read_text(), filename=str(_DIRECT_DECODE_PY))
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == helper_name
    ]
    assert len(matches) == 1, f"expected 1 definition of {helper_name}, found {len(matches)}"
    ops = _ptx_ops(_extract_asm_template(matches[0]))
    _check_init_fence_expect_order(ops, helper_name)


def test_checker_rejects_reversed_order() -> None:
    """Verify the checker catches expect_tx before fence and init after fence."""
    with pytest.raises(AssertionError, match="must follow"):
        _check_init_fence_expect_order(
            [
                "mbarrier.init",
                "mbarrier.arrive.expect_tx",
                "fence.mbarrier_init.release.cluster",
            ],
            "reversed_expect",
        )
    with pytest.raises(AssertionError, match="must precede"):
        _check_init_fence_expect_order(
            [
                "mbarrier.init",
                "fence.mbarrier_init.release.cluster",
                "mbarrier.init",
                "mbarrier.arrive.expect_tx",
            ],
            "late_init",
        )
