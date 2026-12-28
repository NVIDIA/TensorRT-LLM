# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source check for mbarrier initialization fence ordering in the SM103 H8 sparse decode kernel.

PTX requires ``fence.mbarrier_init.release.cluster`` after ``mbarrier.init`` and before
``mbarrier.arrive.expect_tx`` on initialized cluster mbarriers. This CPU-only test scans the
inline PTX of ``h8SparseDecodeKernel`` to verify that ordering.
"""

import pathlib
import re

import pytest

pytestmark = pytest.mark.cpu_only

_KERNEL_SRC = (
    pathlib.Path(__file__).resolve().parents[6]
    / "cpp/tensorrt_llm/kernels/csa2Sm103Kernels/csa2H8MlaSm103.cu"
)

_KERNEL_START = re.compile(r"\bvoid\s+h8SparseDecodeKernel\b")
_NEXT_KERNEL = re.compile(r"\b__global__\b")
_PTX_OP = re.compile(
    r"\b(?:mbarrier\.init|fence\.mbarrier_init\.release\.cluster|mbarrier\.arrive\.expect_tx)\b"
)
_C_STRING_LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')


def _extract_kernel_body(source: str) -> str:
    """Return the source slice of ``h8SparseDecodeKernel``."""
    start = _KERNEL_START.search(source)
    assert start is not None, "h8SparseDecodeKernel definition not found"
    next_kernel = _NEXT_KERNEL.search(source, start.end())
    return source[start.start() : next_kernel.start() if next_kernel is not None else len(source)]


def _extract_mbarrier_ops(body: str) -> list[str]:
    """Extract mbarrier init, init-fence, and arrive.expect_tx PTX ops from string literals."""
    ops: list[str] = []
    for match in _C_STRING_LITERAL.finditer(body):
        ops.extend(_PTX_OP.findall(match.group(1)))
    return ops


def _find_ordering_violations(ops: list[str]) -> list[str]:
    """Return ordering violations between mbarrier init, init fence, and expect_tx arrivals."""
    violations: list[str] = []
    if "fence.mbarrier_init.release.cluster" not in ops:
        return ["missing fence.mbarrier_init.release.cluster"]
    first_fence = ops.index("fence.mbarrier_init.release.cluster")
    last_fence = len(ops) - 1 - ops[::-1].index("fence.mbarrier_init.release.cluster")

    for idx, op in enumerate(ops):
        if op == "mbarrier.arrive.expect_tx" and idx < first_fence:
            violations.append(
                f"mbarrier.arrive.expect_tx at op {idx} precedes "
                "fence.mbarrier_init.release.cluster"
            )
        if op == "mbarrier.init" and idx > last_fence:
            violations.append(
                f"mbarrier.init at op {idx} follows fence.mbarrier_init.release.cluster"
            )
    return violations


def test_h8_sparse_decode_fences_mbarrier_init_before_expect_tx() -> None:
    """Verify ``h8SparseDecodeKernel`` fences all mbarrier inits before ``expect_tx`` arrivals."""
    body = _extract_kernel_body(_KERNEL_SRC.read_text())
    ops = _extract_mbarrier_ops(body)
    assert "mbarrier.init" in ops
    assert "fence.mbarrier_init.release.cluster" in ops
    assert "mbarrier.arrive.expect_tx" in ops
    assert _find_ordering_violations(ops) == []


def test_checker_rejects_expect_tx_before_fence_and_init_after_fence() -> None:
    """Verify the checker catches invalid mbarrier init-fence orderings."""
    bad_expect_before_fence = _extract_mbarrier_ops(
        '"mbarrier.init.shared::cta.b64 [%0],1; '
        'mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%2; '
        'fence.mbarrier_init.release.cluster;"'
    )
    assert len(_find_ordering_violations(bad_expect_before_fence)) == 1

    bad_init_after_fence = _extract_mbarrier_ops(
        '"mbarrier.init.shared::cta.b64 [%0],1; '
        'fence.mbarrier_init.release.cluster; '
        'mbarrier.init.shared::cta.b64 [%1],1; '
        'mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%2;"'
    )
    assert len(_find_ordering_violations(bad_init_after_fence)) == 1

    good = _extract_mbarrier_ops(
        '"mbarrier.init.shared::cta.b64 [%0],1; '
        'mbarrier.init.shared::cta.b64 [%1],1; '
        'fence.mbarrier_init.release.cluster; '
        'mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%2; '
        'mbarrier.arrive.expect_tx.shared::cta.b64 _,[%1],%3;"'
    )
    assert _find_ordering_violations(good) == []
