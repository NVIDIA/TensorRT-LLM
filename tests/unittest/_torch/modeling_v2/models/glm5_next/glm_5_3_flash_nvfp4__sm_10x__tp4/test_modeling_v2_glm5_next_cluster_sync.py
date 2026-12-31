# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source check for cluster-scope mbarrier waits in GLM-5.3-Flash NVFP4 TP4 kernels.

Peer CTAs write to shared memory with ``st.async.shared::cluster`` and complete
transactions at cluster scope. Each receiving CTA must acquire at cluster scope
with ``mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64`` (or a relaxed
cluster wait with ``fence.acquire.sync_restrict::shared::cluster.cluster``).
CTA-scope waits do not order peer shared-memory payloads in the PTX memory model.
This CPU-only test scans every CUDA kernel file that uses ``st.async.shared::cluster``
and fails if any CTA-scope mbarrier wait remains.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_KERNELS_DIR = (
    Path(__file__).resolve().parents[7]
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "glm5_next"
    / "glm_5_3_flash_nvfp4__sm_10x__tp4"
    / "csrc"
    / "kernels"
)

_ST_ASYNC_CLUSTER_RE = re.compile(r"st\.async\.shared::cluster\b")
_MBARRIER_WAIT_RE = re.compile(
    r"mbarrier\.(?:try|test)_wait\.parity(?P<quals>(?:\.[a-z0-9_:]+)*)\.b64\b"
)
_CLUSTER_ACQUIRE_FENCE_RE = re.compile(r"fence\.acquire\.sync_restrict::shared::cluster\.cluster\b")

_EXPECTED_ST_ASYNC_KERNELS = (
    "elementwise.cu",
    "kda.cu",
    "mla.cu",
    "mla_qba.cu",
    "moe.cu",
    "moe_rf.cu",
    "mtp_gn.cu",
)


def _strip_comments(source: str) -> str:
    """Remove C and C++ comments while preserving line numbers."""
    source = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", source)


def _find_cta_scope_waits(source: str) -> list[tuple[int, str]]:
    """Return ``(line_no, instruction)`` for waits without cluster-scope acquire."""
    code = _strip_comments(source)
    if not _ST_ASYNC_CLUSTER_RE.search(code):
        return []
    has_sync_restrict_fence = bool(_CLUSTER_ACQUIRE_FENCE_RE.search(code))
    bad: list[tuple[int, str]] = []
    for line_no, line in enumerate(code.splitlines(), start=1):
        for match in _MBARRIER_WAIT_RE.finditer(line):
            quals = match.group("quals")
            if ".acquire.cluster" in quals:
                continue
            if ".relaxed.cluster" in quals and has_sync_restrict_fence:
                continue
            bad.append((line_no, match.group(0)))
    return bad


def _find_cluster_acquire_waits(source: str) -> list[tuple[int, str]]:
    """Return ``(line_no, instruction)`` for waits with cluster-scope acquire."""
    code = _strip_comments(source)
    has_sync_restrict_fence = bool(_CLUSTER_ACQUIRE_FENCE_RE.search(code))
    found: list[tuple[int, str]] = []
    for line_no, line in enumerate(code.splitlines(), start=1):
        for match in _MBARRIER_WAIT_RE.finditer(line):
            quals = match.group("quals")
            if ".acquire.cluster" in quals or (
                ".relaxed.cluster" in quals and has_sync_restrict_fence
            ):
                found.append((line_no, match.group(0)))
    return found


def test_expected_st_async_kernel_files_exist() -> None:
    """Confirm the expected cluster-store CUDA kernel files are present."""
    discovered = sorted(
        path.name
        for path in _KERNELS_DIR.glob("*.cu")
        if _ST_ASYNC_CLUSTER_RE.search(_strip_comments(path.read_text()))
    )
    assert discovered == list(_EXPECTED_ST_ASYNC_KERNELS)


@pytest.mark.parametrize("filename", _EXPECTED_ST_ASYNC_KERNELS)
def test_st_async_cluster_kernels_use_cluster_acquire_mbarrier_wait(filename: str) -> None:
    """Require cluster-scope acquire on every mbarrier wait paired with st.async.shared::cluster."""
    path = _KERNELS_DIR / filename
    source = path.read_text()
    bad_waits = _find_cta_scope_waits(source)
    assert not bad_waits, (
        f"{path}: CTA-scope mbarrier waits paired with st.async.shared::cluster: {bad_waits}"
    )
    cluster_waits = _find_cluster_acquire_waits(source)
    assert cluster_waits, f"{path}: expected at least one cluster-scope acquire mbarrier wait"


def test_detector_rejects_cta_scope_and_accepts_cluster_scope() -> None:
    """Verify the scanner flags CTA-scope waits and accepts cluster-scope acquire waits."""
    st_async = (
        'asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 '
        '[%0], %1, [%2];");\n'
    )
    bad_cta = st_async + 'asm volatile("mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;");\n'
    bad_shared = st_async + 'asm volatile("mbarrier.try_wait.parity.shared.b64 p, [%0], 0;");\n'
    good_cluster = (
        st_async
        + 'asm volatile("mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;");\n'
    )
    assert _find_cta_scope_waits(bad_cta) == [(2, "mbarrier.try_wait.parity.shared::cta.b64")]
    assert _find_cta_scope_waits(bad_shared) == [(2, "mbarrier.try_wait.parity.shared.b64")]
    assert _find_cta_scope_waits(good_cluster) == []
    assert _find_cluster_acquire_waits(good_cluster) == [
        (2, "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64")
    ]
