# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-level synchronization checks for the SM107 Mistral Large 4 DSA histogram top-k kernel.

Peer CTAs write histogram counts and suffix sums into this CTA's shared memory with
``st.async.shared::cluster.mbarrier::complete_tx::bytes``. The receiving CTA waits on
its mbarrier before it reads ``slots`` or ``pre``. That wait requires cluster-scope
acquire ordering to make remote shared memory writes visible.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[9]
_KERNEL_CU = (
    _REPO
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "mistral_large4"
    / "mistral_large_4_nvfp4__sm_107__tp"
    / "csrc"
    / "ml4DsaHistTopK.cu"
)

_WAIT_INSTR_RE = re.compile(r"mbarrier\.(?:test|try)_wait[^\n;]*")
_CLUSTER_ACQUIRE_WAIT_RE = re.compile(
    r"mbarrier\.(?:test|try)_wait\.parity\.acquire\.cluster\.shared::cta\.b64\b"
)
_CLUSTER_RELAXED_WAIT_RE = re.compile(
    r"mbarrier\.(?:test|try)_wait\.parity\.relaxed\.cluster\.shared::cta\.b64\b"
)
_CLUSTER_ACQUIRE_FENCE_RE = re.compile(r"fence\.acquire\.sync_restrict::shared::cluster\.cluster\b")


@functools.lru_cache(maxsize=None)
def _kernel_source() -> str:
    """Read the CUDA source of ``ml4DsaHistTopK.cu`` once."""
    return _KERNEL_CU.read_text(encoding="utf-8")


def _extract_device_function(source: str, name: str) -> str:
    """Extract the full body of a ``__device__`` function named ``name``."""
    match = re.search(rf"__device__[^\n]*\b{re.escape(name)}\s*\(", source)
    assert match is not None, f"Device function {name!r} not found in {_KERNEL_CU.name}"
    brace_start = source.index("{", match.start())
    depth = 0
    for idx in range(brace_start, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[match.start() : idx + 1]
    raise AssertionError(f"Unbalanced braces in device function {name!r}")


def _has_cluster_acquire_ordering(body: str) -> bool:
    """Return True if ``body`` orders peer cluster writes with a cluster-scope acquire."""
    if _CLUSTER_ACQUIRE_WAIT_RE.search(body):
        return True
    relaxed = _CLUSTER_RELAXED_WAIT_RE.search(body)
    fence = _CLUSTER_ACQUIRE_FENCE_RE.search(body)
    return relaxed is not None and fence is not None and fence.start() > relaxed.start()


def test_bar_wait_uses_cluster_acquire_for_peer_st_async_writes() -> None:
    """Verify ``barWait`` uses cluster-scope acquire ordering for ``st.async.shared::cluster``."""
    source = _kernel_source()
    push_body = _extract_device_function(source, "pushV4")
    assert "st.async.shared::cluster.mbarrier::complete_tx::bytes" in push_body

    wait_body = _extract_device_function(source, "barWait")
    waits = _WAIT_INSTR_RE.findall(wait_body)
    assert waits, "barWait must contain an mbarrier wait instruction"
    assert _has_cluster_acquire_ordering(wait_body), (
        "barWait waits on peer-CTA st.async.shared::cluster writes and must use "
        "'.acquire.cluster' (or a relaxed cluster wait followed by "
        "'fence.acquire.sync_restrict::shared::cluster.cluster'); found: "
        f"{waits}"
    )


def test_no_cta_scope_mbarrier_wait_remains_in_hist_topk_kernel() -> None:
    """Verify every mbarrier wait in ``ml4DsaHistTopK.cu`` has cluster-scope acquire ordering."""
    source = _kernel_source()
    all_waits = _WAIT_INSTR_RE.findall(source)
    assert all_waits, "Expected at least one mbarrier wait in ml4DsaHistTopK.cu"
    cta_only = [
        instr
        for instr in all_waits
        if not _CLUSTER_ACQUIRE_WAIT_RE.search(instr)
        and not (
            _CLUSTER_RELAXED_WAIT_RE.search(instr) and _CLUSTER_ACQUIRE_FENCE_RE.search(source)
        )
    ]
    assert not cta_only, f"Found CTA-scope mbarrier waits paired with st.async: {cta_only}"


@pytest.mark.parametrize(
    ("fn_name", "payload_token"),
    [
        ("pushAndSend", "slots["),
        ("cutOffsets", "pre["),
    ],
)
def test_cross_cta_consumers_wait_before_reading_peer_payload(
    fn_name: str, payload_token: str
) -> None:
    """Verify each cross-CTA consumer calls ``barWait`` before it reads peer-written smem."""
    body = _extract_device_function(_kernel_source(), fn_name)
    wait_pos = body.find("barWait(")
    read_pos = body.find(payload_token)
    assert wait_pos != -1, f"{fn_name} must call barWait"
    assert read_pos != -1, f"{fn_name} must read {payload_token}"
    assert wait_pos < read_pos, f"{fn_name} must call barWait before reading {payload_token}"
