# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source-level checks for cluster-scope mbarrier ordering in ``glmDsaHistTopK.cu``.

Peer CTAs write histogram counts and prefix sums into this CTA's shared memory with
``st.async.shared::cluster.mbarrier::complete_tx::bytes``. Under the PTX memory model,
a CTA-scope ``mbarrier.test_wait`` does not synchronize with peer-CTA releases.
These tests verify that ``barWait`` acquires peer stores at cluster scope without
invalidating L1 on each poll.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[8]
_KERNEL = (
    _REPO_ROOT
    / "tensorrt_llm"
    / "_torch"
    / "modeling_v2"
    / "models"
    / "glm_moe_dsa"
    / "glm_5_2_nvfp4__sm_107__low_latency"
    / "csrc"
    / "glmDsaHistTopK.cu"
)

_ST_ASYNC_CLUSTER = re.compile(r"st\.async\.shared::cluster\.mbarrier::complete_tx::bytes\b")
_MBARRIER_WAIT = re.compile(
    r"mbarrier\.(?:test|try)_wait(?:\.parity)?"
    r"(?:\.(?P<sem>acquire|relaxed)\.(?P<scope>cta|cluster))?"
    r"\.shared::cta\.b64\b"
)
_CLUSTER_ACQUIRE_FENCE = re.compile(r"fence\.acquire\.sync_restrict::shared::cluster\.cluster;")


def _extract_function_body(source: str, name: str) -> str:
    """Return the braced body of the CUDA device function ``name``."""
    match = re.search(rf"\bvoid\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", source)
    assert match is not None, f"function {name} not found"
    start = match.end() - 1
    depth = 0
    for idx in range(start, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : idx + 1]
    raise AssertionError(f"unterminated body for function {name}")


def _validate_bar_wait_cluster_acquire(source: str) -> None:
    """Assert that ``barWait`` orders peer ``st.async.shared::cluster`` stores at cluster scope."""
    assert _ST_ASYNC_CLUSTER.search(source) is not None, (
        "expected st.async.shared::cluster.mbarrier::complete_tx::bytes in source"
    )
    body = _extract_function_body(source, "barWait")
    waits = list(_MBARRIER_WAIT.finditer(body))
    assert waits, "barWait must contain an mbarrier wait instruction"

    for wait in waits:
        sem = wait.group("sem")
        scope = wait.group("scope")
        assert scope == "cluster", (
            f"barWait uses CTA-scope wait ({wait.group(0)!r}); "
            "peer st.async.shared::cluster stores require cluster-scope synchronization"
        )
        if sem == "relaxed":
            tail = body[wait.end() :]
            assert _CLUSTER_ACQUIRE_FENCE.search(tail) is not None, (
                "relaxed cluster-scope mbarrier wait must be followed by "
                "fence.acquire.sync_restrict::shared::cluster.cluster;"
            )
        else:
            assert sem == "acquire", f"unexpected mbarrier wait semantics: {wait.group(0)!r}"


def test_bar_wait_acquires_peer_st_async_at_cluster_scope() -> None:
    """``glmDsaHistTopK.cu`` acquires peer ``st.async.shared::cluster`` writes at cluster scope."""
    source = _KERNEL.read_text()
    _validate_bar_wait_cluster_acquire(source)

    body = _extract_function_body(source, "barWait")
    assert "mbarrier.test_wait.parity.relaxed.cluster.shared::cta.b64" in body
    assert _CLUSTER_ACQUIRE_FENCE.search(body) is not None

    push_and_send = _extract_function_body(source, "pushAndSend")
    cut_offsets = _extract_function_body(source, "cutOffsets")
    assert "barWait(" in push_and_send
    assert "barWait(" in cut_offsets


def test_checker_rejects_cta_scope_wait_and_unfenced_relaxed_wait() -> None:
    """Negative mutations for CTA-scope wait and missing acquire fence must fail."""
    cta_scope_bug = """
    __device__ __forceinline__ void barWait(uint32_t bar, uint32_t parity)
    {
        asm volatile(
            "{\\n"
            ".reg .pred done;\\n"
            "BAR_WAIT:\\n"
            "mbarrier.test_wait.parity.shared::cta.b64 done, [%0], %1;\\n"
            "@!done bra BAR_WAIT;\\n"
            "}\\n" ::"r"(bar), "r"(parity) : "memory");
    }
    __device__ __forceinline__ void pushV4(uint32_t remote, uint4 v, uint32_t remoteBar)
    {
        asm volatile(
            "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 "
            "[%0], {%1, %2, %3, %4}, [%5];"
        );
    }
    """
    with pytest.raises(AssertionError, match="CTA-scope wait"):
        _validate_bar_wait_cluster_acquire(cta_scope_bug)

    unfenced_relaxed_bug = cta_scope_bug.replace(
        "mbarrier.test_wait.parity.shared::cta.b64",
        "mbarrier.test_wait.parity.relaxed.cluster.shared::cta.b64",
    )
    with pytest.raises(
        AssertionError, match=r"fence\.acquire\.sync_restrict::shared::cluster\.cluster"
    ):
        _validate_bar_wait_cluster_acquire(unfenced_relaxed_bug)
