# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check mbarrier initialization fence ordering in MiniMax-M3 fusedDecodeAttn.cu."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[6]
_KERNEL_PATH = _REPO_ROOT / "cpp" / "tensorrt_llm" / "kernels" / "minimaxM3" / "fusedDecodeAttn.cu"

_INIT_RE = re.compile(r"\bmbarrier\.init\b|\bmbar_init\s*\(")
_EXPECT_TX_RE = re.compile(r"\bmbarrier\.arrive\.expect_tx\b|\bmbar_expect_tx\s*\(")
_FENCE_RE = re.compile(r"\bfence\.mbarrier_init\.release\.cluster\b")
_HELPER_DEF_RE = re.compile(r"\bvoid\s+(?:mbar_init|mbar_expect_tx)\s*\(")


def _strip_line_comment(line: str) -> str:
    return line.split("//", 1)[0]


def _find_unfenced_expect_tx(source: str) -> list[tuple[int, str]]:
    """Return (line_number, line) for expect_tx calls issued before fence.mbarrier_init."""
    violations: list[tuple[int, str]] = []
    pending_init = False
    in_helper_def = False
    helper_brace_depth = 0

    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        line = _strip_line_comment(raw_line)
        if not line.strip():
            continue

        if _HELPER_DEF_RE.search(line):
            in_helper_def = True
            helper_brace_depth = line.count("{") - line.count("}")
            continue

        if in_helper_def:
            helper_brace_depth += line.count("{") - line.count("}")
            if helper_brace_depth <= 0 and "}" in line:
                in_helper_def = False
            continue

        if _INIT_RE.search(line):
            pending_init = True
        if _FENCE_RE.search(line):
            pending_init = False
        if pending_init and _EXPECT_TX_RE.search(line):
            violations.append((lineno, raw_line.strip()))

    return violations


def test_checker_detects_expect_tx_before_mbarrier_init_fence() -> None:
    """Verify the checker catches unfenced expect_tx calls and accepts fenced ones."""
    bad_inline = """
    if (tid == 32)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(mbar), "r"(1));
        asm volatile(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(mbar), "r"(bytes)
            : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
    }
    """
    good_inline = """
    if (tid == 32)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(mbar), "r"(1));
        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
        asm volatile(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(mbar), "r"(bytes)
            : "memory");
    }
    """
    bad_helper = """
    __device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(count));
    }
    __device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes)
    {
        asm volatile(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(bytes)
            : "memory");
    }
    if (lane == 0)
    {
        mbar_init(red, 1);
        mbar_expect_tx(red, bytes);
        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
    }
    """
    good_helper = """
    __device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(count));
    }
    __device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes)
    {
        asm volatile(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(bytes)
            : "memory");
    }
    if (lane == 0)
    {
        mbar_init(red, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
        mbar_expect_tx(red, bytes);
    }
    """
    assert len(_find_unfenced_expect_tx(bad_inline)) == 1
    assert _find_unfenced_expect_tx(good_inline) == []
    assert len(_find_unfenced_expect_tx(bad_helper)) == 1
    assert _find_unfenced_expect_tx(good_helper) == []


def test_fused_decode_attn_fences_mbarrier_init_before_expect_tx() -> None:
    """Verify fusedDecodeAttn.cu orders fence.mbarrier_init.release.cluster before expect_tx."""
    source = _KERNEL_PATH.read_text(encoding="utf-8")
    assert len(_FENCE_RE.findall(source)) >= 3
    assert _find_unfenced_expect_tx(source) == []
