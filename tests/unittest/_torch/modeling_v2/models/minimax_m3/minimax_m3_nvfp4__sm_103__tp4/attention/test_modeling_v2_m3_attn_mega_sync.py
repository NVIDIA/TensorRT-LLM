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
"""Source-level synchronization checks for MiniMax-M3 attention megakernel mbarrier setup.

PTX requires ``fence.mbarrier_init.release.cluster`` after ``mbarrier.init`` and
before ``mbarrier.arrive.expect_tx`` on barriers shared with async or cluster
operations. Accuracy tests do not reliably catch a missing init fence on current
silicon. This CPU-only test inspects ``attnMega.cu`` directly.
"""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[8]
_KERNEL = _REPO_ROOT / "cpp" / "tensorrt_llm" / "kernels" / "minimaxM3" / "attnMega.cu"

_INIT_RE = re.compile(r"\bmbarrier\.init\.shared::cta\.b64\b|\bmbar_init\s*\(")
_EXPECT_TX_RE = re.compile(
    r"\bmbarrier\.arrive\.expect_tx\.shared::cta\.b64\b|\bmbar_expect_tx\s*\("
)
_FENCE_RE = re.compile(r"\bfence\.mbarrier_init\.release\.cluster\b")


def _strip_comments(source: str) -> str:
    """Remove C++ line and block comments while keeping line structure."""
    without_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", without_block)


def _extract_brace_block(source: str, anchor: str) -> str:
    """Return the first brace-delimited block after ``anchor``."""
    anchor_idx = source.find(anchor)
    assert anchor_idx != -1, f"anchor not found in {_KERNEL.name}: {anchor!r}"
    open_idx = source.find("{", anchor_idx + len(anchor))
    assert open_idx != -1, f"opening brace not found after {anchor!r}"
    depth = 0
    for idx in range(open_idx, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[open_idx : idx + 1]
    raise AssertionError(f"unclosed brace block after {anchor!r}")


def _assert_fenced_before_expect_tx(block: str, label: str) -> None:
    """Verify every init precedes the fence and every expect-tx follows it."""
    fences = [m.start() for m in _FENCE_RE.finditer(block)]
    assert len(fences) == 1, f"expected one mbarrier init fence in {label}, found {len(fences)}"
    fence_pos = fences[0]

    inits = [m.start() for m in _INIT_RE.finditer(block)]
    expect_txs = [m.start() for m in _EXPECT_TX_RE.finditer(block)]
    assert inits, f"expected at least one mbarrier init in {label}"
    assert expect_txs, f"expected at least one mbarrier expect-tx in {label}"

    for pos in inits:
        assert pos < fence_pos, f"mbarrier init appears after init fence in {label}"
    for pos in expect_txs:
        assert pos > fence_pos, f"mbarrier expect-tx appears before init fence in {label}"


@pytest.fixture(scope="module")
def kernel_source() -> str:
    """Load ``attnMega.cu`` with C++ comments removed."""
    assert _KERNEL.is_file(), f"kernel source not found: {_KERNEL}"
    return _strip_comments(_KERNEL.read_text(encoding="utf-8"))


def test_decode_attn_mbar_init_fenced_before_expect_tx(kernel_source: str) -> None:
    """Verify ``m3_fused_decode_attn_kernel`` fences mbarrier init before expect-tx."""
    kernel_body = _extract_brace_block(kernel_source, "m3_fused_decode_attn_kernel(")
    init_block = _extract_brace_block(kernel_body, "if (tid == 32)")

    _assert_fenced_before_expect_tx(init_block, "m3_fused_decode_attn_kernel if (tid == 32)")


def test_qkv_setup_mbar_init_fenced_before_expect_tx(kernel_source: str) -> None:
    """Verify ``qkv_setup`` fences all mbarrier inits before any expect-tx call."""
    setup_body = _extract_brace_block(kernel_source, "void qkv_setup(")
    pipe_block = _extract_brace_block(setup_body, "if (kPipe && warp == 0 && lane == 0 && u >= 0)")
    warp1_block = _extract_brace_block(setup_body, "if (warp == 1)")
    lane0_block = _extract_brace_block(warp1_block, "if (lane == 0)")

    _assert_fenced_before_expect_tx(pipe_block, "qkv_setup warp 0 init block")
    _assert_fenced_before_expect_tx(lane0_block, "qkv_setup warp 1 lane 0 init block")
