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
"""Source-level checks for mbarrier initialization fencing in MiniMax-M3 attnC1.cu.

PTX requires ``fence.mbarrier_init.release.cluster`` after ``mbarrier.init`` and before
subsequent mbarrier operations such as ``mbarrier.arrive.expect_tx``. Ordering defects in
this sequence do not fail deterministically on every GPU run, so these CPU-only checks
verify the kernel source directly.
"""

from pathlib import Path
import re

import pytest

pytestmark = pytest.mark.cpu_only

_REPO_ROOT = Path(__file__).resolve().parents[8]
_KERNEL = _REPO_ROOT / "cpp" / "tensorrt_llm" / "kernels" / "minimaxM3" / "attnC1.cu"

_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_HELPER_DEF_RE = re.compile(
    r"__device__\s+__forceinline__\s+void\s+mbar_(?:init|expect_tx)\s*\([^)]*\)\s*\{[^}]*\}",
    re.DOTALL,
)
_INIT_RE = re.compile(r"mbarrier\.init\.shared::cta\.b64|\bmbar_init\s*\(")
_EXPECT_TX_RE = re.compile(r"mbarrier\.arrive\.expect_tx\.shared::cta\.b64|\bmbar_expect_tx\s*\(")
_FENCE_RE = re.compile(r"fence\.mbarrier_init\.release\.cluster")


def _strip_comments_and_helpers(source: str) -> str:
    """Remove comments and inline helper definitions from CUDA source text."""
    text = _BLOCK_COMMENT_RE.sub("", source)
    text = _LINE_COMMENT_RE.sub("", text)
    return _HELPER_DEF_RE.sub("", text)


def _enclosing_block(source: str, pos: int) -> str:
    """Return the smallest brace-delimited block enclosing ``pos``."""
    depth = 0
    start = -1
    for i in range(pos, -1, -1):
        ch = source[i]
        if ch == "}":
            depth += 1
        elif ch == "{":
            if depth == 0:
                start = i
                break
            depth -= 1
    assert start != -1, f"no enclosing '{{' found before offset {pos}"

    depth = 0
    for i in range(start, len(source)):
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : i + 1]
    raise AssertionError(f"unmatched '{{' at offset {start}")


def _find_expect_tx_before_fence(source: str) -> list[str]:
    """Return blocks where ``expect_tx`` precedes ``fence.mbarrier_init.release.cluster``."""
    cleaned = _strip_comments_and_helpers(source)
    violations: list[str] = []
    for fence_match in _FENCE_RE.finditer(cleaned):
        block = _enclosing_block(cleaned, fence_match.start())
        fence_offset = _FENCE_RE.search(block)
        assert fence_offset is not None
        prefix = block[: fence_offset.start()]
        if _EXPECT_TX_RE.search(prefix):
            violations.append(block)
    return violations


def _find_init_after_fence(source: str) -> list[str]:
    """Return blocks where ``mbarrier.init`` follows ``fence.mbarrier_init.release.cluster``."""
    cleaned = _strip_comments_and_helpers(source)
    violations: list[str] = []
    for fence_match in _FENCE_RE.finditer(cleaned):
        block = _enclosing_block(cleaned, fence_match.start())
        fence_offset = _FENCE_RE.search(block)
        assert fence_offset is not None
        suffix = block[fence_offset.end() :]
        if _INIT_RE.search(suffix):
            violations.append(block)
    return violations


def test_attn_c1_fences_mbarrier_init_before_expect_tx() -> None:
    """Every mbarrier initialization block in ``attnC1.cu`` fences before ``expect_tx``."""
    source = _KERNEL.read_text(encoding="utf-8")
    cleaned = _strip_comments_and_helpers(source)

    fence_matches = list(_FENCE_RE.finditer(cleaned))
    assert len(fence_matches) >= 3, (
        f"expected at least 3 mbarrier init fences in {_KERNEL.name}, found {len(fence_matches)}"
    )

    assert _find_expect_tx_before_fence(source) == [], (
        "mbarrier.arrive.expect_tx must not precede fence.mbarrier_init.release.cluster"
    )
    assert _find_init_after_fence(source) == [], (
        "mbarrier.init must not follow fence.mbarrier_init.release.cluster in the same block"
    )


def test_attn_c1_tid32_init_block_orders_init_fence_then_expect_tx() -> None:
    """The ``tid == 32`` initialization block initializes all mbarriers, fences, then expects tx."""
    source = _strip_comments_and_helpers(_KERNEL.read_text(encoding="utf-8"))
    anchor = source.find("if (tid == 32)")
    assert anchor != -1, "if (tid == 32) block not found in attnC1.cu"
    brace = source.find("{", anchor)
    assert brace != -1
    block = _enclosing_block(source, brace + 1)

    fence_match = _FENCE_RE.search(block)
    assert fence_match is not None, "missing fence.mbarrier_init.release.cluster in tid == 32 block"

    init_positions = [m.start() for m in _INIT_RE.finditer(block)]
    expect_positions = [m.start() for m in _EXPECT_TX_RE.finditer(block)]
    assert len(init_positions) == 3, f"expected 3 mbarrier init sites, found {len(init_positions)}"
    assert len(expect_positions) == 2, f"expected 2 expect_tx sites, found {len(expect_positions)}"
    assert max(init_positions) < fence_match.start()
    assert min(expect_positions) > fence_match.end()


def test_checker_rejects_expect_tx_before_fence() -> None:
    """The checker flags an ``expect_tx`` placed before ``fence.mbarrier_init.release.cluster``."""
    buggy = """
    if (tid == 32)
    {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(mbar), "r"(1));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(mbar), "r"(bytes) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
    }
    """
    assert len(_find_expect_tx_before_fence(buggy)) == 1
