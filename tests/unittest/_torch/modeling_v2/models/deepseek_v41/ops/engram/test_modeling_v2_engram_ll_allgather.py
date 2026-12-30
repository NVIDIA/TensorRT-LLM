# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's decode-path Engram entries `engram_ll_allgather` / `engram_ll_allgather_pair` (peer-memory all-gather
of the head / WKV shards), used by the tep8 and sm_120 targets. The gather moves bits: exact.
"""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_ll_allgather import (  # noqa: E402,E501
    engram_ll_allgather,
    ll_allgather_takes,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.engram.engram_ll_allgather_pair import (  # noqa: E402,E501
    engram_ll_allgather_pair,
    ll_allgather_pair_takes,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 3), (10, 7), (12, 0)),
    reason="certified on sm_103 (GB300), sm_107 (VR200) and sm_120 (RTX PRO 6000)",
)


def _one_rank_gather():
    """A one-rank group of the engine's gather: its own receive buffer is the only peer (same kernel and protocol)."""
    from tensorrt_llm._torch.distributed.ll_allgather import _DEFAULT_MAX_BYTES, LowLatencyAllGather

    buf = torch.zeros(
        LowLatencyAllGather.buffer_bytes(1, _DEFAULT_MAX_BYTES), dtype=torch.uint8, device=DEV
    )
    return LowLatencyAllGather(0, 1, [buf.data_ptr()], _DEFAULT_MAX_BYTES, keepalive=buf)


@pytest.fixture(scope="module")
def gather():
    return _one_rank_gather()


def test_ll_allgather_takes(gather):
    """The target keeps NCCL where the peer buffers cannot hold the gather (one slot per shard for the pair)."""
    assert ll_allgather_takes(gather, 6, 3200, torch.bfloat16)
    assert not ll_allgather_takes(gather, 64, 3200, torch.bfloat16)  # 400 KiB > 256 KiB
    assert not ll_allgather_takes(None, 6, 3200, torch.bfloat16)
    # 24 rows of both WKV shards exceed one shard slot: the target gathers them one by one (as the built-in)
    assert not ll_allgather_pair_takes(gather, 24, 3200, torch.bfloat16)
    assert ll_allgather_takes(gather, 24, 3200, torch.bfloat16)


_CELLS = [("single", c) for c in engram_ll_allgather.CELLS] + [
    ("pair", c) for c in engram_ll_allgather_pair.CELLS
]


@pytest.mark.parametrize("variant, cell", _CELLS, ids=[f"{v}-{c.why[:44]}" for v, c in _CELLS])
def test_ll_allgather_cells(variant, cell, gather, certifying):  # noqa: F811
    """The gather moves bits: each variant equals its reference exactly, over repeated launches (the epoch advances
    every launch, single and pair share it), the pair interleaved with the single gather on the same epoch."""
    s, gen = cell.spec, gen_for(cell)
    cap = s.get("max_programs")
    if variant == "single":
        certifying(engram_ll_allgather)
        for _ in range(3):
            x = torch.randn(s["rows"], s["width"], generator=gen, device=DEV).bfloat16()
            assert torch.equal(
                engram_ll_allgather(gather, x, cap), engram_ll_allgather.reference(gather, x, cap)
            )
        return
    certifying(engram_ll_allgather_pair)
    assert ll_allgather_pair_takes(gather, s["rows"], s["width"], torch.bfloat16)
    for _ in range(3):
        x0, x1 = (
            torch.randn(s["rows"], s["width"], generator=gen, device=DEV).bfloat16()
            for _ in range(2)
        )
        got = engram_ll_allgather_pair(gather, x0, x1, cap)
        want = engram_ll_allgather_pair.reference(gather, x0, x1, cap)
        assert all(torch.equal(g, w) for g, w in zip(got, want))
        assert torch.equal(engram_ll_allgather(gather, x0), want[0])
