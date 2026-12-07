# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep8 target's own decode-path Engram entry `engram_ll_allgather` (peer-memory all-gather of the head / WKV
shards). The gather moves bits: exact. The fused gate and the look-back hash are the family's entries
(`ops/engram/engram_gate_fused`, `ops/engram/engram_lookback_hash`, with tep8's layer-major ids), tested there.
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _validating
from _v41_util import DEV, gen_for  # noqa: E402
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.ops.engram.engram_ll_allgather import (  # noqa: E402,E501
    engram_ll_allgather,
    ll_allgather_takes,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__tep8_moe_tp4_ep2.ops.engram.engram_ll_allgather_pair import (  # noqa: E402,E501
    engram_ll_allgather_pair,
    ll_allgather_pair_takes,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="sm_103 (GB300)",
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
    if variant == "single":
        certifying(engram_ll_allgather)
        for _ in range(3):
            x = torch.randn(s["rows"], s["width"], generator=gen, device=DEV).bfloat16()
            assert torch.equal(
                engram_ll_allgather(gather, x), engram_ll_allgather.reference(gather, x)
            )
        return
    certifying(engram_ll_allgather_pair)
    cap = s.get("max_programs")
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
