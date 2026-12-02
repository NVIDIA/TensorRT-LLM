# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for ops/m3_tokmap_guard, which guards the attention's generation preprocess: a one-request
multi-token call of thop.trtllm_gen_generation_preprocess (rows padded to the bucket, the request's generation length
1..bucket) with a stale token map in the workspace gives, through the guard, the bytes the op gives with a freshly
built map: the appended FP8 K/V pages and the processed query's live rows, bit for bit. Without the guard the stale
map moves rows (the negative control, which shows the stale map is planted).

Shapes: the drafter shard of each MiniMax-M3 sm_107 target that installs the guard (tp2: 32 heads over 2 KV heads,
tp4: 16 / 1, tp8: 8 / 1), at request lengths 130, 8191 and 34117 and every generation length up to the bucket.

Tolerance: exact; the guard does no floating point arithmetic (it writes the integer token map the preprocess reads),
and the fresh-map reference runs the same preprocess build on the same inputs (a scaled RoPE type with no inv-freq
cache, at rotary dim 0, so no row is rotated either way), so the bytes must match.
"""

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import (  # noqa: E501
    m3_tokmap_guard as guard,
)
from tensorrt_llm.bindings.internal import thop

if not torch.cuda.is_available():
    pytest.skip("m3_tokmap_guard requires a CUDA device", allow_module_level=True)
if torch.cuda.get_device_capability() != (10, 7):
    pytest.skip("the sm_107 targets are certified on SM 10.7 only", allow_module_level=True)

#: The drafter shard (heads, KV heads) of each target.
HEADS_BY_TP = {2: (32, 2), 4: (16, 1), 8: (8, 1)}
D, PAGE = 128, 128
BUCKET = 4
_PEER_EXTRA = 777  # the second request's extra length behind the first
FP8_KV_QUANT_MODE = 128
_DEV = torch.device("cuda")  # unindexed on purpose: install() and the lookup normalize it
_TAKEN = []
#: The request length and generation length at which the negative control runs.
_CONTROL = (34117, BUCKET)


@pytest.fixture(scope="module", autouse=True)
def _installed():
    # Preserve both the process-wide callable and this target's installation state.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            thop, "trtllm_gen_generation_preprocess", thop.trtllm_gen_generation_preprocess
        )
        for name in ("_original", "_max_rows", "_on_taken", "_on_missed"):
            patch.setattr(guard, name, getattr(guard, name))
        patch.setattr(guard, "_maps", dict(guard._maps))
        patch.setattr(guard, "_offsets", dict(guard._offsets))
        guard.install(_DEV, 48, _TAKEN.append)
        yield


class _Step:
    """One request of BUCKET padded rows over a fresh FP8 paged cache, persistent across calls like a real step's
    buffers."""

    def __init__(self, tp: int, kv_len: int, seed: int = 0):
        self.h, self.kvh = HEADS_BY_TP[tp]
        g = torch.Generator(device=_DEV).manual_seed(seed + kv_len)
        # Per-request inputs (page tables, generation lengths, position offsets) for two requests, the page tables at
        # the peer's longer length (_seq_with_peer): the stale map sends rows to request 1, which must have real
        # entries behind it, also on the unguarded calls.
        tables = 2
        pages = math.ceil((kv_len + _PEER_EXTRA + BUCKET) / PAGE)
        self.nblocks = tables * pages + 2
        self.pool0 = (
            torch.randn(self.nblocks, 2, self.kvh, PAGE, D, device=_DEV, generator=g)
            .clamp_(-4, 4)
            .to(torch.float8_e4m3fn)
        )
        self.pool = self.pool0.clone()
        perm = torch.randperm(self.nblocks, device=_DEV, generator=g)[: tables * pages].view(
            tables, pages
        )
        self.offsets = torch.zeros(1, tables, 2, pages, dtype=torch.int32, device=_DEV)
        self.offsets[0, :, 0] = 2 * perm
        self.offsets[0, :, 1] = 2 * perm + 1
        self.pointers = torch.tensor([[self.pool.data_ptr(), 0]], dtype=torch.int64)
        self.mapping = torch.zeros(1, 2, dtype=torch.int32)
        self.qkv = torch.randn(
            BUCKET, (self.h + 2 * self.kvh) * D, dtype=torch.bfloat16, device=_DEV, generator=g
        )
        # A second request's length behind the first, so a row the stale map moves to request 1 reads a real length.
        self.seq = torch.tensor([kv_len, kv_len + _PEER_EXTRA], dtype=torch.int32, device=_DEV)
        self.gen = torch.full((tables,), BUCKET, dtype=torch.int32, device=_DEV)
        self.pos = (
            torch.arange(BUCKET, dtype=torch.int32, device=_DEV).repeat(tables, 1).contiguous()
        )
        self.one = torch.ones(1, dtype=torch.float32, device=_DEV)
        self.ws = torch.empty(64 << 20, dtype=torch.uint8, device=_DEV)
        self.kv_len = kv_len

    def call(self, op, fresh_map: bool = False):
        """One generation preprocess; returns a copy of the processed query."""
        out = op(
            self.qkv,
            self.ws,
            self.seq,
            self.gen,
            self.pos,
            self.offsets,
            self.pointers,
            self.mapping,
            self.one,
            self.one,
            None,
            None,
            None,
            None,
            0,
            0,
            self.h,
            self.kvh,
            D,
            PAGE,
            FP8_KV_QUANT_MODE,
            1 << 20,
            1 << 20,
            BUCKET,
            1,
            BUCKET,
            self.kv_len,
            0,
            10000.0,
            1 if fresh_map else 0,
            1.0,
            1 << 20,
            0,
            1.0,
            1.0,
            False,
            BUCKET,
            0,
            torch.cuda.get_device_properties(0).multi_processor_count,
            self.nblocks,
            2,
            True,
            False,
        )
        return out[0].clone()

    def poison_map(self) -> None:
        """A stale multi-request map in the op's one-request map slice: rows 1.. on request 1."""
        layout = thop.get_trtllm_gen_generation_workspace_layout(
            self.qkv.dtype, 1, BUCKET, self.h, D, 0, self.kvh, 0, False, False
        )
        off = int(layout["tokens_info_offset"])
        stale = torch.tensor(
            [[0, 0]] + [[1, t] for t in range(BUCKET - 1)], dtype=torch.int32, device=_DEV
        )
        self.ws[off : off + 8 * BUCKET].view(torch.int32).view(BUCKET, 2).copy_(stale)

    def reset(self) -> None:
        self.pool.copy_(self.pool0)


@pytest.mark.parametrize("tp", list(HEADS_BY_TP), ids=[f"tp{tp}" for tp in HEADS_BY_TP])
@pytest.mark.parametrize("kv_len", [130, 8191, 34117])
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_guard_equals_a_fresh_map(tp, kv_len, n) -> None:
    step = _Step(tp, kv_len)
    step.gen.fill_(n)
    step.poison_map()
    step.reset()
    q_ref = step.call(guard._original, fresh_map=True)
    pool_ref = step.pool.clone()

    step.poison_map()
    step.reset()
    q = step.call(thop.trtllm_gen_generation_preprocess)
    # The processed query's n live rows (rows past the request's length are padding the op leaves unwritten).
    assert torch.equal(q[:n].view(torch.uint8), q_ref[:n].view(torch.uint8))
    assert torch.equal(step.pool.view(torch.uint8), pool_ref.view(torch.uint8))
    assert BUCKET in _TAKEN

    if (kv_len, n) == _CONTROL:
        # The negative control: without the guard the stale map moves rows, so the check above can fail.
        step.poison_map()
        step.reset()
        step.call(guard._original)
        assert not torch.equal(step.pool.view(torch.uint8), pool_ref.view(torch.uint8))
