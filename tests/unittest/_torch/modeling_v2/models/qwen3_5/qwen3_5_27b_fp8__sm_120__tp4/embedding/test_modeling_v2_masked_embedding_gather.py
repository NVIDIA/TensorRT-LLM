# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the vocab-parallel masked_embedding_gather entry (TP4 shards of the 248320 x 5120 table)."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.embedding.masked_embedding_gather import (  # noqa: E501
    HIDDEN,
    TP,
    VOCAB,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.embedding.masked_embedding_gather import (  # noqa: E501
    masked_embedding_gather as op,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

LOCAL = VOCAB // TP


@pytest.fixture(scope="module")
def shards():
    g = torch.Generator(device="cuda").manual_seed(0)
    table = torch.empty(VOCAB, HIDDEN, device="cuda", dtype=torch.bfloat16)
    table.normal_(0.0, 0.02, generator=g)
    yield table
    del table
    torch.cuda.empty_cache()


def _ids(spec):
    g = torch.Generator(device="cuda").manual_seed(1 + spec["shard"])
    ids = torch.randint(0, VOCAB, (spec["tokens"],), generator=g, device="cuda")
    if spec["ids"] == "edges":
        s = spec["shard"] * LOCAL
        edges = torch.tensor(
            [-1, s - 1, s, s + LOCAL - 1, s + LOCAL, VOCAB, VOCAB + 5, 2**31 - 1, -(2**31)]
        )
        ids[: edges.numel()] = edges.clamp(min=-(2**31), max=2**31 - 1).to(ids.device)
    return ids.to(torch.int32)


@pytest.mark.parametrize("cell", op.CELLS, ids=lambda c: c.why[:44])
def test_certified_cells(cell, shards):
    start = cell.spec["shard"] * LOCAL
    weight = shards[start : start + LOCAL]
    ids = _ids(cell.spec)
    before = ids.clone()
    op.is_valid(ids, weight, start)
    out = op(ids, weight, start)
    assert out.shape == (*ids.shape, HIDDEN) and out.dtype == weight.dtype and out.is_contiguous()
    assert torch.equal(ids, before)
    ref = op.reference(ids, weight, start)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_shards_sum_to_the_full_lookup(shards):
    ids = torch.randint(0, VOCAB, (257,), device="cuda", dtype=torch.int32)
    total = sum(op(ids, shards[r * LOCAL : (r + 1) * LOCAL], r * LOCAL).float() for r in range(TP))
    want = torch.nn.functional.embedding(ids.long(), shards).float()
    assert torch.equal(total, want)


def test_guard_refuses_float_ids(shards):
    with pytest.raises(AssertionError):
        op.is_valid(torch.arange(4, device="cuda").float(), shards[:LOCAL])
