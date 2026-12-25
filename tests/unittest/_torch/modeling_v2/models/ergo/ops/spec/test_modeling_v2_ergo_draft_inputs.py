# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one-launch drafter inputs and paged indices against the stock lines, bit for bit."""

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.ergo.core import _TargetEmbedding
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.spec.ergo_draft_inputs import (
    ergo_draft_inputs,
    ergo_draft_paged_indices,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)

VOCAB = 4096
HIDDEN = 8192
# Context slots; the last one is the dummy slot of graph padding.
SLOTS = 20
MAX_CTX = 4096
# Pages of a 1M-token slot.
PAGES_PER_SLOT = 32768


@pytest.fixture(scope="module")
def embedding() -> nn.Module:
    gen = torch.Generator(device="cuda").manual_seed(7)
    table = torch.randn((VOCAB, HIDDEN), generator=gen, device="cuda")
    return _TargetEmbedding(
        nn.ParameterDict({"embed": nn.Parameter(table, requires_grad=False)}), torch.bfloat16
    )


@pytest.mark.parametrize("cell", ergo_draft_inputs.CELLS, ids=lambda c: c.why)
def test_ergo_draft_inputs(cell, embedding, certifying):  # noqa: F811
    op = ergo_draft_inputs
    certifying(op)
    spec = cell.spec
    batch = spec["batch"]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    width = 12 if spec.get("wide_rows") else 9
    accepted = torch.randint(
        0, VOCAB, (batch, width), generator=gen, device="cuda", dtype=torch.int32
    )[:, :9]
    counts = torch.randint(0, 10, (batch,), generator=gen, device="cuda", dtype=torch.int32)
    slots = torch.randperm(SLOTS - 1, generator=gen, device="cuda")[:batch].contiguous()
    if spec.get("padding"):
        slots[-spec["padding"] :] = SLOTS - 1
    lengths = torch.randint(0, MAX_CTX - 16, (SLOTS,), generator=gen, device="cuda")
    if spec.get("at_limit"):
        lengths[slots[: batch // 2 + 1]] = MAX_CTX - torch.arange(batch // 2 + 1, device="cuda")
    mask_id = VOCAB if spec.get("mask_outside") else VOCAB - 1
    trained = (
        torch.randn((HIDDEN,), generator=gen, device="cuda").bfloat16() if spec["trained"] else None
    )
    args = (embedding, accepted, counts, slots, lengths, MAX_CTX, mask_id, trained, 8, 9)
    out = op(*args)
    assert out is not None, "the layout is the TP8 generation worker's"
    for got, want in zip(out, op.reference(*args), strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want)


@pytest.mark.parametrize("cell", ergo_draft_paged_indices.CELLS, ids=lambda c: c.why)
def test_ergo_draft_paged_indices(cell, certifying):  # noqa: F811
    op = ergo_draft_paged_indices
    certifying(op)
    spec = cell.spec
    batch = spec["batch"]
    dtype = torch.int32 if spec.get("int32") else torch.int64
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    if "lengths" in spec:
        num_ctx = torch.tensor(spec["lengths"], device="cuda", dtype=dtype)
    else:
        num_ctx = torch.randint(0, 1 << 20, (batch,), generator=gen, device="cuda", dtype=dtype)
    rows = torch.randperm(SLOTS, generator=gen, device="cuda")[:batch].to(dtype)
    accepted = torch.randint(1, 10, (batch, 1), generator=gen, device="cuda", dtype=dtype)
    query = (num_ctx[:, None] + accepted + torch.arange(8, device="cuda", dtype=dtype)).contiguous()
    args = (num_ctx, rows, query, 8, PAGES_PER_SLOT, 32)
    out = op(*args)
    assert out is not None, "the layout is the TP8 generation worker's"
    for got, want in zip(out, op.reference(*args), strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want)
