# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the Kimi K3.1 dsa_topk_order_remap entry: integer output, compared exactly.

The top-k rows are built as a top-k kernel hands them over: distinct request-local key positions
in any order with the unused (-1) slots anywhere in the row. The entry must equal its reference
(a torch sort, then the pool rows) bit for bit.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_topk_order_remap import (  # noqa: E501
    dsa_topk_order_remap as op,
)

__extra_import_path__ = ["../../../..", ".", "../.."]
import _k31_topk_inputs as inputs  # noqa: E402
from _k31_utils import sample_cells  # noqa: E402
from _validating import certifying  # noqa: E402,F401

pytestmark = inputs.on_sm103

#: A boundary and a typical cell of ``op.CELLS``.
_CELLS = sample_cells(op.CELLS, size_key="rows")[:2]


#: Context requests ahead of the generation rows in the "gen_rows" table layout.
_NUM_CONTEXTS = 3


def _rows(spec, gen) -> torch.Tensor:
    rows, topk, kv_len, invalid = spec["rows"], spec["topk"], spec["kv_len"], spec["invalid"]
    picks = topk - invalid
    if spec["order"] == "clustered":
        # A few dense runs of consecutive positions.
        starts = torch.randint(0, kv_len - picks, (rows, 1), generator=gen, device="cuda")
        keys = (starts + torch.arange(picks, device="cuda")).int()
    else:
        keys = torch.rand(rows, kv_len, generator=gen, device="cuda").argsort(dim=1)[:, :picks]
        keys = keys.int()
    pad = torch.full((rows, invalid), -1, dtype=torch.int32, device="cuda")
    full = torch.cat([keys, pad], dim=1)
    if spec["order"] == "ascending":
        keyed = torch.where(full < 0, torch.iinfo(torch.int32).max, full).sort(dim=1).values
        return torch.where(keyed == torch.iinfo(torch.int32).max, -1, keyed)
    perm = torch.rand(rows, topk, generator=gen, device="cuda").argsort(dim=1)
    return full.gather(1, perm).contiguous()


def _build(spec, seed: int) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    rows, requests, tpb = spec["rows"], spec["requests"], spec["tokens_per_block"]
    lead = _NUM_CONTEXTS if spec["table_layout"] == "gen_rows" else 0
    shape = (lead + requests, spec["table_width"])
    table = torch.randint(
        0, spec["pool_pages"], shape, generator=gen, dtype=torch.int32, device="cuda"
    )
    if spec.get("holes"):
        table.masked_fill_(torch.rand(shape, generator=gen, device="cuda") < 0.05, -1)
    req_id = (torch.arange(rows) * requests // rows).int().cuda()
    return dict(
        req_id=req_id,
        block_table=table[lead:],
        token_indices=_rows(spec, gen),
        block_size=tpb,
        num_topk_tokens=spec["topk"],
        stride_factor=spec["page_index_scale"] * tpb,
        layer_id=spec["layer"],
    )


@pytest.mark.parametrize("cell", _CELLS, ids=[c.why[:48] for c in _CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(op)
    args = _build(cell.spec, inputs.seed_of(cell))
    out = op(**args)
    ref = op.reference(**args)
    torch.cuda.synchronize()
    assert torch.equal(out, ref)


def test_prefill_radix_remap_replays_current_pages():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.attention.prefill_radix_remap import (
        prewarm_prefill_radix_remap,
    )

    top_k, block = 2048, 64
    device = torch.device("cuda", torch.cuda.current_device())
    keys = torch.arange(top_k, dtype=torch.int32, device=device)
    tokens = torch.empty((4, top_k + 4), dtype=torch.int32, device=device)[:, :top_k]
    tokens[0] = keys.flip(0)
    tokens[1] = keys.flip(0) * 131
    tokens[1, :3] = tokens.new_tensor([262_142, 262_143, 262_144])
    tokens[2] = keys * 31
    tokens[2, ::7] = -17
    tokens[3].fill_(-1)
    requests = tokens.new_tensor([0, 1, 0, 0])
    width = 4097
    table = torch.arange(2 * (width + 3), dtype=torch.int32, device=device).reshape(2, -1)
    table = table.flip(1)[:, 1 : width + 1]
    table[:, 19::61] = -1
    remap = prewarm_prefill_radix_remap(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = remap(requests, table, tokens, block, top_k, 24 * block, 12)

    for changed in (False, True):
        if changed:
            requests.copy_(requests.flip(0))
            table.copy_(table.flip(0))
            tokens[0].copy_(tokens[2])
            tokens[1, 7] = 64 * width
        graph.replay()
        expected = op.reference(requests, table, tokens, block, top_k, 24 * block, 12)
        assert torch.equal(actual, expected)
