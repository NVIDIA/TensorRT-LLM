# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the dsa_topk_order_remap catalog entry."""

from __future__ import annotations

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch.attention.kernels.blackwell.dsa_topk_order_remap import (
    dsa_topk_order_remap_into,
)
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.topk.dsa_topk_order_remap import (
    dsa_topk_order_remap as op,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "dsa_topk_order_remap requires CUDA"
if not IS_CUTLASS_DSL_AVAILABLE or torch.cuda.get_device_capability() < (10, 0):
    pytest.skip("requires Blackwell + CuTe DSL", allow_module_level=True)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    rows, reqs, k, bs, kv_len, invalid = (
        s["rows"],
        s["requests"],
        s["k"],
        s["block_size"],
        s["kv_len"],
        s["invalid"],
    )
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    req_id = (torch.arange(rows, device="cuda", dtype=torch.int32) * reqs) // max(rows, 1)
    table_w = math.ceil(kv_len / bs) + 8
    block_table = torch.randint(
        0, 10_000, (reqs, table_w), generator=g, device="cuda", dtype=torch.int32
    )
    # Mix reachable negative holes and an out-of-range position to verify -1 masking.
    block_table[:, 0] = -1
    block_table[:, -2:] = -1
    indices = torch.full((rows, k), -1, dtype=torch.int32, device="cuda")
    valid_k = k - invalid
    for r in range(rows):
        perm = torch.randperm(kv_len, generator=g, device="cuda")[:valid_k].to(torch.int32)
        perm[0] = 3  # page 0 -> -1 hole
        if valid_k > 1:
            perm[1] = table_w * bs + 5  # beyond block_table width -> -1
        indices[r, :valid_k] = perm
        # Shuffle valid and -1 entries across the row.
        shuf = torch.randperm(k, generator=g, device="cuda")
        indices[r] = indices[r, shuf]

    stride_factor = 12 * bs
    layer_id = 5
    got = op(req_id, block_table, indices, bs, k, stride_factor, layer_id)
    ref = op.reference(req_id, block_table, indices, bs, k, stride_factor, layer_id)
    assert torch.equal(got, ref)


def test_strided_req_id_and_implicit_rows_per_req() -> None:
    g = torch.Generator(device="cuda").manual_seed(17)
    block_table = torch.randint(0, 1000, (3, 16), generator=g, device="cuda", dtype=torch.int32)
    indices = torch.stack(
        [torch.randperm(512, generator=g, device="cuda")[:512].to(torch.int32) for _ in range(4)],
        dim=0,
    )
    # Strided req_id [0, 1] from [0, 2, 1, 2][::2]: kernel reads stride-aware values, matching reference.
    strided_req = torch.tensor([0, 2, 1, 2], dtype=torch.int32, device="cuda")[::2]
    with validating(op):
        got_s = op(strided_req, block_table, indices[:2], 64, 512, 768, 2)
    ref_s = op.reference(strided_req, block_table, indices[:2], 64, 512, 768, 2)
    assert torch.equal(got_s, ref_s)

    # Implicit req_id=None with rows_per_req=2 matches explicit [0, 0, 1, 1].
    out_imp = torch.empty_like(indices)
    dsa_topk_order_remap_into(indices, out_imp, None, block_table, 64, 768, 2, rows_per_req=2)
    ref_imp = op.reference(
        torch.tensor([0, 0, 1, 1], dtype=torch.int32, device="cuda"),
        block_table,
        indices,
        64,
        512,
        768,
        2,
    )
    assert torch.equal(out_imp, ref_imp)


def test_guards_refuse_duplicates_and_bad_req_id() -> None:
    req_id = torch.tensor([0], dtype=torch.int32, device="cuda")
    table = torch.zeros((1, 8), dtype=torch.int32, device="cuda")
    idx = torch.arange(128, dtype=torch.int32, device="cuda").unsqueeze(0)
    idx[0, 1] = 0  # duplicate
    with pytest.raises(AssertionError, match="duplicate"):
        with validating(op):
            op(req_id, table, idx, 64, 128, 64, 0)
    with pytest.raises(AssertionError, match="out of bounds"):
        with validating(op):
            bad_req = torch.tensor([1], dtype=torch.int32, device="cuda")
            good_idx = torch.arange(128, dtype=torch.int32, device="cuda").unsqueeze(0)
            op(bad_req, table, good_idx, 64, 128, 64, 0)
