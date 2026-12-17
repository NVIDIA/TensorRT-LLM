# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_indexer_topk_prefill_blackwell catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.topk.cute_dsl_indexer_topk_prefill_blackwell import (
    cute_dsl_indexer_topk_prefill_blackwell as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE or get_sm_version() < 100:
    pytest.skip(
        "cute_dsl_indexer_topk_prefill_blackwell requires SM100+ and CUTLASS CuTe DSL",
        allow_module_level=True,
    )


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows, width, top_k = spec["rows"], spec["width"], spec["top_k"]
    start_off = spec["row_start_offset"]
    buf = torch.randn(rows, width, generator=g, device="cuda")
    if spec["ties"]:
        buf = torch.round(buf * 4.0) / 4.0
    logits = buf.to(spec["dtype"]).contiguous()
    row_starts = torch.full((rows,), start_off, dtype=torch.int32, device="cuda")
    if spec.get("all_short"):
        lengths = torch.randint(
            0, top_k + 1, (rows,), generator=g, device="cuda", dtype=torch.int32
        )
        lengths[0] = 0
    else:
        lengths = torch.randint(
            max(1, top_k // 2),
            width - start_off + 1,
            (rows,),
            generator=g,
            device="cuda",
            dtype=torch.int32,
        )
    row_ends = (row_starts + lengths).contiguous()
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
    return logits, row_starts, row_ends, out


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    logits, row_starts, row_ends, out = _build(s, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ref = op.reference(logits, row_starts, row_ends, out, s["top_k"])
    got = op(logits, row_starts, row_ends, out, s["top_k"])
    assert got is out
    for r in range(s["rows"]):
        lo, hi = int(row_starts[r]), int(row_ends[r])
        length = hi - lo
        if length <= s["top_k"]:
            got_valid = torch.sort(got[r][got[r] >= 0]).values
            want_valid = torch.sort(ref[r][ref[r] >= 0]).values
            assert torch.equal(got_valid, want_valid)
            assert int((got[r] == -1).sum()) == s["top_k"] - length
        else:
            g_local = got[r].long()
            w_local = ref[r].long()
            assert int(g_local.min()) >= 0 and int(g_local.max()) < length
            assert g_local.unique().numel() == s["top_k"]
            got_vals = torch.sort(logits[r, lo + g_local].float()).values
            want_vals = torch.sort(logits[r, lo + w_local].float()).values
            assert torch.equal(got_vals, want_vals)


def test_guards_refuse_oob_and_non_contiguous() -> None:
    s = op.CELLS[0].spec
    logits, row_starts, row_ends, out = _build(s, seed=5)
    bad_ends = row_ends.clone()
    bad_ends[0] = s["width"] + 1
    with pytest.raises(AssertionError, match="exceeds input_values width"):
        with validating(op):
            op(logits, row_starts, bad_ends, out, s["top_k"])

    bad_starts = row_starts.clone()
    bad_starts[0] = bad_ends[0] = row_ends[0]
    bad_starts[0] = row_ends[0] + 1
    with pytest.raises(AssertionError, match="0 <= row_starts <= row_ends"):
        with validating(op):
            op(logits, bad_starts, row_ends, out, s["top_k"])
