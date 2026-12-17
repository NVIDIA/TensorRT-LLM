# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the cute_dsl_indexer_topk_decode catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.catalog.topk.cute_dsl_indexer_topk_decode import (
    cute_dsl_indexer_topk_decode as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or not IS_CUTLASS_DSL_AVAILABLE or get_sm_version() < 100:
    pytest.skip(
        "cute_dsl_indexer_topk_decode requires SM100+ and CUTLASS CuTe DSL",
        allow_module_level=True,
    )


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch, next_n = spec["batch"], spec["next_n"]
    rows = batch * next_n
    width = spec["width"]
    stride = width + spec.get("row_pad", 0)
    # Allocate with >= 32-byte alignment and 8-col multiple padding for 256-bit loads.
    stride = ((stride + 15) // 16) * 16
    buf = torch.randn(rows, stride, generator=g, device="cuda")
    if spec["ties"]:
        buf = torch.round(buf * 4.0) / 4.0
    logits = buf.to(spec["dtype"])[:, :width]
    lo, hi = spec["kv_range"]
    seq_lens = torch.randint(lo, hi + 1, (batch,), generator=g, device="cuda", dtype=torch.int32)
    out = torch.full((rows, spec["top_k"]), -1, dtype=torch.int32, device="cuda")
    return logits, seq_lens, out


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    logits, seq_lens, out = _build(s, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ref = op.reference(logits, seq_lens, out, s["top_k"], s["next_n"])
    got = op(logits, seq_lens, out, s["top_k"], s["next_n"])
    assert got is out
    for r in range(out.shape[0]):
        n = int(seq_lens[r // s["next_n"]]) - s["next_n"] + (r % s["next_n"]) + 1
        if n <= s["top_k"]:
            assert torch.equal(got[r], ref[r])
        else:
            g_idx = got[r].long()
            w_idx = ref[r].long()
            assert int(g_idx.min()) >= 0 and int(g_idx.max()) < n
            assert g_idx.unique().numel() == s["top_k"]
            got_vals = torch.sort(logits[r, g_idx].float()).values
            want_vals = torch.sort(logits[r, w_idx].float()).values
            assert torch.equal(got_vals, want_vals)


def test_guard_refuses_oob_seq_lens() -> None:
    s = op.CELLS[0].spec
    logits, seq_lens, out = _build(s, seed=7)
    bad_lens = seq_lens.clone()
    bad_lens[0] = s["width"] + 8
    with pytest.raises(AssertionError, match="exceeds input_values width"):
        with validating(op):
            op(logits, bad_lens, out, s["top_k"], s["next_n"])
