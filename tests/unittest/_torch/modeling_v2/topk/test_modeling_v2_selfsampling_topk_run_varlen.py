# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the selfsampling_topk_run_varlen catalog entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.topk.selfsampling_topk_run_varlen import (
    selfsampling_topk_run_varlen as op,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107):
    pytest.skip("selfsampling_topk_run_varlen requires SM100/SM103/SM107", allow_module_level=True)


def _build(spec: dict, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    batch, next_n = spec["batch"], spec["next_n"]
    rows = batch * next_n
    width = spec["width"]
    stride = spec.get("row_stride", width)
    buf = torch.randn(rows, stride, generator=g, device="cuda").to(spec["dtype"])
    logits = buf[:, :width]
    lo, hi = spec["kv_range"]
    kv_lens = torch.randint(lo, hi + 1, (batch,), generator=g, device="cuda", dtype=torch.int32)
    indices = torch.full((rows, spec["top_k"]), -7, dtype=torch.int32, device="cuda")
    return logits, kv_lens, indices


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    logits, kv_lens, indices = _build(s, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ref = op.reference(
        logits, kv_lens, indices, next_n=s["next_n"], compress_ratio=s["compress_ratio"]
    )
    out = op(
        logits,
        kv_lens,
        indices,
        next_n=s["next_n"],
        compress_ratio=s["compress_ratio"],
        max_seq_len=s["width"] * s["compress_ratio"],
        deterministic=s["deterministic"],
        sorting=s["sorting"],
    )
    assert out is indices
    if s["sorting"] == "ascending":
        # -1 pads stay at tail when sorted ascending.
        assert torch.equal(out, ref)
    elif s["deterministic"]:
        for r in range(out.shape[0]):
            got = set(out[r][out[r] >= 0].tolist())
            want = set(ref[r][ref[r] >= 0].tolist())
            assert got == want
    else:
        cshift = 0 if s["compress_ratio"] == 1 else 2
        for r in range(out.shape[0]):
            n = (int(kv_lens[r // s["next_n"]]) - s["next_n"] + (r % s["next_n"]) + 1) >> cshift
            if n <= s["top_k"]:
                got_valid = torch.sort(out[r][out[r] >= 0]).values
                want_valid = torch.sort(ref[r][ref[r] >= 0]).values
                assert torch.equal(got_valid, want_valid)
            else:
                g_idx = out[r].long()
                w_idx = ref[r].long()
                assert int(g_idx.min()) >= 0 and int(g_idx.max()) < n
                assert g_idx.unique().numel() == s["top_k"]
                assert torch.equal(
                    torch.sort(logits[r, g_idx].float()).values,
                    torch.sort(logits[r, w_idx].float()).values,
                )


def test_guards_refuse_oob_kv_lens() -> None:
    s = op.CELLS[0].spec
    logits, kv_lens, indices = _build(s, seed=1)
    kv_lens_bad = kv_lens.clone()
    kv_lens_bad[0] = s["width"] + 16
    with pytest.raises(AssertionError, match="exceeds logits width"):
        with validating(op):
            op(logits, kv_lens_bad, indices, next_n=s["next_n"], max_seq_len=s["width"] * 2)

    kv_lens_env = kv_lens.clone()
    kv_lens_env[0] = 5000
    with pytest.raises(AssertionError, match="exceeds max_seq_len"):
        with validating(op):
            op(logits, kv_lens_env, indices, next_n=s["next_n"], max_seq_len=4096)
