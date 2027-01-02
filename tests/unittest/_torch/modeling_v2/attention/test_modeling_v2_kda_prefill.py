# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the kda_prefill catalog entry."""

from __future__ import annotations

import math
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.attention.kda_prefill import kda_prefill as op
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

if not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107):
    pytest.skip("kda_prefill requires SM100/SM103/SM107", allow_module_level=True)

_HEAD_DIM = 128
_LOWER_BOUND = -5.0
_SCALE = _HEAD_DIM**-0.5


def _schedule(lengths: tuple[int, ...]):
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    chunks = [0]
    for length in lengths:
        chunks.append(chunks[-1] + (length + 15) // 16)
    return (
        torch.tensor(order, dtype=torch.int32, device="cuda"),
        torch.tensor(chunks, dtype=torch.int32, device="cuda"),
    )


def _build(spec: dict, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    heads, seq_lens = spec["heads"], spec["seq_lens"]
    total = sum(seq_lens)
    q, k, v, g = (
        (torch.randn(1, total, heads, _HEAD_DIM, generator=gen, device="cuda") * 0.5).to(
            torch.bfloat16
        )
        for _ in range(4)
    )
    beta = torch.randn(1, total, heads, generator=gen, device="cuda").to(torch.bfloat16)
    pool = spec["pool"]
    row_elems = heads * _HEAD_DIM * _HEAD_DIM
    buf = (torch.randn(pool, row_elems + 1024, generator=gen, device="cuda") * 0.05).to(
        spec["state_dtype"]
    )
    state_pool = buf[:, :row_elems].view(pool, heads, _HEAD_DIM, _HEAD_DIM)
    for slot, fresh in zip(spec["slots"], spec["fresh"]):
        if fresh:
            state_pool[slot].zero_()
    slots = torch.tensor(spec["slots"], dtype=torch.int32, device="cuda")
    bounds = [0]
    for length in seq_lens:
        bounds.append(bounds[-1] + length)
    cu_seqlens = torch.tensor(bounds, dtype=torch.int64, device="cuda")
    a_log = torch.empty(heads, device="cuda").uniform_(1, 16, generator=gen).log()
    dt_bias = torch.empty(heads * _HEAD_DIM, device="cuda").uniform_(
        math.log(1e-3), math.log(1e-1), generator=gen
    )
    seq_order, cu_chunks = _schedule(seq_lens) if spec["planned"] else (None, None)
    return [
        q,
        k,
        v,
        g,
        beta,
        state_pool,
        slots,
        cu_seqlens,
        a_log,
        dt_bias,
        _SCALE,
        _LOWER_BOUND,
        spec["mode"],
        max(seq_lens),
        seq_order,
        cu_chunks,
        0,
    ]


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args = _build(cell.spec, seed=zlib.crc32(cell.why.encode()) % 2**31)
    want_out, want_pool = op.reference(*args)
    out = op(*args)
    assert out.shape == args[0].shape and out.dtype == torch.bfloat16
    out_err = (
        (out.float() - want_out.float()).abs().max() / want_out.float().abs().max().clamp_min(1e-6)
    ).item()
    assert out_err <= 2e-2, f"output relative error {out_err:.3e}"
    pool_err = (
        (args[5].float() - want_pool.float()).abs().max()
        / want_pool.float().abs().max().clamp_min(1e-6)
    ).item()
    assert pool_err <= 1e-2, f"state relative error {pool_err:.3e}"


def test_guards_refuse_bad_metadata() -> None:
    args = _build(op.CELLS[0].spec, seed=1)
    bad_slots = list(args)
    bad_slots[6] = torch.tensor([1, 1, 2, 3], dtype=torch.int32, device="cuda")
    with pytest.raises(AssertionError, match="unique slots"):
        with validating(op):
            op(*bad_slots)

    bad_cu = list(args)
    bad_cu[7] = args[7] + 1
    with pytest.raises(AssertionError, match="cu_seqlens"):
        with validating(op):
            op(*bad_cu)

    bad_mode = list(args)
    bad_mode[12] = "small-bh"
    with pytest.raises(AssertionError, match="small-bh"):
        with validating(op):
            op(*bad_mode)
