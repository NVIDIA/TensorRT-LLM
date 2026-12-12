# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU test for the sm_107 dep target's convert_req_index_to_workspace entry."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__dep.ops.attention.convert_req_index_to_workspace import (  # noqa: E501
    convert_req_index_to_workspace as op,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)

_UNWRITTEN = -7
_PAD = 8
_OTHER_KV = 100000


def _build(spec, seed: int):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    kv, new, topk = spec["kv"], spec["new"], spec["topk"]
    first = spec.get("first", 0)
    requests = spec.get("requests", len(kv))
    lens = [_OTHER_KV] * requests
    lens[first : first + len(kv)] = kv
    starts = torch.tensor([0, *lens[:-1]], dtype=torch.int64).cumsum(0)
    ws_off = (starts - starts[first]).to(torch.int32).to(dev)
    req_id = torch.cat(
        [torch.full((n,), first + r, dtype=torch.int32) for r, n in enumerate(new)]
    ).to(dev)
    pos = torch.cat([torch.arange(k - n, k) for k, n in zip(kv, new)]).to(dev)
    col = torch.arange(topk, device=dev)[None]
    draw = (torch.rand(pos.numel(), topk, device=dev, generator=g) * (pos[:, None] + 1)).long()
    draw[:, -1] = pos
    sel = torch.where(pos[:, None] < topk, torch.where(col <= pos[:, None], col, -1), draw)
    lead = spec.get("lead", 0)
    sel_buf = torch.randint(-1, 1000, (lead + pos.numel(), topk), device=dev, generator=g)
    sel_buf[lead:] = sel
    sel_buf = sel_buf.to(torch.int32)
    out_buf = torch.full((pos.numel() + _PAD, topk), _UNWRITTEN, dtype=torch.int32, device=dev)
    return (req_id, sel_buf[lead:], ws_off, out_buf[: pos.numel()]), out_buf, kv


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:52] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    args, out_buf, kv = _build(cell.spec, zlib.crc32(cell.why.encode()))
    req_id, sel, ws_off, _ = args
    out = op(*args)
    assert out.data_ptr() == args[3].data_ptr()
    ref = op.reference(*args)
    assert torch.equal(out, ref)
    assert bool((out_buf[out.shape[0] :] == _UNWRITTEN).all()), "wrote past the call's rows"
    assert torch.equal(out < 0, sel < 0), "empty slot polarity changed"
    lo = ws_off[req_id.long()].long()[:, None]
    hi = lo + torch.tensor(kv, device=out.device)[req_id.long() - int(req_id.min())][:, None]
    valid = out >= 0
    assert bool(((out >= lo) & (out < hi))[valid].all()), "selection left its request's run"


def test_strided_rows_and_guard_refusals() -> None:
    """Wider row-strided buffers match reference; short out, column-strided sel and int64 fail."""
    (req_id, sel, ws_off, out), out_buf, _ = _build(dict(kv=[4000], new=[64], topk=2048), 5)
    wide_sel = torch.full((sel.shape[0], 2048 + 64), 5, dtype=torch.int32, device="cuda")
    wide_sel[:, :2048] = sel
    wide_out = torch.full((out.shape[0], 2048 + 32), _UNWRITTEN, dtype=torch.int32, device="cuda")
    with validating(op):
        got = op(req_id, wide_sel[:, :2048], ws_off, wide_out[:, :2048])
    assert torch.equal(got, op.reference(req_id, sel, ws_off, out))
    assert bool((wide_out[:, 2048:] == _UNWRITTEN).all())

    with validating(op), pytest.raises(ValueError, match="must match sel"):
        op(req_id, sel, ws_off, out[:40])
    with validating(op), pytest.raises(ValueError, match="contiguous rows"):
        op(req_id, sel.t().contiguous().t(), ws_off, out)
    with validating(op), pytest.raises(ValueError, match="int32"):
        op(req_id, sel.long(), ws_off, out)
    assert bool((out_buf == _UNWRITTEN).all()), "refused call wrote out_buf"
