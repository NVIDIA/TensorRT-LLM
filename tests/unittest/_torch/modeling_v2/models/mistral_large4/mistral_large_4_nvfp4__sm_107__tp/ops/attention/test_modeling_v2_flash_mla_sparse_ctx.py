# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM107 GPU reference and guard tests for `sm_107__tp/ops/attention/flash_mla_sparse_ctx.py`."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp import (  # noqa: E501
    modeling as M,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.attention.flash_mla_sparse_ctx import (  # noqa: E501
    flash_mla_sparse_ctx as op,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.attention.cute_dsl_ds_mla_sparse_decode import (  # noqa: E501
    build as build_mla_decode,
)

__extra_import_path__ = ["../../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires VR200/SM107",
)

_OWNERS, _TPB, _TOPK, _FLASH_HEADS = 4, 32, 2048, 64
_LAT_DIM, _NOPE, _TILE, _ROW_BYTES = 576, 512, 128, 656
_SCALE = 128**-0.5


def _dev_rows(n: int, g: torch.Generator) -> torch.Tensor:
    dev = g.device
    codes = ((torch.rand(n, _NOPE, generator=g, device=dev) * 2 - 1) * 448).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.randint(-10, -3, (n, _NOPE // _TILE), generator=g, device=dev).float())
    rope = (torch.randn(n, _LAT_DIM - _NOPE, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    return torch.cat([codes.view(torch.uint8), scale.view(torch.uint8), rope.view(torch.uint8)], 1)


def _selections(pos: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    p = pos.long()[:, None]
    col = torch.arange(_TOPK, device=pos.device)[None]
    lo = col * (p + 1) // _TOPK
    hi = (col + 1) * (p + 1) // _TOPK
    draw = torch.minimum(
        lo + (torch.rand(pos.numel(), _TOPK, generator=g, device=pos.device) * (hi - lo)).long(),
        hi - 1,
    )
    draw[:, -1] = pos
    return torch.where(p < _TOPK, torch.where(col <= p, col, -1), draw).to(torch.int32)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_flash_mla_sparse_ctx_tp_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    heads, contexts, held = spec["heads"], spec["contexts"], spec["held"]
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(cell.seed_base())
    kv_lens = [c + n for c, n in contexts]
    new_lens = [n for _, n in contexts]
    pages_per = [-(-k // _TPB) for k in kv_lens]
    blocks = sum(pages_per) + 4
    pool = torch.full((blocks, _OWNERS, _TPB, _ROW_BYTES), 0xFF, dtype=torch.uint8, device=dev)
    pool[:, 1] = _dev_rows(blocks * _TPB, g).view(blocks, _TPB, _ROW_BYTES)
    latent_kv = pool.view(-1, _TPB, 1, _ROW_BYTES)
    order = torch.randperm(blocks, generator=g, device=dev).to(torch.int32)
    table = torch.zeros((len(contexts), max(pages_per) + 1), dtype=torch.int32, device=dev)
    used = 0
    for r, n_p in enumerate(pages_per):
        table[r, :n_p] = order[used : used + n_p]
        used += n_p
    req_idx = torch.cat(
        [torch.full((n,), r, dtype=torch.int32, device=dev) for r, n in enumerate(new_lens)]
    )
    direct_decode = bool(spec.get("direct_decode", False))
    pos = torch.cat([torch.arange(c, c + n, device=dev) for c, n in contexts])
    tc = pos.numel()
    if direct_decode:
        q = (torch.randn(tc, heads, _LAT_DIM, generator=g, device=dev) * 0.1).to(torch.bfloat16)
    else:
        q = torch.zeros(tc, _FLASH_HEADS, _LAT_DIM, dtype=torch.bfloat16, device=dev)
        q[:, :heads] = (torch.randn(tc, heads, _LAT_DIM, generator=g, device=dev) * 0.1).to(
            torch.bfloat16
        )
    sel = _selections(pos, g)
    lat_out = torch.empty(tc, heads, _NOPE, dtype=torch.bfloat16, device=dev)

    cu_kv = torch.tensor([0, *kv_lens], dtype=torch.int64, device=dev).cumsum(0)
    cu_kv_host = cu_kv.cpu().tolist()
    step = dict(num_contexts=len(contexts), cu_ctx_kv=cu_kv, host_cu_ctx_kv=cu_kv_host)
    mla_decode = (
        build_mla_decode(torch.cuda.current_device(), num_heads=heads) if direct_decode else None
    )
    if direct_decode:
        ctx = SimpleNamespace(ws_buf=None, sub_batches=[(0, tc)], sched={}, direct_decode=True)
    else:
        target = M.PrefillTarget.__new__(M.PrefillTarget)
        target.core = SimpleNamespace(ctx_workspace_rows=held, lat_dim=_LAT_DIM)
        target._ws_buf = None
        ctx = target._ctx_workspace(step, tc, dev)

    got = op(
        q,
        pool,
        latent_kv,
        table,
        req_idx,
        sel,
        _SCALE,
        lat_out,
        ctx=ctx,
        kv_source=1,
        shared_source=True,
        pool_row=1,
        tokens_per_block=_TPB,
        stride_factor=_OWNERS * _TPB,
        idx_topk=_TOPK,
        mla_decode=mla_decode,
    )
    assert got is lat_out
    sample = torch.randperm(tc, generator=g, device=dev)[:64]
    ref = op.reference(
        q[sample],
        pool,
        latent_kv,
        table,
        req_idx[sample],
        sel[sample],
        _SCALE,
        lat_out[sample],
        ctx=ctx,
        kv_source=1,
        shared_source=True,
        pool_row=1,
        tokens_per_block=_TPB,
        stride_factor=_OWNERS * _TPB,
        idx_topk=_TOPK,
        mla_decode=mla_decode,
    )
    rel = float((got[sample].float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12))
    assert rel < 1e-2, rel


def test_flash_mla_sparse_ctx_tp_guard() -> None:
    dev = torch.device("cuda")
    q = torch.zeros((4, _FLASH_HEADS, _LAT_DIM), dtype=torch.bfloat16, device=dev)
    pool = torch.zeros((4, _OWNERS, _TPB, _ROW_BYTES), dtype=torch.uint8, device=dev)
    table = torch.zeros((1, 4), dtype=torch.int32, device=dev)
    req_idx = torch.zeros((4,), dtype=torch.int32, device=dev)
    sel = torch.full((4, _TOPK), -1, dtype=torch.int32, device=dev)
    lat_out = torch.empty((4, 8, _NOPE), dtype=torch.bfloat16, device=dev)
    with validating(op), pytest.raises(ValueError, match="pool_row"):
        op(
            q,
            pool,
            pool.view(-1, _TPB, 1, _ROW_BYTES),
            table,
            req_idx,
            sel,
            _SCALE,
            lat_out,
            ctx=SimpleNamespace(ws_buf=None, sub_batches=[(0, 4)], sched={}),
            kv_source=0,
            shared_source=False,
            pool_row=99,
            tokens_per_block=_TPB,
            stride_factor=_OWNERS * _TPB,
            idx_topk=_TOPK,
        )
