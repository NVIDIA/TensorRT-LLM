# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for `csa2_sparse_decode_sc`, the SM107 lineage of the fused sparse decode, on the packed pools."""

import pytest
import torch
from _v41_util import DEV, gen_for

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import inverse_rope_mxfp8
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_pack_rows import (
    csa2_pack_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_rows_io import (
    csa2_row_addr,
    csa2_scatter_rows,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_decode import (
    csa2_sparse_decode_operands,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_sparse_decode_sc import (  # noqa: E501
    COMBINE_EARLY,
    DQ_BIJ_MIN_ROWS,
    csa2_sparse_decode_sc,
    csa2_sparse_decode_sc_workspace,
    native_ops,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.attention.csa2_store_rows import (
    csa2_stock_rope_table,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="the SM107 lineage of the fused decode",
)
H, D, WIN, TOPK, HIST = 64, 512, 128, 512, (600, 6000)


def _build(cell):
    """The pools and step tensors of one cell."""
    s = cell.spec
    gen = gen_for(cell)
    ratio, ctx = s["ratio"], "ctx" in s
    if ctx:
        reqs = s["ctx"]
    else:
        hist = torch.randint(*HIST, (s["reqs"],), generator=gen, device=DEV).tolist()
        reqs = [(h, s["per"]) for h in hist]
    nreq = len(reqs)
    maxlen = max(h + n for h, n in reqs)
    nblk = maxlen // 128 + 2
    # every request's pages, shuffled over the pool; only the window's pages hold rows
    swa_pool = torch.zeros(nreq * nblk + 1, 128, 528, dtype=torch.uint8, device=DEV)
    perm = torch.randperm(nreq * nblk, generator=gen, device=DEV).int() + 1
    swa_table = perm.view(nreq, nblk)
    pos, rid, cs, step_kv = [], [], [], []
    for r, (h, n) in enumerate(reqs):
        lo = max(0, h + n - WIN - (n if ctx else 0))
        hi = h + (0 if ctx else n)
        kv = torch.randn(h + n - lo, D, generator=gen, device=DEV)
        if hi > lo:
            pp = torch.arange(lo, hi, device=DEV)
            a = csa2_row_addr(swa_table, torch.full_like(pp, r), pp, 128)
            ok = torch.ones_like(a, dtype=torch.bool)
            csa2_scatter_rows(swa_pool, a, csa2_pack_rows(kv[: hi - lo], "swa"), ok)
        step_kv.append(kv[h - lo :])
        p = torch.arange(h, h + n, device=DEV)
        pos.append(p), rid.append(torch.full_like(p, r)), cs.append(torch.full_like(p, h))
    pos, rid, cs = torch.cat(pos), torch.cat(rid), torch.cat(cs)
    main_pool = main_table = topk = None
    if ratio:
        rpp = 128 // ratio
        ncomp = maxlen // ratio + 1
        mblk = ncomp // rpp + 2
        main_pool = torch.zeros(nreq * mblk + 1, rpp, 288, dtype=torch.uint8, device=DEV)
        mperm = torch.randperm(nreq * mblk, generator=gen, device=DEV).int() + 1
        main_table = mperm.view(nreq, mblk)
        for r, (h, n) in enumerate(reqs):
            rows = torch.arange((h + n) // ratio + 1, device=DEV)
            a = csa2_row_addr(main_table, torch.full_like(rows, r), rows, rpp)
            data = csa2_pack_rows(torch.randn(len(rows), D, generator=gen, device=DEV), "main")
            csa2_scatter_rows(main_pool, a, data, torch.ones_like(a, dtype=torch.bool))
        visible = ((pos + 1) // ratio).tolist()
        topk = torch.full((len(pos), TOPK), -1, dtype=torch.int32, device=DEV)
        for t, v in enumerate(visible):
            k = min(TOPK, v)
            if k:
                sel = torch.randperm(v, generator=gen, device=DEV)[:k].sort().values
                topk[t, :k] = sel.int()
    q = torch.randn(len(pos), H, D, generator=gen, device=DEV).bfloat16()
    if s.get("fp8_q"):
        q = q.to(torch.float8_e4m3fn)
    angles = torch.rand(maxlen + 1, 32, 1, generator=gen, device=DEV) * 6.28
    table = csa2_stock_rope_table(torch.cat((angles.cos(), angles.sin()), dim=-1))
    args = (
        csa2_sparse_decode_sc_workspace(DEV), q, torch.randn(H, generator=gen, device=DEV),
        pos.int(), rid, swa_pool, swa_table, WIN, D**-0.5, main_pool, main_table, topk, ratio,
    )  # fmt: skip
    kw = dict(step_rows=csa2_pack_rows(torch.cat(step_kv), "swa"), cs=cs) if ctx else {}
    mxfp8 = (pos.int(), table) if s.get("mxfp8") else None
    return args, kw, mxfp8


def _check(got, ref):
    err = (got.float() - ref.float()).abs()
    assert err.max() < 0.08 and err.mean() < 4e-3, (float(err.max()), float(err.mean()))


def _dequant_mxfp8(data, scales):
    """The MXFP8 output as float [n, 64 * 512]: E4M3 x 2^(UE8M0 - 127) per 32 channels, each group's scales read through
    the CUTLASS 128x4 layout of its [pad128(n), 128] tile (the kernel's and the engine's layout)."""
    g, n, w = data.shape
    rows = -(-n // 128) * 128
    r = torch.arange(n, device=data.device).view(1, n, 1)
    b = torch.arange(w // 32, device=data.device).view(1, 1, -1)
    grp = torch.arange(g, device=data.device).view(g, 1, 1)
    idx = (
        grp * rows * 128 + r // 128 * 16384 + r % 32 * 16 + r % 128 // 32 * 4 + b // 4 * 512 + b % 4
    )
    factor = torch.exp2(scales.long()[idx].float() - 127).repeat_interleave(32, dim=-1)
    return (data.float() * factor).transpose(0, 1).reshape(n, -1)


def _check_mxfp8(got, ref):
    """MXFP8 against the reference's MXFP8 (the engine's inverse_rope_mxfp8 of the reference output), dequantized."""
    a, b = _dequant_mxfp8(*got), _dequant_mxfp8(*ref)
    rel = ((a - b).square().mean().sqrt() / b.square().mean().sqrt()).item()
    assert rel < 4e-2, rel


def _same(a, b):
    for x, y in zip(a if isinstance(a, tuple) else (a,), b if isinstance(b, tuple) else (b,)):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def _raw(
    args,
    kw,
    mxfp8,
    dq_bij_min_rows,
    combine_early,
    nosplit=(0, -1),
    idxpf_min_rows=0,
    fastfree_min_rows=0,
):
    operands, result = csa2_sparse_decode_operands(*args, **kw, mxfp8_out=mxfp8)
    native_ops.csa2_sparse_decode_sc(
        *operands, dq_bij_min_rows, combine_early, *nosplit, idxpf_min_rows, fastfree_min_rows
    )
    return result


@pytest.mark.parametrize("cell", csa2_sparse_decode_sc.CELLS, ids=lambda c: c.why[:48])
@torch.inference_mode()
def test_certified_cells(cell, certifying):  # noqa: F811
    certifying(csa2_sparse_decode_sc)
    args, kw, mxfp8 = _build(cell)
    got = csa2_sparse_decode_sc(*args, **kw)
    ref = csa2_sparse_decode_sc.reference(*args, **kw)
    assert got.dtype == torch.bfloat16 and got.shape == args[1].shape
    _check(got, ref)
    if mxfp8 is not None:
        n = got.shape[0]
        data, scales = csa2_sparse_decode_sc(*args, **kw, mxfp8_out=mxfp8)
        _check_mxfp8((data, scales), csa2_sparse_decode_sc.reference(*args, **kw, mxfp8_out=mxfp8))
        # the same schedule as the bf16 call (no no-split band): data and every scale byte, the padding rows of the
        # swizzled scale tiles included, are the engine's inverse_rope_mxfp8 of the bf16 output
        no_band = _raw(args, kw, mxfp8, DQ_BIJ_MIN_ROWS, COMBINE_EARLY, nosplit=(0, -1))
        _same(no_band, inverse_rope_mxfp8(got.reshape(n, -1), mxfp8[0], mxfp8[1], 8))
