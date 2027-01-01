# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference checks for the BF16 Step-5 indexer, sparse GQA and sliding windows."""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.attention.csa import (
    csa_decode_store,
    csa_prefill_store,
    csa_select,
)
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.attention.gated_attention import (  # noqa: E501
    sparse_gqa,
    swa_decode,
    swa_prefill,
    swa_prepare_kv,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Step-5 attention requires Blackwell SM10x",
)
_Certify = Callable[[OpWrapper], None]


def _bf16(gen: torch.Generator, *size: int) -> Tensor:
    return torch.randn(*size, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5


def _check_store(op: OpWrapper, cell: Cell, rows: int, *plan: Tensor | int | None) -> None:
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    k, z = _bf16(gen, 2, rows, 256)
    kz = _bf16(gen, 4, 32, 2, 256)
    summary = _bf16(gen, 5, 4, 256)
    expected_kz = kz.clone()
    expected_summary = summary.clone()
    op.reference(k, z, expected_kz, expected_summary, *plan)
    op(k, z, kz, summary, *plan)
    assert torch.equal(kz, expected_kz)
    # Compression accumulates in FP32 before rounding to BF16. Writes to other
    # regions must leave the stored values untouched.
    torch.testing.assert_close(summary, expected_summary, rtol=0.008, atol=1e-6)


@pytest.mark.parametrize("cell", csa_prefill_store.CELLS)
def test_csa_prefill_store(cell: Cell, certifying: _Certify) -> None:  # noqa: F811
    certifying(csa_prefill_store)
    rows = cell.spec["rows"]
    pos = torch.arange(30, 30 + rows, device="cuda")
    slots = torch.tensor([3, 1], device="cuda")[pos // 32]
    source = torch.arange(24, 32, device="cuda")[None, :]
    if rows == 1:
        _check_store(csa_prefill_store, cell, rows, slots, pos % 32, None, None, None, None)
    else:
        _check_store(
            csa_prefill_store,
            cell,
            rows,
            slots,
            pos % 32,
            torch.full_like(source, 3),
            source,
            torch.tensor([4], device="cuda"),
            torch.tensor([3], device="cuda"),
        )


@pytest.mark.parametrize("cell", csa_decode_store.CELLS)
def test_csa_decode_store(cell: Cell, certifying: _Certify) -> None:  # noqa: F811
    certifying(csa_decode_store)
    gen_p = cell.spec["gen_p"]
    table = torch.tensor([[4, 3], [0, 1]], device="cuda", dtype=torch.int32)
    kz_table = torch.tensor([[1, 0], [3, 2]], device="cuda", dtype=torch.int32)
    req = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(gen_p)
    start = torch.tensor([31 if gen_p == 1 else 30, 9], device="cuda", dtype=torch.int32)
    pos = (start[:, None] + torch.arange(gen_p, device="cuda", dtype=torch.int32)).flatten()
    _check_store(csa_decode_store, cell, 2 * gen_p, table, req, pos, gen_p, 32, 8, kz_table)


@pytest.mark.parametrize("cell", csa_select.CELLS)
def test_csa_select(cell: Cell, certifying: _Certify) -> None:  # noqa: F811
    certifying(csa_select)
    spec = cell.spec
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    rows, groups, columns = spec["rows"], spec["groups"], spec["columns"]
    prefill, compact = spec["prefill"], spec["compact"]
    width = 520 if compact else 4104
    # Small integer products have exact FP32 sums. Every third row forces a
    # tie across the cutoff, so an arbitrary top-k set will fail the check.
    q = torch.randint(-2, 3, (rows, 4 * groups, 256), generator=gen, device="cuda").bfloat16()
    w = torch.randint(-2, 3, (rows, 4 * groups), generator=gen, device="cuda").float()
    w[::3].zero_()
    summary = torch.randint(-2, 3, (130, 4, 256), generator=gen, device="cuda").bfloat16()
    nreq = 1 if prefill else rows // 4
    table = torch.full((nreq, columns // 4), -1, device="cuda", dtype=torch.int32)
    for i in range(nreq):
        table[i, :130] = torch.randperm(130, generator=gen, device="cuda", dtype=torch.int32)
    row = torch.arange(rows, device="cuda", dtype=torch.int32)
    req = torch.zeros_like(row) if prefill else row // 4
    pos = row + (4079 if compact else 4118)
    sel = torch.empty(groups, rows, width, device="cuda", dtype=torch.int32)
    scores = None if prefill else torch.empty(groups * rows, columns, device="cuda")
    args = (q, w, summary, table, req, pos, groups, columns)
    kwargs = dict(
        out_sel=sel,
        deterministic=True,
        scores_buf=scores,
        region_ids=compact,
        gen_p=1 if prefill else 4,
    )
    expected = csa_select.reference(*args, **kwargs)
    actual = csa_select(*args, **kwargs)
    assert torch.equal(actual[..., :8], expected[..., :8])
    if compact:
        assert torch.equal(actual[..., 8:].sort().values, expected[..., 8:].sort().values)
    else:
        assert torch.equal(actual[..., 8:], expected[..., 8:])


def _check_attention(actual: Tensor, expected: Tensor) -> None:
    # The online softmax rounds probabilities to BF16 before the value product.
    # Use absolute error near cancellation and relative error on large activations.
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("cell", sparse_gqa.CELLS)
def test_sparse_gqa(cell: Cell, certifying: _Certify) -> None:  # noqa: F811
    certifying(sparse_gqa)
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    spec = cell.spec
    rows, groups, width = spec["rows"], spec["groups"], spec["width"]
    heads = 16 * groups
    qkv = _bf16(gen, rows, heads + 2 * groups, 256)
    cache = _bf16(gen, 6, 2, groups, 32, width)
    table = torch.tensor([[4, 2, 1, 5, 3, 0]], device="cuda", dtype=torch.int32)
    req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    # Keep a non-contiguous group stride as in the middle of a larger batch.
    compact = spec["compact"]
    sel = torch.full(
        (groups, rows + 2, 520 if compact else 4104), -1, device="cuda", dtype=torch.int32
    )[:, 1:-1]
    sel[..., :3] = torch.arange(96, 99, device="cuda")
    if compact:
        sel[..., 8:10] = torch.tensor([7, 1], device="cuda")
    else:
        for g in range(groups):
            sel[g, :, 8:16] = torch.arange(8, device="cuda") + g * 32
        sel[..., 4096:] = torch.arange(64, 72, device="cuda")
    dst = torch.full((rows + 2, heads * 192), -100, device="cuda", dtype=torch.bfloat16)
    kwargs = dict(
        q=qkv[:, :heads],
        k_cache=cache[:, 0],
        v_cache=cache[:, 1],
        block_table=table,
        selected_tokens=sel,
        request_indices=req,
        gate=_bf16(gen, rows, heads),
        tokens_per_block=32,
        softmax_scale=192**-0.5,
        context=spec["context"],
        region_ids=compact,
        gen_p=4 if rows == 8 else 1,
        wave=rows == 8,
        out=dst[1:-1],
    )
    expected = sparse_gqa.reference(**kwargs)
    actual = sparse_gqa(**kwargs)
    _check_attention(actual, expected)
    assert torch.equal(dst[1:-1], actual)
    assert (dst[[0, -1]] == -100).all()


@pytest.mark.parametrize("cell", swa_prepare_kv.CELLS)
def test_swa_prepare_kv(cell: Cell, certifying: _Certify) -> None:  # noqa: F811
    certifying(swa_prepare_kv)
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    rows, past = cell.spec["rows"], cell.spec["past"]
    cache = _bf16(gen, 18, 2, 1, 32, 256)
    table = torch.randperm(18, generator=gen, device="cuda", dtype=torch.int32)
    table[2] = -1
    cur = _bf16(gen, rows, 2, 256)
    args = (cache[:, 0], cache[:, 1], table, cur[:, :1, :192], cur[:, 1:, :192])
    dest = torch.empty((2, 511 + rows, 1, 192), device="cuda", dtype=torch.bfloat16)
    kwargs = dict(past_len=past, window_size=512, k_out=dest[0], v_out=dest[1])
    expected = swa_prepare_kv.reference(*args, **kwargs)
    actual = swa_prepare_kv(*args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(dest, torch.stack(expected[:2]))


@pytest.mark.parametrize("cell", swa_prefill.CELLS)
def test_swa_prefill(cell: Cell, certifying: _Certify) -> None:  # noqa: F811
    certifying(swa_prefill)
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    rows, past = cell.spec["rows"], cell.spec["past"]
    qkv = _bf16(gen, rows, 18, 256)
    q = qkv[:, :16, :192]
    if past:
        k, v = _bf16(gen, 2, past + rows, 1, 192)
    else:
        k, v = qkv[:, 16:17, :192], qkv[:, 17:, :192]
    out = torch.empty((rows, 16 * 192), device="cuda", dtype=torch.bfloat16)
    kwargs = dict(
        past_len=past, window_size=512, gate=_bf16(gen, rows, 16), sm_scale=192**-0.5, out=out
    )
    expected = swa_prefill.reference(q, k, v, **kwargs)
    actual = swa_prefill(q, k, v, **kwargs)
    _check_attention(actual, expected)
    assert torch.equal(out, actual)


@pytest.mark.parametrize("cell", swa_decode.CELLS)
def test_swa_decode(cell: Cell, certifying: _Certify) -> None:  # noqa: F811
    certifying(swa_decode)
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    rows = cell.spec["rows"]
    qkv = _bf16(gen, rows, 18, 256)
    q = qkv[:, :16, : 192 if rows > 64 else 256]
    cache = _bf16(gen, 20, 2, 1, 32, 256)
    table = torch.stack(
        [torch.randperm(20, generator=gen, device="cuda", dtype=torch.int32) for _ in range(2)]
    )
    table[0, 2] = -1
    row = torch.arange(rows, device="cuda", dtype=torch.int32)
    req = row // 4 % 2
    pos = 542 + row % 4
    args = (q, cache[:, 0], cache[:, 1], table, req, pos)
    out = torch.empty((rows, 16 * 192), device="cuda", dtype=torch.bfloat16) if rows > 64 else None
    kwargs = dict(gate=_bf16(gen, rows, 16), softmax_scale=192**-0.5, window=512, out=out)
    expected = swa_decode.reference(*args, **kwargs)
    actual = swa_decode(*args, **kwargs)
    _check_attention(actual, expected)
    if out is not None:
        assert torch.equal(out, actual)
