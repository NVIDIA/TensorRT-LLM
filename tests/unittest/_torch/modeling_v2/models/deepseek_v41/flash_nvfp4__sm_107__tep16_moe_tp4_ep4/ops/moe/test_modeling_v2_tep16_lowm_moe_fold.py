# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep16 routing fold against the unfolded chain (router logits -> route tables -> CuTe pair) on the op's cells, EP
over 2 and 4, the Lamport FC2 form included; and the router keys against their reference."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # _v41_util
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "moe"))  # _fp4_moe_test_utils
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))  # _validating
from _v41_util import DEV  # noqa: E402
from _validating import validating  # noqa: E402

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_107__tep16_moe_tp4_ep4.ops.moe.lowm_moe_tables import (  # noqa: E402,E501
    dsv4_router_keys,
    lowm_fold_rows,
    lowm_lamport_buffer,
    nvfp4_lowm_moe_folded,
    nvfp4_lowm_moe_tables,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_route_tables import (  # noqa: E402
    _tables,
    dsv4_route_tables,
    routing_table_max_ctas,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="sm_107 (VR200)",
)
H, TOPK, EXPERTS, INTER, RSF = 5120, 6, 384, 576, 2.5


@pytest.fixture(scope="module")
def layer():
    from _fp4_moe_test_utils import _build

    args, _ = _build(EXPERTS, H, INTER, seed=31)
    g = torch.Generator(device=DEV).manual_seed(9)
    s2 = args["gemm2_weights_scale"]
    s2 = torch.randint(0x00, 0x7F, s2.shape, generator=g, device=DEV, dtype=torch.uint8).view(
        s2.dtype
    )
    gate = (torch.randn(EXPERTS, H, generator=g, device=DEV) * 0.03).bfloat16()
    bias = torch.randn(EXPERTS, generator=g, device=DEV) * 0.5
    o1 = torch.full((EXPERTS,), 3e-4, device=DEV)
    o1g = torch.full((EXPERTS,), 1e-2, device=DEV)
    o2 = torch.rand(EXPERTS, generator=g, device=DEV) * 1e-3 + 1e-4
    clamp = torch.full((EXPERTS,), 3.0e4, device=DEV)
    w = (
        args["gemm1_weights"],
        args["gemm1_weights_scale"],
        clamp,
        args["gemm2_weights"],
        s2,
        o1,
        o1g,
        o2,
    )
    return w, gate, bias


def _x(n, seed, dup=False):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(n, H, generator=g, device=DEV)
    if dup:
        x = x[:1].expand(n, H).contiguous()
    x = x.bfloat16()
    gs = (448.0 * 6.0 / x.float().abs().max().clamp(min=1e-3)).reshape(1)
    xq, xsf = torch.ops.trtllm.fp4_quantize(x, gs, 16, False, False)
    return x, xq, xsf.reshape(-1).view(torch.float8_e4m3fn)


def _unfolded(layer, x, xq, xsf, rank, size):
    w, gate, bias = layer
    n = x.shape[0]
    logits, _, _ = dsv4_router_keys(
        x, gate, bias, torch.zeros(2, dtype=torch.int32, device=DEV)[1:]
    )
    ids, wts, tables = dsv4_route_tables(logits, bias, TOPK, RSF, H, 0, EXPERTS, [8], (rank, size))
    out = nvfp4_lowm_moe_tables(
        xq, xsf, *w, TOPK, tables, routing_table_max_ctas(n, TOPK, EXPERTS, (rank, size))
    )
    return logits, ids, wts, tables, out


def _folded(layer, x, xq, xsf, rank, size, flag, poison=False, lamport_out=None, reserve=0):
    w, gate, bias = layer
    n = x.shape[0]
    ids = torch.empty((n, TOPK), dtype=torch.int32, device=DEV)
    wts = torch.empty((n, TOPK), dtype=torch.bfloat16, device=DEV)
    tables = _tables(n, TOPK, EXPERTS, EXPERTS, [8], DEV)
    if poison:
        tables.fill_(0x7FC00000)
        ids.fill_(-77)
        wts.view(torch.int16).fill_(0x7FC0)
    logits, scores, keys = dsv4_router_keys(x, gate, bias, flag[1:])
    out = nvfp4_lowm_moe_folded(
        xq, xsf, *w, TOPK, tables, routing_table_max_ctas(n, TOPK, EXPERTS, (rank, size)), scores, keys, rank,
        size, RSF, ids, wts, flag, lamport_out, reserve,
    )  # fmt: skip
    return logits, ids, wts, tables, out


def _rows(n, tables, out):
    perm = tables[0, 0, : n * TOPK].tolist()
    rows = out[0].view(torch.int16)
    return [None if p < 0 else rows[p].clone() for p in perm]


def _same_rows(a, b):
    return all(
        (x is None) == (y is None) and (x is None or torch.equal(x, y)) for x, y in zip(a, b)
    )


def _check(stock, fold, n):
    ls, ids_s, w_s, t_s, o_s = stock
    lf, ids_f, w_f, t_f, o_f = fold
    assert torch.equal(lf.view(torch.int32), ls.view(torch.int32))
    assert torch.equal(ids_f, ids_s)
    assert torch.equal(w_f.view(torch.int16), w_s.view(torch.int16))
    nct = int(t_s[0, 4, 0])
    assert int(t_f[0, 4, 0]) == nct and int(t_f[0, 4, 1]) == int(t_s[0, 4, 1])
    assert torch.equal(t_f[0, 2, :nct], t_s[0, 2, :nct]) and torch.equal(
        t_f[0, 3, :nct], t_s[0, 3, :nct]
    )
    assert _same_rows(_rows(n, t_f, o_f), _rows(n, t_s, o_s))


@pytest.mark.parametrize(
    "cell", nvfp4_lowm_moe_folded.CELLS, ids=[c.why[:40] for c in nvfp4_lowm_moe_folded.CELLS]
)
@pytest.mark.parametrize("dup", [False, True])
def test_fold_is_the_unfolded_chain(layer, cell, dup):
    """Each cell's fold against the unfolded chain; a Lamport cell's rows go into the Lamport FC2 buffer and leave
    every word no pick names at its fill."""
    spec = cell.spec
    n, size, rank = spec["n"], spec["size"], spec["rank"]
    lamport = spec.get("lamport", False)
    sms = torch.cuda.get_device_properties(DEV).multi_processor_count
    if n > lowm_fold_rows(sms, TOPK, EXPERTS, INTER, size):
        pytest.skip(f"{n} rows over {size} ranks exceed the fold's grid")
    x, xq, xsf = _x(n, 500 + 10 * n + rank + 100 * size, dup)
    stock = _unfolded(layer, x, xq, xsf, rank, size)
    flag = torch.zeros(2, dtype=torch.int32, device=DEV)
    for _ in range(2):  # the second call checks the generations
        buf = lowm_lamport_buffer(TOPK, EXPERTS, H, DEV) if lamport else None
        if lamport:
            buf.view(torch.int16).fill_(-1)
        fold = _folded(layer, x, xq, xsf, rank, size, flag, poison=True, lamport_out=buf,
                       reserve=spec.get("reserve", 0))  # fmt: skip
        torch.cuda.synchronize()
        _check(stock, fold, n)
        if lamport:
            assert fold[4][0].data_ptr() == buf.data_ptr()
            perm = fold[3][0, 0, : n * TOPK]
            named = torch.zeros(buf.shape[0], dtype=torch.bool, device=DEV)
            named[perm[perm >= 0].long()] = True
            assert bool((buf.view(torch.int16)[~named] == -1).all()), (
                "a word no pick names was written"
            )
    assert int(flag[0]) == int(flag[1]) == 2


@pytest.mark.parametrize(
    "cell", dsv4_router_keys.CELLS, ids=[c.why[:30] for c in dsv4_router_keys.CELLS]
)
def test_router_keys_cells(cell, layer):
    _, gate, bias = layer
    x, _, _ = _x(cell.spec["n"], 40 + cell.spec["n"])
    gen = torch.zeros(1, dtype=torch.int32, device=DEV)
    with validating(dsv4_router_keys):
        logits, scores, keys = dsv4_router_keys(x, gate, bias, gen)
    rl, _, _ = dsv4_router_keys.reference(x, gate, bias, gen)
    assert int(gen[0]) == 1
    torch.testing.assert_close(logits, rl, rtol=1e-5, atol=1e-5)
    # the score of these logits (float64 route score) and the keys of these scores, exactly
    ld = logits.double()
    own = torch.where(ld > 20.0, ld, torch.nn.functional.softplus(ld)).sqrt().float()
    torch.testing.assert_close(scores, own, rtol=2e-6, atol=1e-6)
    bits = (scores + bias).view(torch.int32)
    assert torch.equal(keys, torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits))
