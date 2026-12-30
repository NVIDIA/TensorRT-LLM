# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the routed FFN's input side: router logits, routing and the input quantization.

* `dsv4_router_logits`: the router's fp32 logits over the bf16 gate. Both paths multiply the same bf16 operands with
  fp32 accumulation; against the float64 product the error is fp32 summation noise over K = 5120 => rtol 1e-5, atol
  1e-4 (logits are O(1..10)). With `partials`, the routing launch over the K-chunk partials routes as over their sum.
* `dsv4_route_nvfp4_quant`: the fused routing + NVFP4 launch against torch routing and `fp4_quantize`. Each row picks
  the same expert set (random fp32 scores do not tie); the picked experts' weights agree to one bf16 step; the
  quantized bytes and scales match except where the kernel's approximate reciprocal puts a value on the other side of
  a rounding tie (at most 0.2% of the packed bytes). Its staged form (into a MegaMoE bucket, with the replica slot
  lookup and the fused shared expert's MXFP8 rows) and its warmup placement counters.
* The FFN input quantized once for both consumers: `nvfp4_fp8_quantize` is bitwise the routing launch's own NVFP4
  quantization and the engine's FP8 quantizer, and `dsv4_route` is bitwise the routing half of
  `dsv4_route_nvfp4_quant`.
"""

import pytest
import torch
from _megamoe_reference import megamoe_slots, mxfp8_rows  # noqa: E402
from _v41_util import DEV, gen_for

__extra_import_path__ = [
    "../../../..",
    "../..",
]  # the modeling_v2 test helpers, the family test directory
from _validating import certifying, validating  # noqa: E402,F401

from tensorrt_llm._torch.custom_ops.router_logit_partials import MIN_ROWS, SMALL_M_MIN_ROWS
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_route_nvfp4_quant import (  # noqa: E501
    _sum_partials,
    dsv4_route,
    dsv4_route_nvfp4_quant,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.dsv4_router_logits import (  # noqa: E501
    dsv4_router_logits,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_expert_slots import (
    megamoe_slot_table,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.megamoe_workspace import (
    megamoe_topk_idx_buffer,
)
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.moe.nvfp4_fp8_quantize import (  # noqa: E501
    nvfp4_fp8_quantize,
)

_CAP = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
pytestmark = pytest.mark.skipif(_CAP not in ((10, 3), (10, 7)), reason="requires SM103 or SM107")
_SM103 = pytest.mark.skipif(_CAP != (10, 3), reason="requires the SM103 routing or quantization op")


def _logit_inputs(s, gen):
    x = torch.randn(s["m"], s["hidden"], generator=gen, device=DEV).bfloat16()
    w = (torch.randn(s["experts"], s["hidden"], generator=gen, device=DEV) * 0.02).bfloat16()
    return x, w


@pytest.mark.parametrize(
    "cell", dsv4_router_logits.CELLS, ids=[c.why[:44] for c in dsv4_router_logits.CELLS]
)
def test_router_logits_cells(cell, certifying):  # noqa: F811
    # SM107 runs the K-chunk partials from MIN_ROWS rows (the dep target's decode); its other paths are SM103's cells
    first = SMALL_M_MIN_ROWS if _CAP == (10, 3) else MIN_ROWS
    if _CAP == (10, 7) and not (cell.spec.get("partials") and cell.spec["m"] >= first):
        pytest.skip("SM107: the K-chunk partials cells only")
    certifying(dsv4_router_logits)
    x, w = _logit_inputs(cell.spec, gen_for(cell))
    got = dsv4_router_logits(x, w, partials=cell.spec.get("partials", False))
    if cell.spec.get("partials") and cell.spec["m"] >= first:
        assert hasattr(got, "parts") and got.parts.shape[1:] == (
            cell.spec["m"],
            cell.spec["experts"],
        )
        got = got.parts.sum(0)
    assert got.dtype == torch.float32 and got.shape == (cell.spec["m"], cell.spec["experts"])
    torch.testing.assert_close(got, dsv4_router_logits.reference(x, w), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("m", [160, 255])
def test_partials_route_like_their_sum(m):
    """`dsv4_route_nvfp4_quant` over the K-chunk partials picks the experts, weights and quantized rows it picks over
    the same partials summed in order (the kernel's documented summation order); 255 rows read 4 chunks on SM107."""
    gen = torch.Generator(device=DEV).manual_seed(9)
    x, w = _logit_inputs(dict(m=m, hidden=5120, experts=384), gen)
    bias = torch.randn(384, generator=gen, device=DEV) * 0.1
    gs = torch.ones(1, device=DEV)
    parts = dsv4_router_logits(x, w, partials=True)
    assert hasattr(parts, "parts")
    with validating(dsv4_route_nvfp4_quant):
        a = dsv4_route_nvfp4_quant(parts, bias, x, gs, 6, 1.5)
    b = dsv4_route_nvfp4_quant(_sum_partials(parts.parts), bias, x, gs, 6, 1.5)
    assert torch.equal(a[0].sort(-1)[0], b[0].sort(-1)[0])
    torch.testing.assert_close(
        a[1].sort(-1)[0].float(), b[1].sort(-1)[0].float(), rtol=1e-2, atol=1e-3
    )
    assert torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])


def _inputs(s, gen):
    x = (torch.randn(s["n"], s["hidden"], generator=gen, device=DEV) * 2).bfloat16()
    logits = torch.randn(s["n"], s["experts"], generator=gen, device=DEV) * 3
    bias = torch.randn(s["experts"], generator=gen, device=DEV) * 0.5
    g = (448.0 * 6.0 / x.float().abs().max()).reshape(1).to(DEV)
    return logits, bias, x, g, s["top_k"], s["scale"]


@pytest.mark.parametrize(
    "cell", dsv4_route_nvfp4_quant.CELLS, ids=[c.why[:44] for c in dsv4_route_nvfp4_quant.CELLS]
)
def test_route_nvfp4_quant_cells(cell, certifying):  # noqa: F811
    certifying(dsv4_route_nvfp4_quant)
    s = cell.spec
    args = _inputs(s, gen_for(cell))
    ids, w, xq, sf = dsv4_route_nvfp4_quant(*args)
    rids, rw, rxq, rsf = dsv4_route_nvfp4_quant.reference(*args)
    assert (
        ids.dtype == torch.int32
        and w.dtype == torch.bfloat16
        and xq.dtype == torch.uint8
        and sf.dtype == torch.uint8
    )
    assert (
        ids.shape == (s["n"], s["top_k"])
        and xq.shape == (s["n"], s["hidden"] // 2)
        and sf.shape == (s["n"], s["hidden"] // 16)
    )
    order, rorder = ids.long().argsort(-1), rids.long().argsort(-1)
    assert torch.equal(ids.long().gather(1, order), rids.long().gather(1, rorder)), (
        "different experts picked"
    )
    # one bf16 step of each reference weight (a step is at most 2**-7 of the value)
    aligned, raligned = w.float().gather(1, order), rw.float().gather(1, rorder)
    assert ((aligned - raligned).abs() <= 2.0**-7 * raligned.abs()).all(), (
        "a weight differs by more than one bf16 step"
    )
    assert torch.equal(sf, rsf.view_as(sf)) or (sf != rsf.view_as(sf)).float().mean() < 2e-3
    assert (xq != rxq).float().mean() < 2e-3


@pytest.mark.parametrize(
    "rows,max_t,copies", [(17, 64, False), (150, 150, True)], ids=["slots-256", "replicas-150"]
)
def test_staged_into_bucket(rows, max_t, copies):
    """The staged form writes the bucket exactly as the unstaged launch
    plus a slot lookup and the stage-inputs copy would."""
    experts, hidden, top_k = 384, 5120, 6
    spec = dict(n=rows, hidden=hidden, experts=experts, top_k=top_k, scale=1.5)
    gen = gen_for(dsv4_route_nvfp4_quant.CELLS[1])
    logits, bias, x, g, k, scale = _inputs(spec, gen)
    assign = list(range(experts)) + (list(range(32)) if copies else [])
    table = megamoe_slot_table(assign, experts, 0, DEV)
    idx = megamoe_topk_idx_buffer(max_t, top_k, DEV).fill_(7)
    w = torch.full((max_t, top_k), 3.0, dtype=torch.float32, device=DEV)
    act = torch.zeros((max_t, hidden // 2), dtype=torch.uint8, device=DEV)
    asf = torch.zeros((max_t, hidden // 16), dtype=torch.uint8, device=DEV)
    x8 = torch.zeros((max_t, hidden), dtype=torch.float8_e4m3fn, device=DEV)
    x8sf = torch.zeros(
        ((max_t + 127) // 128 * 128 * (hidden // 32) + 511) // 512 * 512,
        dtype=torch.uint8,
        device=DEV,
    )
    ids, _, xq, sf = dsv4_route_nvfp4_quant(
        logits, bias, x, g, k, scale, torch.float32,
        staged=(idx, w, act, asf), slot_of_expert=table, replicas=copies,
        mxfp8=(x8, x8sf) if _CAP == (10, 3) else None,
    )  # fmt: skip
    uids, uw, uxq, usf = dsv4_route_nvfp4_quant(logits, bias, x, g, k, scale, torch.float32)
    assert torch.equal(ids, uids) and torch.equal(act[:rows], uxq) and torch.equal(asf[:rows], usf)
    assert torch.equal(w[:rows], uw) and (idx[rows:] == -1).all() and (w[rows:] == 0).all()
    live = idx[:rows]
    owner = torch.tensor(assign, dtype=torch.int64, device=DEV)
    assert (owner[live] == uids.long()).all(), "a pick must land on a slot holding its expert"
    # and on the copy the table names for the row (copy h(row) % copies), not, e.g., always the first one
    dtype = torch.int32 if _CAP == (10, 7) else torch.int64
    torch.testing.assert_close(live, megamoe_slots(table, uids, experts).to(dtype), rtol=0, atol=0)
    if copies:
        replicated = uids.long() < 32
        spread = [live[replicated & (uids.long() == e)].unique().numel() for e in range(32)]
        assert max(spread) == 2, "a replicated expert's picks should reach both of its copies"
    if _CAP == (10, 7):
        return  # SM107 runs a separate shared expert.
    # the MXFP8 rows of the fused shared expert: the live rows' E4M3 bytes and UE8M0 scales, bit for bit
    want_q, want_e = mxfp8_rows(x)
    assert torch.equal(x8[:rows].view(torch.uint8), want_q.view(torch.uint8))
    pad = (max_t + 127) // 128 * 128

    def unblock(flat):  # [pad128(max_t), H/32] per-row scale bytes from the 128x4 atom layout
        cols = hidden // 32
        atoms = flat[: pad * cols].view(pad // 128, cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
        return atoms.reshape(pad, cols)

    assert torch.equal(unblock(x8sf)[:rows], want_e)


def test_counters_add_the_counted_rows_picks():
    """`counters` (the engine's warmup placement `RouteCounters`): the launch adds the picks of the rows below the
    live-row bound whose mask byte is set and whose logits are not all
    zero, while the flag is set; the routing itself is unchanged. On the staged form with replicas, as the dep targets
    run it."""
    experts, hidden, top_k, rows, max_t = 384, 5120, 6, 150, 150
    spec = dict(n=rows, hidden=hidden, experts=experts, top_k=top_k, scale=1.5)
    logits, bias, x, g, k, scale = _inputs(spec, gen_for(dsv4_route_nvfp4_quant.CELLS[1]))
    logits[4] = (
        0.0  # an all-zero row (an attention-DP dummy) never counts: forward row 14, below the bound, mask set
    )
    hist = torch.zeros(experts, dtype=torch.int32, device=DEV)
    flag = torch.ones(1, dtype=torch.int32, device=DEV)
    bound = torch.full((1,), 120, dtype=torch.int32, device=DEV)
    mask = (torch.arange(4096, device=DEV) % 3 != 0).to(torch.int8)
    assign = list(range(experts)) + list(range(32))
    extra = dict(
        staged=(
            megamoe_topk_idx_buffer(max_t, top_k, DEV),
            torch.empty((max_t, top_k), dtype=torch.float32, device=DEV),
            torch.empty((max_t, hidden // 2), dtype=torch.uint8, device=DEV),
            torch.empty((max_t, hidden // 16), dtype=torch.uint8, device=DEV),
        ),
        slot_of_expert=megamoe_slot_table(assign, experts, 0, DEV),
        replicas=True,
    )
    counters = (hist, flag, bound, mask, 10)  # this launch's rows are rows 10.. of the forward
    dsv4_route_nvfp4_quant.is_valid(
        logits, bias, x, g, k, scale, torch.float32, counters=counters, **extra
    )
    ids, w, _, _ = dsv4_route_nvfp4_quant(
        logits, bias, x, g, k, scale, torch.float32, counters=counters, **extra
    )
    uids, uw, _, _ = dsv4_route_nvfp4_quant(logits, bias, x, g, k, scale, torch.float32)
    assert torch.equal(ids, uids) and torch.equal(w, uw)
    r = torch.arange(rows, device=DEV)
    live = (r < 120 - 10) & (mask[r + 10] != 0) & (logits.abs().amax(-1) > 0)
    want = torch.bincount(ids[live].long().reshape(-1), minlength=experts).to(torch.int32)
    assert torch.equal(hist, want)
    flag.zero_()  # frozen: nothing more counts
    dsv4_route_nvfp4_quant(logits, bias, x, g, k, scale, torch.float32, counters=counters, **extra)
    assert torch.equal(hist, want)


@pytest.mark.parametrize(
    "cell", nvfp4_fp8_quantize.CELLS, ids=[c.why[:44] for c in nvfp4_fp8_quantize.CELLS]
)
@_SM103
def test_quantize_cells(cell, certifying):  # noqa: F811
    certifying(nvfp4_fp8_quantize)
    s = cell.spec
    gen = gen_for(cell)
    x = (torch.randn(s["n"], s["hidden"], generator=gen, device=DEV) * 3).bfloat16()
    g = torch.tensor([448.0 * 6.0 / x.float().abs().max().item()], device=DEV)
    fp4, sf, fp8, fp8_sf = nvfp4_fp8_quantize(x, g)
    r4, rsf, r8, r8sf = nvfp4_fp8_quantize.reference(x, g)
    # the FP8 half is bitwise the engine's quantizer; the NVFP4 half differs from the torch reference in < 0.2% of bytes
    # (its fp32 scale arithmetic; measured 0.075% at 32300 rows)
    assert torch.equal(fp8.view(torch.uint8), r8.view(torch.uint8)) and torch.equal(fp8_sf, r8sf)
    assert (fp4.view(torch.uint8) != r4.view(torch.uint8)).float().mean().item() < 2e-3
    assert (sf.view(torch.uint8) != rsf.view(torch.uint8)).float().mean().item() < 2e-3
    # and bitwise what the routing launch's own NVFP4 quantization (the path it replaces) writes
    logits = torch.randn(s["n"], 384, generator=gen, device=DEV)
    bias = torch.randn(384, generator=gen, device=DEV) * 0.1
    _, _, q4, qsf = dsv4_route_nvfp4_quant(logits, bias, x, g, 6, 1.5)
    assert torch.equal(fp4.view(torch.uint8), q4.view(torch.uint8).view(fp4.shape))
    assert torch.equal(sf.view(torch.uint8), qsf.view(torch.uint8).view(sf.shape))


@pytest.mark.parametrize("wdt", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("cell", dsv4_route.CELLS, ids=[c.why[:44] for c in dsv4_route.CELLS])
@_SM103
def test_route_cells(cell, wdt, certifying):  # noqa: F811
    certifying(dsv4_route)
    s = cell.spec
    gen = gen_for(cell)
    logits = torch.randn(s["n"], s["experts"], generator=gen, device=DEV)
    bias = torch.randn(s["experts"], generator=gen, device=DEV) * 0.1
    x = torch.randn(s["n"], s["hidden"], generator=gen, device=DEV).bfloat16()
    g = torch.ones(1, device=DEV)
    ids, w = dsv4_route(logits, bias, s["top_k"], s["scale"], s["hidden"], wdt)
    fids, fw, _, _ = dsv4_route_nvfp4_quant(logits, bias, x, g, s["top_k"], s["scale"], wdt)
    assert w.dtype == wdt and torch.equal(ids, fids) and torch.equal(w, fw)
    rids, rw = dsv4_route.reference(logits, bias, s["top_k"], s["scale"], s["hidden"], wdt)
    assert torch.equal(ids.sort(-1).values, rids.sort(-1).values)
    order, rorder = ids.long().argsort(-1), rids.long().argsort(-1)
    # fp32: the weights the CuTe-DSL experts take (stock's routing_scales_dtype), within fp32 rounding of the reference
    tol = 1e-6 if wdt == torch.float32 else 8e-3
    torch.testing.assert_close(
        w.gather(1, order).float(), rw.gather(1, rorder).float(), rtol=tol, atol=tol
    )
