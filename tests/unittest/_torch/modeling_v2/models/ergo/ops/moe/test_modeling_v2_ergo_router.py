# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the ergo_router and ergo_router_logits entries."""

import zlib
from collections.abc import Callable
from functools import cache

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.ergo.kernels.router_projection import (
    RouterProjectionPlan,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_router import (
    DOT_ROWS,
    ergo_prefill_router,
    ergo_verify_logits,
)
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_router import ergo_router as op
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.moe.ergo_router import (
    ergo_router_logits as logits_op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "ergo_router requires a CUDA device"
pytestmark = pytest.mark.skipif(
    torch.cuda.get_device_capability() != (10, 3),
    reason="certified on sm_103",
)

# The ModelCore's bound: the largest step `ergo_router_logits` computes as dot products.

# `ergo_router_logits`' dot products against fp64, in fp32 ulp of a token's largest logit. A
# logit is a sum of 8192 products of bf16 values, each exact in fp32, accumulated in fp32. The
# kernel measures 1.1 ulp at most on GB300 over its cells; the gates leave an order of
# magnitude for another order of summation. A missing or misplaced router row moves a logit
# by its whole value.
LOGITS_ELEMENT_ULP = 32.0
LOGITS_RMS_ULP = 8.0

# The entry's GEMM, `gemm/cublas_mm` at an fp32 output: another fp32 accumulation of the same
# products, in cuBLAS's order. It is the looser of the two against fp64 and grows with the row
# count. Measured per element and RMS: 20.4 and 14.0 ulp at 16 rows, and at 16384 rows 134.7
# and 76.4 on GB300, 141.9 and 76.5 on B300. `cublas_mm`'s note measures
# 121 to 133 ulp per element at its own router calls. At 15 rows the two kernels are 17.1 ulp
# per element apart. The gates leave three times the largest measurement for another cuBLAS
# kernel choice.
GEMM_ELEMENT_ULP = 512.0
GEMM_RMS_ULP = 256.0

# The model's routed_scaling_factor, 2 * sqrt(2), as the entry's cells carry it.
SCALE = 2.8284271247461903

# The weights are a sigmoid, a sum of top_k of them and one division, in fp32 against fp64:
# a few fp32 ulp (1.2e-7 relative). The op is plain torch; on a CPU the worst weight over 20
# seeds of each cell is 2.7e-7 relative. 4e-6 is about 32 ulp. Weights taken from the biased
# scores, the mistake this band is here to catch, are off by tens of percent.
WEIGHT_RTOL = 4e-6

# Two biased scores closer than this can order differently in fp32 and fp64. A score is a
# sigmoid plus a bias, at most about 2: each of the two fp32 operations rounds by at most
# 1.2e-7, and 1e-6 leaves a factor of four.
TIE = 1e-6


def _seed(text: str) -> int:
    return zlib.crc32(text.encode()) % 2**31


def _inputs(tokens: int, experts: int, seed: int):
    """fp32 logits `[T, E]` a few units wide and a small fp32 bias `[E]`."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = 2.0 * torch.randn(tokens, experts, generator=g, device="cuda")
    bias = 0.05 * torch.randn(experts, generator=g, device="cuda")
    return logits, bias


def _copy_table(slot_of: torch.Tensor, ranks: int = 32, copies: int = 4) -> torch.Tensor:
    """The copy table `[E, 1 + copies]` of a DEP32 launch with one replica slot per rank: each
    expert's primary at its slot of `slot_of`, and every rank's replica slot a copy of one of
    twelve hot experts."""
    experts = slot_of.shape[0]
    per_rank = experts // ranks
    table = torch.zeros(experts, 1 + copies, dtype=torch.int32)
    owner = slot_of.long().cpu()
    table[:, 0] = 1
    table[:, 1] = (owner // per_rank * (per_rank + 1) + owner % per_rank).int()
    hot = torch.arange(0, experts, experts // 12)[:12]
    for rank in range(ranks):
        e = int(hot[rank % len(hot)])
        held = int(table[e, 0])
        table[e, 1 + held] = rank * (per_rank + 1) + per_rank
        table[e, 0] = held + 1
    return table.to(slot_of.device)


def _place(ids: torch.Tensor, table: torch.Tensor, holder: int) -> torch.Tensor:
    """The slots `ergo_router` writes for expert ids `ids` under the slot or copy table."""
    table = table.long()
    if table.dim() == 1:
        return table[ids.long()].int()
    row = torch.arange(ids.shape[0], device=ids.device)[:, None]
    ids = ids.long()
    return table[ids, 1 + (row + holder) % table[ids, 0]].int()


def _expert_of(table: torch.Tensor) -> torch.Tensor:
    """The expert each slot of the slot or copy table holds."""
    if table.dim() == 1:
        return table.argsort()
    out = torch.full((int(table[:, 1:].max()) + 1,), -1, dtype=torch.long, device=table.device)
    for e, row in enumerate(table.tolist()):
        for slot in row[1 : 1 + row[0]]:
            out[slot] = e
    return out


def _unbiased_weights(logits: torch.Tensor, ids: torch.Tensor, scale: float) -> torch.Tensor:
    """The weights of the chosen experts from the unbiased scores, in fp64."""
    scores = torch.sigmoid(logits.double()).gather(1, ids.long())
    return scores / scores.sum(-1, keepdim=True) * scale


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    spec = cell.spec
    tokens, experts, top_k, scale = spec["tokens"], spec["experts"], spec["top_k"], spec["scale"]
    logits, bias = _inputs(tokens, experts, _seed(cell.why))
    padding = routes = None
    if spec.get("padding"):
        # The last requests carry the padding slot; the real ones keep their own.
        requests, dummy = tokens // 9, 64
        slots = torch.arange(requests, dtype=torch.int64, device="cuda")
        slots[requests - spec["padding"] :] = dummy
        padding = (slots, dummy)
    if spec.get("routes"):
        # The native exchange's int64 ID and FP32 weight slots.
        routes = (
            torch.empty(tokens, top_k, dtype=torch.int64, device="cuda"),
            torch.empty(tokens, top_k, dtype=torch.float32, device="cuda"),
        )
    placement = counts = None
    holder = spec.get("holder", 0)
    if spec.get("placement"):
        # A permutation of the experts over the slots, and counts of earlier steps.
        g = torch.Generator(device="cuda").manual_seed(_seed(cell.why) + 1)
        slot_of = torch.randperm(experts, generator=g, device="cuda").int()
        if spec.get("copies"):
            slot_of = _copy_table(slot_of)
        if spec.get("count"):
            counts = torch.randint(0, 1000, (experts,), generator=g, device="cuda").int()
        placement = (slot_of, counts)
    before = None if counts is None else counts.clone()
    kwargs = dict(routes=routes, padding=padding, placement=placement, holder=holder)
    ids, weights = op(logits, bias, top_k, scale, **kwargs)
    ref_ids, ref_weights = op.reference(logits, bias, top_k, scale, **kwargs)

    assert ids.shape == (tokens, top_k)
    assert ids.dtype == (torch.int32 if routes is None else torch.int64)
    assert weights.shape == (tokens, top_k) and weights.dtype == torch.float32
    real = tokens - 9 * spec.get("padding", 0)
    if placement is not None and counts is not None:
        # fp32 and fp64 can route a near tie apart, so compare with the kernel's own routes.
        experts_of = _expert_of(placement[0])[ids[:real].long()].flatten()
        assert torch.equal(counts - before, torch.bincount(experts_of, minlength=experts).int())
    if padding is not None:
        assert torch.equal(ids[real:], ref_ids[real:]) and (ids[real:] == -1).all()
        assert (weights[real:] == 0).all() and torch.equal(weights[real:], ref_weights[real:])
        # Real rows route as without padding.
        plain_ids, plain_weights = op(logits[:real], bias, top_k, scale)
        if placement is not None:
            plain_ids = _place(plain_ids, placement[0], holder)
        assert torch.equal(ids[:real].int(), plain_ids)
        assert torch.equal(weights[:real], plain_weights)
        logits, ids, weights = logits[:real], ids[:real], weights[:real]
        ref_ids, ref_weights = ref_ids[:real], ref_weights[:real]
    # The selection is a set; order the two by expert id before comparing.
    order, ref_order = ids.long().sort(-1), ref_ids.long().sort(-1)
    assert (order.values[:, 1:] != order.values[:, :-1]).all(), "an expert was chosen twice"
    slots = experts if placement is None else _expert_of(placement[0]).shape[0]
    assert order.values.min() >= 0 and order.values.max() < slots

    # fp32 and fp64 may choose differently only where the last expert in and the first one
    # out are within an fp32 rounding of each other. Everywhere else the choice is the same.
    biased = torch.sigmoid(logits.double()) + bias.double()
    top = biased.topk(top_k + 1, dim=-1).values
    decided = (top[:, top_k - 1] - top[:, top_k]) > TIE
    assert decided.float().mean().item() >= 0.99, "nearly every token has a clear choice"
    assert torch.equal(order.values[decided], ref_order.values[decided])
    torch.testing.assert_close(
        weights.gather(1, order.indices)[decided],
        ref_weights.gather(1, ref_order.indices)[decided],
        rtol=WEIGHT_RTOL,
        atol=0.0,
    )
    torch.testing.assert_close(
        weights.sum(-1), torch.full_like(weights[:, 0], scale), rtol=WEIGHT_RTOL, atol=0.0
    )


def test_bias_moves_the_choice_and_not_the_weights() -> None:
    """A bias changes which experts are chosen; the weights still come from the plain scores."""
    tokens, experts, top_k = 64, 256, 8
    logits, _ = _inputs(tokens, experts, 11)
    no_bias = torch.zeros(experts, device="cuda")
    plain_ids, _ = op(logits, no_bias, top_k, SCALE)

    # Three experts favoured far beyond any score difference: a score is below 1.
    favoured = torch.tensor([5, 77, 200], device="cuda")
    bias = no_bias.clone()
    bias[favoured] = 10.0
    ids, weights = op(logits, bias, top_k, SCALE)

    chosen = ids.long()
    assert (chosen.unsqueeze(-1) == favoured).any(1).all(), "every token takes the favoured three"
    assert not torch.equal(chosen.sort(-1).values, plain_ids.long().sort(-1).values)

    torch.testing.assert_close(
        weights,
        _unbiased_weights(logits, ids, SCALE).float(),
        rtol=WEIGHT_RTOL,
        atol=0.0,
    )
    # Weights taken from the biased scores would give the favoured three almost everything.
    biased = (torch.sigmoid(logits.double()) + bias.double()).gather(1, chosen)
    rival = (biased / biased.sum(-1, keepdim=True) * SCALE).float()
    assert (weights - rival).abs().max().item() > 0.1


def test_weights_sum_to_a_scaling_factor_other_than_the_models() -> None:
    """The cells carry the checkpoint's factor; a kernel that had it built in would pass them."""
    scale = 8.0
    logits, bias = _inputs(129, 256, 13)
    ids, weights = op(logits, bias, 8, scale)
    assert (weights > 0).all()
    torch.testing.assert_close(
        weights.sum(-1), torch.full_like(weights[:, 0], scale), rtol=WEIGHT_RTOL, atol=0.0
    )
    torch.testing.assert_close(
        weights, _unbiased_weights(logits, ids, scale).float(), rtol=WEIGHT_RTOL, atol=0.0
    )


@pytest.mark.parametrize(
    "case", ["bf16_logits", "bf16_bias", "strided_bias", "top_k_past_the_experts"]
)
def test_guard(case) -> None:
    logits, bias = _inputs(4, 16, 3)
    top_k, match = 4, None
    if case == "bf16_logits":
        logits, match = logits.to(torch.bfloat16), "fp32"
    elif case == "bf16_bias":
        bias = bias.to(torch.bfloat16)
    elif case == "strided_bias":
        # The same 16 values as every other element of a 32-element buffer.
        bias, match = bias.repeat_interleave(2)[::2], "adjacent"
    else:
        top_k = 17
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(logits, bias, top_k, SCALE)


def test_ids_come_in_descending_order_and_a_tie_goes_to_the_lower_id() -> None:
    """The order of a token's picks is part of the contract: the expert kernel and every rank
    read the same `[T, top_k]` layout. Exactly equal biased scores are ordered by expert id."""
    experts, top_k = 256, 8
    logits = torch.full((4, experts), -20.0, device="cuda")
    bias = torch.zeros(experts, device="cuda")
    # Token 0: distinct scores, highest at id 200 down to id 193.
    logits[0, 193:201] = torch.arange(1.0, 9.0, device="cuda")
    # Token 1: sixteen experts with the same logit; the eight lowest ids win, in id order.
    logits[1, 40:72:2] = 3.0
    # Token 2: every logit equal, so ids 0..7.
    logits[2] = 0.5
    # All sigmoid scores underflow, but the weights must still follow the relative log scores.
    logits[3] = -1000.0 - torch.arange(experts, device="cuda")
    ids, weights = op(logits, bias, top_k, SCALE)
    assert ids[0].tolist() == [200, 199, 198, 197, 196, 195, 194, 193]
    assert ids[1].tolist() == list(range(40, 56, 2))
    assert ids[2].tolist() == list(range(8))
    # The reference orders its picks and breaks its ties the same way.
    ref_ids, ref_weights = op.reference(logits, bias, top_k, SCALE)
    assert ref_ids.tolist() == ids.tolist()
    torch.testing.assert_close(weights[3], ref_weights[3], rtol=WEIGHT_RTOL, atol=0.0)
    assert (weights[0, :-1] > weights[0, 1:]).all(), "weights follow the order of the picks"
    torch.testing.assert_close(weights[2], torch.full((top_k,), SCALE / top_k, device="cuda"))


def _logits_inputs(tokens: int, experts: int, hidden: int, seed: int):
    """bf16 `x` `[T, H]` and router rows `[E, H]` at a scale that gives logits a few units wide."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g, device="cuda").to(torch.bfloat16)
    rows = (0.03 * torch.randn(experts, hidden, generator=g, device="cuda")).to(torch.bfloat16)
    return x, rows.contiguous()


@pytest.fixture(scope="module")
def verify_plans() -> Callable[[bool], RouterProjectionPlan]:
    device = torch.device("cuda", torch.cuda.current_device())

    @cache
    def plan(pdl: bool) -> RouterProjectionPlan:
        return RouterProjectionPlan(device, pdl)

    return plan


@pytest.mark.parametrize(
    "entry,cell",
    [
        pytest.param(entry, cell, id=cell.why[:48])
        for entry in (logits_op, ergo_verify_logits)
        for cell in entry.CELLS
    ],
)
def test_router_logits_certified_cells(
    entry: OpWrapper,
    cell: Cell,
    verify_plans: Callable[[bool], RouterProjectionPlan],
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(entry)
    spec = cell.spec
    tokens, experts = spec["tokens"], spec.get("experts", 256)
    x, rows = _logits_inputs(tokens, experts, spec.get("hidden", 8192), _seed(cell.why))
    prefix = (verify_plans(spec["pdl"]),) if entry is ergo_verify_logits else ()
    out = entry(*prefix, x, rows, DOT_ROWS)
    ref = entry.reference(*prefix, x, rows, DOT_ROWS)
    assert out.shape == (tokens, experts) and out.dtype == torch.float32
    scale = ref.abs().amax(dim=1, keepdim=True)
    rms = ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    print(
        f"\n  router logits: largest difference "
        f"{((out - ref).abs() / scale).max().item() / 2.0**-23:.1f} ulp, RMS {rms / 2.0**-23:.1f} ulp"
    )
    # The band of the kernel the step runs: dot products up to DOT_ROWS, the GEMM past it.
    if tokens <= DOT_ROWS:
        assert_within_ulp(out, ref, element_ulp=LOGITS_ELEMENT_ULP, rms_ulp=LOGITS_RMS_ULP)
    else:
        assert_within_ulp(out, ref, element_ulp=GEMM_ELEMENT_ULP, rms_ulp=GEMM_RMS_ULP)


@pytest.mark.parametrize("cell", ergo_prefill_router.CELLS, ids=lambda c: c.why)
def test_prefill_router(
    cell: Cell,
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(ergo_prefill_router)
    tokens = cell.spec["tokens"]
    g = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    # Exact products keep the top-k ties independent of the GEMM's reduction order.
    x = torch.zeros(tokens, 8192, device="cuda", dtype=torch.bfloat16)
    x[:, 0] = torch.arange(tokens, device="cuda") % 4
    x[0, 1] = 1
    router = torch.zeros(256, 8192, device="cuda", dtype=torch.bfloat16)
    router[:, 0] = (torch.arange(256, device="cuda") % 32) / 16
    router[:, 1] = -128
    bias = torch.zeros(256, device="cuda")
    bias[7] = 0.75
    up = torch.randn(tokens, 512, device="cuda", dtype=torch.bfloat16, generator=g)
    args = x, router, bias, SCALE, up
    expected = ergo_prefill_router.reference(*args, enable_pdl=cell.spec["pdl"])
    ids, weights, activated = ergo_prefill_router(*args, enable_pdl=cell.spec["pdl"])
    assert torch.equal(ids, expected[0])
    torch.testing.assert_close(weights, expected[1], atol=0, rtol=WEIGHT_RTOL)
    assert activated is up
    assert torch.equal(activated, expected[2])


def test_router_logits_kernels_route_alike() -> None:
    """The entry's two kernels choose the same experts for the same rows: the dot products of a
    decode step, and the GEMM of a larger one (reached here with a bound of zero rows)."""
    x, rows = _logits_inputs(15, 256, 8192, 31)
    bias = 0.05 * torch.randn(
        256, generator=torch.Generator(device="cuda").manual_seed(32), device="cuda"
    )
    ours = logits_op(x, rows, DOT_ROWS)
    gemm = logits_op(x, rows, 0)
    scale = gemm.abs().amax(dim=1, keepdim=True)
    print(
        f"\n  router logits, dot products against the GEMM: largest difference "
        f"{((ours - gemm).abs() / scale).max().item() / 2.0**-23:.1f} ulp"
    )
    assert_within_ulp(ours, gemm, element_ulp=GEMM_ELEMENT_ULP, rms_ulp=GEMM_RMS_ULP)
    biased = torch.sigmoid(gemm.double()) + bias.double()
    top = biased.topk(9, dim=-1).values
    decided = (top[:, 7] - top[:, 8]) > TIE * 100
    assert decided.any()
    ids_ours, _ = op(ours, bias, 8, SCALE)
    ids_gemm, _ = op(gemm, bias, 8, SCALE)
    assert torch.equal(ids_ours.sort(-1).values[decided], ids_gemm.sort(-1).values[decided])


@pytest.mark.parametrize("case", ["column_major_weight", "fp32_weight", "odd_experts"])
def test_router_logits_guard(case) -> None:
    x, rows = _logits_inputs(3, 16, 64, 5)
    logits_op.is_valid(x, rows, DOT_ROWS)
    match = None
    if case == "column_major_weight":
        # The entry reads the stored rows, not their `.t()` view.
        rows, match = torch.randn(64, 16, device="cuda").to(torch.bfloat16).t(), "contiguous"
    elif case == "fp32_weight":
        rows, match = rows.float(), "activation dtype"
    else:
        rows = rows[:15].contiguous()
    with pytest.raises(AssertionError, match=match):
        logits_op.is_valid(x, rows, DOT_ROWS)


def test_guard_refuses_more_than_256_experts() -> None:
    logits, bias = _inputs(2, 512, 7)
    with pytest.raises(AssertionError, match="256"):
        op.is_valid(logits, bias, 8, SCALE)
