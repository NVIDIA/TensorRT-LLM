# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of `qsa_paged_sparse_gqa_fp8`, including batch invariance.

The K/V planes are strided views of a multi-layer E4M3 pool and the scales sit in packed FP8
index pages, as `qsa_paged_kv_store_fp8` writes them. The selections mix valid tokens, -1
padding, positions past the block table and unallocated pages; one row selects nothing. In a
cell of more than four rows, two rows that fill a prefix name request -1 and the request past
the block table, so they select nothing either.

The kernel rounds each folded weight to BF16 before the PV dot, as the BF16 op rounds its
probabilities, and it rounds the output to BF16. A folded weight is a probability times its V
scale over a normalization scale n. The scale n is the tile's largest V scale, or under `q_fp8`
the running largest probability-weighted one, and at least 1e-12. Each of the two roundings
moves an output by at most 2**-8 of sum_j p_j |s_j v_j|, whatever the values cancel, so the
cells are compared with the FP32 reference to within 2**-7 of that sum, which the reference
gives on the magnitudes of V. A weight below the smallest normal BF16 value rounds to within
half its smallest subnormal, 2**-134. Each output thus also gets 2**-134 times 448 and n for
each selection, and 2**-134 for its own rounding. The scale n is at most the larger of the
largest V scale and 1e-12. A cell of two values that cancel shows the sum is needed: an error
of 2**-6 at an output of 0.125. A cell of V scales 2**26 apart shows the weights need BF16's
exponent range: FP16 would round the smaller weight to 0. With `q_fp8` the reference quantizes
the query as the kernel does.

With `q_fp8` the kernel's QK dot is one FP8 dot over the head dimension. SM90's FP8 tensor
cores keep about 14 significant bits of its running sum (DeepSeek-V3 technical report, section
3.3.2). Triton's default `max_num_imprecise_acc` on SM90 never moves that sum to FP32. A product
below the last unit of the running sum can then be lost. The test estimates the logit error of
each row and head empirically. It rounds the running sum to 14 significant bits after every
product, toward zero and to nearest, and takes the larger error. The estimate is not a bound for
every order in which the tensor cores can sum. A logit error delta scales each probability by at
most e**(2 delta), so the tolerance of the row grows by that factor. Two cells add 1 and 16 to
one of two dots of 448 * 448, whose last unit is 16. The test checks the output that the op
gives on SM90 for each: the logits of the first come out equal, and the second keeps its
difference.

Three kinds of cell, each with a BF16 and an E4M3 query, also hold the reference to a closed
form. In one tile, the key of the smaller of two V scales 1e8 apart carries the output. One
large score spans two splits of very different probability mass. Two large logits that differ
by 2 sit in two splits.

The bindings carry their own contracts. `preresolve` must give the default bits. `q_fp8` is
also checked on operands that make its rounding visible: integer keys make the FP8 dot exact,
so the op gives the reference with the E4M3 query to within the rounding of its weights and
output, and the reference with the exact query falls outside that band. The reference runs
before the op, and on the first cell every byte of the storages under the inputs is checked
after the op. CPU tests check the bounds of the contract and that the reference ignores the
stand-in key of an invalid selection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_key_store_fp8 import (
    FP8_PAGE_SCALE_BYTES,
    K_SCALE,
    V_SCALE,
    fp8_page_scales,
    quantize_fp8_rows,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.qsa_paged_sparse_gqa_fp8 import (
    qsa_paged_sparse_gqa_fp8,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="qsa_paged_sparse_gqa_fp8 is certified on SM90",
)

DEV = "cuda"
#: The dtype of the queries.
DTYPE = torch.bfloat16
#: Query magnitudes, in units of the row's E4M3 scale, 0.046875 from their E4M3 values 1 and 1.5.
OFF_GRID = (1.046875, 1.453125)
#: The row's E4M3 scale in the quantization-sensitive test: logits of several units.
QUERY_SCALE = 32.0
#: The bound of an output's error, in units of sum_j p_j |s_j v_j|: the BF16 folded weights and
#: the BF16 output each round within 2**-8 of that sum.
FOLDING_BOUND = 2.0**-7
#: Half the smallest BF16 subnormal: the error of a weight or an output that underflows.
UNDERFLOW = 2.0**-134
#: The smallest normalization scale of the folded weights.
SCALE_FLOOR = 1e-12
#: The significant bits of a running sum that SM90's FP8 tensor cores keep, about 14 (DeepSeek-V3
#: technical report, section 3.3.2). The E4M3-query kernel takes Triton's default
#: `max_num_imprecise_acc` on SM90, which never moves the sum of an FP8 dot to FP32.
FP8_ACC_BITS = 14


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The bits of a BF16 output, as integers: signed zeros differ."""
    return t.view(torch.int16)


def _magnitudes(v_cache: torch.Tensor) -> torch.Tensor:
    """The V cache with each E4M3 value made nonnegative: its sign bit cleared."""
    return (v_cache.view(torch.uint8) & 0x7F).view(torch.float8_e4m3fn)


def _stored_bytes(t: torch.Tensor) -> torch.Tensor:
    """A copy of every byte of the storage under `t`, the bytes outside its view included."""
    return torch.empty(0, dtype=torch.uint8, device=t.device).set_(t.untyped_storage()).clone()


def _cancelling(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Row 0 selects two tokens of one tile at equal logits (zero queries); column 0 of their
    values holds E4M3 448 and -448 at V scales 56/448 and 55.75/448, the store's encoding of 56
    and -55.75, which cancel to 0.125. Row 1 selects nothing."""
    rows, tpb, head_dim, pages = (
        spec["rows"],
        spec["tokens_per_block"],
        spec["head_dim"],
        spec["pages"],
    )
    planes = torch.zeros(pages, 2, 1, tpb, head_dim, device=DEV)
    planes[0, 1, 0, 0, 0], planes[0, 1, 0, 1, 0] = 448.0, -448.0
    pool = planes.to(torch.float8_e4m3fn)
    width = spec["index_dim"] + FP8_PAGE_SCALE_BYTES
    index_page = torch.zeros(pages, tpb, 1, width, dtype=torch.uint8, device=DEV)
    scales = fp8_page_scales(index_page)
    scales[0, :2, K_SCALE] = 1.0
    scales[0, 0, V_SCALE], scales[0, 1, V_SCALE] = 56 / 448, 55.75 / 448
    selected = torch.full((rows, spec["topk"]), -1, dtype=torch.int32, device=DEV)
    selected[0, :2] = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    table = torch.arange(pages, dtype=torch.int32, device=DEV)
    return dict(
        q=torch.zeros(rows, spec["heads_q"], head_dim, dtype=DTYPE, device=DEV),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=index_page,
        block_table=table.expand(rows, pages).contiguous(),
        selected_tokens=selected,
        request_indices=torch.arange(rows, dtype=torch.int32, device=DEV),
        tokens_per_block=tpb,
        softmax_scale=head_dim**-0.5,
        batch_invariant=spec["batch_invariant"],
        q_fp8=spec.get("q_fp8", False),
        preresolve=spec.get("preresolve", False),
    )


def _wide_scales(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Row 0 selects two tokens of one tile at equal logits (zero queries and keys); their values
    are 1 in column 0 and 2**26 in column 1, E4M3 448 at V scales 1/448 and 2**26/448, so the
    first folded weight is 2**-26 of the second. Row 1 selects nothing."""
    rows, tpb, head_dim, pages = (
        spec["rows"],
        spec["tokens_per_block"],
        spec["head_dim"],
        spec["pages"],
    )
    planes = torch.zeros(pages, 2, 1, tpb, head_dim, device=DEV)
    planes[0, 1, 0, 0, 0], planes[0, 1, 0, 1, 1] = 448.0, 448.0
    pool = planes.to(torch.float8_e4m3fn)
    width = spec["index_dim"] + FP8_PAGE_SCALE_BYTES
    index_page = torch.zeros(pages, tpb, 1, width, dtype=torch.uint8, device=DEV)
    scales = fp8_page_scales(index_page)
    scales[0, :2, K_SCALE] = 1.0
    scales[0, 0, V_SCALE], scales[0, 1, V_SCALE] = 1 / 448, 2.0**26 / 448
    selected = torch.full((rows, spec["topk"]), -1, dtype=torch.int32, device=DEV)
    selected[0, :2] = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    table = torch.arange(pages, dtype=torch.int32, device=DEV)
    return dict(
        q=torch.zeros(rows, spec["heads_q"], head_dim, dtype=DTYPE, device=DEV),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=index_page,
        block_table=table.expand(rows, pages).contiguous(),
        selected_tokens=selected,
        request_indices=torch.arange(rows, dtype=torch.int32, device=DEV),
        tokens_per_block=tpb,
        softmax_scale=head_dim**-0.5,
        batch_invariant=spec["batch_invariant"],
        q_fp8=spec.get("q_fp8", False),
        preresolve=spec.get("preresolve", False),
    )


def _disparate_scales(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Row 0 selects two keys of one tile. Key A is zero and scores 0; key B scores -100. Their
    values are 448 in column 0, at V scales 1/448 and 1e8/448. Key A carries the output, about
    1 in column 0, at a V scale 1e-8 of key B's. Row 1 selects nothing."""
    rows, tpb, head_dim = spec["rows"], spec["tokens_per_block"], spec["head_dim"]
    planes = torch.zeros(spec["pages"], 2, 1, tpb, head_dim, device=DEV)
    planes[1, 0, 0, 0, 0] = -104.0
    planes[:, 1, 0, 0, 0] = 448.0
    pool = planes.to(torch.float8_e4m3fn)
    width = spec["index_dim"] + FP8_PAGE_SCALE_BYTES
    index_page = torch.zeros(spec["pages"], tpb, 1, width, dtype=torch.uint8, device=DEV)
    scales = fp8_page_scales(index_page)
    scales[:, 0, K_SCALE] = torch.tensor([1.0, 100.0 / 104.0], device=DEV)
    scales[:, 0, V_SCALE] = torch.tensor([1.0, 1e8], device=DEV) / 448.0
    q = torch.zeros(rows, spec["heads_q"], head_dim, device=DEV)
    q[..., 0] = 16.0
    selected = torch.full((rows, spec["topk"]), -1, dtype=torch.int32, device=DEV)
    selected[0, :2] = torch.tensor([0, tpb], dtype=torch.int32, device=DEV)
    return dict(
        q=q.to(DTYPE),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=index_page,
        block_table=torch.tensor([[0, 1]], dtype=torch.int32, device=DEV),
        selected_tokens=selected,
        request_indices=torch.zeros(rows, dtype=torch.int32, device=DEV),
        tokens_per_block=tpb,
        softmax_scale=head_dim**-0.5,
        batch_invariant=spec["batch_invariant"],
        q_fp8=spec.get("q_fp8", False),
    )


def _large_equal_scores(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Row 0 selects keys that all score 2**28, in two splits of `topk / 2` positions. The first
    split holds a tile of keys of value 1, the second one key of value 0 among pads. At that
    score an FP32 log-sum-exp of a split (its maximum plus log2 of its mass) loses the mass, and
    both splits would weigh one half. The merge weighs each split by its probability sum, so the
    output is the first split's share of the mass. Row 1 selects nothing."""
    rows, tpb, head_dim, pages = (
        spec["rows"],
        spec["tokens_per_block"],
        spec["head_dim"],
        spec["pages"],
    )
    block = spec["topk"] // 2
    planes = torch.zeros(pages, 2, 1, tpb, head_dim, device=DEV)
    planes[:, :, 0, :, 0] = 1.0
    page, token = divmod(block, tpb)
    planes[page, 1, 0, token, 0] = 0.0
    pool = planes.to(torch.float8_e4m3fn)
    width = spec["index_dim"] + FP8_PAGE_SCALE_BYTES
    index_page = torch.zeros(pages, tpb, 1, width, dtype=torch.uint8, device=DEV)
    fp8_page_scales(index_page).fill_(1.0)
    q = torch.zeros(rows, spec["heads_q"], head_dim, device=DEV)
    q[..., 0] = 2.0**28
    selected = torch.full((rows, spec["topk"]), -1, dtype=torch.int32, device=DEV)
    selected[0, : block + 1] = torch.arange(block + 1, dtype=torch.int32, device=DEV)
    return dict(
        q=q.to(DTYPE),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=index_page,
        block_table=torch.arange(pages, dtype=torch.int32, device=DEV)[None, :],
        selected_tokens=selected,
        request_indices=torch.zeros(rows, dtype=torch.int32, device=DEV),
        tokens_per_block=tpb,
        softmax_scale=1.0,
        batch_invariant=spec["batch_invariant"],
        q_fp8=spec.get("q_fp8", False),
    )


def _large_unequal_scores(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Row 0 selects two keys that score 2**24 and 2**24 + 2 in natural units, one in each of two
    splits of `topk / 2` positions. They are equal E4M3 keys at K scales 1 and 1 + 2**-23, with
    values 0 and 1. Converted to base 2 first, their FP32 logits would differ by 2 or 4 instead
    of 2.885. The output would then fall from 0.881 to 0.8 or below. Row 1 selects nothing."""
    rows, tpb, head_dim = spec["rows"], spec["tokens_per_block"], spec["head_dim"]
    planes = torch.zeros(spec["pages"], 2, 1, tpb, head_dim, device=DEV)
    planes[0, 0, 0, :2, 0] = 1.0
    planes[0, 1, 0, 1, 0] = 1.0
    pool = planes.to(torch.float8_e4m3fn)
    width = spec["index_dim"] + FP8_PAGE_SCALE_BYTES
    index_page = torch.zeros(spec["pages"], tpb, 1, width, dtype=torch.uint8, device=DEV)
    scales = fp8_page_scales(index_page)
    scales[0, :2, K_SCALE] = torch.tensor([1.0, 1.0 + 2.0**-23], device=DEV)
    scales[0, :2, V_SCALE] = 1.0
    q = torch.zeros(rows, spec["heads_q"], head_dim, device=DEV)
    q[..., 0] = 2.0**28
    selected = torch.full((rows, spec["topk"]), -1, dtype=torch.int32, device=DEV)
    selected[0, 0], selected[0, spec["topk"] // 2] = 0, 1
    return dict(
        q=q.to(DTYPE),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=index_page,
        block_table=torch.zeros(1, 1, dtype=torch.int32, device=DEV),
        selected_tokens=selected,
        request_indices=torch.zeros(rows, dtype=torch.int32, device=DEV),
        tokens_per_block=tpb,
        softmax_scale=1 / 16,
        batch_invariant=spec["batch_invariant"],
        q_fp8=spec.get("q_fp8", False),
    )


def _late_difference(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Row 0 selects keys A and B of one page. Both hold 448 in column 0, and B also holds 1 in
    column 64. The query holds 448 in column 0 and the spec's `difference` in column 64. Every
    scale is 1, so the logits are the dots 448 * 448 and 448 * 448 plus the difference. V is 0
    for A and 1 for B in column 0, so column 0 of the output is sigmoid of the difference. Row 1
    selects nothing."""
    rows, tpb, head_dim = spec["rows"], spec["tokens_per_block"], spec["head_dim"]
    planes = torch.zeros(spec["pages"], 2, 1, tpb, head_dim, device=DEV)
    planes[0, 0, 0, :2, 0] = 448.0
    planes[0, 0, 0, 1, 64] = 1.0
    planes[0, 1, 0, 1, 0] = 1.0
    pool = planes.to(torch.float8_e4m3fn)
    width = spec["index_dim"] + FP8_PAGE_SCALE_BYTES
    index_page = torch.zeros(spec["pages"], tpb, 1, width, dtype=torch.uint8, device=DEV)
    fp8_page_scales(index_page).fill_(1.0)
    q = torch.zeros(rows, spec["heads_q"], head_dim, device=DEV)
    q[..., 0], q[..., 64] = 448.0, float(spec["difference"])
    selected = torch.full((rows, spec["topk"]), -1, dtype=torch.int32, device=DEV)
    selected[0, :2] = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    return dict(
        q=q.to(DTYPE),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=index_page,
        block_table=torch.zeros(1, 1, dtype=torch.int32, device=DEV),
        selected_tokens=selected,
        request_indices=torch.zeros(rows, dtype=torch.int32, device=DEV),
        tokens_per_block=tpb,
        softmax_scale=1.0,
        batch_invariant=spec["batch_invariant"],
        q_fp8=spec.get("q_fp8", False),
    )


#: The input builders of the cells whose operands are built by hand, by their `values`.
_HAND_BUILT = {
    "cancelling": _cancelling,
    "wide scales": _wide_scales,
    "disparate scales": _disparate_scales,
    "large equal scores": _large_equal_scores,
    "large unequal scores": _large_unequal_scores,
    "late difference": _late_difference,
}


def _closed_form(spec: Mapping[str, Any]) -> tuple[float, float] | None:
    """Column 0 of row 0 of the reference in closed form, and its tolerance, for the cells that
    have one. It is the value of key A, the first split's share of the mass, 1 / (1 + e**-2) or
    sigmoid of the late difference.
    """
    kind = spec.get("values")
    if kind == "disparate scales":
        return 1.0, 2.0**-8
    if kind == "large equal scores":
        block = spec["topk"] // 2
        return block / (block + 1), 2.0**-8
    if kind == "large unequal scores":
        return 1 / (1 + math.exp(-2)), 2.0**-7
    if kind == "late difference":
        return 1 / (1 + math.exp(-spec["difference"])), 2.0**-8
    return None


#: Column 0 of row 0 of the op on SM90, by the late difference: the logits of a difference of 1
#: come out equal, and a difference of 16 stays.
SM90_LATE_DIFFERENCE_OUTPUTS = {1: 0.5, 16: 1.0}


def _make_inputs(spec: Mapping[str, Any], seed: int, q_gain: float = 0.25) -> dict[str, Any]:
    if "values" in spec:
        return _HAND_BUILT[spec["values"]](spec)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rows, heads_q, head_dim = spec["rows"], spec["heads_q"], spec["head_dim"]
    tpb, pages, topk = spec["tokens_per_block"], spec["pages"], spec["topk"]
    index_dim = spec["index_dim"]
    slot_pages, layer = spec.get("slot_pages", 2), spec.get("layer", 0)

    values = torch.randn((pages, slot_pages, 1, tpb, head_dim), generator=gen, device=DEV)
    pool = values.to(torch.float8_e4m3fn)
    k_cache, v_cache = pool[:, 2 * layer], pool[:, 2 * layer + 1]
    page_bytes = tpb * (index_dim + FP8_PAGE_SCALE_BYTES)
    wide = torch.zeros((pages, page_bytes + 32), dtype=torch.uint8, device=DEV)
    index_page = wide[:, :page_bytes].view(pages, tpb, 1, index_dim + FP8_PAGE_SCALE_BYTES)
    scales = fp8_page_scales(index_page)
    scales.copy_(0.1 + 0.3 * torch.rand(scales.shape, generator=gen, device=DEV))

    num_reqs = max(2, rows)
    table_width = max(8, -(-topk // tpb))
    block_table = torch.randint(
        0, pages, (num_reqs, table_width), generator=gen, dtype=torch.int32, device=DEV
    )
    # Unallocated pages select nothing.
    block_table[:, 1] = -1
    q = torch.randn((rows, heads_q, head_dim), generator=gen, device=DEV).to(DTYPE) * q_gain
    request_indices = torch.arange(rows, dtype=torch.int32, device=DEV) % num_reqs
    selected = torch.full((rows, topk), -1, dtype=torch.int32, device=DEV)
    # Positions up to twice the table width also select tokens past it.
    max_pos = 2 * table_width * tpb
    # Row 0 fills every split, row 1 selects nothing, and the other rows fill a prefix.
    for r in range(rows):
        n_valid = topk if r == 0 else 0 if r == 1 else min(topk, 17 + 29 * r)
        selected[r, :n_valid] = torch.randint(
            0, max_pos, (n_valid,), generator=gen, dtype=torch.int32, device=DEV
        )
    if rows > 4:
        # Rows 2 and 3 name request -1 and the request past the block table, so they select
        # nothing. Their first selection is position 0, in page column 0, which every request
        # has allocated. A kernel that clamps the request index reads a live key there.
        request_indices[2], request_indices[3] = -1, num_reqs
        selected[2:4, 0] = 0
    return dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        index_page=index_page,
        block_table=block_table,
        selected_tokens=selected,
        request_indices=request_indices,
        tokens_per_block=tpb,
        softmax_scale=head_dim**-0.5,
        batch_invariant=spec["batch_invariant"],
        q_fp8=spec.get("q_fp8", False),
        preresolve=spec.get("preresolve", False),
    )


@requires_sm90
@pytest.mark.parametrize("cell", qsa_paged_sparse_gqa_fp8.CELLS, ids=lambda c: c.why)
def test_certified_cells(cell: Cell, certifying) -> None:  # noqa: F811
    certifying(qsa_paged_sparse_gqa_fp8)
    args = _make_inputs(cell.spec, cell.seed_base())
    # The oracle comes before the call, so a call that writes into its inputs cannot move it.
    with true_fp32_matmul():
        expected = qsa_paged_sparse_gqa_fp8.reference(**args)
        # sum_j p_j |s_j v_j| of each output.
        magnitude = qsa_paged_sparse_gqa_fp8.reference(
            **{**args, "v_cache": _magnitudes(args["v_cache"])}
        )
    # The normalization scale of a folded weight is at most the larger of these two.
    n_max = max(float(fp8_page_scales(args["index_page"])[..., V_SCALE].abs().max()), SCALE_FLOOR)
    underflow = UNDERFLOW * (args["selected_tokens"].shape[1] * 448 * n_max + 1)
    # A logit error of delta scales a probability by at most e**(2 delta).
    grow = torch.expm1(2 * _qk_logit_errors(args)).clamp(max=1e30).float()[..., None]
    # The first cell, split-K decode over strided multi-layer pages, also keeps every byte of
    # the storages under its inputs: the call writes none of the caches, the pages with their
    # scale planes and the gaps between pages, or the selections.
    kept = {}
    if cell is qsa_paged_sparse_gqa_fp8.CELLS[0]:
        kept = {name: _stored_bytes(t) for name, t in args.items() if torch.is_tensor(t)}
    with true_fp32_matmul():
        actual = qsa_paged_sparse_gqa_fp8(**args)
    for name, data in kept.items():
        assert torch.equal(_stored_bytes(args[name]), data), f"the call wrote into {name}"
    # The op and the reference return the query's shape, dtype and device.
    q = args["q"]
    for out in (actual, expected):
        assert (out.shape, out.dtype, out.device) == (q.shape, q.dtype, q.device), out.dtype
    closed = _closed_form(cell.spec)
    if closed is not None:
        value, tolerance = closed
        column = expected[0, :, 0].float()
        torch.testing.assert_close(column, torch.full_like(column, value), rtol=0, atol=tolerance)
    if cell.spec.get("values") == "late difference":
        # The outputs pin Triton's current default `max_num_imprecise_acc` on SM90, which never
        # moves the sum of an FP8 dot to FP32. Update them when the kernel sets that value: a
        # shorter interval can keep the difference of 1, and that output becomes sigmoid(1).
        observed = SM90_LATE_DIFFERENCE_OUTPUTS[cell.spec["difference"]]
        column = actual[0, :, 0].float()
        assert torch.equal(column, torch.full_like(column, observed)), column
    error = (actual.float() - expected.float()).abs()
    allowed = (FOLDING_BOUND * (1 + grow) + grow) * magnitude.float() + underflow
    excess = error - allowed
    assert bool((excess <= 0).all()), (
        f"an output exceeds its tolerance by {float(excess.max()):.3e}"
    )
    assert torch.equal(actual[1], torch.zeros_like(actual[1]))
    if _rounds_queries(cell.spec):
        _check_quantized_queries(cell)


@requires_sm90
@pytest.mark.parametrize(
    "cell",
    [c for c in qsa_paged_sparse_gqa_fp8.CELLS if c.spec.get("preresolve")],
    ids=lambda c: c.why,
)
def test_preresolved_selections_give_the_default_bits(cell: Cell) -> None:
    """Each call takes inputs of its own, built from one seed, so a call that wrote into its
    inputs could not move the inputs of the next."""

    def call(**bindings) -> torch.Tensor:
        args = _make_inputs(cell.spec, cell.seed_base(), q_gain=4.0)
        return _bits(qsa_paged_sparse_gqa_fp8(**{**args, **bindings}))

    resolved = call()
    assert torch.equal(resolved, call(preresolve=False))
    assert torch.equal(resolved, call())


def _off_grid(args: dict[str, Any], seed: int) -> None:
    """Integer keys and E4M3-sensitive queries, in place of those of `args`.

    The keys are -1, 0 or 1, and column 0 of every key is 0. Column 0 of every query row holds
    its largest value, `448 * QUERY_SCALE`, so the row's E4M3 scale is `QUERY_SCALE`; every other
    value is `+-QUERY_SCALE` times an `OFF_GRID` magnitude, which its E4M3 rounding moves by
    0.046875. The FP8 dot of these operands sums multiples of 0.5 below 2**9, which is exact.
    """
    gen = torch.Generator(device=DEV).manual_seed(seed)
    k_cache, q = args["k_cache"], args["q"]
    keys = torch.randint(-1, 2, k_cache.shape, generator=gen, device=DEV).float()
    keys[..., 0] = 0
    k_cache.view(torch.uint8).copy_(keys.to(torch.float8_e4m3fn).view(torch.uint8))
    pick = torch.randint(0, len(OFF_GRID), q.shape, generator=gen, device=DEV)
    sign = torch.randint(0, 2, q.shape, generator=gen, device=DEV) * 2 - 1
    values = torch.tensor(OFF_GRID, device=DEV)[pick] * sign * QUERY_SCALE
    values[..., 0] = 448 * QUERY_SCALE
    args["q"] = values.to(DTYPE)


def _selected_rows(args: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The page and token of each selection `[N, topk]`, 0 where it selects nothing, and
    whether it selects a key. A row whose request does not index the block table selects
    nothing."""
    selected, table, tpb = (
        args["selected_tokens"].long(),
        args["block_table"],
        args["tokens_per_block"],
    )
    requests = args["request_indices"].long()[:, None].expand_as(selected)
    columns = torch.div(selected, tpb, rounding_mode="floor")
    valid = (selected >= 0) & (columns < table.shape[1])
    valid &= (requests >= 0) & (requests < table.shape[0])
    pages = torch.full_like(selected, -1)
    pages[valid] = table[requests[valid], columns[valid]].long()
    valid &= (pages >= 0) & (pages < args["v_cache"].shape[0])
    return torch.where(valid, pages, 0), torch.where(valid, selected % tpb, 0), valid


def _round_bits(x: torch.Tensor, nearest: bool) -> torch.Tensor:
    """`x` with `FP8_ACC_BITS` significant bits, truncated toward zero or rounded to nearest."""
    mantissa, exponent = torch.frexp(x)
    scaled = torch.ldexp(mantissa, torch.full_like(exponent, FP8_ACC_BITS))
    scaled = torch.round(scaled) if nearest else torch.trunc(scaled)
    return torch.ldexp(scaled, exponent - FP8_ACC_BITS)


def _qk_logit_errors(args: Mapping[str, Any]) -> torch.Tensor:
    """An empirical estimate of the logit error of each row and head `[N, Hq]`, in natural
    units, of a dot that keeps `FP8_ACC_BITS` significant bits of its running sum, as on the
    E4M3-query path.

    The estimate is the larger error of two emulations against the exact dot in FP64: a rounding
    after every product, toward zero or to nearest. It is not a bound for every order in which
    the tensor cores can sum. The BF16-query path accumulates in FP32, and its estimate is 0.
    """
    q = args["q"]
    if not args.get("q_fp8") or args.get("batch_invariant"):
        return torch.zeros(q.shape[:2], dtype=torch.float64, device=q.device)
    values, q_scales = quantize_fp8_rows(q)
    pages, tokens, valid = _selected_rows(args)
    keys = args["k_cache"].view(torch.uint8)[pages, 0, tokens].view(torch.float8_e4m3fn).double()
    keys = keys * valid[..., None]
    products = values.double()[:, :, None, :] * keys[:, None, :, :]
    exact = products.sum(dim=-1)
    worst = torch.zeros_like(exact)
    for nearest in (False, True):
        running = torch.zeros_like(exact)
        for column in range(products.shape[-1]):
            running = _round_bits(running + products[..., column], nearest)
        worst = torch.maximum(worst, (running - exact).abs())
    k_scales = fp8_page_scales(args["index_page"])[pages, tokens, K_SCALE].double() * valid
    scales = (q_scales.double() * args["softmax_scale"])[..., None] * k_scales[:, None, :]
    return (worst * scales).amax(dim=-1)


def _largest_values(args: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """The largest dequantized value magnitude of each column over the tokens each row selects,
    `[N, D]`, and whether the row selects a token."""
    pages, tokens, valid = _selected_rows(args)
    # Gather through the bytes: E4M3 tensors take no advanced indexing.
    values = args["v_cache"].view(torch.uint8)[pages, 0, tokens].view(torch.float8_e4m3fn).double()
    scales = fp8_page_scales(args["index_page"])[pages, tokens, V_SCALE].double()
    magnitudes = (values * scales[..., None]).abs() * valid[..., None]
    return magnitudes.amax(dim=1), valid.any(dim=1)


def _rounds_queries(spec: Mapping[str, Any]) -> bool:
    """Whether the cell rounds its queries to E4M3 on operands of random values."""
    return bool(spec.get("q_fp8")) and not spec["batch_invariant"] and "values" not in spec


def _check_quantized_queries(cell: Cell) -> None:
    """On `_off_grid` operands every row of the op lies in a band around the reference with
    the E4M3 query, and most rows of the reference with the exact query lie outside it.

    The band is 2**-6 of the row's largest value magnitude in each column: the op and the
    reference each round their output to BF16 within 2**-8 of its magnitude, and the BF16
    weights of the op add at most 2**-8 more.
    """
    args = _make_inputs(cell.spec, cell.seed_base())
    _off_grid(args, cell.seed_base() + 1)
    # The references and the band come before the op, so a call that wrote into its inputs
    # could not move them.
    with true_fp32_matmul():
        quantized = qsa_paged_sparse_gqa_fp8.reference(**args).double()
        exact = qsa_paged_sparse_gqa_fp8.reference(**{**args, "q_fp8": False}).double()
    largest, selects = _largest_values(args)
    fp8 = qsa_paged_sparse_gqa_fp8(**args)
    q = args["q"]
    assert (fp8.shape, fp8.dtype, fp8.device) == (q.shape, q.dtype, q.device), fp8.dtype
    assert torch.equal(_bits(fp8), _bits(qsa_paged_sparse_gqa_fp8(**args)))
    assert torch.equal(fp8[~selects], torch.zeros_like(fp8[~selects]))
    band = 2.0**-6 * largest[:, None, :]
    excess = ((fp8.double() - quantized).abs() - band)[selects]
    assert excess.max() <= 0, f"{excess.max():.3e} outside the band"
    leaves = ((exact - quantized).abs() > band).flatten(1).any(dim=1)[selects]
    outside, selecting = int(leaves.sum()), int(selects.sum())
    assert 2 * outside > selecting, f"the exact query leaves the band in {outside} of {selecting}"


@requires_sm90
@pytest.mark.parametrize(
    "bindings", [{}, {"q_fp8": True}, {"preresolve": True}], ids=("default", "q_fp8", "preresolve")
)
def test_batch_invariant_rows_match_their_solo_call(bindings: dict[str, bool]) -> None:
    cell = next(c for c in qsa_paged_sparse_gqa_fp8.CELLS if c.spec["batch_invariant"])
    # Without batch invariance, more than 128 rows would take 128-key tiles.
    args = {**_make_inputs({**cell.spec, "rows": 160}, seed=42), **bindings}
    batched = qsa_paged_sparse_gqa_fp8(**args)
    # Under batch_invariant neither binding changes the kernel.
    unbound = qsa_paged_sparse_gqa_fp8(**{**args, **dict.fromkeys(bindings, False)})
    assert torch.equal(_bits(batched), _bits(unbound))
    for r in (0, 1, 77, 159):
        solo = qsa_paged_sparse_gqa_fp8(
            **{
                **args,
                "q": args["q"][r : r + 1],
                "selected_tokens": args["selected_tokens"][r : r + 1],
                "request_indices": args["request_indices"][r : r + 1],
            }
        )
        assert torch.equal(_bits(batched[r : r + 1]), _bits(solo))


@pytest.mark.cpu_only
def test_the_reference_ignores_the_stand_in_of_invalid_selections() -> None:
    """An invalid selection reads page 0, token 0 as a stand-in. NaN there, in the key, the
    value or their scales, changes nothing: the reference zeroes the stand-in before the
    contraction, a row that selects nothing returns zeros, and the guard reads no stand-in."""
    tpb, head_dim, pages = 16, 64, 3
    gen = torch.Generator().manual_seed(7)
    pool = torch.randn(pages, 2, 1, tpb, head_dim, generator=gen).to(torch.float8_e4m3fn)
    index_page = torch.zeros(pages, tpb, 1, 128 + FP8_PAGE_SCALE_BYTES, dtype=torch.uint8)
    fp8_page_scales(index_page)[..., K_SCALE] = 0.5
    fp8_page_scales(index_page)[..., V_SCALE] = 0.25
    # Row 0 selects tokens 3, 17 and 40 of pages 1, 2 and 0, and a pad; row 1 selects nothing.
    selected = torch.tensor([[17, -1, 40, 3], [-1, -1, -1, -1]], dtype=torch.int32)
    args = dict(
        q=torch.randn(2, 4, head_dim, generator=gen).to(DTYPE),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=index_page,
        block_table=torch.tensor([[1, 2, 0]], dtype=torch.int32),
        selected_tokens=selected,
        request_indices=torch.zeros(2, dtype=torch.int32),
        tokens_per_block=tpb,
        softmax_scale=head_dim**-0.5,
    )
    clean = qsa_paged_sparse_gqa_fp8.reference(**args)
    pool.view(torch.uint8)[0, :, 0, 0] = 0x7F
    fp8_page_scales(index_page)[0, 0, K_SCALE] = float("nan")
    fp8_page_scales(index_page)[0, 0, V_SCALE] = float("nan")
    qsa_paged_sparse_gqa_fp8.is_valid(**args)
    poisoned = qsa_paged_sparse_gqa_fp8.reference(**args)
    assert bool(torch.isfinite(poisoned).all())
    assert torch.equal(_bits(poisoned), _bits(clean))
    assert torch.equal(poisoned[1], torch.zeros_like(poisoned[1]))


@pytest.mark.cpu_only
def test_qsa_paged_sparse_gqa_fp8_rejects_calls_outside_its_contract() -> None:
    """Each rejected call would make the kernels compute a wrong output or fault. They read
    the stored bits of every tensor, so a lazily negated view gives them other values. FP16
    weights of an FP16 query would round small folded probabilities to 0. An invalid selection
    reads page 0, which an empty cache does not hold, and a resolved key index past int32
    wraps. A softmax scale that is not finite or is above 1, keys and values that are not finite
    E4M3 values or whose scales are negative or not finite, and logits or accumulators out of
    FP32's range give wrong outputs. The kernels read every tensor on the device of the launch.
    The reference views the scale plane as FP32, which needs a storage offset of the pages that
    is a multiple of 4."""
    tpb, head_dim, rows = 16, 256, 16
    pool = torch.zeros(4, 2, 1, tpb, head_dim, dtype=torch.float8_e4m3fn)
    width = 128 + FP8_PAGE_SCALE_BYTES
    args = dict(
        q=torch.zeros(rows, 8, head_dim, dtype=DTYPE),
        k_cache=pool[:, 0],
        v_cache=pool[:, 1],
        index_page=torch.zeros(4, tpb, 1, width, dtype=torch.uint8),
        block_table=torch.zeros(2, 8, dtype=torch.int32),
        selected_tokens=torch.full((rows, 128), -1, dtype=torch.int32),
        request_indices=torch.zeros(rows, dtype=torch.int32),
        tokens_per_block=tpb,
        softmax_scale=head_dim**-0.5,
    )

    def check(**changes) -> None:
        qsa_paged_sparse_gqa_fp8.is_valid(**{**args, **changes})

    check(preresolve=True)
    stored = torch.full((rows, 128), 1, dtype=torch.int32)
    with pytest.raises(AssertionError, match="no negated or conjugated view"):
        check(selected_tokens=torch._neg_view(stored))
    with pytest.raises(AssertionError, match="BF16 with dense heads"):
        check(q=args["q"].half())
    with pytest.raises(AssertionError, match="at least one page"):
        check(
            k_cache=pool[:0, 0],
            v_cache=pool[:0, 1],
            index_page=args["index_page"][:0],
        )
    # A DLPack import one byte into an allocation starts a storage there, so a view 15 bytes on
    # has an aligned data pointer and a storage offset of 15. No row selects a key, so the
    # bounds below read no scale, and only the reference would view the scales.
    pages = args["index_page"]
    allocation = torch.zeros(pages.numel() + 16, dtype=torch.uint8)
    rebased = torch.from_dlpack(allocation[1:])[15 : 15 + pages.numel()].view(pages.shape)
    assert rebased.data_ptr() % 16 == 0 and rebased.storage_offset() == 15
    with pytest.raises(AssertionError, match="storage offset"):
        check(index_page=rebased)
    # 2**27 pages of 16 tokens resolve to key indices past int32; meta caches stand for them.
    meta = dict(dtype=torch.float8_e4m3fn, device="meta")
    slots = 2**27
    many_pages = torch.empty_strided(
        (slots, 1, tpb, head_dim), (tpb * head_dim, 0, head_dim, 1), **meta
    )
    many_index = torch.empty(slots, tpb, 1, width, dtype=torch.uint8, device="meta")
    huge = dict(k_cache=many_pages, v_cache=many_pages, index_page=many_index)
    with pytest.raises(AssertionError, match="fits in int32"):
        check(**huge, preresolve=True)
    # Without preresolve no key index is resolved, so the same caches pass on to the device check,
    # and fail only there: the meta caches stand on another device than the query.
    with pytest.raises(AssertionError, match="on one device"):
        check(**huge)
    with pytest.raises(AssertionError, match="on one device"):
        check(block_table=args["block_table"].to("meta"))
    for scale in (float("inf"), float("nan")):
        with pytest.raises(AssertionError, match="above 0 and at most 1"):
            check(softmax_scale=scale)
    # Row 0 selects token 0 of page 0: its key and value are finite E4M3 values with finite,
    # nonnegative scales. A NaN in a token no row selects does not count.
    selected = args["selected_tokens"].clone()
    selected[0, 0] = 0
    nan_elsewhere = pool.clone()
    nan_elsewhere.view(torch.uint8)[0, :, 0, 5] = 0x7F
    check(selected_tokens=selected, k_cache=nan_elsewhere[:, 0], v_cache=nan_elsewhere[:, 1])
    for plane in (0, 1):
        poisoned = pool.clone()
        poisoned.view(torch.uint8)[0, plane, 0, 0, 3] = 0x7F
        with pytest.raises(AssertionError, match="finite E4M3 value"):
            check(selected_tokens=selected, k_cache=poisoned[:, 0], v_cache=poisoned[:, 1])
    # The bounds below take the largest scale, and a negative scale escapes them. A K scale of
    # -2**125 sends the logit of a key of 448 to -inf, and a V scale of -2**120 sends an
    # accumulator of a value of 448 past FP32.
    keyed = pool.clone()
    keyed[0, :, 0, 0, 0] = 448.0
    unit = args["q"].clone()
    unit[0, 0, 0] = 1.0
    live = dict(selected_tokens=selected, q=unit, k_cache=keyed[:, 0], v_cache=keyed[:, 1])
    check(**live)
    for column, negative in ((K_SCALE, -(2.0**125)), (V_SCALE, -(2.0**120))):
        for wrong in (negative, float("nan")):
            index_page = args["index_page"].clone()
            fp8_page_scales(index_page)[0, 0, column] = wrong
            with pytest.raises(AssertionError, match="finite and nonnegative"):
                check(**live, index_page=index_page)
    # A BF16 query's dot sums its products with the E4M3 keys before the scales: a query of
    # 2**118 overflows it whatever the K scale, one of 2**100 does not.
    planes = torch.zeros(4, 2, 1, tpb, head_dim)
    planes[:, 0] = 448.0
    keys = planes.to(torch.float8_e4m3fn)
    index_page = args["index_page"].clone()
    fp8_page_scales(index_page)[..., K_SCALE] = 2.0**-20
    big = torch.zeros(rows, 8, head_dim, dtype=DTYPE)
    big[0, 0, 0] = 2.0**100
    valid = dict(k_cache=keys[:, 0], v_cache=keys[:, 1], index_page=index_page)
    check(**valid, selected_tokens=selected, q=big)
    big[0, 0, 0] = 2.0**118
    with pytest.raises(AssertionError, match="every logit is finite"):
        check(**valid, selected_tokens=selected, q=big)
    # The selected key's scale counts too: 2**80 * 256 * 448 * 2**40 / 16 is past 2**127.
    big[0, 0, 0] = 2.0**80
    fp8_page_scales(index_page)[..., K_SCALE] = 2.0**30
    check(**valid, selected_tokens=selected, q=big)
    fp8_page_scales(index_page)[..., K_SCALE] = 2.0**40
    with pytest.raises(AssertionError, match="every logit is finite"):
        check(**valid, selected_tokens=selected, q=big)
    # Above 1, an E4M3 query's scale times the softmax scale can overflow while the logits stay
    # finite: at K scales of 2**-100, 2**100 / 448 * 2**40 is past FP32.
    big[0, 0, 0] = 2.0**100
    fp8_page_scales(index_page)[..., K_SCALE] = 2.0**-100
    check(**valid, selected_tokens=selected, q=big)
    with pytest.raises(AssertionError, match="above 0 and at most 1"):
        check(**valid, selected_tokens=selected, q=big, softmax_scale=2.0**40)
    # An accumulator sums 128 values of at most 448 times the V scale.
    fp8_page_scales(index_page)[..., K_SCALE] = 1.0
    fp8_page_scales(index_page)[..., V_SCALE] = 2.0**110
    check(**valid, selected_tokens=selected)
    fp8_page_scales(index_page)[..., V_SCALE] = 2.0**115
    with pytest.raises(AssertionError, match="every accumulator is finite"):
        check(**valid, selected_tokens=selected)
