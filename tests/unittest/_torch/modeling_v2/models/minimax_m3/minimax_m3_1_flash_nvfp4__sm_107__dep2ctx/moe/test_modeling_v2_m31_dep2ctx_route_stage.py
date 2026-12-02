# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep2ctx target's minimax_m31_route_stage (DEP2CTX_NORMQ_STAGE's route-only stage op) against the noaux_tc
routing it computes in place of noaux_tc_fp4_quantize_stage_out's routing columns, in float64 (the catalog
``NoauxTc.reference`` semantics: sigmoid scores, selection by score + bias, weights the selected scores over their sum
times the routed scaling factor; no expert groups): the live rows' top-k selection and weights (both expert tiers, a
masked 144-slot layout, ties, strided logits), -1 / 0 on pad-mask rows, the appended slot / 1.0 in column topk
(SeAppendRouting.stage_appended), nothing past the live rows or the routing columns. GPU (SM107)."""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers the trtllm ops)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx import (  # noqa: E501
    native_ops,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")

RSF = 2.5
IDX_SENT = 12345
W_SENT = 7.5


def _inputs(rows, e, seed, ties=False, stride_pad=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    wide = torch.randn(max(rows, 1), e + stride_pad, generator=gen, device="cuda") * 2.0
    logits = wide[:rows, :e]
    bias = 0.05 * torch.randn(e, generator=gen, device="cuda")
    if ties:
        logits[:, ::3] = logits[:, :1]
        bias.zero_()
    if e == 144:
        bias[16::18] = -1.0e30
        bias[17::18] = -1.0e30
    return logits, bias


def _stage(cap, cols):
    return (
        torch.full((cap, cols), IDX_SENT, dtype=torch.int32, device="cuda"),
        torch.full((cap, cols), W_SENT, dtype=torch.float32, device="cuda"),
    )


def _route_stage(logits, bias, topk, cap, appended, pad, pdl=False, fp32_weight=True):
    ids, w = _stage(cap, topk + (1 if appended >= 0 else 0))
    native_ops.minimax_m31_route_stage(
        logits, bias, pad, topk, RSF, appended, ids, w, pdl, fp32_weight=fp32_weight
    )
    return ids, w


def _assert_routing(logits, bias, topk, appended, pad, got, rows, what):
    ids, w = got
    # Tolerance: exact; nothing is written past the live rows, and the appended column and the pad rows are constant
    # fills (no arithmetic).
    assert bool((ids[rows:] == IDX_SENT).all()) and bool((w[rows:] == W_SENT).all()), what
    if appended >= 0:
        assert bool((ids[:rows, topk] == appended).all()), what
        assert bool((w[:rows, topk] == 1.0).all()), what
    ids, w = ids[:rows, :topk].long(), w[:rows, :topk].double()
    padded = torch.zeros(rows, dtype=torch.bool, device="cuda") if pad is None else pad.bool()
    assert bool((ids[padded] == -1).all()) and bool((w[padded] == 0).all()), what
    ids, w = ids[~padded], w[~padded]
    scores = torch.sigmoid(logits[~padded].double())
    choice = scores + bias.double()
    assert bool(((ids >= 0) & (ids < logits.shape[1])).all()), what
    assert bool((ids.sort(dim=-1).values.diff(dim=-1) > 0).all()), (
        what,
        "an expert twice in a row",
    )
    # Tolerance (the selection): atol=2**-20 on score + bias. The kernel's fp32 sigmoid (the tanh form, tanhf within 2
    # ulps of a value <= 1, then 0.5 * t + 0.5) is within 2**-22 of the exact score, and the add of the bias rounds
    # once more (2**-24 of a value < 2): under 2**-21. Experts closer than that may swap places at the k-th score
    # (exact ties pick either one), so the selected values, sorted, must equal the exact top-k values within twice it;
    # a wrong expert is ~1e-2 off.
    picked = choice.gather(1, ids).sort(dim=-1, descending=True).values
    best = choice.topk(topk, dim=-1).values
    assert_close_to_reference(picked, best, atol=2.0**-20, rtol=0.0, what=f"{what}: score + bias")
    # Tolerance (the weights): atol=0, rtol=2**-19 against the exact weights of the kernel's own selection. Each
    # selected score is > 0.5 here (the top-k of 128+ sigmoid(2 N(0, 1)) values), so its 2**-22 error is relative
    # 2**-21; the ratio to their sum doubles that, and the fp32 store rounds once (2**-24): under 2**-19.9.
    s = scores.gather(1, ids)
    assert_close_to_reference(
        w, s / s.sum(dim=-1, keepdim=True) * RSF, atol=0.0, rtol=2.0**-19, what=f"{what}: weights"
    )


def _pad_mask(rows, pattern):
    if pattern is None:
        return None
    pm = torch.zeros(rows, dtype=torch.uint8, device="cuda")
    if pattern == "all":
        pm.fill_(1)
    else:
        pm[rows // 2 :: 3] = 1
    return pm


# (experts, top-k, rows, ties, logits row padding, pad-mask pattern, appended slot, seed, stage rows).
_CASES = (
    [
        pytest.param(
            e,
            topk,
            rows,
            ties,
            0,
            None,
            -1,
            100 * e + rows + topk,
            rows + 37,
            id=f"e{e}-top{topk}-rows{rows}{'-ties' if ties else ''}",
        )
        for e, topk in ((128, 4), (144, 8))
        for rows in (1, 8193)
        for ties in (False, True)
    ]
    + [
        pytest.param(
            144,
            4,
            4100,
            False,
            0,
            pattern,
            appended,
            7 + 4100,
            4100 + 64,
            id=f"pad-{pattern}-appended{appended}",
        )
        for pattern in ("some", "all")
        for appended in (-1, 35)
    ]
    + [pytest.param(128, 8, 333, False, 40, None, -1, 5, 333, id="strided-logits")]
)


@pytest.mark.parametrize("e, topk, rows, ties, stride_pad, pattern, appended, seed, cap", _CASES)
def test_route_stage_matches_the_noaux_tc_routing(
    e, topk, rows, ties, stride_pad, pattern, appended, seed, cap
):
    logits, bias = _inputs(rows, e, seed, ties=ties, stride_pad=stride_pad)
    assert logits.stride(0) == e + stride_pad
    pm = _pad_mask(rows, pattern)
    got = _route_stage(logits, bias, topk, cap, appended, pm)
    torch.cuda.synchronize()
    _assert_routing(logits, bias, topk, appended, pm, got, rows, f"e{e} top{topk} rows{rows}")
