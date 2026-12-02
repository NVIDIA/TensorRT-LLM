# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the family's noaux_tc_fp4_quantize_stage_out against noaux_tc_op + fp4_quantize, and for
noaux_tc_route_stage_out against noaux_tc_fp4_quantize_stage_out's ids and weights.

Tolerances (the helpers below say each one's derivation): expert ids exact, weights within a few fp32 ulps, the NVFP4
data within one E2M1 code step and the E4M3 block scales within one code; rows the ops must not write, sentinels and
the -1 / 0 fills of padded rows exact."""

import pytest
import torch

import tensorrt_llm  # noqa: F401  (registers the trtllm ops)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2/models/minimax_m3"]
from _m3_tolerance import assert_close_to_reference  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not 100 <= get_sm_version() < 110,
    reason="needs an SM10x GPU",
)

IDX_SENTINEL = 7
WEIGHT_SENTINEL = 3.0
BYTE_SENTINEL = 0xAB


def _reference(scores, bias, hidden, global_scale, topk, scale):
    values, indices = torch.ops.trtllm.noaux_tc_op(scores, bias, 1, 1, topk, scale)
    fp4, sf = torch.ops.trtllm.fp4_quantize(hidden, global_scale, 16, False, False)
    return indices, values, fp4.view(torch.uint8), sf.view(torch.uint8).view(hidden.shape[0], -1)


def _stage(cap, topk, hidden, extra_cols, device):
    return dict(
        topk_indices=torch.full(
            (cap, topk + extra_cols), IDX_SENTINEL, dtype=torch.int32, device=device
        ),
        topk_weights=torch.full(
            (cap, topk + extra_cols), WEIGHT_SENTINEL, dtype=torch.float32, device=device
        ),
        fp4_out=torch.full((cap, hidden // 2), BYTE_SENTINEL, dtype=torch.uint8, device=device),
        sf_out=torch.full((cap, hidden // 16), BYTE_SENTINEL, dtype=torch.uint8, device=device),
    )


def _run(scores, bias, hidden, global_scale, topk, scale, rows0, stages, pad_mask=None):
    s0, s1 = stages
    family_ops().noaux_tc_fp4_quantize_stage_out(
        scores,
        bias,
        hidden,
        global_scale,
        topk,
        scale,
        rows0,
        s0["topk_indices"],
        s0["topk_weights"],
        s0["fp4_out"],
        s0["sf_out"],
        s1["topk_indices"],
        s1["topk_weights"],
        s1["fp4_out"],
        s1["sf_out"],
        **({} if pad_mask is None else {"pad_mask": pad_mask}),
    )


def _assert_ids(idx, ref_idx):
    # Tolerance: exact. The selection key is score + bias, one fp32 add of the same inputs in the kernel and in
    # noaux_tc_op, so the keys are equal bit for bit and the order between them is the same; the planted ties are exact
    # ties, which both break by the lower expert index.
    assert torch.equal(idx, ref_idx)


def _assert_weights(w, ref_w):
    # Tolerance: atol=0, rtol=2**-20. A weight is a selected score over the sum of the topk (<= 8) selected scores,
    # times the routed scale: the selected scores are the largest of their row (positive here), so the sum does not
    # cancel; summing them in another order moves it by at most 7 fp32 roundings (7 * 2**-24 relative), the division
    # adds one rounding (2**-24) and the scale (2.0) is exact: under 2**-20 relative.
    assert_close_to_reference(w, ref_w, atol=0.0, rtol=2.0**-20, what="topk weights")


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _assert_nvfp4(fp4, sf, ref_fp4, ref_sf):
    """NVFP4 data and its 16-element E4M3 block scales (linear layout), against fp4_quantize's."""
    scale = sf.view(torch.float8_e4m3fn).float()
    ref_scale = ref_sf.view(torch.float8_e4m3fn).float()
    # Tolerance (block scales): atol=2**-9, rtol=2**-3 (one E4M3 code). Both compute amax (exact) times the global
    # scale over 6 in fp32 and round it to E4M3; fp32 ulps of difference in that product move the rounding by at most
    # one code (3 mantissa bits: 2**-3 relative; 2**-9 is the subnormal step).
    assert_close_to_reference(scale, ref_scale, atol=2.0**-9, rtol=2.0**-3, what="block scales")
    grid = torch.tensor(_E2M1, device=fp4.device)

    def values(packed):  # E2M1 codes, the low nibble first
        return grid[
            torch.stack([packed & 0xF, packed >> 4], -1)
            .reshape(packed.shape[0], 2 * packed.shape[1])
            .long()
        ]

    unit = ref_scale.clamp_min(2.0**-9).repeat_interleave(16, 1)
    # Both sides dequantized at their own block scale, in units of the reference's: a block whose scale is 0 (an
    # all-zero block) holds no value whatever codes it carries.
    got = values(fp4) * scale.repeat_interleave(16, 1) / unit
    want = values(ref_fp4) * ref_scale.repeat_interleave(16, 1) / unit
    # Tolerance (data), in units of the reference's block scale: atol=0.5, rtol=0.375 (one E2M1 code step). The grid
    # steps are 0.5 below 2, 1 from 2 to 4 and 2 from 4 to 6; an element whose fp32 scaled value sits at a rounding
    # boundary may round to the neighbouring code (0.5 + 0.375 * |v| covers each step at its lower end), and a block
    # scale one E4M3 code apart rescales the element by at most 2**-3, which stays inside that step. A wrong nibble
    # order, block or scale moves elements by several steps.
    assert_close_to_reference(got, want, atol=0.5, rtol=0.375, what="nvfp4 data")


def _check_stage(stage, ref, token_rows, topk):
    ref_idx, ref_w, ref_fp4, ref_sf = ref
    n = token_rows.stop - token_rows.start
    idx, w = stage["topk_indices"], stage["topk_weights"]
    _assert_ids(idx[:n, :topk], ref_idx[token_rows])
    _assert_weights(w[:n, :topk], ref_w[token_rows])
    _assert_nvfp4(
        stage["fp4_out"][:n], stage["sf_out"][:n], ref_fp4[token_rows], ref_sf[token_rows]
    )
    # Tolerance: exact for every row and column past the live ones (-1 / +0.0 fills and untouched sentinels).
    assert bool((idx[n:, :topk] == -1).all())
    assert bool((w[n:, :topk] == 0).all()) and not bool(torch.signbit(w[n:, :topk]).any())
    assert bool((idx[:, topk:] == IDX_SENTINEL).all())
    assert bool((w[:, topk:] == WEIGHT_SENTINEL).all())
    assert bool((stage["fp4_out"][n:] == BYTE_SENTINEL).all())
    assert bool((stage["sf_out"][n:] == BYTE_SENTINEL).all())


def _inputs(num_tokens, num_experts, hidden_size, seed, ties):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn(num_tokens, num_experts, generator=gen, device="cuda", dtype=torch.float32)
    bias = 0.1 * torch.randn(num_experts, generator=gen, device="cuda", dtype=torch.float32)
    if ties:
        scores[:, ::3] = scores[:, :1]
        bias.zero_()
    hidden = (4 * torch.randn(num_tokens, hidden_size, generator=gen, device="cuda")).to(
        torch.bfloat16
    )
    if num_tokens > 0:
        hidden[0, :32] = 0
        hidden[-1, 16:48] = torch.finfo(torch.bfloat16).tiny
    global_scale = torch.tensor([448.0 * 6.0 / 12.5], device="cuda", dtype=torch.float32)
    return scores, bias, hidden, global_scale


#: (num_experts, topk, num_tokens, split, ties): tied scores at every geometry, plus one untied case.
STAGE_OUT_CASES = [
    (num_experts, topk, num_tokens, split, True)
    for num_experts, topk in ((256, 8),)
    for num_tokens in (1, 192, 384)
    for split in ("half", "all_first")
] + [(128, 8, 47, "half", False)]


@pytest.mark.parametrize("num_experts,topk,num_tokens,split,ties", STAGE_OUT_CASES)
def test_stage_out_matches_separate_ops(num_experts, topk, num_tokens, split, ties):
    hidden_size, scale = 6144, 2.0
    scores, bias, hidden, global_scale = _inputs(
        num_tokens, num_experts, hidden_size, num_tokens, ties
    )
    rows0 = {"half": (num_tokens + 1) // 2, "all_first": num_tokens, "all_second": 0}[split]
    stages = (
        _stage(rows0 + 5, topk, hidden_size, 0, "cuda"),
        _stage(num_tokens - rows0 + 3, topk, hidden_size, 2, "cuda"),
    )
    _run(scores, bias, hidden, global_scale, topk, scale, rows0, stages)
    ref = _reference(scores, bias, hidden, global_scale, topk, scale)
    _check_stage(stages[0], ref, range(0, rows0), topk)
    _check_stage(stages[1], ref, range(rows0, num_tokens), topk)


def _pad_mask(num_tokens, pattern):
    rows = torch.arange(num_tokens, device="cuda")
    masked = {
        "none": rows < 0,
        "every_third": rows % 3 == 1,
        "all": rows >= 0,
        "tail": rows >= num_tokens - 5,
    }[pattern]
    return masked.to(torch.uint8)


@pytest.mark.parametrize("num_tokens", [1, 192])
@pytest.mark.parametrize("split", ["half"])
@pytest.mark.parametrize("pattern", ["every_third", "tail"])
def test_pad_mask_rows_take_the_tail_values(num_tokens, split, pattern):
    topk, hidden_size = 4, 6144
    scores, bias, hidden, global_scale = _inputs(num_tokens, 128, hidden_size, 11, False)
    rows0 = {"half": num_tokens // 2, "all_first": num_tokens, "all_second": 0}[split]
    pad_mask = _pad_mask(num_tokens, pattern)
    plain = (_stage(256, topk, hidden_size, 1, "cuda"), _stage(256, topk, hidden_size, 1, "cuda"))
    masked = (_stage(256, topk, hidden_size, 1, "cuda"), _stage(256, topk, hidden_size, 1, "cuda"))
    _run(scores, bias, hidden, global_scale, topk, 2.0, rows0, plain)
    _run(scores, bias, hidden, global_scale, topk, 2.0, rows0, masked, pad_mask=pad_mask)
    torch.cuda.synchronize()
    pad = pad_mask.bool()
    for p, m, tokens in zip(plain, masked, (slice(0, rows0), slice(rows0, num_tokens))):
        n, row_pad = tokens.stop - tokens.start, pad[tokens]
        # The mask changes only the routing of masked rows: the data and the live rows' routing are the unmasked
        # run's, within the tolerances of _assert_nvfp4, _assert_ids and _assert_weights.
        _assert_nvfp4(m["fp4_out"][:n], m["sf_out"][:n], p["fp4_out"][:n], p["sf_out"][:n])
        for key in ("fp4_out", "sf_out"):
            assert torch.equal(
                m[key][n:], p[key][n:]
            )  # rows past the live ones: untouched sentinels, exact
        idx, w = m["topk_indices"][:n], m["topk_weights"][:n]
        _assert_ids(idx[~row_pad], p["topk_indices"][:n][~row_pad])
        _assert_weights(w[~row_pad], p["topk_weights"][:n][~row_pad])
        assert bool((idx[row_pad][:, :topk] == -1).all())
        assert bool((w[row_pad][:, :topk] == 0).all())
        assert not bool(torch.signbit(w[row_pad][:, :topk]).any())
        assert bool((idx[row_pad][:, topk:] == IDX_SENTINEL).all())
        assert bool((w[row_pad][:, topk:] == WEIGHT_SENTINEL).all())
        assert torch.equal(m["topk_indices"][n:], p["topk_indices"][n:])
        assert torch.equal(m["topk_weights"][n:], p["topk_weights"][n:])


# noaux_tc_route_stage_out: the route-only stage against the fused stage's ids and weights
HIDDEN = 64


def _route_inputs(num_tokens, num_experts, seed, ties):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    scores = torch.randn(num_tokens, num_experts, generator=gen, device="cuda", dtype=torch.float32)
    bias = 0.1 * torch.randn(num_experts, generator=gen, device="cuda", dtype=torch.float32)
    if ties:
        scores[:, ::3] = scores[:, :1]
        bias.zero_()
    return scores, bias


def _ids_weights(cap_idx, cap_w, topk, extra_cols):
    return (
        torch.full((cap_idx, topk + extra_cols), IDX_SENTINEL, dtype=torch.int32, device="cuda"),
        torch.full((cap_w, topk + extra_cols), WEIGHT_SENTINEL, dtype=torch.float32, device="cuda"),
    )


def _fused(scores, bias, topk, scale, idx, w, pad_mask=None):
    num_tokens = scores.shape[0]
    hidden = torch.zeros(num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    gs = torch.ones(1, device="cuda")
    fp4 = torch.empty(max(num_tokens, 1), HIDDEN // 2, dtype=torch.uint8, device="cuda")
    sf = torch.empty(max(num_tokens, 1), HIDDEN // 16, dtype=torch.uint8, device="cuda")
    e = (
        torch.empty(0, topk, dtype=torch.int32, device="cuda"),
        torch.empty(0, topk, dtype=torch.float32, device="cuda"),
        torch.empty(0, HIDDEN // 2, dtype=torch.uint8, device="cuda"),
        torch.empty(0, HIDDEN // 16, dtype=torch.uint8, device="cuda"),
    )
    family_ops().noaux_tc_fp4_quantize_stage_out(
        scores,
        bias,
        hidden,
        gs,
        topk,
        scale,
        num_tokens,
        idx,
        w[:, :topk],
        fp4,
        sf,
        *e,
        **({} if pad_mask is None else {"pad_mask": pad_mask}),
    )


def _route(scores, bias, topk, scale, idx, w, pad_mask=None):
    family_ops().noaux_tc_route_stage_out(
        scores,
        bias,
        topk,
        scale,
        idx,
        w[:, :topk],
        **({} if pad_mask is None else {"pad_mask": pad_mask}),
    )


def _assert_same(a, b):
    """Ids and weights within the tolerances of _assert_ids and _assert_weights (sentinels and fills compare equal)."""
    _assert_ids(a[0], b[0])
    _assert_weights(a[1], b[1])


@pytest.mark.parametrize("num_experts,topk", [(256, 8)])
@pytest.mark.parametrize("num_tokens", [0, 1, 47, 4100])
@pytest.mark.parametrize("cap_extra", [5])
def test_route_stage_matches_the_fused_stage(num_experts, topk, num_tokens, cap_extra):
    ties = num_tokens == 47  # tied scores at one interior row count
    scores, bias = _route_inputs(num_tokens, num_experts, num_tokens + cap_extra, ties)
    cap = num_tokens + cap_extra
    fused, routed = _ids_weights(cap, cap + 3, topk, 2), _ids_weights(cap, cap + 3, topk, 2)
    _fused(scores, bias, topk, 2.0, *fused)
    _route(scores, bias, topk, 2.0, *routed)
    _assert_same(fused, routed)
    assert bool((routed[0][:, topk:] == IDX_SENTINEL).all())
    assert bool((routed[1][:, topk:] == WEIGHT_SENTINEL).all())
    assert bool((routed[0][num_tokens:, :topk] == -1).all())
    assert bool((routed[1][num_tokens:, :topk] == 0).all())
    assert not bool(torch.signbit(routed[1][num_tokens:, :topk]).any())
