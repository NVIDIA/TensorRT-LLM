# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# FORKED_FROM: tests/unittest/_torch/moe/megamoe_local/test_megamoe_route_quant_fold.py@0d95ec46cc  # noqa: E501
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
"""The route-quant fold's per-warp routing and quantization (``megamoe_route_quant_fold``) against the seat op.

The GPU cases run ``RouteQuantFoldProbe`` (the token communication's device code, one warp per row) and
the family library's ``noaux_tc_fp4_quantize_stage_out`` on the same inputs and require equal bytes: ids, weights
(FP32 bits), E2M1 rows, scale rows and the padded tail.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.fork import (
    megamoe_route_quant_fold as fold,
)

H = 3072
E = fold.RQ_FOLD_EXPERTS


def test_scaling_factor_as_short_float():
    assert fold.scaling_factor_as_short_float(1.0) == 0x3F800000
    assert fold.scaling_factor_as_short_float(2.5) == 0x40200000
    assert fold.scaling_factor_as_short_float(1.0 / 3.0) is None
    assert fold.scaling_factor_as_short_float(-1.0) is None
    assert fold.scaling_factor_as_short_float(2.0**21) is None
    assert fold.scaling_factor_as_short_float(2.0**20) is not None
    assert fold.scaling_factor_as_short_float(2.0**-21) is None


def _gpu():
    if not torch.cuda.is_available():
        return False
    from tensorrt_llm._utils import get_sm_version

    return 100 <= get_sm_version() < 110


def _stock(logits, bias, x, gs, topk, c, cap, pad):
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops

    rows = x.shape[0]
    dev = x.device
    idx = torch.full((cap, topk), 7, dtype=torch.int32, device=dev)
    w = torch.full((cap, topk), 7.0, device=dev)
    q = torch.zeros((cap, H // 2), dtype=torch.uint8, device=dev)
    s = torch.zeros((cap, H // 16), dtype=torch.uint8, device=dev)
    empty = (
        torch.empty((0, topk), dtype=torch.int32, device=dev),
        torch.empty((0, topk), device=dev),
        torch.empty((0, H // 2), dtype=torch.uint8, device=dev),
        torch.empty((0, H // 16), dtype=torch.uint8, device=dev),
    )
    kwargs = {} if pad is None else {"pad_mask": pad}
    family_ops().noaux_tc_fp4_quantize_stage_out(
        logits, bias, x, gs, topk, c, rows, idx, w, q, s, *empty, **kwargs
    )
    return idx, w, q[:rows], s[:rows]


def _cases(dev):
    g = torch.Generator(device=dev)
    g.manual_seed(1114)

    def rn(*shape, scale=1.0):
        return torch.randn(*shape, generator=g, device=dev) * scale

    mask = torch.tensor([(e % 32) < 8 or 16 <= (e % 32) < 24 for e in range(E)], device=dev)
    masked = torch.where(mask, torch.zeros(E, device=dev), torch.full((E,), -1.0e4, device=dev))
    rows = 64
    x = rn(rows, H).bfloat16()
    yield "random", rn(rows, E, scale=2.0), rn(E, scale=0.1), x, 1.0, None
    yield "masked_bias", rn(rows, E), masked, x, 1.0, None
    yield "fp64_factor", rn(rows, E), rn(E, scale=0.1), x, 1.0 / 3.0, None
    yield (
        "equal_scores",
        torch.full((rows, E), 0.75, device=dev),
        torch.zeros(E, device=dev),
        x,
        1.0,
        None,
    )
    yield (
        "all_same_rows",
        rn(1, E).repeat(rows, 1),
        rn(E, scale=0.1),
        rn(1, H).bfloat16().repeat(rows, 1),
        1.0,
        None,
    )
    nan_logits = rn(rows, E)
    nan_logits[::3, 9] = float("nan")
    nan_logits[1] = float("inf")
    yield "nan_inf_logits", nan_logits, rn(E, scale=0.1), x, 1.0, None
    only_two = torch.full((E,), float("-inf"), device=dev)
    only_two[:2] = 0.0
    yield "only_two_finite", rn(rows, E), only_two, x, 1.0, None
    tiny = torch.full((rows, E), -30.0, device=dev) + rn(rows, E, scale=0.01)
    yield "fp64_fallback", tiny, torch.zeros(E, device=dev), x, 1.0, None
    xa = rn(rows, H).bfloat16()
    xa[0] = 0
    xa[1, ::3] = float("inf")
    xa[2] = float("nan")
    xa[3] = torch.finfo(torch.bfloat16).max
    xa[4] = 1e-40
    yield "adversarial_x", rn(rows, E), rn(E, scale=0.1), xa, 1.0, None
    pad = torch.zeros(rows, dtype=torch.uint8, device=dev)
    pad[::4] = 1
    yield "pad_rows", rn(rows, E), masked, x, 1.0, pad


@pytest.mark.skipif(not _gpu(), reason="needs an SM10x GPU")
@pytest.mark.parametrize("case", range(10))
def test_probe_matches_seat_bitwise(case):
    dev = torch.device("cuda")
    name, logits, bias, x, c, pad = list(_cases(dev))[case]
    gs = torch.tensor([224.0], device=dev)
    cap = 96
    got = fold.route_quant_fold_probe(logits, bias, x, gs, 4, c, cap, pad)
    want = _stock(logits, bias, x, gs, 4, c, cap, pad)
    for label, a, b in zip(("ids", "weights", "fp4", "sf"), got, want):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), (
            name,
            label,
        )


@pytest.mark.skipif(not _gpu(), reason="needs an SM10x GPU")
def test_probe_detects_a_changed_input():
    dev = torch.device("cuda")
    _, logits, bias, x, c, _ = next(iter(_cases(dev)))
    gs = torch.tensor([224.0], device=dev)
    got = fold.route_quant_fold_probe(logits, bias, x, gs, 4, c, 64)
    changed = x.clone()
    changed.view(torch.int16)[0, 0] ^= 0x4000
    want = _stock(logits, bias, changed, gs, 4, c, 64, None)
    assert not torch.equal(got[2], want[2])
