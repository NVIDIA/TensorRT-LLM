# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the gdn_post_conv entry (TP4 shape: 4 key / 12 value heads of 128) against the fp64 reference, and
of the channel-last conv output it reads in place."""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.gdn_post_conv import (
    gdn_post_conv,
)
from tensorrt_llm._utils import get_sm_version

pytestmark = pytest.mark.skipif(get_sm_version() != 120, reason="certified on sm_120")

DEV = "cuda"
H, K, HV, V = 4, 128, 12, 128
QKV = 2 * H * K + HV * V


def _inputs(cell, seed=0):
    s = cell.spec
    t = s["tokens"]
    g = torch.Generator(device=DEV).manual_seed(seed + t)

    def rnd(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, generator=g, device=DEV) * scale).to(dtype)

    conv = rnd(t, QKV)  # token-major; the op reads its channel-last view
    if s["wide_ab"]:
        wide = rnd(t, 2 * HV + 16)
        a, b = wide[:, :HV], wide[:, HV : 2 * HV]
    else:
        a, b = rnd(t, HV), rnd(t, HV)
    A_log = (torch.rand(HV, generator=g, device=DEV) * 2).float().log().to(torch.bfloat16)
    dt_bias = rnd(HV, scale=0.5)
    return conv, a, b, A_log, dt_bias


@pytest.mark.parametrize("cell", gdn_post_conv.CELLS, ids=lambda c: c.why)
def test_post_conv_matches_reference(cell):
    conv, a, b, A_log, dt_bias = _inputs(cell)
    args = (conv.t(), a, b, A_log, dt_bias, H, K, HV, V)
    gdn_post_conv.is_valid(*args)
    got = gdn_post_conv(*args)
    want = gdn_post_conv.reference(*args)
    shapes = (
        [(1, conv.shape[0], H, K)] * 2 + [(1, conv.shape[0], HV, V)] + [(1, conv.shape[0], HV)] * 2
    )
    for name, g, w, shape in zip(("q", "k", "v", "alpha", "beta"), got, want, shapes):
        assert tuple(g.shape) == shape and g.is_contiguous(), name
        torch.testing.assert_close(
            g.double(), w, rtol=1e-2, atol=1e-2, msg=lambda m, n=name: f"{n}: {m}"
        )
    assert got[3].dtype == got[4].dtype == torch.float32
    # v is a copy of the conv output.
    assert torch.equal(got[2].reshape(-1, HV * V), conv[:, 2 * H * K :])


def test_post_conv_reads_a_strided_channel_last_view():
    """The conv output is the transpose of a token-major buffer that has padding columns: only the strides differ
    from the packed case, so the result must be identical."""
    cell = gdn_post_conv.CELLS[2]
    conv, a, b, A_log, dt_bias = _inputs(cell)
    padded = torch.full((conv.shape[0], QKV + 24), 5.0, device=DEV, dtype=torch.bfloat16)
    padded[:, :QKV] = conv
    view = padded[:, :QKV].t()
    assert view.stride(0) == 1 and view.stride(1) == QKV + 24
    plain = gdn_post_conv(conv.t(), a, b, A_log, dt_bias, H, K, HV, V)
    strided = gdn_post_conv(view, a, b, A_log, dt_bias, H, K, HV, V)
    for p, s in zip(plain, strided):
        assert torch.equal(p, s)
