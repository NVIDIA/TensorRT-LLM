# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU reference test for `gdn_in_proj_conv__verify` across Qwen3.8 and Qwen4 geometries."""

from __future__ import annotations

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.gemm.low_m_bf16_mm__decode import (
    low_m_bf16_mm,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_token_major__verify import (  # noqa: E501
    causal_conv1d_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_in_proj_conv__verify import (
    fused_tactic,
    gdn_in_proj_conv,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401 — path above; fixture by name

assert torch.cuda.is_available(), "the Gated-DeltaNet verify entry requires a CUDA device"

DEV = torch.device("cuda")


def _ipc_operands(n: int, p: int, seed: int, geom: tuple[int, int, int] = (2560, 4128, 2560)):
    """A verify step's rows, input projection, conv taps, strided conv pool and snapshots."""
    conv_dim, n_out, k_in = geom
    g = torch.Generator(device=DEV).manual_seed(seed)
    rows = n * p
    x = (0.5 * torch.randn(rows, k_in, device=DEV, generator=g)).to(torch.bfloat16)
    w = (0.03 * torch.randn(n_out, k_in, device=DEV, generator=g)).to(torch.bfloat16)
    cw = (0.4 * torch.randn(conv_dim, 4, device=DEV, generator=g)).to(torch.bfloat16)
    page = torch.randn(9, 3, conv_dim, 3, device=DEV, generator=g).to(torch.bfloat16)
    slots = torch.tensor([7 - 2 * i for i in range(n)], dtype=torch.int32, device=DEV)
    win = torch.randn(8, p, conv_dim, 3, device=DEV, generator=g).to(torch.bfloat16)
    wrows = torch.tensor([i + 1 for i in range(n)], dtype=torch.int32, device=DEV)
    return x, w, cw, page, slots, win, wrows


@pytest.mark.parametrize(
    "cell",
    gdn_in_proj_conv.CELLS,
    ids=[f"{type(gdn_in_proj_conv).__name__}-{i}" for i in range(len(gdn_in_proj_conv.CELLS))],
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — fixture by name
    """Every certified cell of `gdn_in_proj_conv` matches the two-launch chain and fp32 reference."""
    certifying(gdn_in_proj_conv)
    n, p = cell.spec["requests"], cell.spec["p"]
    geom = cell.spec.get("geom", (2560, 4128, 2560))
    conv_dim, n_out, k_in = geom
    x, w, cw, page, slots, win, wrows = _ipc_operands(n, p, zlib.crc32(cell.why.encode()), geom)
    tac = fused_tactic(n * p, n_out, k_in)
    assert tac is not None

    def two_launch(x_in, page_in, win_in):
        proj_out = low_m_bf16_mm(x_in, w.t(), True)
        conv_out = causal_conv1d_token_major(
            proj_out[:, :conv_dim], n, page_in[:, 1], cw, slots, win_in, wrows, -1, True, True
        )
        return proj_out, conv_out

    page_ref, win_ref = page.clone(), win.clone()
    proj_ref, conv_ref = two_launch(x, page_ref, win_ref)
    page_new, win_new = page.clone(), win.clone()
    proj, conv = gdn_in_proj_conv(
        x, w.t(), cw, page_new[:, 1], slots, win_new, wrows, -1, p, tac, True
    )
    torch.cuda.synchronize()
    for got, want, what in (
        (proj, proj_ref, "projection"),
        (conv, conv_ref, "conv"),
        (win_new, win_ref, "snapshots"),
        (page_new, page_ref, "pool page"),
    ):
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), what
    rp, rc = gdn_in_proj_conv.reference(
        x, w.t(), cw, page.clone()[:, 1], slots, win.clone(), wrows, -1, p, tac, True
    )
    torch.testing.assert_close(proj.float(), rp.float(), atol=0.06, rtol=0.02)
    torch.testing.assert_close(conv.float(), rc.float(), atol=0.06, rtol=0.02)
