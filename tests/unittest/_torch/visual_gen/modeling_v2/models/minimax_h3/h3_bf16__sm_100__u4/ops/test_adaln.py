# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u4.ops import (
    adaln,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
def test_u4_adaln_fp32_in_contract_and_cpu_reference() -> None:
    x_f32 = torch.randn(1, 8, 16, dtype=torch.float32)
    w = torch.ones(16, dtype=torch.bfloat16)
    mod = torch.zeros(2, 6 * 16, dtype=torch.bfloat16)
    idx = torch.zeros(8, dtype=torch.long)
    adaln.norm_mod_fp32_in.is_valid(x_f32, w, mod, idx, 1e-5, 1, 0)
    with pytest.raises(AssertionError):
        adaln.norm_mod_fp32_in.is_valid(x_f32.to(torch.bfloat16), w, mod, idx, 1e-5, 1, 0)
    x_bf16, norm_out = adaln.norm_mod_fp32_in.reference(x_f32, w, mod, idx, 1e-5, 1, 0)
    assert x_bf16.dtype == torch.bfloat16 and norm_out.shape == x_f32.shape


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", adaln.norm_mod.CELLS, ids=lambda c: c.why)
def test_u4_adaln_cells_cuda(cell) -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda")
    hidden, batch = cell.spec["hidden"], cell.spec["batch"]
    tokens = 64
    x = torch.randn(1, tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.2
    x_f32 = torch.randn(1, tokens, hidden, device=dev, dtype=torch.float32) * 0.2
    a = torch.randn(1, tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.2
    w = torch.ones(hidden, device=dev, dtype=torch.bfloat16)
    mod6 = torch.randn(batch, 6 * hidden, device=dev, dtype=torch.bfloat16) * 0.05
    mod2 = torch.randn(batch, 2 * hidden, device=dev, dtype=torch.bfloat16) * 0.05
    gate = torch.randn(batch, hidden, device=dev, dtype=torch.bfloat16) * 0.05
    idx = torch.arange(tokens, device=dev, dtype=torch.long) % batch

    adaln.norm_mod.is_valid(x, w, mod6, idx, 1e-5, 1, 0)
    torch.testing.assert_close(
        adaln.norm_mod(x, w, mod6, idx, 1e-5, 1, 0).float(),
        adaln.norm_mod.reference(x, w, mod6, idx, 1e-5, 1, 0).float(),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

    adaln.norm_mod_fp32_in.is_valid(x_f32, w, mod6, idx, 1e-5, 1, 0)
    xb, no = adaln.norm_mod_fp32_in(x_f32, w, mod6, idx, 1e-5, 1, 0)
    xbr, nr = adaln.norm_mod_fp32_in.reference(x_f32, w, mod6, idx, 1e-5, 1, 0)
    assert torch.equal(xb, xbr)
    torch.testing.assert_close(no.float(), nr.float(), atol=2.5e-2, rtol=2.5e-2)

    static_buf = torch.randn(1, tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.2
    video_f32 = torch.randn(1, 32, hidden, device=dev, dtype=torch.float32) * 0.2
    audio_f32 = torch.randn(1, 16, hidden, device=dev, dtype=torch.float32) * 0.2
    adaln.norm_mod_pack_fp32.is_valid(
        static_buf, video_f32, audio_f32, 0, 32, 32, 48, w, mod6, idx, 1e-5, 1, 0
    )
    px, pn = adaln.norm_mod_pack_fp32(
        static_buf, video_f32, audio_f32, 0, 32, 32, 48, w, mod6, idx, 1e-5, 1, 0
    )
    pxr, pnr = adaln.norm_mod_pack_fp32.reference(
        static_buf, video_f32, audio_f32, 0, 32, 32, 48, w, mod6, idx, 1e-5, 1, 0
    )
    assert torch.equal(px, pxr)
    torch.testing.assert_close(pn.float(), pnr.float(), atol=2.5e-2, rtol=2.5e-2)

    xn, yn = adaln.gate_res_norm_mod(x, a, w, mod6, idx, 1e-5, 2, 4, 3)
    xnr, ynr = adaln.gate_res_norm_mod.reference(x, a, w, mod6, idx, 1e-5, 2, 4, 3)
    torch.testing.assert_close(xn.float(), xnr.float(), atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(yn.float(), ynr.float(), atol=2.5e-2, rtol=2.5e-2)

    ex, ey = adaln.gate_res_norm_mod_ext(x, a, gate, w, mod6, idx, 1e-5, 1, 0)
    exr, eyr = adaln.gate_res_norm_mod_ext.reference(x, a, gate, w, mod6, idx, 1e-5, 1, 0)
    torch.testing.assert_close(ex.float(), exr.float(), atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(ey.float(), eyr.float(), atol=2.5e-2, rtol=2.5e-2)

    torch.testing.assert_close(
        adaln.gate_res_norm_mod_final(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0).float(),
        adaln.gate_res_norm_mod_final.reference(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0).float(),
        atol=2.5e-2,
        rtol=2.5e-2,
    )

    torch.testing.assert_close(
        adaln.gate_res_norm_mod_final_fp32(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0).float(),
        adaln.gate_res_norm_mod_final_fp32.reference(
            x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0
        ).float(),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
