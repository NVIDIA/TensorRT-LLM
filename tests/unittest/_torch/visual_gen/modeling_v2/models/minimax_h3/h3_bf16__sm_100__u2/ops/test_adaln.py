# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.h3_bf16__sm_100__u2.ops import (
    adaln,
)
from tensorrt_llm._utils import get_sm_version


def _is_sm100() -> bool:
    return torch.cuda.is_available() and get_sm_version() == 100


@pytest.mark.cpu_only
def test_u2_adaln_contracts_and_cpu_references() -> None:
    x = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    a = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    w = torch.ones(16, dtype=torch.bfloat16)
    mod = torch.randn(2, 6 * 16, dtype=torch.bfloat16) * 0.1
    idx = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)

    adaln.norm_mod.is_valid(x, w, mod, idx, 1e-6, 1, 0, out_dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        adaln.norm_mod.is_valid(x.float(), w, mod, idx, 1e-6, 1, 0)
    out_nm = adaln.norm_mod.reference(x, w, mod, idx, 1e-6, 1, 0)
    assert out_nm.shape == x.shape and torch.isfinite(out_nm).all()

    adaln.gate_res_norm_mod.is_valid(x, a, w, mod, idx, 1e-6, 2, 4, 3)
    with pytest.raises(AssertionError):
        adaln.gate_res_norm_mod.is_valid(x, a[:, :4, :], w, mod, idx, 1e-6, 2, 4, 3)
    x_new, norm_out = adaln.gate_res_norm_mod.reference(x, a, w, mod, idx, 1e-6, 2, 4, 3)
    assert x_new.shape == x.shape and norm_out.shape == x.shape


@pytest.mark.skipif(not _is_sm100(), reason="Requires SM100 CUDA")
@pytest.mark.parametrize("cell", adaln.norm_mod.CELLS, ids=lambda c: c.why)
def test_u2_adaln_cells_cuda(cell) -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda")
    hidden, batch = cell.spec["hidden"], cell.spec["batch"]
    tokens = 64
    x = torch.randn(1, tokens, hidden, device=dev, dtype=torch.bfloat16) * 0.2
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

    adaln.gate_res_norm_mod.is_valid(x, a, w, mod6, idx, 1e-5, 2, 4, 3)
    xn, yn = adaln.gate_res_norm_mod(x, a, w, mod6, idx, 1e-5, 2, 4, 3)
    xnr, ynr = adaln.gate_res_norm_mod.reference(x, a, w, mod6, idx, 1e-5, 2, 4, 3)
    torch.testing.assert_close(xn.float(), xnr.float(), atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(yn.float(), ynr.float(), atol=2.5e-2, rtol=2.5e-2)

    adaln.gate_res_norm_mod_ext.is_valid(x, a, gate, w, mod6, idx, 1e-5, 1, 0)
    ex, ey = adaln.gate_res_norm_mod_ext(x, a, gate, w, mod6, idx, 1e-5, 1, 0)
    exr, eyr = adaln.gate_res_norm_mod_ext.reference(x, a, gate, w, mod6, idx, 1e-5, 1, 0)
    torch.testing.assert_close(ex.float(), exr.float(), atol=2.5e-2, rtol=2.5e-2)
    torch.testing.assert_close(ey.float(), eyr.float(), atol=2.5e-2, rtol=2.5e-2)

    adaln.gate_res_norm_mod_final.is_valid(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0)
    torch.testing.assert_close(
        adaln.gate_res_norm_mod_final(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0).float(),
        adaln.gate_res_norm_mod_final.reference(x, a, gate, w, mod2, idx, idx, 1e-5, 1, 0).float(),
        atol=2.5e-2,
        rtol=2.5e-2,
    )
