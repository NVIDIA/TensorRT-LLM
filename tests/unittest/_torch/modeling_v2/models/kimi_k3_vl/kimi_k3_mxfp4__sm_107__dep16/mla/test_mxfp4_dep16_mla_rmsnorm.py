# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decode chain's q_a / kv_a RMSNorm (``ops/mla/mla_rmsnorm``) over its cells, with ready inputs: against the
op's fp32 reference, and bit for bit against the catalog ``flashinfer_rmsnorm`` the stock path runs (the FGS build
keeps FlashInfer's reduction order; only the sign of a zero may differ)."""

import pytest
import torch
from _mla_dep16_inputs import QKV_A, bits, driven_here, generator, no_sentinel

from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_rmsnorm import flashinfer_rmsnorm
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.mla.mla_rmsnorm import (  # noqa: E501
    mla_rmsnorm,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402

pytestmark = pytest.mark.skipif(not driven_here(mla_rmsnorm), reason="mla_rmsnorm.ARCHS")

EPS = 1e-5


@pytest.mark.parametrize("cell", mla_rmsnorm.CELLS, ids=[c.why for c in mla_rmsnorm.CELLS])
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    gen = generator(cell.why)
    rows, width, column = spec["rows"], spec["width"], spec["column"]
    qkv_a = no_sentinel(torch.randn(rows, QKV_A, generator=gen, device="cuda").to(torch.bfloat16))
    x = qkv_a[:, column : column + width]
    weight = (1.0 + 0.2 * torch.randn(width, generator=gen, device="cuda")).to(torch.bfloat16)
    out = torch.full((rows, width), -0.0, dtype=torch.bfloat16, device="cuda")
    with validating(mla_rmsnorm):
        got = mla_rmsnorm(x, weight, out, EPS)
    assert got.data_ptr() == out.data_ptr()
    stock = flashinfer_rmsnorm(x, weight, EPS)
    zero = stock == 0
    assert torch.equal(bits(got)[~zero], bits(stock)[~zero])
    assert bool((got[zero] == 0).all())
    assert not bool((bits(got) == -32768).any()), "the producer build stored the -0.0 sentinel"
    ref = mla_rmsnorm.reference(x, weight, torch.empty_like(out), EPS)
    # One bf16 rounding on both sides; the fp32 sums differ in order only.
    assert_within_ulp(got, ref, element_ulp=2, rms_ulp=0.25)
