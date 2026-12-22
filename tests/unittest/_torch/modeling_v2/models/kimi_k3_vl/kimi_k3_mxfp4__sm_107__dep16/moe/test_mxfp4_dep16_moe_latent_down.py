# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the latent down projection with the MXFP8 quantization on its cells: the quantized latent against the
FP32 reference, and the mix_latent consumer build bit-identical to the plain build on a ready input."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.moe.k3_latent_down import (  # noqa: E501, E402
    HIDDEN,
    LATENT,
    SF_VEC,
    k3_moe_latent_down,
)

__extra_import_path__ = ["../../../..", "."]
from _moe_inputs import assert_mxfp8_close, generator, sm107  # noqa: E402
from _validating import validating  # noqa: E402

pytestmark = sm107()


def _run(h, w, slot_wait):
    m = h.shape[0]
    x = torch.empty(m, LATENT, dtype=torch.float8_e4m3fn, device="cuda")
    x_sf = torch.empty(m, LATENT // SF_VEC, dtype=torch.uint8, device="cuda")
    with validating(k3_moe_latent_down):
        return k3_moe_latent_down(h, w, x, x_sf, slot_wait)


@pytest.mark.parametrize(
    "cell", k3_moe_latent_down.CELLS, ids=[c.why[:40] for c in k3_moe_latent_down.CELLS]
)
def test_latent_down_cells(cell) -> None:
    rows, slot_wait = cell.spec["rows"], cell.spec["slot_wait"]
    gen = generator(zlib.crc32(cell.why.encode()))
    h = torch.randn(rows, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
    w = (torch.randn(LATENT, HIDDEN, generator=gen, device="cuda") * 0.02).to(torch.bfloat16)
    q, sf = _run(h, w, slot_wait)
    ref_q, ref_sf = k3_moe_latent_down.reference(h, w, q, sf, slot_wait)
    assert not bool((q.view(torch.uint8) == 0x80).any()), "E4M3 -0 is stored as +0"
    from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul

    with true_fp32_matmul():
        y = (h.float() @ w.float().t()).to(torch.bfloat16).float()
    assert_mxfp8_close(q, sf, y, "latent down")
    # The reference quantization of the same BF16 rows: every block on the same scale or a neighbour.
    assert (sf.int() - ref_sf.int()).abs().max().item() <= 1
    if slot_wait:
        plain_q, plain_sf = _run(h, w, False)
        assert torch.equal(q.view(torch.uint8), plain_q.view(torch.uint8)) and torch.equal(
            sf, plain_sf
        ), "the mix_latent consumer build differs from the plain build on a ready input"
