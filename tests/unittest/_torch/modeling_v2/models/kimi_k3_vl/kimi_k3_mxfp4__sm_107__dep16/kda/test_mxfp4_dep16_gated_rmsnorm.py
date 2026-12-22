# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test of the KDA prefill output gate: every cell of ``gated_rmsnorm.CELLS`` at 96 heads, the gate read as the
column slice of the [q | k | v | g] GEMM output the KDA layer passes, against the op's FP32 reference."""

import zlib

import pytest
import torch

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16.ops.kda.gated_rmsnorm import (  # noqa: E501, E402
    HEAD_DIM,
    HEADS,
    gated_rmsnorm,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402

D, H = HEAD_DIM, HEADS
EPS = 1e-5


def _driven_here() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}" in {arch.value for arch in gated_rmsnorm.ARCHS}


pytestmark = pytest.mark.skipif(not _driven_here(), reason="gated_rmsnorm.ARCHS")


@pytest.mark.parametrize("cell", gated_rmsnorm.CELLS, ids=[c.why for c in gated_rmsnorm.CELLS])
@torch.no_grad()
def test_certified_cells(cell) -> None:
    spec = cell.spec
    tokens = spec["tokens"]
    gen = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(tokens * H, D, device="cuda", generator=gen).to(torch.bfloat16)
    if spec["gate"] == "qkvg_slice":
        qkvg = torch.randn(tokens, 4 * H * D, device="cuda", generator=gen).to(torch.bfloat16)
        z = qkvg[:, 3 * H * D :].view(tokens, H, D)
    else:
        z = torch.randn(tokens, H, D, device="cuda", generator=gen).to(torch.bfloat16)
    weight = (1.0 + 0.2 * torch.randn(D, device="cuda", generator=gen)).to(
        getattr(torch, spec["weight_dtype"])
    )
    out = torch.empty_like(x) if spec["out"] else None
    with validating(gated_rmsnorm):
        got = gated_rmsnorm(x, z, weight, EPS, out)
    if out is not None:
        assert got.data_ptr() == out.data_ptr()
    ref = gated_rmsnorm.reference(x, z, weight, EPS)
    # One BF16 rounding on both sides; the fast sigmoid and the FP32 sum order move a few results by one ulp.
    assert_within_ulp(got, ref, element_ulp=2, rms_ulp=0.25)
