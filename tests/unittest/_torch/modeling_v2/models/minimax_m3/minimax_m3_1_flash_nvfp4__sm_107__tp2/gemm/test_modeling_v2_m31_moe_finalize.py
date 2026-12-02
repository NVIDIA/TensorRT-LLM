# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for this target's MoE finalize entry (m31_moe_finalize): the native finalize at each work split by rows,
and the Triton kernel it falls back to, every cell against the runner-order reference within BF16 rounding (dropped
slots and padded FC2 rows included). (The entry lives in ops/moe; the test sits with the projections' because the CI
lists name this target's test directories one by one.)"""

import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2._native import NoTarget

try:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.m3_moe_finalize import (  # noqa: E501
        m3_moe_finalize,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.moe.m31_moe_finalize import (  # noqa: E501
        m31_moe_finalize as op,
    )
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__tp2.ops.moe.m31_moe_finalize import (  # noqa: E501
        native_takes,
    )
except NoTarget as exc:
    pytest.skip(str(exc), allow_module_level=True)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


def _parts(rows: int, top_k: int, hidden: int, seed: int, pad: int = 128):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = rows * top_k
    fc2 = torch.randn((n + pad, hidden), device="cuda", generator=g).to(torch.bfloat16)
    perm = torch.randperm(n, device="cuda", generator=g).to(torch.int32).reshape(rows, top_k)
    drop = torch.rand((rows, top_k), device="cuda", generator=g) < 0.02
    perm = torch.where(drop, torch.full_like(perm, -1), perm).contiguous()
    scales = torch.rand((rows, top_k), device="cuda", generator=g).to(torch.bfloat16)
    shared = torch.randn((rows, hidden), device="cuda", generator=g).to(torch.bfloat16)
    return fc2, scales, perm, shared


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    spec = cell.spec
    fc2, scales, perm, shared = _parts(
        spec["rows"], spec["top_k"], spec["hidden"], zlib.crc32(cell.why.encode())
    )
    assert native_takes(fc2, scales, perm, shared), "the native finalize is not built here"
    ref = op.reference(fc2, scales, perm, shared)
    with validating(op):
        out = op(fc2, scales, perm, shared)
    # Tolerance: element_ulp=4, rms_ulp=0.5 (units of 2^-8 of each row's largest magnitude): the BF16 x BF16 products
    # are exact in fp32; the k weighted rows are summed in fp32 and rounded to BF16, then the shared row is added with a
    # second BF16 rounding. A kernel whose fp32 order differs from the reference's moves each sum by at most k * 2^-24
    # of the row scale, which can move each of the two roundings by one ulp of the element (up to 2^-7 relative, two
    # units each). A dropped or misrouted row is a whole term (tens of units).
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=0.5)
    # The fallback kernel (operands the native op does not take), same tolerance.
    triton = m3_moe_finalize(fc2, scales, perm, shared.clone())
    assert_within_ulp(triton, ref, element_ulp=4.0, rms_ulp=0.5)
