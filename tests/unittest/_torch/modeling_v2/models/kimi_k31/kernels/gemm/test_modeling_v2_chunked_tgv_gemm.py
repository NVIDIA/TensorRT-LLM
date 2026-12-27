# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical reference checks and bitwise column-slice consistency for the chunked TGV GEMM.

cuBLAS may accumulate the same products in another order. Compare it numerically on every original battery
input except the four exact-cancellation pairs immediately before the final four spike pairs. Keep all
inputs in full-weight versus rank-slice bitwise checks of the same CuTe DSL kernel and chunk map.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.chunked_tgv_gemm import (
    kind_tiles,
    run_chunked_tgv,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.gemm.fused_a_gemm import k31_fused_a_gemm
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe.dsv3_router_gemm_op import (
    dsv3_router_gemm_op,
)

__extra_import_path__ = [".", "../..", "../../../.."]
from _bit_battery import bit_battery  # noqa: E402 — needs the path declared above
from _k31_utils import on_sm
from _validating import assert_within_ulp

assert torch.cuda.is_available(), "the chunked TGV GEMM requires a CUDA device"
pytestmark = on_sm(103)

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def chunked_tgv(x, kinds, cta_n=16, stages=12, pdl=True):
    """For each kind ``(weight [N, K] BF16, bounds, out_dtype)``: the kernel's ``[M, N]`` output, a column view of an
    output padded to whole 128-row weight tiles."""
    outs = [
        torch.empty(x.shape[0], kind_tiles(w.shape[0]) * 64, dtype=dtype, device=x.device)
        for w, _, dtype in kinds
    ]
    run_chunked_tgv(
        x,
        [(w, out, tuple(bounds)) for (w, bounds, _), out in zip(kinds, outs)],
        cta_n,
        stages,
        pdl,
    )
    return [out[:, : w.shape[0]] for (w, _, _), out in zip(kinds, outs)]


def _router(x, w):
    return dsv3_router_gemm_op(x, w.t())


def _latent(x, w):
    return k31_fused_a_gemm(x, w.t())


CERTIFIED = (
    ("router", 896, 7168, 64, (19, 38), "float32", 16, 12, _router),
    ("latent", 3584, 7168, 48, (28,), "bfloat16", 16, 12, _latent),
)
BATTERY = 20


@pytest.mark.parametrize(
    "name,n,k,m,bounds,dtype,cta_n,stages,ref_fn",
    CERTIFIED,
    ids=[f"{cell[0]}-m{cell[3]}-{len(cell[4]) + 1}chunks" for cell in CERTIFIED],
)
def test_certified_maps_are_bitwise(name, n, k, m, bounds, dtype, cta_n, stages, ref_fn) -> None:
    """Keep CuTe full/sliced outputs bitwise equal; compare cuBLAS within accumulation-order tolerances."""
    dt = DTYPES[dtype]
    bits = torch.int32 if dt == torch.float32 else torch.int16
    seed = m * 131 + n
    views = [(0, n)] + [(rank * n // 16, (rank + 1) * n // 16) for rank in (0, 7, 15)]
    element_ulp, rms_ulp = (256.0, 128.0) if dt == torch.float32 else (2.0, 0.5)
    for index, (inputs, weight) in enumerate(bit_battery(m, n, k, seed=seed, count=BATTERY)):
        (full,) = chunked_tgv(inputs, [(weight, bounds, dt)], cta_n, stages)
        is_cancellation = BATTERY - 8 <= index < BATTERY - 4
        reference = None if is_cancellation else ref_fn(inputs, weight)
        if reference is not None:
            assert_within_ulp(full, reference, element_ulp=element_ulp, rms_ulp=rms_ulp)
        for lo, hi in views[1:]:
            (out,) = chunked_tgv(inputs, [(weight[lo:hi], bounds, dt)], cta_n, stages)
            if reference is not None:
                assert_within_ulp(
                    out, reference[:, lo:hi], element_ulp=element_ulp, rms_ulp=rms_ulp
                )
            diff = int((out.view(bits) != full[:, lo:hi].view(bits)).sum())
            assert diff == 0, (
                f"{name} m={m} rows {lo}-{hi} battery input {index}: {diff} outputs differ"
            )
