# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tile-claim tests and SM107 GPU tests for `ml4_mx_gemv` and `ml4_mx_gemv_swiglu`."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm.locality import (  # noqa: E501
    LocalityMap,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm.ml4_mx_gemv import (  # noqa: E501
    ML4_PROJECTIONS,
    get_config,
    ml4_mx_gemv,
    ml4_mx_gemv_swiglu,
    prepare_ugpu_gemv_weight,
    serves,
    simulate_ugpu_tile_claim,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

_IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_requires_sm107 = pytest.mark.skipif(not _IS_SM107, reason="requires VR200/SM107")


def _input(m: int, k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda", generator=gen)
    exponents = torch.randint(-12, 13, (m, k // 128, 1), device="cuda", generator=gen)
    x.copy_(torch.ldexp(x.reshape(m, k // 128, 128).float(), exponents).reshape(m, k))
    x[0, :128] = 0
    return x.contiguous()


def _weights(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    w = _input(n, k, seed)
    return torch.ops.trtllm.fp8_quantize_1x128_packed_ue8m0(w, True)


@pytest.mark.cpu_only
def test_gemv_shapes_and_ugpu_tile_claim_bijection() -> None:
    """All ML4 TP4/TP8/TP16 shapes fit 212 VR200 SMs and die-local tile claim is bijective."""
    for name, (n, k) in ML4_PROJECTIONS.items():
        cfg = get_config(n, k, m=4)
        assert cfg is not None, f"missing config for {name}"
        assert (n // 128) * cfg[0] <= 212
        for m in (1, 4, 8):
            assert serves(n, k, m, x_bf16=True, ugpu=True), (name, m)

    for n_tiles in (4, 8, 12, 32, 48):
        half = n_tiles // 2
        for sched in (
            [0] * half + [1] * half,
            [0] * n_tiles,
            [1] * n_tiles,
            [0] * (half + 1) + [1] * (half - 1),
            [-1] * n_tiles,
        ):
            claimed = simulate_ugpu_tile_claim(sched, n_tiles)
            assert sorted(claimed) == list(range(n_tiles))
            eff = [d if d in (0, 1) else (i & 1) for i, d in enumerate(sched)]
            hits = sum(
                1
                for d, tile in zip(eff, claimed)
                if (d == 0 and tile < half) or (d == 1 and tile >= half)
            )
            assert hits == min(eff.count(0), half) + min(eff.count(1), half)


@_requires_sm107
@pytest.mark.parametrize("cell", ml4_mx_gemv.CELLS, ids=[c.why[:48] for c in ml4_mx_gemv.CELLS])
def test_ml4_mx_gemv_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_mx_gemv)
    m, n, k = cell.spec["m"], cell.spec["n"], cell.spec["k"]
    w, ws = _weights(n, k, seed=101 + n + k)
    x = _input(m, k, seed=202 + m)
    out = ml4_mx_gemv(x, w, ws)
    assert out is not None
    assert_within_ulp(out, ml4_mx_gemv.reference(x, w, ws), element_ulp=4.0, rms_ulp=2.0)

    ok, _ = LocalityMap.is_available(torch.cuda.current_device())
    if ok and (n // 2) % 128 == 0 and serves(n, k, m, ugpu=True):
        placed = prepare_ugpu_gemv_weight(w, ws, LocalityMap.get(w.device))
        y_ugpu = ml4_mx_gemv(x, w, ws, placed=placed)
        assert y_ugpu is not None
        assert torch.equal(y_ugpu.view(torch.int16), out.view(torch.int16))


@_requires_sm107
@pytest.mark.parametrize(
    "cell", ml4_mx_gemv_swiglu.CELLS, ids=[c.why[:48] for c in ml4_mx_gemv_swiglu.CELLS]
)
def test_ml4_mx_gemv_swiglu_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_mx_gemv_swiglu)
    m, n, k = cell.spec["m"], cell.spec["n"], cell.spec["k"]
    w, ws = _weights(n, k, seed=707 + k)
    gu = torch.randn((m, 2 * k), dtype=torch.bfloat16, device="cuda")
    out = ml4_mx_gemv_swiglu(gu, w, ws)
    assert out is not None
    expected = ml4_mx_gemv_swiglu.reference(gu, w, ws)
    assert_within_ulp(out, expected, element_ulp=4.0, rms_ulp=2.0)
