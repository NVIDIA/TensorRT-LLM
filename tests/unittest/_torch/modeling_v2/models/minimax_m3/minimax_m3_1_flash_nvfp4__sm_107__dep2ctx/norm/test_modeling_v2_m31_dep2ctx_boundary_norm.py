# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the norm/m31_dep2ctx_boundary_norm entry of the MiniMax-M3.1-Flash sm_107 dep2ctx target: the layer
boundary's residual add + RMSNorm on each kernel it picks by rows (the plain fused add + RMSNorm below 1024 rows, the
NORMQ pass with its copies, the staged MegaMoE form), over its CELLS.

The norm and the updated residual are gated within a bf16 ulp band against the reference, which follows the picked
kernel's arithmetic (the fused pass normalizes the BF16-rounded residual, the plain path the fp32 sum). The copies
are gated against the op's own norm: the MXFP8 pair is the MXFP8 quantize of it (the catalog reference: scales exact,
codes within one E4M3 code), the FP32 copy is the norm in fp32 exactly, the NVFP4 rows (and a stage's rows, in the
routed experts' ``fp4_quantize(norm, scale, 16, False, False)`` layout) decode to the norm within one E2M1 step of
their block scale; a stage's padded tail is ids -1 / weights 0 and nothing else is written."""

import types
import zlib

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx.ops.norm.m31_dep2ctx_boundary_norm import (  # noqa: E501
    m31_dep2ctx_boundary_norm as op,
)

__extra_import_path__ = [
    "../../../..",
    "../../ops/attention",
    "~/tests/unittest/_torch/modeling_v2/models/minimax_m3",
]
from _m3_tolerance import assert_close_to_reference  # noqa: E402
from _m31_ctx_producer_checks import check_nvfp4_rows, decode_nvfp4  # noqa: E402
from _validating import assert_within_ulp, certifying  # noqa: E402, F401

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

H = 6144
EPS = 1e-6
TOPK = 4
SENT = 0xA5
# The experts' NVFP4 global scale of the boundary tests (448 * 6 / 64).
GS = 448.0 * 6.0 / 64.0


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8).reshape(-1)


def _check_fp4(data: torch.Tensor, sf: torch.Tensor, normed: torch.Tensor, what: str) -> None:
    """NVFP4 rows (E2M1 codes, low nibble first, and linear E4M3 16-element scales over the global scale GS) of
    ``normed``: decoded, within one E2M1 step of their block scale of the norm (check_nvfp4_rows derives the bound:
    half the widest E2M1 step of the E4M3-rounded scale, plus the clip at 6 units, plus one E4M3 step of slack)."""
    rows = normed.shape[0]
    codes = _u8(data)[: rows * H // 2].view(rows, H // 2)
    scales = _u8(sf)[: rows * H // 16].view(rows, H // 16)
    check_nvfp4_rows(decode_nvfp4(codes, scales, GS), normed.float(), GS, what)


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:48] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811 — pytest resolves the fixture by this name
    spec = cell.spec
    rows = spec["rows"]
    g = torch.Generator(device="cuda").manual_seed(zlib.crc32(cell.why.encode()) % 2**31)
    x = torch.randn(rows, H, generator=g, device="cuda").to(torch.bfloat16)
    residual = torch.randn(rows, H, generator=g, device="cuda").to(torch.bfloat16)
    weight = (torch.rand(H, generator=g, device="cuda") + 0.5).to(torch.bfloat16)
    scale = torch.tensor([GS], device="cuda") if spec["fp4"] or spec["stage"] else None
    stage = None
    if spec["stage"]:
        cap = spec["stage"]
        ids = torch.full((cap, TOPK + 1), 7, dtype=torch.int32, device="cuda")
        wts = torch.full((cap, TOPK + 1), 3.0, dtype=torch.float32, device="cuda")
        act = torch.full((cap, H // 2), SENT, dtype=torch.uint8, device="cuda")
        act_sf = torch.full((cap, H // 16), SENT, dtype=torch.uint8, device="cuda")
        stage = types.SimpleNamespace(
            scale=scale,
            act=act[:rows],
            act_sf=act_sf[:rows],
            ids=ids,
            weights=wts[:, :TOPK],
            top_k=TOPK,
            drop_norm=False,
        )
    asks = spec["write_f32"] or spec["fp4"] or stage is not None
    operands = (
        (lambda: (spec["write_f32"], scale if spec["fp4"] else None, stage)) if asks else None
    )

    certifying(op)
    ref = op.reference(x, residual, weight, EPS, operands)
    out = op(x.clone(), residual.clone(), weight, EPS, operands)
    torch.cuda.synchronize()

    # The residual: one rounding of the exact sum on both sides (BF16 add, or the fp32 sum rounded once). The norm: the
    # reference normalizes what the picked kernel normalizes (the fp32 sum on the plain path, the BF16 residual on the
    # fused pass), so what is left is the fp32 sum-of-squares order and rsqrtf's approximation (a few fp32 ulps before
    # the final rounding): a bf16 output flips by one ulp only at a rounding tie, rarely.
    assert_within_ulp(out.residual, ref.residual, element_ulp=1, rms_ulp=0.25)
    assert_within_ulp(out.normed, ref.normed, element_ulp=2, rms_ulp=0.5)
    if rows < 1024:
        assert out.mxfp8 is None and out.f32 is None and out.fp4 is None and out.stage is None
        return
    q, sf = Mxfp8Quantize().reference(out.normed, True, 32)
    # Tolerance: exact on the MXFP8 scales; each UE8M0 scale is chosen from the exact amax of its 32 BF16 values (a
    # power of two, no rounding).
    assert_close_to_reference(
        _u8(out.mxfp8[1]), _u8(sf), atol=0, rtol=0, what="MXFP8 swizzled scales"
    )
    # Tolerance: one E4M3 code (rtol=2**-3, atol=2**-9 the subnormal step) on the codes, which share those scales:
    # x / 2^k is exact, so both sides round the same value and differ by at most one code if one does not round to
    # nearest even.
    assert_close_to_reference(
        out.mxfp8[0].view(torch.float8_e4m3fn).float(),
        q.view(torch.float8_e4m3fn).float(),
        atol=2.0**-9,
        rtol=2.0**-3,
        what="MXFP8 rows",
    )
    if spec["write_f32"]:
        # Tolerance: exact; the FP32 copy is an exact BF16 -> FP32 widening of the norm (no arithmetic).
        assert torch.equal(out.f32, out.normed.float()), "FP32 copy"
    else:
        assert out.f32 is None
    if spec["fp4"]:
        _check_fp4(out.fp4[0], out.fp4[1], out.normed, "NVFP4 rows")
    if stage is not None:
        assert out.stage is stage
        _check_fp4(act[:rows], act_sf[:rows], out.normed, "stage NVFP4 rows")
        # Tolerance: exact; the tail rows are not written and the padded tail is a constant fill (no arithmetic).
        assert bool((act[rows:] == SENT).all()) and bool((act_sf[rows:] == SENT).all())
        assert bool((ids[rows:, :TOPK] == -1).all()) and bool((wts[rows:, :TOPK] == 0).all())
        assert bool((ids[:rows] == 7).all()) and bool((wts[:rows] == 3.0).all())
        assert bool((ids[:, TOPK] == 7).all()) and bool((wts[:, TOPK] == 3.0).all())
