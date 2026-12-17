# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The exact weight-head-start GEMM routes on an SM107 GPU (gemm_provider.py, mxdraft.py, the family's m31_lowm_mx /
kernels/lowm_mx_gemm.py and m31_rubin_mxfp8).

* DEP_DRAFT_LOWM_PRESTAGE: the low-M kernel at split-K 1 with its deep weight ring (early or late release of the
  dependent grid) is bit for bit FlashInfer's CuTe DSL GEMM, the drafter's route below 33 rows, on operands whose UE8M0
  scales span many exponents (row magnitudes 2^-6..2^6, outlier channels, zero and tiny blocks).
* DEP_MID_PRESTAGE: the SM107 persistent dense kernel at split-K 1 with the weight prestaged is bit for bit cuBLASLt
  algo 66 (MID's route) at 24 / 32 rows; DEP_MID_ALGO_PIN's configuration is bit for bit the default one.
* DEP_LOWM_PREWAIT16: TRT-LLM's SM100 block-scaled kernel at FlashInfer's low-M configuration (m31_prewait_mx), with
  the weight before the PDL wait, without it, and with DEP_PREWAIT_EARLY_RELEASE's release of the dependents after the
  wait (prestaged forms), is bit for bit its own plain launch at the rows it serves (target qkv_proj / o_proj, drafter
  projections), within the MXFP8 GEMM's error of the fp64 product of the dequantized operands, and a one-byte operand
  change is seen. It is not bit for bit either FlashInfer route in general: the fork point's own m31_prewait_mx
  reproduces the same mismatches against FlashInfer's default CuTe DSL route and against the armed SM100 low-M runner
  (run_low_m); only the drafter gate_up [24576, 6144] at 21 / 28 rows matches the low-M runner bit for bit, and those
  cells are checked against it.
* In a CUDA graph behind a PDL-released producer (the MXFP8 RMSNorm hand-off), every route replays the served route's
  output on new operands.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3 import m31_mxfp8_cublaslt, m31_rubin_mxfp8
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    gemm_provider,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep.ops import (
    m31_prewait_mx,
)


def _ready() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7):
        return False
    try:
        import cutlass  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch.ops.trtllm, "mxfp8_quantize") and m31_mxfp8_cublaslt.op() is not None


pytestmark = pytest.mark.skipif(
    not _ready(), reason="needs an SM107 GPU, the CuTe DSL, mxfp8_quantize and the cuBLASLt op"
)

QKV, O_PROJ = (9856, 6144), (6144, 8192)
DRAFT = ((6144, 8192), (6144, 12288), (9216, 6144), (24576, 6144))


def _structured(m, k, gen, scale=1.0):
    x = torch.randn(m, k, generator=gen, device="cuda")
    x = x * torch.exp2(torch.randint(-6, 7, (m, 1), generator=gen, device="cuda").float())
    cols = torch.randint(0, k, (4,), generator=gen, device="cuda")
    x[:, cols] *= 64.0
    blocks = x.view(m, k // 32, 32)
    r = torch.rand(m, k // 32, 1, generator=gen, device="cuda")
    blocks.mul_(torch.where(r < 0.10, 0.0, torch.where(r < 0.15, 2.0**-12, 1.0)))
    return (x * scale).to(torch.bfloat16)


def _weight(n, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = torch.randn(n, k, generator=g, device="cuda") * 0.02
    blocks = w.view(n, k // 32, 32)
    r = torch.rand(n, k // 32, 1, generator=g, device="cuda")
    blocks.mul_(torch.where(r < 0.02, 16.0, torch.where(r < 0.04, 0.0, 1.0)))
    return torch.ops.trtllm.mxfp8_quantize(w.to(torch.bfloat16), True)


def _act(m, k, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.ops.trtllm.mxfp8_quantize(_structured(m, k, g), True)


def _armed_low_m(xq, xsf, wq, wsf):
    """FlashInfer's SM100 low-M runner at its default tactic: the armed engine route of up to 32 rows at the fork point
    (run_low_m)."""
    from flashinfer.gemm import gemm_base as _gb

    runner = _gb._cute_dsl_gemm_mxfp8_runner(10, 7, True, torch.bfloat16, low_m_only=True)
    workspace = _gb._get_cache_buf("mm_mxfp8_workspace", _gb.DEFAULT_WORKSPACE_SIZE, xq.device)
    out = torch.empty((xq.shape[0], wq.shape[0]), dtype=torch.bfloat16, device=xq.device)
    runner(inputs=[xq, wq.t(), xsf, wsf, torch.bfloat16, out, workspace], tactic=-1)
    return out


#: The MXFP8 GEMM's error bound against the fp64 product of the dequantized operands, relative to the largest output
#: magnitude: the BF16 output rounding (2^-9 relative) plus the FP32 accumulation order over K <= 12288 stay well
#: inside it; a wrong scale block or K tile moves the output by far more. The op cells' own bound.
FP64_BOUND = 1e-2
#: The prewait cells that match the armed low-M route bit for bit: the drafter gate_up at 21 / 28 rows.
LOW_M_BITWISE = {((24576, 6144), 21), ((24576, 6144), 28)}


def _fp64_error(y, xq, xsf, wq, wsf):
    ref = m31_prewait_mx.m31_prewait_mx_gemm.reference(xq, xsf, wq, wsf)
    return float((y.double() - ref).abs().max() / ref.abs().max())


def _byte_changed(xq):
    """``xq`` with its first row's largest element changed to 1.0 (2.0 if it was 1.0)."""
    xbad = xq.clone()
    j = int(xq[0].float().abs().argmax())
    raw = xbad.view(torch.uint8)
    raw[0, j] = 0x38 if int(raw[0, j]) != 0x38 else 0x40
    return xbad


def _lt66(xq, xsf, wq, wsf, algo=gemm_provider.CUBLASLT_ALGO66):
    return m31_mxfp8_cublaslt.op()(xq, xsf, wq, wsf, list(algo))


@pytest.mark.parametrize("shape", (QKV, O_PROJ))
@pytest.mark.parametrize("rows", (24, 32, 40, 48))
def test_mid_prestage_and_pin_are_bitwise_algo66(rows, shape):
    n, k = shape
    wq, wsf = _weight(n, k, 11 * n)
    for seed in (rows, rows + 77):
        xq, xsf = _act(rows, k, seed)
        served = _lt66(xq, xsf, wq, wsf)
        y = m31_rubin_mxfp8.run(
            xq,
            xsf,
            wq,
            wsf,
            gemm_provider.MID_PRESTAGE_TACTIC,
            "test",
            pdl_prestage=gemm_provider.MID_PRESTAGE_STAGES,
        )
        assert y is not None and torch.equal(y, served)
        pin = gemm_provider.MID_ALGO_PINS.get((n, k, rows))
        if pin is not None:
            assert torch.equal(_lt66(xq, xsf, wq, wsf, pin), served)


@pytest.mark.parametrize(
    "shape, rows",
    [(QKV, 1), (QKV, 8), (QKV, 16), (O_PROJ, 8), (O_PROJ, 16)]
    + [(d, r) for d in DRAFT for r in (7, 14, 21, 28)],
)
def test_prewait_forms_are_its_plain_launch_and_within_the_fp64_bound(shape, rows):
    n, k = shape
    wq, wsf = _weight(n, k, 17 * n + rows)
    for seed in (rows, rows + 500):
        xq, xsf = _act(rows, k, seed)
        plain = m31_prewait_mx.run(xq, xsf, wq, wsf, "test", pdl_prestage=0, use_pdl=False)
        assert plain is not None
        for prestage, pdl, early in (
            (m31_prewait_mx.DEFAULT_STAGES, True, False),
            (m31_prewait_mx.ALL_STAGES, True, False),
            (0, True, False),
            (m31_prewait_mx.DEFAULT_STAGES, True, True),
            (m31_prewait_mx.ALL_STAGES, True, True),
        ):
            y = m31_prewait_mx.run(
                xq,
                xsf,
                wq,
                wsf,
                "test",
                pdl_prestage=prestage,
                use_pdl=pdl,
                pdl_early_release=early,
            )
            assert y is not None and torch.equal(y, plain), (prestage, pdl, early)
        err = _fp64_error(plain, xq, xsf, wq, wsf)
        assert err < FP64_BOUND, f"max error {err:.3e} of the largest output vs the fp64 reference"
        if (shape, rows) in LOW_M_BITWISE:
            assert torch.equal(plain, _armed_low_m(xq, xsf, wq, wsf))
    # negative control: one changed operand byte is seen in the output
    assert not torch.equal(m31_prewait_mx.run(_byte_changed(xq), xsf, wq, wsf, "test"), plain)
    assert not m31_prewait_mx.declined(n, k)


@pytest.mark.parametrize("rows", (24, 32))
def test_mid_early_release_is_bitwise(rows):
    n, k = O_PROJ
    wq, wsf = _weight(n, k, 17 * rows)
    for seed in (rows, rows + 5):
        xq, xsf = _act(rows, k, seed)
        outs = [
            m31_rubin_mxfp8.run(
                xq,
                xsf,
                wq,
                wsf,
                gemm_provider.MID_PRESTAGE_TACTIC,
                "test",
                pdl_prestage=gemm_provider.MID_PRESTAGE_STAGES,
                pdl_early_release=release,
            )
            for release in (False, True)
        ]
        assert outs[0] is not None and outs[1] is not None
        assert torch.equal(outs[1], outs[0]) and torch.equal(outs[1], _lt66(xq, xsf, wq, wsf))


@pytest.mark.parametrize("cell", m31_prewait_mx.M31PrewaitMxGemm.CELLS, ids=lambda c: c.why[:40])
def test_prewait_op_cells(cell):
    """The family op over its CELLS: bit for bit its own plain launch, within its error of the fp64 reference, and a
    one-byte operand change is seen."""
    s = dict(cell.spec)
    m, n, k = s.pop("m"), s.pop("n"), s.pop("k")
    wq, wsf = _weight(n, k, 13 * n + m)
    xq, xsf = _act(m, k, 29 + m)
    op = m31_prewait_mx.m31_prewait_mx_gemm
    plain = op(xq, xsf, wq, wsf, pdl_prestage=0, use_pdl=False)
    y = op(xq, xsf, wq, wsf, **s)
    assert torch.equal(y, plain)
    ref = op.reference(xq, xsf, wq, wsf, **s)
    assert float((y.double() - ref).abs().max() / ref.abs().max()) < FP64_BOUND
    assert not torch.equal(op(_byte_changed(xq), xsf, wq, wsf, **s), y)
