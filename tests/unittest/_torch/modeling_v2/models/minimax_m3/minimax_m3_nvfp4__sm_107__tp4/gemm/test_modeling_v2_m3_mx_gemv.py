# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the gemm/m3_mx_gemv entry: the decode MXFP8 GEMV on a producer-quantized activation.

Operands as the target holds them: the weight through mxfp8_quantize with the swizzled scale layout (the MXFP8 linear
method's storage), the activation through mxfp8_quantize with the swizzled layout (what the boundary all-reduce and
the attention merge publish). The cells run the shared table's config; the TP4 order overrides
(``ops/gemm/m3_projection.mx_gemv_cfg``: QKV split 8, o_proj strided k-tiles) are held at every row they cover.
"""

import zlib

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.gemm.m3_mx_gemv import (  # noqa: E501
    O_PROJ,
    QKV,
    QKV_SPARSE,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops.gemm.m3_mx_gemv import (  # noqa: E501
    m3_mx_gemv as op,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, validating  # noqa: E402 — needs the path declared above

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

if not torch.cuda.is_available():
    pytest.skip("m3_mx_gemv requires a CUDA device", allow_module_level=True)


# Element band, in ULP units of the row scale: see compare.
ELEMENT_ULP = 1.5


def compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Element ELEMENT_ULP of the row scale, relative RMS 0.1 ulp.

    Kernel and reference multiply bit-identical dequantized operands; the kernel sums in fp32 (tensor-core blocks,
    then the split-K partials), the reference in fp64. Over K <= 6144 that order difference is ~1e-6 relative, so the
    two bf16 roundings disagree only where the sum sits within that of a rounding boundary: one bf16 ulp of that
    element, which for an element in its row maximum's binade is up to two of ``assert_within_ulp``'s units of the row
    scale, and a few in ten thousand elements in aggregate. Any fp32 sum shows it: torch's IEEE fp32 matmul of the
    same dequantized operands measured at most 1.22 units against the fp64 reference over every row count 1..48 on
    the o_proj and the QKV (6 seeds each, GB300), the kernel at most 1.25, both at most 0.009 ulp RMS. The band
    leaves the margin between that and a full extra ulp.
    """
    assert_within_ulp(out, ref, element_ulp=ELEMENT_ULP, rms_ulp=0.1)


def build(n: int, k: int, m: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, generator=g, device="cuda") / k**0.5).to(torch.bfloat16)
    x = torch.randn(m, k, generator=g, device="cuda").to(torch.bfloat16)
    wq, wsf = torch.ops.trtllm.mxfp8_quantize(w, True)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, True)
    return x, xq.view(m, k), xsf, wq.view(n, k), wsf


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell) -> None:
    (n, k), m = cell.spec["nk"], cell.spec["m"]
    _, xq, xsf, w, wsf = build(n, k, m, seed=zlib.crc32(cell.why.encode()) % 2**31)
    with validating(op):
        out = op(xq, xsf, w, wsf, use_pdl=True)  # the target launches with PDL
    assert out is not None, "a certified shape must be served"
    assert out.shape == (m, n) and out.dtype is torch.bfloat16
    compare(out, op.reference(xq, xsf, w, wsf))


def _linear_activation_scales():
    x, _, _, w, wsf = build(6144, 2048, 4, seed=2)
    xq, xsf = torch.ops.trtllm.mxfp8_quantize(x, False)
    return xq.view(4, 2048), xsf, w, wsf


def _strided_weight():
    _, xq, xsf, w, wsf = build(6144, 2048, 1, seed=3)
    wide = torch.zeros(6144, 4096, dtype=w.dtype, device="cuda")
    wide[:, :2048] = w
    return xq, xsf, wide[:, :2048], wsf


# The kernel reads both operands densely from data_ptr() at the layout it was compiled for: a wrong layout gives
# wrong products, no error.
GUARDS = [
    (
        "a linear activation scale buffer is read as the swizzled one",
        _linear_activation_scales,
        "swizzled",
    ),
    ("a strided weight is read as a packed one", _strided_weight, "contiguous e4m3"),
]


@pytest.mark.parametrize("make, match", [g[1:] for g in GUARDS], ids=[g[0][:44] for g in GUARDS])
def test_guard_refuses_operands_the_kernel_misreads(make, match) -> None:
    with pytest.raises(AssertionError, match=match):
        with validating(op):
            op(*make())


# Every (projection, rows) the TP4 overrides cover (rows 1 .. m3_projection.GEMV_QKV_CFG_MAX_ROWS).
OVERRIDES = [(nk, m) for nk in (QKV_SPARSE, QKV, O_PROJ) for m in range(1, 9)]


@pytest.mark.parametrize("nk, m", OVERRIDES, ids=[f"{n}x{k}-m{m}" for (n, k), m in OVERRIDES])
def test_order_overrides_are_in_band(nk, m) -> None:
    """The override's output (the fp32 order the target runs at this projection and row count), over several seeds,
    within the band ``compare`` derives against the fp64 reference of the dequantized operands."""
    n, k = nk
    cfg = dispatch.mx_gemv_cfg(n, k, m)
    assert cfg is not None, "the override is off or does not cover this call"
    for seed in range(4):
        g = torch.Generator(device="cuda").manual_seed(1000 * seed + m)
        w = (torch.randn(n, k, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
        ws = torch.randint(118, 124, (n * k // 32,), dtype=torch.uint8, device="cuda", generator=g)
        x = (torch.randn(m, k, device="cuda", generator=g) * (0.5 + seed)).to(torch.bfloat16)
        q, s = torch.ops.trtllm.mxfp8_quantize(x, True)
        y = op(q, s, w, ws, cfg=cfg, use_pdl=True)
        assert y is not None, "the GEMV declined the override"
        torch.cuda.synchronize()
        # Band: compare (ELEMENT_ULP of the row scale, 0.1 ulp RMS); an override only reorders the fp32 sum.
        compare(y, op.reference(q, s, w, ws))
