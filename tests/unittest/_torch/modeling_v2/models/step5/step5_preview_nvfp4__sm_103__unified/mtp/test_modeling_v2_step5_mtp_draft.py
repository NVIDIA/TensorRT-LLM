# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare Step-5 MTP operations against their PyTorch references on one GPU."""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import OpWrapper
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops import (
    mtp,
)

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Step-5 draft kernels require Blackwell SM10x",
)

_HIDDEN = 4096
_EPS = 1e-5
_Certify = Callable[[OpWrapper], None]


def _random(gen: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(shape, device="cuda", generator=gen)


def test_mtp_embed_dual_norm_concat(certifying: _Certify) -> None:  # noqa: F811
    """Check both normalized halves, including repeated and nonsequential embeddings."""
    op = mtp.mtp_embed_dual_norm_concat
    certifying(op)
    for cell in op.CELLS:
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
        args = (
            torch.tensor([3, 0, 3], device="cuda", dtype=cell.spec["ids"]),
            _random(gen, 4, _HIDDEN).bfloat16(),
            _random(gen, 3, _HIDDEN).to(cell.spec["hidden"]),
            _random(gen, _HIDDEN),
            _random(gen, _HIDDEN),
        )
        torch.testing.assert_close(op(*args, eps=_EPS), op.reference(*args, eps=_EPS))


def test_mtp_init_res_norm(certifying: _Certify) -> None:  # noqa: F811
    """Check residual initialization, normalization and the per-row E4M3 scale floor."""
    op = mtp.mtp_init_res_norm
    certifying(op)
    for cell in op.CELLS:
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
        x = _random(gen, 3, _HIDDEN).bfloat16()
        x[0].zero_()
        weight = _random(gen, _HIDDEN)
        outputs = {}
        if cell.spec["residual"]:
            outputs["res_fp32"] = torch.empty_like(x, dtype=torch.float32)
        if cell.spec["fp8"]:
            outputs["out_fp8"] = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            outputs["out_scale"] = torch.empty((len(x), 1), dtype=torch.float32, device="cuda")
        else:
            outputs["out_bf16"] = torch.empty_like(x)
        expected = {name: torch.empty_like(tensor) for name, tensor in outputs.items()}
        op.reference(x, weight, eps=_EPS, **expected)
        op(x, weight, eps=_EPS, **outputs)
        for name, tensor in outputs.items():
            ref = expected[name]
            if name == "out_fp8":
                # Different reduction orders can cross one E4M3 rounding boundary.
                torch.testing.assert_close(tensor.float(), ref.float(), rtol=2**-3, atol=2**-9)
            elif name == "out_scale":
                torch.testing.assert_close(tensor, ref, rtol=2e-6, atol=0)
            elif name == "res_fp32":
                assert torch.equal(tensor, ref)
            else:
                torch.testing.assert_close(tensor, ref)


def test_mtp_add_residual(certifying: _Certify) -> None:  # noqa: F811
    """The next draft layer consumes both the updated FP32 residual and the BF16 result."""
    op = mtp.mtp_add_residual
    certifying(op)
    for cell in op.CELLS:
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
        delta = _random(gen, 2, _HIDDEN).bfloat16()
        residual = _random(gen, 2, _HIDDEN)
        weight = _random(gen, _HIDDEN) if cell.spec["normalize"] else None
        expected_residual = residual.clone()
        out, expected = torch.empty_like(delta), torch.empty_like(delta)
        op.reference(delta, expected_residual, weight, out_bf16=expected)
        op(delta, residual, weight, out_bf16=out)
        assert torch.equal(residual, expected_residual)
        torch.testing.assert_close(out, expected)


def test_mtp_bf16_projection(certifying: _Certify) -> None:  # noqa: F811
    """Use a row-scale bound for FP32 dot products that cancel close to zero."""
    op = mtp.mtp_bf16_projection
    certifying(op)
    for cell in op.CELLS:
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
        x = _random(gen, cell.spec["rows"], _HIDDEN).bfloat16()
        weight = _random(gen, 128, _HIDDEN).bfloat16()
        args = x, weight, weight.t()
        assert_within_ulp(op(*args), op.reference(*args), element_ulp=2, rms_ulp=1)


def test_mtp_fp8_gemv(certifying: _Certify) -> None:  # noqa: F811
    """Check the per-vocabulary scales and the final partial four-warp output tile."""
    op = mtp.mtp_fp8_gemv
    certifying(op)
    for cell in op.CELLS:
        gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
        args = (
            _random(gen, cell.spec["rows"], _HIDDEN).bfloat16(),
            _random(gen, 7, _HIDDEN).to(torch.float8_e4m3fn),
            torch.linspace(0.01, 0.2, 7, device="cuda"),
        )
        assert_within_ulp(op(*args), op.reference(*args), element_ulp=2, rms_ulp=1)


def test_mtp3_store(certifying: _Certify) -> None:  # noqa: F811
    """Check every destination, including zero-filled rejected tokens and untouched slots."""
    op = mtp.mtp3_store
    certifying(op)
    for cell in op.CELLS:
        slots = torch.tensor(cell.spec["slots"], device="cuda", dtype=torch.int64)
        tokens = torch.arange(16, dtype=torch.int32, device="cuda").view(4, 4)
        if cell.spec["strided"]:
            tokens = tokens.t()
        lengths = torch.arange(1, 5, dtype=torch.int32, device="cuda")
        args = slots, tokens + 1, tokens, lengths, tokens[:, 1:]
        shapes = ((4, 4, 1), (4, 4, 1), (4,), (4, 3))
        outputs = [tokens.new_full(shape, -1) for shape in shapes]
        expected = [tensor.clone() for tensor in outputs]
        op.reference(*args, *expected)
        op(*args, *outputs)
        for tensor, ref in zip(outputs, expected, strict=True):
            assert torch.equal(tensor, ref)
