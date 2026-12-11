# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dep4ctx target's fused add + RMSNorm kernels (ops/norm_mxfp8.py, ops/norm_nvfp4.py, ops/norm_rep3.py).

CPU: the shape predicates and the scale-factor sizing. GPU (sm_100 / sm_103): each kernel's in-place norm and residual
equal FlashInfer's fused_add_rmsnorm bit for bit, and its extra output equals the stock op on that norm:
`trtllm::mxfp8_quantize(norm, True)`, `trtllm::fp4_quantize(norm, scale, 16, False, False)` and
`cat([norm] * 3, -1)`.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

import tensorrt_llm


def _load_op(name: str):
    """The dep4ctx target's `ops/<name>.py`, by file path: the op modules import nothing from the target package, so
    the test needs neither the package nor its native library."""
    key = f"_dep4ctx_test_ops_{name}"
    module = sys.modules.get(key)
    if module is None:
        path = (
            Path(tensorrt_llm.__file__).resolve().parent
            / "_torch/modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_103__dep4ctx/ops"
            / f"{name}.py"
        )
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return module


HIDDEN = 6144
EPS = 1e-6

_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="sm_100 / sm_103 only",
)


@pytest.mark.cpu_only
def test_mxfp8_sf_numel():
    nm = _load_op("norm_mxfp8")
    assert (nm.SF_VEC, nm.SF_ROW_PAD) == (32, 128)
    # 6144 / 32 = 192 scale columns (a multiple of 4); rows pad to 128.
    assert nm.sf_numel(1, HIDDEN) == 128 * 192
    assert nm.sf_numel(256, HIDDEN) == 256 * 192
    assert nm.sf_numel(16384, HIDDEN) == 16384 * 192
    assert nm.sf_numel(257, 4096) == 384 * 128


@pytest.mark.cpu_only
def test_nvfp4_shape_predicates():
    nn4 = _load_op("norm_nvfp4")
    assert (nn4.TERMS, nn4.SF_VEC) == (3, 16)
    assert nn4.supports(HIDDEN)
    assert not nn4.supports(6000)
    assert not nn4.supports(0)
    rows = 4
    q = torch.empty((rows, HIDDEN // 2), dtype=torch.uint8)
    s = torch.empty((rows, HIDDEN // 16), dtype=torch.uint8)
    assert nn4.output_views_ok(q, s, rows, HIDDEN)
    assert not nn4.output_views_ok(q, s, rows + 1, HIDDEN)
    assert not nn4.output_views_ok(q.view(torch.int8), s, rows, HIDDEN)
    assert not nn4.output_views_ok(q[:, : HIDDEN // 4], s, rows, HIDDEN)


@pytest.mark.cpu_only
def test_rep3_terms():
    assert _load_op("norm_rep3").TERMS == 3


def _inputs(rows: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((rows, HIDDEN), generator=gen, device="cuda").to(torch.bfloat16)
    r = torch.randn((rows, HIDDEN), generator=gen, device="cuda").to(torch.bfloat16)
    w = (1.0 + 0.1 * torch.randn((HIDDEN,), generator=gen, device="cuda")).to(torch.bfloat16)
    return x, r, w


def _reference_norm(x, r, w):
    """FlashInfer's fused_add_rmsnorm on copies: (norm, residual)."""
    from flashinfer.norm import fused_add_rmsnorm

    x_ref, r_ref = x.clone(), r.clone()
    fused_add_rmsnorm(x_ref, r_ref, w, EPS)
    return x_ref, r_ref


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@_gpu
@pytest.mark.parametrize("rows", [1, 200, 256, 257, 4096, 16384])
def test_norm_mxfp8_bitwise(rows):
    import tensorrt_llm._torch.custom_ops  # noqa: F401  (registers torch.ops.trtllm)

    nm = _load_op("norm_mxfp8")
    if not nm.available():
        pytest.skip(f"CuTe DSL / FlashInfer helpers unavailable: {nm._IMPORT_ERROR!r}")
    x, r, w = _inputs(rows, rows)
    x_ref, r_ref = _reference_norm(x, r, w)
    q_ref, s_ref = torch.ops.trtllm.mxfp8_quantize(x_ref, True)
    q, s = nm.fused_add_rmsnorm_mxfp8(x, r, w, EPS)
    assert _bits_equal(x, x_ref) and _bits_equal(r, r_ref)
    assert _bits_equal(q, q_ref.view(q.dtype).reshape(q.shape))
    assert s.numel() == nm.sf_numel(rows, HIDDEN)
    assert _bits_equal(s, s_ref.reshape(-1)[: s.numel()])


@_gpu
@pytest.mark.parametrize("rows", [1, 96, 256])
@pytest.mark.parametrize("rep3", [False, True])
def test_norm_nvfp4_bitwise(rows, rep3):
    import tensorrt_llm._torch.custom_ops  # noqa: F401

    nn4 = _load_op("norm_nvfp4")
    if not nn4.available():
        pytest.skip(f"CuTe DSL / FlashInfer helpers unavailable: {nn4._IMPORT_ERROR!r}")
    x, r, w = _inputs(rows, 1000 + rows)
    x_ref, r_ref = _reference_norm(x, r, w)
    scale = (448.0 * 6.0 / x_ref.float().abs().amax()).reshape(1).to(torch.float32)
    q_ref, s_ref = torch.ops.trtllm.fp4_quantize(x_ref, scale, 16, False, False)
    q, s, cat = nn4.fused_add_rmsnorm_nvfp4(x, r, w, EPS, scale, rep3=rep3)
    assert _bits_equal(x, x_ref) and _bits_equal(r, r_ref)
    assert _bits_equal(q, q_ref.view(torch.uint8).reshape(q.shape))
    assert _bits_equal(s, s_ref.view(torch.uint8).reshape(s.shape))
    if rep3:
        assert _bits_equal(cat, torch.cat([x_ref] * nn4.TERMS, dim=-1))
    else:
        assert cat is None


@_gpu
def test_norm_nvfp4_into_row_prefix_views():
    import tensorrt_llm._torch.custom_ops  # noqa: F401

    nn4 = _load_op("norm_nvfp4")
    if not nn4.available():
        pytest.skip(f"CuTe DSL / FlashInfer helpers unavailable: {nn4._IMPORT_ERROR!r}")
    rows, live = 64, 40
    x, r, w = _inputs(rows, 7)
    x_ref, _ = _reference_norm(x, r, w)
    scale = torch.ones((1,), dtype=torch.float32, device="cuda")
    q_ref, s_ref = torch.ops.trtllm.fp4_quantize(x_ref[:live], scale, 16, False, False)
    q_buf = torch.zeros((rows, HIDDEN // 2), dtype=torch.uint8, device="cuda")
    s_buf = torch.zeros((rows, HIDDEN // 16), dtype=torch.uint8, device="cuda")
    q, s = q_buf[:live], s_buf[:live]
    assert nn4.output_views_ok(q, s, live, HIDDEN)
    nn4.fused_add_rmsnorm_nvfp4(x, r, w, EPS, scale, out_q=q, out_s=s)
    assert _bits_equal(x, x_ref)
    assert _bits_equal(q, q_ref.view(torch.uint8).reshape(q.shape))
    assert _bits_equal(s, s_ref.view(torch.uint8).reshape(s.shape))
    assert not q_buf[live:].any() and not s_buf[live:].any()


@_gpu
@pytest.mark.parametrize("rows", [1, 128, 256])
def test_norm_rep3_bitwise(rows):
    nr = _load_op("norm_rep3")
    if not nr.available():
        pytest.skip(f"CuTe DSL / FlashInfer helpers unavailable: {nr._IMPORT_ERROR!r}")
    x, r, w = _inputs(rows, 2000 + rows)
    x_ref, r_ref = _reference_norm(x, r, w)
    cat = nr.fused_add_rmsnorm_rep3(x, r, w, EPS)
    assert _bits_equal(x, x_ref) and _bits_equal(r, r_ref)
    assert _bits_equal(cat, torch.cat([x_ref] * nr.TERMS, dim=-1))
