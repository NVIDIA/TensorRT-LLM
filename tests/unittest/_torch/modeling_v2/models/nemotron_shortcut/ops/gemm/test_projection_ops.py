# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Drive every precision-specific GEMM contract against its plain-Torch reference."""

import math
from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut import archs
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.fp8 import (
    fp8_projection,
    fp8_projection_sm90,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.mxfp8 import (
    mxfp8_gemm,
    mxfp8_masked_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.mxfp8_w8a16 import (
    mxfp8_w8a16_experts,
    mxfp8_w8a16_mm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4 import (
    nvfp4_masked_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.gemm.nvfp4_w4a16 import (
    nvfp4_w4a16_experts,
    nvfp4_w4a16_mm,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.served(torch.cuda.get_device_capability()),
    reason=f"requires {archs.served_names()} GPU",
)

_BLACKWELL_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or not archs.sm10x_served(torch.cuda.get_device_capability()),
    reason=f"block-scaled grouped GEMMs require {archs.sm10x_names()}",
)
_HOPPER_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Hopper FP8 accumulation path targets SM90",
)


def _input(*shape: int) -> torch.Tensor:
    # Exactly representable values avoid the FP4 quantizer's documented tie window.
    return ((torch.arange(math.prod(shape), device="cuda").reshape(shape) % 31 - 15) / 8).bfloat16()


def _weights(nvfp4: bool, k: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    experts, width = 3, 256
    row = torch.arange(width, device="cuda")
    block = torch.arange(k // (16 if nvfp4 else 32), device="cuda")
    weights, scales = [], []
    for expert in range(experts):
        columns = (row + 13 * expert) % k
        if nvfp4:
            weight = torch.zeros(width, k // 2, dtype=torch.uint8, device="cuda")
            weight[row, columns // 2] = (2 << (4 * (columns % 2))).byte()
            sf = (0.5 + ((row[:, None] + block + expert) % 4) / 4).to(torch.float8_e4m3fn)
            scale = fp4_quantize._swizzle(sf.view(torch.uint8))
        else:
            weight = torch.zeros(width, k, device="cuda")
            weight[row, columns] = 1
            weight = weight.to(torch.float8_e4m3fn)
            sf = ((row[:, None] + block + expert) % 4 + 125).byte()
            scale = mxfp8_quantize._swizzle(sf)
        weights.append(weight)
        scales.append(scale)
    return torch.stack(weights), torch.stack(scales)


def _assert_active(actual: torch.Tensor, expected: torch.Tensor, counts: torch.Tensor) -> None:
    # Both references accumulate in true FP32. A single BF16 output rounding can
    # straddle a quantization boundary, so permit two BF16 ulps at unit magnitude.
    for group, count in enumerate(counts.tolist()):
        torch.testing.assert_close(
            actual[group, :count], expected[group, :count], rtol=0.015625, atol=0.015625
        )


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", fp8_projection.CELLS, ids=lambda cell: cell.why)
def test_fp8_projection_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    x = _input(rows, 128)
    weight = torch.eye(128, device="cuda").to(torch.float8_e4m3fn)
    args = x, weight, torch.tensor(0.125, device="cuda"), torch.tensor(0.75, device="cuda")
    certifying(fp8_projection)
    with true_fp32_matmul():
        actual, expected = fp8_projection(*args), fp8_projection.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@_HOPPER_ONLY
@pytest.mark.parametrize("cell", fp8_projection_sm90.CELLS, ids=lambda cell: cell.why)
def test_fp8_projection_sm90_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    x = _input(rows, 128)
    weight = torch.eye(128, device="cuda").to(torch.float8_e4m3fn)
    args = x, weight, torch.tensor(0.125, device="cuda"), torch.tensor(0.75, device="cuda")
    certifying(fp8_projection_sm90)
    with true_fp32_matmul():
        actual, expected = fp8_projection_sm90(*args), fp8_projection_sm90.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@_HOPPER_ONLY
def test_fp8_projection_sm90_full_fp32_accum(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hopper NVFP4 FP8 projections must disable fast_accum and avoid tile-dependent drift."""
    from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.nvfp4__sm_90__default.ops import (
        Fp8Projection as Sm90Fp8Projection,
    )

    gen = torch.Generator(device="cuda").manual_seed(17)
    x_128 = torch.randn((128, 4096), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
    weight = (torch.randn((1024, 4096), generator=gen, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    input_scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
    weight_scale = torch.tensor([0.125], device="cuda", dtype=torch.float32)
    proj = Sm90Fp8Projection(weight, input_scale, weight_scale)

    seen_fast_accum: list[bool] = []
    orig_scaled_mm = torch._scaled_mm

    def _spy_scaled_mm(*args, **kwargs):
        seen_fast_accum.append(bool(kwargs.get("use_fast_accum", True)))
        return orig_scaled_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "_scaled_mm", _spy_scaled_mm)
    with true_fp32_matmul():
        out_16 = proj.apply(x_128[:16])
        out_128 = proj.apply(x_128)
        ref_16 = fp8_projection_sm90.reference(x_128[:16], weight, input_scale, weight_scale)

    assert seen_fast_accum == [False, False]
    assert torch.equal(out_16, out_128[:16])
    rel_rms = float(
        (out_16.float() - ref_16.float()).pow(2).mean().sqrt()
        / ref_16.float().pow(2).mean().sqrt().clamp_min(1e-9)
    )
    assert rel_rms <= 1e-3, f"unexpected FP8 accumulation error: rel_rms={rel_rms:.6f}"


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", mxfp8_gemm.CELLS, ids=lambda cell: cell.why)
def test_mxfp8_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    weight, scales = _weights(False)
    act, act_scale = mxfp8_quantize(_input(cell.spec["rows"], 256), alignment=128)
    args = act, act_scale, weight[1], scales[1], torch.bfloat16
    certifying(mxfp8_gemm)
    with true_fp32_matmul():
        actual, expected = mxfp8_gemm(*args), mxfp8_gemm.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.015625, atol=0.015625)


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", mxfp8_masked_gemm.CELLS, ids=lambda cell: cell.why)
def test_mxfp8_masked_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    counts = torch.tensor([rows, 0, rows // 2], device="cuda", dtype=torch.int32)
    weight, scales = _weights(False)
    args = _input(3, rows, 160), counts, weight, scales
    certifying(mxfp8_masked_gemm)
    with true_fp32_matmul():
        actual, expected = mxfp8_masked_gemm(*args), mxfp8_masked_gemm.reference(*args)
    _assert_active(actual, expected, counts)


@_BLACKWELL_ONLY
@pytest.mark.parametrize("cell", nvfp4_masked_gemm.CELLS, ids=lambda cell: cell.why)
def test_nvfp4_masked_gemm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows = cell.spec["rows"]
    counts = torch.tensor([rows, 0, rows // 2], device="cuda", dtype=torch.int32)
    k = cell.spec.get("k", 256)
    weight, scales = _weights(True, k)
    inverse = torch.tensor([8, 16, 4], device="cuda", dtype=torch.float32)
    alpha = torch.tensor([0.125, 0.0625, 0.25], device="cuda")
    args = _input(3, rows, min(160, k)), counts, weight, scales, inverse, alpha
    certifying(nvfp4_masked_gemm)
    with true_fp32_matmul():
        actual, expected = nvfp4_masked_gemm(*args), nvfp4_masked_gemm.reference(*args)
    _assert_active(actual, expected, counts)


def _nvfp4_linear(
    shape: tuple[int, ...], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    *bank, n, k = shape
    packed = torch.randint(
        0, 256, (*bank, n, k // 2), generator=gen, dtype=torch.uint8, device="cuda"
    )
    sf = (0.5 + torch.randint(0, 4, (*bank, n, k // 16), generator=gen, device="cuda") / 4).to(
        torch.float8_e4m3fn
    )
    s2 = (
        torch.linspace(0.125, 0.5, bank[0], dtype=torch.float32, device="cuda")
        if bank
        else torch.full([1], 0.25, dtype=torch.float32, device="cuda")
    )
    return packed, sf.view(torch.uint8), s2


def _mxfp8_linear(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    *bank, n, k = shape
    w = (torch.randn((*bank, n, k), generator=gen, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sf = torch.randint(
        124, 130, (*bank, n, k // 32), generator=gen, dtype=torch.uint8, device="cuda"
    )
    return w, sf


def _expert_routing(
    tokens: int, num_local: int, ep_rank: int, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    total_experts = num_local * (ep_rank + 1)
    expert_ids = torch.stack(
        [
            torch.tensor([(t * 3 + k) % total_experts for k in range(topk)], dtype=torch.int32)
            for t in range(tokens)
        ]
    ).cuda()
    scores = torch.linspace(0.15, 0.85, tokens * topk, dtype=torch.float32, device="cuda").reshape(
        tokens, topk
    )
    return expert_ids, scores


@pytest.mark.parametrize("cell", nvfp4_w4a16_mm.CELLS, ids=lambda c: c.why)
def test_nvfp4_w4a16_mm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows, n, k = cell.spec["rows"], cell.spec["n"], cell.spec["k"]
    x = _input(rows, k)
    w, sf, s2 = _nvfp4_linear((n, k), seed=101 + rows)
    certifying(nvfp4_w4a16_mm)
    with true_fp32_matmul():
        actual, expected = nvfp4_w4a16_mm(x, w, sf, s2), nvfp4_w4a16_mm.reference(x, w, sf, s2)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("cell", nvfp4_w4a16_experts.CELLS, ids=lambda c: c.why)
def test_nvfp4_w4a16_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    s = cell.spec
    tokens, num_local, ep_rank, topk = s["tokens"], s["num_local"], s["ep_rank"], s["topk"]
    inter, latent = s["inter"], s["latent"]
    x = _input(tokens, latent)
    expert_ids, scores = _expert_routing(tokens, num_local, ep_rank, topk)
    up_w, up_sf, up_s2 = _nvfp4_linear((num_local, inter, latent), seed=201 + tokens)
    dn_w, dn_sf, dn_s2 = _nvfp4_linear((num_local, latent, inter), seed=301 + tokens)
    certifying(nvfp4_w4a16_experts)
    args = (x, expert_ids, scores, up_w, up_sf, up_s2, dn_w, dn_sf, dn_s2, ep_rank, 10.0)
    with true_fp32_matmul():
        actual, expected = nvfp4_w4a16_experts(*args), nvfp4_w4a16_experts.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("cell", mxfp8_w8a16_mm.CELLS, ids=lambda c: c.why)
def test_mxfp8_w8a16_mm_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    rows, n, k = cell.spec["rows"], cell.spec["n"], cell.spec["k"]
    x = _input(rows, k)
    w, sf = _mxfp8_linear((n, k), seed=401 + rows)
    certifying(mxfp8_w8a16_mm)
    with true_fp32_matmul():
        actual, expected = mxfp8_w8a16_mm(x, w, sf), mxfp8_w8a16_mm.reference(x, w, sf)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("cell", mxfp8_w8a16_experts.CELLS, ids=lambda c: c.why)
def test_mxfp8_w8a16_experts_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    s = cell.spec
    tokens, num_local, ep_rank, topk = s["tokens"], s["num_local"], s["ep_rank"], s["topk"]
    inter, latent = s["inter"], s["latent"]
    x = _input(tokens, latent)
    expert_ids, scores = _expert_routing(tokens, num_local, ep_rank, topk)
    up_w, up_sf = _mxfp8_linear((num_local, inter, latent), seed=501 + tokens)
    dn_w, dn_sf = _mxfp8_linear((num_local, latent, inter), seed=601 + tokens)
    certifying(mxfp8_w8a16_experts)
    args = (x, expert_ids, scores, up_w, up_sf, dn_w, dn_sf, ep_rank, 10.0)
    with true_fp32_matmul():
        actual, expected = mxfp8_w8a16_experts(*args), mxfp8_w8a16_experts.reference(*args)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


def test_nvfp4_w4a16_experts_cross_chunk_accumulation() -> None:
    """Exercise slots.add_(chunk_slots) and the partial trailing chunk (num_local=65 > 64)."""
    num_local, inter, latent = 65, 128, 128
    x = _input(2, latent)
    expert_ids = torch.tensor([[0, 64], [64, 1]], dtype=torch.int32, device="cuda")
    scores = torch.tensor([[0.35, 0.75], [0.65, 0.25]], dtype=torch.float32, device="cuda")
    up_w, up_sf, up_s2 = _nvfp4_linear((num_local, inter, latent), seed=701)
    dn_w, dn_sf, dn_s2 = _nvfp4_linear((num_local, latent, inter), seed=702)
    args = (x, expert_ids, scores, up_w, up_sf, up_s2, dn_w, dn_sf, dn_s2, 0, 10.0)
    # Chunk-1-only control (route chunk-0 slots to remote sentinel 65) catches dropped chunk 0.
    chunk1_only_ids = torch.tensor([[65, 64], [64, 65]], dtype=torch.int32, device="cuda")
    with true_fp32_matmul():
        actual = nvfp4_w4a16_experts(*args)
        expected = nvfp4_w4a16_experts.reference(*args)
        chunk1_only = nvfp4_w4a16_experts.reference(
            x, chunk1_only_ids, scores, up_w, up_sf, up_s2, dn_w, dn_sf, dn_s2, 0, 10.0
        )
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    assert float((actual - chunk1_only).abs().max()) > 1e-2


def test_mxfp8_w8a16_experts_cross_chunk_accumulation() -> None:
    """Exercise slots.add_(chunk_slots) and the partial trailing chunk (num_local=65 > 64)."""
    num_local, inter, latent = 65, 128, 128
    x = _input(2, latent)
    expert_ids = torch.tensor([[0, 64], [64, 1]], dtype=torch.int32, device="cuda")
    scores = torch.tensor([[0.35, 0.75], [0.65, 0.25]], dtype=torch.float32, device="cuda")
    up_w, up_sf = _mxfp8_linear((num_local, inter, latent), seed=703)
    dn_w, dn_sf = _mxfp8_linear((num_local, latent, inter), seed=704)
    args = (x, expert_ids, scores, up_w, up_sf, dn_w, dn_sf, 0, 10.0)
    chunk1_only_ids = torch.tensor([[65, 64], [64, 65]], dtype=torch.int32, device="cuda")
    with true_fp32_matmul():
        actual = mxfp8_w8a16_experts(*args)
        expected = mxfp8_w8a16_experts.reference(*args)
        chunk1_only = mxfp8_w8a16_experts.reference(
            x, chunk1_only_ids, scores, up_w, up_sf, dn_w, dn_sf, 0, 10.0
        )
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
    assert float((actual - chunk1_only).abs().max()) > 1e-2
