# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract and parity tests for MtpEmbedEhNorm, MtpEmbedEhNormFp8, and MtpEmbedEhNormNvfp4."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import (
    TIE_WINDOW,
    Fp4Quantize,
    fp4_quantize,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.dense.mtp_eh_norm import (
    QUANT_FP8,
    QUANT_NVFP4,
    supports_mtp_embed_eh_norm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.mtp_embed_eh_norm import (
    mtp_embed_eh_norm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.mtp_embed_eh_norm_fp8 import (
    mtp_embed_eh_norm_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.mtp_embed_eh_norm_nvfp4 import (
    mtp_embed_eh_norm_nvfp4,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying, validating  # noqa: E402,F401

_NEEDS_BLACKWELL = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="requires Blackwell SM100/SM103/SM107 GPU",
)


def _unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``[rows, K // 2]`` bytes to ``[rows, K]`` E2M1 codes, normalizing -0 to +0."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2)
    return torch.where(codes == 8, torch.zeros_like(codes), codes)


def _swizzle_sf_indices(rows: int, cols: int, dev: torch.device) -> torch.Tensor:
    """Return 128x4-swizzled byte offsets for active ``[rows, cols]`` NVFP4 scale blocks."""
    r = torch.arange(rows, device=dev).view(-1, 1)
    c = torch.arange(cols, device=dev).view(1, -1)
    padded_cols = (cols + 3) // 4 * 4
    return (
        (c % 4)
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * (128 * padded_cols)
    )


def _scale_near_tie(x: torch.Tensor, q_scale: torch.Tensor) -> torch.Tensor:
    """Return ``[rows, K // 16]`` mask of blocks near an E4M3 scale rounding midpoint."""
    rows = x.shape[0]
    vecmax = x.float().reshape(rows, -1, 16).abs().amax(-1)
    unq = q_scale.float().reshape(()) * (vecmax / 6.0)
    lo = (unq * (1.0 - TIE_WINDOW)).clamp(max=448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    hi = (unq * (1.0 + TIE_WINDOW)).clamp(max=448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return lo != hi


def _make_inputs(
    rows: int, vocab: int, h: int, strided: bool, dev: torch.device, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=dev).manual_seed(seed)
    ids = torch.randint(0, vocab, (rows,), dtype=torch.int32, device=dev, generator=gen)
    emb_w = torch.randn((vocab, h), dtype=torch.bfloat16, device=dev, generator=gen)
    if strided:
        hidden_full = torch.randn((rows, h + 128), dtype=torch.bfloat16, device=dev, generator=gen)
        hidden = hidden_full[:, :h]
    else:
        hidden = torch.randn((rows, h), dtype=torch.bfloat16, device=dev, generator=gen)
    enorm = torch.randn((h,), dtype=torch.bfloat16, device=dev, generator=gen)
    hnorm = torch.randn((h,), dtype=torch.bfloat16, device=dev, generator=gen)
    return ids, emb_w, hidden, enorm, hnorm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA tensors")
def test_mtp_embed_eh_norm_scalar_scale() -> None:
    inputs = _make_inputs(1, 8, 64, False, torch.device("cuda"), seed=9)
    scale = torch.tensor(2.5, dtype=torch.float32, device="cuda")
    for quant, op in ((QUANT_FP8, mtp_embed_eh_norm_fp8), (QUANT_NVFP4, mtp_embed_eh_norm_nvfp4)):
        assert supports_mtp_embed_eh_norm(*inputs, quant=quant, q_scale=scale)
        op.is_valid(*inputs, 1e-6, scale)


@_NEEDS_BLACKWELL
@pytest.mark.parametrize("cell", mtp_embed_eh_norm.CELLS, ids=lambda c: c.why)
def test_mtp_embed_eh_norm_certified_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(mtp_embed_eh_norm)
    spec = cell.spec
    dev = torch.device("cuda")
    ids, emb_w, hidden, enorm, hnorm = _make_inputs(
        spec["rows"], spec["vocab"], spec["h"], spec["strided"], dev, seed=11
    )
    if spec["rows"] == 1:
        ids[0] = spec["vocab"] + 5
    got = mtp_embed_eh_norm(ids, emb_w, hidden, enorm, hnorm, 1e-6)
    ref = mtp_embed_eh_norm.reference(ids, emb_w, hidden, enorm, hnorm, 1e-6)
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)
    if spec["rows"] == 1:
        assert bool((got[0, : spec["h"]] == 0).all())


@_NEEDS_BLACKWELL
def test_mtp_embed_eh_norm_invalid_id_zero_eps() -> None:
    """Invalid token IDs stay zero without NaN when eps=0.0 across BF16, FP8, and NVFP4."""
    dev = torch.device("cuda")
    rows, vocab, h = 3, 64, 512
    _, emb_w, hidden, enorm, hnorm = _make_inputs(rows, vocab, h, False, dev, seed=19)
    ids = torch.tensor([0, -1, vocab + 5], dtype=torch.int32, device=dev)
    fp8_scale = torch.tensor([0.05], dtype=torch.float32, device=dev)
    nvfp4_scale = torch.tensor([2.5], dtype=torch.float32, device=dev)

    with validating(mtp_embed_eh_norm, mtp_embed_eh_norm_fp8, mtp_embed_eh_norm_nvfp4):
        got = mtp_embed_eh_norm(ids, emb_w, hidden, enorm, hnorm, 0.0)
        got_fp8_bf16, got_fp8 = mtp_embed_eh_norm_fp8(
            ids, emb_w, hidden, enorm, hnorm, 0.0, fp8_scale
        )
        got_nv_bf16, got_nv_q, got_nv_sf = mtp_embed_eh_norm_nvfp4(
            ids, emb_w, hidden, enorm, hnorm, 0.0, nvfp4_scale
        )

    ref = mtp_embed_eh_norm.reference(ids, emb_w, hidden, enorm, hnorm, 0.0)
    assert not torch.isnan(got).any() and not torch.isnan(ref).any()
    assert bool((got[1:, :h] == 0).all()) and bool((ref[1:, :h] == 0).all())
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)

    assert not torch.isnan(got_fp8_bf16).any() and not torch.isnan(got_fp8.float()).any()
    assert bool((got_fp8_bf16[1:, :h] == 0).all())
    assert bool((got_fp8[1:, :h].float() == 0).all())

    assert not torch.isnan(got_nv_bf16).any()
    assert bool((got_nv_bf16[1:, :h] == 0).all())
    assert bool((got_nv_q[1:, : h // 2] == 0).all())
    sf_2d = got_nv_sf[_swizzle_sf_indices(rows, (2 * h) // 16, dev)]
    assert bool((sf_2d[1:, : h // 16] == 0).all())


@_NEEDS_BLACKWELL
@pytest.mark.parametrize("cell", mtp_embed_eh_norm_fp8.CELLS, ids=lambda c: c.why)
def test_mtp_embed_eh_norm_fp8_certified_cells(cell: Cell, certifying: Callable[..., None]) -> None:  # noqa: F811
    certifying(mtp_embed_eh_norm_fp8)
    spec = cell.spec
    dev = torch.device("cuda")
    ids, emb_w, hidden, enorm, hnorm = _make_inputs(
        spec["rows"], spec["vocab"], spec["h"], spec["strided"], dev, seed=23
    )
    q_scale = torch.tensor([0.05], dtype=torch.float32, device=dev)
    scale = q_scale.squeeze() if spec["strided"] else q_scale
    got_bf16, got_fp8 = mtp_embed_eh_norm_fp8(ids, emb_w, hidden, enorm, hnorm, 1e-6, scale)
    ref_bf16, ref_fp8 = mtp_embed_eh_norm_fp8.reference(
        ids, emb_w, hidden, enorm, hnorm, 1e-6, q_scale
    )
    torch.testing.assert_close(got_bf16, ref_bf16, atol=1e-2, rtol=1e-2)
    inv_s = 1.0 / q_scale.float().reshape(())
    expected_fp8 = torch.clamp(got_bf16.float() * inv_s, -448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.equal(got_fp8.view(torch.uint8), expected_fp8.view(torch.uint8))
    torch.testing.assert_close(got_fp8.float(), ref_fp8.float(), atol=0.25, rtol=0.05)


@_NEEDS_BLACKWELL
@pytest.mark.parametrize("cell", mtp_embed_eh_norm_nvfp4.CELLS, ids=lambda c: c.why)
def test_mtp_embed_eh_norm_nvfp4_certified_cells(
    cell: Cell,
    certifying: Callable[..., None],  # noqa: F811
) -> None:
    certifying(mtp_embed_eh_norm_nvfp4)
    spec = cell.spec
    dev = torch.device("cuda")
    rows, h = spec["rows"], spec["h"]
    cols = (2 * h) // 16
    ids, emb_w, hidden, enorm, hnorm = _make_inputs(
        rows, spec["vocab"], h, spec["strided"], dev, seed=37
    )
    q_scale = torch.tensor([3.25], dtype=torch.float32, device=dev)
    scale = q_scale.squeeze() if spec["strided"] else q_scale
    got_bf16, got_q, got_sf = mtp_embed_eh_norm_nvfp4(ids, emb_w, hidden, enorm, hnorm, 1e-6, scale)
    ref_bf16, ref_q, ref_sf = mtp_embed_eh_norm_nvfp4.reference(
        ids, emb_w, hidden, enorm, hnorm, 1e-6, q_scale
    )
    torch.testing.assert_close(got_bf16, ref_bf16, atol=1e-2, rtol=1e-2)
    assert got_q.shape == ref_q.shape and got_sf.shape == ref_sf.shape
    # Check exact agreement against fp4_quantize on the kernel's own BF16 output,
    # including 128x4 scale swizzle and zeroed padding rows [rows:padded_rows].
    exp_q, exp_sf = fp4_quantize(got_bf16, q_scale, 16)
    assert torch.equal(got_q, exp_q)
    assert torch.equal(got_sf, exp_sf)

    # Verify packed codes and scale bytes independently against pure-PyTorch reference.
    agree = (got_bf16.view(torch.int16) == ref_bf16.view(torch.int16)).view(rows, cols, 16).all(-1)
    assert agree.float().mean().item() >= 0.9
    sf_idx = _swizzle_sf_indices(rows, cols, dev)
    active = torch.zeros(got_sf.shape, dtype=torch.bool, device=dev)
    active[sf_idx.reshape(-1)] = True
    assert torch.equal(got_sf[~active], ref_sf[~active])
    assert bool((got_sf[~active] == 0).all())

    sf_tie = _scale_near_tie(ref_bf16, q_scale)
    el_tie = Fp4Quantize.near_tie(fp4_quantize.scaled(ref_bf16, q_scale, 16)).view(rows, cols, 16)
    assert sf_tie.float().mean().item() <= 0.025
    assert el_tie.float().mean().item() <= 0.025

    keep_sf = agree & ~sf_tie
    assert torch.equal(got_sf[sf_idx][keep_sf], ref_sf[sf_idx][keep_sf])
    keep_code = keep_sf.unsqueeze(-1) & ~el_tie
    got_codes = _unpack_e2m1(got_q).view(rows, cols, 16)
    ref_codes = _unpack_e2m1(ref_q).view(rows, cols, 16)
    assert torch.equal(got_codes[keep_code], ref_codes[keep_code])
