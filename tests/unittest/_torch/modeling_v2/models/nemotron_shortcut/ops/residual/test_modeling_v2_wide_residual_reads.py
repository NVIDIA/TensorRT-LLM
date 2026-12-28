# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for WideResidualReads and its FP8/NVFP4 fused epilogue variants."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.kernels.dense.wide_residual import (
    supports_wide_residual_reads,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.residual.wide_residual_reads import (
    wide_residual_reads,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.residual.wide_residual_reads_fp8 import (
    wide_residual_reads_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.residual.wide_residual_reads_nvfp4 import (
    wide_residual_reads_nvfp4,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.residual.wide_residual_reads_nvfp4_fp8 import (
    wide_residual_reads_nvfp4_fp8,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() not in (100, 103, 107),
    reason="requires Blackwell SM100/SM103/SM107 GPU",
)


def _build_wide(
    tokens: int,
    n_streams: int,
    hidden: int,
    num_reads: int,
    seed: int,
    *,
    broadcast: bool = False,
    write_parts: int = 1,
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    if broadcast:
        base = torch.randn((tokens, 1, hidden), generator=g, device="cuda", dtype=torch.float32)
        streams = base.expand(tokens, n_streams, hidden)
    else:
        streams = torch.randn(
            (tokens, n_streams, hidden), generator=g, device="cuda", dtype=torch.float32
        )
    pending = None
    if write_parts > 0:
        updates = tuple(
            torch.randn((tokens, hidden), generator=g, device="cuda", dtype=torch.bfloat16)
            for _ in range(write_parts)
        )
        update = updates[0] if write_parts == 1 else updates
        write = torch.randn((n_streams,), generator=g, device="cuda", dtype=torch.float32)
        retain = torch.randn((n_streams,), generator=g, device="cuda", dtype=torch.float32)
        pending = (update, write, retain)
    reads = tuple(
        (
            torch.randn((n_streams,), generator=g, device="cuda", dtype=torch.float32),
            torch.randn((hidden,), generator=g, device="cuda", dtype=torch.bfloat16),
        )
        for _ in range(num_reads)
    )
    return streams, pending, reads


@pytest.mark.parametrize(
    "cell", wide_residual_reads.CELLS, ids=[c.why[:48] for c in wide_residual_reads.CELLS]
)
def test_wide_residual_reads_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Bit-identical updated streams and BF16 RMSNorm reads across split=1,2,4 and broadcast."""
    certifying(wide_residual_reads)
    s = cell.spec
    streams, pending, reads = _build_wide(
        s["tokens"],
        s["streams"],
        s["hidden"],
        s["num_reads"],
        cell.seed_base(),
        broadcast=s["broadcast"],
        write_parts=s["write_parts"],
    )
    # Build an independent storage snapshot preserving zero stream stride for broadcast inputs.
    streams_ref = (
        streams[:, :1, :].clone().expand_as(streams) if s["broadcast"] else streams.clone()
    )
    ref_streams, ref_outs = wide_residual_reads.reference(
        streams_ref, pending, reads, 1e-6, keep=s["keep"]
    )
    got_streams, got_outs = wide_residual_reads(streams, pending, reads, 1e-6, keep=s["keep"])
    if ref_streams is None:
        assert got_streams is None
    else:
        torch.testing.assert_close(got_streams, ref_streams, rtol=0.0, atol=0.0)
    if s["broadcast"]:
        # Broadcast storage must never be overwritten by the kernel.
        torch.testing.assert_close(streams, streams_ref, rtol=0.0, atol=0.0)
        if pending is None:
            assert got_streams is streams
        elif s["keep"]:
            assert got_streams is not streams
    elif pending is not None and s["keep"]:
        assert got_streams is streams
    assert len(got_outs) == len(ref_outs) == len(reads)
    for got, ref in zip(got_outs, ref_outs, strict=True):
        assert_within_ulp(got, ref, element_ulp=2.0, rms_ulp=0.5)


@pytest.mark.parametrize(
    "cell", wide_residual_reads_fp8.CELLS, ids=[c.why[:48] for c in wide_residual_reads_fp8.CELLS]
)
def test_wide_residual_reads_fp8_certified_cells(cell, certifying) -> None:  # noqa: F811
    """BF16 reads within 2 ULP and bit-identical static FP8 E4M3 fused epilogue."""
    certifying(wide_residual_reads_fp8)
    s = cell.spec
    streams, pending, reads = _build_wide(
        s["tokens"], s["streams"], s["hidden"], s["num_reads"], cell.seed_base()
    )
    fp8_scales = tuple(
        torch.tensor([0.5 + 0.25 * i], dtype=torch.float32, device="cuda") if flag else None
        for i, flag in enumerate(s["q_mask"])
    )
    ref_s, ref_outs, ref_qs = wide_residual_reads_fp8.reference(
        streams.clone(), pending, reads, 1e-6, fp8_scales
    )
    got_s, got_outs, got_qs = wide_residual_reads_fp8(streams, pending, reads, 1e-6, fp8_scales)
    torch.testing.assert_close(got_s, ref_s, rtol=0.0, atol=0.0)
    assert len(got_outs) == len(ref_outs) == len(got_qs) == len(ref_qs) == len(fp8_scales)
    for g, r in zip(got_outs, ref_outs, strict=True):
        assert_within_ulp(g, r, element_ulp=2.0, rms_ulp=0.5)
    for g, gq, rq, qs in zip(got_outs, got_qs, ref_qs, fp8_scales, strict=True):
        if qs is None:
            assert gq is None and rq is None
        else:
            assert gq is not None and rq is not None
            assert gq.dtype == torch.float8_e4m3fn and rq.dtype == torch.float8_e4m3fn
            assert gq.shape == rq.shape
            exp_q, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(g, qs)
            assert torch.equal(gq.view(torch.uint8), exp_q.view(torch.uint8))
            match_rate = (gq.view(torch.uint8) == rq.view(torch.uint8)).float().mean().item()
            assert match_rate >= 0.90, f"FP8 reference code agreement too low: {match_rate:.3f}"


@pytest.mark.parametrize(
    "cell",
    wide_residual_reads_nvfp4.CELLS,
    ids=[c.why[:48] for c in wide_residual_reads_nvfp4.CELLS],
)
def test_wide_residual_reads_nvfp4_certified_cells(cell, certifying) -> None:  # noqa: F811
    """BF16 reads within 2 ULP and bit-identical NVFP4 fused epilogue codes and scales."""
    certifying(wide_residual_reads_nvfp4)
    s = cell.spec
    streams, pending, reads = _build_wide(
        s["tokens"], s["streams"], s["hidden"], s["num_reads"], cell.seed_base()
    )
    nvfp4_scales = tuple(
        torch.tensor([1.5 + 0.5 * i], dtype=torch.float32, device="cuda") if flag else None
        for i, flag in enumerate(s["q_mask"])
    )
    ref_s, ref_outs, ref_qs, ref_sfs = wide_residual_reads_nvfp4.reference(
        streams.clone(), pending, reads, 1e-6, nvfp4_scales
    )
    got_s, got_outs, got_qs, got_sfs = wide_residual_reads_nvfp4(
        streams, pending, reads, 1e-6, nvfp4_scales
    )
    torch.testing.assert_close(got_s, ref_s, rtol=0.0, atol=0.0)
    assert (
        len(got_outs)
        == len(ref_outs)
        == len(got_qs)
        == len(ref_qs)
        == len(got_sfs)
        == len(ref_sfs)
        == len(nvfp4_scales)
    )
    for g, r in zip(got_outs, ref_outs, strict=True):
        assert_within_ulp(g, r, element_ulp=2.0, rms_ulp=0.5)
    for g, gq, gsf, rq, rsf, qs in zip(
        got_outs, got_qs, got_sfs, ref_qs, ref_sfs, nvfp4_scales, strict=True
    ):
        if qs is None:
            assert gq is None and gsf is None and rq is None and rsf is None
        else:
            assert gq.dtype == torch.uint8 and rq.dtype == torch.uint8
            assert gq.shape == rq.shape and gsf.dtype == rsf.dtype
            exp_q, exp_sf = fp4_quantize(g, qs, 16)
            assert torch.equal(gq, exp_q)
            assert torch.equal(
                gsf.view(torch.uint8).reshape(-1), exp_sf.view(torch.uint8).reshape(-1)
            )
            sf_match = (
                (gsf.view(torch.uint8).reshape(-1) == rsf.view(torch.uint8).reshape(-1))
                .float()
                .mean()
                .item()
            )
            assert sf_match >= 0.85, f"NVFP4 reference scale agreement too low: {sf_match:.3f}"


@pytest.mark.parametrize(
    "cell",
    wide_residual_reads_nvfp4_fp8.CELLS,
    ids=[c.why[:48] for c in wide_residual_reads_nvfp4_fp8.CELLS],
)
def test_wide_residual_reads_nvfp4_fp8_certified_cells(cell, certifying) -> None:  # noqa: F811
    """Dual read with NVFP4 read 0 and FP8 read 1 in one launch."""
    certifying(wide_residual_reads_nvfp4_fp8)
    s = cell.spec
    streams, pending, reads = _build_wide(
        s["tokens"], s["streams"], s["hidden"], 2, cell.seed_base()
    )
    nvfp4_scale = torch.tensor([1.5], dtype=torch.float32, device="cuda")
    fp8_scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    ref_s, ref_outs, (ref_q0, ref_sf0), ref_q1 = wide_residual_reads_nvfp4_fp8.reference(
        streams.clone(), pending, reads, 1e-6, nvfp4_scale, fp8_scale
    )
    got_s, got_outs, (got_q0, got_sf0), got_q1 = wide_residual_reads_nvfp4_fp8(
        streams, pending, reads, 1e-6, nvfp4_scale, fp8_scale
    )
    torch.testing.assert_close(got_s, ref_s, rtol=0.0, atol=0.0)
    assert len(got_outs) == len(ref_outs) == 2
    assert_within_ulp(got_outs[0], ref_outs[0], element_ulp=2.0, rms_ulp=0.5)
    assert_within_ulp(got_outs[1], ref_outs[1], element_ulp=2.0, rms_ulp=0.5)
    assert got_q0.dtype == torch.uint8 and ref_q0.dtype == torch.uint8
    assert got_q0.shape == ref_q0.shape and got_sf0.dtype == ref_sf0.dtype
    assert got_q1.dtype == torch.float8_e4m3fn and ref_q1.dtype == torch.float8_e4m3fn
    assert got_q1.shape == ref_q1.shape
    exp_q0, exp_sf0 = fp4_quantize(got_outs[0], nvfp4_scale, 16)
    exp_q1, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(got_outs[1], fp8_scale)
    assert torch.equal(got_q0, exp_q0)
    assert torch.equal(got_sf0.view(torch.uint8).reshape(-1), exp_sf0.view(torch.uint8).reshape(-1))
    assert torch.equal(got_q1.view(torch.uint8), exp_q1.view(torch.uint8))
    sf_match = (
        (got_sf0.view(torch.uint8).reshape(-1) == ref_sf0.view(torch.uint8).reshape(-1))
        .float()
        .mean()
        .item()
    )
    q1_match = (got_q1.view(torch.uint8) == ref_q1.view(torch.uint8)).float().mean().item()
    assert sf_match >= 0.85 and q1_match >= 0.90


def test_wide_residual_reads_guards() -> None:
    streams, pending, reads = _build_wide(4, 3, 512, 1, seed=19)
    with pytest.raises(AssertionError, match="eps"):
        with validating(wide_residual_reads):
            wide_residual_reads(streams, pending, reads, -1e-6)

    # Single-element update tuple must be accepted by both kernel and reference without IndexError.
    u, write, retain = pending
    pending_one_tuple = ((u,), write, retain)
    ref_s, ref_outs = wide_residual_reads.reference(
        streams.clone(), pending_one_tuple, reads, 1e-6, keep=True
    )
    got_s, got_outs = wide_residual_reads(
        streams.clone(), pending_one_tuple, reads, 1e-6, keep=True
    )
    torch.testing.assert_close(got_s, ref_s, rtol=0.0, atol=0.0)
    assert_within_ulp(got_outs[0], ref_outs[0], element_ulp=2.0, rms_ulp=0.5)

    # Non-contiguous stream stride (padded inner dimension) must be rejected without copying.
    padded_backing = torch.randn((4, 3, 520), dtype=torch.float32, device="cuda")
    assert not supports_wide_residual_reads(padded_backing[:, :, :512], pending, reads)

    # Overlapping token rows must be rejected for kept in-place stream writes.
    flat = torch.randn((8 * 512,), dtype=torch.float32, device="cuda")
    overlapping_streams = torch.as_strided(flat, (4, 3, 512), (512, 512, 1))
    with pytest.raises(AssertionError, match="unsupported"):
        with validating(wide_residual_reads):
            wide_residual_reads(overlapping_streams, pending, reads, 1e-6, keep=True)

    # Stream storage aliasing a pending gain vector must be rejected for kept in-place writes.
    aliased_write = streams.reshape(-1)[:3]
    with pytest.raises(AssertionError, match="unsupported"):
        with validating(wide_residual_reads):
            wide_residual_reads(streams, (u, aliased_write, retain), reads, 1e-6, keep=True)
