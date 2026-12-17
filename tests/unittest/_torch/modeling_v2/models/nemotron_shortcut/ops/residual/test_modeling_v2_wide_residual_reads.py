# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU unit tests for WideResidualReads and its FP8/NVFP4 fused epilogue variants."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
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

__extra_import_path__ = ["../../../.."]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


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
    streams_ref = streams.clone() if not s["broadcast"] else streams
    ref_streams, ref_outs = wide_residual_reads.reference(
        streams_ref, pending, reads, 1e-6, keep=s["keep"]
    )
    got_streams, got_outs = wide_residual_reads(streams, pending, reads, 1e-6, keep=s["keep"])
    if ref_streams is None:
        assert got_streams is None
    else:
        torch.testing.assert_close(got_streams, ref_streams, rtol=0.0, atol=0.0)
    for got, ref in zip(got_outs, ref_outs):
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
    scale = torch.tensor([0.5], dtype=torch.float32, device="cuda")
    q_scales = tuple(scale if flag else None for flag in s["q_mask"])
    ref_s, ref_outs, ref_qs = wide_residual_reads_fp8.reference(
        streams.clone(), pending, reads, 1e-6, q_scales
    )
    got_s, got_outs, got_qs = wide_residual_reads_fp8(streams, pending, reads, 1e-6, q_scales)
    torch.testing.assert_close(got_s, ref_s, rtol=0.0, atol=0.0)
    for g, r in zip(got_outs, ref_outs):
        assert_within_ulp(g, r, element_ulp=2.0, rms_ulp=0.5)
    for g, gq, rq, qs in zip(got_outs, got_qs, ref_qs, q_scales):
        if rq is None:
            assert gq is None
        else:
            exp_q, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(g, qs)
            assert torch.equal(gq.view(torch.uint8), exp_q.view(torch.uint8))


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
    scale = torch.tensor([1.5], dtype=torch.float32, device="cuda")
    q_scales = tuple(scale if flag else None for flag in s["q_mask"])
    ref_s, ref_outs, ref_qs, ref_sfs = wide_residual_reads_nvfp4.reference(
        streams.clone(), pending, reads, 1e-6, q_scales
    )
    got_s, got_outs, got_qs, got_sfs = wide_residual_reads_nvfp4(
        streams, pending, reads, 1e-6, q_scales
    )
    torch.testing.assert_close(got_s, ref_s, rtol=0.0, atol=0.0)
    for g, r in zip(got_outs, ref_outs):
        assert_within_ulp(g, r, element_ulp=2.0, rms_ulp=0.5)
    for g, gq, gsf, qs in zip(got_outs, got_qs, got_sfs, q_scales):
        if qs is None:
            assert gq is None and gsf is None
        else:
            exp_q, exp_sf = fp4_quantize(g, qs, 16)
            assert torch.equal(gq, exp_q)
            assert torch.equal(
                gsf.view(torch.uint8).reshape(-1), exp_sf.view(torch.uint8).reshape(-1)
            )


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
    ref_s, ref_outs, (_ref_q0, _ref_sf0), _ref_q1 = wide_residual_reads_nvfp4_fp8.reference(
        streams.clone(), pending, reads, 1e-6, nvfp4_scale, fp8_scale
    )
    got_s, got_outs, (got_q0, got_sf0), got_q1 = wide_residual_reads_nvfp4_fp8(
        streams, pending, reads, 1e-6, nvfp4_scale, fp8_scale
    )
    torch.testing.assert_close(got_s, ref_s, rtol=0.0, atol=0.0)
    assert_within_ulp(got_outs[0], ref_outs[0], element_ulp=2.0, rms_ulp=0.5)
    assert_within_ulp(got_outs[1], ref_outs[1], element_ulp=2.0, rms_ulp=0.5)
    exp_q0, exp_sf0 = fp4_quantize(got_outs[0], nvfp4_scale, 16)
    exp_q1, _ = torch.ops.tensorrt_llm.static_quantize_e4m3_per_tensor(got_outs[1], fp8_scale)
    assert torch.equal(got_q0, exp_q0)
    assert torch.equal(got_sf0.view(torch.uint8).reshape(-1), exp_sf0.view(torch.uint8).reshape(-1))
    assert torch.equal(got_q1.view(torch.uint8), exp_q1.view(torch.uint8))


def test_wide_residual_reads_guards() -> None:
    streams, pending, reads = _build_wide(4, 3, 512, 1, seed=19)
    with pytest.raises(AssertionError, match="eps"):
        with validating(wide_residual_reads):
            wide_residual_reads(streams, pending, reads, -1e-6)
