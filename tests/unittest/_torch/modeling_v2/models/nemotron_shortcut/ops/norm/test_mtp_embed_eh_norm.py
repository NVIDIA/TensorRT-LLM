# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract and parity tests for MtpEmbedEhNorm, MtpEmbedEhNormFp8, and MtpEmbedEhNormNvfp4."""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.mtp_embed_eh_norm import (
    mtp_embed_eh_norm,
    supports_mtp_embed_eh_norm,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.mtp_embed_eh_norm_fp8 import (
    mtp_embed_eh_norm_fp8,
)
from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.norm.mtp_embed_eh_norm_nvfp4 import (
    mtp_embed_eh_norm_nvfp4,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

_NEEDS_BLACKWELL = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires Blackwell SM100/SM103 (e2m1 / PDL)",
)


def _make_inputs(rows: int, vocab: int, h: int, strided: bool, dev: torch.device, seed: int):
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


@pytest.mark.cpu_only
def test_mtp_embed_eh_norm_cpu_contracts():
    ids = torch.tensor([0, -1, 100], dtype=torch.int32)
    emb_w = torch.randn((16, 64), dtype=torch.bfloat16)
    hidden = torch.randn((3, 64), dtype=torch.bfloat16)
    enorm = torch.ones((64,), dtype=torch.bfloat16)
    hnorm = torch.ones((64,), dtype=torch.bfloat16)
    # CPU tensors must be rejected cleanly by supports_mtp_embed_eh_norm / is_valid.
    assert not supports_mtp_embed_eh_norm(ids, emb_w, hidden, enorm, hnorm)
    with pytest.raises(AssertionError, match="unsupported mtp_embed_eh_norm"):
        mtp_embed_eh_norm.is_valid(ids, emb_w, hidden, enorm, hnorm, 1e-6)
    # Reference zeros out-of-range token embeddings rather than reading embed[0].
    ref = mtp_embed_eh_norm.reference(ids, emb_w, hidden, enorm, hnorm, 1e-6)
    assert ref.shape == (3, 128)
    assert bool((ref[1, :64] == 0).all()) and bool((ref[2, :64] == 0).all())


@_NEEDS_BLACKWELL
@pytest.mark.parametrize("cell", mtp_embed_eh_norm.CELLS, ids=lambda c: c.why)
def test_mtp_embed_eh_norm_certified_cells(cell, certifying):  # noqa: F811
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
@pytest.mark.parametrize("cell", mtp_embed_eh_norm_fp8.CELLS, ids=lambda c: c.why)
def test_mtp_embed_eh_norm_fp8_certified_cells(cell, certifying):  # noqa: F811
    certifying(mtp_embed_eh_norm_fp8)
    spec = cell.spec
    dev = torch.device("cuda")
    ids, emb_w, hidden, enorm, hnorm = _make_inputs(
        spec["rows"], spec["vocab"], spec["h"], spec["strided"], dev, seed=23
    )
    q_scale = torch.tensor([0.05], dtype=torch.float32, device=dev)
    got_bf16, got_fp8 = mtp_embed_eh_norm_fp8(ids, emb_w, hidden, enorm, hnorm, 1e-6, q_scale)
    ref_bf16, ref_fp8 = mtp_embed_eh_norm_fp8.reference(
        ids, emb_w, hidden, enorm, hnorm, 1e-6, q_scale
    )
    torch.testing.assert_close(got_bf16, ref_bf16, atol=1e-2, rtol=1e-2)
    expected_fp8 = torch.clamp(got_bf16.float() / q_scale.float(), -448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    assert torch.equal(got_fp8.view(torch.uint8), expected_fp8.view(torch.uint8))
    torch.testing.assert_close(got_fp8.float(), ref_fp8.float(), atol=0.25, rtol=0.05)


@_NEEDS_BLACKWELL
@pytest.mark.parametrize("cell", mtp_embed_eh_norm_nvfp4.CELLS, ids=lambda c: c.why)
def test_mtp_embed_eh_norm_nvfp4_certified_cells(cell, certifying):  # noqa: F811
    certifying(mtp_embed_eh_norm_nvfp4)
    spec = cell.spec
    dev = torch.device("cuda")
    ids, emb_w, hidden, enorm, hnorm = _make_inputs(
        spec["rows"], spec["vocab"], spec["h"], spec["strided"], dev, seed=37
    )
    q_scale = torch.tensor([1.0], dtype=torch.float32, device=dev)
    got_bf16, got_q, got_sf = mtp_embed_eh_norm_nvfp4(
        ids, emb_w, hidden, enorm, hnorm, 1e-6, q_scale
    )
    ref_bf16, ref_q, ref_sf = mtp_embed_eh_norm_nvfp4.reference(
        ids, emb_w, hidden, enorm, hnorm, 1e-6, q_scale
    )
    torch.testing.assert_close(got_bf16, ref_bf16, atol=1e-2, rtol=1e-2)
    assert got_q.shape == ref_q.shape and got_sf.shape == ref_sf.shape
    # Check exact agreement against fp4_quantize on the kernel's own BF16 output,
    # including 128x4 scale swizzle and zeroed padding rows [rows:padded_rows].
    from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

    exp_q, exp_sf = fp4_quantize(got_bf16, q_scale, 16)
    assert torch.equal(got_q, exp_q)
    assert torch.equal(got_sf, exp_sf)
