# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for Hy4-Flash target-local op ``ops/attention/flashinfer_sparse_mla``."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.hyv4_flash.hy4_flash_fp8__sm_103__unified.ops.attention.flashinfer_sparse_mla import (  # noqa: E501
    DEFAULT_SOFTMAX_SCALE,
    KV_HEAD_DIM,
    KV_LORA_RANK,
    TOKENS_PER_BLOCK,
    WORKSPACE_BYTES,
    counter_bytes,
    flashinfer_sparse_mla,
)

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import assert_within_ulp, certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "flashinfer_sparse_mla requires a CUDA device"

DEVICE = "cuda"
# Non-trivial FP8 dequantization scale (different from 1.0 to verify both bmm1_scale and bmm2_scale).
_FP8_KV_SCALE = 0.75
_FP8_Q_SCALE = 0.85

# Band derivation (measured across all 18 cells on SM_103):
# - BF16: scores and softmax run in FP32, probabilities round to BF16 (2**-9 relative) before
#   P @ V and output rounds once to BF16 (1 ulp = 2**-8). Measured: min_cos=0.999995,
#   max_rel_rms=0.00301 (0.77 ulp), max_p999_rel=0.00559, max_abs=0.00781.
_BF16_BAND = dict(element_ulp=4.0, rms_ulp=1.0)
_BF16_MIN_COS = 0.99995
# - FP8 (E4M3): probabilities round to E4M3 (2**-4 relative above 2**-6, 2**-10 below) before
#   P @ V (theoretical rel RMS ~ 2**-4 / sqrt(3) = 0.0361). Measured: min_cos=0.999673,
#   max_rel_rms=0.02558, max_p999_rel=0.02821, max_abs=0.03125. Wrong-variant negative
#   controls below confirm >5x separation.
_FP8_MAX_REL_RMS = 2**-4  # 0.0625
_FP8_MAX_P999_REL = 0.06
_FP8_MIN_COS = 0.999
# - Base-2 LSE stays in FP32 on both BF16 and FP8 paths (measured max abs err 1.91e-06).
_LSE_ATOL = 1e-4
_LSE_RTOL = 1e-5


def _build_args(spec: dict, seed: int) -> dict:
    """Build deterministic inputs for one ``FlashinferSparseMla`` cell.

    ``num_pages`` is sized independently of ``rows`` (pool slots != batch size). When
    ``coalesced_layers > 1`` is set, the pool simulates a layer-interleaved ``KVCacheManagerV2``
    storage where sibling layers are filled with NaN so any out-of-layer read fails loudly.
    """
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    rows = spec["rows"]
    heads = spec["heads"]
    top_k = spec["top_k"]
    dtype = spec["dtype"]
    num_pages = spec["num_pages"]
    use_sinks = spec.get("sinks", True)
    return_lse = spec.get("return_lse", False)
    tensor_scales = spec.get("tensor_scales", False)
    prealloc = spec.get("prealloc", False)
    coalesced_layers = spec.get("coalesced_layers", 1)
    seq_lens_gt_topk = spec.get("seq_lens_gt_topk", False)

    if coalesced_layers > 1:
        # Allocate [num_pages, coalesced_layers, TOKENS_PER_BLOCK, KV_HEAD_DIM] where only
        # layer 1 has finite data and all sibling layers contain NaN. View as contiguous
        # [num_pages * coalesced_layers, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM] with global row ids.
        slots_per_layer = num_pages // coalesced_layers
        assert slots_per_layer >= 1
        storage = torch.full(
            (slots_per_layer, coalesced_layers, TOKENS_PER_BLOCK, KV_HEAD_DIM),
            float("nan"),
            dtype=torch.float32,
            device=DEVICE,
        )
        storage[:, 1] = 0.5 * torch.randn(
            slots_per_layer, TOKENS_PER_BLOCK, KV_HEAD_DIM, generator=g, device=DEVICE
        )
        kv_cache = storage.to(dtype).reshape(
            slots_per_layer * coalesced_layers, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM
        )
        valid_pool_rows = (
            (torch.arange(slots_per_layer, device=DEVICE) * coalesced_layers + 1)[:, None]
            * TOKENS_PER_BLOCK
            + torch.arange(TOKENS_PER_BLOCK, device=DEVICE)[None, :]
        ).reshape(-1)
    else:
        # Fill valid pages with Gaussian values and leave a few trailing unreferenced pages
        # set to NaN to prove padding past `lengths` is never read.
        kv_cache = (
            0.5
            * torch.randn(num_pages, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM, generator=g, device=DEVICE)
        ).to(dtype)
        # Keep at least top_k valid rows; mark 4 unreferenced pages as NaN when space allows.
        valid_pages = max(num_pages - 4, (top_k + TOKENS_PER_BLOCK - 1) // TOKENS_PER_BLOCK)
        if valid_pages < num_pages:
            kv_cache[valid_pages:] = torch.tensor(float("nan"), dtype=dtype, device=DEVICE)
        valid_pool_rows = torch.arange(valid_pages * TOKENS_PER_BLOCK, device=DEVICE)

    query = (0.5 * torch.randn(rows, heads, KV_HEAD_DIM, generator=g, device=DEVICE)).to(dtype)

    # Mix short, medium, and full-top_k active lengths across rows (always >= 1).
    if rows == 1:
        lengths = torch.tensor([min(top_k, 137)], dtype=torch.int32, device=DEVICE)
    else:
        lengths = torch.randint(1, top_k + 1, (rows,), generator=g, device=DEVICE, dtype=torch.int32)
        lengths[0] = 1
        lengths[-1] = top_k
        if rows >= 4:
            lengths[1] = 7
            lengths[2] = TOKENS_PER_BLOCK + 3
    if seq_lens_gt_topk:
        lengths = lengths.clone()
        lengths[-1] = top_k + 1500

    eff_lens = lengths.clamp(max=top_k)
    pool_count = valid_pool_rows.numel()
    pick = torch.randint(0, pool_count, (rows, top_k), generator=g, device=DEVICE)
    indices = valid_pool_rows[pick].to(torch.int32)
    col = torch.arange(top_k, device=DEVICE)
    indices = torch.where(col[None, :] < eff_lens[:, None], indices, -1)

    sinks = (
        torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32) * 1.5
        if use_sinks
        else None
    )
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=DEVICE)
    counter = torch.zeros(counter_bytes(rows, heads, sm_count), dtype=torch.uint8, device=DEVICE)

    if dtype == torch.float8_e4m3fn:
        s1_val = DEFAULT_SOFTMAX_SCALE * _FP8_Q_SCALE * _FP8_KV_SCALE
        s2_val = _FP8_KV_SCALE
    else:
        s1_val = DEFAULT_SOFTMAX_SCALE
        s2_val = 1.0

    if tensor_scales:
        bmm1_scale: float | torch.Tensor = torch.tensor([s1_val], dtype=torch.float32, device=DEVICE)
        bmm2_scale: float | torch.Tensor = torch.tensor([s2_val], dtype=torch.float32, device=DEVICE)
    else:
        bmm1_scale = s1_val
        bmm2_scale = s2_val

    out = (
        torch.empty(rows, heads, KV_LORA_RANK, dtype=torch.bfloat16, device=DEVICE)
        if prealloc
        else None
    )
    lse = (
        torch.empty(rows, heads, dtype=torch.float32, device=DEVICE)
        if (prealloc and return_lse)
        else None
    )
    return dict(
        query=query,
        kv_cache=kv_cache,
        indices=indices,
        lengths=lengths,
        workspace=workspace,
        counter=counter,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        sinks=sinks,
        out=out,
        lse=lse,
        return_lse=return_lse,
    )


def _distribution_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    """Return ``(cosine_similarity, rel_rms, p999_rel_abs_err)`` over the whole output tensor."""
    o = out.float().reshape(-1, out.shape[-1])
    r = ref.float().reshape(-1, ref.shape[-1])
    diff = (o - r).abs()
    cos = float(
        torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0).item()
    )
    rel_rms = float(
        diff.square().mean().sqrt().item()
        / max(r.square().mean().sqrt().item(), 1e-9)
    )
    row_scale = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    rel_elem = (diff / row_scale).flatten()
    # torch.quantile caps at 2**24 elements; subsample deterministically for huge 8192x64x512 tensors.
    if rel_elem.numel() > 16_000_000:
        stride = (rel_elem.numel() + 15_999_999) // 16_000_000
        rel_elem = rel_elem[::stride]
    p999 = float(torch.quantile(rel_elem, 0.999).item())
    return cos, rel_rms, p999


def _check_output(out: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all()), "kernel produced non-finite output"
    cos, rel_rms, p999 = _distribution_metrics(out, ref)
    if dtype == torch.bfloat16:
        assert_within_ulp(out, ref, **_BF16_BAND)
        assert cos >= _BF16_MIN_COS, f"BF16 cosine {cos:.6f} < {_BF16_MIN_COS}"
    else:
        assert rel_rms <= _FP8_MAX_REL_RMS, f"FP8 rel_rms {rel_rms:.4f} > {_FP8_MAX_REL_RMS}"
        assert p999 <= _FP8_MAX_P999_REL, f"FP8 p99.9 rel abs err {p999:.4f} > {_FP8_MAX_P999_REL}"
        assert cos >= _FP8_MIN_COS, f"FP8 cosine {cos:.6f} < {_FP8_MIN_COS}"


@pytest.mark.parametrize(
    "cell",
    flashinfer_sparse_mla.CELLS,
    ids=[c.why[:56] for c in flashinfer_sparse_mla.CELLS],
)
def test_certified_cells(cell, certifying):  # noqa: F811
    """Drive every certified cell through both ``__call__`` and FP32 ``reference``."""
    certifying(flashinfer_sparse_mla)
    kwargs = _build_args(cell.spec, seed=cell.seed_base() % 2**31)
    result = flashinfer_sparse_mla(**kwargs)
    ref = flashinfer_sparse_mla.reference(**kwargs)

    assert not bool(kwargs["counter"].any()), "kernel must return counter zeroed"

    if kwargs["return_lse"]:
        out, lse = result
        ref_out, ref_lse = ref
        if kwargs["out"] is not None:
            assert out.data_ptr() == kwargs["out"].data_ptr()
        if kwargs["lse"] is not None:
            assert lse.data_ptr() == kwargs["lse"].data_ptr()
        assert lse.shape == ref_lse.shape and lse.dtype == torch.float32
        assert bool(torch.isfinite(lse).all())
        torch.testing.assert_close(lse, ref_lse, atol=_LSE_ATOL, rtol=_LSE_RTOL)
    else:
        out, ref_out = result, ref
        if kwargs["out"] is not None:
            assert out.data_ptr() == kwargs["out"].data_ptr()

    _check_output(out, ref_out, cell.spec["dtype"])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"])
def test_negative_controls(dtype):
    """Verify our comparison bands reject genuinely wrong variants with large margin."""
    spec = dict(
        rows=16,
        heads=16,
        top_k=512,
        dtype=dtype,
        num_pages=128,
        sinks=True,
        return_lse=True,
    )
    kwargs = _build_args(spec, seed=2026)
    # Use stronger sinks (+3.0) so omitting them produces a decisive shift on every head.
    kwargs["sinks"] = torch.full((16,), 3.0, dtype=torch.float32, device=DEVICE)
    out, lse = flashinfer_sparse_mla(**kwargs)

    # 1. Wrong variant: reference without sinks must fail by >5x our band.
    kwargs_no_sink = dict(kwargs, sinks=None)
    ref_no_sink, lse_no_sink = flashinfer_sparse_mla.reference(**kwargs_no_sink)
    _, rel_rms_no_sink, _ = _distribution_metrics(out, ref_no_sink)
    assert rel_rms_no_sink > 5.0 * _FP8_MAX_REL_RMS, (
        f"omitted-sink control too close: rel_rms={rel_rms_no_sink:.4f}"
    )
    assert float((lse - lse_no_sink).abs().max().item()) > 0.5

    # 2. Wrong variant: wrong bmm1_scale (unscaled 1.0 instead of 256**-0.5).
    kwargs_bad_scale = dict(kwargs, bmm1_scale=1.0)
    ref_bad_scale, lse_bad_scale = flashinfer_sparse_mla.reference(**kwargs_bad_scale)
    _, rel_rms_bad_scale, _ = _distribution_metrics(out, ref_bad_scale)
    assert rel_rms_bad_scale > 5.0 * _FP8_MAX_REL_RMS, (
        f"bad-scale control too close: rel_rms={rel_rms_bad_scale:.4f}"
    )
    assert float((lse - lse_bad_scale).abs().max().item()) > 1.0

    # 3. Wrong variant: natural-log LSE instead of base-2 LSE.
    _, ref_lse_base2 = flashinfer_sparse_mla.reference(**kwargs)
    ref_lse_basee = ref_lse_base2 * math.log(2.0)
    assert float((lse - ref_lse_basee).abs().max().item()) > 1.0


@pytest.mark.parametrize(
    "dtype,rows,heads,top_k,return_lse",
    [
        (torch.bfloat16, 384, 16, 512, False),
        (torch.bfloat16, 64, 32, 2048, True),
        (torch.float8_e4m3fn, 384, 16, 512, False),
        (torch.float8_e4m3fn, 64, 8, 2048, True),
    ],
    ids=["bf16-swa-384", "bf16-sparse-lse-64", "fp8-swa-384", "fp8-sparse-lse-64"],
)
def test_cuda_graph_capture_and_replay(dtype, rows, heads, top_k, return_lse):
    """Verify CUDA-graph capture + replay with mutated inputs matches eager and FP32 reference."""
    spec = dict(
        rows=rows,
        heads=heads,
        top_k=top_k,
        dtype=dtype,
        num_pages=256,
        sinks=True,
        return_lse=return_lse,
        tensor_scales=(dtype == torch.float8_e4m3fn),
        prealloc=True,
    )
    kwargs = _build_args(spec, seed=777)

    # Warmup outside capture so cubin loading and allocator caches settle.
    eager = flashinfer_sparse_mla(**kwargs)
    if return_lse:
        eager_out, eager_lse = eager[0].clone(), eager[1].clone()
    else:
        eager_out, eager_lse = eager.clone(), None

    kwargs["out"].zero_()
    if kwargs["lse"] is not None:
        kwargs["lse"].zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flashinfer_sparse_mla(**kwargs)

    # Replay 1: identical inputs -> bit-exact to eager.
    graph.replay()
    torch.cuda.synchronize()
    assert bool((kwargs["out"] == eager_out).all()), "graph replay diverged from eager output"
    if return_lse:
        assert bool((kwargs["lse"] == eager_lse).all()), "graph replay diverged from eager LSE"

    # Replay 2: mutate query, indices, lengths, sinks in-place and compare to FP32 reference.
    kwargs2 = _build_args(spec, seed=999)
    kwargs["query"].copy_(kwargs2["query"])
    kwargs["indices"].copy_(kwargs2["indices"])
    kwargs["lengths"].copy_(kwargs2["lengths"])
    kwargs["sinks"].copy_(kwargs2["sinks"])
    kwargs["out"].zero_()
    if kwargs["lse"] is not None:
        kwargs["lse"].zero_()

    graph.replay()
    torch.cuda.synchronize()
    ref2 = flashinfer_sparse_mla.reference(**kwargs)
    if return_lse:
        _check_output(kwargs["out"], ref2[0], dtype)
        torch.testing.assert_close(kwargs["lse"], ref2[1], atol=_LSE_ATOL, rtol=_LSE_RTOL)
    else:
        _check_output(kwargs["out"], ref2, dtype)
    assert not bool(kwargs["counter"].any())


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.bfloat16], ids=["fp8", "bf16"])
def test_index_boundary_past_2_31_elements(dtype):
    """Probe the 2^31 / 576 (= 3,728,270 token rows) element-offset boundary on SM_103.

    Allocates 60,000 pages (3,840,000 rows -> 2,211,840,000 elements > 2^31) with recognizable
    sentinel values in low pages and active tokens in rows 3,837,952..3,839,999.
    """
    num_pages = 60_000
    high_start_page = num_pages - 32
    g = torch.Generator(device=DEVICE).manual_seed(31415)
    kv_cache = torch.zeros((num_pages, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM), dtype=dtype, device=DEVICE)
    kv_cache[:32] = torch.tensor(3.0, dtype=dtype, device=DEVICE)
    kv_cache[high_start_page:] = (
        0.5 * torch.randn(32, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM, generator=g, device=DEVICE)
    ).to(dtype)

    rows, heads, top_k = 2, 16, 2048
    query = (0.5 * torch.randn(rows, heads, KV_HEAD_DIM, generator=g, device=DEVICE)).to(dtype)
    high_ids = torch.arange(
        high_start_page * TOKENS_PER_BLOCK, num_pages * TOKENS_PER_BLOCK, dtype=torch.int32, device=DEVICE
    )
    indices = high_ids.unsqueeze(0).expand(rows, -1).contiguous()
    lengths = torch.full((rows,), top_k, dtype=torch.int32, device=DEVICE)
    sinks = torch.randn(heads, generator=g, device=DEVICE, dtype=torch.float32)
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=DEVICE)
    counter = torch.zeros(counter_bytes(rows, heads, sm_count), dtype=torch.uint8, device=DEVICE)

    kwargs = dict(
        query=query,
        kv_cache=kv_cache,
        indices=indices,
        lengths=lengths,
        workspace=workspace,
        counter=counter,
        bmm1_scale=DEFAULT_SOFTMAX_SCALE,
        bmm2_scale=1.0,
        sinks=sinks,
        return_lse=True,
    )
    with validating(flashinfer_sparse_mla):
        out, lse = flashinfer_sparse_mla(**kwargs)
    ref_out, ref_lse = flashinfer_sparse_mla.reference(**kwargs)
    _check_output(out, ref_out, dtype)
    torch.testing.assert_close(lse, ref_lse, atol=_LSE_ATOL, rtol=_LSE_RTOL)


def test_is_valid_guards_silent_failures():
    """Demonstrate measured silent failures unguarded, then verify ``is_valid`` refuses each."""
    base_spec = dict(
        rows=4,
        heads=16,
        top_k=512,
        dtype=torch.bfloat16,
        num_pages=64,
        sinks=True,
        return_lse=True,
    )

    # 1. Negative (-1) index inside active prefix [:min(length, top_k)].
    kw_neg = _build_args(base_spec, seed=101)
    kw_neg["lengths"] = torch.full((4,), 512, dtype=torch.int32, device=DEVICE)
    # Row 0 only had 1 valid index; columns 1..511 are -1 inside active length 512!
    unguarded_out, unguarded_lse = flashinfer_sparse_mla(**kw_neg)
    ref_out_good, ref_lse_good = flashinfer_sparse_mla.reference(**_build_args(base_spec, seed=101))
    assert float((unguarded_lse[0] - ref_lse_good[0]).abs().max().item()) > 1.0, (
        "expected unguarded -1 inside active prefix to silently corrupt LSE"
    )
    assert float((unguarded_out[0].float() - ref_out_good[0].float()).abs().max().item()) > 0.05
    with pytest.raises(AssertionError, match="active indices"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_neg)

    # 2. Zero active length (lengths[0] == 0).
    kw_zero = _build_args(base_spec, seed=102)
    kw_zero["lengths"][0] = 0
    kw_zero["indices"][0] = -1
    _, unguarded_zero_lse = flashinfer_sparse_mla(**kw_zero)
    expected_sink_lse = kw_zero["sinks"] / math.log(2.0)
    assert float((unguarded_zero_lse[0] - expected_sink_lse).abs().max().item()) > 1.0, (
        "expected unguarded length=0 to silently return bogus LSE"
    )
    with pytest.raises(AssertionError, match="lengths must be >= 1"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_zero)

    # 3. Non-contiguous strided kv_cache (e.g. direct slice of multi-layer pool).
    kw_strided = _build_args(base_spec, seed=103)
    multi = torch.full(
        (64, 4, 1, TOKENS_PER_BLOCK, KV_HEAD_DIM),
        float("nan"),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    multi[:, 1] = kw_strided["kv_cache"]
    kw_strided["kv_cache"] = multi[:, 1]  # non-contiguous along dim 0
    unguarded_strided_out, _ = flashinfer_sparse_mla(**kw_strided)
    assert not bool(torch.isfinite(unguarded_strided_out).all()), (
        "expected unguarded strided kv_cache to silently read sibling-layer NaNs"
    )
    with pytest.raises(AssertionError, match="contiguous"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_strided)

    # 4. Sinks shorter than num_heads (silent OOB read).
    kw_sink = _build_args(base_spec, seed=104)
    kw_sink["sinks"] = kw_sink["sinks"][:4]
    with pytest.raises(AssertionError, match="sinks"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_sink)

    # 5. Short workspace (< WORKSPACE_BYTES), nonzero counter, and OOB positive index
    # (tested via guard refusal only to avoid device memory overrun / CTA deadlock).
    kw_ws = _build_args(base_spec, seed=105)
    kw_ws["workspace"] = torch.zeros(1 << 20, dtype=torch.uint8, device=DEVICE)
    with pytest.raises(AssertionError, match="workspace"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_ws)

    kw_ctr = _build_args(base_spec, seed=106)
    kw_ctr["counter"][0] = 1
    with pytest.raises(AssertionError, match="counter must be zero"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_ctr)

    kw_oob = _build_args(base_spec, seed=107)
    kw_oob["indices"][0, 0] = kw_oob["kv_cache"].shape[0] * TOKENS_PER_BLOCK
    with pytest.raises(AssertionError, match="kv_cache row count"):
        with validating(flashinfer_sparse_mla):
            flashinfer_sparse_mla(**kw_oob)
