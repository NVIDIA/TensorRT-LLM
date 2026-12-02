# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""paged_cache.fp8_e4m3_saturate (FP8_SATURATE): the E4M3 cache writes and the transient FP8 query casts saturate to
+-448 like the CUDA writers (__NV_SATFINITE); every finite in-range value keeps the plain cast's bits, values already
in E4M3 pass through. Where torch's cast already saturates (this image) the conversion is the cast alone; otherwise it
clamps first, the same bytes."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels import paged_cache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)


def test_cache_write_saturates() -> None:
    """The cache-dtype conversion every write_kv_slots branch applies (compared as bytes: torch has no float8
    index_copy_ kernel), and an E4M3 source passing through untouched."""
    values = torch.tensor([[1.0, 500.0, -1e5, float("inf")]], dtype=torch.bfloat16, device="cuda")
    out = paged_cache._to_cache_dtype(values, torch.float8_e4m3fn)
    assert out.dtype == torch.float8_e4m3fn
    want = torch.tensor([[1.0, 448.0, -448.0, 448.0]], device="cuda").to(torch.float8_e4m3fn)
    # Tolerance: exact; a clamp and one IEEE round-to-nearest conversion per element have a single correct result
    # (no accumulation), and the contract under test is the saturated bytes.
    assert torch.equal(out.view(torch.uint8), want.view(torch.uint8))
    assert paged_cache._to_cache_dtype(out, torch.float8_e4m3fn) is out
    bf = paged_cache._to_cache_dtype(values, torch.bfloat16)
    assert bf.dtype == torch.bfloat16 and torch.equal(bf, values)


_EDGES = [
    448.0,
    449.0,
    463.0,
    464.0,
    1e4,
    float("inf"),
    -448.0,
    -449.0,
    -464.0,
    -1e4,
    -float("inf"),
    float("nan"),
    0.0,
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("cast_saturates", [True, False], ids=["cast_only", "clamp_fallback"])
def test_fp8_e4m3_saturate_bytes_equal_clamp_then_cast(dtype, cast_saturates, monkeypatch) -> None:
    """Both paths give the bytes of clamp(+-448) followed by the cast: the edge values (saturated, NaN kept) and
    random finite in-range values (the plain cast's bytes); a value already in E4M3 passes through."""
    monkeypatch.setattr(paged_cache, "_CAST_SATURATES", cast_saturates)
    g = torch.Generator(device="cuda").manual_seed(0)
    inside = (torch.randn(4096, generator=g, device="cuda") * 100).clamp(-448, 448)
    x = torch.cat([torch.tensor(_EDGES, device="cuda"), inside]).to(dtype)
    want = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # Tolerance: exact; a clamp and one IEEE round-to-nearest conversion per element have a single correct result.
    assert torch.equal(paged_cache.fp8_e4m3_saturate(x).view(torch.uint8), want.view(torch.uint8))
    already = want[: len(_EDGES)]
    assert torch.equal(
        paged_cache.fp8_e4m3_saturate(already).view(torch.uint8), already.view(torch.uint8)
    )
