# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""paged_cache.fp8_e4m3_saturate (FP8_SATURATE): the E4M3 cache writes and the transient FP8 query casts saturate to
+-448 like the CUDA writers (__NV_SATFINITE): the bytes of clamp(+-448) followed by the cast, on both conversion
paths (the cast alone where torch's cast already saturates, else clamp first), edge values and NaN included, and
through the cache-dtype conversion every write_kv_slots branch applies."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels import paged_cache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA device",
)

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
def test_fp8_e4m3_saturate_is_clamp_then_cast(dtype, cast_saturates, monkeypatch) -> None:
    """In-range values keep the plain cast's bits; out-of-range values saturate to +-448; NaN stays NaN; the
    cache-dtype conversion (compared as bytes: torch has no float8 index_copy_ kernel) is the same conversion."""
    monkeypatch.setattr(paged_cache, "_CAST_SATURATES", cast_saturates)
    g = torch.Generator(device="cuda").manual_seed(0)
    inside = (torch.randn(4096, generator=g, device="cuda") * 100).clamp(-448, 448).to(dtype)
    x = torch.cat([inside, torch.tensor(_EDGES, dtype=dtype, device="cuda")])
    want = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    got = paged_cache.fp8_e4m3_saturate(x)
    # Tolerance: exact; the conversion's contract is clamp to +-448 then one round-to-nearest-even cast to E4M3, and
    # the reference applies that same single correctly rounded cast to the same value, which has one result (no
    # roundings differ between the two).
    assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    assert torch.equal(
        got[: inside.numel()].view(torch.uint8), inside.to(torch.float8_e4m3fn).view(torch.uint8)
    )
    assert torch.isnan(got[-2:-1].float()).all()
    cached = paged_cache._to_cache_dtype(x.view(1, -1), torch.float8_e4m3fn)
    assert cached.dtype == torch.float8_e4m3fn
    assert torch.equal(cached.view(torch.uint8).view(-1), want.view(torch.uint8))
