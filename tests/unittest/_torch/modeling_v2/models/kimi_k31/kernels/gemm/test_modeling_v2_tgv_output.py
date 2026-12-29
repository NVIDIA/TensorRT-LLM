# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that the TMA epilogue writes only the output view, including partial edge tiles."""

import pytest
import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm.tgv_gemm import run_tgv

__extra_import_path__ = ["../.."]
from _k31_utils import on_sm  # noqa: E402

pytestmark = on_sm(103)


@pytest.mark.parametrize(
    ("m", "tile_n", "stages", "defer"), [(149, 160, 12, False), (211, 224, 9, True)]
)
def test_tma_output_partial_tiles(m: int, tile_n: int, stages: int, defer: bool) -> None:
    k, n = 1024, 208
    gen = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randint(-1, 2, (m, k), device="cuda", generator=gen).bfloat16()
    w = torch.randint(-1, 2, (n, k), device="cuda", generator=gen).bfloat16()
    sentinel = 8192
    storage = torch.full((m + 1, n + 16), sentinel, device="cuda", dtype=torch.bfloat16)
    out = storage[:m, :n]
    for pdl in (False, True):
        run_tgv(
            x, w.t(), out, pdl, (64, tile_n, stages, True), tma_output=True, defer_successor=defer
        )
        assert torch.equal(out, F.linear(x, w))
        assert torch.all(storage[m] == sentinel)
        assert torch.all(storage[:m, n:] == sentinel)
        x.neg_()
