# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for ops/m3_drafter_attn: the Eagle3 drafter layer's generation pass on the full-context
PrimTS decode, driven through ``M3DrafterFullCtxFmha.run_generation`` at every recipe the target pins: the 4-row
first draft pass and the 1-row later passes of 1-2 requests.

The checks are the family's ``_m3_drafter_fullctx_cases``: lengths sweep the KV tile edges each query row in turn ends
on, with mixed per-request lengths; every call is held to the fp32 reference over the cache after the append (E4M3
query, unit KV scales, no RoPE) within the FP8-KV band, finite, for both split-KV reducers.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (  # noqa: E501
    m3_drafter_attn as drafter,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (  # noqa: E501
    m3_fullctx_decode as fullctx,
)

__extra_import_path__ = ["../../ops/attention"]
from _m3_drafter_fullctx_cases import (  # noqa: E402 — needs the path declared above
    check_declines_a_cache_bound_past_the_plan_capacity,
    check_declines_a_scaled_kv_cache,
    check_drafter_pass_at_tile_edges,
)

if not torch.cuda.is_available():
    pytest.skip("m3_drafter_attn requires a CUDA device", allow_module_level=True)


@pytest.mark.parametrize("qlen,nreq", sorted(modeling.FULLCTX_DECODE_RECIPES))
def test_the_drafter_pass_at_tile_edges(qlen, nreq) -> None:
    check_drafter_pass_at_tile_edges(drafter, fullctx, modeling.FULLCTX_DECODE_RECIPES, qlen, nreq)


def test_install_declines_a_scaled_kv_cache() -> None:
    """At unit KV scales the arithmetic is the stock decode's; a scaled cache keeps the stock path."""
    check_declines_a_scaled_kv_cache(drafter, fullctx)


def test_a_cache_bound_past_the_plan_capacity_keeps_the_stock_path() -> None:
    """The plans are compiled for ``max_kv_len`` of K/V: a step whose cache length bound is longer falls through."""
    check_declines_a_cache_bound_past_the_plan_capacity(
        drafter, fullctx, modeling.FULLCTX_DECODE_RECIPES
    )
