# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test (SM 10.7) for ops/m3_drafter_attn: the Eagle3 drafter layer's generation pass on the full-context
PrimTS decode, driven through ``M3DrafterFullCtxFmha.run_generation`` at every recipe the target pins: the 4-row
first draft pass and the 1-row later passes of one request.

The checks are the family's ``_m3_drafter_fullctx_cases``: lengths sweep the KV tile edges each query row in turn ends
on, every call is held to the fp32 reference over the cache after the append (E4M3 query, unit KV scales, no
RoPE) within the FP8-KV band, finite, for both split-KV reducers. A scaled KV cache and a cache bound past the
plans' capacity keep the stock path; the token map guard is installed as the model installs it.
"""

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (  # noqa: E501
    m3_drafter_attn as drafter,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp4.ops import (  # noqa: E501
    m3_fullctx_decode as fullctx,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops import (  # noqa: E501
    m3_tokmap_guard as tokmap_guard,
)

__extra_import_path__ = ["../../ops/attention"]
from _m3_drafter_fullctx_cases import (  # noqa: E402 — needs the path declared above
    check_declines_a_cache_bound_past_the_plan_capacity,
    check_declines_a_scaled_kv_cache,
    check_drafter_pass_at_tile_edges,
)

if not torch.cuda.is_available():
    pytest.skip("m3_drafter_attn requires a CUDA device", allow_module_level=True)

# Row counts of the one-request token maps the guard wrote; the model installs it in prebuild_kernels.
_TOKMAP_TAKEN = []


@pytest.fixture(scope="module", autouse=True)
def _tokmap_guard_installed():
    # A one-request spec pass places its rows by the workspace token map, which the op builds only for several
    # requests; without the guard the call reads whatever the workspace holds.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            tokmap_guard.thop,
            "trtllm_gen_generation_preprocess",
            tokmap_guard.thop.trtllm_gen_generation_preprocess,
        )
        for name in ("_original", "_max_rows", "_on_taken", "_on_missed"):
            patch.setattr(tokmap_guard, name, getattr(tokmap_guard, name))
        patch.setattr(tokmap_guard, "_maps", dict(tokmap_guard._maps))
        patch.setattr(tokmap_guard, "_offsets", dict(tokmap_guard._offsets))
        tokmap_guard.install(torch.device("cuda"), dispatch.DECODE_MAX_TOKENS, _TOKMAP_TAKEN.append)
        yield


@pytest.mark.parametrize("qlen,nreq", sorted(dispatch.FULLCTX_DECODE_RECIPES))
def test_the_drafter_pass_at_tile_edges(qlen, nreq) -> None:
    check_drafter_pass_at_tile_edges(
        drafter, fullctx, dispatch.FULLCTX_DECODE_RECIPES, qlen, nreq, tokmap_taken=_TOKMAP_TAKEN
    )


def _declines_a_scaled_kv_cache() -> None:
    check_declines_a_scaled_kv_cache(drafter, fullctx)


def _declines_a_cache_bound_past_the_plan_capacity() -> None:
    check_declines_a_cache_bound_past_the_plan_capacity(
        drafter, fullctx, dispatch.FULLCTX_DECODE_RECIPES
    )


@pytest.mark.parametrize(
    "decline",
    [_declines_a_scaled_kv_cache, _declines_a_cache_bound_past_the_plan_capacity],
    ids=["scaled_kv_cache", "cache_bound_past_the_plan_capacity"],
)
def test_guard_keeps_the_stock_path_where_the_library_answers_wrongly(decline) -> None:
    decline()
