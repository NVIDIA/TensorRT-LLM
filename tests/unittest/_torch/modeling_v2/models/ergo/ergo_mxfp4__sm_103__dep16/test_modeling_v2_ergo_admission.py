# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check DEP16 generation admission without allocating GPU pages."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.ergo.cache_manager import ErgoKVCacheManager
from tensorrt_llm._torch.modeling_v2.models.ergo.ergo_mxfp4__sm_103__dep16.modeling import (
    _GenerationAdmission,
)

pytestmark = pytest.mark.cpu_only


def test_dep16_reserves_resume_slots() -> None:
    cache = object.__new__(ErgoKVCacheManager)
    cache.is_estimating_kv_cache = False
    cache.enable_block_reuse = False
    cache.max_beam_width = 1
    cache.max_batch_size = 2
    cache.max_seq_len = 1024
    cache.tokens_per_block = cache._ledger_tokens_per_block = 32
    cache._has_cp_helix = False
    cache._disable_overlap_scheduler = False
    cache.num_extra_kv_tokens = 0
    cache._generation_kv_capacity_headroom = 9
    cache.max_total_draft_tokens = 8
    cache._e4m3_attention_pages = (object(),)
    cache.layer_to_pool_mapping_dict = {0: 0}
    cache.impl = SimpleNamespace(
        get_life_cycle_pool_group_indices=lambda: [0],
        get_storage_statistics=lambda: [SimpleNamespace(total=101, available=99)],
    )
    cache.kv_cache_manager_py_config = SimpleNamespace(max_util_for_resume=0.75)
    planner = _GenerationAdmission()
    # Of 101 slots, 2 are permanent, 26 must stay free for resume, and 3 cover padding.
    assert planner._local_limit(cache).capacity == 70 * 32
    cache.kv_cache_manager_py_config.max_util_for_resume = 1.0
    assert planner._local_limit(cache).capacity == 96 * 32


def test_dep16_waits_for_decode_capacity() -> None:
    planner = _GenerationAdmission(capacity=1536, max_seq_len=1024, lead=34, block=32)

    def place(rank1_requests: int) -> list[tuple[int, int]]:
        return planner.plan(
            candidate_tokens=[planner.request_tokens(prompt=448, output=64)],
            candidate_forced=[True],
            candidate_groups=[0],
            rank_tokens=[1024, rank1_requests * 512],
            rank_num_requests=[1, rank1_requests],
            max_requests_per_rank=2,
            max_new_requests=1,
        )

    # Rank 0 has 512 tokens free. The prompt fits, but decoding needs 576 tokens.
    assert place(2) == []
    assert place(1) == [(0, 1)]

    # Only rank 0 can fit the larger request. Keep its padded batch at four instead of five.
    assert _GenerationAdmission(capacity=1000).plan(
        candidate_tokens=[50, 400],
        candidate_forced=[False, False],
        candidate_groups=[0, 0],
        rank_tokens=[100, 700],
        rank_num_requests=[3, 1],
        max_requests_per_rank=5,
        max_new_requests=2,
    ) == [(0, 1), (1, 0)]
