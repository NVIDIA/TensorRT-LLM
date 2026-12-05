# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for deterministic input and routing helpers."""

from __future__ import annotations

import pytest
from moduleperf.inputs.kv_cache import (
    PagedKvCacheSpec,
    required_blocks,
    validate_cached_and_new_lengths,
)
from moduleperf.inputs.moe_routing import (
    materialize_local_only_topk_ids_list,
    materialize_topk_ids_list,
    materialize_topk_weights_list,
    parse_comm_pattern,
    parse_expert_pattern,
)
from moduleperf.inputs.synthetic import distribute_tokens, input_seed, per_rank_tokens, stable_seed

pytestmark = pytest.mark.cpu_only


def test_stable_seed_is_deterministic_and_input_seed_is_rank_sensitive():
    assert stable_seed("a", {"b": 1}) == stable_seed("a", {"b": 1})
    assert stable_seed("a", {"b": 1}) != stable_seed("a", {"b": 2})
    assert input_seed("cand", 7, rank=0) != input_seed("cand", 7, rank=1)
    assert input_seed("cand", 7, rank=0) == input_seed("cand", 7, rank=0)


def test_token_distribution_and_explicit_validation():
    assert distribute_tokens(2, 4) == [1, 1, 0, 0]
    assert distribute_tokens(9, 4) == [3, 2, 2, 2]
    assert per_rank_tokens(4, 2, [1, 3]) == [1, 3]
    with pytest.raises(ValueError, match="sum"):
        per_rank_tokens(4, 2, [1, 2])


def test_closed_comm_pattern_grammar():
    pattern = parse_comm_pattern("receiver_hotspot,hotness=0.7,rank=2")
    assert pattern.name == "receiver_hotspot"
    assert pattern.params == {"hotness": 0.7, "rank": 2}
    pair = parse_comm_pattern("pair_hotspot,hotness=0.5,src=0,dst=1")
    assert pair.params["src"] == 0
    with pytest.raises(ValueError, match="unknown"):
        parse_comm_pattern("receiver_hotspot,hotness=0.7,src=0")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        parse_comm_pattern("receiver_hotspot,hotness=1.5")
    for malformed in ("balanced,", "balanced,,hotness=0.5", ",balanced"):
        with pytest.raises(ValueError, match="empty component"):
            parse_expert_pattern(malformed)


def test_closed_expert_pattern_grammar():
    assert parse_expert_pattern("powerlaw").params["alpha"] == pytest.approx(0.8)
    assert parse_expert_pattern("powerlaw,alpha=0").params["alpha"] == 0.0
    hotspot = parse_expert_pattern("hotspot,active_experts=8")
    assert hotspot.params["active_experts"] == 8
    with pytest.raises(ValueError, match="exactly one"):
        parse_expert_pattern("hotspot,hotness=0.5,active_experts=8")
    with pytest.raises(ValueError, match=">= 0"):
        parse_expert_pattern("powerlaw,alpha=-0.1")


def test_materialize_topk_ids_deterministic_unique_and_fixed():
    kwargs = dict(num_tokens=16, num_experts=8, top_k=3, pattern="powerlaw,alpha=0.8", seed=4)
    first = materialize_topk_ids_list(**kwargs)
    second = materialize_topk_ids_list(**kwargs)
    assert first == second
    assert len(first) == 16
    assert all(len(row) == 3 and len(set(row)) == 3 for row in first)

    fixed = [[0, 1, 2]] * 2
    assert (
        materialize_topk_ids_list(
            num_tokens=2,
            num_experts=4,
            top_k=3,
            fixed_ids=fixed,
        )
        == fixed
    )


def test_hotspot_active_experts_restricts_pool():
    rows = materialize_topk_ids_list(
        num_tokens=32,
        num_experts=16,
        top_k=2,
        pattern="hotspot,active_experts=2",
        seed=0,
    )
    assert {expert for row in rows for expert in row} <= {0, 1}


def test_local_only_topk_ids_stay_inside_window_and_are_deterministic():
    kwargs = dict(
        num_tokens=12,
        local_expert_offset=64,
        local_num_experts=16,
        top_k=4,
        seed=3,
    )
    first = materialize_local_only_topk_ids_list(**kwargs)
    assert first == materialize_local_only_topk_ids_list(**kwargs)
    assert all(len(set(row)) == 4 for row in first)
    assert {expert for row in first for expert in row} <= set(range(64, 80))
    assert min(expert for row in first for expert in row) >= 64


def test_topk_weights_are_normalized():
    weights = materialize_topk_weights_list([[0, 1], [2, 3]], uniform=True)
    assert weights == [[0.5, 0.5], [0.5, 0.5]]
    random_weights = materialize_topk_weights_list([[0, 1]], uniform=False, seed=1)
    assert sum(random_weights[0]) == pytest.approx(1.0)


def test_kv_cache_spec_pure_validation():
    spec = PagedKvCacheSpec(
        num_blocks=8,
        tokens_per_block=16,
        num_requests=2,
        max_blocks_per_request=2,
    )
    assert spec.num_blocks == 8
    assert required_blocks(33, 16) == 3
    assert validate_cached_and_new_lengths([4, 0], [1, 1]) == ([4, 0], [1, 1])
    with pytest.raises(ValueError, match="at least one new"):
        validate_cached_and_new_lengths([4], [0])
    with pytest.raises(ValueError, match="tokens_per_block"):
        PagedKvCacheSpec(
            num_blocks=8,
            tokens_per_block=0,
            num_requests=1,
            max_blocks_per_request=1,
        )
