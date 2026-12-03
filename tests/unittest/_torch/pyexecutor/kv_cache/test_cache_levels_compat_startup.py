# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A manager with the cache levels starts together with each other mechanism of KV cache manager V2.

Each case builds a real manager class with the levels gpu.hi, gpu.lo, host.hi and host.lo and one more
mechanism. The manager starts with its levels; or with main's levels where no reader of gpu.lo serves
the mechanism; or it refuses to start where the mechanism conflicts with a low GPU level.
"""

import cache_levels_compat_helpers as C
import pytest
from cache_levels_compat_helpers import (  # noqa: F401  (clean_switch: autouse)
    clean_switch,
    needs_gpu,
)

from tensorrt_llm.llmapi import llm_args
from tensorrt_llm.mapping import CpType, Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

MAINS, REFUSED = "main's levels", "refused"
EVERY_FAMILY_MAINS = dict.fromkeys(C.FAMILY_NAMES, MAINS)
HELIX = dict(world_size=2, rank=0, cp_size=2, cp_config=dict(cp_type=CpType.HELIX))


def _sparse_offload(family):
    if family == "glm52":
        config = dict(index_head_dim=128, index_topk=256, enable_kv_cache_offload=True)
        return dict(sparse_attention_config=llm_args.DeepSeekSparseAttentionConfig(**config))
    if family == "dsv4":
        config = dict(index_n_heads=64, index_head_dim=128, window_size=128, index_topk=512)
        config.update(compress_ratios=[1, 4, 128], skip_indexer_for_short_seqs=False)
        config.update(enable_kv_cache_offload=True)
        return dict(sparse_attn_config=llm_args.DeepSeekV4SparseAttentionConfig(**config))
    return None  # not a mechanism of the class


def _mtp(**fields):
    return dict(spec_config=llm_args.MTPDecodingConfig(max_draft_len=3, **fields))


def _kv(**fields):
    return dict(kv=fields)


# mechanism -> (the build arguments that switch it on, per family; {family: outcome if not its levels})
MECHANISMS = {
    "nothing else": (lambda f: {}, {}),
    "beam search": (
        lambda f: dict(max_beam_width=2),
        dict(glm52=REFUSED, dsv4=REFUSED, dense=MAINS, k3=REFUSED),
    ),
    "locality domains": (
        lambda f: dict(enable_locality_domains=True),
        dict.fromkeys(C.FAMILY_NAMES, REFUSED),
    ),
    "context parallelism (helix)": (
        lambda f: dict(mapping=Mapping(**HELIX)),
        dict(glm52=REFUSED, dsv4=REFUSED, dense=MAINS, k3=MAINS),
    ),
    "pipeline parallelism": (lambda f: dict(mapping=Mapping(world_size=2, rank=0, pp_size=2)), {}),
    "tensor parallelism": (lambda f: dict(mapping=Mapping(world_size=2, rank=0, tp_size=2)), {}),
    "attention DP": (
        lambda f: dict(mapping=Mapping(world_size=2, rank=0, tp_size=2, enable_attention_dp=True)),
        {},
    ),
    "no host cache": (lambda f: _kv(host_cache_size=0), {}),
    "estimation build": (lambda f: dict(is_estimating_kv_cache=True), EVERY_FAMILY_MAINS),
    "separate draft manager": (lambda f: dict(is_draft=True), EVERY_FAMILY_MAINS),
    "block reuse off": (lambda f: _kv(enable_block_reuse=False), EVERY_FAMILY_MAINS),
    "partial reuse off": (lambda f: _kv(enable_partial_reuse=False), {}),
    "branch snapshots": (
        lambda f: _kv(block_reuse_config=llm_args.BlockReuseConfig(enable_branch_snapshot=True)),
        {},
    ),
    "SWA scratch reuse": (lambda f: _kv(enable_swa_scratch_reuse=True), {}),
    "CUDA graph batch": (lambda f: dict(max_cuda_graph_batch_size=2), {}),
    "overlap scheduler off": (lambda f: dict(disable_overlap_scheduler=True), {}),
    "joint target / draft reuse": (lambda f: dict(joint_kv_cache_reuse=True), {}),
    "speculative decoding: MTP": (lambda f: _mtp(), dict(k3=MAINS)),
    "speculative decoding: NGRAM": (
        lambda f: dict(spec_config=llm_args.NGramDecodingConfig(max_draft_len=4)),
        dict(k3=MAINS),
    ),
    "speculative decoding: dynamic tree": (
        lambda f: _mtp(use_dynamic_tree=True, dynamic_tree_max_topK=2),
        dict(dense=MAINS, k3=MAINS),
    ),
    "sparse KV cache offload": (_sparse_offload, dict(glm52=MAINS, dsv4=MAINS)),
}


def _one_rank_per_process(monkeypatch):
    """One process stands for one rank: the init status agreed across ranks is this rank's own."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as manager_module

    sync = "_sync_kv_cache_manager_init_status"
    monkeypatch.setattr(manager_module, sync, lambda status, mapping: status)


@needs_gpu
@pytest.mark.parametrize("family", C.FAMILY_NAMES)
@pytest.mark.parametrize("mechanism", list(MECHANISMS))
def test_manager_starts_with(mechanism, family, monkeypatch):
    arguments, outcomes = MECHANISMS[mechanism]
    arguments = arguments(family)
    if arguments is None:
        pytest.skip(f"{mechanism} is not a mechanism of the {family} manager class")
    if "mapping" in arguments:
        _one_rank_per_process(monkeypatch)
    if outcomes.get(family) == REFUSED:
        with pytest.raises((NotImplementedError, ValueError, RuntimeError)):
            C.build(family, "first_last_n", **arguments).shutdown()
        return
    manager = C.build(family, "first_last_n", **arguments)
    try:
        if outcomes.get(family) == MAINS:
            assert not manager.impl.has_level_table, C.levels(manager)
        else:
            expected = C.FOUR_LEVELS[:2] if mechanism == "no host cache" else C.FOUR_LEVELS
            assert C.levels(manager) == expected
    finally:
        manager.shutdown()


@needs_gpu
@pytest.mark.parametrize("family", ["glm52", "dense"])
def test_pipeline_parallel_ranks_build_the_same_levels(family, monkeypatch):
    """Both pipeline-parallel ranks build the same levels with the same share of the GPU for gpu.lo."""
    _one_rank_per_process(monkeypatch)
    built = []
    for rank in (0, 1):
        mapping = Mapping(world_size=2, rank=rank, pp_size=2)
        manager = C.build(family, "first_last_n", mapping=mapping)
        quota = [int(manager.impl.get_quota(CacheLevel(level))) for level in (0, 1)]
        built.append((C.levels(manager), round(quota[1] / sum(quota), 3)))
        manager.shutdown()
        C.reset_switch()
    assert built[0] == built[1] and built[0][0] == C.FOUR_LEVELS and built[0][1] > 0, built
