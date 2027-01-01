# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 runtime hooks, forward execution and count-first attention-DP admission."""

import pickle
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from _torch.pyexecutor.test_adp_router import (
    TestConversationAwareADPRouter,
    _make_conv_request_item,
    _mock_dist,
)

import tensorrt_llm.bindings.executor as trtllm
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
    DeepseekV4CacheManager,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import (
    DSACacheManager,
    DSACacheManagerV2,
    is_dsa_cache_manager,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.attention.dsa_cache import (
    is_dsa_cache_manager as is_k31_dsa_cache_manager,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.common.host_datastack import (
    run_on_large_datastack_chunk,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.rubin_kda_dsa_cache_manager import (
    RubinKdaDsaHybridCacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.runtime import (
    K31_RUNTIME_HOOKS,
    K31_SM103_PERF_RUNTIME_HOOKS,
    K31ConversationPrefixADPRouter,
    K31CountFirstAdmission,
    K31DeltaRequestBroadcaster,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm._torch.pyexecutor._util import get_kv_cache_manager_cls
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("compiling", [False, True])
def test_forward_data_stack_reservation(compiling: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)

    def forward(token: object, *, position: int) -> tuple[object, int, int]:
        return token, position, sys.getsizeof(sys._getframe(1))

    token = object()
    result, position, caller_frame_bytes = run_on_large_datastack_chunk(forward, token, position=7)
    assert result is token
    assert position == 7
    assert (caller_frame_bytes >= 512 * 1024) == (not compiling)


def _kimi_dsa_model_config():
    config = SimpleNamespace(
        architectures=["KimiLinearForCausalLM"],
        model_type="kimi_linear",
        num_hidden_layers=4,
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        linear_attn_config={"kda_layers": [1, 3], "full_attn_layers": [2, 4]},
        dtype=torch.bfloat16,
    )
    return SimpleNamespace(
        pretrained_config=config,
        mapping=Mapping(),
        quant_config=None,
        sparse_attention_config=SimpleNamespace(algorithm="dsa"),
        spec_config=None,
        get_num_mamba_layers=lambda: 2,
    )


def test_dsa_on_the_hybrid_model_needs_the_declared_manager(monkeypatch):
    """The engine resolves its Kimi hybrid manager for DSA only for a model that declares its own manager, which
    the targets' (the family's) is a subclass of."""
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    kv_cache_config = KvCacheConfig(use_kv_cache_manager_v2=True)
    resolved = get_kv_cache_manager_cls(
        _kimi_dsa_model_config(), kv_cache_config, model_declares_manager=True
    )
    assert resolved is KimiK3HybridCacheManager
    assert issubclass(K31_RUNTIME_HOOKS.kv_cache_manager_cls, resolved)
    with pytest.raises(ValueError, match="'dsa' is not supported with hybrid"):
        get_kv_cache_manager_cls(_kimi_dsa_model_config(), kv_cache_config)
    with pytest.raises(
        ValueError, match="DSA with hybrid .* requires use_kv_cache_manager_v2=True"
    ):
        get_kv_cache_manager_cls(
            _kimi_dsa_model_config(),
            KvCacheConfig(use_kv_cache_manager_v2=False),
            model_declares_manager=True,
        )


@pytest.mark.parametrize(
    ("manager_type", "has_mapping"),
    [
        (KVCacheManagerV2, False),
        (
            DeepseekV4CacheManager,
            False,
        ),  # Also exposes indexer buffers, with a different page mapping.
        (KimiK3DSAHybridCacheManager, True),
        (RubinKdaDsaHybridCacheManager, True),
    ],
)
def test_v2_dsa_indexer_page_mapping(manager_type: type, has_mapping: bool) -> None:
    manager = object.__new__(manager_type)
    assert hasattr(manager, "provides_dsa_indexer_k_cache") is has_mapping
    assert is_dsa_cache_manager(manager) is has_mapping
    assert is_k31_dsa_cache_manager(manager) is has_mapping


@pytest.mark.parametrize(
    "manager_type", [pytest.param(DSACacheManager, marks=pytest.mark.post_merge), DSACacheManagerV2]
)
def test_native_dsa_managers_keep_their_page_mapping(manager_type: type) -> None:
    assert is_dsa_cache_manager(object.__new__(manager_type))


def _plan(**overrides):
    kwargs = dict(
        candidate_tokens=[10_000],
        candidate_forced=[False],
        rank_tokens=[100_000, 110_000],
        rank_num_requests=[8, 2],
        max_requests_per_rank=16,
        max_new_requests=1,
        candidate_groups=[0],
    )
    kwargs.update(overrides)
    return K31CountFirstAdmission().plan(**kwargs)


def test_fewest_requests_within_the_kv_slack():
    # Rank 0: light KV, many requests; rank 1: more KV, few requests.
    assert _plan() == [(0, 1)]
    # Past the slack the request goes to the least-KV rank.
    assert _plan(rank_tokens=[100_000, 300_000]) == [(0, 0)]


def test_infinite_slack_uses_only_request_count(monkeypatch):
    monkeypatch.setenv("TRTLLM_K31_COUNT_FIRST_KV_SLACK", "inf")
    assert _plan(rank_tokens=[100_000, 300_000]) == [(0, 1)]


def test_partial_window_admits_forced_then_queue_order():
    plan = _plan(
        candidate_tokens=[1_000, 2_000, 3_000],
        candidate_forced=[False, False, True],
        rank_tokens=[0, 0],
        rank_num_requests=[0, 0],
        max_requests_per_rank=1,
        max_new_requests=2,
        candidate_groups=[0, 0, 0],
    )
    assert [idx for idx, _ in plan] == [2, 0]
    assert sorted(rank for _, rank in plan) == [0, 1]


def test_whole_window_is_placed_largest_first():
    plan = _plan(
        candidate_tokens=[1_000, 3_000, 2_000],
        candidate_forced=[False, False, False],
        rank_tokens=[0, 0],
        rank_num_requests=[0, 0],
        max_new_requests=8,
        candidate_groups=[0, 0, 0],
    )
    assert [idx for idx, _ in plan] == [1, 2, 0]


def test_partial_window_respects_group_priority_before_skip_promotion():
    assert _plan(
        candidate_tokens=[1, 1],
        candidate_forced=[False, True],
        rank_tokens=[0],
        rank_num_requests=[0],
        max_requests_per_rank=1,
        max_new_requests=1,
        candidate_groups=[0, 1],
    ) == [(0, 0)]


@pytest.mark.parametrize("single_round", [False, True])
def test_request_broadcaster_prompt_delta_cache_exact_and_shrinks_wire_payload(
    single_round: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lockstep prefix-delta broadcast reconstructs exact Requests while shrinking wire bytes."""
    monkeypatch.setenv("TRTLLM_BROADCAST_PROMPT_DELTA_CACHE", "1")
    wire: dict[str, bytes] = {}
    sent_sizes: list[int] = []
    cpu_probe_flags: list[bool] = []

    class _DeltaWireDist:
        world_size = 2
        has_pp = False
        supports_single_round_broadcast = single_round

        def __init__(self, rank: int) -> None:
            self.rank = rank

        def broadcast(self, value: object, root: int = 0) -> object:
            if self.rank == root:
                raw = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                wire["payload"] = raw
                sent_sizes.append(len(raw))
                return value
            return pickle.loads(wire["payload"])

        def broadcast_or_none(self, value: object, root: int = 0) -> object:
            return self.broadcast(value, root=root)

        def broadcast_int64(self, value: list[int], root: int = 0, prefer_cpu: bool = False):
            if self.rank == root:
                cpu_probe_flags.append(prefer_cpu)
                wire["header"] = pickle.dumps(value)
                return value
            return pickle.loads(wire["header"])

    root = K31DeltaRequestBroadcaster(_DeltaWireDist(0), MagicMock())
    peer = K31DeltaRequestBroadcaster(_DeltaWireDist(1), MagicMock())
    assert root._prompt_delta_cache is not None
    assert peer._prompt_delta_cache is not None

    base = np.arange(50_000, dtype=np.int32)
    turn2 = np.concatenate([base[:-8], np.arange(70_000, 70_256, dtype=np.int32)])
    branch = np.concatenate([base[:20_000], np.arange(90_000, 90_128, dtype=np.int32)])
    short = np.arange(16, dtype=np.int32)

    for req_id, prompt in ((10, base), (11, turn2), (12, branch), (13, short)):
        req = trtllm.Request(input_token_ids=prompt, max_tokens=4)
        items = [RequestQueueItem(req_id, req)]
        root_out = root.broadcast(items)
        peer_out = peer.broadcast([])
        assert root_out is items
        assert len(peer_out) == 1
        assert peer_out[0].id == req_id
        assert peer_out[0].num_input_tokens is None
        np.testing.assert_array_equal(peer_out[0].request.get_input_token_ids_array(), prompt)

    # Turn 1 sends full 200 KB; turn 2 and branch send only small delta tails!
    assert sent_sizes[0] >= 200_000
    assert sent_sizes[1] < 4_000
    assert sent_sizes[2] < 4_000

    # Both delta items extend the same cached reference within one payload.
    third = np.append(turn2, np.int32(71_001))
    fourth = np.append(third, np.int32(71_002))
    items = [
        RequestQueueItem(idx, trtllm.Request(input_token_ids=prompt, max_tokens=4))
        for idx, prompt in enumerate((third, fourth), 14)
    ]
    assert root.broadcast(items, coordinate_idle=True) is items
    received = peer.broadcast([], coordinate_idle=True)
    assert [item.id for item in received] == [14, 15]
    assert sent_sizes[-1] < 8_000
    for item, expected in zip(received, (third, fourth), strict=True):
        np.testing.assert_array_equal(item.request.get_input_token_ids_array(), expected)

    if single_round:
        for cache_enabled in (True, False):
            if not cache_enabled:
                root._prompt_delta_cache = None
                peer._prompt_delta_cache = None
            assert not root.prefer_cpu_next and not peer.prefer_cpu_next
            assert root.broadcast([], coordinate_idle=True, idle_after_fetch=True) == []
            assert peer.broadcast([], coordinate_idle=True, idle_after_fetch=True) == []
            assert root.prefer_cpu_next and peer.prefer_cpu_next

            request_id = 16 if cache_enabled else 17
            prompt = np.arange(32, dtype=np.int32)
            items = [
                RequestQueueItem(request_id, trtllm.Request(input_token_ids=prompt, max_tokens=4))
            ]
            prior_cpu_probes = len(cpu_probe_flags)
            assert root.broadcast(items, prefer_cpu=True, coordinate_idle=True) is items
            received = peer.broadcast([], prefer_cpu=True, coordinate_idle=True)
            assert [item.id for item in received] == [request_id]
            np.testing.assert_array_equal(received[0].request.get_input_token_ids_array(), prompt)
            assert cpu_probe_flags[prior_cpu_probes:] == [True]
            assert not root.prefer_cpu_next and not peer.prefer_cpu_next


def _conversation_probe_exchange(dist, manager, request_ids, depths):
    """Run the same decisions locally or with actual rank-local probes under mpirun -n 4."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    if comm.size == len(depths):
        dist.tp_rank = comm.rank
        manager.probe_prefix_match_length.return_value = depths[comm.rank]
        dist.tp_allgather.side_effect = comm.allgather
    else:
        dist.tp_allgather.return_value = [
            [v for rid in request_ids for v in (rid, depth)] for depth in depths
        ]


@pytest.mark.parametrize(
    "enabled,reuse,helix",
    [(True, True, False), (False, True, False), (True, False, False), (True, True, True)],
)
def test_conversation_prefix_probe_and_sticky_returns(enabled, reuse, helix):
    dist = _mock_dist(tp_size=4, has_cp_helix=helix)
    mgr = Mock(enable_block_reuse=reuse)
    config = AttentionDpConfig(
        kv_cache_routing_conversation_affinity=True,
        enable_kv_cache_aware_routing=enabled,
        kv_cache_routing_new_conv_placement="least_prefill",
    )
    router = K31ConversationPrefixADPRouter.from_config(
        dist=dist, has_seq_slot_headroom=False, kv_cache_manager=mgr, attention_dp_config=config
    )
    hybrid = enabled and reuse and not helix
    assert router.needs_prefix_matches is hybrid
    assert router.reads_prompt_tokens is hybrid
    router._record_target_rank("return", 3)
    states = TestConversationAwareADPRouter._states(4)
    known = _make_conv_request_item(1, "return", num_tokens=4096)
    first = _make_conv_request_item(2, "subagent", num_tokens=4096)
    first.request.lora_config = SimpleNamespace(task_id=17)
    first.request.cache_salt = "tenant"
    _conversation_probe_exchange(dist, mgr, [2], (0, 0, 2048, 0))
    router.gather_prefix_matches([known, first])
    pos = TestConversationAwareADPRouter._route(router, states, [known, first])
    expected = 2 if hybrid else 0
    assert pos == {1: 3, 2: expected}
    if hybrid:
        mgr.probe_prefix_match_length.assert_called_once_with(
            first.request.input_token_ids[:-1], 17, cache_salt="tenant"
        )
        dist.tp_allgather.assert_called_once()
        assert first.request.py_uncached_prefill_tokens == 2048
    else:
        mgr.probe_prefix_match_length.assert_not_called()
        dist.tp_allgather.assert_not_called()
    mgr.reset_mock()
    dist.tp_allgather.reset_mock()
    returning = _make_conv_request_item(3, "subagent", num_tokens=4200)
    router.gather_prefix_matches([returning])
    assert TestConversationAwareADPRouter._route(router, states, [returning]) == {3: expected}
    mgr.probe_prefix_match_length.assert_not_called()
    dist.tp_allgather.assert_not_called()


def test_conversation_prefix_score_respects_load_capacity_and_home_wait():
    dist = _mock_dist(tp_size=4)
    router = K31ConversationPrefixADPRouter(
        dist,
        kv_cache_manager=Mock(),
        prefix_aware_new_conv=True,
        load_balance_weight=4,
        new_conv_placement="least_tokens",
    )
    items = [_make_conv_request_item(i, str(i), num_tokens=8192) for i in range(4)]
    # Rank 3 is full. Request 2 cannot take rank 0, reserved for an earlier admission group.
    _conversation_probe_exchange(
        dist, router.kv_cache_manager, [i.id for i in items], (6144, 0, 0, 8191)
    )
    router.gather_prefix_matches(items)
    router._route_avoid = {2: {0}}
    states = TestConversationAwareADPRouter._states(4, [0, 0, 0, 3])
    pos = TestConversationAwareADPRouter._route(router, states, items, cap=3)
    assert pos[0] == 0
    assert pos[1] in (1, 2)
    assert pos[2] in (1, 2)
    assert 3 not in pos.values()


def test_sm103_perf_runtime_hooks_enable_sync_free_onehot_index_fill():
    assert K31_SM103_PERF_RUNTIME_HOOKS.context_onehot_index_fill is True
    assert K31_RUNTIME_HOOKS.context_onehot_index_fill is False
