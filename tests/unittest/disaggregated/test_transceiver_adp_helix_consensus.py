# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gen-side completion consensus under attention-DP with helix CP or PP.

Under attention-DP the DP groups schedule independently, but the helix CP
ranks (or the PP ranks) of one DP group share the same requests. The Python
transceiver must therefore still reach completion consensus across that
group; otherwise one CP rank can start decoding a request whose KV its
partner has not received yet and the helix all-to-all deadlocks.
Attention-DP with both helix CP and pp_size > 1 is rejected.

The file also checks the request byte metrics under helix CP and the context
readiness vote under Ulysses CP.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation import transceiver as transceiver_module
from tensorrt_llm._torch.disaggregation.base import CacheKind, TokenRange
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.mapping import CpType, Mapping

pytestmark = pytest.mark.cpu_only


def _transceiver(mapping, dist) -> KvCacheTransceiverV2:
    tc = object.__new__(KvCacheTransceiverV2)
    tc._init_receive_cancellation_state()
    tc._mapping = mapping
    if not hasattr(dist, "tp_allgather"):
        dist.tp_allgather = Mock(side_effect=AssertionError("tp allgather must be skipped"))
    tc._dist = dist
    tc._recv_reqs = {}
    tc._send_reqs = {}
    tc._init_sync_policy()
    return tc


def _mapping(**overrides) -> SimpleNamespace:
    base = dict(tp_size=1, pp_size=1, cp_size=1, world_size=1, enable_attention_dp=False)
    base.update(overrides)
    # Helix layouts: attention TP is the TP group; attention DP splits it into DP groups.
    base.setdefault("attn_tp_size", base["tp_size"])
    base.setdefault("dp_size", base["tp_size"] if base["enable_attention_dp"] else 1)
    base.setdefault("has_cp_ulysses", lambda: False)
    return SimpleNamespace(**base)


def test_adp_without_cp_or_pp_skips_gen_sync() -> None:
    """Attention-DP with pp == cp == 1 keeps the no-sync fast path."""
    dist = SimpleNamespace(
        allgather=Mock(side_effect=AssertionError("must not sync")),
        pp_allgather=Mock(side_effect=AssertionError("must not sync")),
        cp_allgather=Mock(side_effect=AssertionError("must not sync")),
    )
    tc = _transceiver(_mapping(tp_size=2, world_size=2, enable_attention_dp=True), dist)

    assert tc._gen_need_sync is False
    assert tc._gen_consensus([7, 8]) == [7, 8]


def test_adp_with_helix_cp_syncs_across_cp_group() -> None:
    """Attention-DP + helix CP gathers over the CP group only."""
    # Two helix CP ranks of one DP group: only rid 1 has arrived on both.
    dist = SimpleNamespace(
        allgather=Mock(side_effect=AssertionError("world allgather must be skipped")),
        pp_allgather=Mock(side_effect=AssertionError("pp allgather must be skipped")),
        cp_allgather=lambda payload: [payload, [1]],
    )
    tc = _transceiver(_mapping(tp_size=2, cp_size=2, world_size=4, enable_attention_dp=True), dist)

    assert tc._gen_need_sync is True
    assert tc._gen_consensus([1, 2]) == [1]


def test_adp_with_cp_and_pp_is_rejected() -> None:
    """KvCacheTransceiverV2 rejects attention-DP with helix CP when pp_size > 1.

    Only the pp=1 executor loops align gen-init admission across the CP ranks.
    """
    tc = object.__new__(KvCacheTransceiverV2)
    tc._mapping = Mapping(
        tp_size=2,
        cp_size=2,
        pp_size=2,
        world_size=8,
        enable_attention_dp=True,
        cp_config={"cp_type": CpType.HELIX},
    )

    with pytest.raises(ValueError, match=r"pp_size > 1"):
        tc._check_compatible()


def test_adp_consensus_outcome_completes_only_when_every_cp_rank_completed() -> None:
    """Completion needs every CP rank of the DP group to report the request done."""
    dist = SimpleNamespace(
        allgather=Mock(side_effect=AssertionError("world allgather must be skipped")),
        pp_allgather=Mock(side_effect=AssertionError("pp allgather must be skipped")),
        # Peer CP rank: nothing cancelled/failed, only rid 5 completed.
        cp_allgather=lambda payload: [payload, [[], [], [5]]],
    )
    tc = _transceiver(_mapping(tp_size=2, cp_size=2, world_size=4, enable_attention_dp=True), dist)

    cancelled, failed, completed = tc._consensus_outcome(
        [5, 6], [], [], [5, 6], tc._gen_allgather, tc._gen_need_sync
    )
    assert cancelled == []
    assert failed == []
    assert completed == [5]


def test_non_adp_still_uses_world_allgather() -> None:
    """Without attention-DP the world allgather path is unchanged."""
    dist = SimpleNamespace(
        allgather=lambda payload: [payload, payload],
        pp_allgather=Mock(side_effect=AssertionError("pp allgather must be skipped")),
        cp_allgather=Mock(side_effect=AssertionError("cp allgather must be skipped")),
    )
    tc = _transceiver(_mapping(tp_size=1, cp_size=2, world_size=2), dist)

    assert tc._gen_need_sync is True
    assert tc._gen_consensus([4]) == [4]


def test_adp_with_pp_only_syncs_across_pp_group() -> None:
    """Attention-DP + PP without CP wraps the local payload and gathers over PP only."""
    dist = SimpleNamespace(
        allgather=Mock(side_effect=AssertionError("world allgather must be skipped")),
        cp_allgather=Mock(side_effect=AssertionError("cp allgather must be skipped")),
        # Other PP rank of this DP group only has rid 2.
        pp_allgather=lambda gathered: [gathered, [[2]]],
    )
    tc = _transceiver(_mapping(tp_size=2, pp_size=2, world_size=4, enable_attention_dp=True), dist)

    assert tc._gen_need_sync is True
    assert tc._gen_consensus([1, 2]) == [2]


def test_adp_gen_consensus_outcome_retires_cancellation_only_when_every_cp_rank_drained() -> None:
    """A cancelled request retires only once both CP ranks report their resources drained."""

    def run(local_drained: bool, local_cancelled: list[int]):
        session = SimpleNamespace(
            _enforce_physical_ownership=True,
            resources_drained=lambda: local_drained,
        )
        dist = SimpleNamespace(
            allgather=Mock(side_effect=AssertionError("world allgather must be skipped")),
            pp_allgather=Mock(side_effect=AssertionError("pp allgather must be skipped")),
            # Peer CP rank: rid 9 cancelled and already retirable there; nothing
            # write-verified (payload = cancelled, failed, completed, retirable, verified).
            cp_allgather=lambda payload: [payload, [[9], [], [], [9], [], []]],
        )
        tc = _transceiver(
            _mapping(tp_size=2, cp_size=2, world_size=4, enable_attention_dp=True), dist
        )
        tc._recv_sessions = {9: session}
        return tc._gen_consensus_outcome([9], local_cancelled, [], [], [])

    assert run(local_drained=False, local_cancelled=[9]) == ([], [], [], set(), set())
    assert run(local_drained=True, local_cancelled=[9]) == ([9], [], [], set(), set())
    # A cancellation observed only on the CP peer still reaches this rank, which
    # proves the outcome went through the CP gather rather than local state.
    assert run(local_drained=True, local_cancelled=[]) == ([9], [], [], set(), set())


_TPB = 32
_BLOCK_BYTES = 100
_STATE_BYTES = 7


@pytest.fixture
def view_bytes(monkeypatch) -> None:
    """Let each pool view stand for its own transferable byte count."""
    monkeypatch.setattr(transceiver_module, "get_pool_view_slot_bytes", lambda pv: pv)


def _byte_rank_info(
    *,
    enable_attention_dp: bool = False,
    tp_size: int = 1,
    cp_size: int = 1,
    cp_rank: int = 0,
    paged_views: tuple[int, ...] = (_BLOCK_BYTES,),
    state_views: tuple[int, ...] = (_STATE_BYTES,),
) -> RankInfo:
    """A rank with a paged layer group and, if ``state_views`` is set, a STATE layer group.

    The groups use the implied placements: TP ranks split heads and Helix CP ranks deal pages.
    """
    groups = [SimpleNamespace(kind=CacheKind.PAGED, placement=None, pool_views=list(paged_views))]
    if state_views:
        groups.append(
            SimpleNamespace(kind=CacheKind.STATE, placement=None, pool_views=list(state_views))
        )
    return RankInfo(
        instance_name="gen",
        instance_rank=0,
        tp_size=tp_size,
        tp_rank=0,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[1],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        dp_size=tp_size if enable_attention_dp else 1,
        cp_size=cp_size,
        cp_rank=cp_rank,
        attention=AttentionInfo(1, _TPB, 1, 1, enable_attention_dp, False),
        page_table=SimpleNamespace(tokens_per_block=_TPB, layer_groups=groups),
    )


def _receive_chunk(info: RankInfo, total_len: int, local_len: int) -> Chunk:
    """The chunk that a receiver describes for a prompt of ``total_len`` tokens.

    A paged group has one entry for each page of the ``local_len`` tokens that this CP rank
    holds. A STATE group has one slot.
    """
    groups = info.page_table.layer_groups
    return Chunk(
        block_ids_per_layer_groups=[
            np.arange(-(-local_len // _TPB)) if lg.kind == CacheKind.PAGED else np.array([0])
            for lg in groups
        ],
        kind_per_layer_group=[lg.kind for lg in groups],
        token_range=TokenRange(start=0, end=total_len),
        is_last=True,
    )


@pytest.mark.usefixtures("view_bytes")
@pytest.mark.parametrize(
    "enable_attention_dp,tp_size,cp_size,cp_rank,total_len,local_len,expected_blocks",
    [
        # One-block prompt: CP rank 0 owns the only block; reported as one block, not two.
        (True, 2, 2, 0, 20, 20, 1),
        # The empty CP rank has no bytes and reports 0.
        (True, 2, 2, 1, 20, 0, 0),
        # Two blocks: one per CP rank.
        (True, 2, 2, 1, 64, 32, 2),
        # Three blocks: CP rank 0 holds blocks 0 and 2 (the partial one), CP rank 1 block 1.
        (True, 2, 2, 0, 80, 48, 3),
        (True, 2, 2, 1, 80, 32, 3),
        # Without attention-DP the TP shards scale on top: 3 blocks x tp 2.
        (False, 2, 2, 0, 80, 48, 6),
        # No helix: the local prompt is the whole prompt; only the TP scale applies.
        (False, 2, 1, 0, 80, 80, 6),
        # A single rank holds the whole request.
        (False, 1, 1, 0, 80, 80, 3),
    ],
)
def test_helix_kv_cache_size_counts_round_robin_blocks(
    enable_attention_dp: bool,
    tp_size: int,
    cp_size: int,
    cp_rank: int,
    total_len: int,
    local_len: int,
    expected_blocks: int,
) -> None:
    """kv_cache_size is the request total, not one CP rank's share times cp_size."""
    info = _byte_rank_info(
        enable_attention_dp=enable_attention_dp,
        tp_size=tp_size,
        cp_size=cp_size,
        cp_rank=cp_rank,
        state_views=(),
    )

    local_bytes, request_bytes = transceiver_module._chunk_bytes(
        info, _receive_chunk(info, total_len, local_len)
    )

    assert local_bytes == -(-local_len // _TPB) * _BLOCK_BYTES
    assert request_bytes == expected_blocks * _BLOCK_BYTES


@pytest.mark.usefixtures("view_bytes")
@pytest.mark.parametrize(
    "enable_attention_dp,tp_size,cp_size,cp_rank,total_len,local_len,expected",
    [
        # Helix tp1 x cp2, 3 blocks: CP rank 0 holds 2. Both CP ranks hold a STATE
        # slot, so STATE counts twice, not by the 3/2 block ratio.
        (False, 1, 2, 0, 80, 48, 3 * _BLOCK_BYTES + 2 * _STATE_BYTES),
        # The empty CP rank still holds its STATE slot.
        (False, 1, 2, 1, 20, 0, 0 * _BLOCK_BYTES + 2 * _STATE_BYTES),
        # Helix tp2 x cp2: paged bytes scale by tp, STATE by tp x cp.
        (False, 2, 2, 0, 80, 48, 6 * _BLOCK_BYTES + 4 * _STATE_BYTES),
        # Attention DP with helix: the CP ranks of one DP rank each hold the slot.
        (True, 2, 2, 0, 80, 48, 3 * _BLOCK_BYTES + 2 * _STATE_BYTES),
        # No helix: STATE scales by tp like the paged bytes.
        (False, 2, 1, 0, 80, 80, 6 * _BLOCK_BYTES + 2 * _STATE_BYTES),
        # Attention DP without helix: one DP rank holds the request.
        (True, 2, 1, 0, 80, 80, 3 * _BLOCK_BYTES + 1 * _STATE_BYTES),
    ],
)
def test_request_bytes_count_state_once_per_holding_rank(
    enable_attention_dp: bool,
    tp_size: int,
    cp_size: int,
    cp_rank: int,
    total_len: int,
    local_len: int,
    expected: int,
) -> None:
    """STATE bytes scale by the ranks that hold the request, paged bytes by the block ratio.

    Each such rank has a STATE (recurrent) slot of the same size, even with no prompt block.
    """
    info = _byte_rank_info(
        enable_attention_dp=enable_attention_dp, tp_size=tp_size, cp_size=cp_size, cp_rank=cp_rank
    )

    local_bytes, request_bytes = transceiver_module._chunk_bytes(
        info, _receive_chunk(info, total_len, local_len)
    )

    assert local_bytes == -(-local_len // _TPB) * _BLOCK_BYTES + _STATE_BYTES
    assert request_bytes == expected


@pytest.mark.usefixtures("view_bytes")
def test_chunk_bytes_counts_paged_per_page_and_state_once() -> None:
    """Paged views count per valid page, STATE views once, excluded views not at all."""
    info = _byte_rank_info(paged_views=(10, 1), state_views=(100,))
    chunk = Chunk(
        block_ids_per_layer_groups=[np.array([3, 4, -1]), np.array([5])],
        kind_per_layer_group=[CacheKind.PAGED, CacheKind.STATE],
        token_range=TokenRange(start=0, end=3 * _TPB),
        is_last=True,
        excluded_pool_views={(0, 1)},
    )

    # A single rank: the request total is this rank's bytes.
    assert transceiver_module._chunk_bytes(info, chunk) == (2 * 10 + 100, 2 * 10 + 100)


def test_ulysses_waits_for_context_peers_before_scheduling() -> None:
    """Ulysses CP ranks share a request, so the context readiness vote spans TP x CP."""
    gather = "tp_cp_allgather"
    mapping = Mapping(
        world_size=4, rank=0, tp_size=2, cp_size=2, cp_config={"cp_type": CpType.ULYSSES}
    )
    dist = SimpleNamespace(
        allgather=Mock(),
        pp_allgather=Mock(),
        cp_allgather=Mock(),
        tp_allgather=Mock(),
        tp_cp_allgather=Mock(),
    )
    getattr(dist, gather).side_effect = lambda ready: [ready, [3]]
    tc = _transceiver(mapping, dist)
    tc._check_compatible()
    tc._transfer_worker = SimpleNamespace(agent_available=True)
    params = DisaggregatedParams(schedule_style=DisaggScheduleStyle.CONTEXT_FIRST)
    ready, waiting = [
        SimpleNamespace(
            state=LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER, py_disaggregated_params=params
        )
        for _ in range(2)
    ]
    tc._wait_reqs = {3: ready, 4: waiting}

    tc.prepare_context_requests([])

    getattr(dist, gather).assert_called_once_with([3, 4])
    for other in {"tp_allgather", "cp_allgather", "tp_cp_allgather"} - {gather}:
        getattr(dist, other).assert_not_called()
    assert ready.state == LlmRequestState.CONTEXT_INIT
    assert waiting.state == LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
