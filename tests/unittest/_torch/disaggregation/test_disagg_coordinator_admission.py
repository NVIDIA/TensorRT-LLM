# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer-window admission: which scheduler-fitting gen-init requests may
start receiving this iteration, and the scheduler V2 allocation revert for
the ones that may not.

Admission is rank-local (rank 0 decides under PP, every rank for itself under
attention DP), so every case runs one ``CoordinatorHarness``. The CP alignment
cases stand in for the CP peers through the harness dist's ``cp_allgather``.
"""

import random
from types import SimpleNamespace

import pytest
from coordinator_harness import CoordinatorHarness, TransferRequest
from fake_dist import FakeDistGroup, FakeDistRank

from tensorrt_llm._torch.disaggregation.orchestration.admission import (
    DisaggTransferAdmissionController,
)
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
    GenAdmissionVote,
    transfer_window_bypass_eligible,
)
from tensorrt_llm.bindings import LlmRequestState

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _async_transfer_mode(monkeypatch) -> None:
    """Asynchronous generation transfers unless a test sets a mode knob itself."""
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)


def _controller(max_tokens_in_buffer, tokens_per_block=32) -> DisaggTransferAdmissionController:
    return DisaggTransferAdmissionController(max_tokens_in_buffer, tokens_per_block)


def _harness(max_tokens_in_buffer=32, **kwargs) -> CoordinatorHarness:
    """Harness with a transfer window of one 32-token block by default."""
    return CoordinatorHarness(admission_controller=_controller(max_tokens_in_buffer), **kwargs)


def _candidate(rid: int, tokens: int = 32) -> TransferRequest:
    """A scheduler-fitting gen-init request of ``tokens`` prompt tokens."""
    return TransferRequest(
        rid,
        is_context_only_request=False,
        state=LlmRequestState.DISAGG_GENERATION_INIT,
        py_prompt_len=tokens,
    )


def _receiving(h: CoordinatorHarness, rid: int, tokens: int = 32) -> TransferRequest:
    """An active gen request whose receive is in flight, holding window budget."""
    req = TransferRequest(
        rid,
        is_context_only_request=False,
        state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        is_disagg_generation_transmission_in_progress=True,
        py_prompt_len=tokens,
    )
    h.active.append(req)
    return req


# -- admit --------------------------------------------------------------------


def test_a_full_window_defers_the_candidate_and_reverts_its_v2_kv() -> None:
    """An active transfer holds the whole window: nothing is admitted, the
    caller learns it is blocked by active transfers, and the deferred
    candidate's V2 KV growth is handed to the executor to revert."""
    h = _harness(is_kv_manager_v2=True)
    _receiving(h, 1)
    candidate = _candidate(2)

    admitted, blocked = h.coordinator.admit([candidate])

    assert (admitted, blocked) == ([], True)
    assert h.effects.reverted == [[candidate]]


def test_v1_kv_manager_defers_without_reverting() -> None:
    """Scheduler V1 does not grow KV for gen-init requests while scheduling,
    so a deferred candidate has nothing to give back."""
    h = _harness(is_kv_manager_v2=False)
    _receiving(h, 1)

    admitted, blocked = h.coordinator.admit([_candidate(2)])

    assert (admitted, blocked) == ([], True)
    assert h.effects.reverted == []


def test_the_window_admits_the_head_and_reverts_only_the_deferred_tail() -> None:
    """Budget for one block: the first candidate is admitted, the second is
    deferred and reverted. Something was admitted, so the caller is not
    blocked by active transfers."""
    h = _harness(is_kv_manager_v2=True)
    first, second = _candidate(1), _candidate(2)

    admitted, blocked = h.coordinator.admit([first, second])

    assert (admitted, blocked) == ([first], False)
    assert h.effects.reverted == [[second]]


def test_async_python_v2_pp1_bypasses_the_window() -> None:
    """The asynchronous Python transceiver does not consume the C++ transfer
    buffer; with KV cache manager V2 and PP1 the scheduler's own KV admission
    bounds it, so the executor-level window is skipped."""
    h = _harness(is_kv_manager_v2=True, consumes_transfer_buffer=False)
    _receiving(h, 1)
    candidates = [_candidate(2), _candidate(3)]

    admitted, blocked = h.coordinator.admit(candidates)

    assert (admitted, blocked) == (candidates, False)
    assert h.effects.reverted == []


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(dict(is_kv_manager_v2=False), id="v1"),
        pytest.param(dict(is_kv_manager_v2=True, pp_size=2), id="pp2"),
    ],
)
def test_async_python_keeps_the_window_without_v2_and_pp1(kwargs) -> None:
    h = _harness(consumes_transfer_buffer=False, **kwargs)
    _receiving(h, 1)

    admitted, blocked = h.coordinator.admit([_candidate(2)])

    assert (admitted, blocked) == ([], True)


def test_explicit_budget_keeps_the_window_for_async_python_v2_pp1() -> None:
    """A max_tokens_in_buffer the user set bounds the transfers where the
    defaulted one is bypassed."""
    controller = DisaggTransferAdmissionController(32, 32, budget_is_explicit=True)
    h = CoordinatorHarness(
        admission_controller=controller, is_kv_manager_v2=True, consumes_transfer_buffer=False
    )
    _receiving(h, 1)

    admitted, blocked = h.coordinator.admit([_candidate(2)])

    assert (admitted, blocked) == ([], True)


def test_sync_python_runtime_keeps_the_window(monkeypatch) -> None:
    """Synchronous receives block the executor, so the window still bounds how
    many are started per iteration even though the buffer is not consumed."""
    monkeypatch.setenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "1")
    h = _harness(is_kv_manager_v2=True, consumes_transfer_buffer=False)
    first, second = _candidate(1), _candidate(2)

    admitted, blocked = h.coordinator.admit([first, second])

    assert (admitted, blocked) == ([first], False)
    assert h.effects.reverted == [[second]]


def test_gen_only_benchmark_bypasses_the_window(monkeypatch) -> None:
    """gen_only_no_context transfers nothing, so the budget does not apply."""
    monkeypatch.setenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", "1")
    h = _harness(is_kv_manager_v2=True)
    _receiving(h, 1)
    candidates = [_candidate(2), _candidate(3)]

    admitted, blocked = h.coordinator.admit(candidates)

    assert (admitted, blocked) == (candidates, False)
    assert h.effects.reverted == []


@pytest.mark.parametrize(
    "controller",
    [
        pytest.param(None, id="no_controller"),
        pytest.param(_controller(max_tokens_in_buffer=0), id="disabled_window"),
    ],
)
def test_without_an_active_window_everything_is_admitted(controller) -> None:
    h = CoordinatorHarness(admission_controller=controller, is_kv_manager_v2=True)
    _receiving(h, 1)
    candidates = [_candidate(2), _candidate(3)]

    admitted, blocked = h.coordinator.admit(candidates)

    assert (admitted, blocked) == (candidates, False)
    assert h.effects.reverted == []


def test_nothing_fitting_admits_nothing_without_touching_the_window() -> None:
    h = _harness(is_kv_manager_v2=True)
    _receiving(h, 1)

    assert h.coordinator.admit([]) == ([], False)
    assert h.effects.reverted == []


# -- revert_deferred_gen_init --------------------------------------------------


def test_pp_follower_reverts_local_candidates_missing_from_the_canonical_schedule() -> None:
    """A non-first PP rank schedules locally; the V2 KV it grew for candidates
    rank 0 did not admit is reverted, matched by request id."""
    h = CoordinatorHarness(is_kv_manager_v2=True)
    canonical = _candidate(1)
    local_canonical, local_only = _candidate(1), _candidate(2)

    h.coordinator.revert_deferred_gen_init([local_canonical, local_only], [canonical])

    assert h.effects.reverted == [[local_only]]


@pytest.mark.parametrize(
    "is_kv_manager_v2, candidates, admitted",
    [
        pytest.param(False, [_candidate(2)], [], id="v1_has_nothing_to_revert"),
        pytest.param(True, [], [_candidate(1)], id="no_local_candidates"),
        pytest.param(True, [_candidate(1)], [_candidate(1)], id="everything_admitted"),
    ],
)
def test_revert_is_a_no_op_without_deferred_v2_candidates(
    is_kv_manager_v2, candidates, admitted
) -> None:
    h = CoordinatorHarness(is_kv_manager_v2=is_kv_manager_v2)

    h.coordinator.revert_deferred_gen_init(candidates, admitted)

    assert h.effects.reverted == []


# -- window bypass predicate ---------------------------------------------------


def test_window_bypass_needs_the_async_python_runtime_with_v2_and_pp1() -> None:
    pp1, pp2 = SimpleNamespace(pp_size=1), SimpleNamespace(pp_size=2)
    async_python = SimpleNamespace(consumes_transfer_buffer=False)
    cpp = SimpleNamespace(consumes_transfer_buffer=True)

    assert transfer_window_bypass_eligible(async_python, pp1, True)
    assert not transfer_window_bypass_eligible(cpp, pp1, True)
    assert not transfer_window_bypass_eligible(async_python, pp1, False)
    assert not transfer_window_bypass_eligible(async_python, pp2, True)
    assert not transfer_window_bypass_eligible(None, pp1, True)


def test_window_bypass_does_not_assume_pp1_when_dist_lacks_pp_size() -> None:
    """A dist without ``pp_size`` must not silently count as PP1: bypassing
    the window on a misconfigured executor would drop a real budget."""
    async_python = SimpleNamespace(consumes_transfer_buffer=False)

    with pytest.raises(AttributeError):
        transfer_window_bypass_eligible(async_python, SimpleNamespace(), True)


# -- align_gen_admission_across_cp ---------------------------------------------


def _cp_dist(peer_admitted_ids, cp_size=2) -> SimpleNamespace:
    """This CP rank's dist: ``cp_allgather`` returns its own ids followed by
    each peer's admitted ids, and records every payload it was given."""

    def cp_allgather(ids, *, small_payload=False):
        dist.gathered.append(list(ids))
        return [ids, *peer_admitted_ids]

    dist = SimpleNamespace(
        rank=0, tp_size=1, pp_size=1, cp_size=cp_size, world_size=cp_size, gathered=[]
    )
    dist.cp_allgather = cp_allgather
    return dist


@pytest.mark.parametrize(
    "peer_admitted_ids",
    [
        pytest.param([[3, 1]], id="cp2"),
        pytest.param([[1, 2, 3], [3, 1], [1, 3, 2]], id="cp4"),
    ],
)
def test_cp_alignment_keeps_only_requests_every_cp_rank_admitted(peer_admitted_ids) -> None:
    """A request this CP rank admitted but a peer did not is dropped and its V2
    KV growth reverted; the rest keep this rank's admission order."""
    dist = _cp_dist(peer_admitted_ids, cp_size=len(peer_admitted_ids) + 1)
    h = CoordinatorHarness(is_kv_manager_v2=True, dist=dist)
    first, second, third = _candidate(1), _candidate(2), _candidate(3)

    aligned = h.coordinator.align_gen_admission_across_cp([first, second, third])

    assert aligned == [first, third]
    assert h.effects.reverted == [[second]]
    assert dist.gathered == [[1, 2, 3]]


def test_cp_alignment_on_v1_drops_without_reverting() -> None:
    """V1 allocates in receive_gen_init, after the alignment, so a dropped
    request holds nothing to revert."""
    h = CoordinatorHarness(dist=_cp_dist([[]]))

    assert h.coordinator.align_gen_admission_across_cp([_candidate(1)]) == []
    assert h.effects.reverted == []


def test_cp_alignment_gathers_even_when_nothing_was_admitted() -> None:
    """The gather runs whatever this rank admitted, so its count cannot depend
    on admission; a peer's admission alone admits nothing here."""
    dist = _cp_dist([[5]])
    h = CoordinatorHarness(is_kv_manager_v2=True, dist=dist)

    assert h.coordinator.align_gen_admission_across_cp([]) == []
    assert dist.gathered == [[]]
    assert h.effects.reverted == []


def test_cp_alignment_keeps_an_admission_every_cp_rank_agrees_on() -> None:
    dist = _cp_dist([[2, 1]])
    h = CoordinatorHarness(is_kv_manager_v2=True, dist=dist)
    admitted = [_candidate(1), _candidate(2)]

    assert h.coordinator.align_gen_admission_across_cp(admitted) == admitted
    assert h.effects.reverted == []


def test_cp_alignment_is_skipped_without_cp() -> None:
    """With cp_size == 1 there is no CP peer to agree with and no gather."""
    dist = _cp_dist([], cp_size=1)
    h = CoordinatorHarness(is_kv_manager_v2=True, dist=dist)
    admitted = [_candidate(1)]

    assert h.coordinator.align_gen_admission_across_cp(admitted) == admitted
    assert dist.gathered == []


def _gate_request(rid: int, tokens: int, in_progress: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=rid,
        py_request_id=rid,
        total_input_len_cp=tokens,
        py_prompt_len=tokens,
        prompt_len=tokens,
        is_disagg_generation_transmission_in_progress=in_progress,
    )


@pytest.mark.parametrize("seed", range(400))
def test_admission_gate_matches_select(seed) -> None:
    """The scheduler-side gate closes at the first candidate select() defers, so selecting from
    the candidates it let through admits the same prefix with the same signals."""
    rng = random.Random(seed)
    controller = DisaggTransferAdmissionController(
        max_tokens_in_buffer=rng.randint(1, 4000), tokens_per_block=rng.choice([16, 32, 64])
    )
    active = [
        _gate_request(1000 + k, rng.randint(1, 2500), in_progress=rng.random() < 0.7)
        for k in range(rng.randint(0, 3))
    ]
    candidates = [_gate_request(k, rng.randint(0, 3000)) for k in range(rng.randint(0, 12))]
    reference = controller.select(active, candidates)

    gate = controller.begin_gate(active)
    observed = []
    for candidate in candidates:
        if gate.closed:
            break
        observed.append(candidate)
        gate.observe_candidate(candidate)
    gated = controller.select(active, observed)

    assert [r.request_id for r in gated.admitted_requests] == [
        r.request_id for r in reference.admitted_requests
    ]
    assert gated.limited_by_budget == reference.limited_by_budget
    assert gated.is_blocked_by_active_transfers() == reference.is_blocked_by_active_transfers()
    assert gated.active_transfer_blocks == reference.active_transfer_blocks
    assert gated.admitted_transfer_blocks == reference.admitted_transfer_blocks
    # Only the candidate that closed the gate is allocated and then deferred.
    assert gated.deferred_request_count == min(reference.deferred_request_count, 1)
    assert len(candidates) - len(observed) == max(reference.deferred_request_count - 1, 0)


@pytest.mark.parametrize("tp_size, compact", [(2, False), (8, False), (8, True)])
@pytest.mark.parametrize("peer_admits", [False, True])
def test_tp_admission_waits_for_every_non_adp_rank(
    tp_size: int, compact: bool, peer_admits: bool
) -> None:
    """A TP peer with no candidate must still join the admission vote."""
    group = FakeDistGroup(world_size=tp_size, tp_size=tp_size)
    ranks = [
        CoordinatorHarness(dist=group.rank(rank), is_kv_manager_v2=True, compact_tp_votes=compact)
        for rank in range(tp_size)
    ]
    candidates = [[_candidate(1), _candidate(2)] for _ in ranks]
    candidates[-1] = [_candidate(1)] if peer_admits else []

    aligned = group.run(
        lambda rank: ranks[rank].coordinator.align_gen_admission_across_cp(candidates[rank])
    )

    expected = [1] if peer_admits else []
    assert [[request.py_request_id for request in requests] for requests in aligned] == [
        expected for _ in ranks
    ]
    for rank, h in enumerate(ranks):
        # The compact vote skips the ID exchange when one rank admits nothing.
        calls = [("tp_allgather_int64", [int(not candidates[rank])])] if compact else []
        if not compact or peer_admits:
            calls.append(("tp_allgather", [r.py_request_id for r in candidates[rank]]))
        assert h.dist.calls == calls
        dropped = [r for r in candidates[rank] if r.py_request_id not in expected]
        assert h.effects.reverted == ([dropped] if dropped else [])


def test_generation_admission_vote_requires_unanimity() -> None:
    """Reuse one TP group across a unanimous pass and a mixed pass."""
    group = FakeDistGroup(world_size=8, tp_size=8)
    peers = [
        CoordinatorHarness(
            dist=group.rank(i),
            is_kv_manager_v2=True,
            consumes_transfer_buffer=False,
            compact_tp_votes=True,
        )
        for i in range(8)
    ]
    for peer in peers:
        # Every rank agreed that the receive group is idle.
        peer.transceiver.gen_receives_idle_agreed = lambda: True
    votes = [GenAdmissionVote() for _ in peers]

    def run(rank: int, offer: bool):
        return peers[rank].coordinator.align_gen_cancellation(
            [], [], [], admission_vote=votes[rank] if offer else None
        )

    group.run(lambda rank: run(rank, True))
    assert all(vote.defer for vote in votes)
    for peer in peers:
        assert peer.dist.calls == [("tp_allgather_int64", [2])]
        candidate = _candidate(9)
        assert peer.coordinator.defer_empty_admission([candidate]) == []
        assert peer.effects.reverted == [[candidate]]

    group.run(lambda rank: run(rank, rank != 0))
    for rank, peer in enumerate(peers):
        if rank != 0:
            assert not votes[rank].defer
        assert peer.dist.calls[-2] == ("tp_allgather_int64", [2 if rank else 0])
        assert peer.dist.calls[-1][0] == "tp_allgather"


def _idle_vote_group(*, plain_peer=False):
    """Use the actual V2 receive snapshot on a group of CPU-only ranks.

    With ``plain_peer``, rank 0 keeps the harness transceiver, which gives no snapshot.
    """
    from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

    group = FakeDistGroup(world_size=8, tp_size=8)
    peers = []
    for rank in range(group.world_size):
        peer = CoordinatorHarness(
            dist=group.rank(rank),
            is_kv_manager_v2=True,
            consumes_transfer_buffer=False,
            compact_tp_votes=True,
        )
        peers.append(peer)
        request = _candidate(9)
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        peer.active.append(request)
        if plain_peer and rank == 0:
            continue
        node = object.__new__(KvCacheTransceiverV2)
        node._init_gen_idle_poll(True)
        node._init_receive_cancellation_state()
        node.__dict__.update(
            _gen_need_sync=True,
            _ever_had_recv_session=True,
            _fp4_mla_bridge_enabled=False,
            _context_first_ownership=False,
            _recv_sessions={},
            _recv_reqs={},
            _send_sessions={},
            _send_reqs={},
            _wait_reqs={},
            _cancelled_receive_fences={},
            _transfer_worker=SimpleNamespace(
                _sender=SimpleNamespace(_agent_generation=0),
                _receiver=SimpleNamespace(_registrations={}),
                _shutdown_prepared=False,
                agent_available=True,
            ),
        )
        peer.coordinator._transceiver = node
    return group, peers


def test_idle_vote_needs_a_snapshot_on_every_rank() -> None:
    """A rank without an idle snapshot keeps the full exchange and the idle polls on every rank."""
    group, peers = _idle_vote_group(plain_peer=True)
    votes = [GenAdmissionVote() for _ in peers]
    group.run(
        lambda rank: peers[rank].coordinator.align_gen_cancellation(
            [], peers[rank].active, [], admission_vote=votes[rank]
        )
    )
    for rank, peer in enumerate(peers):
        assert not votes[rank].defer
        assert not peer.coordinator._transceiver.gen_receives_idle_agreed()
        assert peer.dist.calls[0] == ("tp_allgather_int64", [0 if rank == 0 else 3])
        assert peer.dist.calls[-1][0] == "tp_allgather"


@pytest.mark.parametrize("event", ["pending", "exception"])
def test_idle_vote_rechecks_ownership_and_resets_on_retry(
    monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    """Never reuse a prior deferral after a late receive or a failed confirmation."""
    group, peers = _idle_vote_group()
    votes = [GenAdmissionVote() for _ in peers]
    receivers = [peer.coordinator._transceiver for peer in peers]

    def offer(rank):
        peers[rank].coordinator.align_gen_cancellation(
            [], peers[rank].active, [], admission_vote=votes[rank]
        )

    group.run(offer)
    for peer, receiver, vote in zip(peers, receivers, votes, strict=True):
        assert vote.defer and receiver.gen_receives_idle_agreed()
        assert peer.dist.calls == [("tp_allgather_int64", [3]), ("tp_allgather_int64", [0])]
        receiver.set_gen_deferred_receives(1)
        receiver.set_gen_deferred_receives(0)

    gather = FakeDistRank.tp_allgather_int64

    def interrupt(node, values):
        result = gather(node, values)
        if event == "pending" and values == [3] and node.rank == 0:
            receivers[0].set_gen_deferred_receives(1)
        if event == "exception" and values == [0]:
            raise RuntimeError("confirmation failed")
        return result

    def fail_confirmation(rank):
        with pytest.raises(RuntimeError, match="confirmation failed"):
            offer(rank)

    with monkeypatch.context() as patch:
        patch.setattr(FakeDistRank, "tp_allgather_int64", interrupt)
        group.run(offer if event == "pending" else fail_confirmation)
    assert not any(vote.defer for vote in votes)
    assert not any(receiver.gen_receives_idle_agreed() for receiver in receivers)
    if event == "pending":
        assert receivers[0]._gen_deferred_receives == 1
        for rank, peer in enumerate(peers):
            assert peer.dist.calls[-2] == ("tp_allgather_int64", [int(rank == 0)])
            assert peer.dist.calls[-1][0] == "tp_allgather"
        receivers[0].set_gen_deferred_receives(0)
    group.run(offer)
    assert all(vote.defer for vote in votes)
    assert all(receiver.gen_receives_idle_agreed() for receiver in receivers)


def test_non_adp_admission_spans_both_tp_and_cp() -> None:
    """A TP peer outside the local CP group can veto a receive."""
    gathered = []

    def tp_cp_allgather(ids, *, small_payload=False):
        assert small_payload
        gathered.append(ids)
        return [ids, ids, ids, [1]]

    dist = SimpleNamespace(
        rank=0,
        tp_size=2,
        cp_size=2,
        pp_size=1,
        world_size=4,
        tp_cp_allgather=tp_cp_allgather,
    )
    h = CoordinatorHarness(dist=dist, is_kv_manager_v2=True)
    first, second = _candidate(1), _candidate(2)

    assert h.coordinator.align_gen_admission_across_cp([first, second]) == [first]
    assert h.effects.reverted == [[second]]
    assert gathered == [[1, 2]]


def test_attention_dp_does_not_intersect_independent_tp_owners() -> None:
    """Different ADP owners must remain free to admit different requests."""
    dist = SimpleNamespace(rank=0, tp_size=8, cp_size=1, pp_size=1, world_size=8)
    h = CoordinatorHarness(dist=dist, enable_attention_dp=True, is_kv_manager_v2=True)
    candidate = _candidate(1)

    assert h.coordinator.align_gen_admission_across_cp([candidate]) == [candidate]
    assert h.effects.reverted == []


@pytest.mark.parametrize(
    ("overrides", "bridge", "expected"),
    [
        ({}, False, True),
        ({"enable_attention_dp": True}, False, False),
        ({"pp_size": 2}, False, False),
        ({"consumes_transfer_buffer": True}, False, False),
        ({}, True, False),
        ({"world_size": 1, "tp_size": 1}, False, False),
    ],
)
def test_gen_cancellation_consensus_preserves_runtime_capability_gates(
    overrides: dict,
    bridge: bool,
    expected: bool,
) -> None:
    """C++ transfers, ADP, PP and the ownership bridge retain their cancellation paths."""
    options = dict(world_size=2, tp_size=2, consumes_transfer_buffer=False)
    options.update(overrides)
    h = CoordinatorHarness(**options)
    h.transceiver.supports_idle_request_cancellation = lambda req=None: bridge

    assert h.coordinator.requires_gen_cancellation_consensus is expected


def test_gen_cancellation_consensus_is_disabled_for_sync_receives(monkeypatch) -> None:
    """A rank-local blocking receive must not acquire the async cancellation vote."""
    monkeypatch.setenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "1")
    h = CoordinatorHarness(world_size=2, tp_size=2, consumes_transfer_buffer=False)

    assert not h.coordinator.requires_gen_cancellation_consensus
