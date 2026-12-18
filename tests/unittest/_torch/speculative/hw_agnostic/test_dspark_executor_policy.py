# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for DSpark policy agreement in the executor."""

from types import SimpleNamespace
from typing import NoReturn

import pytest
from test_common.interface_checks import mock_target

from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import ADPShapeAgreement
from tensorrt_llm._torch.pyexecutor.py_executor import (
    _DSPARK_ADP_WIRE_TRAILER_LEN,
    _DSPARK_EXACT_NATIVE_YIELD_INDEX,
    _DSPARK_EXACT_WIRE_PREFIX_LEN,
    PyExecutor,
    _classify_dspark_exact_generation_rows,
    _decode_dspark_exact_expected_yields,
    _dspark_exact_common_graph_batch_size,
    _dspark_exact_secondary_padding_ready,
    _dspark_tp_shared_ragged_lens,
    _encode_dspark_exact_expected_yields,
    _validate_dspark_exact_bucket,
)

pytestmark = pytest.mark.cpu_only


class _Batch:
    can_run_cuda_graph: bool

    def __init__(self, generation_requests):
        self.generation_requests = generation_requests
        self.context_requests = []

    @property
    def batch_size(self):
        return len(self.generation_requests)

    @property
    def num_context_requests(self):
        return 0

    @property
    def num_generation_requests(self):
        return len(self.generation_requests)


def _request(*, adp_dummy=False, other_dummy=False):
    return SimpleNamespace(
        is_dummy=bool(adp_dummy or other_dummy),
        is_attention_dp_dummy=bool(adp_dummy),
    )


def _payload(*, rows, native, compact):
    payload = [0] * (_DSPARK_EXACT_WIRE_PREFIX_LEN + len(compact) + _DSPARK_ADP_WIRE_TRAILER_LEN)
    payload[1] = rows
    payload[_DSPARK_EXACT_NATIVE_YIELD_INDEX] = native
    payload[_DSPARK_EXACT_WIRE_PREFIX_LEN : _DSPARK_EXACT_WIRE_PREFIX_LEN + len(compact)] = compact
    return payload


def _agreement(batch, peer_sizes=(3, 4)):
    return ADPShapeAgreement(
        iteration=9,
        batch_identity=id(batch),
        local_batch_size=batch.batch_size,
        peer_batch_sizes=peer_sizes,
        all_can_graph=True,
        widest_batch_size=max(peer_sizes),
        graph_batch_size=4,
        draft_len=5,
        padding_ready=True,
        ragged_bucket=16,
        reuse_graph_shape=True,
    )


def test_exact_yield_encoding_is_conservative_and_pads_missing_cells():
    exact_local = SimpleNamespace(
        native_expected_yield=10.0,
        compact_expected_yields=(9.25, float("nan")),
    )

    native, compact = _encode_dspark_exact_expected_yields(
        exact_local=exact_local, num_cells=3, yield_scale=100
    )

    assert native == 1000
    assert compact == (925, -1, -1)


def test_exact_yield_encoding_rejects_an_invalid_scale():
    with pytest.raises(ValueError, match="scale must be positive"):
        _encode_dspark_exact_expected_yields(exact_local=None, num_cells=1, yield_scale=0)


def test_exact_yield_decode_aggregates_yields_across_ranks():
    cells = ((128, 512), (128, 640))
    payloads = [
        _payload(
            rows=2,
            native=10_000_000,
            compact=(8_000_000, 9_000_000),
        ),
        _payload(
            rows=4,
            native=20_000_000,
            compact=(18_000_000, 14_000_000),
        ),
        _payload(rows=0, native=0, compact=(0, 0)),
    ]

    native, compact = _decode_dspark_exact_expected_yields(
        payloads=payloads,
        exact_cells=cells,
        graph_batch_size=128,
        yield_scale=1_000_000,
    )

    assert native == 30.0
    assert compact == {512: 26.0, 640: 23.0}


def test_exact_yield_decode_fails_closed_on_an_infeasible_peer():
    payloads = [
        _payload(rows=2, native=10_000_000, compact=(8_000_000,)),
        _payload(rows=4, native=20_000_000, compact=(-1,)),
    ]

    _, compact = _decode_dspark_exact_expected_yields(
        payloads=payloads,
        exact_cells=((128, 512),),
        graph_batch_size=128,
        yield_scale=1_000_000,
    )

    assert compact == {512: 0.0}


def test_exact_yield_decode_rejects_compact_above_native():
    payloads = [_payload(rows=2, native=10_000_000, compact=(11_000_000,))]

    with pytest.raises(RuntimeError, match="exceeds native yield"):
        _decode_dspark_exact_expected_yields(
            payloads=payloads,
            exact_cells=((128, 512),),
            graph_batch_size=128,
            yield_scale=1_000_000,
        )


def test_exact_row_classifier_authenticates_only_the_idle_adp_dummy():
    real = [_request(), _request()]
    assert _classify_dspark_exact_generation_rows(real) == (real, False)
    assert _classify_dspark_exact_generation_rows([]) == (None, False)
    assert _classify_dspark_exact_generation_rows([_request(adp_dummy=True)]) == (
        [],
        True,
    )
    assert _classify_dspark_exact_generation_rows([real[0], _request(adp_dummy=True)]) == (
        None,
        False,
    )
    assert _classify_dspark_exact_generation_rows([_request(other_dummy=True)]) == (None, False)


def test_exact_common_graph_size_preserves_all_rank_termination():
    def round_up(rows):
        return 16 if rows <= 16 else 32

    assert _dspark_exact_common_graph_batch_size([[0, 16], [0, 0]], round_up) == 16

    def reject_round_up(_rows):
        raise AssertionError("all-zero peers must not perform a graph lookup")

    assert _dspark_exact_common_graph_batch_size([[0, 0], [0, 0]], reject_round_up) == 0


@pytest.mark.parametrize(
    ("budget", "secondary_ready", "expected"),
    [(48, False, True), (49, False, True), (50, False, False), (50, True, True)],
)
def test_secondary_dummy_is_required_only_for_a_multirow_remainder(
    budget, secondary_ready, expected
):
    payloads = [[0, 16, 0], [0, 0, int(secondary_ready)]]
    assert (
        _dspark_exact_secondary_padding_ready(
            payloads,
            graph_batch_size=16,
            verifier_budget=budget,
            secondary_ready_index=2,
        )
        is expected
    )


def test_tp_ranks_take_rank_zero_rows():
    calls = []

    class _Dist:
        def tp_cp_broadcast_int64(self, values, root=0):
            calls.append((list(values), root))
            return [3, 1, 2]

    assert _dspark_tp_shared_ragged_lens(_Dist(), [2, 2, 2]) == [3, 1, 2]
    assert calls == [([2, 2, 2], 0)]


def test_exact_bucket_must_match_the_selected_graph_key():
    _validate_dspark_exact_bucket(exact_shape=(16, 48, 3), bucket=48)
    _validate_dspark_exact_bucket(exact_shape=None, bucket=None)
    with pytest.raises(RuntimeError, match="selected captured verifier bucket"):
        _validate_dspark_exact_bucket(exact_shape=(16, 48, 3), bucket=47)


@pytest.mark.parametrize(
    ("peer_sizes", "expected"),
    [((3, 4), (True, True)), ((3, 0), (False, True))],
)
def test_can_queue_reuses_policy_agreement_without_another_collective(peer_sizes, expected):
    batch = _Batch([object()] * 3)

    @mock_target(
        "tensorrt_llm._torch.distributed.communicator:Distributed.tp_cp_allgather_int64",
        bound=True,
    )
    def reject_allgather(values: object) -> NoReturn:
        raise AssertionError("cached agreement issued another collective")

    executor = PyExecutor.__new__(PyExecutor)
    executor.enable_attention_dp = True
    executor.active_requests = []
    executor.dist = SimpleNamespace(tp_size=8, tp_cp_allgather_int64=reject_allgather)
    executor.model_engine = SimpleNamespace(
        _dspark_confidence_enabled=True,
        cuda_graph_runner=SimpleNamespace(adp_shape_agreement=_agreement(batch, peer_sizes)),
    )
    executor.kv_connector_manager = None
    executor.kv_cache_transceiver = None
    executor.drafter = None
    executor.iter_counter = 9
    executor._dspark_dynamic_handled_signature = (9, id(batch), 3, 0, 3)
    executor._handle_dynamic_draft_len = mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._handle_dynamic_draft_len",
        bound=True,
    )(lambda scheduled_batch: None)

    assert executor._can_queue(batch) == expected


def _draft_len_executor(*, confidence_enabled):
    spec_mode = SimpleNamespace(
        support_dynamic_draft_len=lambda: False,
        is_pard=lambda: False,
    )
    spec_config = SimpleNamespace(
        draft_len_schedule=None,
        spec_dec_mode=spec_mode,
        enable_confidence_scheduling=confidence_enabled,
        use_rejection_sampling=False,
        is_linear_tree=True,
        max_draft_len=5,
    )
    executor = PyExecutor.__new__(PyExecutor)
    executor.model_engine = SimpleNamespace(
        max_draft_len=5,
        max_total_draft_tokens=5,
        spec_config=spec_config,
        cuda_graph_runner=SimpleNamespace(
            adp_shape_agreement=None, set_policy_iteration=lambda _iteration: None
        ),
    )
    executor.speculation_permanently_disabled = False
    executor.iter_counter = 9
    executor.dist = None
    return executor


def test_fixed_draft_len_keeps_static_path_without_dynamic_signature():
    executor = _draft_len_executor(confidence_enabled=False)
    batch = _Batch([object()])

    executor._handle_dynamic_draft_len(batch)
    executor._handle_dynamic_draft_len(batch)

    assert executor.runtime_draft_len == 5
    assert not hasattr(executor, "_dspark_dynamic_handled_signature")


def test_confidence_draft_len_runs_only_once_per_iteration():
    executor = _draft_len_executor(confidence_enabled=True)
    request = SimpleNamespace(
        py_draft_tokens=[1, 2, 3, 4, 5],
        py_needs_onehot_draft_probs=False,
    )
    batch = _Batch([request])
    calls = 0

    @mock_target(
        "tensorrt_llm._torch.pyexecutor.py_executor:PyExecutor._dspark_confidence_draft_len",
        bound=True,
    )
    def select_draft_len(scheduled_batch):
        nonlocal calls
        calls += 1
        return 3

    executor._dspark_confidence_draft_len = select_draft_len
    executor._handle_dynamic_draft_len(batch)
    executor._handle_dynamic_draft_len(batch)

    assert calls == 1
    assert executor.runtime_draft_len == 3
    assert request.py_draft_tokens == [1, 2, 3]
    assert executor._dspark_dynamic_handled_signature == (9, id(batch), 1, 0, 1)


def test_rebalance_suspends_both_dummy_variants_and_releases_the_pair_once():
    low = SimpleNamespace(py_request_id=10)
    high = SimpleNamespace(py_request_id=11)
    suspended_ids = []
    resumed_ids = []

    class _Manager:
        def is_request_active(self, request_id):
            return request_id in {10, 11}

        def suspend_request(self, request):
            suspended_ids.append(request.py_request_id)

        def resume_request(self, request):
            resumed_ids.append(request.py_request_id)
            return request.py_request_id != 11

    released = []
    runner = SimpleNamespace(
        padding_dummy_requests={5: low},
        secondary_padding_dummy_requests={5: high},
        release_padding_dummy=lambda resource, draft_len: released.append((resource, draft_len)),
    )
    executor = PyExecutor.__new__(PyExecutor)
    executor.model_engine = SimpleNamespace(cuda_graph_runner=runner)
    executor.resource_manager = object()
    manager = _Manager()

    suspended = executor._suspend_padding_dummies_for_rebalance(manager)
    executor._resume_padding_dummies_after_rebalance(manager, suspended)

    assert suspended == [(5, 0, low), (5, 1, high)]
    assert suspended_ids == [10, 11]
    assert resumed_ids == [10, 11]
    assert released == [(executor.resource_manager, 5)]


def _policy_executor():
    from unittest.mock import Mock

    executor = _draft_len_executor(confidence_enabled=True)
    requests = [
        SimpleNamespace(
            py_request_id=index + 100,
            is_dummy=False,
            is_attention_dp_dummy=False,
            py_draft_tokens=[1, 2, 3, 4, 5],
            py_needs_onehot_draft_probs=False,
            py_verify_len=2,
        )
        for index in range(3)
    ]
    batch = _Batch(requests)
    batch.can_run_cuda_graph = True
    table = SimpleNamespace(
        candidate_cells=lambda: ((4, 12),),
        collective_identity_words=tuple(range(8)),
    )
    local = SimpleNamespace(
        num_requests=3,
        native_expected_yield=12.0,
        compact_expected_yields=(10.0,),
    )
    planner = SimpleNamespace(
        cost_table=table,
        exact_cost_table=table,
        max_verify_len=5,
        cfg=SimpleNamespace(min_verify_len=1),
        prepare_exact_sps_decision=Mock(return_value=local),
        allocate_exact_sps_candidate=Mock(return_value=([3, 2, 3], 11, 1)),
        device_windows=False,
    )
    worker = SimpleNamespace(
        verify_planner=planner,
        confidence_row_for=lambda request_id: request_id - 100,
        staged_confidence_buffer=Mock(return_value=None),
        bump_draft_seq=Mock(),
    )
    runner = executor.model_engine.cuda_graph_runner
    runner.enabled = True
    runner.padding_enabled = True
    runner.config = SimpleNamespace(batch_size=4, use_mrope=False)
    runner.padding_dummy_requests = {5: object()}
    runner.secondary_padding_dummy_requests = {5: object()}
    runner._round_up_batch_size_with_draft_len = lambda *_args: 4
    runner._round_up_batch_size = lambda _rows: 4
    runner.agreed_ragged_bucket = 99
    runner.ragged_pad_verify_len = 4
    runner.ragged_zero_real_high_rows = 2
    executor.model_engine._get_spec_worker = mock_target(
        "tensorrt_llm._torch.pyexecutor.model_engine:ModelEngine._get_spec_worker",
        bound=True,
    )(lambda: worker)
    executor.model_engine._dspark_trims_submitted_tokens = True
    executor.model_engine._dspark_device_budget = 99
    executor.model_engine.fit_ragged_verify_lens = Mock(return_value=12)
    executor.dist = SimpleNamespace(tp_size=1)
    return executor, batch, worker


def _assert_policy_native_cleanup(executor, batch):
    runner = executor.model_engine.cuda_graph_runner
    assert executor.model_engine._dspark_device_budget is None
    assert runner.agreed_ragged_bucket is None
    assert runner.ragged_pad_verify_len == 0
    assert runner.ragged_zero_real_high_rows == 0
    assert all(request.py_verify_len is None for request in batch.generation_requests)


def test_unqueueable_policy_clears_ragged_state_without_rewriting_draft_buffers():
    executor, batch, worker = _policy_executor()

    def exchange(payload):
        peer = list(payload)
        peer[-3] = 0
        return SimpleNamespace(tolist=lambda: [payload, peer])

    executor.dist = SimpleNamespace(tp_size=2, tp_allgather_int64=exchange)
    before = [list(request.py_draft_tokens) for request in batch.generation_requests]
    executor._handle_dynamic_draft_len(batch)

    _assert_policy_native_cleanup(executor, batch)
    assert executor.runtime_draft_len == 5
    assert not executor.model_engine.cuda_graph_runner.adp_shape_agreement.can_queue
    assert [request.py_draft_tokens for request in batch.generation_requests] == before
    executor.model_engine.fit_ragged_verify_lens.assert_not_called()
    worker.staged_confidence_buffer.assert_not_called()


def test_no_compact_budget_clears_state_but_stages_the_next_confidence(monkeypatch):
    from tensorrt_llm._torch.speculative import dspark_planner

    executor, batch, worker = _policy_executor()
    monkeypatch.setattr(dspark_planner, "select_exact_sps_candidate", lambda **_kwargs: 0)

    assert executor._dspark_confidence_draft_len(batch) == 5

    _assert_policy_native_cleanup(executor, batch)
    assert executor.model_engine.cuda_graph_runner.adp_shape_agreement.ragged_bucket is None
    executor.model_engine.fit_ragged_verify_lens.assert_not_called()
    worker.staged_confidence_buffer.assert_called_once_with()
    worker.bump_draft_seq.assert_not_called()


@pytest.mark.parametrize("mismatch", ["bucket", "graph_batch_size"])
def test_policy_rejects_a_fitted_key_different_from_the_agreed_exact_cell(monkeypatch, mismatch):
    from tensorrt_llm._torch.pyexecutor import py_executor
    from tensorrt_llm._torch.speculative import dspark_planner

    executor, batch, worker = _policy_executor()
    monkeypatch.setattr(dspark_planner, "select_exact_sps_candidate", lambda **_kwargs: 12)
    if mismatch == "bucket":
        executor.model_engine.fit_ragged_verify_lens.return_value = 13
        message = "selected captured verifier bucket"
    else:
        monkeypatch.setattr(py_executor, "_dspark_exact_common_graph_batch_size", lambda *_args: 8)
        message = "disagrees with the cached ADP padding shape"

    with pytest.raises(RuntimeError, match=message):
        executor._dspark_confidence_draft_len(batch)

    executor.model_engine.fit_ragged_verify_lens.assert_called_once()
    worker.staged_confidence_buffer.assert_not_called()


def test_cost_profiler_schedule_replaces_the_policy(monkeypatch):
    from unittest.mock import Mock

    from tensorrt_llm._torch.speculative import dspark_planner

    executor, batch, worker = _policy_executor()
    planner = worker.verify_planner
    planner.exact_cost_table.production_candidate_budgets = lambda _graph_batch_size: (12,)
    executor._dspark_cost_profiler = SimpleNamespace(choose=Mock(return_value=12))
    select = Mock(side_effect=AssertionError("the policy must not run while profiling"))
    monkeypatch.setattr(dspark_planner, "select_exact_sps_candidate", select)

    executor._dspark_confidence_draft_len(batch)

    executor._dspark_cost_profiler.choose.assert_called_once_with(
        iteration=int(executor.iter_counter),
        graph_batch_size=4,
        budgets=(0, 12),
        all_ranks_full=False,
    )
    select.assert_not_called()
    fit_kwargs = executor.model_engine.fit_ragged_verify_lens.call_args.kwargs
    assert fit_kwargs["exact_shape"] == (4, 12, 1)


@pytest.mark.parametrize(
    ("enable_attention_dp", "cached_attention_dp"),
    [(False, False), (True, True), (False, True), (True, False)],
)
def test_tp_ranks_fit_rank_zero_verify_lens(
    monkeypatch: pytest.MonkeyPatch, enable_attention_dp: bool, cached_attention_dp: bool
) -> None:
    from tensorrt_llm._torch.speculative import dspark_planner

    executor, batch, _worker = _policy_executor()
    executor.enable_attention_dp = enable_attention_dp
    monkeypatch.setattr(dspark_planner, "select_exact_sps_candidate", lambda **_kwargs: 12)
    broadcasts = []

    def broadcast(values, root=0):
        broadcasts.append((list(values), root))
        return [2, 3, 3]

    executor.dist = SimpleNamespace(
        tp_size=2,
        mapping=SimpleNamespace(enable_attention_dp=cached_attention_dp),
        tp_allgather_int64=lambda payload: SimpleNamespace(tolist=lambda: [payload, list(payload)]),
        tp_cp_broadcast_int64=broadcast,
    )

    executor._dspark_confidence_draft_len(batch)

    fitted_lens = executor.model_engine.fit_ragged_verify_lens.call_args.args[1]
    if enable_attention_dp:
        assert broadcasts == []
        assert fitted_lens == [3, 2, 3]
    else:
        assert broadcasts == [([3, 2, 3], 0)]
        assert fitted_lens == [2, 3, 3]
