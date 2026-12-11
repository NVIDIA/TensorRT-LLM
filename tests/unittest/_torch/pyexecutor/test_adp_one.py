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
"""ADP-ONE: the attention-DP padding agreed inside the CUDA graph shape exchange.

Lock-stepped ranks (a real rendezvous per exchange) check that every rank enters the same
exchanges with payloads of the same length, that a repeated padded size takes one exchange and
that the padding always equals the stock padding exchange's. The executor's startup agreement
turns ADP-ONE on on every rank or on none.
"""

import itertools
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import SampleType
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter

pytestmark = pytest.mark.cpu_only

_SIZES = [1, 2, 4, 8]


class _Lockstep:
    """N ranks; each exchange is a barrier rendezvous over what every rank sent."""

    def __init__(self, n=2, timeout=5.0):
        self.n = n
        self.barrier = threading.Barrier(n, timeout=timeout)
        self.lock = threading.Lock()
        self.sent = {}
        self.calls = {r: [] for r in range(n)}

    def _exchange(self, rank, value):
        with self.lock:
            self.calls[rank].append(len(value))
            self.sent[rank] = list(value)
        self.barrier.wait()
        with self.lock:
            rows = [self.sent[r] for r in range(self.n)]
        self.barrier.wait()
        if len({len(r) for r in rows}) != 1:
            raise AssertionError(f"ranks sent payloads of different lengths: {rows}")
        return np.asarray(rows, dtype=np.int64)

    def for_rank(self, rank):
        outer = self
        return SimpleNamespace(
            native_int64_collectives=True,
            has_cp_helix=False,
            tp_rank=rank,
            rank=rank,
            tp_size=outer.n,
            world_size=outer.n,
            pp_size=1,
            mapping=SimpleNamespace(pp_size=1, cp_size=1, tp_size=outer.n, world_size=outer.n),
            tp_allgather_int64=lambda values: outer._exchange(rank, values),
            tp_allgather=lambda obj, small_payload=False: outer._exchange(rank, obj).tolist(),
        )


def _run(n, fn, timeout=60):
    results = {}

    def target(rank):
        try:
            results[rank] = fn(rank)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            results[rank] = exc

    threads = [threading.Thread(target=target, args=(r,), daemon=True) for r in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    assert not any(t.is_alive() for t in threads), "a rank is stuck in a collective"
    for r in range(n):
        if isinstance(results[r], BaseException):
            raise AssertionError(f"rank {r} failed: {results[r]!r}") from results[r]
    return [results[r] for r in range(n)]


class _Batch:
    def __init__(self, n):
        self.generation_requests = [SimpleNamespace(py_request_id=i) for i in range(n)]

    @property
    def batch_size(self):
        return len(self.generation_requests)


def _round_up(bs, draft_len):
    return next((size for size in _SIZES if size >= bs), 0)


def _append(batch, resource_manager, draft_len, dummy, count):
    batch.generation_requests.extend([dummy] * count)
    return count


def _make_runner(dist, *, can_run=True, adp_one=True):
    """A runner whose padding and shape exchanges are the real ones, with a minimal shape row."""
    runner = object.__new__(CUDAGraphRunner)
    runner.enabled = True
    runner.padding_enabled = True
    runner.max_supported_batch_size = 8
    runner.is_encoder_decoder = False
    runner._capture_allowed = False
    runner.config = SimpleNamespace(
        enable_attention_dp=True,
        mapping=SimpleNamespace(tp_size=dist.tp_size),
        dist=dist,
        batch_size=16,
    )
    runner._round_up_batch_size_with_draft_len = _round_up
    runner._can_run_cuda_graph_batch = lambda batch: can_run
    runner._validate_padding_batch_size = lambda batch, size: None
    runner._get_or_create_padding_dummy = lambda rm, draft_len: SimpleNamespace(py_request_id=-1)
    runner._append_padding_requests = _append
    runner._adp_graph_batch_payload = lambda batch, ok, tier, mode, variants, tokens: [
        int(ok),
        batch.batch_size,
        0,
    ]
    runner._parse_adp_graph_batch_rows = lambda rows, batch, mode, tokens: [
        (bool(row[0]), int(row[1])) for row in rows.tolist()
    ]
    if adp_one:
        CUDAGraphRunner.enable_adp_one(runner)
    return runner


def _step(runner, n, draft_len=0):
    """One forward entry: pad, then the folded exchange (re-padding through the stock exchange on
    a miss) as maybe_get_cuda_graph runs it. Returns the padded size the forward sees."""
    batch = _Batch(n)
    with runner.pad_batch(batch, Mock(), draft_len, adp_one=True) as padded:
        pending = runner._take_adp_one_pending()
        if pending is not None:
            rows = runner._adp_one_exchange(
                pending, padded, pending.can_run_cuda_graph, SampleType.FULL, (), None
            )
            if rows is None:
                runner._adp_one_repad(pending, padded)
        seen = padded.batch_size
    assert batch.batch_size == n, "the padding was not stripped back to the scheduled batch"
    return seen


def _two_ranks(steps, *, adp_one=True, can_run=(True, True), draft=(0, 0)):
    dist = _Lockstep()

    def rank_fn(rank):
        runner = _make_runner(dist.for_rank(rank), can_run=can_run[rank], adp_one=adp_one)
        return [_step(runner, sizes[rank], draft[rank]) for sizes in steps]

    return _run(2, rank_fn), dist


def test_a_repeated_padded_size_is_one_exchange():
    # Cold hint: each rank guesses its own size; 3 and 4 both pad to 4.
    out, dist = _two_ranks([(3, 4)])
    assert out == [[4], [4]]
    assert dist.calls[0] == dist.calls[1] == [7]


def test_a_size_change_falls_back_to_the_stock_padding_exchange_on_every_rank():
    steps = [(3, 6), (3, 6), (2, 3), (5, 1)]
    out, dist = _two_ranks(steps)
    stock, stock_dist = _two_ranks(steps, adp_one=False)
    assert out == stock == [[8, 8, 4, 8], [8, 8, 4, 8]]
    # miss (cold hint), hit (hint 6), miss (largest shrank), miss (grew)
    assert dist.calls[0] == dist.calls[1] == [7, 3, 7, 7, 3, 7, 3]
    assert stock_dist.calls[0] == [3, 3, 3, 3]


def test_differing_draft_lengths_fall_back():
    _, dist = _two_ranks([(3, 3)], draft=(0, 1))
    assert dist.calls[0] == [7, 3]


def test_padding_matches_the_stock_padding_everywhere():
    cases = list(
        itertools.product(
            [1, 2, 3, 5, 7, 9], [1, 3, 4, 8], [0, 3, 6], [(True, True), (True, False)]
        )
    )
    for hint_first in (False, True):
        dist, stock_dist = _Lockstep(), _Lockstep()

        def rank_fn(rank, d, adp_one):
            padded = []
            for a, b, hint, can_run in cases:
                runner = _make_runner(d.for_rank(rank), can_run=can_run[rank], adp_one=adp_one)
                runner._adp_one_hint = hint if hint_first else 0
                padded.append(_step(runner, (a, b)[rank]))
            return padded

        one = _run(2, lambda r: rank_fn(r, dist, True))
        stock = _run(2, lambda r: rank_fn(r, stock_dist, False))
        assert one == stock
        assert dist.calls[0] == dist.calls[1]


def test_capture_and_encoder_decoder_never_guess():
    runner = _make_runner(_Lockstep(n=2).for_rank(0))
    runner._capture_allowed = True
    assert not runner._adp_one_engaged()
    runner._capture_allowed = False
    runner.is_encoder_decoder = True
    assert not runner._adp_one_engaged()


def test_the_lookup_repads_and_agrees_again_when_the_folded_exchange_misses():
    runner = object.__new__(CUDAGraphRunner)
    pending = SimpleNamespace(applied=1)
    runner._adp_one_pending = pending
    view = (False, True, 4, (SampleType.FULL, ()), None)
    runner._local_graph_view = Mock(return_value=view)
    runner._agree_graph_shape = Mock(side_effect=[None, (False, None, None)])
    runner._adp_one_repad = Mock()
    batch = _Batch(4)
    repads = []
    with patch(
        "tensorrt_llm._torch.pyexecutor.cuda_graph_runner.ExpertStatistic.should_record",
        return_value=False,
    ):
        result = runner.maybe_get_cuda_graph(
            batch, enable_spec_decode=False, attn_metadata=object(), on_repad=repads.append
        )
    assert result == (None, None, None)
    runner._adp_one_repad.assert_called_once_with(pending, batch)
    assert repads == [batch]
    first, second = runner._agree_graph_shape.call_args_list
    assert first.kwargs["adp_one"] is pending
    assert "adp_one" not in second.kwargs
    assert runner._adp_one_pending is None


# ---- executor: every rank or none ----


def _executor(proxy, digest=7):
    ex = object.__new__(PyExecutor)
    ex.dist = proxy
    ex.enable_attention_dp = True
    ex._enable_remote_tail_adp = False
    ex._disagg_coordinator = Mock()
    ex.adp_router = DefaultADPRouter(dist=proxy)
    ex._kv_load_tracker = SimpleNamespace(enabled=False)
    ex.model_engine = SimpleNamespace(
        cuda_graph_runner=Mock(**{"adp_one_digest.return_value": digest})
    )
    return ex


@pytest.mark.parametrize(
    "requested, digests, engaged",
    [
        ((True, True), (7, 7), True),
        ((True, True), (7, 8), False),
    ],
    # The request is uniform per model (the MiniMax-M3.1 targets set it at import); a rank without it runs no
    # agreement at all, so a one-rank-off case is not a configuration.
    ids=["agreed", "graph_sizes_differ"],
)
def test_every_rank_agrees_whether_adp_one_runs(requested, digests, engaged):
    dist = _Lockstep()

    def rank_fn(rank):
        ex = _executor(dist.for_rank(rank), digest=digests[rank])
        PyExecutor._agree_adp_exchanges(ex, requested=requested[rank], killed_parts=())
        return (
            ex._adp_one,
            ex.model_engine.cuda_graph_runner.enable_adp_one.called,
            ex._disagg_coordinator.enable_rank_state_votes.called,
        )

    assert _run(2, rank_fn) == [(engaged, engaged, engaged)] * 2
    assert dist.calls[0] == dist.calls[1] and len(dist.calls[0]) == 1


def test_a_rank_state_schema_difference_stops_every_rank():
    dist = _Lockstep()

    def rank_fn(rank):
        ex = _executor(dist.for_rank(rank))
        ex._kv_load_tracker.enabled = rank == 1
        with pytest.raises(RuntimeError, match="kv_cache_load"):
            PyExecutor._agree_adp_exchanges(ex, requested=True)
        return True

    assert _run(2, rank_fn) == [True, True]


def test_m31_dep_still_agrees_the_int64_exchange_and_adp_one():
    """The MiniMax-M3.1 targets request ADP-ONE through their runtime hooks; every rank still enters the agreement
    and turns on the int64 rank-state exchange and ADP-ONE."""
    dist = _Lockstep()

    class _NativeInt64(SimpleNamespace):
        # The router reads native int64 support from the communicator's class.
        native_int64_collectives = True

    def rank_fn(rank):
        ex = _executor(_NativeInt64(**vars(dist.for_rank(rank))))
        ex._adp_one_requested = True
        PyExecutor._agree_adp_exchanges(ex, killed_parts=())
        return ex._adp_one, ex.adp_router.uses_int64_rank_state_exchange()

    assert _run(2, rank_fn) == [(True, True)] * 2
    assert dist.calls[0] == dist.calls[1] and len(dist.calls[0]) == 1


def test_a_model_without_the_adp_one_request_runs_no_startup_collective():
    """Without the ADP-ONE request nothing is agreed, whatever the router: no startup collective, and the default
    router keeps main's int64 rank-state gather."""
    dist = _Lockstep()

    def rank_fn(rank):
        ex = _executor(dist.for_rank(rank))
        PyExecutor._agree_adp_exchanges(ex)
        return ex._adp_one, ex.adp_router.uses_int64_rank_state_exchange()

    assert _run(2, rank_fn) == [(False, False)] * 2
    assert dist.calls[0] == [] and dist.calls[1] == []
