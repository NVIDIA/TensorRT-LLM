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
"""A generation server dies under a pipeline-parallel context server whose pipeline then runs dry.

The real ``PyExecutor._executor_loop_pp`` and ``_handle_executed_batch`` on ``pp_size`` threads with the real
disagg coordinator, ``KvCacheTransceiverV2`` (status, cancel and lagged-mode code), the lagged send agreement
(``TLLM_PP_DISAGG_LAGGED_CONSENSUS=1``) and its termination handler, on the harness of
``test_pp_disagg_lagged_consensus.py``; in the second group also the real stage agreement
(``TLLM_PP_STAGE_AGREE=1``, harness of ``test_pp_stage_agree_lagged_loop.py``) and the first rank's admission
ledger (``TRTLLM_PP_DFLASH_CONTEXT=1``, ``pp_admission.py``), with the lagged send agreement and, as a separate
case, without it (the stage agreement alone, which frees through the stock termination vote ring).

The dead generation server: the KV sends of the requests routed to it never finish on any stage (their reader
is gone). Only ``kv_transfer_timeout_ms`` ends them; in the ``hang_mid_write`` cases a write is still in
flight when the cancel comes, so the cancel is refused until that write ends. The pipeline then runs dry: in
the first group the only requests left are those sends; in the second group the last stage's pool is held by
those requests, so the admission ledger holds every waiting first chunk until their pages come back, and
nothing runs.

Checked: every stage flags the timeouts while nothing runs, cancels the sends (retrying a refused cancel),
frees the requests on every stage (in the same iteration under the lagged termination agreement), and the held
prompts then run to the end. Without
the per-iteration timeout check of an idle PP loop the run never settles (the context server freezes once
its generation server is killed).
"""

import sys
import types

import pytest
import test_pp_disagg_lagged_consensus as H
import test_pp_stage_agree_lagged_loop as C

from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
    LaggedDisaggPPTerminationHandler,
)
from tensorrt_llm._torch.disaggregation.pp_dflash_context import PP_DFLASH_CONTEXT_ENV
from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.pp_admission import (
    Constraint,
    PPAdmissionLedger,
    StageSnapshot,
    blocks_for,
)

pytestmark = pytest.mark.cpu_only

TIMEOUT_MS = 80


def _dead_gen_fabric(pp_size, dead, behaviour="hang"):
    """Every stage's send of each request in ``dead`` hangs: its generation server is gone."""
    return H._Fabric(0.002, {(rank, rid): behaviour for rank in range(pp_size) for rid in dead})


def _check_refused(fabric, behaviour, pp_size, dead):
    """With a write in flight at the cancel, every dead send's cancel was refused at least once."""
    if behaviour != "hang_mid_write":
        return
    refused = [s for s in fabric.sessions if s.disagg_request_id in dead and s.refused_cancels]
    assert len(refused) == pp_size * len(dead), len(refused)


def _check_settled(executors, log, pp_size, prompts, dead, lagged=True):
    for r in range(pp_size):
        outcomes = {rid: state for rid, (_, state) in log.released[r].items()}
        assert set(outcomes) == set(range(len(prompts))), r
        assert executors[r].kv_cache_transceiver._send_sessions == {}
        assert sorted(rid for _, rid in log.terminated[r]) == list(range(len(prompts)))
        assert all(state == LlmRequestState.DISAGG_CONTEXT_COMPLETE for state in outcomes.values())
    if not lagged:
        # The stock vote ring frees a request once every stage queued it; each stage frees it on its
        # own pass of the ring.
        return
    for r in range(1, pp_size):
        # Each dead send was cancelled on that stage's own timeout; the requests were freed in one
        # iteration on every stage.
        assert log.terminated[r] == log.terminated[0]
    for exe in executors:
        assert exe._pp_disagg_lag.iteration == executors[0]._pp_disagg_lag.iteration


# --------------------------------------------------------------------------- the dead sends alone


@pytest.mark.parametrize("behaviour", ["hang", "hang_mid_write"])
@pytest.mark.parametrize("pp_size", [2, 4])
def test_dead_gen_sends_time_out_after_the_pipeline_ran_dry(monkeypatch, pp_size, behaviour):
    """Six prompts, two of them for the dead server: the other four finish long before the timeout, after
    which no micro-batch runs. The two sends still time out on every stage and are freed everywhere, also
    when each cancel is refused until the write in flight at the cancel has ended."""
    prompts = (128,) * 6
    dead = (1, 4)
    fabric = _dead_gen_fabric(pp_size, dead, behaviour)
    executors, world, log, n = H._run(
        monkeypatch,
        lagged=True,
        pp_size=pp_size,
        prompts=prompts,
        fabric=fabric,
        timeout_ms=TIMEOUT_MS,
        max_iterations=5000,
    )
    _check_settled(executors, log, pp_size, prompts, dead)
    _check_refused(fabric, behaviour, pp_size, dead)
    assert all(not calls for calls in world.collectives.values())
    # The pipeline was idle when the timeouts fired: the last batch was handled well before them.
    handled = H._num_microbatches(prompts, 64)
    assert log.handled[0] == handled


# --------------------------------------------------------------------------- with the admission ledger

TPB = 64
PROMPT = 6 * TPB + 10  # blocks_for -> 8 slots per prompt
SLOTS = blocks_for(PROMPT, TPB)


class _RoomPool(C._Pool):
    """The combined harness's pool with capacity: an admitted request holds ``SLOTS`` slots on this stage
    from its admission until it is freed; ``deficit`` slots are kept out of the room the stage reports
    (what KV round trip's return slot reserve and worker budget take from a stage's admission room)."""

    def __init__(self, stage, prompts, capacity, deficit):
        super().__init__(stage, prompts)
        self.capacity = capacity
        self.deficit = deficit
        self.holding = set()
        self.peak = 0

    def _hold(self, rid):
        with self._lock:
            self.holding.add(rid)
            self.peak = max(self.peak, len(self.holding) * SLOTS)
            if len(self.holding) * SLOTS > self.capacity:
                raise RuntimeError(f"stage {self.stage}: request {rid} does not fit")

    def admit_leader(self, req):
        depth = super().admit_leader(req)
        self._hold(req.py_request_id)
        return depth

    def adopt_first(self, req, position, chunk_size):
        ok = super().adopt_first(req, position, chunk_size)
        self._hold(req.py_request_id)
        return ok

    def free(self, rid):
        with self._lock:
            self.holding.discard(rid)

    def pp_admission_snapshot(self):
        with self._lock:
            available = self.capacity - len(self.holding) * SLOTS - self.deficit
        return StageSnapshot(TPB, (Constraint(available, None, self.capacity, (None,)),))


class _Admitting(C._Combined):
    def _do_terminate_request(self, request):
        super()._do_terminate_request(request)
        self._pool.free(request.py_request_id)


def _run_admitting(monkeypatch, *, pp_size, prompts, fabric, capacities, deficit, lagged):
    monkeypatch.setenv(PP_DFLASH_CONTEXT_ENV, "1")
    made = []
    original = C._make

    def make(world, rank, n, prompts_, budget, gpu, log, cfg):
        exe = original(world, rank, n, prompts_, budget, gpu, log, cfg)
        exe.__class__ = _Admitting
        for req in exe.active_requests:
            req.py_draft_tokens = None
        pool = _RoomPool(rank, list(prompts_), capacities[rank], deficit if rank else 0)
        exe._pool = pool
        exe.kv_cache_manager = pool
        exe.scheduler.reserve_first_context_chunk = pool.reserve
        exe.scheduler.release_context_admission = pool.release_admission
        exe.scheduler.adopt_first_context_chunk = pool.adopt_first
        exe.scheduler.context_pages_refused_last_pass = lambda: False
        exe.scheduler.pages_return_pending = lambda active: True
        exe._pp_admission = PPAdmissionLedger(pp_size, budget)
        exe.kv_cache_transceiver.kv_transfer_timeout_ms = TIMEOUT_MS
        exe._max_iterations = 5000
        made.append(exe)
        return exe

    monkeypatch.setattr(C, "_make", make)
    executors, world, log, n, seen = C._run(
        monkeypatch, pp_size=pp_size, prompts=prompts, fabric=fabric, lagged=lagged
    )
    return executors, world, log


@pytest.mark.parametrize("pp_size", [2, 4])
@pytest.mark.parametrize(
    "deficit", [0, SLOTS], ids=["round_trip_off_margin", "round_trip_on_margin"]
)
@pytest.mark.parametrize(
    "lagged,behaviour",
    [(True, "hang"), (True, "hang_mid_write"), (False, "hang")],
    ids=["lagged", "lagged_mid_write", "stage_agree_only"],
)
def test_admission_ledger_held_by_dead_gen_pages_resumes_after_the_timeout(
    monkeypatch, pp_size, deficit, lagged, behaviour
):
    """The rig's freeze: the dead server's requests (the first three) hold the last stage's pool. The ledger
    holds every later first chunk for lack of room on that stage, the pipeline runs dry, and the room comes
    back only when the dead sends time out. With a deficit the size of the KV round trip budgets the last stage has one
    prompt less of room; it freezes the same way. ``stage_agree_only``: the stage agreement without the lagged send
    agreement, so idle passes drive the stock termination vote ring."""
    dead = (0, 1, 2)
    prompts = (PROMPT,) * 8
    # The last stage fits the three dead requests and no fourth prompt beside them (after the deficit).
    last = len(dead) * SLOTS + deficit + SLOTS - 1
    capacities = [100 * SLOTS] * (pp_size - 1) + [last]
    fabric = _dead_gen_fabric(pp_size, dead, behaviour)
    executors, world, log = _run_admitting(
        monkeypatch,
        pp_size=pp_size,
        prompts=prompts,
        fabric=fabric,
        capacities=capacities,
        deficit=deficit,
        lagged=lagged,
    )
    _check_settled(executors, log, pp_size, prompts, dead, lagged)
    _check_refused(fabric, behaviour, pp_size, dead)
    assert (executors[0]._pp_disagg_lag is not None) == lagged
    leader = executors[0]
    ledger = leader._pp_admission
    assert ledger.num_held_iterations > 0
    assert leader._pp_stage_agree.num_admitted == len(prompts)
    # Lagged, no stage enters a collective; stock, the transfer status consensus is one.
    assert all(not calls for calls in world.collectives.values()) == lagged
    for exe in executors:
        assert exe._pool.holding == set()
        assert exe._pool.peak <= exe._pool.capacity
    # The dead sends were freed before any prompt beyond the last stage's room was admitted.
    first_freed = min(it for it, rid in log.terminated[0] if rid in dead)
    assert first_freed > 0


def test_idle_pass_checks_timeouts_and_the_termination_ring_only_when_nothing_ran(monkeypatch):
    """The idle-pass hook: rank-uniform (it reads the broadcast executed-batch count), so the stock
    termination ring stays matched; it does nothing on a pass that handled a batch, and nothing with
    neither the stage agreement nor the lagged agreement on (stock PP is unchanged). With the lagged
    agreement the termination call frees nothing (the lagged decision does): only the timeout check acts."""
    calls = []
    exe = object.__new__(py_executor_module.PyExecutor)
    exe._disagg_coordinator = types.SimpleNamespace(
        check_transfer_timeouts=lambda only_with_context_sends=False: calls.append(
            ("timeouts", only_with_context_sends)
        )
    )
    exe._disagg_pp_termination_handler = types.SimpleNamespace(
        terminate_pending_requests=lambda: calls.append(("ring",))
    )
    exe._pending_recompute_pause_ids = set()
    exe._pp_stage_agree = None
    exe._pp_disagg_lag = None
    exe._progress_disagg_when_idle(0)
    assert calls == []
    exe._pp_stage_agree = object()
    exe._progress_disagg_when_idle(1)
    assert calls == []
    exe._progress_disagg_when_idle(0)
    assert calls == [("timeouts", True), ("ring",)]
    calls.clear()
    # A pending recompute pause drives the ring itself (its own idle hook): not twice.
    exe._pending_recompute_pause_ids = {7}
    exe._progress_disagg_when_idle(0)
    assert calls == [("timeouts", True)]
    calls.clear()
    exe._pp_stage_agree = None
    exe._pp_disagg_lag = object()
    exe._pending_recompute_pause_ids = set()
    freed = []
    lagged_handler = LaggedDisaggPPTerminationHandler(freed.append)
    lagged_handler.terminate(types.SimpleNamespace(py_request_id=3))
    exe._disagg_pp_termination_handler = lagged_handler
    exe._progress_disagg_when_idle(0)
    assert calls == [("timeouts", True)]
    assert freed == [] and lagged_handler.pending_ids() == [3]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
