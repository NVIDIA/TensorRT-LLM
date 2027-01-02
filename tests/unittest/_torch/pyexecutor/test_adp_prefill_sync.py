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
"""CPU-only unit tests for attention-DP prefill cadence and Phase 2 context caps."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from _torch.pyexecutor.kv_cache.test_kv_cache_v2_scheduler import (
    make_ctx_request,
    make_encoder_request,
    make_encoder_scheduler,
    make_gen_request,
    make_kv_cache_manager,
    make_scheduler,
)

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync import (
    ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS,
    ENV_PREFILL_BALANCE_MIN_TOKENS,
    ENV_PREFILL_BALANCE_MODE,
    ENV_PREFILL_CADENCE,
    ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS,
    ENV_PREFILL_ZERO_GEN_CADENCE,
    ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN,
    ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN,
    AdpPrefillSyncController,
    install_adp_prefill_sync,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import SchedulerOutput
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy, ContextSchedulingPolicy

pytestmark = pytest.mark.cpu_only


class _BarrierDist:
    """Thread-synchronized mock of ``Distributed.tp_allgather_int64``."""

    def __init__(self, world_size: int, *, pp_size: int = 1):
        self.world_size = world_size
        self.pp_size = pp_size
        self._barrier = threading.Barrier(world_size, timeout=5.0)
        self._slots: list[list[int] | None] = [None] * world_size
        self.call_counts = [0] * world_size

    def abort(self) -> None:
        self._barrier.abort()

    def for_rank(self, rank: int):
        parent = self

        class _RankDist:
            pp_size = parent.pp_size

            def tp_allgather_int64(self, values):
                parent.call_counts[rank] += 1
                parent._slots[rank] = list(values)
                parent._barrier.wait()
                gathered = np.array(parent._slots, dtype=np.int64)
                parent._barrier.wait()
                return gathered

        return _RankDist()


def _make_v2_ctx(req_id: int, remaining: int, *, prompt_len: int | None = None):
    req = make_ctx_request(req_id, remaining, prompt_len=prompt_len or remaining)
    req.is_attention_dp_dummy = False
    req.py_uncached_prefill_tokens = None
    return req


def _make_v2_gen(req_id: int, *, beam_width: int = 1, dummy: bool = False):
    req = make_gen_request(req_id, beam_width=beam_width)
    req.is_attention_dp_dummy = dummy
    return req


def _make_v2_scheduler(
    *,
    max_num_tokens: int = 8192,
    chunk_unit_size: int = 32,
    tokens_per_block: int = 32,
    chunking_enabled: bool = True,
    probe_reuse_fn=None,
    scheduler_kwargs: dict | None = None,
    **mgr_kwargs,
):
    mgr = make_kv_cache_manager(tokens_per_block=tokens_per_block, **mgr_kwargs)
    if probe_reuse_fn is not None:
        mgr.probe_context_reuse.side_effect = probe_reuse_fn
    ctx_chunk_config = (None, chunk_unit_size) if chunking_enabled else None
    sched = make_scheduler(
        mgr,
        max_num_tokens=max_num_tokens,
        ctx_chunk_config=ctx_chunk_config,
        **(scheduler_kwargs or {}),
    )
    return sched, mgr


def _make_controller(
    dist,
    sched,
    *,
    cadence: int | None = None,
    cadence_min_gen: int = 16,
    balance_mode: str | None = None,
    balance_min_tokens: int = 2048,
    balance_min_gen: int = 8,
    zero_gen_cadence: int | None = None,
    zero_gen_min_total_gen: int = 4,
    zero_gen_max_total_gen: int = 0,
):
    return AdpPrefillSyncController(
        SimpleNamespace(dist=dist),
        sched,
        cadence=cadence,
        cadence_min_gen_requests=cadence_min_gen,
        balance_mode=balance_mode,
        balance_min_tokens=balance_min_tokens,
        balance_min_gen_requests=balance_min_gen,
        zero_gen_cadence=zero_gen_cadence,
        zero_gen_min_total_gen=zero_gen_min_total_gen,
        zero_gen_max_total_gen=zero_gen_max_total_gen,
    )


def _run_ranks(fn, dist: _BarrierDist, world_size: int = 4):
    results = [None] * world_size
    errors: list[BaseException] = []

    def _worker(rank: int):
        try:
            results[rank] = fn(rank)
        except BaseException as exc:
            errors.append(exc)
            dist.abort()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive(), "rank worker timed out"
    if errors:
        raise errors[0]
    return results


def test_env_var_installation_and_guards(monkeypatch):
    sched, _ = _make_v2_scheduler()
    executor = SimpleNamespace(
        enable_attention_dp=True,
        dist=SimpleNamespace(pp_size=1),
        kv_cache_transceiver=None,
        scheduler=sched,
        max_batch_size=32,
    )

    assert install_adp_prefill_sync(executor, environ={}) is None
    assert install_adp_prefill_sync(executor, environ={ENV_PREFILL_CADENCE: "0"}) is None
    assert install_adp_prefill_sync(executor, environ={ENV_PREFILL_ZERO_GEN_CADENCE: "0"}) is None

    # Malformed ZGC bounds are ignored when ZGC is off, and the startup log omits ZGC fields.
    with patch("tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.info") as info:
        ctrl = install_adp_prefill_sync(
            executor,
            environ={
                ENV_PREFILL_CADENCE: "6",
                ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS: "0",
                ENV_PREFILL_ZERO_GEN_CADENCE: "0",
                ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN: "bad",
                ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN: "-5",
                ENV_PREFILL_BALANCE_MODE: " MEDIAN ",
                ENV_PREFILL_BALANCE_MIN_TOKENS: "3072",
                ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS: "0",
            },
        )
    assert isinstance(ctrl, AdpPrefillSyncController)
    assert (ctrl._cadence, ctrl._cadence_min_gen_requests) == (6, 0)
    assert (
        ctrl._zero_gen_cadence,
        ctrl._zero_gen_min_total_gen,
        ctrl._zero_gen_max_total_gen,
    ) == (None, 4, 0)
    assert (ctrl._balance_mode, ctrl._balance_min_tokens, ctrl._balance_min_gen_requests) == (
        "median",
        3072,
        0,
    )
    info.assert_called_once_with(
        "Attention-DP prefill sync enabled: cadence=6 (min_gen=0), "
        "balance_mode=median (min_tokens=3072, min_gen=0)"
    )

    with patch("tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.info") as info:
        ctrl_zgc = install_adp_prefill_sync(
            executor,
            environ={
                ENV_PREFILL_CADENCE: "6",
                ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS: "2",
                ENV_PREFILL_ZERO_GEN_CADENCE: "10",
                ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN: "6",
                ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN: "12",
            },
        )
    assert isinstance(ctrl_zgc, AdpPrefillSyncController)
    assert (
        ctrl_zgc._zero_gen_cadence,
        ctrl_zgc._zero_gen_min_total_gen,
        ctrl_zgc._zero_gen_max_total_gen,
    ) == (10, 6, 12)
    info.assert_called_once_with(
        "Attention-DP prefill sync enabled: cadence=6 (min_gen=2), "
        "zero_gen_cadence=10 (min_total_gen=6, max_total_gen=12), "
        "balance_mode=None (min_tokens=2048, min_gen=8)"
    )

    # Verify the default os.environ path when environ is omitted.
    monkeypatch.setenv(ENV_PREFILL_CADENCE, "4")
    monkeypatch.delenv(ENV_PREFILL_BALANCE_MODE, raising=False)
    monkeypatch.delenv(ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS, raising=False)
    monkeypatch.delenv(ENV_PREFILL_ZERO_GEN_CADENCE, raising=False)
    monkeypatch.delenv(ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN, raising=False)
    monkeypatch.delenv(ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN, raising=False)
    ctrl_os = install_adp_prefill_sync(executor)
    assert isinstance(ctrl_os, AdpPrefillSyncController)
    assert (
        ctrl_os._cadence,
        ctrl_os._cadence_min_gen_requests,
        ctrl_os._zero_gen_cadence,
        ctrl_os._balance_mode,
    ) == (
        4,
        16,
        None,
        None,
    )

    for bad_env in (
        {ENV_PREFILL_CADENCE: "1"},
        {ENV_PREFILL_CADENCE: "abc"},
        {ENV_PREFILL_BALANCE_MODE: "max"},
        {ENV_PREFILL_BALANCE_MODE: "mean", ENV_PREFILL_BALANCE_MIN_TOKENS: "0"},
        {ENV_PREFILL_CADENCE: "4", ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS: "-1"},
        {ENV_PREFILL_CADENCE: "6", ENV_PREFILL_ZERO_GEN_CADENCE: "1"},
        {ENV_PREFILL_CADENCE: "6", ENV_PREFILL_ZERO_GEN_CADENCE: "abc"},
        {
            ENV_PREFILL_CADENCE: "6",
            ENV_PREFILL_ZERO_GEN_CADENCE: "4",
            ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN: "-1",
        },
        {
            ENV_PREFILL_CADENCE: "6",
            ENV_PREFILL_ZERO_GEN_CADENCE: "4",
            ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN: "-1",
        },
        {
            ENV_PREFILL_CADENCE: "6",
            ENV_PREFILL_ZERO_GEN_CADENCE: "4",
            ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN: "8",
            ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN: "4",
        },
    ):
        with pytest.raises(ValueError):
            install_adp_prefill_sync(executor, environ=bad_env)

    # Zero-gen cadence requires primary cadence; warn and disable it when primary cadence is off.
    with patch("tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.warning") as warn:
        assert (
            install_adp_prefill_sync(
                executor,
                environ={
                    ENV_PREFILL_ZERO_GEN_CADENCE: "4",
                    ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN: "not-an-int",
                    ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN: "-1",
                },
            )
            is None
        )
    assert warn.called

    with patch("tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.warning") as warn:
        ctrl_bal = install_adp_prefill_sync(
            executor,
            environ={
                ENV_PREFILL_ZERO_GEN_CADENCE: "4",
                ENV_PREFILL_ZERO_GEN_MIN_TOTAL_GEN: "8",
                ENV_PREFILL_ZERO_GEN_MAX_TOTAL_GEN: "2",
                ENV_PREFILL_BALANCE_MODE: "median",
            },
        )
    assert isinstance(ctrl_bal, AdpPrefillSyncController)
    assert ctrl_bal._zero_gen_cadence is None
    assert warn.called

    # Warn when cadence_min_gen is 0 because zero-gen cadence cannot engage.
    with patch("tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.warning") as warn:
        ctrl_zero_floor = install_adp_prefill_sync(
            executor,
            environ={
                ENV_PREFILL_CADENCE: "6",
                ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS: "0",
                ENV_PREFILL_ZERO_GEN_CADENCE: "4",
            },
        )
    assert isinstance(ctrl_zero_floor, AdpPrefillSyncController)
    assert warn.called

    # Unsupported runtime setups disable the controller and log a warning.
    non_chunked, _ = _make_v2_scheduler(chunking_enabled=False)
    non_v2 = SimpleNamespace(chunking_enabled=True, max_num_tokens=8192)
    unbounded_shortest, _ = _make_v2_scheduler(
        scheduler_kwargs={
            "context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST
        }
    )
    unbounded_demote, _ = _make_v2_scheduler(
        scheduler_kwargs={"context_demote_uncached_tokens": 1000, "context_demote_max_iters": 0}
    )
    assert unbounded_shortest.missing_context_wait_bound == (
        "scheduler_config.context_starvation_iterations"
    )
    assert unbounded_demote.missing_context_wait_bound == "TLLM_V2_CTX_DEMOTE_MAX_ITERS"
    unsupported = [
        SimpleNamespace(**{**executor.__dict__, "enable_attention_dp": False}),
        SimpleNamespace(**{**executor.__dict__, "dist": SimpleNamespace(pp_size=2)}),
        SimpleNamespace(**{**executor.__dict__, "kv_cache_transceiver": object()}),
        SimpleNamespace(**{**executor.__dict__, "scheduler": non_chunked}),
        SimpleNamespace(**{**executor.__dict__, "scheduler": non_v2}),
        SimpleNamespace(**{**executor.__dict__, "scheduler": unbounded_shortest}),
        SimpleNamespace(**{**executor.__dict__, "scheduler": unbounded_demote}),
    ]
    for bad_exec in unsupported:
        with patch(
            "tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.warning"
        ) as warn:
            assert install_adp_prefill_sync(bad_exec, environ={ENV_PREFILL_CADENCE: "4"}) is None
        assert warn.called

    # Bounded length-ordered schedulers remain supported.
    for bounded_kwargs in (
        {
            "context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            "context_starvation_iterations": 2,
        },
        {
            "context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            "srpt_aging": True,
        },
        {"context_demote_uncached_tokens": 1000, "context_demote_max_iters": 4},
    ):
        bounded_sched, _ = _make_v2_scheduler(scheduler_kwargs=bounded_kwargs)
        assert bounded_sched.missing_context_wait_bound is None
        bounded_exec = SimpleNamespace(**{**executor.__dict__, "scheduler": bounded_sched})
        assert isinstance(
            install_adp_prefill_sync(bounded_exec, environ={ENV_PREFILL_CADENCE: "4"}),
            AdpPrefillSyncController,
        )


def test_cadence_holds_and_releases_across_ranks():
    world_size = 4
    dist = _BarrierDist(world_size)
    schedulers = [_make_v2_scheduler()[0] for _ in range(world_size)]
    controllers = [
        _make_controller(dist.for_rank(r), schedulers[r], cadence=4, cadence_min_gen=4)
        for r in range(world_size)
    ]

    def _step(rank: int):
        sched = schedulers[rank]
        ctrl = controllers[rank]
        reqs = [_make_v2_gen(100 * rank + i) for i in range(4)]
        if rank == 0:
            reqs.append(_make_v2_ctx(999, 5000))
        ctx_scheduled = []
        for _ in range(5):
            active = ctrl.before_schedule(reqs, set())
            try:
                out = sched.schedule_request(reqs, set())
            finally:
                ctrl.after_schedule()
            assert active is True
            assert sched._adp_prefill_hold is False
            assert len(out.generation_requests) == 4
            ctx_scheduled.append(bool(out.context_requests))
        return ctx_scheduled

    per_rank = _run_ranks(_step, dist, world_size)
    # Steps 1-3 hold context on all ranks; step 4 releases rank 0; step 5 holds again.
    assert per_rank[0] == [False, False, False, True, False]
    assert per_rank[1:] == [[False, False, False, False, False]] * 3
    assert dist.call_counts == [5] * world_size


def test_zero_gen_cadence_holds_releases_and_respects_total_gen_guards():
    world_size = 4
    dist = _BarrierDist(world_size)
    schedulers = [_make_v2_scheduler()[0] for _ in range(world_size)]
    controllers = [
        _make_controller(
            dist.for_rank(r),
            schedulers[r],
            cadence=6,
            cadence_min_gen=1,
            zero_gen_cadence=3,
            zero_gen_min_total_gen=4,
            zero_gen_max_total_gen=0,
        )
        for r in range(world_size)
    ]

    # 1. Rank 0 has zero decodes and total_gen=12 >= 4: ZGC owns hold, release, and pure-decode passes.
    def _run_zgc(rank: int):
        sched = schedulers[rank]
        ctrl = controllers[rank]
        out_steps = []
        for _ in range(3):
            real_n = 0 if rank == 0 else 4
            reqs = [_make_v2_gen(100 * rank + i) for i in range(real_n)]
            reqs.append(_make_v2_ctx(900 + rank, 4096))
            active = ctrl.before_schedule(reqs, set())
            try:
                out = sched.schedule_request(reqs, set())
            finally:
                ctrl.after_schedule()
            assert sched._adp_prefill_hold is False
            out_steps.append((active, len(out.context_requests)))
        pure_decode = [_make_v2_gen(100 * rank + i) for i in range(0 if rank == 0 else 4)]
        active_pure = ctrl.before_schedule(pure_decode, set())
        try:
            assert sched._adp_prefill_hold is False
        finally:
            ctrl.after_schedule()
        out_steps.append((active_pure, 0))
        return out_steps

    assert (
        _run_ranks(_run_zgc, dist, world_size)
        == [[(True, 0), (True, 0), (True, 1), (True, 0)]] * world_size
    )

    # 2. Below zero_gen_min_total_gen (total_gen=3 < 4): ZGC yields to legacy balance.
    dist_low = _BarrierDist(world_size)
    sched_low = [_make_v2_scheduler()[0] for _ in range(world_size)]
    ctrl_low = [
        _make_controller(
            dist_low.for_rank(r),
            sched_low[r],
            cadence=6,
            cadence_min_gen=1,
            zero_gen_cadence=3,
            zero_gen_min_total_gen=4,
            zero_gen_max_total_gen=0,
        )
        for r in range(world_size)
    ]

    def _run_low(rank: int):
        sched = sched_low[rank]
        ctrl = ctrl_low[rank]
        real_n = 0 if rank == 0 else 1
        reqs = [_make_v2_gen(100 * rank + i) for i in range(real_n)]
        reqs.append(_make_v2_ctx(900 + rank, 4096))
        active = ctrl.before_schedule(reqs, set())
        try:
            out = sched.schedule_request(reqs, set())
        finally:
            ctrl.after_schedule()
        return active, len(out.context_requests)

    assert _run_ranks(_run_low, dist_low, world_size) == [(False, 1)] * world_size

    # 3. total_gen == 0 disengages when min_total_gen=4 and engages when min_total_gen=0.
    for min_total_gen, expected in (
        (4, [(False, 1), (False, 1)]),
        (0, [(True, 0), (True, 1)]),
    ):
        dist_zero = _BarrierDist(world_size)
        sched_zero = [_make_v2_scheduler()[0] for _ in range(world_size)]
        ctrl_zero = [
            _make_controller(
                dist_zero.for_rank(r),
                sched_zero[r],
                cadence=6,
                cadence_min_gen=1,
                zero_gen_cadence=2,
                zero_gen_min_total_gen=min_total_gen,
                zero_gen_max_total_gen=0,
            )
            for r in range(world_size)
        ]

        def _run_zero_total(rank: int, _scheds=sched_zero, _ctrls=ctrl_zero):
            sched = _scheds[rank]
            ctrl = _ctrls[rank]
            out_steps = []
            for step_idx in range(2):
                reqs = [_make_v2_ctx(800 + 10 * step_idx + rank, 4096)]
                active = ctrl.before_schedule(reqs, set())
                try:
                    out = sched.schedule_request(reqs, set())
                finally:
                    ctrl.after_schedule()
                out_steps.append((active, len(out.context_requests)))
            return out_steps

        assert _run_ranks(_run_zero_total, dist_zero, world_size) == [expected] * world_size

    # 4. Respect zero_gen_max_total_gen: disengage above 8 and engage at 8.
    dist_max = _BarrierDist(world_size)
    sched_max = [_make_v2_scheduler()[0] for _ in range(world_size)]
    ctrl_max = [
        _make_controller(
            dist_max.for_rank(r),
            sched_max[r],
            cadence=6,
            cadence_min_gen=2,
            zero_gen_cadence=2,
            zero_gen_min_total_gen=4,
            zero_gen_max_total_gen=8,
        )
        for r in range(world_size)
    ]

    def _run_max_guard(rank: int):
        sched = sched_max[rank]
        ctrl = ctrl_max[rank]
        results = []
        # Pass 1: total_gen=12 > 8 -> ZGC disengages and admits context.
        high_n = 0 if rank == 0 else 4
        reqs_high = [_make_v2_gen(100 * rank + i) for i in range(high_n)]
        reqs_high.append(_make_v2_ctx(900 + rank, 4096))
        active = ctrl.before_schedule(reqs_high, set())
        try:
            out = sched.schedule_request(reqs_high, set())
        finally:
            ctrl.after_schedule()
        results.append((active, len(out.context_requests)))

        # Passes 2-3: total_gen=8 <= 8 -> step 2 releases (2 % 2 == 0), step 3 holds (3 % 2 != 0).
        mid_n = 0 if rank == 0 else (2 if rank < 3 else 4)
        for step_idx in range(2):
            reqs_mid = [_make_v2_gen(200 * rank + i) for i in range(mid_n)]
            reqs_mid.append(_make_v2_ctx(950 + 10 * step_idx + rank, 4096))
            active = ctrl.before_schedule(reqs_mid, set())
            try:
                out = sched.schedule_request(reqs_mid, set())
            finally:
                ctrl.after_schedule()
            results.append((active, len(out.context_requests)))
        return results

    assert (
        _run_ranks(_run_max_guard, dist_max, world_size)
        == [[(False, 1), (True, 1), (True, 0)]] * world_size
    )

    # 5. Primary cadence takes precedence over ZGC when min_gen >= cadence_min_gen.
    dist_prec = _BarrierDist(world_size)
    sched_prec = [_make_v2_scheduler()[0] for _ in range(world_size)]
    ctrl_prec = [
        _make_controller(
            dist_prec.for_rank(r),
            sched_prec[r],
            cadence=6,
            cadence_min_gen=2,
            zero_gen_cadence=2,
            zero_gen_min_total_gen=4,
            zero_gen_max_total_gen=0,
        )
        for r in range(world_size)
    ]

    def _run_precedence(rank: int):
        sched = sched_prec[rank]
        ctrl = ctrl_prec[rank]
        out_steps = []
        reqs = [_make_v2_gen(100 * rank + i) for i in range(2)] + [_make_v2_ctx(900 + rank, 4096)]
        for _ in range(2):
            active = ctrl.before_schedule(reqs, set())
            try:
                out = sched.schedule_request(reqs, set())
            finally:
                ctrl.after_schedule()
            out_steps.append((active, len(out.context_requests)))
        return out_steps

    # Step 2 holds under cadence=6 even though 2 % zero_gen_cadence == 0.
    assert (
        _run_ranks(_run_precedence, dist_prec, world_size) == [[(True, 0), (True, 0)]] * world_size
    )

    # 6. Primary -> ZGC -> Primary transition with balance enabled probes consistently on release.
    dist_tr = _BarrierDist(2)
    pairs_tr = [
        _make_v2_scheduler(max_num_tokens=8192, probe_reuse_fn=lambda _req: 4000) for _ in range(2)
    ]
    ctrls_tr = [
        _make_controller(
            dist_tr.for_rank(r),
            pairs_tr[r][0],
            cadence=6,
            cadence_min_gen=16,
            balance_mode="mean",
            balance_min_tokens=1024,
            balance_min_gen=8,
            zero_gen_cadence=2,
            zero_gen_min_total_gen=4,
            zero_gen_max_total_gen=0,
        )
        for r in range(2)
    ]

    def _run_transition(rank: int):
        sched, mgr = pairs_tr[rank]
        ctrl = ctrls_tr[rank]
        # Steps: 1 primary hold [16,16]; 2 ZGC release [16,10] (both probe -> cap 1024);
        # 3 ZGC hold [16,10]; 4 primary hold [16,16]; 5 primary hold [16,16];
        # 6 primary release [16,16] (both probe -> cap 1024).
        gens_per_step = (16, 16 if rank == 0 else 10, 16 if rank == 0 else 10, 16, 16, 16)
        trace = []
        for idx, n_gen in enumerate(gens_per_step):
            reqs = [_make_v2_gen(500 * rank + i) for i in range(n_gen)]
            reqs.append(_make_v2_ctx(700 + 10 * idx + rank, 5000))
            before_probes = mgr.probe_context_reuse.call_count
            active = ctrl.before_schedule(reqs, set())
            try:
                cap = sched._adp_prefill_cap
                out = sched.schedule_request(reqs, set())
            finally:
                ctrl.after_schedule()
            trace.append(
                (
                    active,
                    len(out.context_requests),
                    cap,
                    mgr.probe_context_reuse.call_count - before_probes,
                )
            )
        return trace

    assert (
        _run_ranks(_run_transition, dist_tr, 2)
        == [
            [
                (True, 0, None, 0),
                (True, 1, 1024, 1),
                (True, 0, None, 1),
                (True, 0, None, 1),
                (True, 0, None, 0),
                (True, 1, 1024, 1),
            ]
        ]
        * 2
    )


@pytest.mark.parametrize(
    ("mode", "pending_by_rank", "expected_cap"),
    [
        # Even-length median([6000, 4000, 2000, 1000]) == 3000 -> padded to 3008.
        ("median", [6000, 4000, 2000, 1000], 3008),
        # Mean([16000, 2000, 2000, 2000]) == 5500 -> padded to 5504.
        ("mean", [16000, 2000, 2000, 2000], 5504),
    ],
)
def test_prefill_balance_mode_caps_phase2_without_mutating_max_num_tokens(
    mode, pending_by_rank, expected_cap
):
    world_size = 4
    dist = _BarrierDist(world_size)
    schedulers = [_make_v2_scheduler(max_num_tokens=8192)[0] for _ in range(world_size)]
    controllers = [
        _make_controller(
            dist.for_rank(r),
            schedulers[r],
            balance_mode=mode,
            balance_min_tokens=2048,
            balance_min_gen=4,
        )
        for r in range(world_size)
    ]

    def _step(rank: int):
        sched = schedulers[rank]
        ctrl = controllers[rank]
        reqs = [_make_v2_gen(100 * rank + i) for i in range(8)]
        ctx = _make_v2_ctx(900 + rank, pending_by_rank[rank])
        reqs.append(ctx)
        active = ctrl.before_schedule(reqs, set())
        try:
            assert active is False
            assert sched.max_num_tokens == 8192
            assert sched._adp_prefill_cap == expected_cap
            out = sched.schedule_request(reqs, set())
        finally:
            ctrl.after_schedule()
        assert sched._adp_prefill_cap is None
        assert len(out.generation_requests) == 8
        return ctx.context_chunk_size

    assert _run_ranks(_step, dist, world_size) == [min(p, expected_cap) for p in pending_by_rank]


def test_v2_prefix_reuse_probe_drives_balance_cap():
    reusable_by_id = {2: 48000, 3: 50000}
    sched, _ = _make_v2_scheduler(
        max_num_tokens=8192,
        probe_reuse_fn=lambda req: reusable_by_id.get(req.py_request_id, 0),
    )
    ctrl = _make_controller(
        _BarrierDist(1).for_rank(0),
        sched,
        balance_mode="median",
        balance_min_tokens=1024,
        balance_min_gen=1,
    )

    # Partial prefix reuse (50k prompt, 48k cached) probes to 2000 -> padded to 2016.
    ctrl.before_schedule([_make_v2_gen(1), _make_v2_ctx(2, 50000)], set())
    try:
        assert sched._reuse_probes == {}
        assert sched._adp_prefill_cap == 2016
    finally:
        ctrl.after_schedule()

    # Full prefix reuse probes to 0 uncached -> floored to balance_min_tokens=1024.
    ctrl.before_schedule([_make_v2_gen(1), _make_v2_ctx(3, 50000)], set())
    try:
        assert sched._adp_prefill_cap == 1024
    finally:
        ctrl.after_schedule()


def test_cadence_hold_passes_skip_prefix_reuse_probes():
    world_size = 4
    dist = _BarrierDist(world_size)
    pairs = [
        _make_v2_scheduler(
            max_num_tokens=8192,
            probe_reuse_fn=lambda _req: 3500,
        )
        for _ in range(world_size)
    ]
    controllers = [
        _make_controller(
            dist.for_rank(r),
            pairs[r][0],
            cadence=4,
            cadence_min_gen=16,
            balance_mode="median",
            balance_min_tokens=1024,
            balance_min_gen=8,
        )
        for r in range(world_size)
    ]

    def _step(rank: int):
        sched, mgr = pairs[rank]
        ctrl = controllers[rank]
        high_reqs = [_make_v2_gen(100 * rank + i) for i in range(16)] + [
            _make_v2_ctx(900 + rank, 5000)
        ]
        probe_deltas = []
        release_cap = None
        for step in range(5):
            before = mgr.probe_context_reuse.call_count
            ctrl.before_schedule(high_reqs, set())
            try:
                if step == 3:
                    release_cap = sched._adp_prefill_cap
                sched.schedule_request(high_reqs, set())
            finally:
                ctrl.after_schedule()
            probe_deltas.append(mgr.probe_context_reuse.call_count - before)

        # Rank 0 dipping into [8, 16) probes locally on pass 6; peers resume probing on pass 7.
        mid_gens = 10 if rank == 0 else 16
        mid_reqs = [_make_v2_gen(100 * rank + i) for i in range(mid_gens)] + [
            _make_v2_ctx(950 + rank, 5000)
        ]
        mid_caps = []
        for _ in range(2):
            before = mgr.probe_context_reuse.call_count
            ctrl.before_schedule(mid_reqs, set())
            try:
                mid_caps.append(sched._adp_prefill_cap)
            finally:
                ctrl.after_schedule()
            probe_deltas.append(mgr.probe_context_reuse.call_count - before)
        return probe_deltas, release_cap, mid_caps

    results = _run_ranks(_step, dist, world_size)
    for rank, (probe_deltas, release_cap, mid_caps) in enumerate(results):
        # Hold passes (steps 1, 2, 3, 5) issue zero probes; release step 4 probes and caps to 1504.
        assert probe_deltas[:5] == [0, 0, 0, 1, 0]
        assert release_cap == 1504
        # Step 6 probes on rank 0 (10 < 16) and updates _last_min_gen=10; step 7 probes all ranks.
        assert probe_deltas[5:] == ([1, 1] if rank == 0 else [0, 1])
        assert mid_caps[1] == 1504


def test_phase2_cap_preserves_beam_width_and_bypasses_indivisible_units():
    # 1. Phase 2 cap preserves all beam_width=8 generation requests in Phase 1.
    sched, _ = _make_v2_scheduler(max_num_tokens=8192, chunk_unit_size=32, tokens_per_block=32)
    gen_reqs = [_make_v2_gen(i, beam_width=8) for i in range(16)]
    ctx_req = _make_v2_ctx(100, 64)
    sched.set_adp_prefill_cap(32)
    out = sched.schedule_request([*gen_reqs, ctx_req], set())
    sched.set_adp_prefill_cap(None)
    assert len(out.generation_requests) == 16
    assert ctx_req.context_chunk_size == 32

    # 2. Pre-loop indivisible context (bidirectional multimodal block) bypasses the cap.
    mm_req = _make_v2_ctx(101, 128)
    mask = torch.zeros(128, dtype=torch.int64)
    mask[0:96] = 1
    mm_req.py_multimodal_data = {
        "multimodal_embed_mask_cumsum": mask.cumsum(0, dtype=torch.int64),
        "mm_bidirectional_blocks": True,
    }
    sched.set_adp_prefill_cap(64)
    out_mm = sched.schedule_request([mm_req], set())
    sched.set_adp_prefill_cap(None)
    assert [r.py_request_id for r in out_mm.context_requests] == [101]
    assert mm_req.context_chunk_size == 128

    # 3. Replay rows discovered in prepare_context release the held cap budget cleanly.
    mgr = make_kv_cache_manager(tokens_per_block=32)
    replay_by_id: dict[int, int | None] = {}
    orig_prepare = mgr.prepare_context.side_effect

    def _prepare_with_replay(req):
        ok = orig_prepare(req)
        if ok and req.py_request_id == 102:
            replay_by_id[req.py_request_id] = 128
        return ok

    mgr.prepare_context.side_effect = _prepare_with_replay
    mgr.context_replay_tokens.side_effect = lambda req: replay_by_id.get(req.py_request_id)
    replay_sched = make_scheduler(mgr, max_num_tokens=4096, ctx_chunk_config=(None, 32))
    replay_req = _make_v2_ctx(102, 256)
    replay_sched.set_adp_prefill_cap(64)
    out_replay = replay_sched.schedule_request([replay_req], set())
    replay_sched.set_adp_prefill_cap(None)
    assert [r.py_request_id for r in out_replay.context_requests] == [102]
    assert replay_req.context_chunk_size == 256
    assert mgr.free_resources.call_count == 0

    # 4. Phase 2 cap bounds the combined chunk size across multiple ordinary context requests.
    multi_sched, _ = _make_v2_scheduler(
        max_num_tokens=4096, chunk_unit_size=32, tokens_per_block=32
    )
    multi_gens = [_make_v2_gen(200 + i) for i in range(4)]
    ctx_a = _make_v2_ctx(210, 64)
    ctx_b = _make_v2_ctx(211, 64)
    multi_sched.set_adp_prefill_cap(64)
    out_multi = multi_sched.schedule_request([*multi_gens, ctx_a, ctx_b], set())
    multi_sched.set_adp_prefill_cap(None)
    assert len(out_multi.generation_requests) == 4
    assert sum(r.context_chunk_size for r in out_multi.context_requests) <= 64
    assert len(out_multi.context_requests) == 1

    # 5. With a starvation wait bound, a starved long context gets >= 1 chunk unit under the cap.
    starve_sched, _ = _make_v2_scheduler(
        max_num_tokens=1024,
        chunk_unit_size=64,
        tokens_per_block=64,
        scheduler_kwargs={
            "context_scheduling_policy": ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
            "context_starvation_iterations": 1,
        },
    )
    long_req = _make_v2_ctx(300, 4096)
    starve_sched.set_adp_prefill_cap(320)
    try:
        # Passes 1-2: fresh 300-token prompts leave 20 < 64 tokens under the 320 cap.
        for short_id in (301, 302):
            out_short = starve_sched.schedule_request(
                [long_req, _make_v2_ctx(short_id, 300)], set()
            )
            assert [r.py_request_id for r in out_short.context_requests] == [short_id]
        # Pass 3: long_req exceeds starvation limit and receives at least one chunk unit.
        out_starved = starve_sched.schedule_request([long_req, _make_v2_ctx(303, 300)], set())
    finally:
        starve_sched.set_adp_prefill_cap(None)
    assert 300 in [r.py_request_id for r in out_starved.context_requests]
    assert long_req.context_chunk_size >= 64


def test_v2_scheduler_hold_freezes_context_clocks_and_preserves_stall_accounting():
    mgr = make_kv_cache_manager(
        try_allocate_generation_fn=lambda _req: False,
        can_evict=False,
        has_cache_tier_below_gpu=False,
    )
    sched = make_encoder_scheduler(
        mgr,
        max_num_tokens=4096,
        scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        enable_recompute_pause=False,
        context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
        context_starvation_iterations=2,
    )
    planner = SimpleNamespace(plan=MagicMock(return_value={}))
    sched._prefix_wait_planner = planner
    init_iter = sched._sched_iter
    init_srpt = sched._ctx_srpt_pass

    gen_req = _make_v2_gen(1)
    ctx_req = _make_v2_ctx(2, 512)
    sched.set_adp_prefill_hold(True)

    # Real decode KV stall increments _stalled_schedules while context clocks stay frozen.
    for expected_stalls in (1, 2):
        out = sched.schedule_request([gen_req, ctx_req], set())
        assert out.generation_requests == []
        assert out.context_requests == []
        assert sched._stalled_schedules == expected_stalls
        assert sched._sched_iter == init_iter
        assert sched._ctx_srpt_pass == init_srpt
        assert planner.plan.call_count == 0

    # Plain context-only hold keeps _stalled_schedules unchanged.
    assert sched.schedule_request([ctx_req], set()).context_requests == []
    assert sched._stalled_schedules == 2

    # Encoder admission continues during hold while PrefixWaitPlanner.plan stays skipped.
    enc_req = make_encoder_request(3, encoder_output_len=128)
    out_enc = sched.schedule_request([enc_req, ctx_req], set())
    assert [r.py_request_id for r in out_enc.encoder_requests] == [3]
    assert out_enc.context_requests == []
    assert planner.plan.call_count == 0
    sched.set_adp_prefill_hold(False)


def _make_schedule_executor(dist, sched, controller):
    exec_obj = object.__new__(PyExecutor)
    exec_obj.enable_attention_dp = True
    exec_obj.attention_dp_enable_balance = True
    exec_obj.dist = dist
    exec_obj.scheduler = sched
    exec_obj.adp_prefill_sync = controller
    exec_obj.inflight_req_ids = set()
    exec_obj.active_requests = []
    exec_obj._maybe_record_hang_diagnostic_phase = lambda *a, **kw: None
    exec_obj._cancelled_disagg_model_request_ids = lambda: set()
    exec_obj._held_transfer_failures = lambda: {}
    exec_obj._cap_context_by_total_kv_len = lambda x: x
    exec_obj.ctx_decoder_batcher = SimpleNamespace(
        before_schedule=MagicMock(), after_schedule=MagicMock()
    )
    exec_obj.is_encoder_decoder = False
    exec_obj.enable_batch_waiting = False
    exec_obj._encoder_requests_in_arrival_order = lambda x: x
    exec_obj._fit_encoder_requests_to_encoder_step = lambda x: x
    exec_obj.kv_cache_manager = None
    exec_obj._balance_adp_requests = MagicMock(side_effect=lambda ctx, gen: ctx)
    return exec_obj


def test_py_executor_schedule_works_on_bare_object_new_stub():
    exec_obj = object.__new__(PyExecutor)
    exec_obj.active_requests = []
    exec_obj.inflight_req_ids = set()
    exec_obj.kv_cache_manager = None
    exec_obj.enable_attention_dp = False
    exec_obj.enable_batch_waiting = False
    exec_obj.is_encoder_decoder = False
    exec_obj._maybe_record_hang_diagnostic_phase = lambda *a, **kw: None
    exec_obj._cancelled_disagg_model_request_ids = lambda: set()
    exec_obj._held_transfer_failures = lambda: {}
    exec_obj._cap_context_by_total_kv_len = lambda x: x
    exec_obj._encoder_requests_in_arrival_order = lambda x: x
    exec_obj._fit_encoder_requests_to_encoder_step = lambda x: x
    exec_obj.scheduler = SimpleNamespace(
        schedule_request=lambda reqs, inflight: SchedulerOutput(
            encoder_requests=[],
            context_requests=[],
            generation_requests=[],
            paused_requests=[],
            fitting_disagg_gen_init_requests=[],
            num_fitting_requests=0,
        ),
        take_lost_kv_requests=lambda: [],
    )
    scheduled, fitting_disagg, num_fitting = exec_obj._schedule()
    assert (scheduled.context_requests, fitting_disagg, num_fitting) == ([], [], 0)


def test_py_executor_schedule_handoff_and_error_cleanup():
    dist = _BarrierDist(1)
    sched, _ = _make_v2_scheduler(max_num_tokens=8192)
    ctrl = _make_controller(
        dist.for_rank(0),
        sched,
        cadence=5,
        cadence_min_gen=2,
        balance_mode="median",
        balance_min_tokens=1024,
        balance_min_gen=1,
    )
    exec_obj = _make_schedule_executor(dist.for_rank(0), sched, ctrl)

    # 1. Above cadence_min_gen: cadence holds context and skips legacy _balance_adp_requests.
    exec_obj.active_requests = [_make_v2_gen(1), _make_v2_gen(2), _make_v2_ctx(3, 4096)]
    scheduled, _, _ = exec_obj._schedule()
    assert scheduled.context_requests == []
    assert sched._adp_prefill_hold is False
    assert exec_obj._balance_adp_requests.call_count == 0

    # 2. Below cadence_min_gen (dummy rows do not count): falls back to legacy balance + cap.
    exec_obj.active_requests = [
        _make_v2_gen(1),
        _make_v2_gen(20, dummy=True),
        _make_v2_gen(21, dummy=True),
        _make_v2_ctx(4, 4096),
    ]
    scheduled, _, _ = exec_obj._schedule()
    assert len(scheduled.context_requests) == 1
    assert exec_obj._balance_adp_requests.call_count == 1
    assert sched._adp_prefill_cap is None

    # 3. Low-concurrency pure-decode pass runs legacy _balance_adp_requests so its counter advances.
    exec_obj.active_requests = [_make_v2_gen(1)]
    exec_obj._schedule()
    assert exec_obj._balance_adp_requests.call_count == 2

    # 4. High-concurrency pure-decode pass skips legacy _balance_adp_requests.
    exec_obj.active_requests = [_make_v2_gen(1), _make_v2_gen(2)]
    exec_obj._schedule()
    assert exec_obj._balance_adp_requests.call_count == 2

    # 5. Exceptions inside schedule_request clear both cap (release step 5) and hold (step 6).
    exec_obj.active_requests = [_make_v2_gen(1), _make_v2_gen(2), _make_v2_ctx(5, 5000)]

    def _boom_cap(_reqs, _inflight):
        assert sched._adp_prefill_hold is False
        assert sched._adp_prefill_cap == 5024
        raise RuntimeError("boom-cap")

    sched.schedule_request = _boom_cap
    with pytest.raises(RuntimeError, match="boom-cap"):
        exec_obj._schedule()
    assert sched._adp_prefill_cap is None

    def _boom_hold(_reqs, _inflight):
        assert sched._adp_prefill_hold is True
        raise RuntimeError("boom-hold")

    sched.schedule_request = _boom_hold
    with pytest.raises(RuntimeError, match="boom-hold"):
        exec_obj._schedule()
    assert sched._adp_prefill_hold is False
    assert exec_obj.ctx_decoder_batcher.after_schedule.call_count == 6


def test_py_executor_schedule_zero_gen_cadence_handoff():
    world_size = 2
    dist = _BarrierDist(world_size)
    scheds = [_make_v2_scheduler(max_num_tokens=8192)[0] for _ in range(world_size)]
    ctrls = [
        _make_controller(
            dist.for_rank(r),
            scheds[r],
            cadence=6,
            cadence_min_gen=4,
            zero_gen_cadence=2,
            zero_gen_min_total_gen=4,
            zero_gen_max_total_gen=6,
        )
        for r in range(world_size)
    ]
    execs = [
        _make_schedule_executor(dist.for_rank(r), scheds[r], ctrls[r]) for r in range(world_size)
    ]

    def _run_rank(rank: int):
        exec_obj = execs[rank]
        trace = []
        # Step 1 (gens=[0, 4], total=4 in [4, 6]): ZGC holds context and skips legacy balance.
        exec_obj.active_requests = [
            *(_make_v2_gen(100 * rank + i) for i in range(0 if rank == 0 else 4)),
            _make_v2_ctx(10 + rank, 4096),
        ]
        scheduled, _, _ = exec_obj._schedule()
        trace.append((len(scheduled.context_requests), exec_obj._balance_adp_requests.call_count))

        # Step 2 (gens=[0, 6], total=6 in [4, 6]): ZGC releases context and skips legacy balance.
        exec_obj.active_requests = [
            *(_make_v2_gen(200 * rank + i) for i in range(0 if rank == 0 else 6)),
            _make_v2_ctx(20 + rank, 4096),
        ]
        scheduled, _, _ = exec_obj._schedule()
        trace.append((len(scheduled.context_requests), exec_obj._balance_adp_requests.call_count))

        # Step 3 (gens=[1, 6], total=7 > max_total_gen=6): ZGC yields to legacy balance on all ranks.
        exec_obj.active_requests = [
            *(_make_v2_gen(300 * rank + i) for i in range(1 if rank == 0 else 6)),
            _make_v2_ctx(30 + rank, 4096),
        ]
        scheduled, _, _ = exec_obj._schedule()
        trace.append((len(scheduled.context_requests), exec_obj._balance_adp_requests.call_count))

        # Step 4 (gens=[0, 3], total=3 < min_total_gen=4): ZGC yields to legacy balance on all ranks.
        exec_obj.active_requests = [
            *(_make_v2_gen(400 * rank + i) for i in range(0 if rank == 0 else 3)),
            _make_v2_ctx(40 + rank, 4096),
        ]
        scheduled, _, _ = exec_obj._schedule()
        trace.append((len(scheduled.context_requests), exec_obj._balance_adp_requests.call_count))
        return trace

    assert (
        _run_ranks(_run_rank, dist, world_size) == [[(0, 0), (1, 0), (1, 1), (1, 2)]] * world_size
    )
