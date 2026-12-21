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
    AdpPrefillSyncController,
    install_adp_prefill_sync,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import MultimodalScheduler, SchedulerOutput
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
):
    executor = SimpleNamespace(dist=dist)
    return AdpPrefillSyncController(
        executor,
        sched,
        cadence=cadence,
        cadence_min_gen_requests=cadence_min_gen,
        balance_mode=balance_mode,
        balance_min_tokens=balance_min_tokens,
        balance_min_gen_requests=balance_min_gen,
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


def test_env_var_validation_and_defaults(monkeypatch):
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

    ctrl = install_adp_prefill_sync(
        executor,
        environ={
            ENV_PREFILL_CADENCE: "6",
            ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS: "0",
            ENV_PREFILL_BALANCE_MODE: " MEDIAN ",
            ENV_PREFILL_BALANCE_MIN_TOKENS: "3072",
            ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS: "0",
        },
    )
    assert isinstance(ctrl, AdpPrefillSyncController)
    assert ctrl._cadence == 6
    assert ctrl._cadence_min_gen_requests == 0
    assert ctrl._balance_mode == "median"
    assert ctrl._balance_min_tokens == 3072
    assert ctrl._balance_min_gen_requests == 0

    # Verify default os.environ path when environ=None.
    monkeypatch.setenv(ENV_PREFILL_CADENCE, "4")
    monkeypatch.delenv(ENV_PREFILL_BALANCE_MODE, raising=False)
    monkeypatch.delenv(ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS, raising=False)
    ctrl_os = install_adp_prefill_sync(executor)
    assert isinstance(ctrl_os, AdpPrefillSyncController)
    assert ctrl_os._cadence == 4
    assert ctrl_os._cadence_min_gen_requests == 16
    assert ctrl_os._balance_mode is None

    invalid_envs = [
        {ENV_PREFILL_CADENCE: "1"},
        {ENV_PREFILL_CADENCE: "-2"},
        {ENV_PREFILL_CADENCE: "abc"},
        {ENV_PREFILL_BALANCE_MODE: "max"},
        {ENV_PREFILL_CADENCE: "4", ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS: "-1"},
        {ENV_PREFILL_BALANCE_MODE: "mean", ENV_PREFILL_BALANCE_MIN_TOKENS: "0"},
        {ENV_PREFILL_BALANCE_MODE: "mean", ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS: "-1"},
    ]
    for bad_env in invalid_envs:
        with pytest.raises(ValueError):
            install_adp_prefill_sync(executor, environ=bad_env)


@pytest.mark.parametrize(
    (
        "env",
        "enable_attention_dp",
        "pp_size",
        "has_transceiver",
        "chunking_enabled",
        "use_v2",
        "expect_warn",
    ),
    [
        ({}, True, 1, False, True, True, False),
        ({ENV_PREFILL_CADENCE: "0"}, True, 1, False, True, True, False),
        ({ENV_PREFILL_CADENCE: "4"}, False, 1, False, True, True, True),
        (
            {ENV_PREFILL_CADENCE: "4", ENV_PREFILL_BALANCE_MODE: "median"},
            True,
            2,
            False,
            True,
            True,
            True,
        ),
        ({ENV_PREFILL_CADENCE: "4"}, True, 1, True, True, True, True),
        ({ENV_PREFILL_CADENCE: "4"}, True, 1, False, False, True, True),
        ({ENV_PREFILL_BALANCE_MODE: "median"}, True, 1, False, True, False, True),
    ],
)
def test_install_adp_prefill_sync_guards_unsupported_setups(
    env,
    enable_attention_dp,
    pp_size,
    has_transceiver,
    chunking_enabled,
    use_v2,
    expect_warn,
):
    if use_v2:
        sched, _ = _make_v2_scheduler(chunking_enabled=chunking_enabled)
    else:
        sched = SimpleNamespace(chunking_enabled=True, max_num_tokens=8192)
    executor = SimpleNamespace(
        enable_attention_dp=enable_attention_dp,
        dist=SimpleNamespace(pp_size=pp_size),
        kv_cache_transceiver=object() if has_transceiver else None,
        scheduler=sched,
        max_batch_size=32,
    )
    with patch("tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.warning") as warn:
        controller = install_adp_prefill_sync(executor, environ=env)
    assert controller is None
    assert warn.called is expect_warn


def test_install_adp_prefill_sync_unwraps_multimodal_and_warns_above_max_batch_size():
    inner, _ = _make_v2_scheduler()
    wrapped = MultimodalScheduler(
        inner,
        max_batch_size=8,
        max_num_tokens=8192,
        encoder_cache=MagicMock(),
        get_item_cache_keys=lambda _req: None,
        bytes_per_encoder_embedding=2,
        retain_cache_entries=False,
    )
    executor = SimpleNamespace(
        enable_attention_dp=True,
        dist=SimpleNamespace(pp_size=1),
        kv_cache_transceiver=None,
        scheduler=wrapped,
        max_batch_size=8,
    )
    env = {
        ENV_PREFILL_CADENCE: "4",
        ENV_PREFILL_CADENCE_MIN_GEN_REQUESTS: "16",
        ENV_PREFILL_BALANCE_MODE: "median",
        ENV_PREFILL_BALANCE_MIN_GEN_REQUESTS: "12",
    }
    with patch("tensorrt_llm._torch.pyexecutor.scheduler.adp_prefill_sync.logger.warning") as warn:
        controller = install_adp_prefill_sync(executor, environ=env)
    assert isinstance(controller, AdpPrefillSyncController)
    assert controller.scheduler is inner
    assert warn.call_count == 2


def test_cadence_holds_and_releases_across_ranks_with_real_v2_scheduler():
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
        orig_len = len(reqs)
        ctx_scheduled = []
        for _ in range(5):
            active = ctrl.before_schedule(reqs, set())
            try:
                out = sched.schedule_request(reqs, set())
            finally:
                ctrl.after_schedule()
            assert active is True
            assert len(reqs) == orig_len
            assert sched._adp_prefill_hold is False
            assert len(out.generation_requests) == 4
            ctx_scheduled.append(bool(out.context_requests))
        return ctx_scheduled

    per_rank = _run_ranks(_step, dist, world_size)
    # Steps 1-3 hold context on all ranks; step 4 releases rank 0; step 5 holds again.
    assert per_rank[0] == [False, False, False, True, False]
    assert per_rank[1:] == [[False, False, False, False, False]] * 3
    assert dist.call_counts == [5] * world_size


def test_cadence_bypasses_hold_below_min_gen_and_yields_to_legacy_balance():
    world_size = 4
    dist = _BarrierDist(world_size)
    schedulers = [_make_v2_scheduler()[0] for _ in range(world_size)]
    controllers = [
        _make_controller(dist.for_rank(r), schedulers[r], cadence=6, cadence_min_gen=8)
        for r in range(world_size)
    ]

    def _step(rank: int):
        sched = schedulers[rank]
        ctrl = controllers[rank]
        # Rank 3 has 2 real decodes and 20 dummy rows that must not count.
        real_n = 2 if rank == 3 else 16
        reqs = [_make_v2_gen(100 * rank + i) for i in range(real_n)]
        if rank == 3:
            reqs.extend(_make_v2_gen(500 + i, dummy=True) for i in range(20))
        reqs.append(_make_v2_ctx(900 + rank, 4096))
        active = ctrl.before_schedule(reqs, set())
        try:
            assert sched._adp_prefill_hold is False
            out = sched.schedule_request(reqs, set())
        finally:
            ctrl.after_schedule()
        return active, len(out.context_requests)

    assert _run_ranks(_step, dist, world_size) == [(False, 1)] * world_size


@pytest.mark.parametrize(
    ("mode", "pending_by_rank", "min_tokens", "expected_cap"),
    [
        # Even-length median([6000, 4000, 2000, 1000]) == 3000 -> padded to 3008.
        ("median", [6000, 4000, 2000, 1000], 2048, 3008),
        # Mean([16000, 2000, 2000, 2000]) == 5500 -> padded to 5504.
        ("mean", [16000, 2000, 2000, 2000], 2048, 5504),
    ],
)
def test_prefill_balance_mode_caps_phase2_without_mutating_max_num_tokens(
    mode, pending_by_rank, min_tokens, expected_cap
):
    world_size = 4
    dist = _BarrierDist(world_size)
    schedulers = [_make_v2_scheduler(max_num_tokens=8192)[0] for _ in range(world_size)]
    controllers = [
        _make_controller(
            dist.for_rank(r),
            schedulers[r],
            balance_mode=mode,
            balance_min_tokens=min_tokens,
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

    chunks = _run_ranks(_step, dist, world_size)
    expected_chunks = [min(p, expected_cap) for p in pending_by_rank]
    assert chunks == expected_chunks


def test_v2_prefix_reuse_probe_drives_balance_cap_without_router_estimate():
    reusable_by_id = {2: 48000, 3: 50000}
    sched, _ = _make_v2_scheduler(
        max_num_tokens=8192,
        probe_reuse_fn=lambda req: reusable_by_id.get(req.py_request_id, 0),
    )
    dist = _BarrierDist(1)
    ctrl = _make_controller(
        dist.for_rank(0),
        sched,
        balance_mode="median",
        balance_min_tokens=1024,
        balance_min_gen=1,
    )

    # Default router leaves py_uncached_prefill_tokens unset; 50k prompt with 48k cached -> 2016 cap.
    reqs = [_make_v2_gen(1), _make_v2_ctx(2, 50000)]
    ctrl.before_schedule(reqs, set())
    try:
        assert sched._reuse_probes == {}
        assert sched._adp_prefill_cap == 2016
    finally:
        ctrl.after_schedule()
    assert sched._adp_prefill_cap is None

    # 100% prefix-cached prompt probes to 0 uncached -> floored to balance_min_tokens=1024.
    reqs_cached = [_make_v2_gen(1), _make_v2_ctx(3, 50000)]
    ctrl.before_schedule(reqs_cached, set())
    try:
        assert sched._adp_prefill_cap == 1024
    finally:
        ctrl.after_schedule()


def test_asymmetric_gen_count_probes_all_ranks_when_cadence_falls_through_to_balance():
    world_size = 4
    dist = _BarrierDist(world_size)
    schedulers = [
        _make_v2_scheduler(max_num_tokens=8192, probe_reuse_fn=lambda _req: 48000)[0]
        for _ in range(world_size)
    ]
    controllers = [
        _make_controller(
            dist.for_rank(r),
            schedulers[r],
            cadence=6,
            cadence_min_gen=16,
            balance_mode="median",
            balance_min_tokens=1024,
            balance_min_gen=8,
        )
        for r in range(world_size)
    ]

    def _step(rank: int):
        sched = schedulers[rank]
        ctrl = controllers[rank]
        # Ranks 0-2 meet cadence_min_gen=16, while rank 3 has 10 (falls into balance_mode).
        n_gen = 10 if rank == 3 else 20
        reqs = [_make_v2_gen(100 * rank + i) for i in range(n_gen)]
        reqs.append(_make_v2_ctx(900 + rank, 50000))
        ctrl.before_schedule(reqs, set())
        try:
            return sched._adp_prefill_hold, sched._adp_prefill_cap
        finally:
            ctrl.after_schedule()

    assert _run_ranks(_step, dist, world_size) == [(False, 2016)] * world_size


def test_phase2_cap_preserves_all_beam_width_8_generation_requests():
    sched, _ = _make_v2_scheduler(max_num_tokens=8192, chunk_unit_size=32, tokens_per_block=32)
    gen_reqs = [_make_v2_gen(i, beam_width=8) for i in range(16)]
    ctx_req = _make_v2_ctx(100, 64)

    sched.set_adp_prefill_cap(32)
    out = sched.schedule_request([*gen_reqs, ctx_req], set())
    sched.set_adp_prefill_cap(None)

    assert len(out.generation_requests) == 16
    assert [r.py_request_id for r in out.context_requests] == [100]
    assert ctx_req.context_chunk_size == 32


@pytest.mark.parametrize(
    "unit_kind",
    ["mm_bidirectional", "swa_pregrown", "csa2_destination", "kv_replay", "encoder_init"],
)
def test_phase2_cap_bypasses_indivisible_context_units(unit_kind):
    if unit_kind == "encoder_init":
        mgr = make_kv_cache_manager(tokens_per_block=32)
        sched = make_encoder_scheduler(mgr, max_num_tokens=4096, ctx_chunk_config=(None, 32))
        req = make_encoder_request(10, encoder_output_len=256)
        sched.set_adp_prefill_cap(64)
        out = sched.schedule_request([req], set())
        sched.set_adp_prefill_cap(None)
        assert [r.py_request_id for r in out.encoder_requests] == [10]
        return

    sched, mgr = _make_v2_scheduler(max_num_tokens=4096, chunk_unit_size=32, tokens_per_block=32)
    if unit_kind == "mm_bidirectional":
        req = _make_v2_ctx(10, 128)
        mask = torch.zeros(128, dtype=torch.int64)
        mask[0:96] = 1
        req.py_multimodal_data = {
            "multimodal_embed_mask_cumsum": mask.cumsum(0, dtype=torch.int64),
            "mm_bidirectional_blocks": True,
        }
        expected_chunk = 128
    elif unit_kind == "swa_pregrown":
        mgr.enable_swa_scratch_reuse = True
        sched = make_scheduler(mgr, max_num_tokens=4096, ctx_chunk_config=(None, 32))
        req = _make_v2_ctx(10, 1024)
        mgr.kv_cache_map[10].capacity = 512
        expected_chunk = 512
    elif unit_kind == "csa2_destination":
        req = _make_v2_ctx(10, 256)
        req.py_csa2_remote_tail_mode = "destination"
        expected_chunk = 256
    else:
        req = _make_v2_ctx(10, 256)
        mgr.context_replay_tokens.side_effect = None
        mgr.context_replay_tokens.return_value = 128
        expected_chunk = 256

    sched.set_adp_prefill_cap(64)
    out = sched.schedule_request([req], set())
    sched.set_adp_prefill_cap(None)

    assert [r.py_request_id for r in out.context_requests] == [10]
    assert req.context_chunk_size == expected_chunk


@pytest.mark.parametrize("starved", [False, True])
def test_phase2_cap_releases_held_budget_for_post_prepare_replay(starved):
    mgr = make_kv_cache_manager(tokens_per_block=32)
    replay_by_id: dict[int, int | None] = {}
    orig_prepare = mgr.prepare_context.side_effect

    def _prepare_with_replay(req):
        ok = orig_prepare(req)
        if ok and req.py_request_id == 10:
            replay_by_id[req.py_request_id] = 128
        return ok

    mgr.prepare_context.side_effect = _prepare_with_replay
    mgr.context_replay_tokens.side_effect = lambda req: replay_by_id.get(req.py_request_id)
    sched = make_scheduler(
        mgr,
        max_num_tokens=4096,
        ctx_chunk_config=(None, 32),
        context_scheduling_policy=(
            ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST
            if starved
            else ContextSchedulingPolicy.FCFS
        ),
        context_starvation_iterations=1 if starved else None,
    )
    req = _make_v2_ctx(10, 256)
    reqs = [req]
    if starved:
        req.py_ctx_sched_since_iter = 0
        sched._sched_iter = 5
        other = _make_v2_ctx(11, 32)
        other.py_ctx_sched_since_iter = 5
        reqs = [other, req]

    sched.set_adp_prefill_cap(64)
    out = sched.schedule_request(reqs, set())
    sched.set_adp_prefill_cap(None)

    assert 10 in [r.py_request_id for r in out.context_requests]
    assert req.context_chunk_size == 256
    assert mgr.free_resources.call_count == 0
    assert sched._adp_cap_held_tokens == 0


def test_v2_scheduler_hold_excludes_held_wall_clock_time_from_srpt_aging():
    mgr = make_kv_cache_manager(tokens_per_block=32)
    sched = make_scheduler(
        mgr,
        max_num_tokens=4096,
        ctx_chunk_config=(None, 32),
        context_scheduling_policy=ContextSchedulingPolicy.SHORTEST_UNCACHED_FIRST,
    )
    sched._ctx_srpt_max_wait_passes = 600
    sched._ctx_srpt_max_wait_s = 120.0
    now = [0.0]
    gen_req = _make_v2_gen(1)
    ctx_req = _make_v2_ctx(2, 512)

    with patch(
        "tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2.time.monotonic",
        side_effect=lambda: now[0],
    ):
        # First pass records arrival at t=0; second pass at t=119 stays below 120s.
        sched.schedule_request([gen_req, ctx_req], set())
        assert sched._is_ctx_srpt_aged(ctx_req) is False

        now[0] = 119.0
        sched.schedule_request([gen_req, ctx_req], set())
        assert sched._is_ctx_srpt_aged(ctx_req) is False

        # Hold across t=119.5..122.0; elapsed age must not include the 2.5s hold.
        sched.set_adp_prefill_hold(True)
        now[0] = 119.5
        sched.schedule_request([gen_req, ctx_req], set())
        now[0] = 121.0
        sched.schedule_request([gen_req, ctx_req], set())
        assert sched._is_ctx_srpt_aged(ctx_req) is False

        # Release at t=122.0 leaves effective age at 119.5s (< 120.0s).
        sched.set_adp_prefill_hold(False)
        now[0] = 122.0
        sched.schedule_request([gen_req, ctx_req], set())
        assert sched._is_ctx_srpt_aged(ctx_req) is False

        # Ordinary non-held aging resumes and ages the request at t=122.5 (120.0s elapsed).
        now[0] = 122.5
        sched.schedule_request([gen_req, ctx_req], set())
        assert sched._is_ctx_srpt_aged(ctx_req) is True


def test_v2_scheduler_hold_defers_terminal_deadlock_until_release_tests_phase2():
    mgr = make_kv_cache_manager(
        try_allocate_generation_fn=lambda _req: False,
        can_evict=False,
        has_cache_tier_below_gpu=False,
    )
    sched = make_scheduler(
        mgr,
        max_num_tokens=4096,
        scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        enable_recompute_pause=False,
    )
    gen_req = _make_v2_gen(1)
    ctx_req = _make_v2_ctx(2, 512)
    threshold = sched._DEADLOCK_STALL_ITERS

    # Hold passes with pending context must not fire terminal failure before Phase 2 runs.
    sched._stalled_schedules = threshold - 1
    sched.set_adp_prefill_hold(True)
    for _ in range(5):
        out = sched.schedule_request([gen_req, ctx_req], set())
        assert out.failed_requests == []
        assert sched._stalled_schedules == threshold - 1

    # Release pass that can admit context clears the stall without failing any request.
    sched.set_adp_prefill_hold(False)
    out_admitted = sched.schedule_request([gen_req, ctx_req], set())
    assert [r.py_request_id for r in out_admitted.context_requests] == [2]
    assert out_admitted.failed_requests == []
    assert sched._stalled_schedules == 0

    # Release pass where Phase 2 also cannot admit triggers terminal failure immediately.
    mgr.prepare_context.side_effect = lambda _req: False
    sched._stalled_schedules = threshold - 1
    out_deadlock = sched.schedule_request([gen_req, ctx_req], set())
    assert len(out_deadlock.failed_requests) == 1
    assert sched._stalled_schedules == 0

    # With no held context waiting, a decode-only deadlock still fails during hold.
    sched._stalled_schedules = threshold - 1
    sched.set_adp_prefill_hold(True)
    out_gen_only = sched.schedule_request([gen_req], set())
    sched.set_adp_prefill_hold(False)
    assert [r.py_request_id for r in out_gen_only.failed_requests] == [1]


def test_v2_scheduler_hold_freezes_clocks_preserves_deadlock_and_runs_encoder():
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
    sched._prev_first_chunk_contributors = {42: 99}
    sched._ctx_demote_uncached_tokens = 1000
    sched._ctx_demote_skips = {2: 5, 999: 3}
    sched._ctx_srpt_max_wait_passes = 3
    init_iter = sched._sched_iter
    init_srpt = sched._ctx_srpt_pass

    gen_req = _make_v2_gen(1)
    ctx_req = _make_v2_ctx(2, 512)
    sched.set_adp_prefill_hold(True)

    # Real decode KV stall increments _stalled_schedules while all context clocks stay frozen.
    for expected_stalls in (1, 2, 3):
        out = sched.schedule_request([gen_req, ctx_req], set())
        assert out.generation_requests == []
        assert out.context_requests == []
        assert sched._stalled_schedules == expected_stalls
        assert sched._sched_iter == init_iter
        assert sched._ctx_srpt_pass == init_srpt
        assert planner.plan.call_count == 0
        assert sched._prev_first_chunk_contributors == {42: 99}
        assert sched._ctx_demote_skips == {2: 5}

    # With only held context waiting, plain hold keeps _stalled_schedules unchanged.
    out_ctx_only = sched.schedule_request([ctx_req], set())
    assert out_ctx_only.context_requests == []
    assert sched._stalled_schedules == 3

    # Encoder admission still runs during hold while PrefixWaitPlanner.plan stays skipped.
    enc_req = make_encoder_request(3, encoder_output_len=128)
    out_enc = sched.schedule_request([enc_req, ctx_req], set())
    assert [r.py_request_id for r in out_enc.encoder_requests] == [3]
    assert out_enc.context_requests == []
    assert planner.plan.call_count == 0
    sched.set_adp_prefill_hold(False)


@pytest.mark.parametrize("recovery_kind", ["connector_load", "pending_preemption"])
def test_v2_scheduler_hold_resets_stall_count_on_pending_release(recovery_kind):
    mgr = make_kv_cache_manager(
        try_allocate_generation_fn=lambda _req: False,
        can_evict=False,
        has_cache_tier_below_gpu=False,
    )
    sched = make_scheduler(
        mgr,
        max_num_tokens=4096,
        scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT,
        enable_recompute_pause=False,
    )
    gen_req = _make_v2_gen(1)
    ctx_req = _make_v2_ctx(2, 512)
    threshold = sched._DEADLOCK_STALL_ITERS

    # Plain hold one stall below threshold keeps the stall count intact.
    sched._stalled_schedules = threshold - 1
    sched.set_adp_prefill_hold(True)
    sched.schedule_request([ctx_req], set())
    assert sched._stalled_schedules == threshold - 1

    # Pending connector load or preemption during hold clears the stall count.
    if recovery_kind == "connector_load":
        mgr.kv_connector_manager = SimpleNamespace(has_pending_load=lambda req: req is ctx_req)
    else:
        mgr.has_pending_preemption.return_value = True
    sched.schedule_request([ctx_req], set())
    assert sched._stalled_schedules == 0

    # Clear pending state and verify the next decode stall starts fresh at 1 without failing.
    mgr.kv_connector_manager = None
    mgr.has_pending_preemption.return_value = False
    sched.set_adp_prefill_hold(False)
    out = sched.schedule_request([gen_req], set())
    assert sched._stalled_schedules == 1
    assert out.failed_requests == []


def test_v2_scheduler_hold_keeps_decode_running_with_csa2_source_context():
    sched, _ = _make_v2_scheduler(max_num_tokens=4096)
    gen_req = _make_v2_gen(1)
    ctx_req = _make_v2_ctx(2, 512)
    ctx_req.py_csa2_remote_tail_mode = "source"

    sched.set_adp_prefill_hold(True)
    out = sched.schedule_request([gen_req, ctx_req], set())
    sched.set_adp_prefill_hold(False)

    assert [r.py_request_id for r in out.generation_requests] == [1]
    assert out.context_requests == []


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
    assert scheduled.context_requests == []
    assert fitting_disagg == []
    assert num_fitting == 0


def test_py_executor_schedule_cadence_and_legacy_balance_handoff():
    dist = _BarrierDist(1)
    sched, _ = _make_v2_scheduler(max_num_tokens=8192)
    ctrl = _make_controller(dist.for_rank(0), sched, cadence=4, cadence_min_gen=2)
    exec_obj = _make_schedule_executor(dist.for_rank(0), sched, ctrl)

    # 1. Above cadence_min_gen with pending context: cadence holds and skips legacy balance.
    exec_obj.active_requests = [_make_v2_gen(1), _make_v2_gen(2), _make_v2_ctx(3, 4096)]
    scheduled, _, _ = exec_obj._schedule()
    assert scheduled.context_requests == []
    assert len(scheduled.generation_requests) == 2
    assert sched._adp_prefill_hold is False
    assert exec_obj._balance_adp_requests.call_count == 0
    assert dist.call_counts == [1]

    # 2. Below cadence_min_gen with pending context: falls back to legacy _balance_adp_requests.
    exec_obj.active_requests = [_make_v2_gen(1), _make_v2_ctx(4, 4096)]
    scheduled, _, _ = exec_obj._schedule()
    assert len(scheduled.context_requests) == 1
    assert exec_obj._balance_adp_requests.call_count == 1
    assert dist.call_counts == [2]

    # 3. Pure-decode pass: cadence skips legacy balance so only one all-gather runs.
    exec_obj.active_requests = [_make_v2_gen(1)]
    scheduled, _, _ = exec_obj._schedule()
    assert scheduled.context_requests == []
    assert len(scheduled.generation_requests) == 1
    assert exec_obj._balance_adp_requests.call_count == 1
    assert dist.call_counts == [3]


@pytest.mark.parametrize(
    ("cadence", "balance_mode"),
    [
        (4, None),
        (None, "median"),
    ],
)
def test_py_executor_schedule_clears_hold_and_cap_on_error(cadence, balance_mode):
    dist = _BarrierDist(1)
    sched, _ = _make_v2_scheduler(max_num_tokens=8192)
    ctrl = _make_controller(
        dist.for_rank(0),
        sched,
        cadence=cadence,
        cadence_min_gen=1,
        balance_mode=balance_mode,
        balance_min_tokens=1024,
        balance_min_gen=1,
    )
    exec_obj = _make_schedule_executor(dist.for_rank(0), sched, ctrl)
    exec_obj.active_requests = [_make_v2_gen(1), _make_v2_ctx(2, 5000)]

    def _boom(_reqs, _inflight):
        if cadence is not None:
            assert sched._adp_prefill_hold is True
        if balance_mode is not None:
            assert sched._adp_prefill_cap == 5024
        raise RuntimeError("boom")

    sched.schedule_request = _boom
    with pytest.raises(RuntimeError, match="boom"):
        exec_obj._schedule()
    assert sched._adp_prefill_hold is False
    assert sched._adp_prefill_cap is None
    assert exec_obj.ctx_decoder_batcher.after_schedule.call_count == 1
