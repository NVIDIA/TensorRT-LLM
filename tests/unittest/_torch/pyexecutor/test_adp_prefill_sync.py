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
"""CPU-only unit tests for attention-DP prefill cadence and dynamic chunk budgeting."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.llmapi.llm_args import AttentionDpConfig

pytestmark = pytest.mark.cpu_only


class _BarrierDist:
    """Thread-synchronized mock of ``Distributed.tp_allgather_int64``."""

    def __init__(self, world_size: int, *, pp_size: int = 1):
        self.world_size = world_size
        self.pp_size = pp_size
        self._barrier = threading.Barrier(world_size)
        self._slots = [None] * world_size
        self.call_counts = [0] * world_size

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


class _FakeV2Scheduler:
    """Minimal scheduler exposing ``set_adp_prefill_hold`` and chunking config."""

    def __init__(
        self,
        *,
        max_num_tokens: int = 8192,
        chunking_enabled: bool = True,
        chunk_unit_size: int = 32,
        supports_hold: bool = True,
    ):
        self.max_num_tokens = max_num_tokens
        self.chunking_enabled = chunking_enabled
        self.chunk_unit_size = chunk_unit_size
        self.tokens_per_block = 32
        self.adp_prefill_hold = False
        self.hold_history: list[bool] = []
        if supports_hold:
            self.set_adp_prefill_hold = self._set_adp_prefill_hold

    def _set_adp_prefill_hold(self, hold: bool) -> None:
        self.adp_prefill_hold = bool(hold)
        self.hold_history.append(self.adp_prefill_hold)


def _ctx_req(req_id: int, remaining: int, *, uncached: int | None = None, reusable: int = 0):
    return SimpleNamespace(
        py_request_id=req_id,
        state=LlmRequestState.CONTEXT_INIT,
        context_remaining_length=remaining,
        is_first_context_chunk=True,
        py_uncached_prefill_tokens=uncached,
        estimated_reusable_tokens=reusable,
        context_current_position=0,
        is_attention_dp_dummy=False,
    )


def _gen_req(req_id: int, *, dummy: bool = False):
    return SimpleNamespace(
        py_request_id=req_id,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        is_attention_dp_dummy=dummy,
    )


def _make_executor(
    dist,
    *,
    cadence=None,
    cadence_min_gen=16,
    balance_mode=None,
    balance_min_tokens=2048,
    balance_min_gen=8,
    max_num_tokens=8192,
    chunking_enabled=True,
    chunk_unit_size=32,
    supports_hold=True,
    enable_attention_dp=True,
    enable_balance=True,
    max_total_draft_tokens=3,
):
    exec_obj = object.__new__(PyExecutor)
    exec_obj.enable_attention_dp = enable_attention_dp
    exec_obj.attention_dp_enable_balance = enable_balance
    exec_obj.attention_dp_prefill_cadence = cadence
    exec_obj.attention_dp_prefill_cadence_min_gen_requests = cadence_min_gen
    exec_obj.attention_dp_prefill_balance_mode = balance_mode
    exec_obj.attention_dp_prefill_balance_min_tokens = balance_min_tokens
    exec_obj.attention_dp_prefill_balance_min_gen_requests = balance_min_gen
    exec_obj.adp_prefill_cadence_step = 0
    exec_obj.max_total_draft_tokens = max_total_draft_tokens
    exec_obj.inflight_req_ids = set()
    exec_obj.dist = dist
    inner = _FakeV2Scheduler(
        max_num_tokens=max_num_tokens,
        chunking_enabled=chunking_enabled,
        chunk_unit_size=chunk_unit_size,
        supports_hold=supports_hold,
    )
    exec_obj.scheduler = SimpleNamespace(scheduler=inner)
    return exec_obj, inner


def _run_ranks(fn, world_size: int = 4):
    results = [None] * world_size
    errors = []

    def _worker(rank: int):
        try:
            results[rank] = fn(rank)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive(), "rank worker timed out"
    if errors:
        raise errors[0]
    return results


def test_attention_dp_config_defaults_and_validation():
    cfg = AttentionDpConfig()
    assert cfg.prefill_cadence is None
    assert cfg.prefill_cadence_min_gen_requests == 16
    assert cfg.prefill_balance_mode is None
    assert cfg.prefill_balance_min_tokens == 2048
    assert cfg.prefill_balance_min_gen_requests == 8

    valid = AttentionDpConfig(
        enable_balance=True,
        prefill_cadence=6,
        prefill_cadence_min_gen_requests=8,
        prefill_balance_mode="median",
        prefill_balance_min_tokens=3072,
        prefill_balance_min_gen_requests=8,
    )
    assert valid.prefill_cadence == 6
    assert valid.prefill_balance_mode == "median"

    with pytest.raises(ValidationError):
        AttentionDpConfig(enable_balance=True, prefill_cadence=1)
    with pytest.raises(ValidationError):
        AttentionDpConfig(enable_balance=True, prefill_cadence=0)
    with pytest.raises(ValidationError):
        AttentionDpConfig(enable_balance=True, prefill_balance_mode="max")


def test_default_off_issues_no_collective_and_preserves_inputs():
    dist = _BarrierDist(1)
    exec_obj, inner = _make_executor(dist.for_rank(0))
    reqs = [_ctx_req(1, 4096), _gen_req(2)]
    active, held, saved_mnt, out_sched = exec_obj._apply_adp_prefill_sync(reqs)
    assert (active, held, saved_mnt, out_sched) == (False, False, None, None)
    assert inner.max_num_tokens == 8192
    assert inner.adp_prefill_hold is False
    assert dist.call_counts == [0]


def test_pp_gt_1_disables_prefill_sync_and_falls_back_cleanly():
    dist = _BarrierDist(1, pp_size=2)
    exec_obj, inner = _make_executor(
        dist.for_rank(0),
        cadence=4,
        balance_mode="median",
    )
    reqs = [_ctx_req(1, 4096), _gen_req(2)]
    active, held, saved_mnt, out_sched = exec_obj._apply_adp_prefill_sync(reqs)
    assert (active, held, saved_mnt, out_sched) == (False, False, None, None)
    assert inner.max_num_tokens == 8192
    assert inner.adp_prefill_hold is False
    assert dist.call_counts == [0]


@pytest.mark.parametrize(
    ("chunking_enabled", "supports_hold"),
    [
        # Non-chunked prefill: returns active=False so legacy _balance_adp_requests stays active.
        (False, True),
        # Non-V2 scheduler without set_adp_prefill_hold: returns active=False so legacy stays active.
        (True, False),
    ],
)
def test_unsupported_scheduler_returns_inactive_so_legacy_balance_runs(
    chunking_enabled, supports_hold
):
    dist = _BarrierDist(1)
    exec_obj, inner = _make_executor(
        dist.for_rank(0),
        cadence=4,
        chunking_enabled=chunking_enabled,
        supports_hold=supports_hold,
    )
    reqs = [_ctx_req(1, 4096), *[_gen_req(10 + i) for i in range(16)]]
    active, held, saved_mnt, out_sched = exec_obj._apply_adp_prefill_sync(reqs)
    assert (active, held, saved_mnt, out_sched) == (False, False, None, None)
    assert inner.max_num_tokens == 8192
    assert dist.call_counts == [0]


def test_hard_sync_cadence_holds_and_releases_via_scheduler_switch_without_filtering():
    world_size = 4
    dist = _BarrierDist(world_size)
    pairs = [
        _make_executor(
            dist.for_rank(r),
            cadence=4,
            cadence_min_gen=4,
        )
        for r in range(world_size)
    ]

    def _step(rank: int):
        exec_obj, inner = pairs[rank]
        reqs = [_gen_req(100 * rank + i) for i in range(4)]
        if rank == 0:
            reqs.append(_ctx_req(999, 5000))
        orig_len = len(reqs)
        held_steps = []
        for _ in range(5):
            active, held, saved_mnt, sched = exec_obj._apply_adp_prefill_sync(reqs)
            assert active is True
            assert saved_mnt is None
            # Request list must stay intact for scheduler preemption & starvation accounting.
            assert len(reqs) == orig_len
            assert inner.adp_prefill_hold is held
            held_steps.append(held)
            if held:
                sched.set_adp_prefill_hold(False)
            assert inner.adp_prefill_hold is False
        return held_steps

    per_rank = _run_ranks(_step, world_size)
    # Steps 1, 2, 3 hold context across ALL 4 ranks; step 4 releases; step 5 holds again.
    assert per_rank == [[True, True, True, False, True]] * world_size
    assert dist.call_counts == [5] * world_size


def test_cadence_bypasses_hold_below_min_gen():
    world_size = 4
    dist = _BarrierDist(world_size)
    pairs = [
        _make_executor(dist.for_rank(r), cadence=6, cadence_min_gen=8) for r in range(world_size)
    ]

    def _step(rank: int):
        exec_obj, inner = pairs[rank]
        # Rank 3 has only 2 real gen requests (plus 20 dummy rows that must not count).
        real_n = 2 if rank == 3 else 16
        reqs = [_gen_req(100 * rank + i) for i in range(real_n)]
        if rank == 3:
            reqs.extend(_gen_req(500 + i, dummy=True) for i in range(20))
        reqs.append(_ctx_req(900 + rank, 4096))
        active, held, _, _ = exec_obj._apply_adp_prefill_sync(reqs)
        assert active is True
        assert inner.adp_prefill_hold is False
        return held

    assert _run_ranks(_step, world_size) == [False, False, False, False]


@pytest.mark.parametrize(
    ("mode", "pending_by_rank", "min_tokens", "expected_cap"),
    [
        # Skewed cold prompt on rank 0: median([16384, 512, 512, 512]) == 512 -> floored to 2048.
        ("median", [16384, 512, 512, 512], 2048, 2048),
        # Even-length median([6000, 4000, 2000, 1000]) == 3000 -> rounded up to multiple of 32 -> 3008.
        ("median", [6000, 4000, 2000, 1000], 2048, 3008),
        # Mean([16000, 2000, 2000, 2000]) == 5500 -> rounded up to multiple of 32 -> 5504.
        ("mean", [16000, 2000, 2000, 2000], 2048, 5504),
    ],
)
def test_prefill_balance_mode_caps_and_restores_max_num_tokens(
    mode, pending_by_rank, min_tokens, expected_cap
):
    world_size = 4
    dist = _BarrierDist(world_size)
    pairs = [
        _make_executor(
            dist.for_rank(r),
            balance_mode=mode,
            balance_min_tokens=min_tokens,
            balance_min_gen=4,
            max_num_tokens=8192,
            max_total_draft_tokens=3,
        )
        for r in range(world_size)
    ]

    def _step(rank: int):
        exec_obj, inner = pairs[rank]
        # 8 real gen reqs * (1 + 3 draft) = 32 gen tokens.
        reqs = [_gen_req(100 * rank + i) for i in range(8)]
        reqs.append(_ctx_req(900 + rank, pending_by_rank[rank]))
        active, held, saved_mnt, sched = exec_obj._apply_adp_prefill_sync(reqs)
        assert active is False
        assert held is False
        observed = inner.max_num_tokens
        if saved_mnt is not None:
            sched.max_num_tokens = saved_mnt
        return observed, inner.max_num_tokens

    results = _run_ranks(_step, world_size)
    expected_mnt = 32 + expected_cap
    for observed, restored in results:
        assert observed == expected_mnt
        assert restored == 8192


def test_uncached_prefill_estimate_prefers_explicit_or_reusable_tokens():
    dist = _BarrierDist(1)
    exec_obj, inner = _make_executor(
        dist.for_rank(0),
        balance_mode="median",
        balance_min_tokens=1024,
        balance_min_gen=1,
        max_num_tokens=8192,
        max_total_draft_tokens=0,
    )
    # 50k context with 48k reusable -> pending uncached == 2000 -> rounded to 2016 + 1 gen == 2017.
    reqs = [_gen_req(1), _ctx_req(2, remaining=50000, reusable=48000)]
    _, _, saved_mnt, sched = exec_obj._apply_adp_prefill_sync(reqs)
    assert saved_mnt == 8192
    assert inner.max_num_tokens == 1 + 2016
    sched.max_num_tokens = saved_mnt
    assert inner.max_num_tokens == 8192


def test_scheduler_v2_set_adp_prefill_hold_flag():
    sched = object.__new__(KVCacheV2Scheduler)
    assert sched._adp_prefill_hold is False
    sched.set_adp_prefill_hold(True)
    assert sched._adp_prefill_hold is True
    sched.set_adp_prefill_hold(False)
    assert sched._adp_prefill_hold is False
