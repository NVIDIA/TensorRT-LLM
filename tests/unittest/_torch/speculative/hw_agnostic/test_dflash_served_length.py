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
"""The DFlash drafter's served length follows the real KV cache manager.

KV cache estimation runs the warm-up forwards on a probe manager and then builds
the real one. The first forward sizes the drafter's ctx buffers and reads
``_max_ctx`` (the ctx_len ceiling) from the manager's ``max_seq_len``; the probe
can clamp it far below the served length (e.g. one pool group, an
88 GiB DEP4 generation quota -> 744,122 of 1,048,596). A disaggregated install of
a longer request (950,725 tokens) then clamped ctx_len below the slot's window
base and the arena column went negative (a device-side index assert).

The windowed dense arena allocates the same columns whatever ``_max_ctx`` is, so
it takes the real manager's length; every other arena keeps the length it was
allocated for. These tests drive ``_lazy_init_ctx_buffers`` on an already sized
worker, which returns before any allocation, so they run without a device.
"""

from unittest.mock import MagicMock, patch

import pytest

from tensorrt_llm._torch.speculative import dflash
from tensorrt_llm._torch.speculative.dflash import DFlashWorker, dflash_position_ceiling

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _follow_on(monkeypatch):
    """The follow is opt-in (TRTLLM_DFLASH_SERVED_LENGTH_FOLLOW=1, or TRTLLM_DFLASH_DISAGG_STATE=1 with it
    unset). ``test_unset_switches_keep_the_baseline_length`` pins the unset behaviour."""
    monkeypatch.setenv("TRTLLM_DFLASH_SERVED_LENGTH_FOLLOW", "1")


PROBE = 744122  # an estimation probe's clamp
ENGINE = 1048596  # the engine's max_seq_len (1048576 + the spec-dec slack)
POSITIONS = 1048576  # the drafter's max_position_embeddings
BLOCK = 8
WINDOW = 2048
DEEPEST = 950725  # the prompt that hit the stale ceiling


class _Stop(Exception):
    """Raised in place of the first allocation."""


def _sized(*, max_ctx=PROBE, keep=WINDOW, paged=False, cols=2064, probe=None):
    """A worker whose ctx buffers were sized on ``probe`` with ``_max_ctx``."""
    worker = object.__new__(DFlashWorker)
    worker._validate_draft_attention_backend = MagicMock()
    worker.spec_config = MagicMock(max_draft_len=7, tokens_per_gen_step=8)
    worker._ctx_buf_inited = True
    worker._ctx_kv_manager = None
    worker._ctx_served_manager = probe if probe is not None else MagicMock(max_seq_len=PROBE)
    worker._max_ctx = max_ctx
    worker._ctx_keep = keep
    worker._ctx_paged = paged
    worker._ctx_k_buf = object()
    worker._compute_block_size = BLOCK
    worker._ctx_cols = cols
    return worker


def _drafter(ceiling):
    draft_model = MagicMock()
    draft_model.config = MagicMock(max_position_embeddings=POSITIONS)
    draft_model._runtime_position_ceiling = ceiling
    return draft_model


def _metadata(manager):
    metadata = MagicMock(spec=["kv_cache_manager"])
    metadata.kv_cache_manager = manager
    return metadata


def _forward(worker, draft_model, manager, logs):
    with (
        patch.object(dflash.logger, "info", lambda msg, *a, **k: logs.append(("info", str(msg)))),
        patch.object(
            dflash.logger, "warning", lambda msg, *a, **k: logs.append(("warning", str(msg)))
        ),
    ):
        worker._lazy_init_ctx_buffers(
            draft_model, MagicMock(max_num_requests=32), _metadata(manager)
        )


def test_windowed_arena_takes_the_real_managers_length():
    """The probe's 744,122 is replaced by the served 1,048,576 before any request."""
    worker = _sized()
    old_ceiling = dflash_position_ceiling(PROBE, BLOCK, 7)
    draft_model = _drafter(old_ceiling)
    real = MagicMock(max_seq_len=ENGINE)
    logs = []
    _forward(worker, draft_model, real, logs)
    assert worker._max_ctx == POSITIONS
    assert worker._ctx_served_manager is real
    assert (
        draft_model._runtime_position_ceiling
        == dflash_position_ceiling(POSITIONS, BLOCK, 7)
        > old_ceiling
    )
    assert [kind for kind, _ in logs] == ["info"]
    assert f"logical max_ctx {PROBE} -> {POSITIONS}" in logs[0][1]
    assert DEEPEST <= worker._max_ctx  # the 950,725-token prompt is now within the ceiling
    # Later forwards on the same manager: nothing to do, nothing logged.
    _forward(worker, draft_model, real, logs)
    assert worker._max_ctx == POSITIONS and len(logs) == 1


def test_a_smaller_real_manager_lowers_max_ctx_and_keeps_the_published_ceiling():
    """new < old (main's review): the arena bound (_max_ctx) follows the real manager down; the published position
    ceiling keeps the larger value, a table bound only (see the next test), so nothing positional shrinks under a
    table a drafter may already have built."""
    smaller = 600000
    worker = _sized(max_ctx=POSITIONS, probe=MagicMock(max_seq_len=ENGINE))
    old_ceiling = dflash_position_ceiling(POSITIONS, BLOCK, 7)
    draft_model = _drafter(old_ceiling)
    logs = []
    _forward(worker, draft_model, MagicMock(max_seq_len=smaller), logs)
    assert worker._max_ctx == smaller
    assert (
        draft_model._runtime_position_ceiling
        == old_ceiling
        > dflash_position_ceiling(smaller, BLOCK, 7)
    )
    assert [kind for kind, _ in logs] == [
        "info"
    ] and f"logical max_ctx {POSITIONS} -> {smaller}" in logs[0][1]
    # The arena-bound refusal reads _max_ctx (test_dflash_disagg_state.py, beyond a lowered ceiling): above `smaller`
    # an install is refused although the published ceiling still covers it.
    assert 0 < worker._max_ctx < smaller + 1 <= old_ceiling


def test_the_position_ceiling_is_never_an_arena_bound():
    """dflash.py only publishes _runtime_position_ceiling (for drafters that size a position table from it); every
    arena bound -- the step clamps, the prefill overflow skip, the install refusal -- reads _max_ctx."""
    import inspect

    src = inspect.getsource(dflash)
    uses = [
        line.strip()
        for line in src.splitlines()
        if "_runtime_position_ceiling" in line and not line.strip().startswith("#")
    ]
    publishes = [u for u in uses if "_runtime_position_ceiling =" in u]
    reads = [u for u in uses if u not in publishes]
    assert len(publishes) == 2  # the first sizing and _refresh_served_length
    assert reads == [
        'published = int(getattr(draft_model, "_runtime_position_ceiling", 0) or 0)'
    ]  # the max() only
    for bound in (
        "clamp_(max=self._max_ctx)",  # the step's ctx_len clamps
        "cap = self._max_ctx if ctx_alloc is None else min(self._max_ctx, ctx_alloc[i])",  # prefill overflow skip
        "elif 0 < worker._max_ctx < ctx_len:",  # the install refusal
    ):
        assert bound in src, bound


def test_unchanged_length_is_a_no_op():
    """DEP8 generation: the probe is not clamped, so the replacement changes nothing and logs nothing."""
    worker = _sized(max_ctx=POSITIONS, probe=MagicMock(max_seq_len=ENGINE))
    ceiling = dflash_position_ceiling(POSITIONS, BLOCK, 7)
    draft_model = _drafter(ceiling)
    real = MagicMock(max_seq_len=ENGINE)
    logs = []
    _forward(worker, draft_model, real, logs)
    assert worker._max_ctx == POSITIONS and draft_model._runtime_position_ceiling == ceiling
    assert logs == [] and worker._ctx_served_manager is real


@pytest.mark.parametrize(
    "case, kwargs",
    [
        ("full_dense_arena", dict(keep=0, cols=PROBE + BLOCK)),  # columns allocated from _max_ctx
        ("paged_arena", dict(paged=True)),
        (
            "window_wider_than_the_old_length",
            dict(max_ctx=100, cols=2064),
        ),  # columns did not bind at 100
    ],
)
def test_an_arena_sized_from_max_ctx_keeps_it_and_warns(case, kwargs):
    worker = _sized(**kwargs)
    old = worker._max_ctx
    ceiling = dflash_position_ceiling(old, BLOCK, 7)
    draft_model = _drafter(ceiling)
    logs = []
    _forward(worker, draft_model, MagicMock(max_seq_len=ENGINE), logs)
    assert worker._max_ctx == old and draft_model._runtime_position_ceiling == ceiling
    assert [kind for kind, _ in logs] == ["warning"]
    assert f"sized for {old}" in logs[0][1]


def test_an_unsized_worker_is_left_alone():
    worker = _sized(max_ctx=0)
    logs = []
    _forward(worker, _drafter(None), MagicMock(max_seq_len=ENGINE), logs)
    assert worker._max_ctx == 0 and logs == []


def test_no_cache_attention_is_left_alone():
    """Metadata without a manager (the length is set by hand): no replacement to follow."""
    worker = _sized()
    logs = []
    _forward(worker, _drafter(None), None, logs)
    assert worker._max_ctx == PROBE and logs == []


def test_sizing_records_the_manager_it_read():
    """The first sizing remembers its manager, so only a replacement triggers the refresh."""
    worker = object.__new__(DFlashWorker)
    worker._validate_draft_attention_backend = MagicMock()
    worker._ctx_buf_inited = False
    worker._ctx_kv_manager = None
    worker.spec_config = MagicMock(max_draft_len=7, tokens_per_gen_step=8)
    probe = MagicMock(max_seq_len=PROBE)
    draft_model = _drafter(None)
    with patch("tensorrt_llm._torch.speculative.dflash.torch.zeros", side_effect=_Stop):
        with pytest.raises(_Stop):
            worker._lazy_init_ctx_buffers(
                draft_model, MagicMock(max_num_requests=32), _metadata(probe)
            )
    assert worker._max_ctx == PROBE and worker._ctx_served_manager is probe


@pytest.mark.parametrize(
    "env, follows",
    [
        ({}, False),  # neither switch: the previous behaviour
        ({"TRTLLM_DFLASH_DISAGG_STATE": "1"}, True),  # Option A on: the follow comes with it
        ({"TRTLLM_DFLASH_DISAGG_STATE": "1", "TRTLLM_DFLASH_SERVED_LENGTH_FOLLOW": "0"}, False),
        ({"TRTLLM_DFLASH_SERVED_LENGTH_FOLLOW": "1"}, True),
    ],
)
def test_unset_switches_keep_the_baseline_length(monkeypatch, env, follows):
    monkeypatch.delenv("TRTLLM_DFLASH_SERVED_LENGTH_FOLLOW", raising=False)
    monkeypatch.delenv("TRTLLM_DFLASH_DISAGG_STATE", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert dflash.served_length_follow_enabled() is follows
    worker = _sized()
    probe = worker._ctx_served_manager
    draft_model = _drafter(dflash_position_ceiling(PROBE, BLOCK, 7))
    logs = []
    _forward(worker, draft_model, MagicMock(max_seq_len=ENGINE), logs)
    if follows:
        assert worker._max_ctx == POSITIONS and [kind for kind, _ in logs] == ["info"]
    else:  # nothing read, nothing logged, the probe's length kept
        assert worker._max_ctx == PROBE and logs == [] and worker._ctx_served_manager is probe
