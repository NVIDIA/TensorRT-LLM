# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the speculative metadata the Kimi K3 Helix16 generation target's DSpark worker reads
(``g2608.spec.K3UllSpecMetadata``), of its cold drafter seed and of its Mamba metadata.

Philox windows: a request's rows, draft steps and acceptance kernel draw from disjoint slots of
one window; windows are disjoint across steps and, for unseeded requests (which share the default
seed), across requests; with the shared-noise draft a request's next window is its current one
plus the stride. Drafter slots: every new generation request gets a slot with an empty context.
"""

import inspect
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._device_copy import DeviceCopyBuffer
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.common.draft_prefill_gate import (
    DraftPrefillGate,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608.compat import _RNG_SLOT_SPAN
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608.spec import (
    UNSEEDED_OFFSET_BASE,
    K3UllSpecMetadata,
)
from tensorrt_llm._torch.pyexecutor.llm_request import ATTENTION_DP_DUMMY_REQUEST_ID
from tensorrt_llm._torch.speculative import shared_noise_draft
from tensorrt_llm._torch.speculative.interface import DEFAULT_SAMPLING_SEED

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the metadata allocates CUDA buffers"
)

K = 7
GRAPH_DUMMY_ID = (1 << 64) - 1


def _target():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling,
    )

    return modeling


def _metadata(max_num_requests: int = 4) -> K3UllSpecMetadata:
    return K3UllSpecMetadata(
        max_num_requests=max_num_requests, max_draft_len=K, max_total_draft_tokens=K
    )


def _request(request_id: int, slot, seed=None):
    return SimpleNamespace(
        py_request_id=request_id,
        py_seq_slot=slot,
        sampling_config=SimpleNamespace(random_seed=None if seed is None else [seed]),
    )


@pytest.fixture(params=[False, True], ids=["counter", "shared_noise"])
def shared_noise(request, monkeypatch):
    monkeypatch.setenv(shared_noise_draft.ENV_SHARED_NOISE_DRAFT, "1" if request.param else "0")
    return request.param


# ---------------------------------------------------------------------------- Philox windows


def test_window_layout():
    md = _metadata()
    assert md._rng_target_slots == K + 1
    assert [md.rng_draft_slot(i) for i in range(K)] == list(range(K + 1, 2 * K + 1))
    assert md.rng_accept_slot == 2 * K + 1
    assert md.rng_window_stride == (2 * K + 2) * _RNG_SLOT_SPAN == 512


def test_unseeded_windows_are_disjoint_across_requests_and_steps(shared_noise):
    md = _metadata()
    stride = md.rng_window_stride
    requests = [_request(rid, slot) for rid, slot in ((11, 0), (12, 1), (13, 2), (14, None))]
    per_request = {r.py_request_id: [] for r in requests}
    for _ in range(6):
        offsets = md._take_rng_window_offsets(requests, [False] * len(requests))
        for request, offset in zip(requests, offsets):
            assert offset >= UNSEEDED_OFFSET_BASE
            per_request[request.py_request_id].append(offset)
    windows = sorted((o, o + stride) for offsets in per_request.values() for o in offsets)
    for (_, end), (start, _) in zip(windows, windows[1:]):
        assert end <= start
    if shared_noise:
        # The draft of the next step uses that step's noise: the next window is this one plus
        # the stride, whatever else is in the batch.
        for offsets in per_request.values():
            assert all(b - a == stride for a, b in zip(offsets, offsets[1:]))


def test_seeded_windows_advance_per_request_and_restart_on_a_new_owner(shared_noise):
    md = _metadata()
    stride = md.rng_window_stride
    first = _request(21, 0, seed=5)
    offsets = [md._take_rng_window_offsets([first], [True])[0] for _ in range(3)]
    base = offsets[0]
    assert offsets == [base, base + stride, base + 2 * stride]
    assert base < UNSEEDED_OFFSET_BASE
    # A new request on the recycled slot starts its own stream at the slot's first window.
    newcomer = _request(22, 0, seed=5)
    assert md._take_rng_window_offsets([newcomer], [True]) == [base]
    # The previous owner's history does not leak into another slot.
    other = _request(23, 1, seed=5)
    other_base = md._take_rng_window_offsets([other], [True])[0]
    assert other_base == (shared_noise_draft.SEEDED_SLOT_STRIDE if shared_noise else 0)


def test_row_slots_stay_inside_the_window():
    md = _metadata()
    stride = md.rng_window_stride
    used = list(range(md._rng_target_slots)) + [md.rng_draft_slot(i) for i in range(K)]
    used.append(md.rng_accept_slot)
    assert sorted(used) == list(range(len(used)))
    assert (max(used) + 1) * _RNG_SLOT_SPAN == stride


def test_populate_request_rng_state_rows(monkeypatch):
    monkeypatch.setenv(shared_noise_draft.ENV_SHARED_NOISE_DRAFT, "1")
    md = _metadata()
    md.is_all_greedy_sample = False
    requests = [_request(31, 0, seed=7), _request(32, 1)]
    rows = K + 1
    md._populate_request_rng_state(requests, [(1.0, 0, 1.0, rows)] * len(requests))
    torch.cuda.synchronize()
    request_offsets = md.request_offsets[:2].tolist()
    assert md.request_seeds[:2].tolist() == [7, DEFAULT_SAMPLING_SEED]
    assert request_offsets[0] == 0
    assert request_offsets[1] == shared_noise_draft.request_window_base(
        UNSEEDED_OFFSET_BASE, 32, 1, False
    )
    expected_offsets = [o + j * _RNG_SLOT_SPAN for o in request_offsets for j in range(rows)]
    assert md.offsets[: 2 * rows].tolist() == expected_offsets
    assert md.seeds[: 2 * rows].tolist() == [7] * rows + [DEFAULT_SAMPLING_SEED] * rows
    # The next step's windows are the stride further on.
    md._populate_request_rng_state(requests, [(1.0, 0, 1.0, rows)] * len(requests))
    torch.cuda.synchronize()
    assert md.request_offsets[:2].tolist() == [o + md.rng_window_stride for o in request_offsets]


def test_all_greedy_batch_only_advances_the_windows(monkeypatch):
    monkeypatch.setenv(shared_noise_draft.ENV_SHARED_NOISE_DRAFT, "0")
    md = _metadata()
    md.is_all_greedy_sample = True
    requests = [_request(41, 0), _request(42, 1)]
    md._populate_request_rng_state(requests, [(0.0, 0, 1.0, K + 1)] * 2)
    torch.cuda.synchronize()
    assert md.request_seeds is not None and md.seeds.numel() >= 2 * (K + 1)
    assert md.request_offsets[:2].tolist() == [0, 0]
    assert md._take_rng_window_offsets(requests, [False, False]) == [
        UNSEEDED_OFFSET_BASE + 2 * md.rng_window_stride,
        UNSEEDED_OFFSET_BASE + 3 * md.rng_window_stride,
    ]


# ---------------------------------------------------------------------------- drafter slots


class _Worker:
    """The target worker's slot state, with its own slot helpers."""

    def __init__(self, num_slots: int = 4, cold: bool = True):
        modeling = _target()
        cls = modeling.K3DSparkWorker
        self._assign_slot = cls._assign_slot.__get__(self)
        self._seed_generation_slot = cls._seed_generation_slot.__get__(self)
        self._write_ctx_len = cls._write_ctx_len.__get__(self)
        self._ctx_buf_inited = True
        self._req_to_slot = {}
        self._req_ctx_pos = {}
        self._free_slots = deque(range(num_slots))
        self._dummy_slot = num_slots
        self._graph_dummy_id_floor = GRAPH_DUMMY_ID - K
        # Stale lengths, to see what the seed writes.
        self._ctx_len = torch.full((num_slots + 1,), 99, dtype=torch.long, device="cuda")
        self._ctx_len_host = [99] * (num_slots + 1)
        # The unified draft cache would seed warm at the prompt length; the gate keeps it cold.
        self._ctx_unified_cache = True
        self._max_ctx = 1 << 20
        self._draft_prefill_gate = DraftPrefillGate(skip=cold, role="test")
        self._batch_to_slot_buffer = DeviceCopyBuffer(
            torch.full((8,), -1, dtype=torch.long, device="cuda")
        )


def _prepare(md, worker, request_ids, num_generations):
    md._dflash_worker = worker
    md.request_ids = list(request_ids)
    md.num_generations = num_generations
    md.prepare()
    torch.cuda.synchronize()
    return worker._batch_to_slot_buffer.tensor[: len(request_ids)].tolist()


def test_new_generation_requests_get_cold_slots():
    md, worker = _metadata(), _Worker()
    mapping = _prepare(md, worker, [5, 6, ATTENTION_DP_DUMMY_REQUEST_ID, GRAPH_DUMMY_ID], 4)
    assert worker._req_to_slot == {5: 0, 6: 1}
    assert mapping == [0, 1, worker._dummy_slot, worker._dummy_slot]
    assert worker._ctx_len[:2].tolist() == [0, 0] and worker._ctx_len_host[:2] == [0, 0]
    assert md.batch_indices_cuda[:4].tolist() == [0, 1, 2, 3]
    assert worker._draft_prefill_gate.skipped_requests == 2


def test_finished_requests_free_their_slots():
    md, worker = _metadata(), _Worker()
    _prepare(md, worker, [5, 6], 2)
    worker._ctx_len[:2] = 40  # accepted tokens of the first steps
    mapping = _prepare(md, worker, [6, 7], 2)
    assert worker._req_to_slot == {6: 1, 7: 2}
    assert mapping == [1, 2]
    assert worker._ctx_len[0].item() == 0 and worker._ctx_len[1].item() == 40
    assert worker._ctx_len[2].item() == 0
    assert list(worker._free_slots) == [3, 0]


def test_context_rows_and_unknown_ids_use_the_dummy_slot():
    md, worker = _metadata(), _Worker()
    mapping = _prepare(md, worker, [8, 9], 1)
    assert worker._req_to_slot == {9: 0}
    assert mapping == [worker._dummy_slot, 0]


def test_no_free_slot_shares_the_dummy_slot():
    md, worker = _metadata(), _Worker(num_slots=1)
    mapping = _prepare(md, worker, [5, 6], 2)
    assert worker._req_to_slot == {5: 0}
    assert mapping == [0, worker._dummy_slot]


def test_a_warm_drafter_is_refused():
    md, worker = _metadata(), _Worker(cold=False)
    with pytest.raises(RuntimeError, match="cold drafter"):
        _prepare(md, worker, [5], 1)


def test_the_target_worker_runs_a_cold_drafter():
    source = _target().K3DSparkWorker.__init__
    assert "DraftPrefillGate(skip=True)" in inspect.getsource(source)


# ---------------------------------------------------------------------------- Mamba metadata


def test_mamba_metadata_builds_as_this_tree_builds_it():
    cls = _target().K3UllMambaMetadata
    md = cls(4, 256)
    assert md.generation_state_indices is None
    assert md._generation_state_indices.dtype == torch.int32
    assert md._generation_state_indices.numel() == 4
    assert cls(4, 256, 32)._generation_state_indices.numel() == 4
