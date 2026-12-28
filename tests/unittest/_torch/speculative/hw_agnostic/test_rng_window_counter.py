# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the Philox offset window counter.

The one-model spec path gives each request a Philox seed/offset. The offset
must advance once per sampling pass, otherwise a seeded request redraws the
same numbers.

It deliberately does NOT come from ``request.py_decoding_iter``: under the
overlap scheduler ``_forward_step`` (which populates this state) runs before
the previous batch's ``_update_requests``, which is what increments that
field, so a request in adjacent batches would be seen at the same iteration
twice. ``_rng_state`` (the shared ``_SeedManager``) counts the offset windows
actually handed out instead.

These tests exercise ``_rng_state.take_request_windows`` (using the window size
derived from ``SpecMetadata.rng_accept_slot``) without allocating the CUDA
buffers that ``_populate_request_rng_state`` also fills.
"""

import types
from typing import Optional

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.sampler.ops.custom import UNSEEDED_OFFSET_BASE
from tensorrt_llm._torch.pyexecutor.sampler.seed_manager import _SeedManager
from tensorrt_llm._torch.speculative.interface import (
    _RNG_SLOT_SPAN,
    DEFAULT_SAMPLING_SEED,
    SpecMetadata,
    SpecWorkerBase,
)

MAX_DRAFT_LEN = 3
# One slot per target row, per draft step and for the acceptance kernel.
WINDOW = ((MAX_DRAFT_LEN + 1) + MAX_DRAFT_LEN + 1) * _RNG_SLOT_SPAN
BASE = UNSEEDED_OFFSET_BASE

pytestmark = pytest.mark.cpu_only


def _meta(max_num_requests: int = 8) -> SpecMetadata:
    return SpecMetadata(
        max_num_requests=max_num_requests,
        max_draft_len=MAX_DRAFT_LEN,
        max_total_draft_tokens=MAX_DRAFT_LEN,
    )


def _request(
    slot: Optional[int],
    decoding_iter: int = 0,
    seed: Optional[int] = None,
    request_id: int = 0,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        py_seq_slot=slot,
        py_decoding_iter=decoding_iter,
        seed=seed,
        py_request_id=request_id,
        py_spec_sampling_params=None,
    )


def _offsets(meta: SpecMetadata, requests: list[types.SimpleNamespace]) -> list[int]:
    """The offset base each request gets for one sampling pass."""
    window = (meta.rng_accept_slot + 1) * _RNG_SLOT_SPAN
    _, offsets = meta._rng_state.take_request_windows(
        requests,
        window_size=window,
        user_seeds=[request.seed for request in requests],
    )
    return offsets


# --- seeded requests: one counter per slot -----------------------------------


def test_seeded_offsets_advance_across_passes() -> None:
    meta = _meta()
    reqs = [_request(0, seed=7), _request(1, seed=11)]
    assert _offsets(meta, reqs) == [0, 0]
    assert _offsets(meta, reqs) == [WINDOW, WINDOW]
    assert _offsets(meta, reqs) == [2 * WINDOW, 2 * WINDOW]


def test_seeded_stale_decoding_iter_does_not_repeat_a_window() -> None:
    # The overlap-scheduler case: py_decoding_iter is unchanged between two
    # adjacent batches because _update_requests has not run yet. Keyed off that
    # field both passes would share an offset window; the counter must not.
    meta = _meta()
    reqs = [_request(0, decoding_iter=5, seed=7), _request(1, decoding_iter=5, seed=11)]
    first = _offsets(meta, reqs)
    second = _offsets(meta, reqs)  # same py_decoding_iter, next pass
    assert first == [0, 0]
    assert second == [WINDOW, WINDOW]
    assert first != second


def test_seeded_counter_is_keyed_by_slot_not_batch_position() -> None:
    # Batch composition shifts between iterations; a seeded slot's stream must
    # follow the slot, not where it happens to sit in the batch.
    meta = _meta()
    _offsets(meta, [_request(0, seed=7), _request(1, seed=11), _request(2, seed=13)])
    # Slot 1 finishes; slot 2 moves to batch position 0.
    assert _offsets(meta, [_request(2, seed=13), _request(0, seed=7)]) == [WINDOW, WINDOW]


def test_seeded_slot_reuse_resets_the_stream() -> None:
    # A seeded request must be reproducible regardless of what previously ran
    # on its slot: when a recycled slot shows up under a new request id (whether
    # directly or after an unseeded occupant), the counter restarts at 0 instead
    # of continuing the finished request's stream.
    meta = _meta()
    first = _request(0, seed=7, request_id=1)
    assert _offsets(meta, [first]) == [0]
    assert _offsets(meta, [first]) == [WINDOW]
    # An unseeded request occupies slot 0 in between, taking from the shared
    # unseeded counter without corrupting slot reuse semantics.
    mid_unseeded = _request(0, seed=None, request_id=99)
    assert _offsets(meta, [mid_unseeded]) == [BASE]
    # A new seeded request lands on the same slot (even reusing request_id=1
    # after slot eviction) and starts cleanly at 0.
    second = _request(0, seed=7, request_id=1)
    assert _offsets(meta, [second]) == [0]
    assert _offsets(meta, [second]) == [WINDOW]
    # Direct seeded -> seeded reuse on the same slot also resets to 0.
    third = _request(0, seed=7, request_id=2)
    assert _offsets(meta, [third]) == [0]
    assert _offsets(meta, [third]) == [WINDOW]


def test_seeded_slot_reuse_reset_leaves_other_counters_alone() -> None:
    meta = _meta()
    survivor = _request(1, seed=11, request_id=1)
    assert _offsets(meta, [_request(0, seed=7, request_id=2), survivor]) == [0, 0]
    # Slot 0 is recycled to a new request; the survivor on slot 1 and the
    # shared unseeded counter must keep advancing where they left off.
    _offsets(meta, [_request(3)])
    assert _offsets(meta, [_request(0, seed=7, request_id=3), survivor]) == [0, WINDOW]
    assert _offsets(meta, [_request(3)]) == [BASE + WINDOW]


# --- unseeded requests: one shared counter ------------------------------------


def test_unseeded_serial_requests_on_fresh_slots_get_distinct_windows() -> None:
    # SlotManager hands each serial request a slot no earlier request used, so
    # a per-slot counter would give every one of them offset 0 with the shared
    # default seed and (in batch row 0) identical tokens.
    meta = _meta()
    seen: list[int] = []
    for slot in range(meta.max_num_requests):
        seen.extend(_offsets(meta, [_request(slot)]))
    assert seen == [BASE + i * WINDOW for i in range(meta.max_num_requests)]


def test_unseeded_requests_in_one_batch_get_distinct_windows() -> None:
    meta = _meta()
    assert _offsets(meta, [_request(0), _request(1), _request(2)]) == [
        BASE,
        BASE + WINDOW,
        BASE + 2 * WINDOW,
    ]
    # Next pass continues from where the shared counter left off.
    assert _offsets(meta, [_request(0), _request(1), _request(2)]) == [
        BASE + 3 * WINDOW,
        BASE + 4 * WINDOW,
        BASE + 5 * WINDOW,
    ]


def test_unseeded_windows_differ_from_a_default_seeded_request() -> None:
    # Unseeded requests draw with DEFAULT_SAMPLING_SEED, which a user may also
    # pass as their seed; the two must still not share a (seed, offset).
    meta = _meta()
    seeded = _request(0, seed=DEFAULT_SAMPLING_SEED, request_id=1)
    for _ in range(4):
        seeded_offset, unseeded_offset = _offsets(meta, [seeded, _request(1, request_id=2)])
        assert seeded_offset < BASE <= unseeded_offset


def test_unseeded_windows_never_repeat_across_slot_reuse() -> None:
    meta = _meta()
    seen: list[int] = []
    # Slot 0 is reused by a later request, then slot 1 is reused, etc.
    for slot in [0, 1, 0, 2, 1, 0, None, 3]:
        seen.extend(_offsets(meta, [_request(slot)]))
    assert len(set(seen)) == len(seen)


def test_dummy_requests_do_not_perturb_seeded_slots() -> None:
    # CUDA-graph padding requests have py_seq_slot=None and no seed. They draw
    # from the shared unseeded counter and must leave seeded slots' streams
    # untouched.
    meta = _meta()
    assert _offsets(meta, [_request(0, seed=7)]) == [0]
    _offsets(meta, [_request(None), _request(None)])
    assert _offsets(meta, [_request(0, seed=7)]) == [WINDOW]


# --- shared across graph copies ----------------------------------------------


def test_graph_copy_shares_the_counters() -> None:
    # create_cuda_graph_metadata shallow-copies, and the copies are reseated as
    # the live spec_metadata on replay. Both views must share one _SeedManager
    # instance so graph replay continues the eager stream instead of restarting.
    meta = _meta()
    graph_meta = meta.create_cuda_graph_metadata(4)
    assert graph_meta is not meta
    assert graph_meta._rng_state is meta._rng_state

    assert _offsets(meta, [_request(0, seed=7)]) == [0]
    # The replayed graph copy continues the same stream, not a fresh one.
    assert _offsets(graph_meta, [_request(0, seed=7)]) == [WINDOW]
    assert _offsets(meta, [_request(0, seed=7)]) == [2 * WINDOW]

    # Same for the shared unseeded counter: a context step runs eagerly and
    # the generation steps replay a graph, and neither may hand out a window
    # the other already did.
    assert _offsets(meta, [_request(1)]) == [BASE]
    assert _offsets(graph_meta, [_request(1)]) == [BASE + WINDOW]
    assert _offsets(meta, [_request(1)]) == [BASE + 2 * WINDOW]


# --- the slots of one window --------------------------------------------------


@pytest.mark.parametrize("is_tree", [False, True], ids=["linear", "tree"])
def test_window_slots_do_not_overlap(is_tree: bool) -> None:
    """Every row a request samples in one step draws from its own stretch of the
    window, and no stretch reaches into the next step's window."""
    meta = SpecMetadata(
        max_num_requests=1,
        max_draft_len=MAX_DRAFT_LEN,
        max_total_draft_tokens=10 if is_tree else MAX_DRAFT_LEN,
        is_spec_dec_tree=is_tree,
    )
    assert _offsets(meta, [_request(0, seed=7)]) == [0]
    window = _offsets(meta, [_request(0, seed=7)])[0]

    target_rows = (10 if is_tree else MAX_DRAFT_LEN) + 1
    slots = list(range(target_rows))
    slots += [meta.rng_draft_slot(step) for step in range(MAX_DRAFT_LEN)]
    slots.append(meta.rng_accept_slot)

    used: set[int] = set()
    for slot in slots:
        stretch = set(range(slot * _RNG_SLOT_SPAN, (slot + 1) * _RNG_SLOT_SPAN))
        assert used.isdisjoint(stretch), f"slot {slot} overlaps another row's draws"
        used |= stretch
    assert max(used) < window


def test_block_rows_take_consecutive_slots() -> None:
    """A block sampler's K rows per request start at ``slot`` and take one slot each."""
    meta = types.SimpleNamespace(
        request_seeds=torch.tensor([5, 7, 9]),
        request_offsets=torch.tensor([0, 1000, BASE]),
    )
    seeds, offsets = SpecWorkerBase._rng_state_per_request(None, meta, 1, 3, repeat=3, slot=4)
    assert seeds.tolist() == [7, 7, 7, 9, 9, 9]
    assert offsets.tolist() == [
        base + (4 + row) * _RNG_SLOT_SPAN for base in (1000, BASE) for row in range(3)
    ]


# --- all-greedy batches ------------------------------------------------------

ROWS = MAX_DRAFT_LEN + 1


def _populated(meta: SpecMetadata, requests: list[types.SimpleNamespace]) -> list[int]:
    """Run _populate_request_rng_state on CPU buffers and return request_offsets."""
    for request in requests:
        request.sampling_config = types.SimpleNamespace(
            temperature=1.0, top_k=None, top_p=None, min_p=None, seed=request.seed
        )
    normalized = [(0.0, 0, 1.0, 0.0, ROWS) for _ in requests]
    meta._populate_request_rng_state(requests, normalized)
    return meta.request_offsets[: len(requests)].tolist()


def test_all_greedy_batch_skips_the_copies_but_advances_the_windows() -> None:
    # The argmax graph reads none of the Philox buffers, so an all-greedy batch
    # leaves them as they are; its windows are still taken, so the next sampled
    # batch gets the same offsets it would have had.
    meta = _meta()
    sentinel = -5
    meta.temperatures = torch.ones(8 * ROWS)
    meta.request_seeds = torch.full((8,), sentinel, dtype=torch.int64)
    meta.request_offsets = torch.full((8,), sentinel, dtype=torch.int64)
    meta.seeds = torch.full((8 * ROWS,), sentinel, dtype=torch.int64)
    meta.offsets = torch.full((8 * ROWS,), sentinel, dtype=torch.int64)

    meta.is_all_greedy_sample = True
    assert _populated(meta, [_request(0, seed=7), _request(1)]) == [sentinel, sentinel]
    assert meta.seeds.eq(sentinel).all() and meta.offsets.eq(sentinel).all()

    meta.is_all_greedy_sample = False
    assert _populated(meta, [_request(0, seed=7), _request(1)]) == [WINDOW, BASE + WINDOW]
    assert meta.request_seeds[:2].tolist() == [7, DEFAULT_SAMPLING_SEED]
    assert meta.offsets[: 2 * ROWS].tolist() == [
        base + row * _RNG_SLOT_SPAN for base in (WINDOW, BASE + WINDOW) for row in range(ROWS)
    ]


def test_temperature_only_batch_uploads_the_philox_state() -> None:
    # A temperature-only batch whose target head cannot be sharded (vocab padding) falls back to the
    # stock sampler, which reads these buffers: every step uploads fresh state.
    meta = _meta()
    sentinel = -5
    meta.temperatures = torch.ones(8 * ROWS)
    meta.request_seeds = torch.full((8,), sentinel, dtype=torch.int64)
    meta.request_offsets = torch.full((8,), sentinel, dtype=torch.int64)
    meta.seeds = torch.full((8 * ROWS,), sentinel, dtype=torch.int64)
    meta.offsets = torch.full((8 * ROWS,), sentinel, dtype=torch.int64)
    meta.is_all_greedy_sample = False
    meta.temperature_only = True

    previous = None
    for step in range(2):
        offsets = _populated(meta, [_request(0, seed=7), _request(1)])
        assert offsets[0] == step * WINDOW and offsets != previous
        assert meta.request_seeds[:2].tolist() == [7, DEFAULT_SAMPLING_SEED]
        assert meta.offsets[: 2 * ROWS].tolist() == [
            base + row * _RNG_SLOT_SPAN for base in offsets for row in range(ROWS)
        ]
        previous = offsets


@pytest.mark.parametrize("max_num_sequences", [None, 8], ids=["dynamic", "fixed"])
def test_seed_manager_same_owner_seed_transitions(max_num_sequences: Optional[int]) -> None:
    """Same (slot, request_id) transitioning unseeded<->seeded or changing seed re-initializes."""
    mgr = _SeedManager(max_num_sequences=max_num_sequences, global_seed=DEFAULT_SAMPLING_SEED)
    req = _request(0, request_id=42)

    # 1. unseeded -> seeded on the same (slot, request_id) must initialize seeded slot cleanly.
    seeds, offsets = mgr.take_request_windows([req], window_size=WINDOW, user_seeds=[None])
    assert seeds == [DEFAULT_SAMPLING_SEED]
    assert offsets == [BASE]

    seeds, offsets = mgr.take_request_windows([req], window_size=WINDOW, user_seeds=[7])
    assert seeds == [7]
    assert offsets == [0]
    seeds, offsets = mgr.take_request_windows([req], window_size=WINDOW, user_seeds=[7])
    assert seeds == [7]
    assert offsets == [WINDOW]

    # 2. seeded(7) -> seeded(11) on the same (slot, request_id) re-initializes seed and offset.
    seeds, offsets = mgr.take_request_windows([req], window_size=WINDOW, user_seeds=[11])
    assert seeds == [11]
    assert offsets == [0]

    # 3. seeded(11) -> unseeded drops stale seeded slot state.
    seeds, offsets = mgr.take_request_windows([req], window_size=WINDOW, user_seeds=[None])
    assert seeds == [DEFAULT_SAMPLING_SEED]
    assert offsets == [BASE + WINDOW]
    _, per_slot = mgr.snapshot_state()
    assert 0 not in per_slot
