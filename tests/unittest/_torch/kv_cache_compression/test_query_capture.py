# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for KV-cache compression query capture (CPU only)."""

import pytest
import torch

from tensorrt_llm._torch.kv_cache_compression.query_capture import (
    IncompleteReason,
    QueryCapture,
    QueryCaptureSpec,
    QueryWindow,
    WindowIncomplete,
)

H, D = 2, 4
WIDTH = H * D


def _capture(window=4, layers=(3, 7), num_slots=4):
    return QueryCapture(
        QueryCaptureSpec(layers=tuple(layers), window=window),
        num_slots=num_slots,
        num_heads=H,
        head_dim=D,
        dtype=torch.float32,
        device="cpu",
    )


def _packed(chunks, extra_cols=0):
    """Packed q for ``(request_id, chunk_begin, num_rows)`` chunks.

    Column 0 holds the request id and column 1 the absolute position, so a captured row identifies itself.
    ``extra_cols`` imitates a fused QKV tensor whose trailing K/V columns must be ignored.
    """
    rows = []
    for rid, begin, n in chunks:
        x = torch.full((n, WIDTH + extra_cols), -1.0)
        x[:, 0] = float(rid)
        x[:, 1] = torch.arange(begin, begin + n, dtype=torch.float)
        rows.append(x)
    return torch.cat(rows) if rows else torch.empty(0, WIDTH + extra_cols)


def _step(cap, chunks, layers=None, extra_cols=0):
    """Plan one step from the packed layout and record it at every captured layer."""
    plan = cap.build_plan(chunks)
    if plan is not None:
        q = _packed(chunks, extra_cols)
        for layer in layers if layers is not None else cap.spec.layers:
            plan.record(layer, q, num_heads=H, head_dim=D)
    return plan


def _assert_window(result, rid, start, end):
    assert isinstance(result, QueryWindow), result
    assert (result.window_start, result.window_end) == (start, end)
    for queries in result.queries.values():
        assert queries.shape == (end - start, H, D)
        flat = queries.reshape(end - start, WIDTH)
        assert torch.all(flat[:, 0] == rid)
        assert torch.equal(flat[:, 1], torch.arange(start, end, dtype=torch.float))


def test_single_chunk_window():
    cap = _capture()
    cap.start_request(10, slot=1, window_end=9)
    _step(cap, [(10, 0, 9)])
    _assert_window(cap.get_window(10), 10, 5, 9)


def test_prompt_shorter_than_window():
    cap = _capture(window=8)
    cap.start_request(10, slot=0, window_end=3)
    _step(cap, [(10, 0, 3)])
    _assert_window(cap.get_window(10), 10, 0, 3)


def test_packed_batch_uses_row_offsets():
    cap = _capture()
    cap.start_request(1, slot=0, window_end=6)
    cap.start_request(2, slot=2, window_end=5)
    # Request 99 is not tracked but still occupies packed rows before request 2.
    _step(cap, [(1, 0, 6), (99, 0, 7), (2, 0, 5)], extra_cols=8)
    _assert_window(cap.get_window(1), 1, 2, 6)
    _assert_window(cap.get_window(2), 2, 1, 5)


def test_window_spanning_chunked_prefill():
    cap = _capture(window=6)
    cap.start_request(5, slot=3, window_end=20)
    other = [(7, 0, 3)]
    assert _step(cap, other + [(5, 0, 8)]) is None  # chunk before the window
    assert isinstance(cap.get_window(5), WindowIncomplete)
    _step(cap, other + [(5, 8, 8)])  # rows 14, 15 of the window
    result = cap.get_window(5)
    assert result.reason is IncompleteReason.MISSING_ROWS
    assert result.missing_rows == {3: 4, 7: 4}
    _step(cap, [(5, 16, 4)] + other)  # final chunk, now packed first
    _assert_window(cap.get_window(5), 5, 14, 20)


def test_encoder_replay_rewound_chunk_begin():
    cap = _capture(window=4)
    cap.start_request(1, slot=0, window_end=10)
    _step(cap, [(1, 2, 8)])  # packed rows start before context_current_position
    _assert_window(cap.get_window(1), 1, 6, 10)


def test_missing_layer_keeps_window_incomplete():
    cap = _capture(window=4, layers=(3, 7))
    cap.start_request(1, slot=0, window_end=4)
    _step(cap, [(1, 0, 4)], layers=(3,))
    result = cap.get_window(1)
    assert result.reason is IncompleteReason.MISSING_ROWS
    assert result.missing_rows == {7: 4}


def test_duplicate_writes_do_not_complete_window():
    cap = _capture(window=4)
    cap.start_request(1, slot=0, window_end=8)
    _step(cap, [(1, 6, 2)])
    _step(cap, [(1, 6, 2)])
    assert cap.get_window(1).missing_rows == {3: 2, 7: 2}


def test_untracked_request():
    cap = _capture()
    result = cap.get_window(42)
    assert result.reason is IncompleteReason.UNTRACKED


def test_uncaptured_layer_is_noop():
    cap = _capture(layers=(3,))
    cap.start_request(1, slot=0, window_end=4)
    plan = cap.build_plan([(1, 0, 4)])
    assert not plan.captures(5)
    plan.record(5, torch.empty(0, 0), num_heads=H, head_dim=D)  # nothing is read
    assert isinstance(cap.get_window(1), WindowIncomplete)


def test_stale_plan_raises():
    cap = _capture()
    cap.start_request(1, slot=0, window_end=4)
    old = cap.build_plan([(1, 0, 2)])
    cap.build_plan([(1, 2, 2)])
    with pytest.raises(RuntimeError, match="stale"):
        old.record(3, _packed([(1, 0, 2)]), num_heads=H, head_dim=D)


def test_plan_after_empty_step_is_stale():
    cap = _capture()
    cap.start_request(1, slot=0, window_end=4)
    old = cap.build_plan([(1, 0, 4)])
    assert cap.build_plan([]) is None
    with pytest.raises(RuntimeError, match="stale"):
        old.record(3, _packed([(1, 0, 4)]), num_heads=H, head_dim=D)


def test_cancellation_and_slot_reuse_never_mix_rows():
    cap = _capture(window=4)
    cap.start_request(1, slot=2, window_end=8)
    _step(cap, [(1, 4, 2)])  # request 1 wrote rows 0-1 of slot 2
    cap.finish_request(1)  # cancelled mid-prefill
    cap.start_request(2, slot=2, window_end=8)  # slot reused
    _step(cap, [(2, 6, 2)])  # request 2 writes only rows 2-3
    result = cap.get_window(2)
    assert result.reason is IncompleteReason.MISSING_ROWS  # request 1's rows never count
    _step(cap, [(2, 0, 6)])
    _assert_window(cap.get_window(2), 2, 4, 8)


def test_slot_owner_change_before_record_raises():
    cap = _capture()
    cap.start_request(1, slot=0, window_end=4)
    plan = cap.build_plan([(1, 0, 4)])
    cap.finish_request(1)
    cap.start_request(2, slot=0, window_end=4)
    cap._live_step = plan.step  # force the old plan live: only ownership is checked
    with pytest.raises(RuntimeError, match="no longer belongs"):
        plan.record(3, _packed([(1, 0, 4)]), num_heads=H, head_dim=D)


def test_two_live_requests_cannot_share_a_slot():
    cap = _capture()
    cap.start_request(1, slot=0, window_end=4)
    with pytest.raises(RuntimeError, match="still owned"):
        cap.start_request(2, slot=0, window_end=4)


def test_replay_opens_a_new_epoch():
    cap = _capture(window=4)
    cap.start_request(1, slot=0, window_end=4)
    _step(cap, [(1, 0, 4)])
    assert isinstance(cap.get_window(1), QueryWindow)
    cap.start_request(1, slot=0, window_end=6)  # recompute replay with a longer prefill
    assert cap.get_window(1).missing_rows == {3: 4, 7: 4}
    _step(cap, [(1, 0, 6)])
    _assert_window(cap.get_window(1), 1, 2, 6)


def test_finish_is_idempotent_and_frees_slot():
    cap = _capture()
    cap.start_request(1, slot=0, window_end=4)
    cap.finish_request(1)
    cap.finish_request(1)
    cap.start_request(2, slot=0, window_end=4)
    assert cap.get_window(1).reason is IncompleteReason.UNTRACKED


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(slot=4, window_end=4), "outside the capture buffer"),
        (dict(slot=-1, window_end=4), "outside the capture buffer"),
        (dict(slot=0, window_end=0), "window end must be positive"),
    ],
)
def test_invalid_start(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _capture().start_request(1, **kwargs)


def test_invalid_chunk_raises():
    cap = _capture()
    with pytest.raises(ValueError, match="invalid chunk"):
        cap.build_plan([(1, -1, 4)])


def test_query_shape_and_dtype_checks():
    cap = _capture()
    cap.start_request(1, slot=0, window_end=4)
    plan = cap.build_plan([(1, 0, 4)])
    with pytest.raises(ValueError, match="does not hold"):
        plan.record(3, torch.zeros(3, WIDTH), num_heads=H, head_dim=D)
    with pytest.raises(ValueError, match="does not hold"):
        plan.record(3, torch.zeros(4, WIDTH - 1), num_heads=H, head_dim=D)
    with pytest.raises(ValueError, match="sized for"):
        plan.record(3, torch.zeros(4, WIDTH), num_heads=H + 1, head_dim=D)
    with pytest.raises(ValueError, match="unquantized"):
        plan.record(3, torch.zeros(4, WIDTH, dtype=torch.int8), num_heads=H, head_dim=D)


@pytest.mark.parametrize(
    "layers, window",
    [((), 4), ((1, 1), 4), ((-1,), 4), ((1,), 0)],
)
def test_invalid_spec(layers, window):
    with pytest.raises(ValueError):
        QueryCaptureSpec(layers=layers, window=window)


def test_randomized_against_reference():
    """Random prompt lengths, chunk sizes, packing orders, cancellations and slot reuse."""
    g = torch.Generator().manual_seed(1234)

    def rand(lo, hi):
        return int(torch.randint(lo, hi, (1,), generator=g))

    W, num_slots = 5, 3
    cap = _capture(window=W, num_slots=num_slots)
    free = list(range(num_slots))
    live = {}  # rid -> [slot, prompt_len, position]
    next_rid = 0
    for _ in range(400):
        while free and rand(0, 2):
            rid, next_rid = next_rid, next_rid + 1
            slot = free.pop(rand(0, len(free)))
            live[rid] = [slot, rand(1, 30), 0]
            cap.start_request(rid, slot, live[rid][1])
        order = list(live)
        order = [order[i] for i in torch.randperm(len(order), generator=g).tolist()]
        chunks = [
            (rid, live[rid][2], min(rand(1, 9), live[rid][1] - live[rid][2])) for rid in order
        ]
        _step(cap, chunks)
        for rid, begin, n in chunks:
            live[rid][2] += n
            slot, prompt_len, pos = live[rid]
            if pos == prompt_len:
                _assert_window(cap.get_window(rid), rid, max(prompt_len - W, 0), prompt_len)
            else:
                assert isinstance(cap.get_window(rid), (QueryWindow, WindowIncomplete))
            if pos == prompt_len or rand(0, 10) == 0:  # done, or cancelled mid-prefill
                cap.finish_request(rid)
                free.append(slot)
                del live[rid]


# ---- KVCacheCompressionManager lifecycle (needs the compiled package) ----


def _manager_and_request():
    from types import SimpleNamespace
    from typing import Literal

    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager
    from tensorrt_llm.llmapi.llm_args import KvCacheCompressionConfig

    class _CaptureConfig(KvCacheCompressionConfig):
        algorithm: Literal["test_query_capture"] = "test_query_capture"

        def query_capture_spec(self, num_layers):
            return QueryCaptureSpec(layers=(num_layers // 2,), window=4)

    manager = KVCacheCompressionManager(
        _CaptureConfig(), pretrained_config=SimpleNamespace(num_hidden_layers=4)
    )
    manager.allocate_query_capture(
        num_seq_slots=2, num_heads=H, head_dim=D, dtype=torch.float32, device="cpu"
    )
    request = SimpleNamespace(
        py_request_id=7, py_seq_slot=1, prompt_len=6, is_first_context_chunk=True, is_dummy=False
    )
    batch = SimpleNamespace(context_requests=[request])
    return manager, request, batch


def test_manager_lifecycle():
    pytest.importorskip("tensorrt_llm.bindings")
    manager, request, batch = _manager_and_request()
    assert manager.query_capture_spec.layers == (2,)
    manager.prepare_resources(batch)  # opens the epoch on the first chunk
    plan = manager.build_query_capture_plan([(7, 0, 6)])
    plan.record(2, _packed([(7, 0, 6)]), num_heads=H, head_dim=D)
    _assert_window(manager.query_capture.get_window(7), 7, 2, 6)
    manager.free_resources(request)
    assert manager.query_capture.get_window(7).reason is IncompleteReason.UNTRACKED


def test_manager_skips_dummy_requests():
    pytest.importorskip("tensorrt_llm.bindings")
    manager, request, batch = _manager_and_request()
    request.is_dummy = True
    manager.prepare_resources(batch)
    assert not manager.query_capture.is_tracked(7)
