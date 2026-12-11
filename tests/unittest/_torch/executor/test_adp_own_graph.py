# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Own-size attention-DP decode graphs (``TLLM_ADP_OWN_GRAPH``, ``adp_own_graph.py``).

The runner logic is driven on N TP ranks in N threads whose ``tp_allgather_int64`` is a real
rendezvous, so every rank enters the same collectives and sees what the others sent.
"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor import adp_own_graph
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import (
    ADP_LAYOUT_NUM_TOKENS_ATTR,
    CUDAGraphRunner,
    KeyType,
)
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import SampleType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

SIZES = list(range(1, 33))
DRAFT = 7
TOKENS = DRAFT + 1


class _LockstepDist:
    """``n`` TP ranks driven from ``n`` threads; every ``tp_allgather_int64`` is a rendezvous."""

    def __init__(self, n, timeout=5.0):
        self.n = n
        self.barrier = threading.Barrier(n, timeout=timeout)
        self.lock = threading.Lock()
        self.sent = {}
        self.calls = {rank: [] for rank in range(n)}

    def for_rank(self, rank):
        dist = self

        class _Proxy:
            def tp_allgather_int64(self, values):
                vec = list(values)
                with dist.lock:
                    dist.calls[rank].append(vec)
                    dist.sent[rank] = vec
                dist.barrier.wait()
                with dist.lock:
                    rows = [dist.sent[r] for r in range(dist.n)]
                dist.barrier.wait()
                return np.array(rows, dtype=np.int64)

        return _Proxy()


def _make_batch(num_generation, num_context=0):
    batch = ScheduledRequests()
    batch.generation_requests = [
        SimpleNamespace(py_request_id=i, py_draft_tokens=[0] * DRAFT) for i in range(num_generation)
    ]
    batch.context_requests_last_chunk = [
        SimpleNamespace(py_request_id=100 + i) for i in range(num_context)
    ]
    return batch


def _make_runner(dist, n, *, own, layouts=None, sizes=SIZES, dummy_ok=True, rank=0):
    runner = object.__new__(CUDAGraphRunner)
    runner.enabled = True
    runner.padding_enabled = True
    runner.supported_batch_sizes = list(sizes)
    runner.max_supported_batch_size = max(sizes)
    runner.max_beam_width = 1
    runner.enable_encoder_decoder_mixed_cuda_graph = False
    runner.dynamic_draft_len_mapping = None
    runner.cuda_graph_meta_buffers = None
    runner.config = SimpleNamespace(
        enable_attention_dp=True,
        mapping=SimpleNamespace(tp_size=n, tp_rank=rank),
        dist=dist,
        batch_size=max(sizes),
        use_mrope=False,
        enable_in_graph_sampling=False,
        spec_config=object(),
        original_max_total_draft_tokens=DRAFT,
    )
    runner._sample_type_resolver = None
    runner._capture_sample_type = None
    runner.graph_metadata = {}
    runner._capture_allowed = True
    dummy = SimpleNamespace(py_request_id=-1, py_draft_tokens=[0] * DRAFT) if dummy_ok else None
    runner._get_or_create_padding_dummy = lambda rm, draft_len: dummy
    runner._is_mixed_encoder_decoder_batch = Mock(return_value=False)
    runner.get_graph_key = lambda batch, *args: KeyType(
        batch_size=batch.batch_size, draft_len=DRAFT, is_first_draft=False
    )
    runner.adp_own_graph = own
    runner.adp_layouts = adp_own_graph.parse_layouts(layouts, sizes) if own else []
    runner._capture_adp_layout = None
    return runner


class _Metadata:
    """An eager attention metadata: makes a fresh graph metadata per key."""

    def create_cuda_graph_metadata(self, num_sequences, is_dummy, draft_len, buffers):
        return SimpleNamespace(is_cuda_graph=True, num_sequences=num_sequences)


def _step(runner, batch, capture_layout=None):
    with runner.capture_adp_layout(capture_layout):
        padding = CUDAGraphRunner._get_padded_batch(runner, batch, Mock(), DRAFT)
        result = CUDAGraphRunner.maybe_get_cuda_graph(
            runner, batch, enable_spec_decode=False, attn_metadata=_Metadata()
        )
    return padding, result


def _run_ranks(sizes, *, own, layouts=None, runner_kwargs=None, capture_layout=None):
    """One step on ``len(sizes)`` ranks concurrently; returns per rank (padding, result,
    padded batch size, runner)."""
    n = len(sizes)
    dist = _LockstepDist(n)
    runner_kwargs = runner_kwargs or [{} for _ in range(n)]
    out = {}

    def run(rank):
        try:
            runner = _make_runner(
                dist.for_rank(rank), n, own=own, layouts=layouts, **runner_kwargs[rank]
            )
            batch = _make_batch(sizes[rank])
            padding, result = _step(runner, batch, capture_layout)
            out[rank] = (padding, result, batch.batch_size, runner)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            out[rank] = exc

    threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert not any(thread.is_alive() for thread in threads), "a rank is stuck in a collective"
    for rank in range(n):
        if isinstance(out[rank], BaseException):
            raise AssertionError(f"rank {rank} failed: {out[rank]!r}") from out[rank]
    return [out[rank] for rank in range(n)], dist


# --- the pure helpers -------------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "on", "ON", "true", "yes"])
def test_knob_on_spellings(value):
    assert adp_own_graph.enabled({adp_own_graph.KNOB: value})


@pytest.mark.parametrize("value", [None, "", "0", "off", "false", "no"])
def test_knob_off_spellings(value):
    env = {} if value is None else {adp_own_graph.KNOB: value}
    assert not adp_own_graph.enabled(env)


@pytest.mark.parametrize("value", ["maybe", "16,x", "16;24", "-8"])
def test_knob_refuses_other_values(value):
    with pytest.raises(ValueError, match=adp_own_graph.KNOB):
        adp_own_graph.enabled({adp_own_graph.KNOB: value})


@pytest.mark.parametrize(
    "value, layouts",
    [("1", ""), ("on", ""), ("24,28,32", "24,28,32"), (" 16, 24 ", "16, 24"), ("0", None)],
)
def test_knob_value_is_the_layouts(value, layouts):
    assert adp_own_graph.layouts_value({adp_own_graph.KNOB: value}) == layouts
    assert adp_own_graph.enabled({adp_own_graph.KNOB: value}) == (layouts is not None)


def test_the_knob_value_gives_the_layouts_the_layouts_knob_gave():
    # ``1`` is the largest captured size alone; a list is that list plus the largest size.
    assert adp_own_graph.parse_layouts(
        adp_own_graph.layouts_value({adp_own_graph.KNOB: "1"}), SIZES
    ) == [32]
    assert adp_own_graph.parse_layouts(
        adp_own_graph.layouts_value({adp_own_graph.KNOB: "24,28,32"}), [1, 2, 4, 8, 16, 24, 28, 32]
    ) == [24, 28, 32]


@pytest.mark.parametrize("name", sorted(adp_own_graph.RETIRED_KNOBS))
def test_retired_knobs_raise(name):
    env = {adp_own_graph.KNOB: "1", name: "24,28"}
    with pytest.raises(ValueError, match=f"{name} is retired: use TLLM_ADP_OWN_GRAPH"):
        adp_own_graph.layouts_value(env)
    assert adp_own_graph.layouts_value({adp_own_graph.KNOB: "1", name: " "}) == ""


def test_layouts_default_to_the_largest_size_and_always_hold_it():
    assert adp_own_graph.parse_layouts(None, SIZES) == [32]
    assert adp_own_graph.parse_layouts("", SIZES) == [32]
    assert adp_own_graph.parse_layouts("16, 24,24", SIZES) == [16, 24, 32]
    assert adp_own_graph.parse_layouts("32", SIZES) == [32]
    assert adp_own_graph.parse_layouts(None, []) == []


@pytest.mark.parametrize("value", ["33", "0", "x", "16,abc"])
def test_layouts_refuse_uncaptured_or_malformed_entries(value):
    with pytest.raises(ValueError, match=adp_own_graph.KNOB):
        adp_own_graph.parse_layouts(value, SIZES)


@pytest.mark.parametrize("max_size", SIZES)
def test_layout_for_is_the_smallest_layout_that_holds(max_size):
    layouts = [8, 16, 24, 32]
    layout = adp_own_graph.layout_for(max_size, layouts)
    assert layout >= max_size
    assert all(other < max_size for other in layouts if other < layout)
    assert adp_own_graph.layout_for(33, layouts) == 0


@pytest.mark.parametrize("own", SIZES)
def test_layout_counts_keep_the_own_count_and_fill_the_rest(own):
    gathered = [own * TOKENS] * 16
    for rank in (0, 7, 15):
        counts = adp_own_graph.layout_all_rank_num_tokens(gathered, rank, 32 * TOKENS)
        assert counts[rank] == own * TOKENS
        assert [c for i, c in enumerate(counts) if i != rank] == [32 * TOKENS] * 15
        assert max(counts) == 32 * TOKENS


def test_layout_counts_refuse_a_rank_larger_than_the_layout_or_outside():
    with pytest.raises(ValueError, match="more than the layout"):
        adp_own_graph.layout_all_rank_num_tokens([9 * TOKENS, 1], 0, 8 * TOKENS)
    with pytest.raises(ValueError, match="outside"):
        adp_own_graph.layout_all_rank_num_tokens([8, 8], 2, 64)


# --- the runner on N lock-step ranks ----------------------------------------------------


@pytest.mark.parametrize("sizes", [[3, 7, 26, 32], [1, 1, 1, 2], [20, 24, 28, 31], [5, 5, 5, 5]])
def test_off_pads_every_rank_to_the_largest(sizes):
    results, _ = _run_ranks(sizes, own=False)
    top = max(sizes)
    for rank, (padding, (_, _, key), padded, runner) in enumerate(results):
        assert padded == top and padding == top - sizes[rank]
        assert key == KeyType(batch_size=top, draft_len=DRAFT, is_first_draft=False)
        assert key.adp_layout_batch_size == 0
        metadata = runner.graph_metadata.get(key)
        assert metadata is None  # nothing captured here; only looked up


@pytest.mark.parametrize("sizes", [[3, 7, 26, 32], [1, 1, 1, 2], [20, 24, 28, 31], [5, 5, 5, 5]])
def test_own_pads_nothing_and_keys_carry_the_agreed_layout(sizes):
    results, _ = _run_ranks(sizes, own=True)
    for rank, (padding, (attn, _, key), padded, runner) in enumerate(results):
        assert padding == 0 and padded == sizes[rank]
        assert key.batch_size == sizes[rank]
        assert key.adp_layout_batch_size == 32
        assert getattr(attn, ADP_LAYOUT_NUM_TOKENS_ATTR) == 32 * TOKENS


@pytest.mark.parametrize(
    "sizes,layout",
    [([3, 7, 5, 2], 8), ([9, 3, 16, 1], 16), ([17, 3, 3, 3], 24), ([3, 25, 1, 1], 32)],
)
def test_own_layout_is_the_smallest_listed_one_that_holds_the_largest_rank(sizes, layout):
    results, _ = _run_ranks(sizes, own=True, layouts="8,16,24")
    for rank, (_, (attn, _, key), _, _) in enumerate(results):
        assert key.adp_layout_batch_size == layout
        assert key.batch_size == sizes[rank]
        assert getattr(attn, ADP_LAYOUT_NUM_TOKENS_ATTR) == layout * TOKENS


def test_own_pads_a_rank_only_to_its_own_captured_size():
    sizes = [3, 9, 1, 2]
    captured = [1, 2, 4, 8, 16, 32]
    results, _ = _run_ranks(sizes, own=True, runner_kwargs=[{"sizes": captured}] * 4)
    padded = [result[2] for result in results]
    assert padded == [4, 16, 1, 2]
    assert {result[1][2].adp_layout_batch_size for result in results} == {32}


def test_own_rank_that_cannot_run_a_graph_takes_every_rank_eager():
    n = 4
    dist = _LockstepDist(n)
    out = {}

    def run(rank):
        runner = _make_runner(dist.for_rank(rank), n, own=True)
        batch = _make_batch(5, num_context=1 if rank == 2 else 0)
        out[rank] = _step(runner, batch)

    threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert all(out[rank][1] == (None, None, None) for rank in range(n))


def test_own_failed_padding_on_one_rank_takes_every_rank_eager():
    # Captured sizes 1, 2, 4, 8: rank 1's 3 requests need a dummy it cannot get, so its
    # batch stays at 3, a size with no graph; no rank may replay alone.
    captured = [1, 2, 4, 8]
    kwargs = [{"sizes": captured}, {"sizes": captured, "dummy_ok": False}]
    kwargs += [{"sizes": captured}] * 2
    results, dist = _run_ranks([2, 3, 4, 8], own=True, runner_kwargs=kwargs)
    assert [result[2] for result in results] == [2, 3, 4, 8]
    assert all(result[1] == (None, None, None) for result in results)
    # Every rank entered both gathers; rank 1 told the others it cannot run.
    assert all(len(calls) == 2 for calls in dist.calls.values())
    assert dist.calls[1][1][0] is False


def test_capture_pins_the_layout_and_refuses_a_batch_it_does_not_hold():
    results, _ = _run_ranks([4, 4, 4, 4], own=True, layouts="8,16", capture_layout=16)
    assert {result[1][2].adp_layout_batch_size for result in results} == {16}
    results, _ = _run_ranks([12, 12, 12, 12], own=True, layouts="8,16", capture_layout=8)
    assert all(result[1] == (None, None, None) for result in results)


def test_capture_layouts_and_the_pin_context():
    runner = _make_runner(None, 2, own=True, layouts="8,16")
    assert runner.capture_adp_layouts() == [32, 16, 8]
    with runner.capture_adp_layout(16):
        assert runner._capture_adp_layout == 16
        with runner.capture_adp_layout(8):
            assert runner._capture_adp_layout == 8
        assert runner._capture_adp_layout == 16
    assert runner._capture_adp_layout is None
    off = _make_runner(None, 2, own=False)
    assert off.capture_adp_layouts() == [None]


def test_constructed_without_init_the_runner_is_off():
    runner = object.__new__(CUDAGraphRunner)
    assert runner.adp_own_graph is False
    assert runner.capture_adp_layouts() == [None]


@pytest.mark.parametrize("own_size", [1, 13, 32])
def test_step_counts_follow_the_metadata(own_size):
    runner = _make_runner(None, 4, own=True)
    gathered = [own_size * TOKENS, 32 * TOKENS, 5 * TOKENS, 1 * TOKENS]
    graph = SimpleNamespace(is_cuda_graph=True)
    setattr(graph, ADP_LAYOUT_NUM_TOKENS_ATTR, 32 * TOKENS)
    counts = runner.adp_all_rank_num_tokens(graph, gathered, 0)
    assert counts == [own_size * TOKENS] + [32 * TOKENS] * 3
    eager = SimpleNamespace(is_cuda_graph=False)
    assert runner.adp_all_rank_num_tokens(eager, gathered, 0) is gathered
    assert runner.adp_all_rank_num_tokens(graph, None, 0) is None


def test_reused_graph_metadata_keeps_its_layout_and_off_metadata_has_none():
    results, _ = _run_ranks([3, 30], own=True)
    attn, _, key = results[0][1]
    runner = results[0][3]
    # A captured key returns its stored metadata, layout included.
    runner.graph_metadata[key] = {"attn_metadata": attn, "spec_metadata": None}
    results_off, _ = _run_ranks([3, 30], own=False)
    attn_off = results_off[0][1][0]
    assert not hasattr(attn_off, ADP_LAYOUT_NUM_TOKENS_ATTR)
    assert getattr(attn, ADP_LAYOUT_NUM_TOKENS_ATTR) == 32 * TOKENS


def test_off_gathers_are_the_legacy_payloads():
    # The eligibility vector a rank sends is unchanged with the knob off.
    _, dist_off = _run_ranks([3, 9], own=False)
    assert dist_off.calls[0][0][:2] == [True, 3] and dist_off.calls[0][1][:2] == [True, 9]
    assert dist_off.calls[1][0][:2] == [True, 9] and dist_off.calls[1][1][:2] == [True, 9]


def test_own_sends_the_legacy_padding_payload():
    _, dist = _run_ranks([3, 9], own=True)
    assert dist.calls[0][0] == [True, 3, SampleType.FULL.value]
    assert dist.calls[1][0] == [True, 9, SampleType.FULL.value]


# --- per-rank exits after the eligibility exchange --------------------------------------


def _run_ranks_with(sizes, setup, *, layouts=None):
    """One own-size step on ``len(sizes)`` ranks after ``setup(rank, runner)``; returns per
    rank the result or the exception it raised, and the dist."""
    n = len(sizes)
    dist = _LockstepDist(n)
    out = {}

    def run(rank):
        try:
            runner = _make_runner(dist.for_rank(rank), n, own=True, layouts=layouts)
            setup(rank, runner)
            out[rank] = _step(runner, _make_batch(sizes[rank]))[1]
        except BaseException as exc:  # noqa: BLE001 - returned to the test
            out[rank] = exc

    threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert not any(thread.is_alive() for thread in threads), "a rank is stuck in a collective"
    return [out[rank] for rank in range(n)], dist


def _captured(runner, layouts, *, missing=()):
    """Mark every (size, layout) graph as captured except ``missing``; capture closed."""
    runner._capture_allowed = False
    for layout in layouts:
        for size in SIZES:
            if size <= layout and (size, layout) not in missing:
                key = KeyType(
                    batch_size=size,
                    draft_len=DRAFT,
                    is_first_draft=False,
                    adp_layout_batch_size=layout,
                )
                runner.graph_metadata[key] = {
                    "attn_metadata": SimpleNamespace(is_cuda_graph=True, size=size, layout=layout),
                    "spec_metadata": None,
                }


def test_own_captured_keys_replay_on_every_rank():
    sizes = [3, 9, 20, 32]
    results, _ = _run_ranks_with(sizes, lambda rank, runner: _captured(runner, [32]))
    for size, (attn, _, key) in zip(sizes, results):
        assert (key.batch_size, key.adp_layout_batch_size) == (size, 32)
        assert (attn.size, attn.layout) == (size, 32)


def test_own_rank_without_a_captured_key_takes_every_rank_eager():
    # Rank 1 has no graph for its own size: it must say so in the exchange, or it would
    # run its all-to-all eagerly on its real counts while the others replay on layout 32.
    def setup(rank, runner):
        _captured(runner, [32], missing={(9, 32)} if rank == 1 else ())

    results, dist = _run_ranks_with([3, 9, 20, 32], setup)
    assert all(result == (None, None, None) for result in results)
    assert all(len(calls) == 2 for calls in dist.calls.values())
    assert dist.calls[1][1][0] is False
    assert all(dist.calls[rank][1][0] is True for rank in (0, 2, 3))


def test_own_readiness_covers_every_layout_the_step_may_agree():
    # Rank 0 (b 20) has its layout-32 graph but not its layout-24 one; the group's max is
    # 20, so the step would agree layout 24 and rank 0 would miss alone.
    def setup(rank, runner):
        _captured(runner, [24, 32], missing={(20, 24)} if rank == 0 else ())

    results, dist = _run_ranks_with([20, 12, 18, 20], setup, layouts="24,32")
    assert all(result == (None, None, None) for result in results)
    assert dist.calls[0][1][0] is False


def test_own_rank_with_an_mrope_delta_to_write_takes_every_rank_eager():
    def setup(rank, runner):
        _captured(runner, [32])
        runner.config.use_mrope = True
        runner._needs_mrope_delta_cache_update = lambda request: rank == 2

    results, dist = _run_ranks_with([3, 9, 20, 32], setup)
    assert all(result == (None, None, None) for result in results)
    assert dist.calls[2][1][0] is False


def test_own_key_missing_after_an_agreed_replay_raises():
    # If the readiness check and the key ever disagree, the rank fails loudly rather than
    # running eagerly on a layout the others do not use.
    def setup(rank, runner):
        _captured(runner, [32], missing={(9, 32)})
        runner._adp_own_replay_ready = lambda *args: True

    results, _ = _run_ranks_with([9, 9], setup)
    assert all(isinstance(result, RuntimeError) for result in results)
    assert "own-size graph" in str(results[0])


def test_off_never_calls_the_own_readiness_check():
    n = 2
    dist = _LockstepDist(n)
    out = {}

    def run(rank):
        runner = _make_runner(dist.for_rank(rank), n, own=False)
        runner._adp_own_replay_ready = Mock(side_effect=AssertionError("called with the knob off"))
        out[rank] = _step(runner, _make_batch(5 + rank))[1]

    threads = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert all(out[rank][2].adp_layout_batch_size == 0 for rank in range(n))
    assert all(out[rank][2].batch_size == 6 for rank in range(n))
