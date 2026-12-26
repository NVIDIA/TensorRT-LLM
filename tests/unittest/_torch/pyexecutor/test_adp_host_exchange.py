# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-iteration attention-DP host exchanges use one int64 collective each,
and every TP rank enters the same collectives regardless of its local batch."""

import threading
import types
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock

import numpy as np
import pytest
from test_common.interface_checks import mock_target

from tensorrt_llm._torch.attention.backends.interface import GraphVariant
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb.balancer import AdaptiveMoeLoadBalancer
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner, KeyType
from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import DecoderInputPreparer
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.sampler.sampler_common import SampleType
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.speculative.interface import SpecMetadata
from tensorrt_llm.llmapi.llm_args import MoeAdaptiveLoadBalancerConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


class _LockstepDist:
    """Two TP ranks driven from two threads; every tp_allgather_int64 is a real rendezvous.

    Each call deposits the caller's vector, meets the peer at a barrier and
    returns the rows built from what both ranks actually sent. A rank that
    skips a collective, or sends a vector of a different length, breaks the
    barrier after ``timeout`` seconds instead of hanging the test.
    """

    def __init__(self, timeout=5.0):
        self.barrier = threading.Barrier(2, timeout=timeout)
        self.lock = threading.Lock()
        self.sent = {}
        self.calls = {0: [], 1: []}
        self.rows = []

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
                    rows = [dist.sent[0], dist.sent[1]]
                    if len(rows[0]) != len(rows[1]):
                        dist.barrier.abort()
                        raise AssertionError(f"ranks sent vectors of different lengths: {rows}")
                    if rank == 0:
                        dist.rows.append(rows)
                dist.barrier.wait()
                return np.array(rows, dtype=np.int64)

            tp_cp_allgather_int64 = tp_allgather_int64

        return _Proxy()


def _make_batch(num_generation, num_context=0):
    batch = ScheduledRequests()
    batch.generation_requests = [SimpleNamespace(py_request_id=i) for i in range(num_generation)]
    batch.context_requests_last_chunk = [
        SimpleNamespace(py_request_id=100 + i) for i in range(num_context)
    ]
    return batch


def _make_runner(dist, max_batch=64, dummy_ok=True, rank=0):
    runner = object.__new__(CUDAGraphRunner)
    runner.enabled = True
    runner.padding_enabled = True
    runner.max_supported_batch_size = max_batch
    runner.enable_encoder_decoder_mixed_cuda_graph = False
    runner.config = SimpleNamespace(
        enable_attention_dp=True,
        mapping=SimpleNamespace(tp_size=2, tp_rank=rank),
        dist=dist,
        batch_size=max_batch,
        use_mrope=False,
        enable_in_graph_sampling=False,
        skip_adp_count_gather=False,
    )
    runner._sample_type_resolver = None
    runner._round_up_batch_size_with_draft_len = lambda bs, draft_len: 4 if bs <= 4 else 8
    dummy = SimpleNamespace(py_request_id=-1) if dummy_ok else None
    runner._get_or_create_padding_dummy = lambda rm, draft_len: dummy
    runner._is_mixed_encoder_decoder_batch = Mock(return_value=False)
    runner.get_graph_key = Mock(return_value=None)
    return runner


def _run_iteration(runner, batch):
    padding = CUDAGraphRunner._get_padded_batch(runner, batch, Mock(), 0)
    result = CUDAGraphRunner.maybe_get_cuda_graph(
        runner, batch, enable_spec_decode=False, attn_metadata=object()
    )
    return padding, result


def _run_two_ranks(dist, batches, runner_kwargs=({}, {}), run_iteration=_run_iteration):
    """Run one iteration on both ranks concurrently; surface a hang or a rank failure."""
    results = {}

    def run(rank):
        try:
            runner = _make_runner(dist.for_rank(rank), **runner_kwargs[rank])
            results[rank] = run_iteration(runner, batches[rank])
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            results[rank] = exc

    threads = [threading.Thread(target=run, args=(rank,), daemon=True) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads), "a rank is stuck in a collective"
    for rank in (0, 1):
        if isinstance(results[rank], BaseException):
            raise AssertionError(f"rank {rank} failed: {repr(results[rank])}") from results[rank]
    return results[0], results[1]


_FULL = SampleType.FULL.value


@pytest.mark.parametrize(
    "variant", ["same", "missing_capture", "tokens", "tier", "kv_regime", "packed_split", "pard"]
)
def test_agreed_replay_counts_skip_one_collective_and_are_consumed(variant: str) -> None:
    dist = _LockstepDist()

    def iteration(runner: CUDAGraphRunner, batch: ScheduledRequests) -> tuple:
        rank = runner.config.mapping.tp_rank
        runtime_draft_len = (
            4 if variant == "pard" else 2 if rank == 1 and variant == "tokens" else 1
        )
        tokens_per_step = 2 * runtime_draft_len if variant == "pard" else runtime_draft_len + 1
        key = KeyType(
            batch_size=4,
            draft_len=tokens_per_step - 1,
            sample_type=SampleType.FULL if rank == 1 and variant == "tier" else SampleType.FAST,
            variants=(
                16384 if rank == 1 and variant == "kv_regime" else 8192,
                int(rank == 1 and variant == "packed_split"),
            ),
        )
        for request in batch.generation_requests:
            request.py_draft_tokens = [1] * key.draft_len
        tokens = 4 * (key.draft_len + 1)
        runner.config.skip_adp_count_gather = True
        runner.config.enable_in_graph_sampling = True
        runner.config.sampling_variants = None
        runner._capture_allowed = False
        runner._capture_sample_type = None
        runner._capture_variants = (None, None)
        runner.supported_batch_sizes = [4]
        runner.max_beam_width = 1
        runner._sample_type_resolver = Mock(return_value=key.sample_type)
        # Each shape has one value of a variant, which a step takes without measuring its KV.
        runner.graph_variants = tuple(
            GraphVariant(
                name=name,
                values=Mock(return_value=(value,)),
                of_step=Mock(),
                replayable=lambda value, captured: value,
            )
            for name, value in zip(("kv_regime", "packed_split"), key.variants)
        )
        runner._can_run_cuda_graph_batch = lambda _: True
        runner._get_seq_len_mode = Mock(return_value=False)
        runner.get_graph_key = types.MethodType(CUDAGraphRunner.get_graph_key, runner)
        attention = SimpleNamespace(
            is_cuda_graph=True,
            get_adp_token_counts=lambda: [tokens],
            set_adp_token_counts=lambda columns: columns[0],
        )
        spec = SpecMetadata(
            max_num_requests=4,
            max_draft_len=runtime_draft_len,
            max_total_draft_tokens=key.draft_len,
            seq_lens=[key.draft_len + 1] * 4,
            num_tokens=tokens,
            num_generations=4,
            runtime_draft_len=runtime_draft_len,
            runtime_tokens_per_gen_step=tokens_per_step,
        )
        runner.graph_metadata = (
            {}
            if rank == 1 and variant == "missing_capture"
            else {key: {"attn_metadata": attention, "spec_metadata": spec}}
        )
        runner.maybe_get_cuda_graph(
            batch, enable_spec_decode=True, attn_metadata=attention, spec_metadata=spec
        )
        runner._sample_type_resolver.assert_called_once()
        for graph_variant in runner.graph_variants:
            graph_variant.values.assert_called_once()
        inputs = SimpleNamespace(
            _config=runner.config,
            mapping=Mapping(world_size=2, tp_size=2, rank=rank, enable_attention_dp=True),
            dist=runner.config.dist,
            cuda_graph_runner=runner,
        )
        prepare = DecoderInputPreparer._get_all_rank_num_tokens_and_spec_counts
        first = prepare(inputs, attention, spec)
        assert len(dist.calls[rank]) == (1 if variant in ("same", "pard") else 2)
        # Without another negotiation, the consumed agreement cannot skip this exchange.
        second = prepare(inputs, attention, spec)
        return first, second

    results = _run_two_ranks(
        dist,
        (_make_batch(4), _make_batch(4)),
        runner_kwargs=({"rank": 0}, {"rank": 1}),
        run_iteration=iteration,
    )

    counts = [32, 32] if variant == "pard" else [8, 12] if variant == "tokens" else [8, 8]
    draft_lens = [4, 4] if variant == "pard" else [1, 2] if variant == "tokens" else [1, 1]
    expected = (counts, [counts, [4, 4], [4, 4], draft_lens])
    assert results == ((expected, expected), (expected, expected))
    for calls in dist.calls.values():
        assert len(calls) == (2 if variant in ("same", "pard") else 3)
        assert len(calls[-1]) == 5


def _context_preparer(dist, rank, runner=None):
    """An aggregated server's decoder input preparer whose count exchange carries the context
    requests of every rank (adaptive EPLB, ``gathers_step_contexts``)."""
    preparer = object.__new__(DecoderInputPreparer)
    preparer._config = SimpleNamespace(enable_attention_dp=True)
    preparer.mapping = Mapping(world_size=2, tp_size=2, rank=rank, enable_attention_dp=True)
    preparer.dist = dist
    preparer.cuda_graph_runner = runner
    preparer.gathers_step_contexts = True
    preparer.step_contexts = None
    return preparer


def _context_balancer(rank):
    config = MoeAdaptiveLoadBalancerConfig(num_slots=16)
    config.setup(ep_rank=rank, ep_size=2)
    return AdaptiveMoeLoadBalancer(ep_rank=rank, ep_size=2, config=config, mapping=None)


_SPEC_ATTENTION = SimpleNamespace(
    get_adp_token_counts=lambda: [4], set_adp_token_counts=lambda columns: columns[0]
)
_SPEC = SimpleNamespace(
    dp_num_tokens=lambda: 4,
    seq_lens=[2, 2],
    num_generations=2,
    runtime_draft_len=1,
    runtime_tokens_per_gen_step=2,
)


@pytest.mark.parametrize("peer", ["eager", "promoted"])
def test_a_speculative_step_tells_every_rank_of_a_peers_context_request(peer):
    """On an aggregated server the speculative count exchange carries one more column, each rank's
    context requests, a final one-token context promoted into a decode graph included. When only
    the peer runs one, both ranks leave the step uncounted; the next generation-only step counts
    again on both. One collective per step, of the same width on both ranks."""
    dist = _LockstepDist()
    peer_step = (1, 0) if peer == "eager" else (0, 1)  # its forward's contexts, promoted ones
    steps = [((0, 0), peer_step), ((0, 0), (0, 0))]

    def iteration(runner, batch):
        rank = runner.config.mapping.tp_rank
        preparer = _context_preparer(dist.for_rank(rank), rank)
        balancer = _context_balancer(rank)
        seen = []
        for step in steps:
            contexts, promoted = step[rank]
            balancer.observe_scheduled_batch(
                2, not (contexts or promoted), False, lambda start, stop: (0, 0, 0)
            )
            preparer.step_contexts, preparer.promoted_contexts = None, promoted
            _, spec_counts = preparer._get_all_rank_num_tokens_and_spec_counts(
                _SPEC_ATTENTION, _SPEC, preparer._step_context_count(contexts)
            )
            balancer.observe_step_contexts(preparer.step_contexts, promoted=promoted)
            seen.append((preparer.step_contexts, len(spec_counts), balancer.recording))
        return seen

    results = _run_two_ranks(dist, (None, None), ({"rank": 0}, {"rank": 1}), iteration)
    assert results[0] == results[1] == [([0, 1], 4, False), ([0, 0], 4, True)]
    for calls in dist.calls.values():
        assert [len(call) for call in calls] == [6, 6]


def test_an_agreed_speculative_replay_runs_no_context_request_on_any_rank():
    """An agreed uniform replay skips the exchange: no rank runs a context request in it (a batch
    with a promoted context has no replay key), so every rank's count is zero."""
    key = SimpleNamespace(batch_size=2, draft_len=1)
    runner = SimpleNamespace(
        take_agreed_replay_key=lambda metadata: key, graph_num_tokens=lambda k: 4
    )
    dist = SimpleNamespace(tp_cp_allgather_int64=Mock())
    preparer = _context_preparer(dist, 0, runner)
    preparer.promoted_contexts = 0
    _, spec_counts = preparer._get_all_rank_num_tokens_and_spec_counts(
        _SPEC_ATTENTION, _SPEC, preparer._step_context_count(0)
    )
    dist.tp_cp_allgather_int64.assert_not_called()
    assert preparer.step_contexts == [0, 0] and spec_counts == [[4, 4], [2, 2], [2, 2], [1, 1]]


def _assert_payload_types(dist):
    """The gathered vector is [can_run_cuda_graph, batch_size, sample_type]:
    a bool and two ints, on both ranks."""
    for calls in dist.calls.values():
        for flag, size, tier in calls:
            assert type(flag) is bool and type(size) is int and type(tier) is int


def test_pad_batch_pads_to_the_largest_eligible_rank():
    dist = _LockstepDist()
    batch0, batch1 = _make_batch(3), _make_batch(4)

    (padding0, _), (padding1, _) = _run_two_ranks(dist, (batch0, batch1))

    assert (padding0, padding1) == (1, 0)
    assert (batch0.batch_size, batch1.batch_size) == (4, 4)
    assert dist.calls[0] == [[True, 3, _FULL], [True, 4, _FULL]]
    assert dist.calls[1] == [[True, 4, _FULL], [True, 4, _FULL]]
    assert dist.rows == [
        [[True, 3, _FULL], [True, 4, _FULL]],
        [[True, 4, _FULL], [True, 4, _FULL]],
    ]
    _assert_payload_types(dist)


def test_ineligible_peer_does_not_skip_any_collective():
    # Rank 1 still has a context request, so only rank 0 pads its batch;
    # both ranks must still enter the pad and graph-lookup gathers.
    dist = _LockstepDist()
    batch0, batch1 = _make_batch(3), _make_batch(1, num_context=1)

    (padding0, result0), (padding1, result1) = _run_two_ranks(dist, (batch0, batch1))

    assert (padding0, padding1) == (1, 0)
    assert result0 == result1 == (None, None, None)
    assert dist.calls[0] == [[True, 3, _FULL], [True, 4, _FULL]]
    assert dist.calls[1] == [[False, 2, _FULL], [False, 2, _FULL]]
    _assert_payload_types(dist)


def test_local_padding_dummy_failure_does_not_skip_any_collective():
    dist = _LockstepDist()
    batch0, batch1 = _make_batch(3), _make_batch(4)

    (padding0, result0), (padding1, result1) = _run_two_ranks(
        dist, (batch0, batch1), runner_kwargs=({"dummy_ok": False}, {})
    )

    assert (padding0, padding1) == (0, 0)
    assert result0 == result1 == (None, None, None)
    assert dist.calls[0] == [[True, 3, _FULL], [True, 3, _FULL]]
    assert dist.calls[1] == [[True, 4, _FULL], [True, 4, _FULL]]
    _assert_payload_types(dist)


def test_lockstep_fake_fails_fast_when_a_rank_skips_a_collective():
    dist = _LockstepDist(timeout=1.0)
    rank0, rank1 = dist.for_rank(0), dist.for_rank(1)
    errors = {}

    def run(rank, proxy, count):
        try:
            for _ in range(count):
                proxy.tp_allgather_int64([1, 2])
        except threading.BrokenBarrierError as exc:
            errors[rank] = exc

    threads = [
        threading.Thread(target=run, args=(0, rank0, 2), daemon=True),
        threading.Thread(target=run, args=(1, rank1, 1), daemon=True),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert 0 in errors, "the rank left alone in the collective must not hang"
    assert dist.rows == [[[1, 2], [1, 2]]]


def test_can_queue_gathers_only_the_batch_size():
    """Votes on the batch size alone, over TP x CP; one empty rank vetoes the forward."""
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = True
    executor.active_requests = []
    executor.iter_counter = 0
    executor.speculation_permanently_disabled = False
    executor.model_engine = SimpleNamespace(_dspark_confidence_enabled=False)
    executor.dist = SimpleNamespace(
        tp_size=2,
        cp_size=1,
        tp_rank=0,
        tp_cp_allgather_int64=Mock(
            side_effect=mock_target(
                "tensorrt_llm._torch.distributed.communicator:Distributed.tp_cp_allgather_int64",
                bound=True,
            )(lambda values: DEFAULT),
            return_value=np.array([[2], [0]]),
        ),
    )

    can_queue, this_rank = PyExecutor._can_queue(executor, types.SimpleNamespace(batch_size=2))

    executor.dist.tp_cp_allgather_int64.assert_called_once_with([2])
    assert can_queue is False and this_rank is True


@pytest.mark.parametrize("batch_size", [1, 0], ids=["padded_cp_rank", "empty_cp_rank"])
def test_can_queue_this_rank_is_shared_by_the_cp_peers_of_a_dp_rank(batch_size):
    """Under helix one CP rank can pad a dummy its peer could not allocate. The
    vote fails for both, and both defer the previous batch together."""
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = True
    executor.active_requests = []
    executor.iter_counter = 0
    executor.speculation_permanently_disabled = False
    executor.model_engine = SimpleNamespace(_dspark_confidence_enabled=False)
    # tp1 x cp2: rows are this DP rank's two CP ranks.
    executor.dist = SimpleNamespace(
        tp_size=1,
        cp_size=2,
        tp_rank=0,
        tp_cp_allgather_int64=Mock(
            side_effect=mock_target(
                "tensorrt_llm._torch.distributed.communicator:Distributed.tp_cp_allgather_int64",
                bound=True,
            )(lambda values: DEFAULT),
            return_value=np.array([[1], [0]]),
        ),
    )

    can_queue, this_rank = PyExecutor._can_queue(
        executor, types.SimpleNamespace(batch_size=batch_size)
    )

    assert can_queue is False and this_rank is True


class _ObjectPathDist(Distributed):
    """Minimal backend without buffer collectives: exercises the defaults."""

    def __init__(self, mapping, peers):
        super().__init__(mapping)
        self.peers = peers

    @property
    def local_world_size(self):
        return len(self.peers)

    def barrier(self):
        pass

    def tp_barrier(self):
        pass

    @mock_target("tensorrt_llm._torch.distributed.communicator:Distributed.broadcast")
    def broadcast(self, obj, root=0, prefer_cpu=False):
        return obj

    def allgather(self, obj, root=0):
        return [obj] * len(self.peers)

    def allreduce(self, obj, op=None):
        return obj

    def tp_allreduce(self, obj, op=None):
        return obj

    @mock_target("tensorrt_llm._torch.distributed.communicator:Distributed.tp_broadcast")
    def tp_broadcast(self, obj, root=0, **kwargs):
        return obj

    @mock_target("tensorrt_llm._torch.distributed.communicator:Distributed.cp_broadcast")
    def cp_broadcast(self, obj, root=0, **kwargs):
        return obj

    @mock_target("tensorrt_llm._torch.distributed.communicator:Distributed.tp_allgather")
    def tp_allgather(self, obj, *, small_payload=False):
        return [list(p) for p in self.peers]

    @mock_target("tensorrt_llm._torch.distributed.communicator:Distributed.cp_allgather")
    def cp_allgather(self, obj, *, small_payload=False):
        return [obj]


def test_default_int64_helpers_route_through_object_paths():
    mapping = Mapping(world_size=2, rank=0, tp_size=2)
    dist = _ObjectPathDist(mapping, peers=[[5, 6], [7, 8]])

    rows = dist.tp_allgather_int64([5, 6])
    assert rows.dtype == np.int64 and rows.tolist() == [[5, 6], [7, 8]]
    assert dist.tp_cp_allgather_int64([5, 6]).tolist() == [[5, 6], [7, 8]]
    assert dist.broadcast_int64([3]).tolist() == [3]
    assert dist.tp_cp_broadcast_int64([4, 5]).tolist() == [4, 5]
