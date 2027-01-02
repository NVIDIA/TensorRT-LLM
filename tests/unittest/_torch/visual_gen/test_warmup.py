# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for VisualGen warmup configuration, plan resolution, and shape validation."""

import contextlib
import inspect
import weakref
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import ValidationError

import tensorrt_llm._torch.visual_gen.cuda_graph_runner as graph_runner_module
import tensorrt_llm._torch.visual_gen.pipeline as pipeline_module
from tensorrt_llm._torch.visual_gen.cuda_graph_runner import (
    BlockCUDAGraphRunner,
    CUDAGraphRunner,
    CUDAGraphRunnerConfig,
    ModelForwardContext,
    SharedGraphPool,
)
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransportUnrecoverableError
from tensorrt_llm._torch.visual_gen.parallel.symm_mem_pool import SymmMemAllocationError
from tensorrt_llm._torch.visual_gen.pipeline import BasePipeline
from tensorrt_llm._torch.visual_gen.quantization.transformer_quant_dispatcher import (
    TransformerQuantDispatcher,
    TransformerQuantSchedule,
)
from tensorrt_llm.functional import AllReduceStrategy
from tensorrt_llm.visual_gen.args import CompilationConfig, VisualGenArgs


@pytest.mark.parametrize("shared_pool", [False, True])
@pytest.mark.parametrize("fail_warmup", [False, True])
def test_graph_capture_warmups_discard_outputs(
    monkeypatch, fail_warmup: bool, shared_pool: bool
) -> None:
    discarded = []
    events = []
    caller_stream = MagicMock()
    capture_stream = MagicMock()
    current_stream = caller_stream
    caller_stream.wait_stream.side_effect = lambda other: events.append(("caller_wait", other))
    capture_stream.wait_stream.side_effect = lambda other: events.append(("capture_wait", other))

    @contextlib.contextmanager
    def stream_scope(stream):
        nonlocal current_stream
        previous = current_stream
        current_stream = stream
        try:
            yield
        finally:
            current_stream = previous

    @contextlib.contextmanager
    def discard(inputs):
        discarded.append(inputs)
        yield

    @contextlib.contextmanager
    def capture(graph, pool, *, stream):
        assert stream is capture_stream
        events.append(("capture", stream))
        with stream_scope(stream):
            yield

    def forward(marker):
        assert current_stream is capture_stream
        events.append(("forward", marker))
        if fail_warmup:
            raise ValueError("warmup failed")
        return marker

    monkeypatch.setattr(graph_runner_module, "discard_nccl_window_tensor_outputs", discard)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "CUDAGraph", MagicMock)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "current_stream", lambda: current_stream)
    create_stream = MagicMock(return_value=capture_stream)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "Stream", create_stream)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "stream", stream_scope)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "graph_pool_handle", lambda: (1, 2))
    monkeypatch.setattr(graph_runner_module, "nccl_window_graph_capture", capture)
    monkeypatch.setattr(graph_runner_module.gc, "collect", lambda: None)

    pool = SharedGraphPool() if shared_pool else None
    config = CUDAGraphRunnerConfig(use_cuda_graph=True)
    runner = CUDAGraphRunner(config, shared_pool=pool)
    if fail_warmup:
        with pytest.raises(ValueError, match="warmup failed"):
            runner.capture((), forward, (1,), {})
    else:
        runner.capture((), forward, (1,), {})

    warmup_count = 1 if fail_warmup else runner.WARMUP_STEPS
    expected = [("capture_wait", caller_stream)]
    expected += [("forward", 1)] * warmup_count
    expected += [("caller_wait", capture_stream)]
    if not fail_warmup:
        expected += [("capture", capture_stream), ("forward", 1)]
    assert events == expected
    assert current_stream is caller_stream
    assert len(discarded) == warmup_count

    if not fail_warmup:
        # Another block in the same pool must reuse the warmed stream, rather
        # than allocate another stream-keyed native communication workspace.
        next_runner = CUDAGraphRunner(config, shared_pool=pool) if shared_pool else runner
        next_runner.capture((), forward, (1,), {})
        assert events == expected * 2
    create_stream.assert_called_once_with()


def _mock_cuda_capture(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(capturing=False)

    @contextlib.contextmanager
    def capture(*_args: object, **_kwargs: object) -> Iterator[None]:
        state.capturing = True
        try:
            yield
        finally:
            state.capturing = False

    monkeypatch.setattr(graph_runner_module.torch.cuda, "CUDAGraph", MagicMock)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "current_stream", MagicMock())
    monkeypatch.setattr(graph_runner_module.torch.cuda, "Stream", MagicMock())
    monkeypatch.setattr(
        graph_runner_module.torch.cuda, "stream", lambda _stream: contextlib.nullcontext()
    )
    monkeypatch.setattr(graph_runner_module.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(graph_runner_module.torch.cuda, "graph_pool_handle", lambda: (1, 2))
    monkeypatch.setattr(graph_runner_module, "nccl_window_graph_capture", capture)
    monkeypatch.setattr(graph_runner_module.gc, "collect", lambda: None)
    state.capture = capture
    return state


@pytest.mark.cpu_only
def test_ce_replay_hook_rejects_registration_after_graph_capture() -> None:
    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    original_hook = MagicMock()
    runner.set_ce_replay_hook(original_hook)
    runner.graphs[()] = MagicMock()

    with pytest.raises(RuntimeError, match="before graph capture"):
        runner.set_ce_replay_hook(lambda: None, use_counts=lambda: {})

    assert runner._ce_replay_hook is original_hook
    assert runner._ce_use_counts is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("runner_kind", ("standard", "block", "ltx2"))
def test_ce_replay_tracks_only_exchanges_used_by_capture_key(
    monkeypatch: pytest.MonkeyPatch, runner_kind: str
) -> None:
    """A native graph and warmup calls cannot inherit another key's CE handoff."""
    state = _mock_cuda_capture(monkeypatch)
    context = pipeline_module._PipelineUlyssesCEContext(torch.device("cpu"))
    exchanges = [MagicMock(ce_use_count=0), MagicMock(ce_use_count=0)]
    context._exchanges = {object(): exchange for exchange in exchanges}

    def forward(value: torch.Tensor, plan: str) -> torch.Tensor:
        if state.capturing and plan in ("ce_first", "ce_second"):
            assert graph_runner_module.in_cuda_graph_runner_scope()
        if plan == "ce_first" or (plan == "native" and not state.capturing):
            exchanges[0].ce_use_count += 1
        if plan == "ce_second":
            exchanges[1].ce_use_count += 1
        return value + 1

    if runner_kind == "block":
        runner = BlockCUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True),
            inspect.signature(forward),
            weakref.WeakValueDictionary(),
            ModelForwardContext(),
        )
    elif runner_kind == "ltx2":
        import tensorrt_llm._torch.visual_gen.models.ltx2.pipeline_ltx2 as ltx2_module

        monkeypatch.setattr(ltx2_module, "nccl_window_graph_capture", state.capture)
        runner = ltx2_module._LTX2CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    else:
        runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    if runner_kind != "block":
        runner.register_extra_key_fn("plan", lambda value, plan: plan)
    runner.set_ce_replay_hook(context.before_graph_replay, use_counts=context.ce_use_counts)
    wrapped = runner.wrap(forward)
    value = torch.tensor(1)

    wrapped(value, "ce_first")
    assert exchanges[0].before_graph_replay.call_count == 1
    assert exchanges[1].before_graph_replay.call_count == 0
    wrapped(value, "native")
    assert exchanges[0].before_graph_replay.call_count == 1
    assert exchanges[1].before_graph_replay.call_count == 0
    wrapped(value, "ce_second")
    assert exchanges[0].before_graph_replay.call_count == 1
    assert exchanges[1].before_graph_replay.call_count == 1
    wrapped(value, "ce_first")
    assert exchanges[0].before_graph_replay.call_count == 2
    assert exchanges[1].before_graph_replay.call_count == 1

    assert len(runner._graph_ce_exchanges) == 3
    runner.clear()
    assert not runner._graph_ce_exchanges


@pytest.mark.cpu_only
def test_cleanup_releases_distinct_nccl_window_graph_owners_after_graph_reset(monkeypatch):
    class FakeCUDAGraph:
        def __init__(self):
            self.was_reset = False

        def reset(self):
            self.was_reset = True

    first_pool = (1, 2)
    second_pool = (3, 4)
    graphs = [FakeCUDAGraph(), FakeCUDAGraph(), FakeCUDAGraph()]
    runners = {}
    for name, graph, pool in (
        ("first", graphs[0], first_pool),
        ("second", graphs[1], first_pool),
        ("third", graphs[2], second_pool),
    ):
        runner = CUDAGraphRunner(
            CUDAGraphRunnerConfig(use_cuda_graph=True, cuda_graph_mem_pool=pool)
        )
        runner.graphs = {"decode": graph}
        runners[name] = runner

    pipeline = object.__new__(BasePipeline)
    torch.nn.Module.__init__(pipeline)
    schedule = TransformerQuantSchedule(linear=frozenset({1}))
    dispatcher = TransformerQuantDispatcher(schedule)
    for ignored in (False, True):
        model = torch.nn.Module()
        model.sharder = MagicMock()
        dispatcher.add(ignored, model)
    pipeline.transformer = dispatcher.select(1)
    pipeline._transformer_quant_dispatchers = torch.nn.ModuleDict({"transformer": dispatcher})
    pipeline._profiler = MagicMock()
    pipeline.offloader = MagicMock()
    pipeline._cuda_graph_runners = runners
    pipeline._ulysses_ce_context = MagicMock()
    released_pools = []

    def close_ce() -> None:
        assert all(graph.was_reset for graph in graphs)
        assert len(released_pools) == 2

    pipeline._clear_attention_metadata_caches = MagicMock(side_effect=close_ce)

    def close_ce_after_metadata() -> None:
        close_ce()
        pipeline._clear_attention_metadata_caches.assert_called_once_with()

    pipeline._ulysses_ce_context.close.side_effect = close_ce_after_metadata
    for _, model in dispatcher.models():
        model.sharder.close.side_effect = close_ce_after_metadata

    def release_graph_pool(graph_pool):
        assert all(graph.was_reset for graph in graphs)
        assert all(not runner.graphs for runner in runners.values())
        released_pools.append(graph_pool)

    monkeypatch.setattr(
        pipeline_module,
        "release_nccl_window_graph_owner",
        release_graph_pool,
    )

    pipeline.cleanup()

    pipeline._profiler.close_window.assert_called_once_with()
    pipeline._clear_attention_metadata_caches.assert_called_once_with()
    assert set(released_pools) == {first_pool, second_pool}
    assert len(released_pools) == 2
    assert all(runner.memory_pool is None for runner in runners.values())
    pipeline._ulysses_ce_context.close.assert_called_once_with()
    for _, model in dispatcher.models():
        model.sharder.close.assert_called_once_with()


@pytest.mark.cpu_only
def test_cleanup_releases_async_ulysses_ops_after_graph_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.visual_gen.attention.backends import parallel as parallel_module

    events: list[str] = []
    fake_pg_1 = object()
    fake_pg_2 = object()

    fake_backend_1 = object.__new__(parallel_module.UlyssesAttention)
    fake_backend_1._pg_boxed = fake_pg_1

    fake_backend_2 = object.__new__(parallel_module.UlyssesAttention)
    fake_backend_2._pg_boxed = fake_pg_2

    class _Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._attn = fake_backend_1
            self._attn_stage2 = fake_backend_2

    class _FakeGraph:
        def reset(self) -> None:
            events.append("reset_graph")

    runner = CUDAGraphRunner(CUDAGraphRunnerConfig(use_cuda_graph=True))
    runner.graphs = {"step": _FakeGraph()}

    pipeline = object.__new__(BasePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.block = _Block()
    pipeline.transformer = torch.nn.Module()
    pipeline.transformer.sharder = SimpleNamespace(close=lambda: events.append("close_ce"))
    pipeline._device = torch.device("cuda", 0)
    pipeline._profiler = MagicMock()
    pipeline.offloader = MagicMock()
    pipeline._cuda_graph_runners = {"transformer": runner}
    pipeline._ulysses_ce_context = None

    released: list[object] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: events.append("sync_device"))
    monkeypatch.setattr(
        parallel_module,
        "release_async_ulysses_op",
        lambda pg: (events.append("release_op"), released.append(pg)),
    )

    pipeline.cleanup()

    assert released == [fake_pg_1, fake_pg_2]
    assert events[0] == "reset_graph"
    assert events.index("reset_graph") < events.index("close_ce") < events.index("release_op")
    assert events.index("sync_device") < events.index("release_op")


@pytest.mark.cpu_only
def test_ce_context_reuses_one_exchange_per_group_and_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tensorrt_llm._torch.visual_gen.ulysses_ce_context as ce_module

    create = MagicMock(side_effect=lambda group, device, plan: MagicMock(plan=plan))
    monkeypatch.setattr(ce_module, "HeadChunkedUlysses", create)
    group = object()
    first = pipeline_module._PipelineUlyssesCEContext(torch.device("cpu"))
    second = pipeline_module._PipelineUlyssesCEContext(torch.device("cpu"))

    exchange = first.get_exchange(group, "auto")
    assert first.get_exchange(group, "auto") is exchange
    assert second.get_exchange(group, "auto") is not exchange
    with pytest.raises(ValueError, match="different CE head plans"):
        first.get_exchange(group, "whole")

    first.prepare()
    exchange.prepare.assert_called_once_with()
    exchange.transport = object()
    assert first.needs_eager_warmup
    exchange.transport = None
    assert not first.needs_eager_warmup
    first.close()
    exchange.close.assert_called_once_with()
    second.get_exchange(group, "auto").close.assert_not_called()


@pytest.mark.cpu_only
def test_ce_use_count_includes_acquire_and_managed_graph_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses

    exchange = object.__new__(HeadChunkedUlysses)
    exchange._prepared = True
    exchange._closed = False
    exchange._captured = False
    exchange._last_stream = None
    exchange.size = 2
    exchange.ce_use_count = 0
    exchange.unavailable_reason = None
    exchange.transport = SimpleNamespace(
        interrupted=False,
        can_start_boundary=True,
        pool=SimpleNamespace(reserved=True, slot_nbytes=1024, channels=3),
    )
    monkeypatch.setattr(exchange, "_handoff_stream", lambda: None)
    q = torch.empty((1, 2, 2, 4), dtype=torch.bfloat16)

    assert exchange.acquire(q, (1,), capturing=False) is exchange.transport
    assert exchange.ce_use_count == 1
    exchange.finish(capturing=True)
    exchange.before_graph_replay()
    assert exchange.ce_use_count == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("reserve_error", "fatal"),
    (
        (SymmMemAllocationError("agreed allocation failure"), False),
        (RuntimeError("local reservation failure"), True),
    ),
)
def test_ce_reservation_failure_classification(
    monkeypatch: pytest.MonkeyPatch, reserve_error: Exception, fatal: bool
) -> None:
    from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses

    transport = SimpleNamespace(
        interrupted=False,
        pool=SimpleNamespace(
            reserved=False,
            slot_nbytes=0,
            reserve=MagicMock(side_effect=reserve_error),
        ),
        close=MagicMock(),
    )
    exchange = object.__new__(HeadChunkedUlysses)
    exchange._prepared = True
    exchange._closed = False
    exchange._captured = False
    exchange.size = 2
    exchange.sm_count = 1
    exchange.ce_use_count = 0
    exchange.unavailable_reason = None
    exchange.transport = transport
    monkeypatch.setattr(exchange, "_handoff_stream", lambda: None)
    q = torch.empty((1, 2, 2, 4), dtype=torch.bfloat16)

    if fatal:
        with pytest.raises(
            CeTransportUnrecoverableError, match="restart the process group"
        ) as error:
            exchange.acquire(q, (1,), capturing=False)
        assert error.value.__cause__ is reserve_error
        assert exchange.transport is transport
        transport.close.assert_not_called()
    else:
        assert exchange.acquire(q, (1,), capturing=False) is None
        assert exchange.unavailable_reason == f"symmetric-memory allocation failed: {reserve_error}"
        assert exchange.transport is None
        transport.close.assert_called_once_with()
    assert exchange.ce_use_count == 0


@pytest.mark.cpu_only
def test_ce_stream_handoff_cuda_failure_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses

    exchange = object.__new__(HeadChunkedUlysses)
    exchange.device = torch.device("cpu")
    exchange._last_stream = None

    def fail_current_stream(*_: object) -> None:
        raise RuntimeError("deferred CUDA trap")

    monkeypatch.setattr(torch.cuda, "current_stream", fail_current_stream)
    with pytest.raises(CeTransportUnrecoverableError, match="restart the process group") as error:
        exchange._handoff_stream()
    assert isinstance(error.value.__cause__, RuntimeError)


@pytest.mark.cpu_only
def test_ulysses_ce_pre_boundary_oom_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib
    import sys
    from types import ModuleType

    ce_module = importlib.import_module(
        "tensorrt_llm._torch.visual_gen.parallel.ulysses_ce_exchange"
    )
    cuda = ModuleType("cuda")
    bindings = ModuleType("cuda.bindings")
    bindings.runtime = ModuleType("cuda.bindings.runtime")
    cuda.bindings = bindings
    monkeypatch.setitem(sys.modules, "cuda", cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", bindings)
    monkeypatch.setattr(ce_module.torch.cuda, "current_stream", lambda *_: object())

    def out_of_memory(_: torch.Tensor) -> torch.Tensor:
        raise torch.OutOfMemoryError("head-contiguous allocation failed")

    monkeypatch.setattr(ce_module, "_head_contiguous", out_of_memory)
    pool = SimpleNamespace(
        world_size=2,
        rank=0,
        device=torch.device("cpu"),
        reserved=True,
        slot_nbytes=128,
        channels=3,
        peer_slot=lambda *_: torch.empty(128, dtype=torch.uint8),
    )
    transport = SimpleNamespace(pool=pool, peers=(1,), interrupted=False, recover=MagicMock())
    q = torch.empty((1, 2, 4, 2), dtype=torch.bfloat16)
    with pytest.raises(CeTransportUnrecoverableError, match="restart the process group") as error:
        ce_module.ulysses_ce_exchange(transport, q, q, q, (2,), lambda **_: q, heads_first=False)
    assert isinstance(error.value.__cause__, torch.OutOfMemoryError)
    transport.recover.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("heads", "groups", "reserved", "message"),
    (
        (3, (1,), True, "must be divisible"),
        (4, (1,), True, "must be positive and sum"),
        (4, (2,), False, "must be reserved"),
    ),
)
def test_ulysses_ce_pre_send_validation_preserves_value_error(
    heads: int, groups: tuple[int, ...], reserved: bool, message: str
) -> None:
    from tensorrt_llm._torch.visual_gen.parallel.ulysses_ce_exchange import ulysses_ce_exchange

    pool = SimpleNamespace(world_size=2, rank=0, reserved=reserved, slot_nbytes=128, channels=3)
    transport = SimpleNamespace(pool=pool, interrupted=False, push=MagicMock())
    q = torch.empty((1, 2, heads, 2), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=message):
        ulysses_ce_exchange(transport, q, q, q, groups, lambda **_: q, heads_first=False)
    transport.push.assert_not_called()


@pytest.mark.cpu_only
def test_ulysses_ce_value_error_after_boundary_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    ce_module = importlib.import_module(
        "tensorrt_llm._torch.visual_gen.parallel.ulysses_ce_exchange"
    )

    transport = SimpleNamespace(interrupted=False)
    failure = ValueError("attention rejected a head group")

    def fail_after_boundary(*_args: object, **_kwargs: object) -> None:
        transport.interrupted = True
        raise failure

    monkeypatch.setattr(ce_module, "_ulysses_ce_exchange", fail_after_boundary)
    q = torch.empty((1, 2, 4, 2), dtype=torch.bfloat16)
    with pytest.raises(CeTransportUnrecoverableError, match="restart the process group") as error:
        ce_module.ulysses_ce_exchange(transport, q, q, q, (2,), lambda **_: q, heads_first=False)
    assert error.value.__cause__ is failure


@pytest.mark.cpu_only
def test_post_load_weights_prepares_ce_after_transformer() -> None:
    events = []
    pipeline = object.__new__(BasePipeline)
    pipeline.transformer = MagicMock()
    pipeline._ulysses_ce_context = MagicMock()
    pipeline.transformer.post_load_weights.side_effect = lambda: events.append("transformer")
    pipeline._ulysses_ce_context.prepare.side_effect = lambda: events.append("ce_prepare")

    pipeline.post_load_weights()

    assert events == ["transformer", "ce_prepare"]


@pytest.mark.cpu_only
def test_ce_node_id_uses_physical_host_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import tensorrt_llm._torch.visual_gen.ulysses_ce_context as ce_module

    boot_id = tmp_path / "boot_id"
    boot_id.write_text("d8e8a004-1152-4cb0-a77f-4cd893640152\n")
    monkeypatch.setattr(ce_module, "_BOOT_ID_PATH", boot_id)
    monkeypatch.setenv("GROUP_RANK", "7")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("SLURM_NODEID", raising=False)
    assert ce_module._local_node_id() == "boot:d8e8a004-1152-4cb0-a77f-4cd893640152"

    monkeypatch.setenv("SLURM_NODEID", "3")
    assert ce_module._local_node_id() == "boot:d8e8a004-1152-4cb0-a77f-4cd893640152"
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    assert ce_module._local_node_id() == "slurm:42:3"
    boot_id.unlink()
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(OSError, match="no Slurm node ID or Linux boot ID"):
        ce_module._local_node_id()


@pytest.mark.parametrize("plan", ("auto", "per_head"))
@pytest.mark.parametrize(
    ("capabilities", "sm_counts", "node_ids", "transport_ok", "reason"),
    (
        (((9, 0), (9, 0)), (148, 148), (0, 0), True, "SM100 or SM103"),
        (((10, 0), (10, 2)), (148, 148), (0, 0), True, "SM100 or SM103"),
        (((10, 0), (10, 0)), (0, 148), (0, 0), True, "no SMs"),
        (((10, 0), (10, 0)), (148, 148), (0, 1), True, "one node"),
        (((10, 0), (10, 3)), (148, 148), (0, 0), True, "matching GPUs"),
        (((10, 0), (10, 0)), (148, 147), (0, 0), True, "matching GPUs"),
        (((10, 0), (10, 0)), (148, 148), (0, 0), False, "probe or transport"),
        (((10, 0), (10, 0)), (148, 148), (0, 0), True, None),
        (((10, 3), (10, 3)), (148, 148), (0, 0), True, None),
    ),
)
@pytest.mark.cpu_only
def test_ce_preparation_checks_static_eligibility_before_forward(
    monkeypatch: pytest.MonkeyPatch,
    plan: str,
    capabilities: tuple[tuple[int, int], tuple[int, int]],
    sm_counts: tuple[int, int],
    node_ids: tuple[int, int],
    transport_ok: bool,
    reason: str | None,
) -> None:
    import tensorrt_llm._torch.visual_gen.ulysses_ce_context as ce_module

    group = object()
    create = MagicMock(return_value=object() if transport_ok else None)
    monkeypatch.setattr(ce_module.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(ce_module.CeTransport, "create", create)

    def all_gather(members: list[object], local: object, group: object) -> None:
        members[:] = [
            (f"slurm:42:{node_ids[i]}", "cuda", *capabilities[i], sm_counts[i], plan, "")
            for i in range(2)
        ]
        assert local == members[rank]

    monkeypatch.setattr(ce_module.dist, "all_gather_object", all_gather)
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    for rank, (major, minor) in enumerate(capabilities):
        monkeypatch.setattr(ce_module.dist, "get_rank", lambda group: rank)
        monkeypatch.setenv("GROUP_RANK", str(rank + 7))
        monkeypatch.setenv("SLURM_NODEID", str(node_ids[rank]))
        monkeypatch.setattr(
            ce_module.torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(
                major=major, minor=minor, multi_processor_count=sm_counts[rank]
            ),
        )
        exchange = ce_module.HeadChunkedUlysses(group, torch.device("cuda", 0), plan)
        if reason is None or plan == "auto":
            exchange.prepare()
        else:
            with pytest.raises(RuntimeError, match=reason):
                exchange.prepare()
            with pytest.raises(RuntimeError, match=reason):
                exchange.prepare()
        if reason is None:
            assert exchange.transport is create.return_value
            assert exchange.sm_count == 148
            assert exchange.unavailable_reason is None
        else:
            assert reason in exchange.unavailable_reason
            assert exchange.transport is None
            assert exchange.sm_count == 0
        assert exchange._prepared
    assert create.call_count == (2 if reason in (None, "probe or transport") else 0)


@pytest.mark.parametrize(
    ("device", "group_size", "global_size", "reason"),
    (
        ("cuda", 1, 1, "at least two CUDA ranks"),
        ("cuda", 2, 4, "subgroup"),
        ("cpu", 2, 2, "at least two CUDA ranks"),
    ),
)
@pytest.mark.parametrize("plan", ("auto", "whole"))
@pytest.mark.cpu_only
def test_ce_preparation_declines_unsupported_group_or_device(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    group_size: int,
    global_size: int,
    reason: str,
    plan: str,
) -> None:
    import tensorrt_llm._torch.visual_gen.ulysses_ce_context as ce_module

    group = object()
    monkeypatch.setattr(
        ce_module.dist,
        "get_world_size",
        lambda queried_group=None: group_size if queried_group is not None else global_size,
    )
    monkeypatch.setattr(ce_module.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(
        ce_module.dist,
        "all_gather_object",
        lambda members, local, group: members.__setitem__(slice(None), [local] * 2),
    )
    create = MagicMock(side_effect=AssertionError("transport setup should be skipped"))
    monkeypatch.setattr(ce_module.CeTransport, "create", create)
    if device == "cuda":
        monkeypatch.setattr(
            ce_module.torch.cuda,
            "get_device_properties",
            lambda device: (_ for _ in ()).throw(AssertionError("CUDA probe should be skipped")),
        )

    exchange = ce_module.HeadChunkedUlysses(group, torch.device(device), plan)
    if plan == "auto":
        exchange.prepare()
    else:
        with pytest.raises(RuntimeError, match=reason):
            exchange.prepare()
    assert reason in exchange.unavailable_reason
    assert exchange._prepared
    assert exchange.transport is None
    create.assert_not_called()


@pytest.mark.cpu_only
def test_ce_warmup_runs_every_shape_before_graph_capture() -> None:
    pipe = _make_stub_pipeline()
    pipe._ulysses_ce_context = MagicMock(needs_eager_warmup=True)
    pipe.pipeline_config.cuda_graph.enable = True
    runner = MagicMock(allow_capture=True)
    pipe._cuda_graph_runners = {"transformer": runner}
    seen = []
    pipe._run_warmup_pass = lambda shapes, steps: seen.extend(
        (shape, runner.allow_capture) for shape in shapes
    )
    shapes, _ = pipe.resolve_warmup_plan()

    pipe.warmup()

    assert seen == [(shape, False) for shape in shapes] + [(shape, True) for shape in shapes]
    assert runner.allow_capture is True


def test_request_scopes_nccl_window_outputs(monkeypatch):
    events = []
    anchor = object()
    output = object()

    class Scope:
        def __enter__(self):
            events.append(("begin", anchor))
            return self

        def escape(self, value):
            events.append(("escape", value))
            return value

        def __exit__(self, *args):
            events.append(("end",))

    pipeline = object.__new__(BasePipeline)
    pipeline._is_warmup = True
    pipeline._profiler = MagicMock()
    pipeline._nccl_window_tensor_scope_anchor = lambda: anchor
    pipeline.infer = lambda req: output
    monkeypatch.setattr(pipeline_module, "nccl_window_tensor_scope", lambda value: Scope())

    assert pipeline.run_inference(object()) is output
    assert events == [("begin", anchor), ("escape", output), ("end",)]


@pytest.mark.cpu_only
@pytest.mark.parametrize("session", [False, True])
@pytest.mark.parametrize("ce_used", [False, True])
def test_pipeline_retires_group_when_deferred_error_follows_ce(
    session: bool, ce_used: bool
) -> None:
    pipeline = object.__new__(BasePipeline)
    pipeline._is_warmup = True
    pipeline._profiler = MagicMock()
    pipeline._nccl_window_tensor_scope_anchor = lambda: None
    context = pipeline_module._PipelineUlyssesCEContext(torch.device("cpu"))
    exchange = SimpleNamespace(ce_use_count=0)
    context._exchanges[object()] = exchange
    pipeline._ulysses_ce_context = context

    def fail_after_attention(*args: object) -> None:
        exchange.ce_use_count += int(ce_used)
        raise RuntimeError("deferred CUDA failure at output timing")

    if not session:
        pipeline.infer = fail_after_attention

    def call() -> object:
        if session:
            return pipeline.run_session_call(fail_after_attention, capture=False)
        return pipeline.run_inference(object())

    expected = CeTransportUnrecoverableError if ce_used else RuntimeError
    match = "restart the process group" if ce_used else "deferred CUDA"
    with pytest.raises(expected, match=match) as error:
        call()
    if ce_used:
        assert isinstance(error.value.__cause__, RuntimeError)


def test_transformer_blocks_receive_nccl_window_scopes(monkeypatch):
    class Transformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

    handles = [MagicMock(), MagicMock()]
    captured = []

    def install(modules):
        captured.extend(modules)
        return handles

    pipeline = object.__new__(BasePipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.pipeline_config = MagicMock(allreduce_strategy=AllReduceStrategy.NCCL)
    pipeline.mapping = MagicMock(tp_size=2)
    pipeline.transformer = Transformer()
    pipeline._nccl_window_tensor_scope_hooks = []
    monkeypatch.setattr(
        type(pipeline), "transformer_components", property(lambda self: ["transformer"])
    )
    monkeypatch.setattr(pipeline_module, "install_module_nccl_window_tensor_scopes", install)

    pipeline._install_nccl_window_tensor_scope_hooks()
    assert captured == list(pipeline.transformer.blocks)
    assert pipeline._nccl_window_tensor_scope_hooks == handles

    pipeline._remove_nccl_window_tensor_scope_hooks()
    for handle in handles:
        handle.remove.assert_called_once_with()


def test_warmup_pass_discards_nccl_window_outputs(monkeypatch):
    events = []
    anchor = object()

    @contextlib.contextmanager
    def discard(value):
        events.append(("begin", value))
        yield
        events.append(("end",))

    pipeline = object.__new__(BasePipeline)
    pipeline._nccl_window_tensor_scope_anchor = lambda: anchor
    pipeline._run_warmup = lambda *args: events.append(("warmup", args))
    monkeypatch.setattr(pipeline_module, "discard_nccl_window_tensor_outputs", discard)
    monkeypatch.setattr(pipeline_module.torch.cuda, "synchronize", lambda: None)

    pipeline._run_warmup_pass([(16, 32, 1)], 2)

    assert events == [
        ("begin", anchor),
        ("warmup", (16, 32, 1, 2)),
        ("end",),
    ]


class TestCompilationConfig:
    """CompilationConfig construction and validation."""

    def test_default_values(self):
        cfg = CompilationConfig()
        assert cfg.resolutions is None
        assert cfg.num_frames is None

    def test_explicit_values(self):
        cfg = CompilationConfig(
            resolutions=[(480, 832), (720, 1280)],
            num_frames=[33, 81],
        )
        assert len(cfg.resolutions) == 2
        assert cfg.num_frames == [33, 81]

    def test_empty_lists(self):
        cfg = CompilationConfig(resolutions=[], num_frames=[])
        assert cfg.resolutions == []
        assert cfg.num_frames == []

    def test_partial_resolutions_only(self):
        cfg = CompilationConfig(resolutions=[(1920, 1080)])
        assert cfg.resolutions == [(1920, 1080)]
        assert cfg.num_frames is None

    def test_partial_num_frames_only(self):
        cfg = CompilationConfig(num_frames=[81])
        assert cfg.resolutions is None
        assert cfg.num_frames == [81]

    def test_unknown_field_rejected(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            CompilationConfig(resolutions=[(480, 832)], bad_field=True)


class TestVisualGenArgsWarmup:
    """CompilationConfig integration with VisualGenArgs."""

    def test_default_warmup(self):
        args = VisualGenArgs(model="/tmp/model")
        assert isinstance(args.compilation_config, CompilationConfig)
        assert args.compilation_config.resolutions is None
        assert args.compilation_config.num_frames is None

    def test_warmup_from_dict(self):
        args = VisualGenArgs(
            model="/tmp/model",
            compilation_config={"resolutions": [(480, 832)], "num_frames": [33, 81]},
        )
        assert args.compilation_config.resolutions == [(480, 832)]
        assert args.compilation_config.num_frames == [33, 81]

    def test_warmup_from_yaml(self, tmp_path):
        yaml_path = tmp_path / "config.yml"
        yaml_path.write_text(
            "model: /tmp/model\n"
            "compilation_config:\n"
            "  resolutions:\n"
            "    - [480, 832]\n"
            "    - [720, 1280]\n"
            "  num_frames: [33, 81]\n"
        )
        args = VisualGenArgs.from_yaml(yaml_path)
        assert len(args.compilation_config.resolutions) == 2
        assert args.compilation_config.num_frames == [33, 81]

    def test_warmup_pickle_roundtrip(self):
        import pickle

        args = VisualGenArgs(
            model="/tmp/model",
            compilation_config=CompilationConfig(resolutions=[(480, 832)], num_frames=[33]),
        )
        restored = pickle.loads(pickle.dumps(args))
        assert restored.compilation_config.resolutions == [(480, 832)]
        assert restored.compilation_config.num_frames == [33]


# ---------------------------------------------------------------------------
# Stub pipelines for testing resolve_warmup_plan() and validate_resolution()
# without loading a real model.
# ---------------------------------------------------------------------------


class _BaseStubPipeline(BasePipeline):
    """Minimal stub that skips real __init__ (no DiffusionModelConfig needed)."""

    def __init__(self, warmup_cfg):
        torch.nn.Module.__init__(self)
        self._warmed_up_shapes = set()
        self.transformer = None
        self.pipeline_config = MagicMock()
        self.pipeline_config.compilation = warmup_cfg or CompilationConfig()
        # warmup() branches on this; keep the stub on the plain (no-autotune) path.
        self.pipeline_config.torch_compile.enable_autotune = False

    def forward(self, *args, **kwargs):
        pass

    def _init_transformer(self):
        pass

    def infer(self, req):
        pass

    def _run_warmup(self, height, width, num_frames, steps):
        pass


def _make_stub_pipeline(warmup_cfg=None):
    """Wan-like stub: resolution must be multiple of 16, (num_frames-1) % 4 == 0."""

    class WanStub(_BaseStubPipeline):
        @property
        def default_warmup_resolutions(self):
            return [(480, 832), (720, 1280)]

        @property
        def default_warmup_num_frames(self):
            return [33, 81]

        @property
        def resolution_multiple_of(self):
            return (16, 16)

    return WanStub(warmup_cfg)


def _make_flux_stub_pipeline(warmup_cfg=None):
    """Flux-like stub: image only, num_frames must be 1."""

    class FluxStub(_BaseStubPipeline):
        @property
        def default_warmup_resolutions(self):
            return [(1024, 1024)]

        @property
        def default_warmup_num_frames(self):
            return [1]

    return FluxStub(warmup_cfg)


class TestResolveWarmupPlan:
    """resolve_warmup_plan() Cartesian product and priority logic."""

    def test_default_no_user_config(self):
        """No user config → model defaults → Cartesian product."""
        pipe = _make_stub_pipeline()
        shapes, steps = pipe.resolve_warmup_plan()
        assert steps == 2
        assert len(shapes) == 4  # 2 resolutions x 2 frame counts
        assert (480, 832, 33) in shapes
        assert (480, 832, 81) in shapes
        assert (720, 1280, 33) in shapes
        assert (720, 1280, 81) in shapes

    def test_user_resolutions_only(self):
        """User specifies resolutions, num_frames from model default."""
        cfg = CompilationConfig(resolutions=[(1920, 1088)])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 2  # 1 resolution x 2 default frame counts
        assert (1920, 1088, 33) in shapes
        assert (1920, 1088, 81) in shapes

    def test_user_num_frames_only(self):
        """User specifies num_frames, resolutions from model default."""
        cfg = CompilationConfig(num_frames=[81])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 2  # 2 default resolutions x 1 frame count
        assert (480, 832, 81) in shapes
        assert (720, 1280, 81) in shapes

    def test_user_both(self):
        """User specifies both → user values Cartesian product."""
        cfg = CompilationConfig(
            resolutions=[(256, 256)],
            num_frames=[5],
        )
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert shapes == [(256, 256, 5)]

    def test_empty_resolutions_skips_warmup(self):
        """Empty resolutions → no shapes → warmup skipped."""
        cfg = CompilationConfig(resolutions=[], num_frames=[33])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert shapes == []

    def test_empty_num_frames_skips_warmup(self):
        """Empty num_frames → no shapes → warmup skipped."""
        cfg = CompilationConfig(resolutions=[(480, 832)], num_frames=[])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert shapes == []

    def test_invalid_user_resolution_skipped(self):
        """User resolution not multiple of 16 → warning, shape skipped."""
        cfg = CompilationConfig(resolutions=[(481, 832)])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert (481, 832, 33) not in shapes
        assert (481, 832, 81) not in shapes

    def test_any_user_num_frames_accepted(self):
        """Any num_frames accepted in warmup (rounded in forward)."""
        cfg = CompilationConfig(num_frames=[30])
        pipe = _make_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 2  # 2 resolutions x 1 frame count

    def test_flux_default(self):
        """Flux default: 1 resolution x 1 frame = 1 shape."""
        pipe = _make_flux_stub_pipeline()
        shapes, steps = pipe.resolve_warmup_plan()
        assert shapes == [(1024, 1024, 1)]
        assert steps == 2

    def test_flux_any_num_frames_accepted(self):
        """Flux: any num_frames accepted in warmup (no frame validation)."""
        cfg = CompilationConfig(num_frames=[81])
        pipe = _make_flux_stub_pipeline(cfg)
        shapes, _ = pipe.resolve_warmup_plan()
        assert len(shapes) == 1  # 1 resolution x 1 frame count


class TestValidateShape:
    """validate_resolution() model constraint checks."""

    def test_valid_wan_shape(self):
        pipe = _make_stub_pipeline()
        pipe.validate_resolution(480, 832, 33)
        pipe.validate_resolution(720, 1280, 81)

    def test_invalid_resolution_height(self):
        pipe = _make_stub_pipeline()
        with pytest.raises(ValueError, match="must be multiples of"):
            pipe.validate_resolution(481, 832, 33)

    def test_invalid_resolution_width(self):
        pipe = _make_stub_pipeline()
        with pytest.raises(ValueError, match="must be multiples of"):
            pipe.validate_resolution(480, 833, 33)

    def test_any_frame_count_accepted(self):
        """validate_resolution does not check frame counts (silently rounded in forward)."""
        pipe = _make_stub_pipeline()
        pipe.validate_resolution(480, 832, 30)
        pipe.validate_resolution(480, 832, 1)
        pipe.validate_resolution(480, 832, 8)


class TestWarmupExecution:
    """warmup() integration: shapes recorded in _warmed_up_shapes."""

    def test_warmup_records_shapes(self):
        pipe = _make_stub_pipeline()
        pipe.warmup()
        assert len(pipe._warmed_up_shapes) == 4
        assert (480, 832, 33) in pipe._warmed_up_shapes
        assert (720, 1280, 81) in pipe._warmed_up_shapes

    def test_warmup_empty_shapes_skips(self):
        cfg = CompilationConfig(resolutions=[], num_frames=[])
        pipe = _make_stub_pipeline(cfg)
        pipe.warmup()
        assert pipe._warmed_up_shapes == set()

    def test_warmup_user_shapes_recorded(self):
        cfg = CompilationConfig(resolutions=[(480, 832)], num_frames=[33])
        pipe = _make_stub_pipeline(cfg)
        pipe.warmup()
        assert pipe._warmed_up_shapes == {(480, 832, 33)}


class TestWarmupPhasing:
    """warmup() tune/merge/capture phasing: number of warmup passes per config.

    Fully mocked (autotune, communicator, dist, the pass itself) so it exercises
    the branch logic without a GPU or a real process group.
    """

    def _count_passes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        enable_autotune: bool,
        world_size: int,
        cuda_graph_enable: bool,
        ce_enabled: bool = False,
    ) -> int:
        import tensorrt_llm._torch.visual_gen.pipeline as pmod

        pipe = _make_stub_pipeline(CompilationConfig(resolutions=[(480, 832)], num_frames=[33]))
        pipe.pipeline_config.torch_compile.enable_autotune = enable_autotune
        pipe.pipeline_config.cuda_graph.enable = cuda_graph_enable
        if ce_enabled:
            pipe._ulysses_ce_context = MagicMock(needs_eager_warmup=True)

        passes = {"n": 0}
        monkeypatch.setattr(
            pipe, "_run_warmup_pass", lambda shapes, steps: passes.__setitem__("n", passes["n"] + 1)
        )
        monkeypatch.setattr(pipe, "disallow_cuda_graph_capture", lambda: contextlib.nullcontext())
        monkeypatch.setattr(pmod, "autotune", lambda **kw: contextlib.nullcontext())
        monkeypatch.setattr(pmod, "_VisualGenAutotuneDist", lambda amap: object())
        monkeypatch.setattr(pmod.dist, "is_initialized", lambda: world_size > 1)
        monkeypatch.setattr(pmod.dist, "get_world_size", lambda: world_size)

        pipe.warmup()
        return passes["n"]

    def test_no_autotune_one_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=False, world_size=1, cuda_graph_enable=True
            )
            == 1
        )

    def test_single_rank_one_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=True, world_size=1, cuda_graph_enable=True
            )
            == 1
        )

    def test_multi_rank_two_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=True, world_size=2, cuda_graph_enable=True
            )
            == 2
        )

    def test_multi_rank_graph_off_one_pass(self, monkeypatch):
        assert (
            self._count_passes(
                monkeypatch, enable_autotune=True, world_size=2, cuda_graph_enable=False
            )
            == 1
        )

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("cuda_graph_enable", [False, True])
    @pytest.mark.parametrize("needs_eager_warmup", [False, True])
    @pytest.mark.parametrize("autotune_mode", ["off", "local", "merge"])
    def test_eager_warmup_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
        cuda_graph_enable: bool,
        needs_eager_warmup: bool,
        autotune_mode: str,
    ) -> None:
        events = []
        pipe = _make_stub_pipeline(
            CompilationConfig(resolutions=[(480, 832), (720, 1280)], num_frames=[33])
        )
        pipe.pipeline_config.torch_compile.enable_autotune = autotune_mode != "off"
        pipe.pipeline_config.cuda_graph.enable = cuda_graph_enable
        pipe.transformer = SimpleNamespace(
            sharder=SimpleNamespace(
                needs_eager_warmup=needs_eager_warmup, close=lambda: events.append("close")
            )
        )
        runner = SimpleNamespace(allow_capture=True)
        pipe._cuda_graph_runners = {"transformer": runner}
        shapes, steps = pipe.resolve_warmup_plan()

        def run_pass(actual_shapes: list[tuple[int, int, int]], actual_steps: int) -> None:
            assert actual_shapes == shapes and actual_steps == steps
            assert pipe._is_warmup
            events.append(
                "capture_pass" if cuda_graph_enable and runner.allow_capture else "eager_pass"
            )

        @contextlib.contextmanager
        def disallow_capture() -> Iterator[None]:
            events.append("capture_off")
            with BasePipeline.disallow_cuda_graph_capture(pipe):
                yield
            events.append("capture_restored")

        merge = object()

        @contextlib.contextmanager
        def autotune(**kwargs: object) -> Iterator[None]:
            assert kwargs.get("post_tune_merge_dist") is (
                merge if autotune_mode == "merge" else None
            )
            events.append("tune_enter")
            yield
            events.append("merge" if autotune_mode == "merge" else "tune_exit")

        monkeypatch.setattr(pipe, "_run_warmup_pass", run_pass)
        monkeypatch.setattr(pipe, "disallow_cuda_graph_capture", disallow_capture)
        monkeypatch.setattr(pipeline_module, "autotune", autotune)
        monkeypatch.setattr(pipeline_module, "_VisualGenAutotuneDist", lambda amap: merge)
        monkeypatch.setattr(
            pipeline_module.dist, "is_initialized", lambda: autotune_mode == "merge"
        )
        monkeypatch.setattr(pipeline_module.dist, "get_world_size", lambda: 2)

        pipe.warmup()

        regular_pass = "capture_pass" if cuda_graph_enable else "eager_pass"
        if autotune_mode == "merge":
            expected = ["capture_off", "tune_enter", "eager_pass", "merge", "capture_restored"]
            if cuda_graph_enable:
                expected.append("capture_pass")
        else:
            expected = (
                ["capture_off", "eager_pass", "capture_restored"]
                if cuda_graph_enable and needs_eager_warmup
                else []
            )
            expected += (
                ["tune_enter", regular_pass, "tune_exit"]
                if autotune_mode == "local"
                else [regular_pass]
            )
        assert events == expected
        assert runner.allow_capture and not pipe._is_warmup
        assert pipe._warmed_up_shapes == set(shapes)

    @pytest.mark.cpu_only
    def test_cleanup_clears_graphs_before_sharder_close(self) -> None:
        events = []
        pipe = _make_stub_pipeline()
        pipe._profiler = MagicMock()
        pipe.offloader = MagicMock()
        runners = {}
        for name in ("first", "second"):
            runner = MagicMock()
            runner._get_pool.return_value = None
            runner.clear.side_effect = lambda name=name: events.append(f"clear_{name}")
            runners[name] = runner
        pipe._cuda_graph_runners = runners

        def close() -> None:
            for runner in runners.values():
                runner.clear.assert_called_once_with()
            events.append("close")

        pipe.transformer = SimpleNamespace(
            sharder=SimpleNamespace(needs_eager_warmup=True, close=close)
        )
        pipe.cleanup()
        assert events == ["clear_first", "clear_second", "close"]

    @pytest.mark.cpu_only
    def test_ce_multi_rank_autotune_reuses_eager_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tensorrt_llm._torch.visual_gen.pipeline as pmod

        pipe = _make_stub_pipeline(CompilationConfig(resolutions=[(480, 832)], num_frames=[33]))
        pipe.pipeline_config.torch_compile.enable_autotune = True
        pipe.pipeline_config.cuda_graph.enable = True
        pipe._ulysses_ce_context = MagicMock(needs_eager_warmup=True)
        runner = MagicMock(allow_capture=True)
        pipe._cuda_graph_runners = {"transformer": runner}
        autotune_active = False
        seen = []

        @contextlib.contextmanager
        def fake_autotune(**kwargs: object) -> Iterator[None]:
            nonlocal autotune_active
            autotune_active = True
            try:
                yield
            finally:
                autotune_active = False

        pipe._run_warmup_pass = lambda shapes, steps: seen.append(
            (runner.allow_capture, autotune_active)
        )
        monkeypatch.setattr(pmod, "autotune", fake_autotune)
        monkeypatch.setattr(pmod, "_VisualGenAutotuneDist", lambda amap: object())
        monkeypatch.setattr(pmod.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(pmod.dist, "get_world_size", lambda: 2)

        pipe.warmup()

        assert seen == [(False, True), (True, False)]
        assert runner.allow_capture is True

    @pytest.mark.cpu_only
    def test_ce_native_fallback_does_not_add_eager_pass(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tensorrt_llm._torch.visual_gen.pipeline as pmod

        pipe = _make_stub_pipeline(CompilationConfig(resolutions=[(480, 832)], num_frames=[33]))
        pipe.pipeline_config.cuda_graph.enable = True
        context = pmod._PipelineUlyssesCEContext(torch.device("cpu"))
        context._exchanges[object()] = MagicMock(transport=None)
        pipe._ulysses_ce_context = context
        pipe._run_warmup_pass = MagicMock()

        pipe.warmup()

        pipe._run_warmup_pass.assert_called_once()


class TestRequestValidation:
    """Request-level validation: validate_resolution() + _warmed_up_shapes check."""

    def test_valid_warmed_shape_no_warning(self, caplog):
        """Request with a warmed-up shape → no warning."""
        pipe = _make_stub_pipeline()
        pipe.warmup()

        req = MagicMock()
        req.height, req.width, req.num_frames = 480, 832, 33

        pipe.validate_resolution(req.height, req.width, req.num_frames)
        shape = (req.height, req.width, req.num_frames)
        assert shape in pipe._warmed_up_shapes

    def test_valid_unwarmed_shape_warns(self):
        """Request with valid but un-warmed shape → pipeline accepts but would warn."""
        cfg = CompilationConfig(resolutions=[(480, 832)], num_frames=[33])
        pipe = _make_stub_pipeline(cfg)
        pipe.warmup()

        pipe.validate_resolution(720, 1280, 81)
        assert (720, 1280, 81) not in pipe._warmed_up_shapes

    def test_invalid_shape_raises_before_warmup_check(self):
        """Invalid shape → raises ValueError, never reaches warmup check."""
        pipe = _make_stub_pipeline()
        pipe.warmup()

        with pytest.raises(ValueError, match="must be multiples of"):
            pipe.validate_resolution(481, 832, 33)
