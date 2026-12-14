# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import gc
import inspect
from collections.abc import Iterator
from dataclasses import dataclass, field
from operator import getitem

import pytest
import torch
from torch._subclasses import FakeTensorMode

from tensorrt_llm._torch import nccl_window_graph, nccl_window_tensor_scope

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("gc_enabled", [True, False])
@pytest.mark.parametrize("failure", ["none", "enter", "body", "exit"])
def test_capture_defers_gc_and_restores_state(
    monkeypatch: pytest.MonkeyPatch, gc_enabled: bool, failure: str
) -> None:
    original_gc_enabled = gc.isenabled()

    @contextlib.contextmanager
    def capture(graph: torch.cuda.CUDAGraph, *, pool: tuple[int, int]) -> Iterator[None]:
        assert not gc.isenabled()
        if failure == "enter":
            raise RuntimeError("capture failed")
        try:
            yield
        finally:
            assert not gc.isenabled()
            if failure == "exit":
                raise RuntimeError("capture failed")

    monkeypatch.setattr(nccl_window_graph.torch.cuda, "graph", capture)
    monkeypatch.setattr(torch.ops.trtllm, "set_nccl_window_graph_owner", lambda _owner: None)
    try:
        if gc_enabled:
            gc.enable()
        else:
            gc.disable()
        expected = (
            pytest.raises(RuntimeError, match="capture failed")
            if failure != "none"
            else contextlib.nullcontext()
        )
        with expected:
            with nccl_window_graph.nccl_window_graph_capture(object(), (91234, 5678)):
                assert not gc.isenabled()
                if failure == "body":
                    raise RuntimeError("capture failed")
        assert gc.isenabled() == gc_enabled
    finally:
        if original_gc_enabled:
            gc.enable()
        else:
            gc.disable()


def test_capture_gc_defers_cyclic_finalizers_until_last_capture() -> None:
    original_gc_enabled = gc.isenabled()
    finalized: list[bool] = []

    class CyclicResource:
        def __init__(self) -> None:
            self.cycle = self

        def __del__(self) -> None:
            finalized.append(True)

    first = nccl_window_graph.defer_capture_gc()
    second = nccl_window_graph.defer_capture_gc()
    try:
        gc.enable()
        with contextlib.ExitStack() as cleanup:
            first.__enter__()
            cleanup.callback(first.__exit__, None, None, None)
            second.__enter__()
            cleanup.callback(second.__exit__, None, None, None)
            CyclicResource()
            # Enough tracked allocations to trigger automatic collection when enabled.
            pressure = [[] for _ in range(gc.get_threshold()[0] + 100)]
            assert pressure
            assert not finalized
            first.__exit__(None, None, None)
            assert not gc.isenabled()
            assert not finalized
            second.__exit__(None, None, None)
            cleanup.pop_all()
        assert gc.isenabled()
        gc.collect()
        assert finalized == [True]
    finally:
        if original_gc_enabled:
            gc.enable()
        else:
            gc.disable()


def test_defer_cyclic_gc_preserves_enabled_state_across_overlapping_epoch_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch import memory_buffer_utils as mbu

    original_gc_enabled = gc.isenabled()
    after_isenabled: list[object] = []
    after_disable: list[object] = []

    class _GcProxy:
        def isenabled(self) -> bool:
            res = gc.isenabled()
            if after_isenabled:
                step = after_isenabled.pop(0)
                assert callable(step)
                step()
            return res

        def disable(self) -> None:
            gc.disable()
            if after_disable:
                step = after_disable.pop(0)
                assert callable(step)
                step()

        def enable(self) -> None:
            gc.enable()

    scope_a = mbu.defer_cyclic_gc()
    scope_b = mbu.defer_cyclic_gc()
    scope_c = mbu.defer_cyclic_gc()
    try:
        gc.enable()
        monkeypatch.setattr(mbu, "gc", _GcProxy())
        scope_a.__enter__()
        after_isenabled.append(lambda: scope_a.__exit__(None, None, None))
        after_disable.append(lambda: scope_c.__enter__())
        scope_b.__enter__()
        scope_c.__exit__(None, None, None)
        scope_b.__exit__(None, None, None)
        assert gc.isenabled()
        assert mbu._gc_defer_depth == 0
        assert not mbu._gc_waiters
    finally:
        if original_gc_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.parametrize("initial_gc_enabled", [True, False])
def test_defer_cyclic_gc_restores_state_after_enter_or_exit_interrupt(
    monkeypatch: pytest.MonkeyPatch, initial_gc_enabled: bool
) -> None:
    from tensorrt_llm._torch import memory_buffer_utils as mbu

    original_gc_enabled = gc.isenabled()
    monkeypatch.setattr(mbu, "_gc_defer_depth", 0)
    monkeypatch.setattr(mbu, "_gc_deferred_enable", False)
    monkeypatch.setattr(mbu, "_gc_defer_was_enabled", False)
    monkeypatch.setattr(mbu, "_gc_waiters", set())

    class _InterruptingWaiters(set):
        def __init__(self) -> None:
            super().__init__()
            self.raise_on_add = False
            self.raise_on_discard = False

        def add(self, value: object) -> None:
            super().add(value)
            if self.raise_on_add:
                self.raise_on_add = False
                raise RuntimeError("interrupt after add")

        def discard(self, value: object) -> None:
            super().discard(value)
            if self.raise_on_discard:
                self.raise_on_discard = False
                raise RuntimeError("interrupt after discard")

    try:
        if initial_gc_enabled:
            gc.enable()
        else:
            gc.disable()

        # 1. Interrupt right after _gc_waiters.add and right after _gc_waiters.discard.
        waiters = _InterruptingWaiters()
        monkeypatch.setattr(mbu, "_gc_waiters", waiters)
        waiters.raise_on_add = True
        with pytest.raises(RuntimeError, match="interrupt after add"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not waiters

        waiters.raise_on_discard = True
        with pytest.raises(RuntimeError, match="interrupt after discard"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not waiters

        # 2. Pre-lock disable() interrupted while another scope registers concurrently.
        monkeypatch.setattr(mbu, "_gc_waiters", set())
        scope_b = mbu.defer_cyclic_gc()
        disable_hooks: list[object] = []
        enable_hooks: list[object] = []

        class _GcProxy:
            def isenabled(self) -> bool:
                return gc.isenabled()

            def disable(self) -> None:
                gc.disable()
                if disable_hooks:
                    fn = disable_hooks.pop(0)
                    assert callable(fn)
                    fn()

            def enable(self) -> None:
                gc.enable()
                if enable_hooks:
                    fn = enable_hooks.pop(0)
                    assert callable(fn)
                    fn()

        monkeypatch.setattr(mbu, "gc", _GcProxy())

        def _enter_b_then_raise() -> None:
            scope_b.__enter__()
            raise RuntimeError("interrupt after pre-lock disable")

        disable_hooks.append(_enter_b_then_raise)
        with pytest.raises(RuntimeError, match="interrupt after pre-lock disable"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        scope_b.__exit__(None, None, None)
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not mbu._gc_waiters

        # 3. Last exit interrupted right after re-disabling for a racing waiter.
        stand_in = object()

        def _add_stand_in() -> None:
            mbu._gc_waiters.add(stand_in)
            disable_hooks.append(
                lambda: (_ for _ in ()).throw(RuntimeError("interrupt after re-disable"))
            )

        enable_hooks.append(_add_stand_in)
        if initial_gc_enabled:
            with pytest.raises(RuntimeError, match="interrupt after re-disable"):
                with mbu.defer_cyclic_gc():
                    pass
            mbu._gc_waiters.discard(stand_in)
            with mbu.defer_cyclic_gc():
                pass
            assert gc.isenabled() is True
            assert mbu._gc_defer_depth == 0
            assert not mbu._gc_waiters

        # 4. Recurring failure before counted becomes true terminates promptly and
        #    unwinds waiter + GC state instead of retrying indefinitely.
        class _AlwaysFailDisable:
            def isenabled(self) -> bool:
                return gc.isenabled()

            def disable(self) -> None:
                gc.disable()
                raise RuntimeError("persistent disable failure")

            def enable(self) -> None:
                gc.enable()

        monkeypatch.setattr(mbu, "gc", _AlwaysFailDisable())
        if initial_gc_enabled:
            gc.enable()
        else:
            gc.disable()
        with pytest.raises(RuntimeError, match="persistent disable failure"):
            with mbu.defer_cyclic_gc():
                pytest.fail("body must not run")
        assert gc.isenabled() == initial_gc_enabled
        assert mbu._gc_defer_depth == 0
        assert not mbu._gc_waiters
    finally:
        if original_gc_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.fixture(autouse=True)
def reset_nccl_window_state(monkeypatch):
    with nccl_window_graph._pool_owners_lock:
        nccl_window_graph._pool_owners.clear()
        nccl_window_graph._next_pool_owner = nccl_window_graph._OWNER_BASE
    nccl_window_graph._capture_owner.value = nccl_window_graph._EAGER_OWNER
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "get_nccl_window_buffer_release_epoch",
        lambda: 0,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "promote_nccl_window_buffer_releases",
        lambda _device, _release_epoch: None,
    )
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "current_device", lambda: 0)
    yield
    with nccl_window_graph._pool_owners_lock:
        nccl_window_graph._pool_owners.clear()
        nccl_window_graph._next_pool_owner = nccl_window_graph._OWNER_BASE
    nccl_window_graph._capture_owner.value = nccl_window_graph._EAGER_OWNER


def test_pool_owner_is_value_based():
    assert nccl_window_graph._shared_pool_owner(
        (12345, 67890)
    ) == nccl_window_graph._shared_pool_owner(tuple([12345, 67890]))


def test_pool_owner_rejects_invalid_handles():
    with pytest.raises(TypeError, match="CUDA graph pool handle"):
        nccl_window_graph._shared_pool_owner(None)
    with pytest.raises(TypeError, match="Invalid CUDA graph pool handle"):
        nccl_window_graph._shared_pool_owner((1, "not-an-int"))


def test_release_removes_owner_after_backend_release(monkeypatch):
    pool = (23456, 78901)
    owner = nccl_window_graph._shared_pool_owner(pool)
    released = []
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "release_nccl_window_graph_owner",
        released.append,
    )

    nccl_window_graph.release_nccl_window_graph_owner(pool)

    replacement_owner = nccl_window_graph._shared_pool_owner(pool)
    assert released == [owner]
    assert replacement_owner > owner


def test_release_retains_owner_when_backend_release_fails(monkeypatch):
    pool = (34567, 89012)
    owner = nccl_window_graph._shared_pool_owner(pool)

    def fail_release(_owner):
        raise RuntimeError("backend release failed")

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "release_nccl_window_graph_owner",
        fail_release,
    )

    with pytest.raises(RuntimeError, match="backend release failed"):
        nccl_window_graph.release_nccl_window_graph_owner(pool)

    assert nccl_window_graph._shared_pool_owner(pool) == owner


def test_graph_capture_sets_and_restores_owner(monkeypatch):
    pool = (45678, 90123)
    graph = object()
    owner = nccl_window_graph._shared_pool_owner(pool)
    events = []

    def set_owner(value):
        events.append(("owner", value))

    @contextlib.contextmanager
    def capture(captured_graph, *, pool, **kwargs):
        events.append(("capture", captured_graph, pool, kwargs))
        try:
            yield
        finally:
            events.append(("capture_exit",))

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "set_nccl_window_graph_owner",
        set_owner,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "get_nccl_window_buffer_release_epoch",
        lambda: events.append(("release_epoch",)) or 17,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "promote_nccl_window_buffer_releases",
        lambda device, epoch: events.append(("promote_releases", device, epoch)),
    )
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "graph", capture)

    with nccl_window_graph.nccl_window_graph_capture(
        graph, pool, capture_error_mode="thread_local"
    ):
        events.append(("body",))

    assert events == [
        ("owner", owner),
        ("release_epoch",),
        (
            "capture",
            graph,
            pool,
            {"capture_error_mode": "thread_local"},
        ),
        ("promote_releases", 0, 17),
        ("body",),
        ("capture_exit",),
        ("owner", nccl_window_graph._EAGER_OWNER),
    ]


def test_graph_capture_tracks_capture_pool_and_clears_on_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.memory_buffer_utils import (
        BufferBlock,
        get_capture_pool,
        get_memory_buffers,
    )

    pool = (54321, 9876)
    seen_pools: list[tuple[int, int] | None] = []

    @contextlib.contextmanager
    def capture(captured_graph: object, *, pool: tuple[int, int], **kwargs: object):
        yield

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "set_nccl_window_graph_owner", lambda _: None
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "get_nccl_window_buffer_release_epoch", lambda: 0
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "promote_nccl_window_buffer_releases",
        lambda _dev, _ep: None,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "release_nccl_window_graph_owner", lambda _: None
    )
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "graph", capture)

    assert get_capture_pool() is None
    with nccl_window_graph.nccl_window_graph_capture(object(), pool):
        seen_pools.append(get_capture_pool())
    assert seen_pools == [pool]
    assert get_capture_pool() is None

    bufs = get_memory_buffers()
    bufs.buffers["__test_nccl_graph_pool__"] = [
        BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=pool)
    ]
    try:
        nccl_window_graph.release_nccl_window_graph_owner(pool)
        assert "__test_nccl_graph_pool__" not in bufs.buffers
    finally:
        bufs.buffers.pop("__test_nccl_graph_pool__", None)


def test_breakable_cuda_graph_capture_allocates_distinct_default_pools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.memory_buffer_utils import BufferBlock, get_memory_buffers
    from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.breakable_cuda_graph import (
        BreakableCUDAGraph,
        BreakableCUDAGraphCapture,
    )

    handles = iter([(101, 1), (101, 2), (101, 3), (101, 4)])
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(handles))
    c1 = BreakableCUDAGraphCapture(BreakableCUDAGraph())
    c2 = BreakableCUDAGraphCapture(BreakableCUDAGraph())
    assert c1._pool == (101, 1)
    assert c2._pool == (101, 2)

    # Repeated standalone capture/reset with implicit pool=None abandons local
    # owners and tagged buffers, while leaving caller-supplied pools intact.
    class _FakeSegment:
        def capture_begin(self, *, pool: object, capture_error_mode: str = "global") -> None:
            pass

        def capture_end(self) -> None:
            pass

        def reset(self) -> None:
            pass

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeSegment)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm, "set_nccl_window_graph_owner", lambda _: None
    )

    bufs = get_memory_buffers()
    try:
        for _ in range(2):
            g = BreakableCUDAGraph()
            with BreakableCUDAGraphCapture(g) as cap:
                bufs.buffers["__test_standalone_bcg__"] = [
                    BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=cap._pool)
                ]
            assert cap._pool in nccl_window_graph._pool_owners
            g.reset()
            assert cap._pool not in nccl_window_graph._pool_owners
            assert "__test_standalone_bcg__" not in bufs.buffers

        caller_pool = (101, 99)
        g_caller = BreakableCUDAGraph()
        with BreakableCUDAGraphCapture(g_caller, pool=caller_pool):
            bufs.buffers["__test_standalone_bcg__"] = [
                BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=caller_pool)
            ]
        g_caller.reset()
        assert caller_pool in nccl_window_graph._pool_owners
        assert "__test_standalone_bcg__" in bufs.buffers
    finally:
        bufs.buffers.pop("__test_standalone_bcg__", None)


def test_graph_owner_sets_and_restores_owner(monkeypatch):
    pool = (51234, 6789)
    owner = nccl_window_graph._shared_pool_owner(pool)
    owners = []

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "set_nccl_window_graph_owner",
        owners.append,
    )

    with nccl_window_graph.nccl_window_graph_owner(pool):
        assert owners == [owner]

    assert owners == [owner, nccl_window_graph._EAGER_OWNER]


def test_graph_capture_abandons_new_owner_when_capture_entry_fails(monkeypatch):
    pool = (56789, 1234)
    graph = object()
    events = []

    def set_owner(value):
        events.append(("owner", value))

    def capture(captured_graph, *, pool, **kwargs):
        events.append(("capture", captured_graph, pool, kwargs))
        raise RuntimeError("capture failed")

    def release_owner(value):
        events.append(("release", value))

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "set_nccl_window_graph_owner",
        set_owner,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "release_nccl_window_graph_owner",
        release_owner,
    )
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "graph", capture)

    with pytest.raises(RuntimeError, match="capture failed"):
        with nccl_window_graph.nccl_window_graph_capture(graph, pool):
            pytest.fail("capture body should not run")

    owner = events[0][1]
    assert events == [
        ("owner", owner),
        ("capture", graph, pool, {}),
        ("owner", nccl_window_graph._EAGER_OWNER),
    ]
    assert nccl_window_graph._pool_key(pool) not in nccl_window_graph._pool_owners


@pytest.mark.parametrize("failure_stage", ["body", "exit"])
def test_graph_capture_abandons_new_owner_when_capture_does_not_complete(
    monkeypatch, failure_stage
):
    from tensorrt_llm._torch.memory_buffer_utils import BufferBlock, get_memory_buffers

    pool = (57901, 2345)
    other_pool = (57901, 2346)
    owners = []
    released = []

    @contextlib.contextmanager
    def capture(*args, **kwargs):
        del args, kwargs
        yield
        if failure_stage == "exit":
            raise RuntimeError("exit failed")

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "set_nccl_window_graph_owner",
        owners.append,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "release_nccl_window_graph_owner",
        released.append,
    )
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "graph", capture)

    bufs = get_memory_buffers()
    bufs.buffers["__test_abandon_pool__"] = [
        BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=pool),
        BufferBlock(buffer=torch.empty(8), is_reserved=True, pool_id=other_pool),
    ]
    try:
        with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
            with nccl_window_graph.nccl_window_graph_capture(object(), pool):
                if failure_stage == "body":
                    raise RuntimeError("body failed")

        owner = owners[0]
        assert owners == [owner, nccl_window_graph._EAGER_OWNER]
        assert released == []
        assert nccl_window_graph._pool_key(pool) not in nccl_window_graph._pool_owners
        assert [b.pool_id for b in bufs.buffers["__test_abandon_pool__"]] == [other_pool]
    finally:
        bufs.buffers.pop("__test_abandon_pool__", None)


def test_graph_capture_failure_preserves_existing_owner(monkeypatch):
    pool = (59012, 3456)
    owner = nccl_window_graph._shared_pool_owner(pool)
    released = []

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "set_nccl_window_graph_owner",
        lambda value: None,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "release_nccl_window_graph_owner",
        released.append,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.cuda,
        "graph",
        lambda *args, **kwargs: contextlib.nullcontext(),
    )

    with pytest.raises(RuntimeError, match="body failed"):
        with nccl_window_graph.nccl_window_graph_capture(object(), pool):
            raise RuntimeError("body failed")

    assert released == []
    assert nccl_window_graph._shared_pool_owner(pool) == owner


def test_nested_graph_capture_restores_previous_owner(monkeypatch):
    outer_pool = (67890, 2345)
    inner_pool = (78901, 3456)
    outer_owner = nccl_window_graph._shared_pool_owner(outer_pool)
    inner_owner = nccl_window_graph._shared_pool_owner(inner_pool)
    owners = []

    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "set_nccl_window_graph_owner",
        owners.append,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.cuda,
        "graph",
        lambda *args, **kwargs: contextlib.nullcontext(),
    )

    with nccl_window_graph.nccl_window_graph_capture(object(), outer_pool):
        with nccl_window_graph.nccl_window_graph_capture(object(), inner_pool):
            pass

    assert owners == [
        outer_owner,
        inner_owner,
        outer_owner,
        nccl_window_graph._EAGER_OWNER,
    ]


@pytest.fixture
def tensor_scope_events(monkeypatch):
    events = []

    def collect_tensors(value, tensors, visited=None, include_dataclasses=True):
        if value is not None:
            tensors.extend(value)

    def collect_module_call_tensors(args, kwargs):
        tensors = []
        collect_tensors((args, kwargs), tensors)
        return tensors

    monkeypatch.setattr(
        nccl_window_tensor_scope,
        "_cuda_tensors",
        collect_tensors,
    )
    monkeypatch.setattr(nccl_window_tensor_scope, "_output_cuda_tensors", collect_tensors)
    monkeypatch.setattr(
        nccl_window_tensor_scope, "_module_call_cuda_tensors", collect_module_call_tensors
    )

    def begin(tensors):
        events.append(("begin", tensors))
        return 7

    def end(inputs, outputs, failed, entry_depth):
        assert entry_depth == 7
        events.append(("end", inputs, outputs, failed))

    monkeypatch.setattr(torch.ops.trtllm.begin_nccl_window_tensor_scope, "tracked", begin)
    monkeypatch.setattr(torch.ops.trtllm.end_nccl_window_tensor_scope, "tracked", end)
    monkeypatch.setattr(torch.ops.trtllm, "has_requested_nccl_window_buffers", lambda: True)
    return events


def test_tensor_scope_transfers_outputs_and_releases_other_leases(tensor_scope_events):
    inputs = [object(), object()]
    outputs = [object()]

    with nccl_window_tensor_scope.nccl_window_tensor_scope(inputs) as scope:
        scope.escape(outputs)

    assert tensor_scope_events == [("begin", inputs), ("end", inputs, outputs, False)]


def test_discard_scope_preserves_inputs_and_releases_outputs(tensor_scope_events):
    inputs = [object()]

    with nccl_window_tensor_scope.discard_nccl_window_tensor_outputs(inputs):
        pass

    assert tensor_scope_events == [("begin", inputs), ("end", inputs, inputs, False)]


def test_tensor_scope_quarantines_adopted_leases_on_failure(tensor_scope_events):
    inputs = [object()]

    with pytest.raises(RuntimeError, match="scope failed"):
        with nccl_window_tensor_scope.nccl_window_tensor_scope(inputs):
            raise RuntimeError("scope failed")

    assert tensor_scope_events == [("begin", inputs), ("end", inputs, [], True)]


def test_tensor_scope_releases_leases_when_forward_has_no_cuda_output(
    tensor_scope_events,
):
    inputs = [object()]

    with nccl_window_tensor_scope.nccl_window_tensor_scope(inputs):
        pass

    assert tensor_scope_events == [("begin", inputs), ("end", inputs, [], False)]


def test_failed_autotuner_tactic_preserves_profile_inputs(monkeypatch, tensor_scope_events):
    from tensorrt_llm._torch import autotuner

    inputs = [object()]

    def fail_runner(_inputs, *, tactic):
        del tactic
        raise RuntimeError("tactic failed")

    monkeypatch.setattr(
        autotuner,
        "nccl_window_tensor_scope",
        nccl_window_tensor_scope.nccl_window_tensor_scope,
    )
    with pytest.raises(RuntimeError, match="tactic failed"):
        autotuner.AutoTuner._run_profile_runner(fail_runner, inputs, tactic=1)

    assert tensor_scope_events == [
        ("begin", inputs),
        ("end", inputs, inputs, True),
    ]


@pytest.mark.parametrize("slots", [False, True])
def test_tensor_scope_collects_cuda_tensors_from_dataclass(slots):
    @dataclass(slots=slots)
    class StructuredOutput:
        hidden_states: torch.Tensor
        residual: torch.Tensor | None = None
        cross: object | None = None

    with FakeTensorMode():
        hidden_states = torch.empty(1, device="cuda")
        residual = torch.empty(1, device="cuda")

    output = StructuredOutput(hidden_states, residual)
    output.cross = output
    tensors = []
    nccl_window_tensor_scope._cuda_tensors(output, tensors)

    assert tensors == [hidden_states, residual]


@pytest.mark.parametrize("slots", [False, True])
def test_tensor_scope_skips_uninitialized_dataclass_fields(slots):
    @dataclass(slots=slots)
    class PartiallyInitialized:
        hidden_states: torch.Tensor
        deferred: torch.Tensor = field(init=False)

    with FakeTensorMode():
        hidden_states = torch.empty(1, device="cuda")

    tensors = []
    nccl_window_tensor_scope._cuda_tensors(PartiallyInitialized(hidden_states), tensors)

    assert tensors == [hidden_states]


def test_tensor_scope_skips_computed_dataclass_properties():
    @dataclass
    class Metadata:
        hidden_states: torch.Tensor
        max_seq_len: int = field(init=False)

    class ComputedMetadata(Metadata):
        @property
        def max_seq_len(self) -> int:
            raise AssertionError("Tensor discovery must not evaluate metadata properties")

    with FakeTensorMode():
        hidden_states = torch.empty(1, device="cuda")

    tensors = []
    nccl_window_tensor_scope._cuda_tensors(ComputedMetadata(hidden_states), tensors)

    assert tensors == [hidden_states]


def test_eager_decoder_layer_hooks_scope_each_invocation(tensor_scope_events):
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states, **kwargs):
            return hidden_states

    layer = TestLayer()
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layer)
    output = [object()]
    try:
        assert layer(output) is output
    finally:
        for handle in handles:
            handle.remove()

    assert [event[0] for event in tensor_scope_events] == ["begin", "end"]
    assert tensor_scope_events[-1][-1] is False


def test_module_inputs_keep_unmarked_metadata_inside_tensor_containers() -> None:
    @dataclass
    class Metadata:
        shared: torch.Tensor

    @nccl_window_tensor_scope.nccl_window_tensor_container
    @dataclass
    class Activations:
        hidden_states: torch.Tensor
        metadata: Metadata

    with FakeTensorMode():
        hidden_states = torch.empty(2, device="cuda")
        metadata = Metadata(torch.empty(2, device="cuda"))
    activations = Activations(hidden_states, metadata)

    tensors = nccl_window_tensor_scope._module_call_cuda_tensors((activations,), {})

    assert nccl_window_tensor_scope.is_nccl_window_tensor_container(Activations)
    assert not nccl_window_tensor_scope.is_nccl_window_tensor_container(Metadata)
    assert list(map(id, tensors)) == [id(hidden_states)]


def test_eager_decoder_layer_scope_consumes_mhc_activations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer
    from tensorrt_llm._torch.modules.mhc.hyper_connection import HCState

    @dataclass
    class Metadata:
        shared: torch.Tensor

    class Producer(DecoderLayer):
        def forward(
            self,
            position_ids: torch.Tensor,
            hidden_states: torch.Tensor,
            attn_metadata: Metadata,
        ) -> HCState:
            return HCState.deferred(
                residual=hidden_states,
                post_mix=hidden_states.new_empty((2, 4)),
                comb_mix=hidden_states.new_empty((2, 4, 4)),
                x_prev=hidden_states.new_empty((2, 8)),
            )

    class Consumer(DecoderLayer):
        def forward(
            self,
            position_ids: torch.Tensor,
            hc_state: HCState,
            attn_metadata: Metadata,
        ) -> torch.Tensor:
            return hc_state.residual

    scoped_input_ids: set[int] = set()

    def begin(inputs: list[torch.Tensor]) -> int:
        scoped_input_ids.update(map(id, inputs))
        return 0

    def end(
        _inputs: list[torch.Tensor],
        _outputs: list[torch.Tensor],
        _failed: bool,
        _entry_depth: int,
    ) -> None:
        pass

    monkeypatch.setattr(torch.ops.trtllm.begin_nccl_window_tensor_scope, "tracked", begin)
    monkeypatch.setattr(torch.ops.trtllm.end_nccl_window_tensor_scope, "tracked", end)
    monkeypatch.setattr(torch.ops.trtllm, "has_requested_nccl_window_buffers", lambda: True)
    layers = torch.nn.ModuleList([Producer(), Consumer()])
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layers)
    try:
        with FakeTensorMode():
            hidden_states = torch.empty((2, 4, 8), device="cuda")
            position_ids = torch.arange(2, device="cuda")
            metadata = Metadata(torch.empty(2, device="cuda"))
            state = layers[0](position_ids, hidden_states, metadata)
            layers[1](position_ids, state, metadata)
    finally:
        for handle in handles:
            handle.remove()

    assert id(metadata.shared) not in scoped_input_ids
    assert id(state.x_prev) in scoped_input_ids


def test_eager_encoder_decoder_hooks_scope_stacks_and_layers(tensor_scope_events):
    scoped = nccl_window_tensor_scope.nccl_window_tensor_scoped_module

    @scoped
    class TestLayer(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    @scoped
    class TestStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([TestLayer()])

        def forward(self, hidden_states):
            for layer in self.layers:
                hidden_states = layer(hidden_states)
            return hidden_states

    class TestBody(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = TestStack()
            self.decoder = TestStack()

    class TestModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"is_encoder_decoder": True})()
            self.model = TestBody()

    model = TestModel()
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(model)
    output = [object()]
    try:
        assert model.model.encoder(output) is output
        assert model.model.decoder(output) is output
    finally:
        for handle in handles:
            handle.remove()

    assert [event[0] for event in tensor_scope_events] == [
        "begin",
        "begin",
        "end",
        "end",
        "begin",
        "begin",
        "end",
        "end",
    ]


def test_module_hooks_scope_arbitrary_modules(tensor_scope_events):
    class TestModule(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    module = TestModule()
    handles = nccl_window_tensor_scope.install_module_nccl_window_tensor_scopes([module])
    output = [object()]
    try:
        assert module(output) is output
    finally:
        for handle in handles:
            handle.remove()

    assert [event[0] for event in tensor_scope_events] == ["begin", "end"]
    assert tensor_scope_events[-1][-1] is False


def test_eager_decoder_layer_scopes_after_first_window_request(
    tensor_scope_events: list[tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An eager layer runs unscoped until the first window request, then scopes every call.

    The call that makes the first request releases what it leased, except its outputs.
    """
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states: list[object], **kwargs: object) -> list[object]:
            return hidden_states

    # Before and after the first call, which requests nothing; before and after the second,
    # which makes the first request.
    requested_states = [False, False, False, True]
    queries = []

    def has_requested_nccl_window_buffers() -> bool:
        queries.append(requested_states[len(queries)])
        return queries[-1]

    def release_nccl_window_tensor_scope_leases(
        inputs: list[object], outputs: list[object]
    ) -> None:
        tensor_scope_events.append(("release", inputs, outputs))

    monkeypatch.setattr(
        torch.ops.trtllm, "has_requested_nccl_window_buffers", has_requested_nccl_window_buffers
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "release_nccl_window_tensor_scope_leases",
        release_nccl_window_tensor_scope_leases,
    )
    layer = TestLayer()
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layer)
    output = [object()]
    try:
        assert layer(output) is output
        assert tensor_scope_events == []
        assert layer(output) is output
        assert [event[0] for event in tensor_scope_events] == ["release"]
        assert tensor_scope_events[0][2] == output
        assert layer(output) is output
        assert [event[0] for event in tensor_scope_events] == ["release", "begin", "end"]
        assert layer(output) is output
    finally:
        for handle in handles:
            handle.remove()

    # A request is never undone, so the allocator is not queried again.
    assert queries == [False, False, False, True]
    assert [event[0] for event in tensor_scope_events] == [
        "release",
        "begin",
        "end",
        "begin",
        "end",
    ]


def test_eager_decoder_layers_share_first_window_request_state(
    tensor_scope_events: list[tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    requested = False
    queries = []

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states: list[object]) -> list[object]:
            nonlocal requested
            requested = True
            return hidden_states

    def has_requested_nccl_window_buffers() -> bool:
        queries.append(requested)
        return requested

    def release_nccl_window_tensor_scope_leases(
        inputs: list[object], outputs: list[object]
    ) -> None:
        tensor_scope_events.append(("release", inputs, outputs))

    monkeypatch.setattr(
        torch.ops.trtllm, "has_requested_nccl_window_buffers", has_requested_nccl_window_buffers
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "release_nccl_window_tensor_scope_leases",
        release_nccl_window_tensor_scope_leases,
    )
    model = torch.nn.Sequential(TestLayer(), TestLayer())
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(model)
    output = [object()]
    try:
        assert model(output) is output
        assert model(output) is output
    finally:
        for handle in handles:
            handle.remove()

    assert queries == [False, True]
    assert [event[0] for event in tensor_scope_events] == [
        "release",
        "begin",
        "end",
        "begin",
        "end",
        "begin",
        "end",
    ]


def test_eager_decoder_layer_request_cache_does_not_reset_on_stale_query(
    tensor_scope_events: list[tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states: list[object]) -> list[object]:
            return hidden_states

    first_query_started = Event()
    second_layer_finished = Event()
    queries = []

    def has_requested_nccl_window_buffers() -> bool:
        first_query = not first_query_started.is_set()
        queries.append(not first_query)
        if first_query:
            first_query_started.set()
            assert second_layer_finished.wait(30)
        return not first_query

    def release_nccl_window_tensor_scope_leases(
        inputs: list[object], outputs: list[object]
    ) -> None:
        tensor_scope_events.append(("release", inputs, outputs))

    monkeypatch.setattr(
        torch.ops.trtllm, "has_requested_nccl_window_buffers", has_requested_nccl_window_buffers
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "release_nccl_window_tensor_scope_leases",
        release_nccl_window_tensor_scope_leases,
    )
    first_layer, second_layer = TestLayer(), TestLayer()
    model = torch.nn.Sequential(first_layer, second_layer)
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(model)
    output = [object()]
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first_call = executor.submit(first_layer, output)
            try:
                assert first_query_started.wait(30)
                assert second_layer(output) is output
            finally:
                second_layer_finished.set()
            assert first_call.result(timeout=30) is output
    finally:
        for handle in handles:
            handle.remove()

    assert queries == [False, True]
    assert [event[0] for event in tensor_scope_events] == ["begin", "end", "begin", "end"]


def test_eager_decoder_layer_scopes_after_failed_first_window_request(
    tensor_scope_events: list[tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed call that makes the first window request leaves its leases to the enclosing scope.

    The enclosing scope's failed exit handles them, and the next call is scoped.
    """
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states: list[object], *, fail: bool = False) -> list[object]:
            if fail:
                raise RuntimeError("layer failed")
            return hidden_states

    # Before the failing call, which makes the first request; before the next call.
    requested_states = [False, True]
    queries = []

    def has_requested_nccl_window_buffers() -> bool:
        queries.append(requested_states[len(queries)])
        return queries[-1]

    def release_nccl_window_tensor_scope_leases(
        inputs: list[object], outputs: list[object]
    ) -> None:
        tensor_scope_events.append(("release", inputs, outputs))

    monkeypatch.setattr(
        torch.ops.trtllm, "has_requested_nccl_window_buffers", has_requested_nccl_window_buffers
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "release_nccl_window_tensor_scope_leases",
        release_nccl_window_tensor_scope_leases,
    )
    layer = TestLayer()
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layer)
    forward_inputs = [object()]
    output = [object()]
    try:
        with pytest.raises(RuntimeError, match="layer failed"):
            with nccl_window_tensor_scope.nccl_window_tensor_scope(forward_inputs):
                layer(output, fail=True)
        assert tensor_scope_events == [
            ("begin", forward_inputs),
            ("end", forward_inputs, [], True),
        ]
        assert layer(output) is output
    finally:
        for handle in handles:
            handle.remove()

    assert queries == [False, True]
    assert [event[0] for event in tensor_scope_events] == ["begin", "end", "begin", "end"]
    assert tensor_scope_events[-1][2:] == (output, False)


def test_nested_eager_layers_release_after_first_window_request(
    tensor_scope_events: list[tuple], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested unscoped layer calls around the first window request each release their leases.

    Each release gets its own call's inputs, passed by keyword or by position. The inner call
    keeps its outputs, then the outer call keeps its own, as nested layer scopes would at their
    exits. Later calls are scoped.
    """
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class InnerLayer(DecoderLayer):
        def forward(self, hidden_states: list[object]) -> list[object]:
            return [object()]

    class OuterLayer(DecoderLayer):
        def __init__(self) -> None:
            super().__init__()
            self.inner = InnerLayer()
            self.inner_inputs = [object()]
            self.inner_outputs: list[list[object]] = []

        def forward(self, hidden_states: list[object]) -> list[object]:
            # By keyword, as models call their decoder layers.
            self.inner_outputs.append(self.inner(hidden_states=self.inner_inputs))
            return hidden_states

    requested_states = [False, False, True]
    queries = []

    def has_requested_nccl_window_buffers() -> bool:
        queries.append(requested_states[len(queries)])
        return queries[-1]

    def release_nccl_window_tensor_scope_leases(
        inputs: list[object], outputs: list[object]
    ) -> None:
        tensor_scope_events.append(("release", inputs, outputs))

    monkeypatch.setattr(
        torch.ops.trtllm, "has_requested_nccl_window_buffers", has_requested_nccl_window_buffers
    )
    monkeypatch.setattr(
        torch.ops.trtllm,
        "release_nccl_window_tensor_scope_leases",
        release_nccl_window_tensor_scope_leases,
    )
    layer = OuterLayer()
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layer)
    output = [object()]
    try:
        assert layer(output) is output
        # The fixture collects a call's inputs as [args, kwargs].
        assert tensor_scope_events == [
            ("release", [(), {"hidden_states": layer.inner_inputs}], layer.inner_outputs[0]),
            ("release", [(output,), {}], output),
        ]
        assert layer(output) is output
    finally:
        for handle in handles:
            handle.remove()

    assert queries == [False, False, True]
    assert [event[0] for event in tensor_scope_events] == [
        "release",
        "release",
        "begin",
        "begin",
        "end",
        "end",
    ]


def test_eager_decoder_layer_hook_allows_no_cuda_output(tensor_scope_events):
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states, **kwargs):
            return None

    layer = TestLayer()
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layer)
    try:
        assert layer([object()]) is None
    finally:
        for handle in handles:
            handle.remove()

    assert [event[0] for event in tensor_scope_events] == ["begin", "end"]
    assert tensor_scope_events[-1][2:] == ([], False)


def test_eager_decoder_layer_hook_propagates_forward_failure(tensor_scope_events):
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states, **kwargs):
            raise RuntimeError("layer failed")

    layer = TestLayer()
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layer)
    try:
        with pytest.raises(RuntimeError, match="layer failed"):
            layer([object()])
    finally:
        for handle in handles:
            handle.remove()

    assert tensor_scope_events[-1][-1] is True


def test_each_decoder_layer_scope_survives_torch_compile():
    from tensorrt_llm._torch.compilation.nccl_window import insert_nccl_window_tensor_scopes
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states, **kwargs):
            return hidden_states + 1

    class TestModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Exceed Dynamo's default specialization limit. A Python forward
            # wrapper used to specialize once per layer and fail this case.
            self.layers = torch.nn.ModuleList(TestLayer() for _ in range(20))

        def forward(self, hidden_states):
            for layer in self.layers:
                hidden_states = layer(hidden_states)
            return hidden_states

    graphs = []

    def capture_graph(gm, _example_inputs):
        insert_nccl_window_tensor_scopes(gm)
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    old_limit = torch._dynamo.config.cache_size_limit
    try:
        torch._dynamo.config.cache_size_limit = 16
        compiled = torch.compile(TestModel(), backend=capture_graph, fullgraph=True)
        result = compiled(torch.zeros(1))
    finally:
        torch._dynamo.config.cache_size_limit = old_limit
        torch._dynamo.reset()

    assert torch.equal(result, torch.full((1,), 20.0))
    targets = [node.target for node in graphs[0].graph.nodes]
    begin = torch.ops.trtllm.begin_nccl_window_tensor_scope.default
    end = torch.ops.trtllm.end_nccl_window_tensor_scope.default
    assert targets.count(begin) == 20
    assert targets.count(end) == 20

    active_scopes = 0
    for target in targets:
        active_scopes += target == begin
        active_scopes -= target == end
        assert active_scopes in (0, 1)
    assert active_scopes == 0


def test_encoder_decoder_scopes_survive_torch_compile():
    from tensorrt_llm._torch.compilation.nccl_window import insert_nccl_window_tensor_scopes
    from tensorrt_llm._torch.models.modeling_bart import (
        BartDecoder,
        BartDecoderLayer,
        BartEncoder,
        BartEncoderLayer,
    )
    from tensorrt_llm._torch.models.modeling_t5 import (
        T5Decoder,
        T5DecoderLayer,
        T5Encoder,
        T5EncoderLayer,
    )
    from tensorrt_llm._torch.models.modeling_whisper import (
        WhisperDecoder,
        WhisperDecoderLayer,
        WhisperEncoder,
        WhisperEncoderLayer,
    )

    is_scoped = nccl_window_tensor_scope.is_nccl_window_tensor_scoped_module
    assert all(
        is_scoped(module_type)
        for module_type in (
            BartEncoder,
            BartEncoderLayer,
            BartDecoder,
            BartDecoderLayer,
            T5Encoder,
            T5EncoderLayer,
            T5Decoder,
            T5DecoderLayer,
            WhisperEncoder,
            WhisperEncoderLayer,
            WhisperDecoder,
            WhisperDecoderLayer,
        )
    )

    scoped = nccl_window_tensor_scope.nccl_window_tensor_scoped_module

    @scoped
    class TestLayer(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states + 1

    @scoped
    class TestStack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = TestLayer()

        def forward(self, hidden_states):
            hidden_states = hidden_states + 1
            hidden_states = self.layer(hidden_states)
            return hidden_states + 1

    class TestModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stack = TestStack()

        def forward(self, hidden_states):
            return self.stack(hidden_states)

    graphs = []

    def capture_graph(gm, _example_inputs):
        insert_nccl_window_tensor_scopes(gm)
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    try:
        result = torch.compile(TestModel(), backend=capture_graph, fullgraph=True)(torch.zeros(1))
    finally:
        torch._dynamo.reset()

    assert torch.equal(result, torch.full((1,), 3.0))
    targets = [node.target for node in graphs[0].graph.nodes]
    assert targets.count(torch.ops.trtllm.begin_nccl_window_tensor_scope.default) == 3
    assert targets.count(torch.ops.trtllm.end_nccl_window_tensor_scope.default) == 3


def test_decoder_layer_scope_survives_aot_with_input_used_before_layer():
    from torch._functorch.aot_autograd import aot_module_simplified

    from tensorrt_llm._torch.compilation.nccl_window import insert_nccl_window_tensor_scopes
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, hidden_states, **kwargs):
            return hidden_states + self.weight

    class TestModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([TestLayer(), TestLayer()])

        def forward(self, hidden_states):
            hidden_states = self.layers[0](hidden_states)
            # This weight is also an input to the next layer. Functionalizing a
            # mutable input list used to move this earlier use after scope begin.
            hidden_states = hidden_states * self.layers[1].weight
            hidden_states = self.layers[1](hidden_states)
            return (hidden_states,)

    aot_graphs = []

    def compile_graph(gm, example_inputs):
        insert_nccl_window_tensor_scopes(gm)

        def lint_graph(aot_gm, _example_inputs):
            aot_gm.graph.lint()
            aot_graphs.append(aot_gm)
            return aot_gm.forward

        return aot_module_simplified(gm, example_inputs, fw_compiler=lint_graph)

    torch._dynamo.reset()
    try:
        compiled = torch.compile(TestModel(), backend=compile_graph, fullgraph=True)
        (result,) = compiled(torch.ones(1))
    finally:
        torch._dynamo.reset()

    assert torch.equal(result, torch.full((1,), 3.0))
    effect_ops = [
        node.args[1]
        for node in aot_graphs[0].graph.nodes
        if node.target is torch.ops.higher_order.with_effects
    ]
    begin = torch.ops.trtllm.begin_nccl_window_tensor_scope.default
    end = torch.ops.trtllm.end_nccl_window_tensor_scope.default
    assert effect_ops == [begin, end, begin, end]


def test_decoder_layer_scope_preserves_concrete_forward_signature():
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states, residual, block_residual=None, **kwargs):
            return hidden_states

    assert list(inspect.signature(TestLayer.forward).parameters) == [
        "self",
        "hidden_states",
        "residual",
        "block_residual",
        "kwargs",
    ]


def test_tensor_scope_compilation_metadata_pins_boundaries_to_primary_stream(monkeypatch):
    from tensorrt_llm._torch.compilation.multi_stream import auto_multi_stream
    from tensorrt_llm._torch.compilation.nccl_window import lower_nccl_window_tensor_scope_effects
    from tensorrt_llm._torch.compilation.utils import inplace_info

    begin = torch.ops.trtllm.begin_nccl_window_tensor_scope.default
    end = torch.ops.trtllm.end_nccl_window_tensor_scope.default
    assert begin not in inplace_info()
    assert end not in inplace_info()

    graph = torch.fx.Graph()
    effect_token = graph.placeholder("effect_token")
    hidden_states = graph.placeholder("hidden_states")
    begin_node = graph.call_function(
        torch.ops.higher_order.with_effects,
        args=(effect_token, begin, [hidden_states]),
    )
    next_token = graph.call_function(getitem, args=(begin_node, 0))
    output = graph.call_function(torch.ops.aten.add.Tensor, args=(hidden_states, 1))
    end_node = graph.call_function(
        torch.ops.higher_order.with_effects,
        args=(next_token, end, [hidden_states], [output], False),
    )
    final_token = graph.call_function(getitem, args=(end_node, 0))
    graph.output((final_token, output))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    lower_nccl_window_tensor_scope_effects(gm)
    scope_nodes = [
        node for node in graph.nodes if node.op == "call_function" and node.target in (begin, end)
    ]
    assert [node.target for node in scope_nodes] == [begin, end]
    assert all(node.target is not torch.ops.higher_order.with_effects for node in graph.nodes)
    graph_output = next(node for node in graph.nodes if node.op == "output")
    assert graph_output.args[0][0] is effect_token

    monkeypatch.setattr(auto_multi_stream, "estimate_time", lambda _node: 1)
    dag = auto_multi_stream.MultiStreamDAG(gm)
    dag.assign_streams(2)

    begin_node, end_node = scope_nodes
    assert dag.nodes[begin_node].stream.id == 0
    assert dag.nodes[end_node].stream.id == 0
    assert dag.nodes[begin_node] in dag.nodes[output].in_edges.values()
    assert dag.nodes[output] in dag.nodes[end_node].in_edges.values()
    assert dag.nodes[end_node] in dag.exit_node.in_edges.values()


@pytest.mark.parametrize("fails", [False, True])
def test_decoder_warmup_scope_uses_device_buffer_for_host_only_batch(
    monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.graphs import DecoderCudaGraphs
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

    events: list[str] = []

    def begin(inputs: list[torch.Tensor]) -> int:
        assert len(inputs) == 1 and inputs[0] is input_buffer
        events.append("begin")
        return 0

    def end(
        inputs: list[torch.Tensor],
        outputs: list[torch.Tensor],
        failed: bool,
        entry_depth: int,
    ) -> None:
        assert entry_depth == 0 and failed is fails
        assert len(outputs) == 1 and outputs[0] is input_buffer
        events.append("end")

    def forward(*args: object, **kwargs: object) -> torch.Tensor:
        assert events == ["begin"]
        events.append("forward")
        if fails:
            raise RuntimeError("warmup failed")
        return output

    monkeypatch.setattr(torch.ops.trtllm.begin_nccl_window_tensor_scope, "tracked", begin)
    monkeypatch.setattr(torch.ops.trtllm.end_nccl_window_tensor_scope, "tracked", end)
    graphs = object.__new__(DecoderCudaGraphs)
    graphs._forward_warmup = forward
    graphs._lora_cache_handoff = None
    with FakeTensorMode():
        input_buffer = torch.empty(4, device="cuda")
        output = torch.empty(4, device="cuda")
        graphs._warmup_inputs = input_buffer
        with (
            pytest.raises(RuntimeError, match="warmup failed")
            if fails
            else contextlib.nullcontext()
        ):
            graphs.forward_discarded_warmup(
                ScheduledRequests(), None, enable_spec_decode=False, runtime_draft_len=0
            )
    assert events == ["begin", "forward", "end"]


def test_fast_tensor_collectors_match_generic_traversal() -> None:
    from tensorrt_llm._torch.utils import Fp4QuantizedTensor, MxFp8QuantizedTensor

    class Ids(list):
        pass

    @dataclass
    class Metadata:
        seq_lens: torch.Tensor
        request_ids: Ids

    with FakeTensorMode():
        hidden, residual, packed, scale, fp8, fp8_scale, seq_lens = (
            torch.empty(2, device="cuda") for _ in range(7)
        )
    cpu = torch.ones(2)
    fp4 = Fp4QuantizedTensor(packed, scale)
    mxfp8 = MxFp8QuantizedTensor(fp8, fp8_scale)
    metadata = Metadata(seq_lens, Ids(range(5)))
    nested = [hidden, (fp4, None, 3), {"m": metadata, "t": residual}]
    nested.append(nested)
    values = [
        hidden,
        cpu,
        None,
        7,
        "name",
        fp4,
        mxfp8,
        metadata,
        nested,
        (hidden, residual),
        (hidden, metadata, [residual, hidden]),
        {"a": fp4, "b": (mxfp8, seq_lens)},
    ]

    def generic(value, include_dataclasses=True):
        tensors = []
        nccl_window_tensor_scope._cuda_tensors(
            value, tensors, include_dataclasses=include_dataclasses
        )
        return list(map(id, tensors))

    for value in values:
        tensors = []
        nccl_window_tensor_scope._output_cuda_tensors(value, tensors)
        assert list(map(id, tensors)) == generic(value)

    args = (hidden, nested, metadata, None, fp4)
    kwargs = {"residual": residual, "metadata": metadata, "pair": (mxfp8, nested), "n": 2}
    kwargs["args_alias"] = args
    kwargs["kwargs_cycle"] = kwargs
    tensors = nccl_window_tensor_scope._module_call_cuda_tensors(args, kwargs)
    assert list(map(id, tensors)) == generic((args, kwargs), include_dataclasses=False)

    args = (hidden, kwargs)
    kwargs["args_alias"] = args
    tensors = nccl_window_tensor_scope._module_call_cuda_tensors(args, kwargs)
    assert list(map(id, tensors)) == generic((args, kwargs), include_dataclasses=False)


@pytest.mark.parametrize("instance_forward", [False, True])
def test_eager_decoder_layer_scope_keeps_module_call_fast_path(
    instance_forward: bool,
) -> None:
    from tensorrt_llm._torch.modules.decoder_layer import DecoderLayer

    class TestLayer(DecoderLayer):
        def forward(self, hidden_states, **kwargs):
            return hidden_states

    layer = TestLayer()
    if instance_forward:
        layer.forward = lambda hidden_states: hidden_states
    original_forward = layer.forward
    original_signature = inspect.signature(layer.forward)
    handles = nccl_window_tensor_scope.install_eager_nccl_window_tensor_scopes(layer)
    output = torch.ones(1)
    try:
        assert not layer._forward_pre_hooks and not layer._forward_hooks
        assert inspect.signature(layer.forward) == original_signature
        assert layer(output) is output and layer(output) is output
    finally:
        for handle in handles:
            handle.remove()
            handle.remove()
    assert ("forward" in layer.__dict__) is instance_forward
    assert layer.forward == original_forward
    assert layer(output) is output


def test_promote_synchronized_releases_reads_epoch_before_sync(monkeypatch):
    events = []
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "get_nccl_window_buffer_release_epoch",
        lambda: events.append("epoch") or 7,
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.cuda, "synchronize", lambda: events.append("synchronize")
    )
    monkeypatch.setattr(
        nccl_window_graph.torch.ops.trtllm,
        "promote_nccl_window_buffer_releases",
        lambda device, epoch: events.append(("promote", device, epoch)),
    )
    monkeypatch.setattr(nccl_window_graph.torch.cuda, "current_device", lambda: 0)

    nccl_window_graph.promote_synchronized_nccl_window_releases()

    assert events == ["epoch", "synchronize", ("promote", 0, 7)]


@pytest.mark.parametrize("configured", [False, True])
def test_preallocation_uses_metadata_without_dummy_storage(monkeypatch, configured):
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import AllReduceRunner

    input_tensor = torch.ones((3, 8), dtype=torch.float32)
    calls = []

    def prepare(*args):
        calls.append(args)
        return len(calls) > 1

    monkeypatch.setattr(torch.ops.trtllm.preallocate_nccl_window_buffer, "bytes", prepare)

    def reject_dummy_allocation(*args, **kwargs):
        pytest.fail("Preallocation must not allocate a dummy tensor")

    monkeypatch.setattr(torch, "empty", reject_dummy_allocation)
    metadata = dict(max_num_tokens=16, hidden_size=8, dtype=torch.float16) if configured else {}
    expected_bytes = 2 * 16 * 8 * 2 if configured else 3 * 8 * 4
    # Retry failed preparation and recheck availability after successful preparation.
    for expected_calls in (1, 2, 3):
        AllReduceRunner._maybe_preallocate_buffers(
            input_tensor, [0, 1], do_preparation=True, **metadata
        )
        assert len(calls) == expected_calls
    for call in calls:
        assert call[0] is input_tensor
        assert call[1:] == ([0, 1], 2, expected_bytes)

    # A wider tensor/configuration needs a larger window, even at the same token count.
    if configured:
        metadata["hidden_size"] = 16
    else:
        input_tensor = input_tensor.repeat(1, 2)
    AllReduceRunner._maybe_preallocate_buffers(
        input_tensor, [0, 1], do_preparation=True, **metadata
    )
    assert len(calls) == 4
    assert calls[3][3] == 2 * expected_bytes


@pytest.mark.parametrize("is_capturing", [False, True])
def test_preallocation_rechecks_native_buffers(monkeypatch, is_capturing):
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import AllReduceRunner

    with FakeTensorMode():
        input_tensor = torch.ones((3, 8), dtype=torch.float32, device="cuda:0")
    calls = []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: is_capturing)

    def prepare(*args):
        calls.append(args)
        return True

    monkeypatch.setattr(torch.ops.trtllm.preallocate_nccl_window_buffer, "bytes", prepare)
    for expected_calls in (1, 2):
        AllReduceRunner._maybe_preallocate_buffers(input_tensor, [0, 1], do_preparation=True)
        assert len(calls) == expected_calls
    for call in calls:
        assert call[0] is input_tensor
        assert call[1:] == ([0, 1], 2, 3 * 8 * 4)


def test_preallocation_preserves_legacy_and_byte_size_signatures():
    input_tensor = torch.ones((3, 8), dtype=torch.float32)
    op = torch.ops.trtllm.preallocate_nccl_window_buffer
    assert op(input_tensor, [0, 1], 2) is None
    assert op.bytes(input_tensor, [0, 1], 2, 1024) is False
    with FakeTensorMode():
        fake_input = torch.ones((3, 8), dtype=torch.float32)
        assert op(fake_input, [0, 1], 2) is None
        assert op.bytes(fake_input, [0, 1], 2, 1024) is False
