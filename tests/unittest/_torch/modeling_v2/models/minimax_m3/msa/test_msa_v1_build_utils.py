# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MSA v1 host logic that needs no GPU: the JIT cache root, the atomic publication of generated files, and the
CUDA Graph capture rules of the decode wrappers (on simulated devices and captures)."""

import contextlib
import threading
from pathlib import Path

import pytest
import torch
from msa_v1_q8kv4 import _build_utils
from msa_v1_q8kv4.attention.decode.q8kv4 import interface as attention_interface
from msa_v1_q8kv4.attention.decode.q8kv4 import jit as attention_jit
from msa_v1_q8kv4.indexer.decode import plan as plan_module
from msa_v1_q8kv4.indexer.decode.q8kv4 import interface as indexer_interface
from msa_v1_q8kv4.indexer.decode.q8kv4 import jit as indexer_jit

pytestmark = pytest.mark.cpu_only

_TIMEOUT_S = 10


def test_the_cache_root_follows_torch_extensions_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    root = _build_utils.cache_root()
    assert root == tmp_path / "mv2_m31_msa_v1"
    assert root.is_dir()


@pytest.mark.parametrize("jit", [attention_jit, indexer_jit], ids=["attention", "indexer"])
def test_generated_files_are_published_whole(tmp_path: Path, jit):
    path = tmp_path / "kernel.cu"
    jit._write_text_if_changed(path, "first")
    mtime = path.stat().st_mtime_ns
    jit._write_text_if_changed(path, "first")
    assert path.stat().st_mtime_ns == mtime
    jit._write_text_if_changed(path, "second")
    assert path.read_text() == "second"
    assert [p.name for p in tmp_path.iterdir()] == ["kernel.cu"]


@pytest.mark.parametrize("jit", [attention_jit, indexer_jit], ids=["attention", "indexer"])
def test_readers_see_the_old_file_until_publication(tmp_path: Path, monkeypatch, jit):
    path = tmp_path / "kernel.cu"
    jit._write_text_if_changed(path, "first")

    replace = jit.os.replace
    staged = threading.Event()
    publish = threading.Event()

    def paused_replace(source, destination):
        staged.set()
        assert publish.wait(_TIMEOUT_S)
        replace(source, destination)

    monkeypatch.setattr(jit.os, "replace", paused_replace)
    writer = threading.Thread(target=jit._write_text_if_changed, args=(path, "second"))
    writer.start()
    try:
        # The writer stages the new content and stops before publishing it.
        assert staged.wait(_TIMEOUT_S)
        assert path.read_text() == "first"
    finally:
        publish.set()
        writer.join(_TIMEOUT_S)
    assert not writer.is_alive()
    assert path.read_text() == "second"


class _FakeCaptures:
    """Simulated devices, streams and CUDA Graph captures: the current device, the ID of the capture each device's
    current stream records into (absent outside capture), and each device's current stream handle (default 0)."""

    def __init__(self):
        self.current = torch.device("cuda", 0)
        self.capture_ids = {}
        self.streams = {}
        self.queries = 0

    @contextlib.contextmanager
    def device(self, device):
        previous, self.current = self.current, torch.device(device)
        try:
            yield
        finally:
            self.current = previous

    @contextlib.contextmanager
    def capture(self, capture_id, device=None):
        """Record into capture `capture_id` on `device` (default: the current one); a raise inside aborts it."""
        device = self.current if device is None else torch.device(device)
        self.capture_ids[device] = capture_id
        try:
            yield
        finally:
            del self.capture_ids[device]

    @contextlib.contextmanager
    def stream(self, handle):
        """Make stream `handle` current on the current device (in a capture: a stream forked into it)."""
        previous = self.streams.get(self.current, 0)
        self.streams[self.current] = handle
        try:
            yield
        finally:
            self.streams[self.current] = previous

    def is_current_stream_capturing(self):
        return self.current in self.capture_ids

    def current_capture(self):
        self.queries += 1
        if self.current not in self.capture_ids:
            return None
        return self.capture_ids[self.current], self.streams.get(self.current, 0)


@pytest.fixture
def captures(monkeypatch):
    fake = _FakeCaptures()
    monkeypatch.setattr(torch.cuda, "device", fake.device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake.is_current_stream_capturing)
    monkeypatch.setattr(plan_module, "_current_capture", fake.current_capture)
    monkeypatch.setattr(plan_module, "tvm_ffi", None)
    return fake


def _new_plan(device="cuda:0"):
    """A decode indexer plan whose update launches nothing, in the state its constructor leaves."""
    plan = object.__new__(plan_module.BatchDecodeIndexerPlan)
    plan.device = torch.device(device)
    plan._compiled = lambda *args: None
    plan._tensors = ()
    plan._args = ()
    plan._initialized = False
    plan._update_captures = set()
    return plan


def _refused(plan):
    with pytest.raises(RuntimeError, match=r"update\(\) must precede run\(\)"):
        plan._require_updated()


def test_a_fresh_plan_refuses_a_run(captures):
    plan = _new_plan()
    _refused(plan)
    with captures.capture(1):
        _refused(plan)


def test_a_run_needs_the_update_of_its_own_capture(captures):
    plan = _new_plan()
    with captures.capture(1):
        plan.update()
        plan._require_updated()
    # Graph 2 would replay its run() alone, before or without graph 1's update.
    with captures.capture(2):
        _refused(plan)


def test_each_capture_that_records_an_update_serves_only_its_own_runs(captures):
    plan = _new_plan()
    with captures.capture(1):
        plan.update()
    with captures.capture(2):
        plan.update()
        plan._require_updated()
    with captures.capture(1):
        plan._require_updated()
    with captures.capture(3):
        _refused(plan)


def test_a_run_needs_the_update_on_its_own_stream_of_the_capture(captures):
    plan = _new_plan()
    with captures.capture(1):
        plan.update()
        plan._require_updated()
        # A stream forked into the same capture may lack an event edge after the update.
        with captures.stream(7):
            _refused(plan)
            plan.update()
            plan._require_updated()
        plan._require_updated()


def test_after_an_eager_update_any_stream_may_run(captures):
    plan = _new_plan()
    plan.update()
    with captures.capture(1), captures.stream(7):
        plan._require_updated()


def test_a_captured_update_does_not_ready_eager_runs(captures):
    plan = _new_plan()
    with captures.capture(1):
        plan.update()
    _refused(plan)


def test_an_aborted_capture_leaves_no_readiness(captures):
    plan = _new_plan()
    with pytest.raises(ValueError), captures.capture(1):
        plan.update()
        raise ValueError("capture failed")
    _refused(plan)
    with captures.capture(2):
        _refused(plan)


def test_an_eager_update_readies_every_later_run(captures):
    plan = _new_plan()
    with captures.capture(1):
        plan.update()
    plan.update()
    assert plan._update_captures == set()
    plan._require_updated()
    with captures.capture(2):
        plan._require_updated()


def test_an_initialized_plan_queries_no_capture_state(captures):
    plan = _new_plan()
    plan.update()
    queries = captures.queries
    for capture_id in (None, 1):
        with captures.capture(capture_id) if capture_id else contextlib.nullcontext():
            plan.update()
            plan._require_updated()
    assert captures.queries == queries


def test_readiness_follows_the_capture_on_the_plan_device(captures):
    plan = _new_plan("cuda:1")
    with captures.capture(1, device="cuda:1"):
        plan.update()
        # The current device (0) is not capturing; the plan's device (1) records into capture 1.
        plan._require_updated()
    with captures.capture(1, device="cuda:0"):
        _refused(plan)


class _FakeSharedPlan:
    """A shared plan that accepts any binding."""

    num_workers = 1

    def __init__(self):
        self._scheduler_buffer = torch.empty(4, dtype=torch.uint8)
        self._seq_lens = torch.empty(2, dtype=torch.int32)

    def _check_binding(self, seq_lens, *, max_pages, num_index_heads, query_length):
        pass

    def _require_updated(self):
        pass


@pytest.fixture
def host_wrappers(monkeypatch):
    """Makes proxy-score wrappers on host buffers, with no extension or device behind them. Returns the maker
    (taking use_cuda_graph) and a set that holds the devices whose current stream is capturing."""
    capturing = set()
    monkeypatch.setattr(indexer_interface, "_check_metadata", lambda page_table, seq_lens: None)
    monkeypatch.setattr(indexer_interface, "_is_capturing", lambda device: device in capturing)
    monkeypatch.setattr(indexer_interface, "load_extension", lambda device, **kwargs: None)

    class _OwnedPlan(_FakeSharedPlan):
        def __init__(self, seq_lens, *, max_pages, num_index_heads, query_length, workspace_buffer):
            super().__init__()
            self._source_lengths = seq_lens
            self.max_pages = max_pages
            self.num_index_heads = num_index_heads
            self.query_length = query_length

        def update(self):
            pass

    monkeypatch.setattr(indexer_interface, "BatchDecodeIndexerPlan", _OwnedPlan)

    def make(use_cuda_graph):
        page_table = torch.zeros(2, 4, dtype=torch.int32)
        seq_lens = torch.zeros(2, dtype=torch.int32)
        buffers = (
            {"page_table_buffer": page_table, "seq_lens_buffer": seq_lens} if use_cuda_graph else {}
        )
        wrapper = indexer_interface._BatchDecodeProxyScoreWrapper(
            use_cuda_graph=use_cuda_graph, **buffers
        )
        return wrapper, page_table, seq_lens

    return make, capturing


@pytest.fixture
def graph_wrapper(host_wrappers):
    """A CUDA Graph mode proxy-score wrapper on host buffers, with no extension or device behind it."""
    make, _ = host_wrappers
    return make(True)


_FIXED = "CUDA Graph mode fixes the shared plan"


@pytest.mark.parametrize("change", ["num_index_heads", "query_length", "other_plan", "owned_plan"])
def test_graph_mode_fixes_a_shared_plan_and_its_geometry(graph_wrapper, change):
    wrapper, page_table, seq_lens = graph_wrapper
    shared = _FakeSharedPlan()
    planned = {"num_index_heads": 2, "query_length": 8, "shared_plan": shared}
    wrapper.plan(page_table, seq_lens, **planned)
    wrapper.plan(page_table, seq_lens, **planned)
    replanned = dict(planned)
    if change == "num_index_heads":
        replanned["num_index_heads"] = 4
    elif change == "query_length":
        replanned["query_length"] = 4
    elif change == "other_plan":
        replanned["shared_plan"] = _FakeSharedPlan()
    else:
        replanned["shared_plan"] = None
    with pytest.raises(ValueError, match=_FIXED):
        wrapper.plan(page_table, seq_lens, **replanned)
    assert wrapper._shared_plan is shared
    assert (wrapper._num_index_heads, wrapper._query_length) == (2, 8)


def test_graph_mode_keeps_its_owned_plan(graph_wrapper):
    wrapper, page_table, seq_lens = graph_wrapper
    wrapper.plan(page_table, seq_lens, num_index_heads=1, query_length=8)
    owned = wrapper._shared_plan
    wrapper.plan(page_table, seq_lens, num_index_heads=1, query_length=8)
    assert wrapper._shared_plan is owned
    for replanned in (
        {"num_index_heads": 2},
        {"query_length": 4},
        {"shared_plan": _FakeSharedPlan()},
    ):
        with pytest.raises(ValueError, match=_FIXED):
            wrapper.plan(
                page_table, seq_lens, **{"num_index_heads": 1, "query_length": 8, **replanned}
            )
    assert wrapper._shared_plan is owned


def _run_planned(wrapper, page_table, seq_lens, capturing):
    """Plan outside capture, then run on a host q while the metadata device's stream captures: a refused run
    raises RuntimeError, an admitted one passes the capture checks and stops at the host q (ValueError)."""
    wrapper.plan(page_table, seq_lens, num_index_heads=1, query_length=8)
    q = torch.zeros(2, 8, 1, 128)
    capturing.add(page_table.device)
    try:
        wrapper.run(q, None, None, out=torch.zeros(1, 16, 4))
    finally:
        capturing.discard(page_table.device)


def test_a_wrapper_outside_graph_mode_refuses_a_captured_run(host_wrappers):
    make, capturing = host_wrappers
    with pytest.raises(RuntimeError, match="only with use_cuda_graph=True"):
        _run_planned(*make(False), capturing)


def test_a_graph_mode_wrapper_admits_a_captured_run(host_wrappers):
    make, capturing = host_wrappers
    with pytest.raises(ValueError, match="q must be a CUDA tensor"):
        _run_planned(*make(True), capturing)


def test_a_wrapper_outside_graph_mode_admits_an_eager_run(host_wrappers):
    make, _ = host_wrappers
    wrapper, page_table, seq_lens = make(False)
    wrapper.plan(page_table, seq_lens, num_index_heads=1, query_length=8)
    with pytest.raises(ValueError, match="q must be a CUDA tensor"):
        wrapper.run(torch.zeros(2, 8, 1, 128), None, None, out=torch.zeros(1, 16, 4))


@pytest.fixture
def attention_plan(monkeypatch, captures):
    """Plans the decode attention on host metadata, with no extension or device behind it."""
    monkeypatch.setattr(
        attention_interface, "_check_cuda_contiguous", lambda tensor, **kwargs: None
    )
    monkeypatch.setattr(
        attention_interface, "_check_same_device", lambda reference, tensor, **kwargs: None
    )
    monkeypatch.setattr(
        attention_interface, "_prepare_decode_plan", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(attention_jit, "_validate_gqa_arch", lambda gqa, device: None)
    batch, q_len, kv_heads = 2, 1, 1
    topk = torch.zeros(batch * q_len, kv_heads, 16, dtype=torch.int32)
    page_table = torch.zeros(batch, 4, dtype=torch.int32)
    seq_lens = torch.zeros(batch, dtype=torch.int32)

    def plan():
        attention_interface.BatchDecodeWithPagedKVCacheWrapper().plan(
            topk, page_table, seq_lens, q_len_per_req=q_len, num_q_heads=8, num_kv_heads=kv_heads
        )

    return plan, page_table.device


def test_attention_plan_refuses_capture_on_the_metadata_device(attention_plan, captures):
    plan, metadata_device = attention_plan
    with captures.capture(1, device=metadata_device):
        with pytest.raises(RuntimeError, match="outside CUDA Graph capture"):
            plan()
    # Only the current device (not the metadata's) is capturing.
    with captures.capture(1):
        plan()
