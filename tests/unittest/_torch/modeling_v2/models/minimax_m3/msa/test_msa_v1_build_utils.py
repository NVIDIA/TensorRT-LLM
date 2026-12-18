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
from msa_v1_q8kv4.attention.decode.q8kv4 import jit as attention_jit
from msa_v1_q8kv4.indexer.decode import plan as plan_module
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
    """Simulated devices and CUDA Graph captures: the current device, and the ID of the capture each device's
    current stream records into (absent outside capture)."""

    def __init__(self):
        self.current = torch.device("cuda", 0)
        self.capture_ids = {}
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

    def is_current_stream_capturing(self):
        return self.current in self.capture_ids

    def current_capture_id(self):
        self.queries += 1
        return self.capture_ids.get(self.current)


@pytest.fixture
def captures(monkeypatch):
    fake = _FakeCaptures()
    monkeypatch.setattr(torch.cuda, "device", fake.device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", fake.is_current_stream_capturing)
    monkeypatch.setattr(plan_module, "_current_capture_id", fake.current_capture_id)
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
