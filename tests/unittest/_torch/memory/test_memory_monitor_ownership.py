# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Who owns the monitor's process-wide state: the allocator recording, the
KV pool readings, the registered KV caches and the startup plan.

CPU only: the allocator and the managers are faked.
"""

from unittest.mock import Mock

import pytest
import torch
from memory_monitor_test_utils import GIB, MB, FakeKvManager, capability, kv_stats

from tensorrt_llm._torch.memory.monitor import pools, providers, startup, tagging, triggers
from tensorrt_llm._torch.memory.monitor.capture import _run_checks
from tensorrt_llm._torch.memory.monitor.frame import DeviceReading, TorchReading, build_frame
from tensorrt_llm._torch.memory.monitor.providers.kv_cache import (
    KvCacheProvider,
    KvCacheProviderV1,
    KvCacheProviderV2,
)
from tensorrt_llm._torch.memory.monitor.report import render
from tensorrt_llm._torch.memory.monitor.schema import Basis, Category, Entry, Placement, Source

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _full_mode(monkeypatch):
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")
    yield
    monkeypatch.setattr(tagging, "_recording", False)
    pools.clear_registered_pools()


def _fake_recorder(monkeypatch):
    """Fake allocator history: records what the monitor asks of it."""
    calls = []
    memory = torch.cuda.memory
    monkeypatch.setattr(tagging, "tagging_supported", lambda: True)
    monkeypatch.setattr(tagging, "history_recording_active", lambda: False)
    monkeypatch.setattr(
        memory, "_record_memory_history", lambda *a, **k: calls.append(("record", a, k))
    )
    monkeypatch.setattr(memory, "_get_memory_metadata", lambda: "")
    monkeypatch.setattr(memory, "_set_memory_metadata", lambda name: calls.append(("tag", name)))
    return calls


def test_tag_writes_only_inside_our_window(monkeypatch):
    calls = _fake_recorder(monkeypatch)

    # Someone else's recording, or none: the label would land on their trace.
    with tagging.tag("sampler"):
        pass
    assert not [c for c in calls if c[0] == "tag"], "tagged outside the window"
    assert not tagging._windows, "a window outside the recording"

    assert tagging.start_tagging_window()
    with tagging.tag("sampler"):
        pass
    assert ("tag", "sampler") in calls
    assert [w[2] for w in tagging._windows] == ["sampler"]

    tagging.stop_tagging_window()
    calls.clear()
    with tagging.tag("sampler"):
        pass
    assert not [c for c in calls if c[0] == "tag"], "tagged after the window closed"


def test_live_blocks_read_only_the_current_device(monkeypatch):
    def segment(device, address):
        block = {"address": address, "size": MB, "state": "active_allocated"}
        return {"device": device, "segment_pool_id": (0, 0), "blocks": [block]}

    snapshot = {"segments": [segment(0, 0x1000), segment(1, 0x2000)]}
    monkeypatch.setattr(torch.cuda.memory, "_snapshot", lambda *a, **k: snapshot)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert [b[0] for b in tagging._live_blocks()] == [0x2000], "another device's blocks"


def _startup(monkeypatch, *, raises: type[BaseException] | None):
    """Run a startup window with the recorder, stacks and report faked."""
    events = []
    monkeypatch.setattr(tagging, "start_tagging_window", lambda: _start(monkeypatch, events))
    monkeypatch.setattr(tagging, "stop_tagging_window", lambda: _stop(monkeypatch, events))
    monkeypatch.setattr(tagging, "freeze_tag_map", lambda: tagging.TagSnapshot(supported=True))
    monkeypatch.setattr(tagging, "stacks_enabled", lambda: True)
    monkeypatch.setattr(
        tagging, "start_stack_recording", lambda: events.append("start stacks") or True
    )
    monkeypatch.setattr(tagging, "stop_stack_recording", lambda: events.append("stop stacks"))
    monkeypatch.setattr(tagging, "_log_window_result", lambda *a, **k: None)
    with pytest.raises(raises) if raises else _nothing():
        with tagging.startup_window():
            if raises:
                raise raises("startup failed")
    return events


def _start(monkeypatch, events):
    monkeypatch.setattr(tagging, "_recording", True)
    events.append("start window")
    return True


def _stop(monkeypatch, events):
    monkeypatch.setattr(tagging, "_recording", False)
    events.append("stop window")


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def test_stack_recording_follows_only_a_completed_startup(monkeypatch):
    providers.clear_registered_providers()
    try:
        for failure in (ValueError, KeyboardInterrupt):
            providers.clear_registered_providers()
            providers.begin_executor()
            events = _startup(monkeypatch, raises=failure)
            # Nobody is left to stop a recording a failed startup started.
            assert "start stacks" not in events, failure
            assert events[-1] == "stop window", failure
            assert not tagging.tagging_window_active()

        providers.clear_registered_providers()
        token = providers.begin_executor()
        events = _startup(monkeypatch, raises=None)
        assert events == ["start window", "start stacks"]
        assert not tagging.tagging_window_active(), "the tagging window ended"

        # The executor that started stack recording stops it as it ends, and
        # another executor's shutdown does not.
        events.clear()
        tagging.forget_startup_of(object())
        assert events == []
        tagging.forget_startup_of(token)
        assert events == ["stop stacks"]
    finally:
        providers.clear_registered_providers()
        tagging.forget_startup_of(tagging._startup_executor)


def test_pool_check_runs_on_the_reading_it_came_from(monkeypatch):
    manager = FakeKvManager(kv_stats(100, 30, 20))
    provider = KvCacheProviderV2(manager)
    read = Mock(wraps=manager.get_storage_statistics)
    monkeypatch.setattr(manager, "get_storage_statistics", read)
    rows = {}
    providers.collect_all([provider], pool_rows=rows)
    read.assert_called_once()
    assert list(rows) == ["kv_cache.main"]

    # Another report reads the pool while it is inconsistent ...
    manager._stats = [kv_stats(100, 70, 50)]
    other = {}
    providers.collect_all([provider], pool_rows=other)
    assert not _run_checks({}, 0, other)[-1].passed

    # ... which must not change what the first report checks.
    assert _run_checks({}, 0, rows)[-1].passed
    assert not hasattr(provider, "last_pool_group_rows"), "no reading kept on the provider"


@pytest.mark.post_merge
def test_released_kv_cache_stops_being_reported(monkeypatch):
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType

    class _V1:
        def get_kv_cache_stats(self):
            return type("Stats", (), {"allocated_bytes": GIB})()

        def shutdown(self):
            pass

    providers.clear_registered_providers()
    try:
        sizing, other = _V1(), _V1()
        providers.begin_executor()
        providers.register_provider(KvCacheProviderV1(sizing, "main"))
        providers.register_provider(KvCacheProviderV1(other, "draft"))
        resources = {
            ResourceManagerType.KV_CACHE_MANAGER: sizing,
            ResourceManagerType.DRAFT_KV_CACHE_MANAGER: None,
        }
        # The sizing manager outlives its release (``sizing`` is still held
        # here), and V1 keeps reporting the bytes it allocated.
        KvCacheCreator.teardown_managers(None, resources)
        left = [p for p in providers.default_providers() if isinstance(p, KvCacheProvider)]
        assert [p._manager for p in left] == [other], "only the released pool is dropped"
    finally:
        providers.clear_registered_providers()


def test_sleep_release_lasts_as_long_as_the_monitored_executor(monkeypatch):
    """``release_with_tag`` releases every blob under the tag in the process;
    the monitor keeps that state until the executor it follows ends."""
    providers.clear_registered_providers()
    try:
        manager = FakeKvManager(kv_stats(10, 10, 0))
        monitored = providers.begin_executor()
        providers.register_provider(KvCacheProviderV2(manager))
        pools.register_pool((7, 1), "sleep: kv_cache", sleep_tag="kv_cache")
        other = providers.begin_executor()

        pools.mark_released(["kv_cache"])
        providers.end_executor(other)
        (provider,) = [p for p in providers.default_providers() if isinstance(p, KvCacheProvider)]
        physical = [e for e in provider.collect() if e.basis is Basis.PHYSICAL_BACKING]
        assert physical and all(e.released for e in physical), "the monitored pool is released"
        providers.end_executor(monitored)
        assert not pools.is_tag_released("kv_cache"), "a new executor starts awake"
    finally:
        providers.clear_registered_providers()
        pools.clear_registered_pools()


def test_another_executors_sleep_does_not_release_the_monitored_kv_cache():
    """The monitored executor's KV cache is not a sleep-mode blob without
    ``sleep_config``, so ``release_with_tag("kv_cache")`` from another
    executor in the process leaves it resident."""
    providers.clear_registered_providers()
    pools.clear_registered_pools()
    try:
        manager = FakeKvManager(kv_stats(10, 10, 0))  # the provider holds it weakly
        monitored = providers.begin_executor()
        providers.register_provider(KvCacheProviderV2(manager))
        other = providers.begin_executor()
        # Only the other executor runs with sleep_config.
        pools.register_pool((7, 2), "sleep: kv_cache", sleep_tag="kv_cache")
        pools.mark_released(["kv_cache"])

        assert not pools.is_tag_released("kv_cache")
        (provider,) = [p for p in providers.default_providers() if isinstance(p, KvCacheProvider)]
        physical = [e for e in provider.collect() if e.basis is Basis.PHYSICAL_BACKING]
        assert physical and not any(e.released for e in physical), "the pool is resident"
        providers.end_executor(other)
        providers.end_executor(monitored)
    finally:
        providers.clear_registered_providers()
        pools.clear_registered_pools()


def test_plan_compares_against_the_kv_pools_only():
    entries = [
        Entry(
            Category.KV_CACHE_POOL,
            10 * GIB,
            Source.COMPONENT,
            Placement.NON_TORCH,
            Basis.PHYSICAL_BACKING,
            owner="kv_cache.main",
        ),
        # Buffers the KV cache step allocated in PyTorch: in the KV cache
        # group, but already part of the plan's non-KV peak.
        Entry(
            Category.KV_CACHE_AUX,
            GIB,
            Source.TAG,
            Placement.TORCH_DEFAULT,
            Basis.LOGICAL,
            owner="kv_cache",
        ),
    ]
    frame = build_frame(
        DeviceReading(total=80 * GIB, free=63 * GIB, process_used=17 * GIB),
        TorchReading(reserved=7 * GIB, live=7 * GIB),
        entries,
    )
    startup.clear()
    startup.record_memory_plan(non_kv_peak=7 * GIB, activation=None)
    try:
        text = render(frame, capability())
    finally:
        startup.clear()
    (line,) = [line for line in text.splitlines() if "Startup plan" in line]
    assert "KV cache 10.00 GiB = 17.00 GiB" in line, line
    assert "(+0.00)" in line, line


def test_a_failure_not_about_memory_gets_no_advice():
    from tensorrt_llm._torch.memory.monitor.capture import MonitorCapture, _advice, render_capture
    from tensorrt_llm._torch.memory.monitor.summary import group_totals

    pool = Entry(
        Category.KV_CACHE_POOL,
        10 * GIB,
        Source.COMPONENT,
        Placement.NON_TORCH,
        Basis.PHYSICAL_BACKING,
        owner="kv_cache.main",
    )
    frame = build_frame(
        DeviceReading(total=80 * GIB, free=68 * GIB, process_used=12 * GIB),
        TorchReading(reserved=GIB, live=GIB),
        [pool],
    )
    startup.clear()
    startup.set_stage_advice({"kv_cache": "KV cache"}, {"kv_cache": "reduce the fraction"})
    try:
        texts = {
            advise: render_capture(
                MonitorCapture(
                    frame=frame,
                    capability=capability(),
                    tag="startup_failed",
                    timestamp_ns=1,
                    totals=group_totals(frame),
                    startup_tagging_supported=False,
                    pid=1,
                    rank=0,
                    device_index=0,
                    headline="STARTUP FAILED while creating: KV cache.",
                    advice=_advice() if advise else {},
                )
            )
            for advise in (True, False)
        }
    finally:
        startup.clear()
    assert "Suggestion: reduce the fraction." in texts[True], "the largest group's advice"
    assert "Suggestion" not in texts[False], "a missing checkpoint key is not a memory problem"


def test_a_failed_startup_is_not_reported_while_a_crash_kill_is_pending(monkeypatch):
    """The kill's grace period is for delivering the error, not for building a report."""
    from tensorrt_llm._torch.pyexecutor import hang_detector

    class _Armed:
        cancelled = False

        def is_alive(self):
            return True

    monkeypatch.setattr(tagging, "tagging_supported", lambda: False)
    reports = []
    monkeypatch.setattr(triggers, "report_now", lambda **kw: reports.append(kw["tag"]))

    def fail_startup():
        with pytest.raises(torch.OutOfMemoryError):
            with tagging.startup_window():
                raise torch.OutOfMemoryError("warmup")

    armed = _Armed()
    monkeypatch.setattr(hang_detector, "_armed_watchdogs", {armed})
    fail_startup()
    assert reports == [], "reported while the watchdog's grace period was running"

    armed.cancelled = True
    fail_startup()
    assert reports == ["startup_failed"], "reported once the kill is no longer pending"


def test_a_block_with_frames_never_takes_a_frozen_startup_label():
    """Stack mode: same-size reuse of a freed startup block is named by its own code."""
    from tensorrt_llm._torch.memory.monitor.tagging import TagSnapshot, live_attribution

    address, size = 1 << 32, 4 * MB
    frozen = TagSnapshot(supported=True, owners={address: "SAMPLER"}, sizes={address: size})
    frame = {"filename": "/work/my_app/cache.py", "line": 7, "name": "put"}

    def segments(frames):
        block = {"address": address, "size": size, "requested_size": size}
        block.update(state="active_allocated", frames=frames)
        return [{"segment_pool_id": (0, 0), "blocks": [block]}]

    totals, _ = live_attribution(frozen, segments([]))
    assert totals.get("SAMPLER") == size, "a startup block keeps its label"

    totals, sites = live_attribution(frozen, segments([frame]))
    assert "SAMPLER" not in totals, "allocated after the freeze, so not the startup buffer"
    assert totals["untagged"] == size
    assert sum(sites.values()) == size


def test_runtime_claims_attribute_buffers_and_attention_workspaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Buffer pools and attention workspaces are attributed in default pool without double counting."""
    import gc
    from types import SimpleNamespace

    from tensorrt_llm._torch import memory_buffer_utils as mbu
    from tensorrt_llm._torch.memory.monitor import claims as claims_mod
    from tensorrt_llm._torch.memory.monitor.capture import _tag_entries
    from tensorrt_llm._torch.memory.monitor.claims import (
        claim_attention_metadata,
        claim_buffer_pool,
        claimed_runtime_storages,
    )
    from tensorrt_llm._torch.memory.monitor.names import (
        ATTENTION_WORKSPACE,
        CUDA_GRAPHS,
        MEMORY_BUFFERS,
    )
    from tensorrt_llm._torch.memory.monitor.summary import GROUP_OF, Group
    from tensorrt_llm._torch.memory.monitor.tagging import TagSnapshot, live_attribution

    class _FakeStorage:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes

        def data_ptr(self) -> int:
            return self._ptr

        def nbytes(self) -> int:
            return self._nbytes

    class _FakeCudaTensor(torch.Tensor):
        pass

    size = 16 * MB

    def _fake_cuda(ptr: int, dev_idx: int = 0, nbytes: int = size) -> torch.Tensor:
        tensor = torch.empty(1, dtype=torch.uint8).as_subclass(_FakeCudaTensor)
        tensor._fake_dev_idx = dev_idx
        monkeypatch.setattr(
            tensor, "untyped_storage", lambda: _FakeStorage(ptr, nbytes), raising=False
        )
        return tensor

    monkeypatch.setattr(_FakeCudaTensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(
        _FakeCudaTensor,
        "device",
        property(lambda self: torch.device("cuda", getattr(self, "_fake_dev_idx", 0))),
    )

    step = size * 2
    ws_addr = 0x1000_0000
    cg_ws_addr = ws_addr + step
    fi_ws_addr = cg_ws_addr + step
    ld_ws_addr = fi_ws_addr + step
    ld_cg_ws_addr = ld_ws_addr + step
    buf_addr = ld_cg_ws_addr + step
    global_buf_addr = buf_addr + step
    cross_addr = global_buf_addr + step
    graph_addr = cross_addr + step
    other_addr = graph_addr + step
    dev1_addr = other_addr + step

    class _FakeMetadata:
        def __init__(self, *, is_cuda_graph: bool) -> None:
            self.is_cuda_graph = is_cuda_graph
            self.workspace = _fake_cuda(ws_addr)
            self.cuda_graph_workspace = _fake_cuda(cg_ws_addr) if is_cuda_graph else None
            self.workspace_buffer = _fake_cuda(fi_ws_addr) if is_cuda_graph else None
            self.xqa_workspace: torch.Tensor | None = None
            self.locality_domain_workspaces = [_fake_cuda(ld_ws_addr)] if not is_cuda_graph else []
            self.locality_domain_cuda_graph_workspaces = (
                [_fake_cuda(ld_cg_ws_addr)] if is_cuda_graph else []
            )
            self.cross = SimpleNamespace(
                cuda_graph_buffers=SimpleNamespace(
                    buffers={"cross": [SimpleNamespace(buffer=_fake_cuda(cross_addr))]}
                )
            )

    class _FakeBuffers:
        def __init__(self) -> None:
            self.buffers = {
                "scratch": [SimpleNamespace(buffer=_fake_cuda(buf_addr))],
                "in_graph": [SimpleNamespace(buffer=_fake_cuda(graph_addr))],
                "other_device": [SimpleNamespace(buffer=_fake_cuda(dev1_addr, dev_idx=1))],
            }

    # 1. Eager metadata registers only the workspace extractor (does not walk cross pool).
    eager_md = _FakeMetadata(is_cuda_graph=False)
    assert claim_attention_metadata(eager_md) is True
    assert len(claims_mod._claimed_owners) == 1
    eager_claims = claimed_runtime_storages(device_index=0)
    assert (ws_addr, ATTENTION_WORKSPACE) in eager_claims
    assert (ld_ws_addr, ATTENTION_WORKSPACE) in eager_claims
    assert (cross_addr, MEMORY_BUFFERS) not in eager_claims

    # 2. Graph metadata registers both workspace and cross-pool extractors; workspace
    #    claims take precedence over generic buffer-pool claims and startup tags.
    md = _FakeMetadata(is_cuda_graph=True)
    pool = _FakeBuffers()
    pool.buffers["shared_ws"] = [SimpleNamespace(buffer=_fake_cuda(ws_addr))]
    assert claim_buffer_pool(pool) is True
    assert claim_attention_metadata(md) is True
    monkeypatch.setitem(
        mbu.get_memory_buffers().buffers,
        "global_scratch",
        [SimpleNamespace(buffer=_fake_cuda(global_buf_addr))],
    )

    def _blk(addr: int) -> dict[str, object]:
        return {
            "address": addr,
            "size": size,
            "requested_size": size,
            "state": "active_allocated",
        }

    segments = [
        {
            "segment_pool_id": (0, 0),
            "blocks": [
                _blk(ws_addr),
                _blk(cg_ws_addr),
                _blk(fi_ws_addr),
                _blk(ld_ws_addr),
                _blk(ld_cg_ws_addr),
                _blk(buf_addr),
                _blk(global_buf_addr),
                _blk(cross_addr),
                _blk(other_addr),
            ],
        },
        {
            "segment_pool_id": (0, 99),
            "blocks": [_blk(graph_addr)],
        },
    ]
    monkeypatch.setattr(
        "tensorrt_llm._torch.memory.monitor.tagging.classify_all",
        lambda ids: {
            (0, 0): ("default", "default"),
            (0, 99): ("graph", "graph"),
        },
    )
    # Startup snapshot tags ws_addr and buf_addr with owners + sizes; without runtime
    # claims the same blocks resolve to "executor_extra", and with runtime claims the
    # runtime labels supersede the startup label.
    startup_snapshot = TagSnapshot(
        supported=True,
        owners={
            ws_addr: "executor_extra",
            buf_addr: "executor_extra",
        },
        sizes={
            ws_addr: size,
            buf_addr: size,
        },
    )
    totals, _ = live_attribution(startup_snapshot, segments, device_index=0)
    assert totals[ATTENTION_WORKSPACE] == 5 * size
    assert totals[MEMORY_BUFFERS] == 3 * size
    assert totals[CUDA_GRAPHS] == size
    assert totals["untagged"] == size
    assert "executor_extra" not in totals

    # Without runtime claims, ws_addr and buf_addr resolve to their startup label.
    saved_owners = dict(claims_mod._claimed_owners)
    claims_mod._claimed_owners.clear()
    try:
        unclaimed_totals, _ = live_attribution(startup_snapshot, segments, device_index=0)
        assert unclaimed_totals["executor_extra"] == 2 * size
    finally:
        claims_mod._claimed_owners.update(saved_owners)

    # 2b. Size-mismatch guard: a smaller buffer reusing a 1 GiB activation's address
    #     between the allocator snapshot and pointer walk must NOT claim the stale block
    #     or hide its allocation site.
    reused_addr = 0x5000_0000
    reused_pool = _FakeBuffers()
    reused_pool.buffers = {
        "small_reuse": [SimpleNamespace(buffer=_fake_cuda(reused_addr, nbytes=64 * MB))]
    }
    assert claim_buffer_pool(reused_pool) is True
    act_frames = [{"filename": "/app/model_activations.py", "line": 42, "name": "forward"}]
    stale_segments = [
        {
            "segment_pool_id": (0, 0),
            "blocks": [
                {
                    "address": reused_addr,
                    "size": GIB,
                    "requested_size": GIB,
                    "state": "active_allocated",
                    "frames": act_frames,
                }
            ],
        }
    ]
    stale_totals, stale_sites = live_attribution(
        TagSnapshot(supported=True), stale_segments, device_index=0
    )
    assert stale_totals["untagged"] == GIB
    assert MEMORY_BUFFERS not in stale_totals
    assert any("model_activations.py" in site and b == GIB for site, b in stale_sites.items())
    del reused_pool
    gc.collect()

    # 2c. Backend claims: FlashInfer XQA, CSA2, FMHA plan/shared-prefix, beam, GQA, and
    #     mixed-precision workspaces are attributed under ATTENTION_WORKSPACE.
    from tensorrt_llm._torch.attention.backends import flashinfer as fi_backend_mod

    class _WeakObj:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    xqa_addr = 0x6000_0000
    csa2_tile_addr = 0x6200_0000
    csa2_family_addr = 0x6400_0000
    oa_data_addr = 0x6600_0000
    oa_scale_addr = 0x6800_0000
    fa4_split_addr = 0x6A00_0000
    qsa_ws_addr = 0x6700_0000
    qsa_unmanaged_addr = 0x6900_0000
    qsa_indptr_addr = 0x6B00_0000
    csa2_arena_addr = 0x8000_0000
    csa2_own_scratch_addr = 0x8004_0000
    csa2_swa_view_addr = 0x8008_0000
    fmha_plan_addr = 0x8020_0000
    fmha_plan_stale_ws_addr = 0x8024_0000
    fmha_plan_lengths_addr = 0x8028_0000
    fmha_bs_route_addr = 0x8040_0000
    fmha_bs_offsets_addr = 0x8060_0000
    fmha_bs_dummy_addr = 0x8080_0000
    fmha_bs_sage_addr = 0x80A0_0000
    fmha_bs_cap_route_addr = 0x80C0_0000
    fmha_sp_perm_addr = 0x80E0_0000
    fmha_sp_shared_addr = 0x8100_0000
    fmha_sp_empty_addr = 0x8120_0000
    fmha_sp_prefix_q_addr = 0x8140_0000
    fmha_sp_tail_split_addr = 0x8160_0000
    beam_ws_addr = 0x8180_0000
    other_beam_ws_addr = 0x8190_0000
    gqa_split_addr = 0x81A0_0000
    gqa_rep_addr = 0x81C0_0000
    gqa_partial_o_addr = 0x81E0_0000
    gqa_partial_lse_addr = 0x8200_0000
    mp_overlay_addr = 0x8220_0000
    from tensorrt_llm._torch.attention.backends.fmha import beam_shared_prefix as beam_mod
    from tensorrt_llm._torch.attention.backends.fmha import flash_attn4_generation as fa4_gen_mod
    from tensorrt_llm._torch.attention.backends.fmha import gqa_kv_replica as gqa_partial_mod
    from tensorrt_llm._torch.attention.backends.fmha import gqa_kv_replica_fused as gqa_rep_mod
    from tensorrt_llm._torch.attention.backends.fmha import gqa_split_kv_decode as gqa_split_mod
    from tensorrt_llm._torch.attention.backends.sparse import mixed_precision_high_rows as mp_mod
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import module as csa2_mod
    from tensorrt_llm._torch.attention.backends.sparse.qsa import prims_ts_core as qsa_mod

    eager_md.xqa_workspace = _fake_cuda(xqa_addr, nbytes=128 * MB)
    monkeypatch.setattr(
        csa2_mod,
        "_O_A_INPUT_WORKSPACES",
        {
            (0, 11): (
                _fake_cuda(oa_data_addr, nbytes=size),
                _fake_cuda(oa_scale_addr, nbytes=size),
            ),
            (0, 22): (
                _fake_cuda(0x6C00_0000, nbytes=size),
                _fake_cuda(0x6E00_0000, nbytes=size),
            ),
        },
    )
    fa4_mgr = _WeakObj()
    monkeypatch.setattr(fa4_gen_mod, "_split_workspaces", fa4_gen_mod.weakref.WeakKeyDictionary())
    fa4_gen_mod._split_workspaces[fa4_mgr] = {
        ("k",): ((_fake_cuda(fa4_split_addr, nbytes=size),), ("s",), ())
    }
    fake_qsa_core = SimpleNamespace(
        _workspace=_fake_cuda(qsa_ws_addr, nbytes=size),
        _unmanaged_graph_resources={1: (object(), _fake_cuda(qsa_unmanaged_addr, nbytes=size))},
        _qo_indptr={(0, 8): _fake_cuda(qsa_indptr_addr, nbytes=size)},
    )
    monkeypatch.setattr(qsa_mod, "_CORE", fake_qsa_core)
    beam_mgr = _WeakObj()
    other_beam_mgr = _WeakObj()
    monkeypatch.setattr(beam_mod, "_float_workspace", beam_mod.weakref.WeakKeyDictionary())
    beam_mod._float_workspace[beam_mgr] = _fake_cuda(beam_ws_addr, nbytes=128 * MB)
    beam_mod._float_workspace[other_beam_mgr] = _fake_cuda(other_beam_ws_addr, nbytes=128 * MB)
    monkeypatch.setattr(
        gqa_split_mod, "_BUFFERS", {0: (_fake_cuda(gqa_split_addr, nbytes=size), object())}
    )
    monkeypatch.setattr(
        gqa_rep_mod,
        "_STATES",
        {0: SimpleNamespace(workspace=_fake_cuda(gqa_rep_addr, nbytes=size), counters=None)},
    )
    monkeypatch.setattr(
        gqa_partial_mod,
        "_PUSHED_PARTIAL_PLACEHOLDERS",
        {
            (0, torch.bfloat16): (
                _fake_cuda(gqa_partial_o_addr, nbytes=size),
                _fake_cuda(gqa_partial_lse_addr, nbytes=size),
            )
        },
    )
    monkeypatch.setattr(
        mp_mod, "_overlay_claims", {0: (_fake_cuda(mp_overlay_addr, nbytes=size), 1)}
    )
    bs_wrapper = SimpleNamespace(
        plan_state=SimpleNamespace(
            route_workspace=_fake_cuda(fmha_bs_route_addr, nbytes=size),
            row_route_offsets=_fake_cuda(fmha_bs_offsets_addr, nbytes=size),
            dummy_kv_valid_bits=_fake_cuda(fmha_bs_dummy_addr, nbytes=size),
            sage_scales=_fake_cuda(fmha_bs_sage_addr, nbytes=size),
        ),
        captured_plan_states={
            1: SimpleNamespace(
                route_workspace=_fake_cuda(fmha_bs_cap_route_addr, nbytes=size),
            )
        },
    )
    sp_state = SimpleNamespace(
        buffers=SimpleNamespace(
            perm=_fake_cuda(fmha_sp_perm_addr, nbytes=size),
            shared=_fake_cuda(fmha_sp_shared_addr, nbytes=size),
            empty=_fake_cuda(fmha_sp_empty_addr, nbytes=size),
            prefix=SimpleNamespace(q=_fake_cuda(fmha_sp_prefix_q_addr, nbytes=size)),
            tail=SimpleNamespace(
                split_workspace=(_fake_cuda(fmha_sp_tail_split_addr, nbytes=size),)
            ),
        )
    )
    csa2_md = _WeakObj(
        kv_cache_manager=beam_mgr,
        _csa2_query_tiles={
            ("k",): SimpleNamespace(workspace=_fake_cuda(csa2_tile_addr, nbytes=size))
        },
        _csa2_family_workspaces={("f",): _fake_cuda(csa2_family_addr, nbytes=size)},
        _csa2_prims_ts_arenas={("bank", 0): _fake_cuda(csa2_arena_addr, nbytes=size)},
        _csa2_buffers={
            "scratch": _fake_cuda(csa2_own_scratch_addr, nbytes=1),
            "swa_pages/0": _fake_cuda(csa2_swa_view_addr),
        },
        fmha_plan_caches={
            "prims_ts_sparse_mla.workspace": {"buffer": _fake_cuda(fmha_plan_addr, nbytes=size)},
            "prims_ts_dsa_sparse_mla": {
                ("k",): SimpleNamespace(
                    wrapper=SimpleNamespace(
                        workspace_buffer=_fake_cuda(fmha_plan_stale_ws_addr, nbytes=size)
                    ),
                    lengths=_fake_cuda(fmha_plan_lengths_addr, nbytes=size),
                )
            },
            "prims_ts_block_sparse": {("k",): bs_wrapper},
            "sampling_shared_prefix": sp_state,
        },
    )
    assert claim_attention_metadata(csa2_md) is True
    backend_claims = claimed_runtime_storages(device_index=0)
    assert (xqa_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (csa2_tile_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (csa2_family_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (oa_data_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (oa_scale_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fa4_split_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (qsa_ws_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (qsa_unmanaged_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (qsa_indptr_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (csa2_arena_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (csa2_own_scratch_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (csa2_swa_view_addr, ATTENTION_WORKSPACE) not in backend_claims
    assert (fmha_plan_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_plan_stale_ws_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_plan_lengths_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_bs_route_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_bs_offsets_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_bs_dummy_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_bs_sage_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_bs_cap_route_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_sp_perm_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_sp_shared_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_sp_empty_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_sp_prefix_q_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (fmha_sp_tail_split_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (beam_ws_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (other_beam_ws_addr, ATTENTION_WORKSPACE) not in backend_claims
    assert (gqa_split_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (gqa_rep_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (gqa_partial_o_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (gqa_partial_lse_addr, ATTENTION_WORKSPACE) in backend_claims
    assert (mp_overlay_addr, ATTENTION_WORKSPACE) in backend_claims
    # Stream-scoped release drops only the target stream's O-A workspace.
    csa2_mod.release_o_a_input_workspaces(device_index=0, stream_handle=11)
    assert list(csa2_mod._O_A_INPUT_WORKSPACES) == [(0, 22)]
    csa2_mod.release_o_a_input_workspaces()
    assert csa2_mod._O_A_INPUT_WORKSPACES == {}

    # FA4 split-KV workspace high-water reuse, growth release, capture isolation, and explicit release.
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    fa4_mgr_cpu = _WeakObj()
    q_cpu = torch.empty((16, 4, 64), dtype=torch.bfloat16, device="cpu")
    big = fa4_gen_mod._split_workspace(
        fa4_mgr_cpu, rows=4, splits=4, q_len=2, num_heads=4, head_dim=64, q=q_cpu
    )
    small = fa4_gen_mod._split_workspace(
        fa4_mgr_cpu, rows=2, splits=2, q_len=1, num_heads=4, head_dim=64, q=q_cpu
    )
    assert len(fa4_gen_mod._split_workspaces[fa4_mgr_cpu]) == 1
    assert small[0].shape == (4, 1, 4, 64)
    assert all(
        a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        for a, b in zip(big, small, strict=True)
    )
    # Capture with an existing eager workspace allocates fresh capture storage and leaves eager intact.
    capturing[0] = True
    cap_warm = fa4_gen_mod._split_workspace(
        fa4_mgr_cpu, rows=2, splits=2, q_len=1, num_heads=4, head_dim=64, q=q_cpu
    )
    assert all(
        a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
        for a, b in zip(big, cap_warm, strict=True)
    )
    capturing[0] = False
    reused_after_cap = fa4_gen_mod._split_workspace(
        fa4_mgr_cpu, rows=2, splits=2, q_len=1, num_heads=4, head_dim=64, q=q_cpu
    )
    assert all(
        a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        for a, b in zip(big, reused_after_cap, strict=True)
    )
    # Growing an existing workspace drops the old cache-owned backing before allocating the replacement.
    old_backing_ref = fa4_gen_mod.weakref.ref(
        fa4_gen_mod._split_workspaces[fa4_mgr_cpu][
            next(iter(fa4_gen_mod._split_workspaces[fa4_mgr_cpu]))
        ][0][0]
    )
    del big, small, reused_after_cap
    orig_empty = torch.empty
    old_alive_during_alloc: list[bool] = []

    def _checked_empty(*args: object, **kwargs: object) -> torch.Tensor:
        old_alive_during_alloc.append(old_backing_ref() is not None)
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _checked_empty)
    grown = fa4_gen_mod._split_workspace(
        fa4_mgr_cpu, rows=8, splits=4, q_len=2, num_heads=4, head_dim=64, q=q_cpu
    )
    monkeypatch.setattr(torch, "empty", orig_empty)
    assert old_alive_during_alloc and not any(old_alive_during_alloc)
    assert grown[0].shape == (32, 2, 4, 64)
    capturing[0] = True
    fa4_mgr_cap = _WeakObj()
    cap1 = fa4_gen_mod._split_workspace(
        fa4_mgr_cap, rows=2, splits=4, q_len=1, num_heads=4, head_dim=64, q=q_cpu
    )
    cap2 = fa4_gen_mod._split_workspace(
        fa4_mgr_cap, rows=2, splits=4, q_len=1, num_heads=4, head_dim=64, q=q_cpu
    )
    assert fa4_mgr_cap not in fa4_gen_mod._split_workspaces
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(cap1, cap2, strict=True))

    del csa2_md, fa4_mgr, fa4_mgr_cpu, fa4_mgr_cap, beam_mgr, other_beam_mgr
    gc.collect()
    assert len(fa4_gen_mod._split_workspaces) == 0

    entries = {e.category: e for e in _tag_entries(totals)}
    assert GROUP_OF[Category.ATTENTION_WORKSPACE] is Group.WORKSPACE
    assert GROUP_OF[Category.MEMORY_BUFFERS] is Group.WORKSPACE
    assert entries[Category.ATTENTION_WORKSPACE].owner == "attention workspace"
    assert entries[Category.MEMORY_BUFFERS].owner == "reusable memory buffers"

    # 3. Device filtering isolates per-device claims.
    dev0_ptrs = {p for p, _ in claimed_runtime_storages(device_index=0)}
    dev1_ptrs = {p for p, _ in claimed_runtime_storages(device_index=1)}
    assert dev1_addr in dev1_ptrs
    assert dev1_addr not in dev0_ptrs
    assert not (dev1_ptrs & {ws_addr, buf_addr, global_buf_addr, cross_addr, graph_addr})

    # 4. Walk holds memory_buffer_utils.release_guard() while extracting storage pointers
    #    so release paths cannot race with it.
    lock_state = {"active": False, "extracted_under_lock": 0}
    orig_release_lock = mbu._release_lock

    class _TrackingLock:
        def __enter__(self) -> None:
            orig_release_lock.acquire()
            lock_state["active"] = True

        def __exit__(self, *args: object) -> None:
            lock_state["active"] = False
            orig_release_lock.release()

    checked_tensor = _fake_cuda(ws_addr)
    orig_untyped_storage = checked_tensor.untyped_storage

    def _checked_storage() -> _FakeStorage:
        assert lock_state["active"], "pointer extraction must run while release_guard() is held"
        lock_state["extracted_under_lock"] += 1
        return orig_untyped_storage()

    monkeypatch.setattr(checked_tensor, "untyped_storage", _checked_storage, raising=False)
    md.workspace = checked_tensor
    monkeypatch.setattr(mbu, "_release_lock", _TrackingLock())
    claimed_runtime_storages(device_index=0)
    assert lock_state["extracted_under_lock"] >= 1
    assert not lock_state["active"]
    monkeypatch.setattr(mbu, "_release_lock", orig_release_lock)

    # 5. Lazy resolution: replacing workspace storage and adding a pool block updates
    #    attribution without re-registering.
    ws_addr_new = dev1_addr + step
    added_buf_addr = ws_addr_new + step
    md.workspace = _fake_cuda(ws_addr_new)
    md.cuda_graph_workspace = None
    md.workspace_buffer = None
    md.locality_domain_cuda_graph_workspaces = []
    eager_md.workspace = None
    eager_md.xqa_workspace = None
    eager_md.locality_domain_workspaces = []
    pool.buffers["added"] = [SimpleNamespace(buffer=_fake_cuda(added_buf_addr))]
    updated_claims = claimed_runtime_storages(device_index=0)
    assert (ws_addr_new, ATTENTION_WORKSPACE) in updated_claims
    assert (added_buf_addr, MEMORY_BUFFERS) in updated_claims
    assert (ws_addr, ATTENTION_WORKSPACE) not in updated_claims
    assert (xqa_addr, ATTENTION_WORKSPACE) not in updated_claims
    assert (ws_addr, MEMORY_BUFFERS) in updated_claims

    # 6. O(1) registry pruning: allocating fresh owners before dropping old ones crosses
    #    the prune watermark, shrinks the registry, and preserves every live claim.
    class _DummyOwner:
        def __init__(self, ptr: int) -> None:
            self.workspace = _fake_cuda(ptr)

    batch_a = [_DummyOwner(added_buf_addr + (i + 1) * step) for i in range(40)]
    for obj in batch_a:
        assert claim_attention_metadata(obj) is True
    live_addr = added_buf_addr + 100 * step
    survivor = _DummyOwner(live_addr)
    assert claim_attention_metadata(survivor) is True
    # Allocate replacement owners before dropping batch_a so CPython cannot reuse their ids.
    batch_b = [_DummyOwner(live_addr + (i + 1) * step) for i in range(90)]
    del batch_a
    gc.collect()
    peak_before_prune = len(claims_mod._claimed_owners)
    for obj in batch_b:
        assert claim_attention_metadata(obj) is True
    # Claiming batch_b crosses the doubling prune watermark inside _claim_owner itself,
    # dropping dead batch_a entries without needing a report walk.
    assert len(claims_mod._claimed_owners) == len(batch_b) + 5
    assert peak_before_prune == 45
    del batch_b, obj
    gc.collect()
    pruned_claims = claimed_runtime_storages(device_index=0)
    assert (live_addr, ATTENTION_WORKSPACE) in pruned_claims
    assert len(claims_mod._claimed_owners) == 5

    # 7. Full-mode OOM leak check deducts post-warmup runtime-claimed buffer growth
    #    from the profiled activation allowance so held memory is not mislabeled,
    #    while excluding separately budgeted FP8 context-MLA staging workspace growth.
    from tensorrt_llm._torch.memory.monitor.capture import MonitorCapture, render_capture
    from tensorrt_llm._torch.memory.monitor.frame import DeviceReading, TorchReading, build_frame
    from tensorrt_llm._torch.memory.monitor.schema import Basis, Entry, Placement, Source
    from tensorrt_llm._torch.memory.monitor.startup import KvSizingBudget, MemoryPlan, StartupReport
    from tensorrt_llm._torch.memory.monitor.summary import group_totals, render_summary

    frame = build_frame(
        DeviceReading(total=80 * GIB, free=60 * GIB, process_used=20 * GIB),
        TorchReading(reserved=20 * GIB, live=20 * GIB),
        [
            Entry(
                category=Category.MEMORY_BUFFERS,
                size_bytes=2 * GIB,
                source=Source.TAG,
                basis=Basis.LOGICAL,
                owner="reusable memory buffers",
                placement=Placement.TORCH_DEFAULT,
            ),
            Entry(
                category=Category.ATTENTION_WORKSPACE,
                size_bytes=1 * GIB,
                source=Source.TAG,
                basis=Basis.LOGICAL,
                owner="attention workspace",
                placement=Placement.TORCH_DEFAULT,
            ),
        ],
    )
    # Unattributed live is 17 GiB (up 4 GiB from 13 GiB baseline). Profiled activation
    # was 5 GiB, but 3 GiB of regrown buffers moved to Runtime buffers, leaving a 2 GiB
    # activation allowance and 2 GiB excess flagged as held memory.
    summary_text = "\n".join(
        render_summary(
            frame,
            group_totals(frame),
            baseline={Group.TORCH_UNATTRIBUTED: 13 * GIB, Group.WORKSPACE: 0},
            baseline_runtime_claimed={Category.MEMORY_BUFFERS: 0, Category.ATTENTION_WORKSPACE: 0},
            headline="OOM",
            startup_report=StartupReport(
                plan=MemoryPlan(non_kv_peak=10 * GIB, activation=5 * GIB),
                steps=None,
                failed=None,
            ),
        )
    )
    assert "2.00 GiB more than the 2.00 GiB remaining of the profiled forward pass" in summary_text
    assert "3.00 GiB set aside as buffers now under Runtime buffers" in summary_text
    assert "holding on to memory" in summary_text

    # Regression: 5 GiB profiled activation, 2 GiB of separately budgeted context-MLA
    # workspace growth, and 4 GiB of activations must NOT trigger a false 1 GiB leak warning.
    ctx_mla_frame = build_frame(
        DeviceReading(total=80 * GIB, free=60 * GIB, process_used=20 * GIB),
        TorchReading(reserved=20 * GIB, live=20 * GIB),
        [
            Entry(
                category=Category.ATTENTION_WORKSPACE,
                size_bytes=2 * GIB,
                source=Source.TAG,
                basis=Basis.LOGICAL,
                owner="attention workspace",
                placement=Placement.TORCH_DEFAULT,
            ),
        ],
    )
    ctx_mla_budget = KvSizingBudget(
        device_total=80 * GIB,
        torch_peak=10 * GIB,
        outside_torch=0,
        temporary_kv=0,
        encoder=0,
        attention=0,
        penalty=0,
        fraction=0.9,
        before_fraction=70 * GIB,
        fraction_budget=63 * GIB,
        drafter=0,
        indexer=0,
        context_mla=2 * GIB,
        before_limits=61 * GIB,
        final_budget=61 * GIB,
    )
    ctx_mla_summary = "\n".join(
        render_summary(
            ctx_mla_frame,
            group_totals(ctx_mla_frame),
            baseline={Group.TORCH_UNATTRIBUTED: 14 * GIB, Group.WORKSPACE: 0},
            baseline_runtime_claimed={Category.MEMORY_BUFFERS: 0, Category.ATTENTION_WORKSPACE: 0},
            headline="OOM",
            startup_report=StartupReport(
                plan=MemoryPlan(non_kv_peak=10 * GIB, activation=5 * GIB, budget=ctx_mla_budget),
                steps=None,
                failed=None,
            ),
        )
    )
    assert "within the 5.00 GiB the profiled forward pass allocated" in ctx_mla_summary
    assert "holding on to memory" not in ctx_mla_summary

    # Positional compatibility: MonitorCapture preserves the positional slot for suggestion
    # (baseline_runtime_claimed is appended at the end).
    cap_positional = MonitorCapture(
        frame,
        capability(),
        "test",
        1,
        0,
        0,
        1,
        group_totals(frame),
        False,
        StartupReport(None, None, None),
        (),
        "OOM",
        {Group.TORCH_UNATTRIBUTED: 13 * GIB},
        None,
        "custom suggestion",
    )
    assert "Suggestion: custom suggestion." in render_capture(cap_positional)

    # 7b. Executor scoping: starting a second (unmonitored) executor on the same GPU
    #     must not register its private buffer/workspace claims into the monitored
    #     executor's reports while the shared singleton remains process-wide.
    from tensorrt_llm._torch.memory.monitor import providers as monitor_providers

    tok1 = monitor_providers.begin_executor()
    try:
        mon_addr = 0x7000_0000
        unmon_addr = 0x7200_0000
        mon_md = _WeakObj(workspace=_fake_cuda(mon_addr))
        assert claim_attention_metadata(mon_md) is True

        tok2 = monitor_providers.begin_executor()
        try:
            with monitor_providers.building_executor(tok2):
                unmon_md = _WeakObj(workspace=_fake_cuda(unmon_addr))
                assert claim_attention_metadata(unmon_md) is False
        finally:
            monitor_providers.end_executor(tok2)

        scoped_claims = claimed_runtime_storages(device_index=0)
        assert (mon_addr, ATTENTION_WORKSPACE) in scoped_claims
        assert (unmon_addr, ATTENTION_WORKSPACE) not in scoped_claims
        assert (global_buf_addr, MEMORY_BUFFERS) in scoped_claims
    finally:
        monitor_providers.end_executor(tok1)
    del mon_md, unmon_md

    # 7c. Eager FlashInfer metadata registers itself as soon as workspace_buffer is
    #     allocated, so an OOM on the immediately following page-table allocation still
    #     attributes workspace_buffer before __init__ returns.
    fi_oom_addr = 0x7400_0000
    fi_oom_ws = _fake_cuda(fi_oom_addr, nbytes=320 * MB)
    observed_on_oom: list[tuple[int, str]] = []

    fi_meta = object.__new__(fi_backend_mod.FlashInferAttentionMetadata)
    fi_meta.is_cuda_graph = False
    fi_meta.workspace_buffer = None
    fi_meta.max_num_requests = 4
    fi_meta.get_empty = lambda *_a, **_k: fi_oom_ws
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=148),
    )

    def _oom_on_page_table(*_a: object, **_k: object) -> torch.Tensor:
        observed_on_oom.extend(claimed_runtime_storages(device_index=0))
        raise torch.OutOfMemoryError("simulated page-table OOM")

    with monkeypatch.context() as oom_mp:
        oom_mp.setattr(fi_backend_mod.torch, "empty", _oom_on_page_table)
        with pytest.raises(torch.OutOfMemoryError, match="simulated page-table OOM"):
            fi_meta._post_init_with_buffers(None)
    assert (fi_oom_addr, ATTENTION_WORKSPACE) in observed_on_oom
    del fi_meta
    gc.collect()

    # 8. Weak references: dropping remaining owners removes their claims cleanly.
    del eager_md, md, pool, survivor
    gc.collect()
    assert not [
        p
        for p, _ in claimed_runtime_storages(device_index=0)
        if p in (ws_addr, ws_addr_new, buf_addr, cross_addr, added_buf_addr, graph_addr, live_addr)
    ]
    assert not claims_mod._claimed_owners

    # 9. Sampler lazy serving-time buffers (PenaltyStore, EmbeddingBiasCache) are weakly
    #    attributed under Category.SAMPLER ("sampler") without keeping the sampler alive.
    from tensorrt_llm._torch.memory.monitor.claims import (
        _collect_sampler_runtime_pointers,
        claim_sampler_runtime,
    )
    from tensorrt_llm._torch.pyexecutor.sampler.penalties import PenaltyStore
    from tensorrt_llm._torch.pyexecutor.sampler.sampler_features import (
        EmbeddingBiasCache,
        _SparseBiasAllocation,
    )

    p_counts_addr = 0x7600_0000
    p_prefix_addr = 0x7700_0000
    bias_shared_addr = 0x7800_0000
    bias_meta_addr = 0x7900_0000
    shared_bias_tensor = _fake_cuda(bias_shared_addr)
    real_penalty_store = PenaltyStore.create(max_num_sequences=2, max_beam_width=1, device="cpu")
    real_penalty_store.ensure_workspace(vocab_size=8, needs_prefix=True)
    real_penalty_store.counts_cuda = _fake_cuda(p_counts_addr)
    real_penalty_store.presence_prefix_cuda = _fake_cuda(p_prefix_addr)
    real_bias_cache = EmbeddingBiasCache(vocab_size=8, device=torch.device("cpu"))
    shared_alloc = _SparseBiasAllocation(
        tensor=shared_bias_tensor, data_ptr=bias_shared_addr, count=4
    )
    real_bias_cache._slot_allocations[0] = shared_alloc
    real_bias_cache._slot_allocations[1] = shared_alloc
    real_bias_cache._cached_batch_meta = _fake_cuda(bias_meta_addr)

    fake_sampler = _WeakObj(
        _penalty_handler=SimpleNamespace(store=real_penalty_store),
        _embedding_bias_cache=real_bias_cache,
    )
    assert claim_sampler_runtime(fake_sampler) is True
    sampler_claims = claimed_runtime_storages(device_index=0)
    for addr in (
        p_counts_addr,
        p_prefix_addr,
        bias_shared_addr,
        bias_meta_addr,
    ):
        assert (addr, "sampler") in sampler_claims
    # Deduplicated bias tensor shared across two slots must only be claimed once.
    assert sampler_claims.count((bias_shared_addr, "sampler")) == 1

    # Also check real CPU PenaltyStore + EmbeddingBiasCache instances directly against
    # _collect_sampler_runtime_pointers so field renames in production classes break this test.
    cpu_pstore = PenaltyStore.create(max_num_sequences=2, max_beam_width=1, device="cpu")
    cpu_pstore.ensure_workspace(vocab_size=8, needs_prefix=True)
    cpu_bias_cache = EmbeddingBiasCache(vocab_size=8, device=torch.device("cpu"))
    cpu_bias_tensor = torch.zeros(4, dtype=torch.float32)
    cpu_bias_meta = torch.zeros(3, dtype=torch.int64)
    cpu_bias_cache._slot_allocations[0] = _SparseBiasAllocation(
        tensor=cpu_bias_tensor, data_ptr=cpu_bias_tensor.data_ptr(), count=4
    )
    cpu_bias_cache._cached_batch_meta = cpu_bias_meta
    visited_tensors: list[torch.Tensor] = []
    with monkeypatch.context() as mp_collect:
        mp_collect.setattr(
            claims_mod,
            "_append_storage_span",
            lambda _found, tensor, _label, device_index=None: visited_tensors.append(tensor),
        )
        _collect_sampler_runtime_pointers(
            SimpleNamespace(
                _penalty_handler=SimpleNamespace(store=cpu_pstore),
                _embedding_bias_cache=cpu_bias_cache,
            ),
            [],
            "sampler",
            None,
        )
    for expected_tensor in (
        cpu_pstore.counts_cuda,
        cpu_pstore.presence_prefix_cuda,
        cpu_bias_tensor,
        cpu_bias_meta,
    ):
        assert any(t is expected_tensor for t in visited_tensors)

    sampler_by_tag, _ = live_attribution(
        TagSnapshot(supported=True),
        [{"segment_pool_id": (0, 0), "blocks": [_blk(p_counts_addr), _blk(bias_shared_addr)]}],
        device_index=0,
    )
    assert sampler_by_tag.get("sampler") == 2 * size
    sampler_entries = [e for e in _tag_entries(sampler_by_tag) if e.category is Category.SAMPLER]
    assert len(sampler_entries) == 1 and sampler_entries[0].size_bytes == 2 * size
    del fake_sampler, shared_bias_tensor, real_penalty_store, real_bias_cache, shared_alloc
    gc.collect()
    assert not [
        p
        for p, _ in claimed_runtime_storages(device_index=0)
        if p
        in (
            p_counts_addr,
            p_prefix_addr,
            bias_shared_addr,
            bias_meta_addr,
        )
    ]
    assert not claims_mod._claimed_owners
