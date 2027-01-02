# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Reuse of what executor startup already measures.

``_ExecutorMemoryMonitor`` and KV cache sizing keep their own accounts. The
report has to show *their* numbers and *their* advice, not a second opinion
that could drift from them.
"""

import sys
import types
from dataclasses import replace

import pytest
import torch
from memory_monitor_test_utils import GIB, capability

from tensorrt_llm._torch.memory.monitor import startup
from tensorrt_llm._torch.memory.monitor.frame import DeviceReading, TorchReading, build_frame
from tensorrt_llm._torch.memory.monitor.report import render
from tensorrt_llm._torch.memory.monitor.schema import Basis, Category, Entry, Placement, Source


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("TLLM_MEM_MONITOR", "1")


def _frame(free=150 * GIB, kv=16 * GIB):
    return build_frame(
        DeviceReading(total=180 * GIB, free=free, process_used=180 * GIB - free),
        TorchReading(reserved=2 * GIB, live=1 * GIB),
        [
            Entry(
                category=Category.KV_CACHE_POOL,
                size_bytes=kv,
                source=Source.COMPONENT,
                placement=Placement.NON_TORCH,
                basis=Basis.PHYSICAL_BACKING,
            )
        ],
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the executor monitor reads the device")
def test_executor_memory_monitor_feeds_the_report(monkeypatch):
    from tensorrt_llm._torch.memory.monitor import tagging, triggers
    from tensorrt_llm._torch.memory.monitor.capture import (
        _advice,
        capture,
        render_capture,
        structured_report,
    )
    from tensorrt_llm._torch.memory.monitor.pools import PoolUsage
    from tensorrt_llm._torch.memory.monitor.summary import Group
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _ExecutorMemoryMonitor
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    monitor = _ExecutorMemoryMonitor()

    # Advice is reused, not restated: a change to the executor's advice
    # reaches the report without a second edit.
    assert (
        _advice()[Group.KV_CACHE]
        == monitor.memory_type_tuning_suggestion[ExecutorMemoryType.KV_CACHE]
    )

    # Its steps are recorded, under its own names.
    with monitor.observe_creation_stage(ExecutorMemoryType.SAMPLER):
        held = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    try:
        steps = startup.stages()
        assert [s.stage for s in steps] == ["sampler"]
        assert steps[0].name == monitor.memory_type_friendly_names[ExecutorMemoryType.SAMPLER]
    finally:
        del held

    # The same capture still describes its executor after the next startup resets the monitor.
    monkeypatch.setattr(sys.modules[capture.__module__], "read_device", lambda _: _frame().device)
    monkeypatch.setattr(startup, "_first", startup.Reading(process=GIB, torch=0, known=0))
    monkeypatch.setattr(tagging, "_frozen", tagging.TagSnapshot(supported=True))
    startup.record_memory_plan(7 * GIB, GIB)
    snapshot = capture(tag="startup_complete", startup_steps=True)
    before = structured_report(snapshot)
    original_text = render_capture(snapshot)
    assert before["startup_plan"]["non_kv_peak"] == 7 * GIB
    assert before["startup_steps"][0]["stage"] == "sampler"
    assert before["startup_tagging_supported"]
    assert before["group_members_bytes"]["overhead"]
    startup.clear()
    tagging.set_frozen_map(tagging.TagSnapshot(supported=False))
    assert structured_report(snapshot) == before
    startup.record_memory_plan(3 * GIB, None)
    startup.record_stage("replacement", GIB, 0)
    assert structured_report(snapshot) == before
    assert render_capture(snapshot) == original_text

    with monkeypatch.context() as patch:
        source = sys.modules[capture.__module__]
        patch.setattr(source, "read_device", lambda _: DeviceReading(80 * GIB, GIB))
        for released_bytes in (0, GIB):
            pool = PoolUsage((1, 0), "mempool", "model", released_bytes, 0, released=True)
            reading = TorchReading(None, 0, (pool,))
            patch.setattr(source, "read_torch", lambda *_: reading)
            scene = capture(tag="on_demand", force=True)
            report = structured_report(scene)
            assert report["process_used_bytes"] is None and report["accounted_bytes_is_upper_bound"]
            assert report["residual_is_upper_bound"] and report["startup_steps"] is None
            assert (report["startup_plan"] is None) == bool(released_bytes)
            assert ("Startup plan:" in render_capture(scene)) == (released_bytes == 0)

    scene = replace(snapshot, unattributed_sites={"site": GIB})
    structured_report(scene)["unattributed_sites"].clear()
    assert scene.unattributed_sites == {"site": GIB}

    # A failed step is recorded.
    startup.clear()
    with pytest.raises(RuntimeError):
        with monitor.observe_creation_stage(ExecutorMemoryType.KV_CACHE):
            raise torch.OutOfMemoryError("CUDA out of memory")
    assert startup.failed_stage().stage == "kv_cache"

    # A failed startup's headline names the step and its advice.
    startup.clear()
    monkeypatch.setattr(tagging, "tagging_supported", lambda: False)
    texts = []
    real = triggers.report_now
    monkeypatch.setattr(triggers, "report_now", lambda **kw: texts.append(real(**kw)) or texts[-1])
    with pytest.raises(RuntimeError):
        with tagging.startup_window():
            # As in the executor: its memory monitor is built, and the
            # failing step recorded, inside the window.
            startup.set_stage_advice({"kv_cache": "KV cache"}, {"kv_cache": "reduce the fraction"})
            startup.record_stage("kv_cache", 3 * GIB, None)
            # The executor's explanation, raised from the allocator's error.
            raise RuntimeError(
                "Executor creation failed due to insufficient GPU memory."
            ) from torch.OutOfMemoryError("CUDA out of memory")
    text = texts[0]
    assert isinstance(text, str)
    assert "STARTUP FAILED while creating: KV cache" in text
    assert "Suggestion: reduce the fraction." in text
    assert "FAILED      KV cache (free device memory before it: 3.00 GiB)" in text
    with pytest.raises(ValueError), tagging.startup_window():
        startup.record_stage("sampler", GIB, None)
        raise ValueError("invalid sampler")
    assert texts[-1]["tag"] == "startup_failed" and texts[-1]["failed_stage"]["stage"] == "sampler"


@pytest.mark.cpu_only
def test_memory_plan(monkeypatch):
    def rendered(non_kv_peak, activation, free, kv):
        startup.clear()
        startup.record_memory_plan(non_kv_peak=non_kv_peak, activation=activation)
        return render(_frame(free=free, kv=kv), capability())

    # Device in use: 180 - 165 = 15 GiB, against 10 + 6 planned.
    text = rendered(10 * GIB, 2 * GIB, free=165 * GIB, kv=6 * GIB)
    assert "Startup plan: peak outside the KV cache 10.00 GiB + KV cache 6.00 GiB" in text
    assert "profiled forward pass allocated 2.00 GiB" in text
    assert "exceeds the startup plan" not in text, "within plan"

    # Device in use: 180 - 150 = 30 GiB, less 1 GiB of free PyTorch cache,
    # against 10 + 16 planned.
    text = rendered(10 * GIB, None, free=150 * GIB, kv=16 * GIB)
    assert "excluding 1.00 GiB of free PyTorch cache" in text
    assert "Usage exceeds the startup plan by 3.00 GiB" in text

    # Sizing measured after emptying the cache, and the workload can
    # reuse it, so free PyTorch cache is not usage against the plan.
    # In use 180 - 153.5 = 26.5 GiB; 1 GiB of it is free cache; plan 26.
    text = rendered(10 * GIB, None, free=int(153.5 * GIB), kv=16 * GIB)
    assert "exceeds the startup plan" not in text, "free PyTorch cache counted against the plan"

    # 100 MiB over after excluding the cache: below the tolerance.
    text = rendered(10 * GIB, None, free=int(153 * GIB) - (100 << 20), kv=16 * GIB)
    assert "exceeds the startup plan" not in text, "sampling noise called out"

    startup.clear()
    assert "Startup plan" not in render(_frame(), capability()), "no plan, no line"

    monkeypatch.delenv("TLLM_MEM_MONITOR", raising=False)
    startup.record_memory_plan(non_kv_peak=10 * GIB, activation=None)
    startup.record_stage("kv_cache", 100, 50)
    assert startup.memory_plan() is None and startup.stages() == (), "recorded while off"


@pytest.mark.cpu_only
def test_steps_only_in_startup_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    startup.set_stage_advice({"model": "Model"}, {})
    startup.record_stage("model", 100 * GIB, 99 * GIB)
    assert "Memory taken by each startup step" not in render(_frame(), capability())
    text = render(_frame(), capability(), startup_steps=True)
    assert "Memory taken by each startup step" in text
    assert "+1.00 GiB  Model" in text

    # A device-wide delta includes other processes' allocations and frees,
    # so this process's own figure is shown whenever it is known.
    startup.clear()
    startup.set_stage_advice({"model": "Model"}, {})
    startup._stages.append(startup.StageSample("model", "Model", 100 * GIB, 100 * GIB, GIB))
    text = render(_frame(), capability(), startup_steps=True)
    assert "(this process)" in text and "+1.00 GiB  Model" in text, "per-process preferred"
    assert startup.DEVICE_WIDE_NOTE not in text

    startup._stages.append(startup.StageSample("kv_cache", "KV cache", 100 * GIB, 99 * GIB, None))
    text = render(_frame(), capability(), startup_steps=True)
    assert "+1.00 GiB  KV cache (device-wide)" in text
    assert "+1.00 GiB  Model (this process)" in text
    assert startup.DEVICE_WIDE_NOTE in text

    # Verify host PID namespace detection directly before monkeypatching it.
    startup._host_pid_namespace_verified.cache_clear()
    try:
        with monkeypatch.context() as m:
            m.setattr(
                startup.os,
                "stat",
                lambda _path: types.SimpleNamespace(st_ino=startup._LINUX_HOST_PID_NS_INO),
            )
            assert startup._host_pid_namespace_verified() is True
        startup._host_pid_namespace_verified.cache_clear()
        with monkeypatch.context() as m:
            m.setattr(
                startup.os,
                "stat",
                lambda _path: types.SimpleNamespace(st_ino=startup._LINUX_HOST_PID_NS_INO + 1),
            )
            assert startup._host_pid_namespace_verified() is False
        startup._host_pid_namespace_verified.cache_clear()
        with monkeypatch.context() as m:
            m.setattr(startup.os, "stat", lambda _path: (_ for _ in ()).throw(FileNotFoundError()))
            assert startup._host_pid_namespace_verified() is False
    finally:
        startup._host_pid_namespace_verified.cache_clear()

    # Outside full mode, begin_stage/record_stage still build a StageSample
    # per step without mutating module-level startup state when the host PID
    # namespace is verified.
    startup.clear()
    monkeypatch.setenv("TLLM_MEM_MONITOR", "oom")
    with monkeypatch.context() as m:
        m.setattr(startup, "_host_pid_namespace_verified", lambda: True)
        used = iter([0, 8 * GIB, 8 * GIB, None, 10 * GIB, 12 * GIB])
        m.setattr(startup, "_process_used", lambda: next(used))
        startup.set_stage_advice(
            {"model": "Model", "sampler": "Sampler", "kv_cache": "KV cache"}, {}
        )
        s_model = startup.record_stage("model", 50 * GIB, 38 * GIB, startup.begin_stage("model"))
        s_sampler = startup.record_stage(
            "sampler", 38 * GIB, 40 * GIB, startup.begin_stage("sampler")
        )
        s_failed = startup.record_stage("kv_cache", 40 * GIB, None, startup.begin_stage("kv_cache"))
        assert s_model.format_completed() == "       +8.00 GiB  Model (this process)"
        assert s_sampler.format_completed() == "       -2.00 GiB  Sampler (device-wide)"
        assert s_failed.process_taken == 2 * GIB and s_failed.free_after is None
        assert not startup.stages() and startup.failed_stage() is None
        assert startup._first is None and startup._active_stage is None

    # When the host PID namespace cannot be verified (e.g. container without
    # --pid=host), both default oom mode and full mode skip NVML and fall back
    # to device-wide so a container-local PID cannot match another GPU process.
    for monitor_mode in ("oom", "full"):
        startup.clear()
        monkeypatch.setenv("TLLM_MEM_MONITOR", monitor_mode)
        startup.set_stage_advice({"model": "Model", "kv_cache": "KV cache"}, {})
        with monkeypatch.context() as m:
            m.setattr(startup, "_host_pid_namespace_verified", lambda: False)
            m.setattr(
                startup,
                "nvml_process_usage",
                lambda _dev: pytest.fail(
                    f"{monitor_mode} mode must not call NVML with unverified host PID namespace"
                ),
            )
            unverified_before = startup.begin_stage("model")
            assert unverified_before is None
            unverified_sample = startup.record_stage("model", 50 * GIB, 38 * GIB, unverified_before)
            assert unverified_sample.format_completed() == "      +12.00 GiB  Model (device-wide)"
            unverified_failed = startup.record_stage("kv_cache", 38 * GIB, None, unverified_before)
            assert unverified_failed.process_taken is None
    startup.clear()

    # In off mode, begin_stage skips NVML entirely and steps fall back to device-wide.
    monkeypatch.setenv("TLLM_MEM_MONITOR", "0")
    monkeypatch.setattr(startup, "_host_pid_namespace_verified", lambda: True)
    monkeypatch.setattr(
        startup, "_process_used", lambda: pytest.fail("off mode must not call NVML")
    )
    before = startup.begin_stage("model")
    assert before is None
    off_sample = startup.record_stage("model", 50 * GIB, 38 * GIB, before)
    assert off_sample.format_completed().endswith("(device-wide)")


@pytest.mark.cpu_only
def test_every_scoped_step_has_a_category():
    # allocation_scope accepts exactly the steps that have a metric name;
    # one without a category would report under its raw value.
    from tensorrt_llm._torch.memory.monitor.capture import _TAG_CATEGORIES
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _ExecutorMemoryMonitor

    missing = [
        step.value
        for step in _ExecutorMemoryMonitor.creation_stage_metric_names
        if step.value not in _TAG_CATEGORIES
    ]
    assert not missing, f"creation steps without a category: {missing}"


@pytest.mark.cpu_only
def test_step_names_the_monitor_spells_out_are_executor_steps():
    # The monitor cannot import the executor's step enum, so it spells the
    # values out; a renamed step would otherwise silently lose its category,
    # its advice or its sleep state.
    from tensorrt_llm._torch.memory.monitor.capture import _ADVICE_STEP, _TAG_CATEGORIES
    from tensorrt_llm._torch.memory.monitor.names import (
        ATTENTION_WORKSPACE,
        CUDA_GRAPHS,
        MEMORY_BUFFERS,
        WEIGHTS,
    )
    from tensorrt_llm._torch.memory.monitor.providers.kv_cache import KV_CACHE_SLEEP_TAG
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    steps = {step.value for step in ExecutorMemoryType}
    spelled = set(_TAG_CATEGORIES) - {WEIGHTS, CUDA_GRAPHS, MEMORY_BUFFERS, ATTENTION_WORKSPACE}
    spelled |= set(_ADVICE_STEP.values()) | {KV_CACHE_SLEEP_TAG}
    assert spelled <= steps, f"not executor steps: {sorted(spelled - steps)}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reads a real allocator snapshot")
def test_creation_steps_tag_their_allocations():
    from tensorrt_llm._torch.memory.monitor import tagging
    from tensorrt_llm._torch.memory.monitor.capture import _tag_entries
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _ExecutorMemoryMonitor
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    monitor = _ExecutorMemoryMonitor()
    startup.set_stage_advice({"sampler": "Sampler"}, {})
    if not tagging.start_tagging_window():
        pytest.skip("tagging unsupported here")
    try:
        with monitor.observe_creation_stage(ExecutorMemoryType.GUIDED_DECODER):
            decoder = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
        with tagging.tag("sampler"):
            sampler = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")
        frozen = tagging.freeze_tag_map()
        tagging.set_frozen_map(frozen)
    finally:
        tagging.stop_tagging_window()
    try:
        assert tagging.live_bytes_by_tag(frozen).get("guided_decoder", 0) >= 16 << 20
        # Reported under the executor's own name for the step.
        entries = [
            e
            for e in _tag_entries(tagging.live_bytes_by_tag(tagging.get_frozen_map()))
            if e.category is Category.SAMPLER
        ]
        assert entries and entries[0].owner == "Sampler"
        assert entries[0].size_bytes >= 32 << 20
    finally:
        tagging.set_frozen_map(tagging.TagSnapshot(supported=False))
        del decoder, sampler


@pytest.mark.cpu_only
def test_residual_breakdown(monkeypatch):
    """Splitting the overhead row by when, and where, it appeared."""
    assert startup.residual_breakdown(GIB) == [], "nothing recorded, nothing shown"

    startup._first = startup.Reading(process=10 * GIB, torch=3 * GIB, known=2 * GIB)
    startup._stages.append(
        startup.StageSample("model", "Model", 0, 0, process_taken=GIB, residual_taken=GIB)
    )
    startup._regions.append(startup.RegionSample("custom allreduce workspace", "model", GIB // 2))
    parts = dict(startup.residual_breakdown(8 * GIB))
    assert sum(parts.values()) == 8 * GIB
    assert parts["before the first startup step"] == 5 * GIB
    # The region's share is taken out of the step it ran in.
    assert parts["custom allreduce workspace"] == GIB // 2
    assert parts["Model (other)"] == GIB // 2
    assert parts["since startup"] == 2 * GIB

    startup.clear()
    startup._first = startup.Reading(process=10 * GIB, torch=0, known=0)
    parts = dict(startup.residual_breakdown(9 * GIB))
    assert parts["released since startup"] == -GIB, "freed parts are a negative remainder"

    # The creator's sequence with KV sizing: a temporary executor is built,
    # profiled, released and replaced. Its transfer buffers exist only
    # during sizing; the communicators it creates outlive it.
    from tensorrt_llm._torch.memory.monitor.names import (
        REGION_KV_TRANSFER_BUFFERS,
        REGION_TORCH_DISTRIBUTED_NCCL,
    )

    startup.clear()
    state = types.SimpleNamespace(process=10 * GIB)
    monkeypatch.setattr(startup, "_reading", lambda: startup.Reading(state.process, 0, 0))

    def step(name, body):
        before = startup.begin_stage(name)
        body()
        startup.record_stage(name, 0, 0, before)

    def allocate(nbytes):
        state.process += nbytes

    def init_extra_resources():
        with startup.region(REGION_KV_TRANSFER_BUFFERS, per_executor=True):
            allocate(GIB)
        with startup.region(REGION_TORCH_DISTRIBUTED_NCCL):
            allocate(GIB // 2)

    def extra_resources():
        with startup.region(REGION_KV_TRANSFER_BUFFERS, per_executor=True):
            allocate(GIB)

    startup.set_sizing_pass(True)
    step("init_extra", init_extra_resources)
    step("model_extra", lambda: allocate(-GIB))  # release_resources() frees the sizing copy
    startup.set_sizing_pass(False)  # after teardown_managers, between steps
    step("extra", extra_resources)
    parts = dict(startup.residual_breakdown(state.process))
    assert sum(parts.values()) == state.process, "parts sum to the residual"
    assert parts[REGION_KV_TRANSFER_BUFFERS] == GIB, "named once, for the final executor"
    assert parts[REGION_TORCH_DISTRIBUTED_NCCL] == GIB // 2, "communicators outlive sizing"
    assert parts["init_extra (other)"] == GIB, "the sizing copy shows where it was allocated"
    assert parts["model_extra"] == -GIB, "and is given back where it was freed"
    assert parts["since startup"] == 0, "nothing appears as growth after startup"

    startup.clear()
    monkeypatch.delenv("TLLM_MEM_MONITOR", raising=False)
    with startup.region("anything"):
        pass
    assert startup._regions == [], "a region is a no-op while off"


@pytest.mark.cpu_only
def test_failed_step_gets_its_advice_only_for_an_out_of_memory_failure(monkeypatch):
    from tensorrt_llm._torch.memory.monitor import tagging, triggers

    # The failed step keeps what this process took in it before failing.
    readings = iter(
        [
            startup.Reading(process=10 * GIB, torch=4 * GIB, known=0),
            startup.Reading(process=13 * GIB, torch=6 * GIB, known=0),
        ]
    )
    monkeypatch.setattr(startup, "_reading", lambda: next(readings))
    before = startup.begin_stage("kv_cache")
    startup.record_stage("kv_cache", 3 * GIB, None, before)
    failed = startup.failed_stage()
    assert (failed.process_taken, failed.residual_taken) == (3 * GIB, GIB)
    assert "this process took +3.00 GiB by exception handling" in "\n".join(
        startup.render_stage_lines(startup.stages(), startup.failed_stage())
    )

    calls = []
    monkeypatch.setattr(triggers, "report_now", lambda **kw: calls.append(kw) or None)
    startup.set_stage_advice({"kv_cache": "KV cache"}, {"kv_cache": "reduce the fraction"})
    for out_of_memory, expected in ((True, "reduce the fraction"), (False, "")):
        calls.clear()
        tagging._log_window_result(failed=True, out_of_memory=out_of_memory)
        assert calls[0]["suggestion"] == expected, f"out_of_memory={out_of_memory}"
        # A failure that is not about memory gets no advice at all, not the
        # largest group's generic advice in place of the step's.
        assert calls[0]["advise"] is out_of_memory, f"out_of_memory={out_of_memory}"

    oom = torch.OutOfMemoryError("CUDA out of memory")
    try:
        raise RuntimeError("Executor creation failed") from oom
    except RuntimeError as wrapped:
        chained = wrapped
    nccl = RuntimeError("Failed, NCCL error: 'unhandled cuda error (run with NCCL_DEBUG)'")
    cases = [
        (oom, True),
        (chained, True),
        (KeyError("model.layers.0.weight"), False),
        # The runtime OOM report's predicate: host memory is not device OOM.
        (RuntimeError("cudaHostAlloc failed: out of memory"), False),
    ]
    for exc, expected in cases:
        assert tagging._is_out_of_memory(exc) is expected, repr(exc)
    # NCCL reports a failed cudaMalloc as a generic CUDA error: an OOM only
    # when the device is nearly full, as for the runtime report.
    for full in (True, False):
        monkeypatch.setattr(triggers, "_device_nearly_full", lambda full=full: full)
        assert tagging._is_out_of_memory(nccl) is full, f"device nearly full={full}"


@pytest.mark.cpu_only
def test_memory_plan_leaves_out_the_temporary_sizing_pool():
    """The non-KV peak excludes the sizing KV pool the final cache replaces,
    includes the workspace reserves taken out of the KV budget, and is
    recorded only when a forward pass was profiled."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    from tensorrt_llm._torch.pyexecutor._util import CacheCost, KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping

    def size(skip_est: bool, *, cache_transceiver_config=None, tokens_per_block: int = 128):
        model_engine = Mock()
        model_engine.model.model_config.attn_backend = "TRTLLM"
        model_engine.model.model_config.is_encoder_decoder = False
        model_engine.mm_encoder_output_budget_bytes = None
        model_engine.mm_encoder_cache = None
        with patch.object(
            KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
        ):
            creator = KvCacheCreator(
                model_engine=model_engine,
                mapping=Mapping(),
                net_max_seq_len=4096,
                kv_connector_manager=None,
                max_num_tokens=256,
                max_beam_width=1,
                tokens_per_block=tokens_per_block,
                max_seq_len=4096,
                max_batch_size=8,
                kv_cache_config=KvCacheConfig(
                    free_gpu_memory_fraction=0.75, max_gpu_total_bytes=100
                ),
                llm_args=Mock(
                    cache_transceiver_config=cache_transceiver_config,
                    enable_chunked_prefill=False,
                ),
                speculative_config=None,
                sparse_attention_config=None,
                profiling_stage_data=None,
                is_disagg=cache_transceiver_config is not None,
            )
        creator._skip_est = skip_est
        creator._sparse_attention_config = SimpleNamespace(algorithm="deepseek_v4")
        py_executor = Mock()
        py_executor.warmup_scope.return_value = nullcontext()
        py_executor.dist.mapping.rank = 0
        py_executor.dist.broadcast.side_effect = lambda value, root: value
        py_executor.await_responses.return_value = []
        kv_manager = Mock()
        kv_manager.get_kv_cache_stats.return_value = SimpleNamespace(allocated_bytes=sizing_pool)
        py_executor.resource_manager.resource_managers.get.side_effect = [kv_manager, None]
        util = "tensorrt_llm._torch.pyexecutor._util"
        with (
            # The MLA split is fractional; sizing deducts nine whole bytes.
            patch.object(creator, "_get_kv_size_per_token", return_value=CacheCost(slope=17)),
            patch.object(torch.cuda, "mem_get_info", return_value=(400, 1024)),
            patch.object(
                torch.cuda,
                "memory_stats",
                return_value={"allocated_bytes.all.current": 128, "allocated_bytes.all.peak": 500},
            ),
            patch.object(creator, "_encode_dummy_inputs", return_value=None),
            patch.object(creator, "_get_multimodal_encoder_memory_reserve", return_value=7),
            patch.object(creator, "_get_penalty_workspace_reserve", return_value=11),
            patch.object(creator, "_get_context_kv_only_drafter_reserve", return_value=13),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=17),
            # The DeepSeek-V4 indexer workspace is taken out of the KV budget.
            patch(f"{util}.get_indexer_mqa_logits_workspace_bytes", return_value=indexer),
            patch(f"{util}.get_indexer_mqa_logits_workspace_reserve", return_value=indexer),
            patch(f"{util}.is_decode_only", return_value=False),
            patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=1),
            patch(f"{util}.get_attention_workspace_is_chunked_prefill_bounded", return_value=True),
            patch(f"{util}.get_mla_context_workspace_kv_len_cap", return_value=9),
            patch(f"{util}.get_attention_workspace_min_tokens", return_value=0),
            patch(f"{util}.get_attention_workspace_profiled_tokens", return_value=0),
        ):
            creator.configure_kv_cache_capacity(py_executor)
        assert creator._kv_cache_config.max_gpu_total_bytes == 100

    sizing_pool, indexer = 300, 50
    startup.clear()
    size(skip_est=False)
    plan = startup.memory_plan()
    assert plan is not None and plan.budget is not None
    detail = plan.budget
    assert detail.profiled_peak == 500 + (1024 - 400 - 128)
    assert detail.temporary_kv == sizing_pool
    assert (detail.encoder, detail.attention, detail.penalty) == (7, 17, 11)
    assert (detail.drafter, detail.indexer, detail.context_mla) == (13, indexer, 9)
    assert detail.before_fraction == 1024 - detail.profiled_peak + sizing_pool - 35
    assert detail.fraction_budget == int(detail.before_fraction * 0.75)
    assert detail.before_limits == detail.fraction_budget - 13 - indexer - 9
    assert detail.before_limits - detail.final_budget == 47
    assert plan.non_kv_peak == 1024 - detail.before_fraction + indexer + 9
    startup.clear()
    report = "\n".join(startup.render_plan_lines(plan, device_used=624, kv_capacity=100))
    assert "KV sizing budget" in report and "(100 bytes)" in report

    # Without a profiled forward pass the "peak" is only current usage: no plan.
    size(skip_est=True)
    assert startup.render_plan_lines(startup.memory_plan(), device_used=624, kv_capacity=100) == []

    # Profiled sizing already includes the temporary transceiver's bounce arena in
    # extra_cost, so skip_est=False must NOT double-deduct bounce_reserve.
    from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

    bounce_cfg = CacheTransceiverConfig(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_cache_bounce_size_mb=1,
    )
    startup.clear()
    with patch(
        "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_bounce_reserve_bytes",
        return_value=23,
    ) as mock_bounce:
        size(skip_est=False, cache_transceiver_config=bounce_cfg)
    mock_bounce.assert_not_called()
    bounce_plan = startup.memory_plan()
    assert bounce_plan is not None and bounce_plan.budget is not None
    assert bounce_plan.budget.before_fraction == detail.before_fraction

    # Unprofiled sizing (skip_est=True) runs before create_kv_cache_transceiver(),
    # so it must add the bounce reserve to peak_memory passed to _cal_max_memory.
    seen_peaks: list[int] = []
    orig_cal_max_memory = KvCacheCreator._cal_max_memory

    def _spy_cal_max_memory(self_creator, peak_memory, total_gpu_memory, fraction, allocated_bytes):
        seen_peaks.append(peak_memory)
        return orig_cal_max_memory(
            self_creator, peak_memory, total_gpu_memory, fraction, allocated_bytes
        )

    with (
        patch.object(KvCacheCreator, "_cal_max_memory", _spy_cal_max_memory),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_bounce_reserve_bytes",
            return_value=0,
        ),
    ):
        size(skip_est=True, cache_transceiver_config=bounce_cfg, tokens_per_block=1)
    with (
        patch.object(KvCacheCreator, "_cal_max_memory", _spy_cal_max_memory),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_bounce_reserve_bytes",
            return_value=23,
        ) as mock_unprofiled_bounce,
    ):
        size(skip_est=True, cache_transceiver_config=bounce_cfg, tokens_per_block=1)
    mock_unprofiled_bounce.assert_called_once_with(bounce_cfg)
    assert len(seen_peaks) == 2 and seen_peaks[1] - seen_peaks[0] == 23

    # An optional bounce reserve that would exhaust remaining memory on an unprofiled V2 worker
    # must be skipped rather than writing max_gpu_total_bytes <= 0 (V2's "unset" sentinel, which
    # would let a larger max_tokens quota bypass the explicit max_gpu_total_bytes cap).
    exhaust_peaks: list[int] = []

    def _spy_exhaust_peak(self_creator, peak_memory, total_gpu_memory, fraction, allocated_bytes):
        exhaust_peaks.append(peak_memory)
        return orig_cal_max_memory(
            self_creator, peak_memory, total_gpu_memory, fraction, allocated_bytes
        )

    with (
        patch.object(KvCacheCreator, "_cal_max_memory", _spy_exhaust_peak),
        patch(
            "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_bounce_reserve_bytes",
            return_value=400,
        ),
    ):
        size(skip_est=True, cache_transceiver_config=bounce_cfg, tokens_per_block=1)
    assert exhaust_peaks == [seen_peaks[0]]

    # Verify the full V2 quota resolution keeps the explicit 1 GiB cap when an unprofiled dense
    # worker has 2 GiB free, a 2 GiB bounce request, fraction=0.9, and max_tokens pricing to 4 GiB.
    gib = 1 << 30
    v2_cfg = KvCacheConfig(
        free_gpu_memory_fraction=0.9,
        max_gpu_total_bytes=1 * gib,
        max_tokens=4096,
    )
    model_engine = Mock()
    model_engine.model.model_config.attn_backend = "TRTLLM"
    model_engine.model.model_config.is_encoder_decoder = False
    model_engine.mm_encoder_output_budget_bytes = None
    model_engine.mm_encoder_cache = None
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        dense_creator = KvCacheCreator(
            model_engine=model_engine,
            mapping=Mapping(),
            net_max_seq_len=4096,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=128,
            max_seq_len=4096,
            max_batch_size=8,
            kv_cache_config=v2_cfg,
            llm_args=Mock(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL",
                    transceiver_runtime="PYTHON",
                    kv_cache_bounce_size_mb=2048,
                ),
                enable_chunked_prefill=False,
                cuda_graph_config=None,
            ),
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=True,
        )
    dense_creator._skip_est = True
    util = "tensorrt_llm._torch.pyexecutor._util"
    with (
        patch.object(dense_creator, "_get_kv_size_per_token", return_value=CacheCost(slope=17)),
        patch.object(torch.cuda, "mem_get_info", return_value=(2 * gib, 4 * gib)),
        patch.object(torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}),
        patch.object(dense_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
        patch.object(dense_creator, "_get_penalty_workspace_reserve", return_value=0),
        patch.object(dense_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
        patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
        patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=2 * gib),
    ):
        dense_creator.configure_kv_cache_capacity(None)
    assert 0 < v2_cfg.max_gpu_total_bytes <= 1 * gib
    v2_mgr = object.__new__(KVCacheManagerV2)
    v2_mgr._gpu_quota_for_max_tokens = lambda _tokens, _util: 4 * gib
    v2_mgr._sync_gpu_quota_across_ranks = lambda quota, _util: quota
    assert v2_mgr._resolve_gpu_quota_from_config(v2_cfg) <= 1 * gib

    # An optional bounce reserve must never displace the mandatory DeepSeek-V4 indexer workspace:
    # with 12 GiB free, fraction=0.9, 6 GiB explicit KV cap, max_num_tokens=8192, max_seq_len=131072
    # (4 GiB real indexer workspace), bounce sizes of 0, 8 GiB, and 12 GiB must all reach a usable
    # quota within the 6 GiB cap rather than raising ResourceError on the 8 GiB middle case.
    for bounce_gib in (0, 8, 12):
        ds_cfg = KvCacheConfig(
            free_gpu_memory_fraction=0.9,
            max_gpu_total_bytes=6 * gib,
        )
        with patch.object(
            KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
        ):
            ds_creator = KvCacheCreator(
                model_engine=model_engine,
                mapping=Mapping(),
                net_max_seq_len=131072,
                kv_connector_manager=None,
                max_num_tokens=8192,
                max_beam_width=1,
                tokens_per_block=64,
                max_seq_len=131072,
                max_batch_size=8,
                kv_cache_config=ds_cfg,
                llm_args=Mock(
                    cache_transceiver_config=CacheTransceiverConfig(
                        backend="NIXL",
                        transceiver_runtime="PYTHON",
                        kv_cache_bounce_size_mb=bounce_gib * 1024,
                    ),
                    enable_chunked_prefill=False,
                    cuda_graph_config=None,
                ),
                speculative_config=None,
                sparse_attention_config=SimpleNamespace(
                    algorithm="deepseek_v4", get_kv_cache_offload_config=lambda: None
                ),
                profiling_stage_data=None,
                is_disagg=True,
            )
        ds_creator._skip_est = True
        with (
            patch.object(
                ds_creator, "_get_kv_size_per_token", return_value=CacheCost(slope=61 * 1152)
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(12 * gib, 16 * gib)),
            patch.object(
                torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}
            ),
            patch.object(ds_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
            patch.object(ds_creator, "_get_penalty_workspace_reserve", return_value=0),
            patch.object(ds_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
            patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
            patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=bounce_gib * gib),
        ):
            ds_creator.configure_kv_cache_capacity(None)
        assert ds_cfg.max_gpu_total_bytes == 6 * gib

    # An optional bounce reserve must never push a sparse-offload GEN worker below its
    # mandatory sparse arena + batch buffer charge: MiniMax-M3 MSA FP8 TP2/PP1 (60 layers:
    # 3 dense + 57 sparse, 2 local KV heads, 128-token pages, 8 rows, gpu_cache_factor=6)
    # needs ~5.38 GiB for sparse arenas alone, so bounce=8 GiB (leaving 3.6 GiB out of 12 GiB
    # at fraction 0.9) must skip bounce and keep the viable 10.8 GiB budget.
    from tensorrt_llm.llmapi.llm_args import (
        MiniMaxM3SparseAttentionConfig,
        SparseKvCacheOffloadConfig,
    )
    from tensorrt_llm.models.modeling_utils import QuantAlgo, QuantConfig

    m3_sparse_cfg = MiniMaxM3SparseAttentionConfig(
        implementation="msa",
        enable_kv_cache_offload=True,
        kv_cache_offload_config=SparseKvCacheOffloadConfig(gpu_cache_factor=6),
    )
    m3_engine = Mock()
    m3_engine.model.model_config.attn_backend = "TRTLLM"
    m3_engine.model.model_config.is_encoder_decoder = False
    m3_engine.model.model_config.pretrained_config = SimpleNamespace(
        num_hidden_layers=60,
        num_key_value_heads=4,
        num_attention_heads=32,
        hidden_size=4096,
        head_dim=128,
        sparse_attention_config={
            "use_sparse_attention": True,
            "sparse_attention_freq": [0, 0, 0] + [1] * 57,
        },
    )
    m3_engine.model.model_config.quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.FP8)
    m3_engine.mm_encoder_output_budget_bytes = None
    m3_engine.mm_encoder_cache = None
    m3_mapping = Mapping(world_size=2, rank=0, tp_size=2, pp_size=1)
    for bounce_gib in (0, 8, 12):
        m3_cfg = KvCacheConfig(free_gpu_memory_fraction=0.9)
        with patch.object(
            KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
        ):
            m3_creator = KvCacheCreator(
                model_engine=m3_engine,
                mapping=m3_mapping,
                net_max_seq_len=8192,
                kv_connector_manager=None,
                max_num_tokens=256,
                max_beam_width=1,
                tokens_per_block=128,
                max_seq_len=8192,
                max_batch_size=8,
                kv_cache_config=m3_cfg,
                llm_args=Mock(
                    cache_transceiver_config=CacheTransceiverConfig(
                        backend="NIXL",
                        transceiver_runtime="PYTHON",
                        kv_cache_bounce_size_mb=bounce_gib * 1024,
                    ),
                    enable_chunked_prefill=False,
                    cuda_graph_config=None,
                ),
                speculative_config=None,
                sparse_attention_config=m3_sparse_cfg,
                profiling_stage_data=None,
                is_disagg=True,
            )
        m3_creator._skip_est = True
        with (
            patch.object(
                m3_creator, "_get_kv_size_per_token", return_value=CacheCost(slope=60 * 512)
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(12 * gib, 16 * gib)),
            patch.object(
                torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}
            ),
            patch.object(m3_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
            patch.object(m3_creator, "_get_penalty_workspace_reserve", return_value=0),
            patch.object(m3_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
            patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
            patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=bounce_gib * gib),
        ):
            m3_creator.configure_kv_cache_capacity(None)
        assert m3_cfg.max_gpu_total_bytes == int(12 * gib * 0.9)

    # An optional bounce reserve must also respect a separate V2 draft manager's mandatory
    # one-request allocator quota floor (e.g. standalone DFlash with avg_seq_len and
    # pool_ratio=None): when no-bounce gives 528 MiB and bounce would leave 16 MiB (< 36 MiB
    # draft quota), bounce is skipped and the target/draft GPU split succeeds.
    mib = 1 << 20
    dflash_cfg = KvCacheConfig(free_gpu_memory_fraction=1.0, avg_seq_len=2048, pool_ratio=None)
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        dflash_creator = KvCacheCreator(
            model_engine=model_engine,
            mapping=Mapping(),
            net_max_seq_len=4096,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=64,
            max_seq_len=4096,
            max_batch_size=8,
            kv_cache_config=dflash_cfg,
            llm_args=Mock(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL",
                    transceiver_runtime="PYTHON",
                    kv_cache_bounce_size_mb=512,
                ),
                enable_chunked_prefill=False,
                cuda_graph_config=None,
            ),
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=True,
        )
    dflash_creator._skip_est = True
    target_cost = CacheCost(slope=4096, intercept=0, bytes_per_request=64 * mib)
    draft_cost = CacheCost(
        slope=1024,
        intercept=0,
        bytes_per_request=16 * mib,
        quota_per_request=36 * mib,
    )
    with (
        patch.object(dflash_creator, "_should_create_separate_draft_kv_cache", return_value=True),
        patch.object(
            dflash_creator,
            "_get_target_and_draft_cache_costs",
            return_value=(target_cost, draft_cost),
        ),
        patch.object(dflash_creator, "_get_kv_size_per_token", return_value=CacheCost(slope=5120)),
        patch.object(torch.cuda, "mem_get_info", return_value=(528 * mib, 1024 * mib)),
        patch.object(torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}),
        patch.object(dflash_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
        patch.object(dflash_creator, "_get_penalty_workspace_reserve", return_value=0),
        patch.object(dflash_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
        patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
        patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=512 * mib),
    ):
        dflash_creator.configure_kv_cache_capacity(None)
        assert dflash_cfg.max_gpu_total_bytes == 528 * mib
        self_cfg, draft_cfg = dflash_creator._split_kv_cache_budget_for_draft(
            "max_gpu_total_bytes", dflash_cfg, None
        )
        assert draft_cfg is not None and draft_cfg.max_gpu_total_bytes >= 36 * mib
        assert self_cfg.max_gpu_total_bytes > 0

    # Residual-enabled NVFP4 DSA sparse offload (61 full indexer layers, 512+64 latent + 64
    # residual = 320B data + 40B scale per token, 8 batch rows, 128-token pages, top-k 2048,
    # gpu_cache_factor=2, max_util_for_resume=0.95) needs >718 MiB for sparse arenas + buffers
    # + dequant scratch, so 2718 MiB free with a 2 GiB bounce (670 MiB remaining) must skip
    # bounce and keep the 2718 MiB budget.
    from tensorrt_llm.llmapi.llm_args import (
        DeepSeekSparseAttentionConfig,
        DeepSeekV4SparseAttentionConfig,
    )

    dsa_sparse_cfg = DeepSeekSparseAttentionConfig(
        index_topk=2048,
        index_head_dim=128,
        enable_kv_cache_offload=True,
        kv_cache_offload_config=SparseKvCacheOffloadConfig(gpu_cache_factor=2),
    )
    dsa_engine = Mock()
    dsa_engine.model.model_config.attn_backend = "TRTLLM"
    dsa_engine.model.model_config.is_encoder_decoder = False
    dsa_engine.model.model_config.pretrained_config = SimpleNamespace(
        num_hidden_layers=61,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    dsa_engine.model.model_config.quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
    dsa_engine.mm_encoder_output_budget_bytes = None
    dsa_engine.mm_encoder_cache = None
    dsa_cfg = KvCacheConfig(free_gpu_memory_fraction=1.0, max_util_for_resume=0.95)
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        dsa_creator = KvCacheCreator(
            model_engine=dsa_engine,
            mapping=Mapping(),
            net_max_seq_len=8192,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=128,
            max_seq_len=8192,
            max_batch_size=8,
            kv_cache_config=dsa_cfg,
            llm_args=Mock(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL",
                    transceiver_runtime="PYTHON",
                    kv_cache_bounce_size_mb=2048,
                ),
                enable_chunked_prefill=False,
                cuda_graph_config=None,
            ),
            speculative_config=None,
            sparse_attention_config=dsa_sparse_cfg,
            profiling_stage_data=None,
            is_disagg=True,
        )
    dsa_creator._skip_est = True
    with patch.dict("os.environ", {"TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION": "1"}):
        dsa_reserved = dsa_creator._estimate_sparse_offload_reserved_device_bytes()
        assert dsa_reserved > 718 * mib
        with (
            patch.object(
                dsa_creator,
                "_get_kv_size_per_token",
                return_value=CacheCost(slope=61 * (128 + 4)),
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(2718 * mib, 4096 * mib)),
            patch.object(
                torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}
            ),
            patch.object(dsa_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
            patch.object(dsa_creator, "_get_penalty_workspace_reserve", return_value=0),
            patch.object(dsa_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
            patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
            patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=2048 * mib),
        ):
            dsa_creator.configure_kv_cache_capacity(None)
    assert dsa_cfg.max_gpu_total_bytes == 2718 * mib

    # Batch page-table width must include generation capacity headroom (+1 token with spec off),
    # which crosses the 4-page rounding boundary at max_seq_len=4096, tokens_per_block=64 (64 -> 68):
    # 7 NVFP4 DSA layers (4 full indexers), top-k 64, factor 2, 1024 batch rows need 581,357,636 B
    # for mandatory offload buffers (including flush ranges), so a 512 MiB bounce leaving
    # 581,330,534 B must be skipped.
    dsa_hdr_engine = Mock()
    dsa_hdr_engine.model.model_config.attn_backend = "TRTLLM"
    dsa_hdr_engine.model.model_config.is_encoder_decoder = False
    dsa_hdr_engine.model.model_config.pretrained_config = SimpleNamespace(
        num_hidden_layers=7,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    dsa_hdr_engine.model.model_config.quant_config = QuantConfig(
        kv_cache_quant_algo=QuantAlgo.NVFP4
    )
    dsa_hdr_engine.mm_encoder_output_budget_bytes = None
    dsa_hdr_engine.mm_encoder_cache = None
    dsa_hdr_cfg = KvCacheConfig(free_gpu_memory_fraction=0.9, max_util_for_resume=0.95)
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        dsa_hdr_creator = KvCacheCreator(
            model_engine=dsa_hdr_engine,
            mapping=Mapping(),
            net_max_seq_len=4096,
            kv_connector_manager=None,
            max_num_tokens=1024,
            max_beam_width=1,
            tokens_per_block=64,
            max_seq_len=4096,
            max_batch_size=1024,
            kv_cache_config=dsa_hdr_cfg,
            llm_args=Mock(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL",
                    transceiver_runtime="PYTHON",
                    kv_cache_bounce_size_mb=512,
                ),
                enable_chunked_prefill=False,
                cuda_graph_config=None,
            ),
            speculative_config=None,
            sparse_attention_config=DeepSeekSparseAttentionConfig(
                index_topk=64,
                index_head_dim=128,
                enable_kv_cache_offload=True,
                kv_cache_offload_config=SparseKvCacheOffloadConfig(gpu_cache_factor=2),
            ),
            profiling_stage_data=None,
            is_disagg=True,
        )
    dsa_hdr_creator._skip_est = True
    with (
        patch.dict("os.environ", {"TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION": "1"}),
        patch(
            "tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager."
            "derive_indexer_k_cache_layer_mask",
            return_value=[True, False, True, False, True, False, True],
        ),
        patch.object(dsa_hdr_creator, "_get_kv_size_per_token", return_value=CacheCost(slope=528)),
        patch.object(torch.cuda, "mem_get_info", return_value=(1128 * mib, 2048 * mib)),
        patch.object(torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}),
        patch.object(dsa_hdr_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
        patch.object(dsa_hdr_creator, "_get_penalty_workspace_reserve", return_value=0),
        patch.object(dsa_hdr_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
        patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
        patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=512 * mib),
    ):
        assert dsa_hdr_creator._estimate_sparse_offload_reserved_device_bytes() == 581357636
        dsa_hdr_creator.configure_kv_cache_capacity(None)
    assert dsa_hdr_cfg.max_gpu_total_bytes == int(1128 * mib * 0.9)

    # Dense V2 GEN worker with disaggregated completion reservation enabled:
    # 32 layers, 8 KV heads, head_dim=128, BF16, 32-token pages -> 4 MiB/block.
    # With 522 MiB free, fraction=0.5, bounce=512 MiB (5 MiB remaining = 1 block):
    # - enable_block_reuse=True requires >= 2 blocks so (cap_blocks - 1) * 32 - 1 > 0 -> skips bounce.
    # - enable_block_reuse=False requires 1 block (32 - 1 = 31 > 0) -> accepts bounce (5 MiB).
    dense_engine = Mock()
    dense_engine.model.runtime_hooks = None
    dense_engine.model.model_config.attn_backend = "TRTLLM"
    dense_engine.model.model_config.is_encoder_decoder = False
    dense_engine.model.model_config.pretrained_config = SimpleNamespace(num_hidden_layers=32)
    dense_engine.model.model_config.quant_config = QuantConfig()
    dense_engine.mm_encoder_output_budget_bytes = None
    dense_engine.mm_encoder_cache = None
    slope_4mib_page = 32 * 2 * 8 * 128 * 2
    for enable_reuse, expected_bytes in ((True, int(522 * mib * 0.5)), (False, 5 * mib)):
        dense_cfg = KvCacheConfig(
            free_gpu_memory_fraction=0.5,
            max_util_for_resume=0.95,
            enable_block_reuse=enable_reuse,
            host_cache_size=0,
            pool_ratio=[1.0],
        )
        with patch.object(
            KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
        ):
            dense_creator = KvCacheCreator(
                model_engine=dense_engine,
                mapping=Mapping(),
                net_max_seq_len=4096,
                kv_connector_manager=None,
                max_num_tokens=256,
                max_beam_width=1,
                tokens_per_block=32,
                max_seq_len=4096,
                max_batch_size=8,
                kv_cache_config=dense_cfg,
                llm_args=Mock(
                    cache_transceiver_config=CacheTransceiverConfig(
                        backend="NIXL",
                        transceiver_runtime="PYTHON",
                        kv_cache_bounce_size_mb=512,
                    ),
                    enable_chunked_prefill=False,
                    cuda_graph_config=None,
                ),
                speculative_config=None,
                sparse_attention_config=None,
                profiling_stage_data=None,
                is_disagg=True,
            )
        dense_creator._skip_est = True
        with (
            patch.dict("os.environ", {"TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION": "1"}),
            patch.object(
                dense_creator,
                "_get_kv_size_per_token",
                return_value=CacheCost(slope=slope_4mib_page),
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(522 * mib, 1024 * mib)),
            patch.object(
                torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}
            ),
            patch.object(dense_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
            patch.object(dense_creator, "_get_penalty_workspace_reserve", return_value=0),
            patch.object(dense_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
            patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
            patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=512 * mib),
        ):
            dense_creator.configure_kv_cache_capacity(None)
        assert dense_cfg.max_gpu_total_bytes == expected_bytes
        # Verify the resulting cap satisfies _clamp_max_seq_len_to_completion_pool (> 0 tokens).
        cap_blocks = dense_cfg.max_gpu_total_bytes // (slope_4mib_page * 32)
        max_end = (cap_blocks - int(enable_reuse)) * 32 - 1
        assert max_end > 0

    # Even when the unreserved budget (8 MiB = 2 blocks at 128 MiB * 1/16) is below the
    # resume-scaled 2-block estimate (8,830,114 B), the guard must NOT fall back to 1 byte and
    # accept a 4 MiB (1-block) cap that makes (1 - 1) * 32 - 1 <= 0 under completion clamp.
    tight_clamp_cfg = KvCacheConfig(
        free_gpu_memory_fraction=1.0 / 16.0,
        max_util_for_resume=0.95,
        enable_block_reuse=True,
        host_cache_size=0,
        pool_ratio=[1.0],
    )
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        tight_clamp_creator = KvCacheCreator(
            model_engine=dense_engine,
            mapping=Mapping(),
            net_max_seq_len=4096,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=32,
            max_seq_len=4096,
            max_batch_size=8,
            kv_cache_config=tight_clamp_cfg,
            llm_args=Mock(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL",
                    transceiver_runtime="PYTHON",
                    kv_cache_bounce_size_mb=64,
                ),
                enable_chunked_prefill=False,
                cuda_graph_config=None,
            ),
            speculative_config=None,
            sparse_attention_config=None,
            profiling_stage_data=None,
            is_disagg=True,
        )
    tight_clamp_creator._skip_est = True
    with (
        patch.dict("os.environ", {"TRTLLM_DISAGG_GEN_COMPLETION_RESERVATION": "1"}),
        patch.object(
            tight_clamp_creator,
            "_get_kv_size_per_token",
            return_value=CacheCost(slope=slope_4mib_page),
        ),
        patch.object(torch.cuda, "mem_get_info", return_value=(128 * mib, 1024 * mib)),
        patch.object(torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}),
        patch.object(tight_clamp_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
        patch.object(tight_clamp_creator, "_get_penalty_workspace_reserve", return_value=0),
        patch.object(tight_clamp_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
        patch.object(torch.cuda, "empty_cache"),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
        patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
        patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=64 * mib),
    ):
        tight_clamp_creator.configure_kv_cache_capacity(None)
    assert tight_clamp_cfg.max_gpu_total_bytes == 8 * mib
    tight_cap_blocks = tight_clamp_cfg.max_gpu_total_bytes // (slope_4mib_page * 32)
    assert (tight_cap_blocks - 1) * 32 - 1 == 31

    # Explicitly configured GUARANTEED_NO_EVICT applies max_util_for_resume to whole physical slots
    # (floor(float32(resume_util) * slots) >= 1):
    # - With resume_util=0.95 and 522 MiB free / fraction 0.5 / 512 MiB bounce, 5 MiB yields 1 slot
    #   whose ledger capacity is floor(0.95 * 1) = 0 -> must skip bounce (keep 261 MiB -> 61 blocks).
    # - With resume_util=1.0, 1 slot yields floor(1.0 * 1) = 1 -> accepts bounce (5 MiB -> 1 block).
    import math

    import numpy as np

    from tensorrt_llm.llmapi.llm_args import (
        CapacitySchedulerPolicy,
        NGramDecodingConfig,
        SchedulerConfig,
    )

    gne_sched = SchedulerConfig(
        capacity_scheduler_policy=CapacitySchedulerPolicy.GUARANTEED_NO_EVICT
    )
    ngram_spec = NGramDecodingConfig(max_draft_len=16, max_matching_ngram_size=2)
    for enable_adp, spec_cfg, free_mib, bounce_mib, resume_util, expected_bytes in (
        (False, None, 522, 512, 0.95, int(522 * mib * 0.5)),
        (False, None, 522, 512, 1.0, 5 * mib),
        # With attention DP (TP2) and 530 MiB free / fraction 0.5 / 512 MiB bounce, 9 MiB yields
        # 2 slots -> floor(0.95 * 2) - 1 ADP dummy block = 0 user blocks -> must skip bounce.
        (True, None, 530, 512, 0.95, int(530 * mib * 0.5)),
        # Without attention DP or speculation on 530 MiB, 2 slots -> floor(0.95 * 2) = 1 user block.
        (False, None, 530, 512, 0.95, 9 * mib),
        # With linear NGram max_draft_len=16 (overlap off) on 530 MiB, 1 prompt + 2 output + 17
        # step + 16 GEN draft placeholders = 36 tokens -> 2 blocks, so 9 MiB (1 admissible block)
        # must skip bounce and preserve 265 MiB (62 admissible blocks); with bounce=0 it also fits.
        (False, ngram_spec, 530, 512, 0.95, int(530 * mib * 0.5)),
        (False, ngram_spec, 530, 0, 0.95, int(530 * mib * 0.5)),
    ):
        gne_cfg = KvCacheConfig(
            free_gpu_memory_fraction=0.5,
            max_util_for_resume=resume_util,
            enable_block_reuse=False,
            host_cache_size=0,
            pool_ratio=[1.0],
        )
        gne_mapping = (
            Mapping(world_size=2, rank=0, tp_size=2, enable_attention_dp=True)
            if enable_adp
            else Mapping()
        )
        with patch.object(
            KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
        ):
            gne_creator = KvCacheCreator(
                model_engine=dense_engine,
                mapping=gne_mapping,
                net_max_seq_len=4096,
                kv_connector_manager=None,
                max_num_tokens=256,
                max_beam_width=1,
                tokens_per_block=32,
                max_seq_len=4096,
                max_batch_size=8,
                kv_cache_config=gne_cfg,
                llm_args=Mock(
                    cache_transceiver_config=CacheTransceiverConfig(
                        backend="NIXL",
                        transceiver_runtime="PYTHON",
                        kv_cache_bounce_size_mb=bounce_mib,
                    ),
                    scheduler_config=gne_sched,
                    disable_overlap_scheduler=True,
                    enable_chunked_prefill=False,
                    cuda_graph_config=None,
                ),
                speculative_config=spec_cfg,
                sparse_attention_config=None,
                profiling_stage_data=None,
                is_disagg=True,
            )
        gne_creator._skip_est = True
        with (
            patch.object(
                gne_creator,
                "_get_kv_size_per_token",
                return_value=CacheCost(slope=slope_4mib_page),
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(free_mib * mib, 1024 * mib)),
            patch.object(
                torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}
            ),
            patch.object(gne_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
            patch.object(gne_creator, "_get_penalty_workspace_reserve", return_value=0),
            patch.object(gne_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
            patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
            patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=bounce_mib * mib),
        ):
            gne_creator.configure_kv_cache_capacity(None)
        assert gne_cfg.max_gpu_total_bytes == expected_bytes

        # Feed the chosen byte cap through KVCacheManagerV2.validate_completion_capacity for the
        # minimum real decoding request (prompt=1, output=2 under NGram; prompt=16, output=1 plain).
        from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
            _get_generation_kv_capacity,
        )

        slots = gne_cfg.max_gpu_total_bytes // (slope_4mib_page * 32)
        admissible_blocks = math.floor(float(np.float32(resume_util)) * slots)
        _, gen_headroom = _get_generation_kv_capacity(spec_cfg, is_draft=False)
        v2_gne = object.__new__(KVCacheManagerV2)
        v2_gne._reserves_completion = True
        v2_gne._reserves_disagg_completion = False
        v2_gne._completion_capacity = admissible_blocks
        v2_gne._completion_dummy_ids = set()
        v2_gne._completion_dummy_limits = {}
        v2_gne.kv_cache_map = {}
        v2_gne._ledger_tokens_per_block = 32
        v2_gne._engine_max_seq_len = 4096
        v2_gne._generation_kv_capacity_headroom = gen_headroom
        v2_gne.num_extra_kv_tokens = 0
        v2_gne._shared_draft_block_width = 0
        v2_gne._disable_overlap_scheduler = True
        v2_gne._has_cp_helix = False
        v2_gne.max_total_draft_tokens = spec_cfg.max_total_draft_tokens if spec_cfg else 0
        v2_gne._completion_adp_dummy_blocks = (
            v2_gne._adp_dummy_completion_blocks() if enable_adp else 0
        )
        req_prompt = 1 if spec_cfg is not None else 16
        req_out = 2 if spec_cfg is not None else 1
        min_real_req = SimpleNamespace(
            is_dummy=False,
            is_context_only_request=False,
            is_generation_only_request=True,
            prompt_len=req_prompt,
            orig_prompt_len=req_prompt,
            max_new_tokens=req_out,
            request_id=1,
        )
        v2_gne.validate_completion_capacity(min_real_req)

    # DeepSeek-V4 NVFP4 sparse offload includes residual dim (64) + dequant scratch buffers.
    dsv4_sparse_cfg = DeepSeekV4SparseAttentionConfig(
        index_topk=2048,
        index_head_dim=128,
        compress_ratios=[4] * 16,
        enable_kv_cache_offload=True,
        kv_cache_offload_config=SparseKvCacheOffloadConfig(gpu_cache_factor=2),
    )
    dsv4_engine = Mock()
    dsv4_engine.model.model_config.attn_backend = "TRTLLM"
    dsv4_engine.model.model_config.is_encoder_decoder = False
    dsv4_engine.model.model_config.pretrained_config = SimpleNamespace(
        num_hidden_layers=16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    dsv4_engine.model.model_config.quant_config = QuantConfig(kv_cache_quant_algo=QuantAlgo.NVFP4)
    dsv4_engine.mm_encoder_output_budget_bytes = None
    dsv4_engine.mm_encoder_cache = None
    dsv4_cfg = KvCacheConfig(free_gpu_memory_fraction=1.0, max_util_for_resume=0.95)
    with patch.object(
        KvCacheCreator, "_get_model_kv_cache_manager_cls", return_value=KVCacheManagerV2
    ):
        dsv4_creator = KvCacheCreator(
            model_engine=dsv4_engine,
            mapping=Mapping(),
            net_max_seq_len=8192,
            kv_connector_manager=None,
            max_num_tokens=256,
            max_beam_width=1,
            tokens_per_block=128,
            max_seq_len=8192,
            max_batch_size=8,
            kv_cache_config=dsv4_cfg,
            llm_args=Mock(
                cache_transceiver_config=CacheTransceiverConfig(
                    backend="NIXL",
                    transceiver_runtime="PYTHON",
                    kv_cache_bounce_size_mb=512,
                ),
                enable_chunked_prefill=False,
                cuda_graph_config=None,
            ),
            speculative_config=None,
            sparse_attention_config=dsv4_sparse_cfg,
            profiling_stage_data=None,
            is_disagg=True,
        )
    dsv4_creator._skip_est = True
    with patch.dict("os.environ", {"TRTLLM_NVFP4_MLA_RESIDUAL_QUANTIZATION": "1"}):
        dsv4_reserved = dsv4_creator._estimate_sparse_offload_reserved_device_bytes()
        # Two NVFP4 dequant scratch copies alone are 2 * (8 * 2048 + 32) * 576 B (~18 MiB) on top of
        # the residual-aware arenas; a budget whose post-indexer/post-bounce remainder sits 1 MiB
        # below dsv4_reserved must skip the 512 MiB bounce and deduct only the mandatory 8 MiB
        # indexer workspace (256 * 8192 * 4 B).
        indexer_ws = 256 * 8192 * 4
        dsv4_free = dsv4_reserved + indexer_ws + 512 * mib - mib
        with (
            patch.object(
                dsv4_creator, "_get_kv_size_per_token", return_value=CacheCost(slope=16 * 32)
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(dsv4_free, dsv4_free + gib)),
            patch.object(
                torch.cuda, "memory_stats", return_value={"allocated_bytes.all.current": 0}
            ),
            patch.object(dsv4_creator, "_get_multimodal_encoder_memory_reserve", return_value=0),
            patch.object(dsv4_creator, "_get_penalty_workspace_reserve", return_value=0),
            patch.object(dsv4_creator, "_get_context_kv_only_drafter_reserve", return_value=0),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch(f"{util}.get_attention_workspace_fixed_bytes", return_value=0),
            patch(f"{util}.get_attention_workspace_bytes_per_token", return_value=0),
            patch(f"{util}.get_kv_cache_bounce_reserve_bytes", return_value=512 * mib),
        ):
            dsv4_creator.configure_kv_cache_capacity(None)
    assert dsv4_cfg.max_gpu_total_bytes == dsv4_free - indexer_ws


@pytest.mark.cpu_only
def test_rows_list_their_parts():
    def tagged(category, size, owner):
        return Entry(
            category=category,
            size_bytes=size,
            source=Source.TAG,
            placement=Placement.TORCH_DEFAULT,
            basis=Basis.LOGICAL,
            owner=owner,
        )

    frame = build_frame(
        DeviceReading(total=180 * GIB, free=150 * GIB, process_used=30 * GIB),
        TorchReading(reserved=2 * GIB, live=2 * GIB),
        [
            tagged(Category.EXECUTOR_RUNTIME, GIB, "Additional executor resources"),
            tagged(Category.SAMPLER, GIB // 2, "Sampler"),
        ],
    )
    text = render(frame, capability())
    assert "of which (GiB): Additional executor resources 1.00, Sampler 0.50" in text

    startup._first = startup.Reading(process=10 * GIB, torch=0, known=0)
    startup._regions.append(startup.RegionSample("custom allreduce workspace", None, 2 * GIB))
    frame = build_frame(
        DeviceReading(total=180 * GIB, free=150 * GIB, process_used=30 * GIB),
        TorchReading(reserved=0, live=0),
        [],
    )
    text = render(frame, capability())
    assert "before the first startup step 10.00" in text
    assert "custom allreduce workspace 2.00" in text

    # Startup parts are per process; they would not reconcile with a
    # device-wide upper bound.
    frame = build_frame(
        DeviceReading(total=180 * GIB, free=150 * GIB, process_used=None),
        TorchReading(reserved=0, live=0),
        [],
    )
    assert "before the first startup step" not in render(frame, capability())


def _cuda_runtime():
    import ctypes
    import glob

    for path in sorted(glob.glob("/usr/local/cuda/lib64/libcudart.so*")):
        try:
            return ctypes.CDLL(path)
        except OSError:
            continue
    return None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures a real allocation")
def test_region_names_only_memory_allocated_outside_torch():
    import ctypes

    # The context must exist first: NVML lists only processes that have
    # one, so checking before creating it skips the test spuriously.
    torch.empty(1, device="cuda")
    if startup._process_used() is None:
        pytest.skip("NVML cannot report this process here")

    with startup.region("torch only"):
        held = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    try:
        # Already counted under PyTorch; claiming it here would double count.
        assert abs(startup._regions[-1].residual_taken) < 64 << 20
    finally:
        del held

    # A library calling cudaMalloc itself: invisible to torch, visible to
    # NVML, and therefore exactly what a region should catch.
    cudart = _cuda_runtime()
    if cudart is None:
        pytest.skip("no CUDA runtime library to call directly")
    pointer = ctypes.c_void_p()
    with startup.region("fake library"):
        assert cudart.cudaMalloc(ctypes.byref(pointer), ctypes.c_size_t(256 << 20)) == 0
    try:
        sample = startup._regions[-1]
        assert sample.name == "fake library"
        assert sample.residual_taken >= 256 << 20
    finally:
        cudart.cudaFree(pointer)
