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
"""Multi-rank (TP=2) sleep/wakeup tests for the MPI/IPC executor path.

Verifies that sleep() and wakeup() correctly release and restore GPU memory on
*all* ranks, not just rank-0.  Uses Qwen3-0.6B with tensor_parallel_size=2 so
the PyExecutor starts two MPI worker processes; the control-listener thread on
rank-1 is exercised by every sleep/wakeup call.

GPU memory assertions query usage per visible CUDA device (not just GPU 0),
so a rank-1 leak on GPU 1 will fail the assertion.
"""

import os

import psutil
import pytest
from utils.llm_data import llm_models_root
from utils.sleep import V2SleepWorker

from tensorrt_llm import LLM
from tensorrt_llm.llmapi import KvCacheConfig, SamplingParams
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy
from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType, SleepConfig

_LLAMA_MODEL_PATH = str(llm_models_root() / "Qwen3/Qwen3-0.6B")

_PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

_SAMPLING_PARAMS = SamplingParams(temperature=0, max_tokens=16)


@pytest.fixture(autouse=True)
def _assert_v2_on_every_rank(monkeypatch, request):
    if getattr(request.node, "callspec", None) is not None and not request.node.callspec.params.get(
        "use_v2", True
    ):
        return

    original_init = GenerationExecutorProxy.__init__

    def init_with_v2_assertion(self, *args, **kwargs):
        kwargs["worker_cls"] = V2SleepWorker
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(GenerationExecutorProxy, "__init__", init_with_v2_assertion)


def _per_device_gpu_memory() -> dict:
    """Return ``{device_index: used_bytes}`` for the current process tree
    across all visible CUDA devices.

    Querying per device (rather than summing) lets callers assert that
    *each* participating GPU's memory changed; an aggregate sum can mask
    a rank-1 leak if rank-0 releases enough memory to compensate.
    """
    try:
        import pynvml
    except ImportError:
        return {}

    # Let NVMLError from nvmlInit() propagate so real initialisation
    # failures surface rather than silently returning empty results.
    pynvml.nvmlInit()

    root_pid = os.getpid()
    targets = frozenset(
        [root_pid] + [p.pid for p in psutil.Process(root_pid).children(recursive=True)]
    )

    result: dict = {}
    device_count = pynvml.nvmlDeviceGetCount()
    for idx in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            result[idx] = sum(p.usedGpuMemory for p in procs if p.pid in targets)
        # pyrefly: ignore [missing-attribute]
        except (pynvml.NVMLError_NotSupported, pynvml.NVMLError_NoPermission):
            # Device not queryable (e.g. MIG slice or insufficient permissions);
            # treat as zero rather than failing the whole probe.
            result[idx] = 0
    return result


@pytest.mark.gpu2
def test_mpi_sleep_wakeup_tp2(process_gpu_memory_info_available):
    """Sleep/wakeup with TP=2 releases GPU memory on both ranks.

    Sequence:
    1. Generate prompts to populate KV cache and exercise the model.
    2. Measure active GPU memory across all devices (covers GPU 0 + GPU 1).
    3. Call sleep() -- should free model weights + KV cache on *all* ranks.
    4. Confirm each active GPU's memory has decreased.
    5. Call wakeup() -- re-materialises all tags.
    6. Confirm each active GPU's memory has recovered.
    7. Re-generate the same prompts; outputs must match pre-sleep results,
       proving that non-rank-0 VMM was correctly restored (a partial restore
       would corrupt forward-pass results or crash NCCL).
    """
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=False, max_tokens=16384, use_kv_cache_manager_v2=True
    )

    llm = LLM(
        model=_LLAMA_MODEL_PATH,
        tensor_parallel_size=2,
        sleep_config=SleepConfig(),
        kv_cache_config=kv_cache_config,
        max_batch_size=4,
        max_seq_len=512,
        max_num_tokens=512,
    )

    sleep_tags = [
        ExecutorMemoryType.KV_CACHE,
        ExecutorMemoryType.MODEL_ENGINE_MAIN,
        ExecutorMemoryType.MODEL_WEIGHTS_MAIN,
    ]

    with llm:
        assert isinstance(llm._executor, GenerationExecutorProxy)
        assert llm._executor.worker_cls is V2SleepWorker
        outputs_before = llm.generate(_PROMPTS, _SAMPLING_PARAMS)
        generated_before = [o.outputs[0].text for o in outputs_before]

        mem_active = _per_device_gpu_memory()
        active_devices = {dev for dev, b in mem_active.items() if b > 0}
        if process_gpu_memory_info_available:
            assert active_devices, (
                "No active GPU devices found before sleep(); "
                "_per_device_gpu_memory() returned zero for all devices. "
                "Check pynvml setup or GPU visibility."
            )

        llm.release(sleep_tags)
        status = llm.get_memory_status()
        assert status.state == "parked"
        assert status.parked_tags == sleep_tags

        mem_sleep = _per_device_gpu_memory()
        if process_gpu_memory_info_available:
            for dev in active_devices:
                assert mem_sleep.get(dev, 0) < mem_active[dev], (
                    f"GPU {dev} memory did not decrease after sleep: "
                    f"active={mem_active[dev] / 2**20:.1f} MiB, "
                    f"sleep={mem_sleep.get(dev, 0) / 2**20:.1f} MiB; "
                    f"rank assigned to GPU {dev} may not have called "
                    f"release_with_tag()"
                )

        llm.resume([ExecutorMemoryType.MODEL_WEIGHTS_MAIN])
        status = llm.get_memory_status()
        assert status.state == "parked"
        assert status.parked_tags == [
            ExecutorMemoryType.KV_CACHE,
            ExecutorMemoryType.MODEL_ENGINE_MAIN,
        ]

        llm.resume()
        assert llm.get_memory_status().state == "running"

        mem_wakeup = _per_device_gpu_memory()
        if process_gpu_memory_info_available:
            for dev in active_devices:
                assert mem_wakeup.get(dev, 0) > mem_sleep.get(dev, 0), (
                    f"GPU {dev} memory did not recover after wakeup: "
                    f"sleep={mem_sleep.get(dev, 0) / 2**20:.1f} MiB, "
                    f"wakeup={mem_wakeup.get(dev, 0) / 2**20:.1f} MiB; "
                    f"rank assigned to GPU {dev} may not have called "
                    f"materialize_with_tag()"
                )

        outputs_after = llm.generate(_PROMPTS, _SAMPLING_PARAMS)
        generated_after = [o.outputs[0].text for o in outputs_after]

    for before, after in zip(generated_before, generated_after, strict=True):
        assert before == after, (
            f"Output mismatch after sleep/wakeup with TP=2.\n"
            f"  Before: {before!r}\n"
            f"  After:  {after!r}\n"
            "This indicates VMM was not correctly restored on all ranks."
        )


@pytest.mark.gpu2
@pytest.mark.parametrize(
    "use_v2", [pytest.param(False, marks=pytest.mark.post_merge), True], ids=["v1", "v2"]
)
def test_mpi_sleep_wakeup_kv_cache_only_tp2(process_gpu_memory_info_available, use_v2):
    """Sleep/wakeup releasing only the KV cache on TP=2.

    Ensures that a partial tag set (KV_CACHE only) propagates correctly to
    rank-1's control listener and that generation still works after wakeup.
    """
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True, max_tokens=16384, use_kv_cache_manager_v2=use_v2
    )

    llm = LLM(
        model=_LLAMA_MODEL_PATH,
        tensor_parallel_size=2,
        sleep_config=SleepConfig(),
        kv_cache_config=kv_cache_config,
        max_batch_size=4,
        max_seq_len=512,
        max_num_tokens=512,
    )

    sleep_tags = [ExecutorMemoryType.KV_CACHE]
    prompts = [prompt * 20 for prompt in _PROMPTS]
    sampling_params = SamplingParams(temperature=0, max_tokens=16, return_perf_metrics=True)

    with llm:
        assert isinstance(llm._executor, GenerationExecutorProxy)
        assert (llm._executor.worker_cls is V2SleepWorker) == use_v2
        outputs_before = llm.generate(prompts, sampling_params)
        generated_before = [o.outputs[0].text for o in outputs_before]

        for cycle in range(2):
            warm_outputs = llm.generate(prompts, sampling_params)
            assert any(
                output.outputs[0].request_perf_metrics.kv_cache_metrics.num_reused_blocks > 0
                for output in warm_outputs
            )
            mem_active = _per_device_gpu_memory()
            active_devices = {dev for dev, size in mem_active.items() if size > 0}
            if process_gpu_memory_info_available:
                assert len(active_devices) == 2
            llm.release(sleep_tags)
            assert llm.get_memory_status().state == "parked"
            mem_sleep = _per_device_gpu_memory()
            llm.resume(sleep_tags)
            assert llm.get_memory_status().state == "running"
            mem_wakeup = _per_device_gpu_memory()
            if process_gpu_memory_info_available:
                for dev in active_devices:
                    assert mem_sleep.get(dev, 0) < mem_active[dev], (
                        f"GPU {dev} KV cache memory was not released by sleep()"
                    )
                    assert mem_wakeup.get(dev, 0) > mem_sleep.get(dev, 0), (
                        f"GPU {dev} KV cache memory was not restored by wakeup()"
                    )
            outputs_after = llm.generate(prompts, sampling_params)
            assert all(
                output.outputs[0].request_perf_metrics.kv_cache_metrics.num_reused_blocks == 0
                for output in outputs_after
            )
            generated_after = [o.outputs[0].text for o in outputs_after]
            assert generated_after == generated_before

    for before, after in zip(generated_before, generated_after, strict=True):
        assert before == after, (
            f"KV-cache-only sleep/wakeup corrupted output on TP=2.\n"
            f"  Before: {before!r}\n"
            f"  After:  {after!r}"
        )
