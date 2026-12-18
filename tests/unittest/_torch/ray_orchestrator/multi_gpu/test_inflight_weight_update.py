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
"""End-to-end test for in-flight (non-draining) weight update.

The draining variant (``drain=True``) waits for ``active_requests`` and
``waiting_queue`` to empty before firing the control action, so the engine has
exclusive access during the weight reload. That path is covered by
``test_llm_update_weights*``.

This test exercises the ``drain=False`` path instead: weights are updated while
generation requests are still in flight. It verifies the race called out in
``PyExecutor._prepare_and_schedule_batch`` -- a refit that pauses
``GENERATION_IN_PROGRESS`` requests must not leave ``_forward_step`` consuming
entries whose KV cache has just been freed -- by asserting that:

1. The in-flight requests submitted before the update finish without error.
2. A fresh generation after the update matches the HuggingFace reference,
   confirming the new weights were actually applied.
"""

import asyncio
import threading
from typing import List, Optional, Tuple

import pytest
import torch
from _torch.ray_orchestrator.single_gpu.test_llm_update_weights import (
    RefHFModelWithIPCHandles,
    compare_logits,
)
from transformers import AutoTokenizer
from utils.llm_data import llm_models_root
from utils.torch_ref import RefHFModel
from utils.util import skip_pre_hopper

from tensorrt_llm import AsyncLLM
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.executor.ray.utils import control_action_decorator
from tensorrt_llm.llmapi import KvCacheConfig, SamplingParams
from tensorrt_llm.llmapi.rlhf_utils import WorkerExtension

# Module path used by the Ray worker to import the extension below. With
# ``TLLM_RAY_FORCE_LOCAL_CLUSTER=1`` (set by the ray_orchestrator conftest) the
# workers are local processes that inherit this driver's sys.path, so the test
# module is importable by qualname.
_EXTENSION_CLS = (
    "_torch.ray_orchestrator.multi_gpu.test_inflight_weight_update.InflightUpdateWorkerExtension"
)


class InflightUpdateWorkerExtension(WorkerExtension):
    """Default RLHF worker extension, but with a non-draining ``update_weights``.

    Only the decorator changes: ``drain=False`` makes the control action fire as
    soon as a fetched batch contains the control sentinel, instead of waiting for
    the engine to drain. The body is inherited unchanged from
    ``WorkerExtension.update_weights``.

    Also exposes a worker-side readiness signal and scheduling hold so the test
    proves at least one generation request stays open across both the weight
    reload and the finalize prefix-cache reset rather than relying on sleep.
    """

    def arm_inflight_hold(self) -> None:
        self._inflight_ready = threading.Event()
        self._orig_schedule = self.engine._schedule

        def _gated_schedule():
            kv_mgr = self.engine.kv_cache_manager
            has_open_gen = any(
                req.state == LlmRequestState.GENERATION_IN_PROGRESS
                and req.py_request_id in kv_mgr.kv_cache_map
                for req in self.engine.active_requests
            )
            if has_open_gen:
                self._inflight_ready.set()
                return ScheduledRequests(), [], 0
            return self._orig_schedule()

        self.engine._schedule = _gated_schedule

    def wait_for_inflight_ready(self, timeout: float = 30.0) -> int:
        if not self._inflight_ready.wait(timeout=timeout):
            raise TimeoutError(
                f"Timed out after {timeout}s waiting for in-flight requests to enter generation"
            )
        return len(self.engine.kv_cache_manager.kv_cache_map)

    def release_inflight_hold(self) -> None:
        orig_schedule = getattr(self, "_orig_schedule", None)
        if orig_schedule is not None:
            self.engine._schedule = orig_schedule
            del self._orig_schedule

    @control_action_decorator(drain=False)
    def update_weights(self, ipc_handles: Optional[dict] = None) -> int:
        # Call the raw, undecorated body of the base implementation. Invoking
        # ``super().update_weights(...)`` directly would re-enter the drain=True
        # control_action context manager and nest control actions.
        kv_mgr = self.engine.kv_cache_manager
        open_caches_before = len(kv_mgr.kv_cache_map)
        assert open_caches_before > 0, (
            "Expected at least one open KV cache when non-draining update_weights runs"
        )
        try:
            WorkerExtension.update_weights.__wrapped__(self, ipc_handles)
        finally:
            if ipc_handles is None:
                self.release_inflight_hold()
        if ipc_handles is None:
            open_caches_after = len(kv_mgr.kv_cache_map)
            assert open_caches_after == open_caches_before, (
                f"Expected open KV caches to survive prefix cache reset "
                f"({open_caches_before} before, {open_caches_after} after)"
            )
        return open_caches_before


async def _run_generate_async(
    llm: AsyncLLM,
    hf_model: RefHFModel,
    prompts: List[List[int]],
    sampling_params: SamplingParams,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Async counterpart of single_gpu ``run_generate``: generate, then compare
    against the HuggingFace reference run over the produced token ids."""
    outputs = await asyncio.gather(*[llm.generate_async(p, sampling_params) for p in prompts])
    llm_logits = [o.outputs[0].generation_logits for o in outputs]
    llm_responses = [o.outputs[0].token_ids for o in outputs]

    input_ids, attention_mask, position_ids = RefHFModel.pad_data(prompts, llm_responses)
    ref_logits = hf_model.generate_batch_with_padding(
        input_ids, attention_mask, position_ids, llm_responses, return_logits=True
    )
    return llm_logits, ref_logits


@pytest.mark.ray
@pytest.mark.asyncio
@skip_pre_hopper
async def test_inflight_weight_update():
    model_dir = str(llm_models_root() / "Qwen3/Qwen3-0.6B")
    num_hidden_layers = 1

    # Reference HF model providing the "new" weights via CUDA IPC handles.
    hf_model = RefHFModelWithIPCHandles(model_dir, num_hidden_layers=num_hidden_layers)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    prompts_texts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    prompts = [tokenizer.encode(p) for p in prompts_texts]
    del tokenizer

    # Exercise KVCM V2 with block reuse enabled across an in-flight weight
    # update. Phase B's finalize step (update_weights(None) ->
    # reset_prefix_cache() -> clear_reusable_blocks()) clears the radix tree
    # while Phase A's requests are still open and transitions those open caches
    # to VIRTUAL_STOP so their subsequent commits / completion in Phase C
    # cannot re-publish pre-refit blocks into the tree. Phase D then recomputes
    # fresh KV under the new weights and matches the HF reference.
    kv_cache_config = KvCacheConfig(
        enable_block_reuse=True,
        use_kv_cache_manager_v2=True,
        free_gpu_memory_fraction=0.1,
    )

    async with AsyncLLM(
        model=model_dir,
        ray_worker_extension_cls=_EXTENSION_CLS,
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        load_format="dummy",
        kv_cache_config=kv_cache_config,
        model_kwargs={"num_hidden_layers": num_hidden_layers},
    ) as llm:
        # Phase A: arm the worker-side hold, launch generations that cannot exit
        # early on EOS, and wait for workers to signal that at least one request
        # has entered GENERATION_IN_PROGRESS with an open KV cache.
        await llm.collective_rpc("arm_inflight_hold")
        inflight_max_tokens = 64
        inflight_params = SamplingParams(
            temperature=0, max_tokens=inflight_max_tokens, ignore_eos=True
        )
        inflight_tasks = [
            asyncio.ensure_future(llm.generate_async(p, inflight_params)) for p in prompts
        ]
        try:
            ready_counts = await llm.collective_rpc("wait_for_inflight_ready", args=(30.0,))
            assert all(count > 0 for count in ready_counts), (
                f"Expected open KV caches on every worker before refit, got {ready_counts}"
            )

            # Phase B: update weights while requests are held open in flight.
            # drain=False, so each action fires at the next step boundary
            # without draining; finalize releases the hold only after
            # reset_prefix_cache() runs with open caches still alive.
            ipc_handles = hf_model.get_weight_ipc_handles_serialized([0, 1])
            open_during_load = await llm.collective_rpc("update_weights", args=(ipc_handles,))
            assert all(count > 0 for count in open_during_load), (
                f"Expected open KV caches during weight load, got {open_during_load}"
            )
            # Finalize (process_weights_after_loading + prefix cache reset).
            open_during_reset = await llm.collective_rpc("update_weights", args=(None,))
            assert all(count > 0 for count in open_during_reset), (
                f"Expected open KV caches during prefix cache reset, got {open_during_reset}"
            )
        finally:
            await llm.collective_rpc("release_inflight_hold")

        # Phase C: the in-flight requests must finish without error despite the
        # mid-flight pause/refit. This is the KV-already-freed race guard.
        inflight_outputs = await asyncio.gather(*inflight_tasks)
        for out in inflight_outputs:
            assert len(out.outputs[0].token_ids) == inflight_max_tokens, (
                "In-flight request did not finish full generation after a non-draining "
                "weight update"
            )

        # Phase D: a fresh generation after the update must match the HF
        # reference, confirming the new weights took effect.
        verify_params = SamplingParams(temperature=0, return_generation_logits=True, max_tokens=32)
        llm_logits, ref_logits = await _run_generate_async(llm, hf_model, prompts, verify_params)
        compare_logits(llm_logits, ref_logits)
