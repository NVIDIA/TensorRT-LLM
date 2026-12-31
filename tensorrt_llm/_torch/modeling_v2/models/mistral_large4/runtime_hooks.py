# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level host/runtime hooks for Mistral Large 4 deployments.

Provides unified :class:`RuntimeHooks` builders shared across TP, TEP, and DEP
ModelCores without cross-ModelCore imports or model-specific boolean fields on
:class:`RuntimeHooks`:

- Shared executor thread pinning via ``RuntimeHooks.executor_thread_pin_cores=1``
  (handled by ``pyexecutor/host_stall.py::arm_executor_thread``, honoring
  ``TRTLLM_EXECUTOR_THREAD_PIN_CORES`` and ``TLLM_NUMA_AWARE_WORKER_AFFINITY``);
- 200 us Python thread switch interval lifecycle (:class:`Ml4ExecutorEvents`);
- :class:`MistralLarge4CacheManager` preserving the owner-only ``fp8_ds_mla``
  latent pool;
- Single-launch Triton :func:`fused_spec_offsets_op` plugged into
  ``RuntimeHooks.spec_offsets_op``.

Invocation lifecycle: each SM107 ModelCore assigns ``self.runtime_hooks`` in
``__init__``; ``PyExecutor`` / ``ModelEngine`` read it via ``runtime_hooks_of(model)``
at KV-cache creation (``pyexecutor/_util.py``, ``engine/model_setup.py``),
decoder runner init (``engine/runners/decoder/{runner,inputs,metadata}.py``), executor
lifecycle boundaries (``py_executor.py``: ``after_warmup``, ``before_overlap_loop``,
``at_shutdown``), and per-step decode input preparation (``inputs.py``: ``spec_offsets_op``).
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._host_page_retention import (
    HostPolicyUnavailable,
    apply_purge_policy,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.ctx_ops import (
    fused_spec_offsets_op,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.logger import logger

# Opt-in toggle for Grace-Blackwell mimalloc host page retention after warmup.
# Why it exists: prevents ATS TLB shootdowns during sparse KV decode gathers on sm_103.
# Default on ("1"): raises purge_delay to 1000 ms on sm_103 CUDA ranks after warmup.
# When to change: set TRTLLM_ML4_HOST_PAGE_RETENTION=0 to retain libc10 default purging.
_HOST_PAGE_RETENTION_ENV = "TRTLLM_ML4_HOST_PAGE_RETENTION"
GIL_SWITCH_US = 200.0
_LOG = "modeling_v2 Mistral Large 4"


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


class Ml4ExecutorEvents:
    """Executor lifecycle events for Mistral Large 4 serving (``ExecutorEvents``).

    Lowers the Python GIL switch interval during the overlap serving loop and
    restores the previous interval on shutdown. On SM103 Grace-Blackwell ranks,
    raises mimalloc ``purge_delay`` after warmup to prevent ATS TLB shootdowns.
    """

    def __init__(
        self,
        *,
        gil_switch_us: float = GIL_SWITCH_US,
        apply_host_page_retention: bool = False,
    ) -> None:
        self.gil_switch_us = float(gil_switch_us)
        self.apply_host_page_retention = bool(apply_host_page_retention)
        self._prev_switch_interval: Optional[float] = None

    def after_warmup(self) -> None:
        if not self.apply_host_page_retention:
            return
        try:
            import torch

            if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
                return
            previous, new = apply_purge_policy()
            logger.info(f"{_LOG}: mimalloc purge_delay {previous} -> {new} ms")
        except (HostPolicyUnavailable, OSError, RuntimeError) as exc:
            logger.debug(f"{_LOG}: host_page_retention skipped: {exc}")

    def before_overlap_loop(self) -> None:
        self._prev_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(self.gil_switch_us / 1_000_000)
        logger.info(f"{_LOG}: thread switch interval {sys.getswitchinterval() * 1e6:.0f} us")

    def on_iteration(self, iteration: int) -> None:
        del iteration

    def at_shutdown(self) -> None:
        if self._prev_switch_interval is not None:
            sys.setswitchinterval(self._prev_switch_interval)
            self._prev_switch_interval = None


def _build_runtime_hooks(
    mapping: object,
    *,
    use_cuda_graph: bool,
    enable_attention_dp: bool,
    sm103_opts: bool = False,
) -> RuntimeHooks:
    del mapping, use_cuda_graph, enable_attention_dp
    if not sm103_opts:
        return RuntimeHooks(
            kv_cache_manager_cls=MistralLarge4CacheManager,
            executor_events=Ml4ExecutorEvents(),
            executor_thread_pin_cores=1,
            kv_lens_update_once=True,
            spec_offsets_op=fused_spec_offsets_op,
            loop_on_execution_stream=True,
            iteration_timing_one_event=True,
            perf_metrics_timing_side_stream=True,
        )
    return RuntimeHooks(
        kv_cache_manager_cls=MistralLarge4CacheManager,
        executor_events=Ml4ExecutorEvents(
            apply_host_page_retention=_env_flag(_HOST_PAGE_RETENTION_ENV, True)
        ),
        executor_thread_pin_cores=1,
        kv_lens_update_once=True,
        spec_offsets_op=fused_spec_offsets_op,
        loop_on_execution_stream=True,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
        stage_decode_inputs=True,
        prioritize_decode_graphs=True,
        prompts_to_owners=True,
        skip_adp_count_gather=True,
        skip_verify_row_gather=True,
        merge_tuned_tactics_across_ranks=True,
        skip_greedy_rng_upload=True,
        exact_context_demotion=True,
        ctx_oop_retry_gate=True,
        ctx_srpt_aging=True,
        ctx_batch_wait_skip=True,
        kv_cache_gil_fast_path=True,
        spec_tail_bookkeep=True,
        context_onehot_index_fill=True,
        dspark_ancestral_override=True,
        spec_small_h2d=True,
        sampler_d2h_side_stream=True,
    )


def build_tp_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    sm103_opts: bool = False,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for tensor-parallel (TP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
        sm103_opts=sm103_opts,
    )


def build_tep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    sm103_opts: bool = False,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for TP-attention + EP-MoE (TEP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
        sm103_opts=sm103_opts,
    )


def build_dep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    enable_attention_dp: Optional[bool] = None,
    sm103_opts: bool = False,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for attention-DP (DEP) deployments.

    Args:
        mapping: Parallelism mapping providing ``enable_attention_dp``.
        use_cuda_graph: Accepted for caller symmetry with TP and TEP builders.
        enable_attention_dp: Explicit override for attention-DP mode; defaults to
            ``bool(getattr(mapping, "enable_attention_dp", True))``.
        sm103_opts: Enable verified SM103 host/scheduler/speculative hooks and
            GB300 host page retention.
    """
    if enable_attention_dp is None:
        enable_attention_dp = bool(getattr(mapping, "enable_attention_dp", True))
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=enable_attention_dp,
        sm103_opts=sm103_opts,
    )
