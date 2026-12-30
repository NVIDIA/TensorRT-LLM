# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-level host/runtime hooks and ``device_copy.CopyPlan`` for Mistral Large 4 deployments.

Provides unified :class:`RuntimeHooks` and :class:`CopyPlan` builders shared across SM107
TP, TEP, and DEP ModelCores without cross-ModelCore imports or model-specific boolean fields:

- Shared executor thread pinning via ``RuntimeHooks.executor_thread_pin_cores=1``
  (handled by ``pyexecutor/host_stall.py::arm_executor_thread``, honoring
  ``TRTLLM_EXECUTOR_THREAD_PIN_CORES`` and ``TLLM_NUMA_AWARE_WORKER_AFFINITY``);
- GPU-local NUMA pinned staging buffers via ``RuntimeHooks.numa_local_pinned_buffers=True``
  for the stock copy pack, steady MTP staging, and standard V2 KV block tables;
- 200 us Python thread switch interval lifecycle (:class:`Ml4ExecutorEvents`);
- :class:`MistralLarge4CacheManager` preserving the owner-only ``fp8_ds_mla``
  latent pool;
- Single-launch Triton :func:`fused_spec_offsets_op` plugged into
  ``RuntimeHooks.spec_offsets_op``;
- Opt-in :func:`build_sm107_copy_plan` merging per-step decoder, DSA metadata, and
  speculative H2D/D2D copies into the in-graph early-copy pack with row-level
  ``changed_span`` tracking on DSA block tables.

Invocation lifecycle: each SM107 ModelCore assigns ``self.runtime_hooks`` and
``self.copy_plan`` in ``__init__``; ``PyExecutor`` / ``DecoderRunner`` read them via
``runtime_hooks_of(model)`` and ``copy_plan_of(model)`` at KV-cache creation
(``pyexecutor/_util.py``, ``engine/model_setup.py``), decoder runner init
(``engine/runners/decoder/{runner,inputs,metadata}.py``), executor lifecycle boundaries
(``py_executor.py``: ``after_warmup``, ``before_overlap_loop``, ``at_shutdown``), and
per-step decode input preparation (``inputs.py``: ``spec_offsets_op``, ``device_copy``).
"""

from __future__ import annotations

import sys
from typing import Optional

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.cache.cache_manager import (
    MistralLarge4CacheManager,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark.ctx_ops import (
    fused_spec_offsets_op,
)
from tensorrt_llm._torch.pyexecutor.device_copy import CopyPlan, CopySite, InGraph
from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
from tensorrt_llm.logger import logger

__all__ = [
    "GIL_SWITCH_US",
    "Ml4ExecutorEvents",
    "build_dep_runtime_hooks",
    "build_sm107_copy_plan",
    "build_tep_runtime_hooks",
    "build_tp_runtime_hooks",
    "fused_spec_offsets_op",
]

_LOG = "ML4 runtime"

# Python thread switch interval while serving (interpreter default is 5000 us).
GIL_SWITCH_US = 200.0

# Keep each int64 speculative RNG upload within 8 KiB (1024 int64 entries),
# including expanded verify rows, so the in-graph replay window (16 KiB) does
# not overflow on large batches.
_MAX_MERGED_RNG_ROWS = 1024

_SPEC_RNG_SITES: frozenset[CopySite] = frozenset(
    {
        CopySite.SPEC_RNG_REQUEST_SEEDS,
        CopySite.SPEC_RNG_REQUEST_OFFSETS,
        CopySite.SPEC_RNG_SEEDS,
        CopySite.SPEC_RNG_OFFSETS,
    }
)

# Per-step copies that no device work reads before the decode graph replay (or
# before DSA/decoder internal device_copy.barrier() points).
_SM107_BASE_MERGED_SITES: frozenset[CopySite] = frozenset(
    {
        CopySite.GRAPH_INPUT_IDS,
        CopySite.GRAPH_POSITION_IDS,
        CopySite.INPUT_IDS,
        CopySite.INPUT_DRAFT_TOKENS,
        CopySite.INPUT_POSITION_IDS,
        CopySite.ATTN_KV_LENS,
        CopySite.ATTN_PROMPT_LENS,
        CopySite.DSA_BLOCK_TABLE,
        CopySite.DSA_INDEXER_BLOCK_OFFSETS,
        CopySite.DSA_KV_LENS_EXPANDED,
        CopySite.DSA_BLOCK_TABLE_EXPANDED,
        CopySite.DSA_GEN_CACHED_TOKEN_INDPTR,
        CopySite.DSA_GEN_KV_INDPTR,
        CopySite.DSA_REQ_IDX_PER_TOKEN,
        CopySite.DSA_SLOT_MAPPING_FP8,
        CopySite.DSA_SLOT_MAPPING_SCALE,
        CopySite.SPEC_REAL_DRAFT_ROWS,
        CopySite.SPEC_DRAFT_PROB_LENS,
        CopySite.SPEC_BATCH_SLOT_IDS,
        CopySite.SPEC_SLOT_TABLE,
        CopySite.SPEC_LOGPROB_DIVISORS,
        CopySite.SPEC_LOGIT_SHIFT_ROWS,
    }
)

_SM107_CHANGED_SPAN_SITES: frozenset[CopySite] = frozenset(
    {
        CopySite.DSA_BLOCK_TABLE,
        CopySite.DSA_INDEXER_BLOCK_OFFSETS,
    }
)


class Ml4ExecutorEvents:
    """Executor lifecycle events for Mistral Large 4 serving (``ExecutorEvents``).

    Lowers the Python GIL switch interval during the overlap serving loop and
    restores the previous interval on shutdown. Thread affinity is owned by the
    shared executor policy (``RuntimeHooks.executor_thread_pin_cores``).
    """

    def __init__(
        self,
        *,
        gil_switch_us: float = GIL_SWITCH_US,
    ) -> None:
        self.gil_switch_us = float(gil_switch_us)
        self._prev_switch_interval: Optional[float] = None

    def after_warmup(self) -> None:
        return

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


def build_sm107_copy_plan(
    *,
    use_cuda_graph: bool = True,
    max_batch_size: Optional[int] = None,
    max_draft_len: Optional[int] = None,
) -> CopyPlan:
    """Build the SM107 Mistral Large 4 :class:`CopyPlan`.

    Returns an empty plan when CUDA graphs are disabled because ``device_copy``
    only opens its pack on replayed CUDA graphs. Drops speculative RNG sites
    from ``merge`` when expanded verify rows exceed ``_MAX_MERGED_RNG_ROWS``
    so the 16 KiB in-graph replay window stays bounded.
    """
    if not use_cuda_graph:
        return CopyPlan()
    merge = _SM107_BASE_MERGED_SITES
    if (
        max_batch_size is not None
        and max_batch_size > 0
        and max_batch_size * (1 + max(int(max_draft_len or 0), 0)) <= _MAX_MERGED_RNG_ROWS
    ):
        merge = merge | _SPEC_RNG_SITES
    return CopyPlan(
        merge=merge,
        changed_span=_SM107_CHANGED_SPAN_SITES,
        parallel_scatter=True,
        final_flush=InGraph(early_copy=True),
    )


def _build_runtime_hooks(
    mapping: object,
    *,
    use_cuda_graph: bool,
    enable_attention_dp: bool,
) -> RuntimeHooks:
    del mapping, use_cuda_graph, enable_attention_dp
    return RuntimeHooks(
        kv_cache_manager_cls=MistralLarge4CacheManager,
        executor_events=Ml4ExecutorEvents(),
        executor_thread_pin_cores=1,
        numa_local_pinned_buffers=True,
        kv_lens_update_once=True,
        spec_offsets_op=fused_spec_offsets_op,
        loop_on_execution_stream=True,
        iteration_timing_one_event=True,
        perf_metrics_timing_side_stream=True,
    )


def build_tp_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for tensor-parallel (TP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
    )


def build_tep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for TP-attention + EP-MoE (TEP) deployments."""
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=False,
    )


def build_dep_runtime_hooks(
    mapping: object = None,
    *,
    use_cuda_graph: bool = True,
    enable_attention_dp: Optional[bool] = None,
) -> RuntimeHooks:
    """Build Mistral Large 4 :class:`RuntimeHooks` for attention-DP (DEP) deployments.

    Args:
        mapping: Parallelism mapping providing ``enable_attention_dp``.
        use_cuda_graph: Accepted for caller symmetry with TP and TEP builders.
        enable_attention_dp: Explicit override for attention-DP mode; defaults to
            ``bool(getattr(mapping, "enable_attention_dp", True))``.
    """
    if enable_attention_dp is None:
        enable_attention_dp = bool(getattr(mapping, "enable_attention_dp", True))
    return _build_runtime_hooks(
        mapping,
        use_cuda_graph=use_cuda_graph,
        enable_attention_dp=enable_attention_dp,
    )
