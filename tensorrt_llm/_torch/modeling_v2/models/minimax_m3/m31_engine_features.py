# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The engine features the MiniMax-M3.1-Flash sm_107 targets turn on: through their ``RuntimeHooks`` (those of every
target, and those of each disaggregated worker role), through their executor events, and once at load
(``arm_at_load``)."""

from __future__ import annotations

import os
from typing import Optional

import torch

from . import m31_pins

# MV2-EXCEPTION(modelcore): the RuntimeHooks fields below (and in the targets' hooks) are engine behaviour (scheduler,
# KV transfer, executor loop, KV cache manager, CUDA graph capture) that a model can only declare; each field carries
# its reason at its definition in pyexecutor/runtime_hooks.py.
#: Engine features every MiniMax-M3.1-Flash sm_107 target turns on (each off by default in the engine); passed as
#: ``RuntimeHooks(**M31_ENGINE_FEATURES, ...)``.
M31_ENGINE_FEATURES = dict(
    # MV2-EXCEPTION(modelcore): sampled Markov-head drafts are drawn ancestrally through the target's installed block
    # sampler even when the speculative config leaves use_ancestral_draft_sampling unset. It changes the acceptance
    # length, so the engine keeps its load-time switch (TRTLLM_DSPARK_DISABLE_ANCESTRAL_OVERRIDE=1, read once when the
    # spec worker is set up) to restore the config's own sampling.
    dspark_ancestral_override=True,
    ctx_srpt_aging=True,
    ctx_oop_retry_gate=True,
    kv_cache_gil_fast_path=True,
    # The sampler's top-p renorm in FlashInfer's deterministic mode: every rank that samples on its own gets
    # bit-identical probabilities, which the fused verify override needs.
    top_p_renorm_deterministic=True,
    # ADP-ONE: the attention-DP host exchanges folded into fewer collectives per step (engaged only on attention DP,
    # when every rank requests it).
    adp_one=True,
)

#: The disaggregated generation workers' features (the TP2, TP4 and TP8 targets): the windowed draft pool's sizing and
#: resize fixes with the drafter's reserve guard, the drafter's index_fill one-hot rows, one request's KV prefetched
#: while the batch decodes, each admitted request's decode headroom reserved (no tier below GPU), the NIXL bounce
#: scatter on the order stream, GPU timestamps, the post-launch admission and resident decode seats (where
#: max_batch_size exceeds the largest decode CUDA graph).
M31_GEN_WORKER = dict(
    resident_decode_seats=True,
    draft_pool_fixes=True,
    draft_kv_reserve_guard=True,
    context_onehot_index_fill=True,
    disagg_gen_prefetch_requests=1,
    disagg_gen_completion_reservation=True,
    bounce_scatter_on_order_stream=True,
    gpu_timestamps=True,
    postlaunch_admission=True,
)

#: The disaggregated context workers' features (the DEP2 and TP2 context targets): context-only preemption with the
#: least-progress victim, the windowed draft pool's sizing and resize fixes with the drafter's reserve guard, the
#: drafter's index_fill one-hot rows, the NIXL bounce scatter on the order stream, GPU timestamps, the post-launch
#: admission, no batch wait while context work is pending, and device memory kept free for the transfer agent.
M31_CTX_WORKER = dict(
    # The transfer agent's fragment pools and peer mappings grow after setup. With a small setup slack they meet a full
    # device: a peer mapping fails (NIXL_ERR_BACKEND), and a PyTorch segment map racing them fails with a driver
    # out-of-memory error. The KV cache leaves 18 GiB free, and the PyTorch cap stays 4 GiB below the free memory.
    context_only_kv_free_memory=18 << 30,
    torch_mem_safety_margin=4 << 30,
    ctx_batch_wait_skip=True,
    postlaunch_admission=True,
    gpu_timestamps=True,
    draft_pool_fixes=True,
    ctx_only_preemption=True,
    context_onehot_index_fill=True,
    draft_kv_reserve_guard=True,
    bounce_scatter_on_order_stream=True,
)


class M31ExecutorEvents:
    """``RuntimeHooks.executor_events`` of the targets that tune FlashInfer MXFP8 GEMMs.

    After warmup and CUDA graph capture, which include both FlashInfer MXFP8 tuning passes (the warmup's and the
    decode-graph pass), the AutoTuner cache is saved to ``TLLM_AUTOTUNER_CACHE_PATH`` when it is set, so the FlashInfer
    tactics persist across starts instead of being re-profiled on every start.
    """

    def after_warmup(self) -> None:
        cache_path = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH")
        if cache_path is None:
            return
        from tensorrt_llm._torch.autotuner import AutoTuner

        autotuner = AutoTuner.get()
        autotuner.profiling_cache.save_cache(cache_path, autotuner.mapping.rank)

    def before_overlap_loop(self) -> None:
        """Nothing to do."""

    def at_shutdown(self) -> None:
        """Nothing to do."""


def arm_at_load(model: torch.nn.Module, tactic_pins: Optional[str] = None) -> None:
    """The features every target turns on once its weights are loaded, before the executor warms up; once per model
    (``cache_derived_state`` may run again).

    * The model's DFlash / DSpark worker builds each request's drafter context allocation on the host where it is
      known instead of reading it back from the device (``DFlashWorker.enable_host_ctx_alloc``).
    * With ``tactic_pins`` (the target's bundle topology), this rank's bundled tactic pins are preloaded into the
      AutoTuner (``m31_pins.install``), so the warmup serves the shapes they cover instead of profiling them.
    """
    if getattr(model, "_m31_armed_at_load", False):
        return
    model._m31_armed_at_load = True
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = getattr(model, "spec_worker", None)
    if isinstance(worker, DFlashWorker):
        worker.enable_host_ctx_alloc()
    if tactic_pins is not None:
        m31_pins.install(tactic_pins, model.model_config.mapping.rank)
