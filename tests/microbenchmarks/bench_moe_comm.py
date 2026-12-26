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

# ruff: noqa: E501

"""Unified MoE communication microbenchmark (MPI).

This benchmarks ONLY the communication kernels, specifically:
- Communication.dispatch()
- Communication.combine()

dispatch_us and combine_us report CUPTI kernel spans, using CUDA graph replay by
default or eager execution with --no_cuda_graph. If CUPTI is unavailable, timing
falls back to CUDA events and benchmark_metadata.warning records the reason;
otherwise it is null. --kernel_breakdown additionally prints per-kernel statistics.

Launch (examples):

```bash
# Minimal: sweep batch sizes 1..1024 (powers of 2) on ep=8.
# --profile means a pre-defined combo of hidden_size, top_k, and num_experts
python tests/microbenchmarks/bench_moe_comm.py \
    --ep_size 8 --backend NVLINK_ONE_SIDED --profile deepseek_v3 -b 1 -e 1024 -f 2

# Add kernel breakdown and per-iteration stats; save results to JSON.
# --perfect_router removes routing variance so timings are stable across iterations.
python tests/microbenchmarks/bench_moe_comm.py \
    --ep_size 8 --backend NVLINK_ONE_SIDED --profile deepseek_v3 --perfect_router \
    --kernel_breakdown --iter_stats -b 1 -e 1024 -f 2 --output_file out.json

# mpirun mode: workers are pre-launched by MPI instead of spawned internally.
# Useful for multi-node, or when MPIPoolExecutor spawn causes issues.
mpirun -n 8 python tests/microbenchmarks/bench_moe_comm.py \
    --backend NVLINK_ONE_SIDED --profile deepseek_v3 --perfect_router \
    --kernel_breakdown --iter_stats -b 1 -e 1024 -f 2 --output_file out.json

```
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import pickle
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cloudpickle
import torch
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

import tensorrt_llm as tllm
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import MoE
from tensorrt_llm._torch.moe.fused_moe.communication import Communication, CommunicationFactory
from tensorrt_llm._torch.moe.fused_moe.communication.nvlink_one_sided import NVLinkOneSided
from tensorrt_llm._torch.moe.fused_moe.cutlass import cutlass_leaves_in_resolution_order
from tensorrt_llm._torch.moe.fused_moe.routing import DefaultMoeRoutingMethod
from tensorrt_llm._torch.nccl_window_graph import (
    nccl_window_graph_capture,
    release_nccl_window_graph_owner,
)
from tensorrt_llm._torch.nccl_window_tensor_scope import discard_nccl_window_tensor_outputs
from tensorrt_llm._utils import local_mpi_rank, mpi_allgather, mpi_barrier, mpi_rank, mpi_world_size
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig
from tensorrt_llm.quantization.mode import QuantAlgo


@dataclass(frozen=True)
class _DummyPretrainedConfig:
    # Only the two attributes used by CommunicationFactory / ModelConfig.torch_dtype.
    hidden_size: int
    torch_dtype: torch.dtype


@dataclass(frozen=True)
class Profile:
    name: str
    hidden_size: int
    top_k: int
    num_experts: int
    quant_algo: QuantAlgo


PROFILES: Dict[str, Profile] = {
    "gpt_oss": Profile(
        name="gpt_oss",
        hidden_size=2880,
        top_k=4,
        num_experts=128,
        quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8,
    ),
    "deepseek_v3": Profile(
        name="deepseek_v3",
        hidden_size=7168,
        top_k=8,
        num_experts=256,
        # Notice: Cutlass quantize_input() is a no-op for FP8_BLOCK_SCALES: dispatch
        # carries BF16 activations, not post-quantized FP8 payloads.
        quant_algo=QuantAlgo.FP8_BLOCK_SCALES,
    ),
    "deepseek_v4_flash": Profile(
        name="deepseek_v4_flash",
        hidden_size=4096,
        top_k=6,
        num_experts=256,
        quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8,
    ),
    "deepseek_v4_pro": Profile(
        name="deepseek_v4_pro",
        hidden_size=7168,
        top_k=6,
        num_experts=384,
        quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8,
    ),
    "kimi_k3": Profile(
        name="kimi_k3",
        # All-to-all exchanges latent MoE activations, not the model's 7168-wide states.
        hidden_size=3584,
        top_k=16,
        num_experts=896,
        quant_algo=QuantAlgo.W4A8_MXFP4_MXFP8,
    ),
    "qwen3p8_2p4t_a95b": Profile(
        name="qwen3p8_2p4t_a95b",
        hidden_size=8192,
        top_k=10,
        num_experts=512,
        quant_algo=QuantAlgo.NO_QUANT,
    ),
}


def _maybe_warn_rank0(msg: str):
    if mpi_rank() == 0:
        print(msg, flush=True)


def _sync():
    torch.cuda.synchronize()
    mpi_barrier()


def _set_device_from_local_rank():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    local_rank = local_mpi_rank()
    device_count = torch.cuda.device_count()
    if local_rank >= device_count:
        raise RuntimeError(
            "Detected GPU oversubscription: "
            f"local_mpi_rank={local_rank} >= cuda_device_count={device_count}. "
            "Reduce local MPI ranks to match visible GPU count "
            "(e.g. srun --ntasks-per-node=<gpus>, "
            "mpirun --map-by ppr:<gpus>:node, "
            "or adjust CUDA_VISIBLE_DEVICES)."
        )
    dev = local_rank % device_count
    torch.cuda.set_device(dev)
    return dev


def _make_inputs(
    local_num_tokens: int,
    hidden_size: int,
    top_k: int,
    num_experts_total: int,
    experts_per_rank: int,
    act_dtype: torch.dtype,
    device: torch.device,
    quant_algo: QuantAlgo,
    backend: Communication,
    moe: Optional[MoE] = None,
    perfect_router: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    # Hidden states: payload we want to communicate.
    hidden_states = torch.randn(local_num_tokens, hidden_size, dtype=act_dtype, device=device)
    # We keep scaling factors optional; most strategies can ignore it.
    hidden_states_sf = None
    # Post-quant communication: Quantize → Dispatch (mirrors ConfigurableMoE ordering),
    # using Cutlass' quantize_input() (outside the timed comm region).
    if quant_algo != QuantAlgo.NO_QUANT and backend.supports_post_quant_dispatch():
        hidden_states, hidden_states_sf = moe.quantize_input(hidden_states, post_quant_comm=True)
    if perfect_router:
        assert experts_per_rank > 0
        assert num_experts_total % experts_per_rank == 0
        ep_size = num_experts_total // experts_per_rank
        rank = mpi_rank()
        assert 0 <= rank < ep_size

        # Fair routing across both ranks and experts:
        # flatten (token, top-k) slots into a sequence and cycle as:
        #   rank r expert0, rank r+1 expert0, ..., then rank r expert1, ...
        flat_slots = torch.arange(local_num_tokens * top_k, device=device, dtype=torch.int64)
        schedule = flat_slots + rank
        target_rank = schedule % ep_size
        local_expert = (schedule // ep_size) % experts_per_rank
        token_selected_slots = (
            (target_rank * experts_per_rank + local_expert)
            .view(local_num_tokens, top_k)
            .to(torch.int32)
        )
    else:
        # Routing IDs: global expert IDs in [0, num_experts_total).
        token_selected_slots = torch.randint(
            0,
            num_experts_total,
            (local_num_tokens, top_k),
            dtype=torch.int32,
            device=device,
        )
        # Router weights/scales.

    # The value of token_final_scales doesn't matter for communication.
    token_final_scales = torch.rand(local_num_tokens, top_k, dtype=torch.float32, device=device)

    return hidden_states, hidden_states_sf, token_selected_slots, token_final_scales


def _create_mapping(ep_size: int) -> Mapping:
    rank = mpi_rank()
    return Mapping(
        rank=rank,
        tp_size=ep_size,
        moe_ep_size=ep_size,
        enable_attention_dp=True,
        world_size=ep_size,
    )


def _create_model_config(
    *,
    mapping: Mapping,
    hidden_size: int,
    act_dtype: torch.dtype,
    max_num_tokens_per_rank: int,
    quant_config: Optional[QuantConfig],
    use_low_precision_combine: bool = False,
) -> ModelConfig:
    # Keep it minimal: just enough fields for CommunicationFactory.
    return ModelConfig(
        pretrained_config=_DummyPretrainedConfig(hidden_size=hidden_size, torch_dtype=act_dtype),
        mapping=mapping,
        quant_config=(quant_config or QuantConfig()),
        max_num_tokens=int(max_num_tokens_per_rank),
        moe_max_num_tokens=int(max_num_tokens_per_rank),
        use_cuda_graph=False,
        use_low_precision_moe_combine=use_low_precision_combine,
    )


def _demangle_names(names: List[str]) -> Dict[str, str]:
    """Demangle C++ symbol names via cxxfilt. Returns {mangled: demangled}."""
    try:
        import cxxfilt

        return {n: cxxfilt.demangle(n) for n in names}
    except Exception:
        return {n: n for n in names}


def _build_kernel_stats_cupti(
    cupti_kernels: List[Tuple[str, int, int]],
    cupti_events: list[tuple[int, int]],
    phase_event_ids: list[tuple[int, int, int, int]],
) -> Dict[str, Any]:
    """Attribute kernels to event windows and measure each iteration's kernel span."""
    expected_ids = {event_id for iteration in phase_event_ids for event_id in iteration}
    if len(expected_ids) != 4 * len(phase_event_ids):
        raise RuntimeError("Each benchmark timing event must have a distinct CUPTI event ID.")
    event_timestamps: dict[int, int] = {}
    for event_id, timestamp in cupti_events:
        if event_id not in expected_ids:
            continue
        if timestamp <= 0 or event_id in event_timestamps:
            raise RuntimeError(f"CUPTI returned an invalid or duplicate timing event: {event_id}")
        event_timestamps[event_id] = timestamp
    missing_ids = expected_ids - event_timestamps.keys()
    if missing_ids:
        raise RuntimeError(
            f"CUPTI is missing {len(missing_ids)} of {len(expected_ids)} timing events. "
            "CUDA_EVENT tracking must be enabled before CUDA context creation."
        )
    if not cupti_kernels:
        raise RuntimeError("CUPTI captured no kernels for the timed run.")

    phase_windows = []
    for d_start_id, d_end_id, c_start_id, c_end_id in phase_event_ids:
        d_start, d_end, c_start, c_end = (
            event_timestamps[event_id] for event_id in (d_start_id, d_end_id, c_start_id, c_end_id)
        )
        if not d_start <= d_end <= c_start <= c_end:
            raise RuntimeError("CUPTI timing events are not in dispatch/combine execution order.")
        if phase_windows and d_start < phase_windows[-1][3]:
            raise RuntimeError("CUPTI iteration timing windows overlap.")
        phase_windows.append((d_start, d_end, c_start, c_end))

    phase_bounds: dict[str, list[tuple[int, int] | None]] = {
        phase: [None] * len(phase_windows) for phase in ("dispatch", "combine")
    }

    cupti_kernels.sort(key=lambda kernel: kernel[1])

    unique_names = list({name for name, _, _ in cupti_kernels})
    demangled_names = _demangle_names(unique_names)
    kernel_times: Dict[str, Dict[str, List[float]]] = {
        "dispatch": {},
        "combine": {},
        "other": {},
    }

    for name, kernel_start, kernel_end in cupti_kernels:
        if kernel_start <= 0 or kernel_end <= kernel_start:
            raise RuntimeError(f"CUPTI returned invalid kernel timestamps for {name}.")
        category = "other"
        for iteration, (d_start, d_end, c_start, c_end) in enumerate(phase_windows):
            for phase, start, end in (("dispatch", d_start, d_end), ("combine", c_start, c_end)):
                if kernel_start >= start and kernel_end <= end:
                    category = phase
                    bounds = phase_bounds[phase][iteration]
                    phase_bounds[phase][iteration] = (
                        (min(bounds[0], kernel_start), max(bounds[1], kernel_end))
                        if bounds is not None
                        else (kernel_start, kernel_end)
                    )
                    break
                if kernel_start < end and kernel_end > start:
                    raise RuntimeError(f"CUPTI kernel {name} crosses a {phase} timing boundary.")
            if category != "other":
                break

        demangled_name = demangled_names.get(name, name)
        kernel_times[category].setdefault(demangled_name, []).append(
            (kernel_end - kernel_start) / 1e3
        )

    def _build(category: str) -> List[Dict[str, Any]]:
        result = [
            {"name": name, "count": len(times), "_times": times}
            for name, times in kernel_times[category].items()
        ]
        result.sort(key=lambda kernel: sum(kernel["_times"]) / len(kernel["_times"]), reverse=True)
        return result

    spans = {}
    for phase, bounds in phase_bounds.items():
        if any(bound is None for bound in bounds):
            raise RuntimeError(
                f"CUPTI captured no {phase} kernels in one or more timed iterations."
            )
        # A span retains inter-kernel gaps but counts overlapping PDL kernels only once.
        spans[f"{phase}_us_kernel_span"] = [
            (bound[1] - bound[0]) / 1e3 for bound in bounds if bound is not None
        ]

    return {
        **spans,
        "dispatch_kernels": _build("dispatch"),
        "combine_kernels": _build("combine"),
        "other_kernels": _build("other"),
    }


def _init_cupti() -> tuple[Any, list[tuple[str, int, int]], list[tuple[int, int]]]:
    """Enable kernel and CUDA-event tracking before CUDA context creation."""
    from cupti import cupti

    cupti_kernels: list[tuple[str, int, int]] = []
    cupti_events: list[tuple[int, int]] = []

    def _buf_requested() -> tuple[int, int]:
        return 8 * 1024 * 1024, 0

    def _buf_completed(activities) -> None:
        for activity in activities:
            if activity.kind == cupti.ActivityKind.CONCURRENT_KERNEL:
                cupti_kernels.append((activity.name, activity.start, activity.end))
            elif activity.kind == cupti.ActivityKind.CUDA_EVENT:
                cupti_events.append((activity.event_id, activity.device_timestamp))

    enabled = []
    try:
        cupti.activity_register_callbacks(_buf_requested, _buf_completed)
        for kind in (cupti.ActivityKind.CONCURRENT_KERNEL, cupti.ActivityKind.CUDA_EVENT):
            cupti.activity_enable(kind)
            enabled.append(kind)
        cupti.activity_enable_cuda_event_device_timestamps(1)
    except (cupti.cuptiError, AttributeError) as exc:
        cleanup_errors = []
        for kind in reversed(enabled):
            try:
                cupti.activity_disable(kind)
            except cupti.cuptiError as cleanup_exc:
                cleanup_errors.append(str(cleanup_exc))
        raise RuntimeError(
            f"Cannot enable CUPTI kernel/event tracing: {exc}; cleanup errors: {cleanup_errors}"
        ) from exc
    return cupti, cupti_kernels, cupti_events


_CUPTI_FALLBACK_WARNING_SHOWN = False


def _warn_kernel_span_unavailable(reason: str) -> str:
    global _CUPTI_FALLBACK_WARNING_SHOWN
    warning = (
        "CUPTI kernel-span timing is unavailable. "
        "Falling back to CUDA-event timing, which may include non-kernel bubbles before "
        "the first kernel and after the last kernel. Kernel-span timing excludes these "
        "boundary bubbles and is generally more representative of communication-kernel "
        f"execution time in E2E workloads. Reason: {reason}"
    )
    if not _CUPTI_FALLBACK_WARNING_SHOWN:
        _maybe_warn_rank0(f"[bench_moe_comm] WARNING: {warning}")
        _CUPTI_FALLBACK_WARNING_SHOWN = True
    return warning


def _init_cupti_for_workers() -> tuple[Optional[Any], str | None]:
    """Attempt tracing before CUDA context creation; keep MPI ranks on the same path."""
    ctx = None
    error = None
    try:
        ctx = _init_cupti()
        if ctx is None:
            error = "CUPTI initialization returned no collector"
    except (ImportError, OSError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = mpi_allgather(error)
    if any(errors):
        reasons = [f"rank{rank}: {error}" for rank, error in enumerate(errors) if error]
        if ctx is not None:
            cupti = ctx[0]
            for kind in (cupti.ActivityKind.CUDA_EVENT, cupti.ActivityKind.CONCURRENT_KERNEL):
                try:
                    cupti.activity_disable(kind)
                except cupti.cuptiError as exc:
                    reasons.append(f"Local CUPTI cleanup failed: {exc}")
        return None, _warn_kernel_span_unavailable("; ".join(reasons))
    return ctx, None


def _time_dispatch_and_combine(
    backend: Communication,
    *,
    hidden_states: torch.Tensor,
    hidden_states_sf: Optional[torch.Tensor],
    token_selected_slots: torch.Tensor,
    token_final_scales: Optional[torch.Tensor],
    all_rank_num_tokens: List[int],
    hidden_size: int,
    warmup: int,
    iters: int,
    flush_l2: bool = True,
    use_cuda_graph: bool = True,
    cupti_ctx: Optional[Any] = None,
    payload_in_workspace: bool = False,
) -> Tuple[List[float], List[float], Dict[str, Any]]:
    """Measure per-iteration dispatch/combine latency with CUDA events, in microseconds.

    After an eager shape-discovery run, execute warmup and timed iterations either
    in one unrolled CUDA graph replay or eagerly. L2 flushing and simulated MoE
    output initialization are outside each timed phase. Optional CUPTI activity
    records are attributed using the IDs and GPU timestamps of those events.

    Order:
      1. Discover the receive shape and allocate the static combine payload.
      2. Create timing events and obtain their CUPTI IDs when profiling is enabled.
      3. Define warmup and measured iterations; capture them together in graph mode.
      4. Clear setup profiling records, synchronize ranks, and execute the iterations.
      5. Read per-iteration dispatch/combine latency from CUDA events.
      6. Attribute CUPTI kernels to phases using the timing events' GPU timestamps.

    Returns event times and activity statistics containing per-iteration kernel spans.
    """
    device = hidden_states.device
    max_tokens = max(all_rank_num_tokens)

    l2_buffer = None
    if flush_l2:
        l2_size = torch.cuda.get_device_properties(device).L2_cache_size
        l2_flush_size = (l2_size * 2) // 4
        l2_buffer = torch.empty(l2_flush_size, dtype=torch.int32, device=device)

    cupti = cupti_kernels = cupti_events = None
    if cupti_ctx is not None:
        cupti, cupti_kernels, cupti_events = cupti_ctx

    # ---- 1. Discover receive shape and allocate the combine payload ----
    # Release shape-discovery leases before capture claims the warmup windows.
    with discard_nccl_window_tensor_outputs(hidden_states):
        backend.prepare_dispatch(token_selected_slots, all_rank_num_tokens)
        recv_hidden_states, _, _, _ = backend.dispatch(
            hidden_states,
            hidden_states_sf,
            token_selected_slots,
            token_final_scales,
            all_rank_num_tokens,
        )
        if payload_in_workspace:
            # A view of the fixed combine input region, as the MoE scheduler passes it, so combine
            # skips its staging copy. The region's address is fixed, so graph replay stays valid.
            assert isinstance(backend, NVLinkOneSided)
            static_moe_out = backend.get_combine_payload_tensor_in_workspace(
                max_tokens, hidden_size, torch.bfloat16
            )
        else:
            static_moe_out = torch.zeros(
                (recv_hidden_states.shape[0], hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
        backend.combine(static_moe_out, all_rank_max_num_tokens=max_tokens)
    torch.cuda.synchronize()

    # ---- 2. Prepare timing events and CUPTI event IDs ----
    # cudaEventRecordExternal (0x1, CUDA 11.2+) makes events recorded inside a
    # CUDA graph queryable via elapsed_time() after replay. Without this flag,
    # graph-internal events raise cudaErrorInvalidValue on elapsed_time().
    if use_cuda_graph:
        _cudart = ctypes.CDLL("libcudart.so")
        _cudart.cudaEventRecordWithFlags.restype = ctypes.c_int
        _cudart.cudaEventRecordWithFlags.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        _CUDA_EVENT_RECORD_EXTERNAL = 0x1

    def _record_event(event: torch.cuda.Event) -> None:
        if not use_cuda_graph:
            event.record()
            return
        stream = torch.cuda.current_stream()
        ret = _cudart.cudaEventRecordWithFlags(
            event.cuda_event, stream.cuda_stream, _CUDA_EVENT_RECORD_EXTERNAL
        )
        if ret != 0:
            raise RuntimeError(f"cudaEventRecordWithFlags failed with code {ret}")

    d_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    d_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    c_starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    c_ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    # Force lazy CUDA event creation — cuda_event handle is null until first record().
    for evt in d_starts + d_ends + c_starts + c_ends:
        evt.record()
    torch.cuda.synchronize()

    phase_event_ids = []
    if cupti_ctx is not None:
        for i in range(iters):
            phase_event_ids.append(
                (
                    cupti.get_cuda_event_id(d_starts[i].cuda_event),
                    cupti.get_cuda_event_id(d_ends[i].cuda_event),
                    cupti.get_cuda_event_id(c_starts[i].cuda_event),
                    cupti.get_cuda_event_id(c_ends[i].cuda_event),
                )
            )

    # ---- 3. Define iterations and optionally capture the CUDA graph ----
    def _run_iterations() -> None:
        for _ in range(warmup):
            with discard_nccl_window_tensor_outputs(hidden_states):
                if l2_buffer is not None:
                    l2_buffer.zero_()
                backend.prepare_dispatch(
                    token_selected_slots, all_rank_num_tokens
                )  # For most ranks this is no-op except for NVLINK_TWO_SIDED
                backend.dispatch(
                    hidden_states,
                    hidden_states_sf,
                    token_selected_slots,
                    token_final_scales,
                    all_rank_num_tokens,
                )
                static_moe_out.zero_()
                backend.combine(static_moe_out, all_rank_max_num_tokens=max_tokens)
        for i in range(iters):
            with discard_nccl_window_tensor_outputs(hidden_states):
                if l2_buffer is not None:
                    l2_buffer.zero_()
                _record_event(d_starts[i])
                backend.prepare_dispatch(
                    token_selected_slots, all_rank_num_tokens
                )  # For most ranks this is no-op except for NVLINK_TWO_SIDED
                backend.dispatch(
                    hidden_states,
                    hidden_states_sf,
                    token_selected_slots,
                    token_final_scales,
                    all_rank_num_tokens,
                )
                _record_event(d_ends[i])
                static_moe_out.zero_()
                _record_event(c_starts[i])
                backend.combine(static_moe_out, all_rank_max_num_tokens=max_tokens)
                _record_event(c_ends[i])

    big_graph = pool = None
    try:
        if use_cuda_graph:
            # Keep warmup and timed iterations in one replay to avoid a host-side gap.
            big_graph = torch.cuda.CUDAGraph()
            pool = torch.cuda.graph_pool_handle()
            with nccl_window_graph_capture(big_graph, pool):
                _run_iterations()

        # ---- 4. Clear setup records, synchronize, and execute ----
        if cupti_ctx is not None:
            cupti.activity_flush_all(0)
            cupti_kernels.clear()
            cupti_events.clear()
        _sync()
        if use_cuda_graph:
            big_graph.replay()
        else:
            _run_iterations()
        _sync()
        if cupti_ctx is not None:
            cupti.activity_flush_all(0)

        # ---- 5. Read per-iteration CUDA-event timings ----
        dispatch_times_us = [d_starts[i].elapsed_time(d_ends[i]) * 1e3 for i in range(iters)]
        combine_times_us = [c_starts[i].elapsed_time(c_ends[i]) * 1e3 for i in range(iters)]

        # ---- 6. Attribute CUPTI kernels to dispatch/combine phases ----
        detailed_stats = {"dispatch_kernels": [], "combine_kernels": [], "other_kernels": []}
        if cupti_ctx is not None:
            try:
                detailed_stats = _build_kernel_stats_cupti(
                    cupti_kernels, cupti_events, phase_event_ids
                )
            except RuntimeError as exc:
                # Let every MPI rank reach the reporting collectives even if one trace is incomplete.
                detailed_stats["cupti_error"] = str(exc)

        return dispatch_times_us, combine_times_us, detailed_stats
    finally:
        if big_graph is not None:
            torch.cuda.synchronize()
            big_graph.reset()
        if pool is not None:
            release_nccl_window_graph_owner(pool)


def _compute_stats(values: List[float]) -> Dict[str, float]:
    """Compute summary statistics over a list of values."""
    if not values:
        return {"mean": 0.0, "median": 0.0, "stdev": 0.0, "min": 0.0, "max": 0.0}
    s = sorted(values)
    n = len(s)
    mean = sum(s) / n
    variance = sum((x - mean) ** 2 for x in s) / n
    return {
        "mean": mean,
        "median": s[n // 2],
        "stdev": variance**0.5,
        "min": s[0],
        "max": s[-1],
    }


def _gather_per_rank(times_us: Optional[List[float]], iter_stats: bool = False) -> Dict[str, Any]:
    """Allgather per-iteration times from each rank, return per-rank results.

    If iter_stats=True, return full stats (mean/median/stdev/min/max).
    If iter_stats=False, return just the mean.
    """
    all_times = mpi_allgather(times_us)
    return {
        f"rank{i}": None
        if t is None
        else (_compute_stats(t) if iter_stats else (sum(t) / len(t) if t else 0.0))
        for i, t in enumerate(all_times)
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified MoE communication microbenchmark (MPI).")
    parser.add_argument(
        "--ep_size",
        type=int,
        default=None,
        help="Number of MPI worker ranks to spawn via MPIPoolExecutor.",
    )
    parser.add_argument(
        "--backend",
        type=lambda s: str(s).upper(),
        default=None,
        choices=[
            "ALLGATHER",
            "NVLINK_ONE_SIDED",
            "NVLINK_TWO_SIDED",
            "DEEPEP",
            "DEEPEPLOWLATENCY",
            "NCCL_EP",
        ],
        help="Which communication backend to benchmark (default: run all backends).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="deepseek_v3",
        choices=sorted(PROFILES.keys()),
        help=(
            "Named model profile supplying defaults for hidden_size, top_k, and num_experts. "
            "Any of these can be overridden individually via their own flags."
        ),
    )
    parser.add_argument(
        "--hidden_size", type=int, default=None, help="Hidden dimension of the model."
    )
    parser.add_argument(
        "--top_k", type=int, default=None, help="Number of experts each token is routed to."
    )
    parser.add_argument(
        "--num_experts",
        type=int,
        default=None,
        help="Total number of experts of the model across all EP ranks.",
    )
    parser.add_argument(
        "--quant",
        type=lambda s: QuantAlgo[str(s).upper()] if s is not None else None,
        default=None,
        choices=[q.name for q in QuantAlgo],
        help="Quantization recipe of the model.",
    )
    # Sizes to scan (NCCL-tests style, adapted from bytes -> local_batch_size in tokens).
    parser.add_argument(
        "-b",
        "--minbatch",
        type=int,
        default=640,
        help="Minimum local_batch_size (tokens) to start with. Default: 640. For single size, pass -b N (or -e N).",
    )
    parser.add_argument(
        "-e",
        "--maxbatch",
        type=int,
        default=None,
        help="Maximum local_batch_size (tokens) to end at. For single size, pass -e N (or -b N).",
    )
    # Increments can be either fixed or a multiplication factor. Only one should be used.
    parser.add_argument(
        "-i",
        "--stepbatch",
        type=int,
        default=None,
        help="Fixed increment between local_batch_size values (tokens). Default: 128.",
    )
    parser.add_argument(
        "-f",
        "--stepfactor",
        type=float,
        default=None,
        help="Multiplication factor between local_batch_size values. Default: disabled.",
    )
    parser.add_argument("--iters", type=int, default=200, help="Timed iterations.")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations.")
    parser.add_argument(
        "--max_num_tokens_per_rank",
        type=int,
        default=None,
        help="Max tokens per rank for workspace allocation (defaults to max scanned local_batch_size).",
    )
    parser.add_argument(
        "--kernel_breakdown",
        action="store_true",
        help="Also output per-kernel details. CUPTI kernel-span timing is attempted regardless of this flag.",
    )
    parser.add_argument(
        "--iter_stats",
        action="store_true",
        help="Show detailed per-iteration stats (mean/median/stdev/min/max) instead of just mean.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to write JSON report file (default: None, stdout only).",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=1234,
        help="Base random seed for input generation (effective seed is random_seed + rank).",
    )
    parser.add_argument(
        "--perfect_router",
        action="store_true",
        help="Use deterministic balanced router assignments to avoid communication load imbalance.",
    )
    parser.add_argument(
        "--use_low_precision_combine",
        action="store_true",
        default=False,
        help="Enable low-precision (FP8) MoE combine path.",
    )
    parser.add_argument(
        "--no_payload_in_workspace",
        action="store_true",
        default=False,
        help=(
            "Allocate the simulated MoE output outside the workspace, so combine pays its "
            "staging copy. Backends exposing a combine input region write into it by default, "
            "as the MoE scheduler does."
        ),
    )
    parser.add_argument(
        "--no_cuda_graph",
        action="store_true",
        help="Use eager execution with CUDA event timing instead of CUDA graph replay. Kernel breakdown still uses CUPTI.",
    )
    parser.add_argument(
        "--pdl",
        action="store_true",
        default=False,
        help="Enable Programmatic Dependent Launch (sets TRTLLM_ENABLE_PDL=1).",
    )
    parser.add_argument(
        "--sync_protocol",
        choices=["auto", "fence", "sentinel"],
        default="auto",
        help=(
            "NVLINK_ONE_SIDED sync protocol (sets TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL): "
            "auto = sentinel for the steps it can carry where supported, fence = fence only, "
            "sentinel = ask for it (warns when it stays off)."
        ),
    )
    return parser.parse_args()


def _iter_local_batch_sizes(args: argparse.Namespace) -> List[int]:
    if args.stepbatch is not None and args.stepfactor is not None:
        raise ValueError("Only one of -i/--stepbatch or -f/--stepfactor should be used.")

    if args.minbatch is None and args.maxbatch is None:
        raise ValueError("Must specify at least one of -b/--minbatch or -e/--maxbatch.")

    # For single-size mode, allowing -b N or -e N (or both).
    minb = int(args.minbatch) if args.minbatch is not None else int(args.maxbatch)
    if minb <= 0:
        raise ValueError("--minbatch must be > 0")

    maxb = int(args.maxbatch) if args.maxbatch is not None else minb
    if maxb < minb:
        raise ValueError("--maxbatch must be >= --minbatch")

    if args.stepfactor is not None:
        factor = float(args.stepfactor)
        if factor <= 1.0:
            raise ValueError("--stepfactor must be > 1.0")
        out: List[int] = []
        cur = float(minb)
        while True:
            v = int(cur)
            if v > maxb:
                break
            if v > 0 and (not out or out[-1] != v):
                out.append(v)
            cur *= factor
        return out

    step = int(args.stepbatch or 128)
    if step <= 0:
        raise ValueError("--stepbatch must be > 0")
    return list(range(minb, maxb + 1, step))


def _resolve_profile_args(args: argparse.Namespace) -> Tuple[int, int, int, QuantAlgo]:
    """Returns (hidden_size, top_k, num_experts_total, quant_algo)."""
    prof = PROFILES.get(args.profile) if args.profile is not None else None
    if prof is None and (
        args.hidden_size is None
        or args.top_k is None
        or args.num_experts is None
        or args.quant is None
    ):
        raise ValueError(
            "No --profile specified; must provide --hidden_size, --top_k, --num_experts, and --quant."
        )
    hidden_size = int(args.hidden_size or prof.hidden_size)
    top_k = int(args.top_k or prof.top_k)
    num_experts_total = int(args.num_experts or prof.num_experts)
    quant_algo = args.quant or prof.quant_algo
    return hidden_size, top_k, num_experts_total, quant_algo


_WORKER_ENV = {
    "TRTLLM_CAN_USE_DEEP_EP": "1",
    "TRTLLM_ENABLE_PDL": "0",
}


def _run_benchmark_worker_under_current_mpi(
    args: argparse.Namespace, launcher: str = "spawn"
) -> None:
    # Late CUPTI initialization captures kernels but misses CUDA_EVENT records.
    cupti_ctx, cupti_warning = _init_cupti_for_workers()

    # Keep benchmark output clean.
    tllm.logger.set_level("error")

    ep_size = mpi_world_size()
    rank = mpi_rank()
    _ = _set_device_from_local_rank()
    device = torch.device("cuda")
    # Keep random inputs reproducible while ensuring different ranks do not get identical samples.
    seed = int(args.random_seed) + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    hidden_size, top_k, num_experts_total, quant_algo = _resolve_profile_args(args)
    local_batch_sizes = _iter_local_batch_sizes(args)
    act_dtype = torch.bfloat16
    quant_config = (
        QuantConfig(quant_algo=None)
        if quant_algo == QuantAlgo.NO_QUANT
        else QuantConfig(quant_algo=quant_algo)
    )

    max_scanned_tokens = max(local_batch_sizes)
    max_num_tokens_per_rank = int(args.max_num_tokens_per_rank or max_scanned_tokens)
    if max_num_tokens_per_rank < max_scanned_tokens:
        raise ValueError(
            "--max_num_tokens_per_rank must be >= the maximum scanned local_batch_size "
            "(from -b/--minbatch..-e/--maxbatch)."
        )

    mapping = _create_mapping(ep_size)

    if num_experts_total % ep_size != 0:
        raise ValueError(
            f"num_experts ({num_experts_total}) must be divisible by ep_size ({ep_size})"
        )
    experts_per_rank = num_experts_total // ep_size
    num_slots = num_experts_total

    benchmark_metadata = {
        "bench": "bench_moe_comm",
        "launcher": launcher,
        "profile": args.profile,
        "backend": args.backend,
        "ep_size": ep_size,
        "hidden_size": hidden_size,
        "local_batch_size": local_batch_sizes,
        "top_k": top_k,
        "dtype": str(act_dtype),
        "quant_algo": quant_algo.name,
        "perfect_router": bool(args.perfect_router),
        "experts_per_rank": experts_per_rank,
        "num_experts_total": num_experts_total,
        "max_num_tokens_per_rank": max_num_tokens_per_rank,
        "random_seed": int(args.random_seed),
        "device_count": torch.cuda.device_count(),
        "cuda_graph": not args.no_cuda_graph,
        "pdl": bool(args.pdl),
        "sync_protocol": args.sync_protocol,
        "payload_in_workspace": not bool(args.no_payload_in_workspace),
        "cupti_enabled": cupti_ctx is not None,
        "warning": cupti_warning,
    }
    if rank == 0:
        print(json.dumps(benchmark_metadata, indent=2), flush=True)

    backends = (
        [
            "ALLGATHER",
            "NVLINK_ONE_SIDED",
            "NVLINK_TWO_SIDED",
            "DEEPEP",
            "DEEPEPLOWLATENCY",
            "NCCL_EP",
        ]
        if args.backend is None
        else [args.backend]
    )

    all_results: List[Dict[str, Any]] = []

    for backend_name in backends:
        try:
            model_config = _create_model_config(
                mapping=mapping,
                hidden_size=hidden_size,
                act_dtype=act_dtype,
                max_num_tokens_per_rank=max_num_tokens_per_rank,
                quant_config=quant_config,
                use_low_precision_combine=args.use_low_precision_combine,
            )

            backend = CommunicationFactory._create_forced_method(  # pylint: disable=protected-access
                backend_name,
                model_config,
                num_experts_total,
                num_slots,
                top_k,
                experts_per_rank,
                payload_in_workspace=not bool(args.no_payload_in_workspace),
                alltoall_result_do_sum=True,
            )

            if backend is None:
                _maybe_warn_rank0(
                    f"[bench_moe_comm] Skipping {backend_name}: factory returned None."
                )
                continue
        except Exception as e:
            _maybe_warn_rank0(f"[bench_moe_comm] Skipping {backend_name}: {type(e).__name__}: {e}")
            continue

        # Only NVLinkOneSided exposes a combine input region; time the others with the copy.
        payload_in_workspace = not bool(args.no_payload_in_workspace)
        if payload_in_workspace and not hasattr(backend, "get_combine_payload_tensor_in_workspace"):
            _maybe_warn_rank0(
                f"[bench_moe_comm] {backend_name} has no combine input region; "
                "timing it without payload_in_workspace."
            )
            payload_in_workspace = False

        # Post-quant communication: Quantize → Dispatch (mirrors ConfigurableMoE ordering),
        # using Cutlass' quantize_input() (outside the timed comm region).
        moe = None
        if quant_algo != QuantAlgo.NO_QUANT and backend.supports_post_quant_dispatch():
            routing_method = DefaultMoeRoutingMethod(top_k=top_k)
            # Only quantize_input runs here, and every leaf of one format shares it.
            leaves = cutlass_leaves_in_resolution_order(quant_algo)
            if not leaves:
                raise ValueError(
                    f"No Cutlass leaf publishes {quant_algo.name}, so there is no "
                    f"quantize_input to build the post-quant dispatch payload."
                )
            moe = leaves[0](
                routing_method=routing_method,
                num_experts=num_experts_total,
                hidden_size=hidden_size,
                intermediate_size=hidden_size * 4,
                dtype=torch.bfloat16,
                reduce_results=False,
                model_config=model_config,
                init_load_balancer=False,
            )
            # Ensure quantization params (e.g., NVFP4 global scale) live on CUDA.
            moe = moe.to(device)

        for local_num_tokens in local_batch_sizes:
            all_rank_num_tokens = mpi_allgather(int(local_num_tokens))
            if not backend.is_workload_feasible(all_rank_num_tokens, num_chunks=1):
                _maybe_warn_rank0(
                    f"[bench_moe_comm] Skipping {backend_name} @ local_batch_size={local_num_tokens}: workload not feasible."
                )
                continue

            hidden_states, hidden_states_sf, token_selected_slots, token_final_scales = (
                _make_inputs(
                    local_num_tokens,
                    hidden_size,
                    top_k,
                    num_experts_total,
                    experts_per_rank,
                    act_dtype,
                    device,
                    quant_algo,
                    backend,
                    moe,
                    bool(args.perfect_router),
                )
            )

            # Time dispatch and combine
            dispatch_times_us, combine_times_us, detailed_stats = _time_dispatch_and_combine(
                backend,
                hidden_states=hidden_states,
                hidden_states_sf=hidden_states_sf,
                token_selected_slots=token_selected_slots,
                token_final_scales=token_final_scales,
                all_rank_num_tokens=all_rank_num_tokens,
                hidden_size=hidden_size,
                warmup=int(args.warmup),
                iters=int(args.iters),
                flush_l2=True,
                use_cuda_graph=not args.no_cuda_graph,
                cupti_ctx=cupti_ctx,
                payload_in_workspace=payload_in_workspace,
            )

            iter_stats = bool(args.iter_stats)
            cupti_errors = mpi_allgather(detailed_stats.get("cupti_error"))
            if any(cupti_errors):
                warning = _warn_kernel_span_unavailable(
                    f"{backend_name} @ local_batch_size={local_num_tokens}: "
                    + "; ".join(
                        f"rank{rank}: {error}" for rank, error in enumerate(cupti_errors) if error
                    )
                )
                previous_warning = benchmark_metadata["warning"]
                benchmark_metadata["warning"] = (
                    f"{previous_warning}\n{warning}" if previous_warning else warning
                )
            elif cupti_ctx is not None:
                # Use the same timing source on every rank for this measurement.
                dispatch_times_us = detailed_stats["dispatch_us_kernel_span"]
                combine_times_us = detailed_stats["combine_us_kernel_span"]

            # Prepare output
            uses_sentinel = getattr(backend, "use_sentinel_for_dispatch", None)
            output = {
                "backend": backend_name,
                "payload_in_workspace": payload_in_workspace,
                "local_batch_size": int(local_num_tokens),
                "sentinel": bool(
                    uses_sentinel
                    and uses_sentinel(
                        max(all_rank_num_tokens),
                        hidden_states,
                        hidden_states_sf,
                        token_final_scales,
                        None,
                    )
                ),
                "dispatch_us": _gather_per_rank(dispatch_times_us, iter_stats=iter_stats),
                "combine_us": _gather_per_rank(combine_times_us, iter_stats=iter_stats),
            }

            # Add kernel breakdown if requested and available
            if args.kernel_breakdown and detailed_stats is not None:
                categories = ("dispatch_kernels", "combine_kernels", "other_kernels")

                # Collect once per rank to avoid desynchronizing MPI collectives when
                # kernel lists differ across ranks.
                local_kernel_payload: Dict[str, Dict[str, List[float]]] = {}
                for category in categories:
                    local_kernel_payload[category] = {
                        kernel["name"]: kernel.get("_times", [])
                        for kernel in detailed_stats.get(category, [])
                    }
                all_kernel_payload = mpi_allgather(local_kernel_payload)

                for category in categories:
                    # Preserve deterministic order by first appearance across ranks.
                    seen = set()
                    kernel_names: List[str] = []
                    for rank_payload in all_kernel_payload:
                        for name in rank_payload.get(category, {}):
                            if name not in seen:
                                seen.add(name)
                                kernel_names.append(name)

                    merged_kernels: List[Dict[str, Any]] = []
                    for name in kernel_names:
                        per_rank_times: List[List[float]] = []
                        for rank_payload in all_kernel_payload:
                            times = rank_payload.get(category, {}).get(name, [])
                            per_rank_times.append(times if isinstance(times, list) else [])

                        if iter_stats:
                            per_rank = {
                                f"rank{i}": _compute_stats(times)
                                for i, times in enumerate(per_rank_times)
                            }
                        else:
                            per_rank = {
                                f"rank{i}": (sum(times) / len(times) if times else 0.0)
                                for i, times in enumerate(per_rank_times)
                            }

                        merged_kernels.append(
                            {
                                "name": name,
                                "count": max((len(times) for times in per_rank_times), default=0),
                                "per_rank": per_rank,
                            }
                        )

                    output[category] = merged_kernels

            if rank == 0:
                print(json.dumps(output, indent=2), flush=True)
                all_results.append(output)

    # Write JSON report if requested
    if rank == 0 and args.output_file and all_results:
        output_dir = os.path.dirname(args.output_file)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        report = {
            "benchmark_metadata": benchmark_metadata,
            "results": all_results,
        }
        with open(args.output_file, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Report written to {args.output_file}", flush=True)

    return


def _spawn_worker_main(args_blob: bytes) -> List[Dict[str, Any]]:
    """Worker entrypoint for MPIPoolExecutor.

    Note: MPIPoolExecutor typically serializes callables by name; for scripts executed
    as __main__, we set MPI's pickler to cloudpickle in the parent so this function is
    available to workers (same pattern as our unit tests).
    """
    args = pickle.loads(args_blob)
    # In spawned workers, we are already inside an MPI world of size == ep_size.
    try:
        _run_benchmark_worker_under_current_mpi(args, launcher="spawn")
    except Exception as e:
        # Make worker-side stack trace visible at the parent.
        rank = mpi_rank()
        size = mpi_world_size()
        msg = (
            "[bench_moe_comm worker] uncaught exception:\n"
            f"rank={rank}/{size} local_rank={local_mpi_rank()} pid={os.getpid()}\n"
            "Worker traceback:\n"
            f"{traceback.format_exc()}"
        )
        try:
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()
        except Exception:
            pass
        raise RuntimeError(msg) from e
    return []


def main() -> None:
    args = parse_args()

    # Make functions/classes in this script pickleable to spawned workers.
    # (Same pattern used in our MPI unit tests, but adapted for a script entrypoint.)
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(  # type: ignore[attr-defined]
        cloudpickle.dumps,
        cloudpickle.loads,
        pickle.HIGHEST_PROTOCOL,
    )

    ep_size = int(args.ep_size or 8)
    if ep_size <= 0:
        raise ValueError("--ep_size must be > 0")

    _worker_env = dict(_WORKER_ENV)
    _worker_env["TRTLLM_ENABLE_PDL"] = "1" if args.pdl else "0"
    _worker_env["TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL"] = args.sync_protocol

    world_size = mpi_world_size()
    if world_size > 1:
        if args.ep_size is not None and ep_size != world_size:
            raise ValueError(
                f"--ep_size ({ep_size}) must match external MPI world size ({world_size}) "
                "when running under mpirun."
            )
        # In external MPI mode, workers are already launched, so MPIPoolExecutor(env=...)
        # is not used. Apply worker env directly for parity with spawn mode.
        os.environ.update(_worker_env)
        # Reuse externally launched MPI processes (supports multi-node SPMD).
        _run_benchmark_worker_under_current_mpi(args, launcher="external_mpi")
        return

    if mpi_rank() == 0:
        print(
            json.dumps(
                {
                    "bench": "bench_moe_comm",
                    "launcher": "spawn",
                    "ep_size": ep_size,
                    "profile": args.profile,
                    "backend": args.backend,
                },
                indent=2,
            ),
            flush=True,
        )

    args_blob = cloudpickle.dumps(args)
    executor = MPIPoolExecutor(max_workers=ep_size, env=_worker_env)
    try:
        # Map the same args to all workers; each worker uses its own mpi_rank() and participates
        # in collectives within its spawned MPI world.
        _ = list(executor.map(_spawn_worker_main, [args_blob] * ep_size))
    finally:
        # In some environments shutdown(wait=True) can hang even when all workers are idle.
        # We already consumed all map() results, so use non-blocking shutdown.
        executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
