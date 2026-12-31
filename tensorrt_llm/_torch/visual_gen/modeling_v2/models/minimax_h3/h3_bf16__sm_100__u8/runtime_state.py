# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-owned runtime state for the SM100 BF16 8-GPU (u8) MiniMax-H3 target."""

from __future__ import annotations

import contextlib
import ctypes
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch
import torch.distributed as dist

from ..kernels.sdpa_flashinfer_cute import FlashInferCuteState
from ..ops.linear_tactics import TunableSnapshot, restore_tunable_state


class U8RuntimeState:
    """Mutable GPU pools, workspaces, calibration state, and caches owned by one u8 pipeline."""

    def __init__(self) -> None:
        self.flashinfer_state = FlashInferCuteState()

        # Ulysses P2P scatter & CE scatter runtime state
        self.groups: dict[str, dist.ProcessGroup] = {}
        self.workspaces: dict[str, Any] = {}
        self.active_shard_rows: dict[str, Any] = {}
        self.hot_timing_recorder: Any = None
        self.ce_states: dict[Any, Any] = {}
        self.r4_ws_preflight_cache: dict[Any, Any] = {}
        self.weight_ptr_to_block_idx: dict[int, dict[int, int]] = {}
        self.head_route_dev_cache: dict[Any, torch.Tensor] = {}

        # DiT attention & tail P2P Triton runtime state
        self.warmup_pass2_block_hits: dict[Any, Any] = {}
        self.warmup_pass2_active_blocks: dict[Any, Any] = {}
        self.tail_workspaces: dict[Any, Any] = {}
        self.tail_prewarmed_devices: set[Any] = set()

        # FMHA delegation runtime state
        self.calibrated_fmha_times: dict[Any, Any] = {}
        self.warmup_calibrated_fmha_groups: set[Any] = set()
        self.hot_fmha_recorder: Any = None
        self.fmha_last_exec_ctx: dict[Any, Any] = {}
        self.fmha_plan_cache: dict[Any, Any] = {}
        self.fmha_cta_alloc_cache: dict[Any, Any] = {}
        self.fmha_active_plans: dict[Any, Any] = {}
        self.fmha_group_agreed_sm_count: dict[Any, int] = {}
        self.fmha_deleg_pinned_rings: dict[Any, Any] = {}

        # Sequence sharder runtime state
        self.calibrated_rates: dict[Any, Any] = {}
        self.warmup_calibrated_groups: set[Any] = set()
        self.hot_calibrated_groups: set[Any] = set()
        self.closed_loop_locked_groups: set[Any] = set()
        self.closed_loop_iters_done: dict[Any, int] = {}
        self.closed_loop_fmha_locked_groups: set[Any] = set()
        self.closed_loop_fmha_iters_done: dict[Any, int] = {}
        self.logged_partitions: set[Any] = set()
        self.shard_row_cache: dict[Any, Any] = {}
        self.pinned_cublaslt_min_m_cache: dict[Any, Any] = {}
        self.prewarmed_swiglu_banded_devices: set[Any] = set()
        self.prewarmed_asym_gemm_shapes: set[Any] = set()

        # cuBLASLt & linear runtime state
        self.cublaslt_handles: dict[int, ctypes.c_void_p] = {}
        self.cublaslt_workspaces: dict[tuple[int, int], torch.Tensor] = {}
        self.cublaslt_plan_cache: dict[Any, Any] = {}
        self.registered_to_out_rows: set[int] = set()
        self.prev_tunable_state: TunableSnapshot | None = None

        # Transformer & VAE runtime caches
        self.valid_seq_anchors: dict[tuple[torch.device, int, bool], torch.Tensor] = {}
        self.audio_direct_warm_keys: set[tuple[Any, ...]] = set()
        self.latents_norm_cache: dict[
            int, dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]]
        ] = {}
        self.vae_proj_dummy_bufs: dict[int, tuple[torch.Tensor, ...]] = {}
        self.dit_attn_cache: Any = None

    def cleanup(self, *, preserve_topology: bool = False) -> None:
        """Synchronize streams, barrier SymmMem groups, destroy cuBLASLt handles, and free GPU state."""
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            dev_indices: set[int] = set(self.cublaslt_handles.keys()) | {
                int(k[0]) if isinstance(k, tuple) else int(k)
                for k in self.cublaslt_workspaces.keys()
            }
            for ws in list(self.workspaces.values()):
                dev = getattr(ws, "device", None)
                if dev is not None and getattr(dev, "type", None) == "cuda":
                    dev_indices.add(
                        dev.index if dev.index is not None else torch.cuda.current_device()
                    )
                ce_stream = getattr(ws, "ce_stream", None)
                if ce_stream is not None:
                    ce_stream.synchronize()
            for ce in list(self.ce_states.values()):
                if hasattr(ce, "synchronize"):
                    with contextlib.suppress(RuntimeError, OSError):
                        ce.synchronize()
                for s_attr in ("ce_stream", "stream", "aux_stream"):
                    st_obj = getattr(ce, s_attr, None)
                    if st_obj is not None and hasattr(st_obj, "synchronize"):
                        with contextlib.suppress(RuntimeError, OSError):
                            st_obj.synchronize()
            for dev_idx in dev_indices:
                torch.cuda.current_stream(dev_idx).synchronize()

        if dist.is_available() and dist.is_initialized():
            seen_groups: set[int] = set()
            for grp_name in list(self.workspaces.keys()):
                grp = self.groups.get(grp_name)
                if grp is not None and id(grp) not in seen_groups:
                    seen_groups.add(id(grp))
                    with contextlib.suppress(RuntimeError, ValueError):
                        dist.barrier(group=grp)

        if self.cublaslt_plan_cache or self.cublaslt_handles:
            from .kernels.cublaslt_pinned_bf16 import cleanup_cublaslt_runtime_state

            cleanup_cublaslt_runtime_state(self)

        if self.dit_attn_cache is not None:
            self.dit_attn_cache.cleanup()
            self.dit_attn_cache = None
        if self.prev_tunable_state is not None:
            restore_tunable_state(self.prev_tunable_state)
            self.prev_tunable_state = None
        self.flashinfer_state.cleanup()
        if not preserve_topology:
            self.groups.clear()
        self.workspaces.clear()
        self.active_shard_rows.clear()
        self.hot_timing_recorder = None
        self.ce_states.clear()
        self.r4_ws_preflight_cache.clear()
        self.weight_ptr_to_block_idx.clear()
        self.head_route_dev_cache.clear()
        self.warmup_pass2_block_hits.clear()
        self.warmup_pass2_active_blocks.clear()
        self.tail_workspaces.clear()
        self.tail_prewarmed_devices.clear()
        self.calibrated_fmha_times.clear()
        self.warmup_calibrated_fmha_groups.clear()
        self.hot_fmha_recorder = None
        self.fmha_last_exec_ctx.clear()
        self.fmha_plan_cache.clear()
        self.fmha_cta_alloc_cache.clear()
        self.fmha_active_plans.clear()
        self.fmha_group_agreed_sm_count.clear()
        self.fmha_deleg_pinned_rings.clear()
        self.calibrated_rates.clear()
        self.warmup_calibrated_groups.clear()
        self.hot_calibrated_groups.clear()
        self.closed_loop_locked_groups.clear()
        self.closed_loop_iters_done.clear()
        self.closed_loop_fmha_locked_groups.clear()
        self.closed_loop_fmha_iters_done.clear()
        self.logged_partitions.clear()
        self.shard_row_cache.clear()
        self.pinned_cublaslt_min_m_cache.clear()
        self.prewarmed_swiglu_banded_devices.clear()
        self.prewarmed_asym_gemm_shapes.clear()
        self.cublaslt_handles.clear()
        self.cublaslt_workspaces.clear()
        self.cublaslt_plan_cache.clear()
        self.registered_to_out_rows.clear()
        self.valid_seq_anchors.clear()
        self.audio_direct_warm_keys.clear()
        self.latents_norm_cache.clear()
        self.vae_proj_dummy_bufs.clear()


_ACTIVE_U8_STATE: ContextVar[U8RuntimeState | None] = ContextVar(
    "_h3_active_u8_runtime_state", default=None
)


def get_u8_runtime_state() -> U8RuntimeState | None:
    """Return the active ``U8RuntimeState`` for the current execution context, or None."""
    return _ACTIVE_U8_STATE.get()


def _finalize_u8_resources(
    flashinfer_state: FlashInferCuteState,
    workspaces: dict[str, Any],
    cublaslt_plan_cache: dict[Any, Any],
    cublaslt_handles: dict[int, Any],
    cublaslt_workspaces: dict[tuple[int, int], torch.Tensor],
) -> None:
    for plan in list(cublaslt_plan_cache.values()):
        with contextlib.suppress(RuntimeError, OSError, AttributeError):
            plan.destroy()
    cublaslt_plan_cache.clear()
    if cublaslt_handles:
        from .kernels.cublaslt_pinned_bf16 import get_cublaslt_lib

        lib = get_cublaslt_lib()
        if lib is not None and hasattr(lib.cdll, "cublasLtDestroy"):
            for hdl in list(cublaslt_handles.values()):
                if hdl and getattr(hdl, "value", None):
                    with contextlib.suppress(RuntimeError, OSError):
                        lib.cdll.cublasLtDestroy(hdl)
        cublaslt_handles.clear()
    flashinfer_state.cleanup()
    workspaces.clear()
    cublaslt_workspaces.clear()


def ensure_u8_runtime_state() -> U8RuntimeState:
    """Return the active ``U8RuntimeState``, or an ephemeral GC-cleaned instance when outside a pipeline context."""
    state = _ACTIVE_U8_STATE.get()
    if state is None:
        state = U8RuntimeState()
        weakref.finalize(
            state,
            _finalize_u8_resources,
            state.flashinfer_state,
            state.workspaces,
            state.cublaslt_plan_cache,
            state.cublaslt_handles,
            state.cublaslt_workspaces,
        )
    return state


@contextmanager
def u8_runtime_state_context(state: U8RuntimeState) -> Iterator[U8RuntimeState]:
    """Scope ``state`` and its ``FlashInferCuteState`` to the current execution context."""
    from ..kernels.sdpa_flashinfer_cute import flashinfer_cute_state_context

    token = _ACTIVE_U8_STATE.set(state)
    try:
        with flashinfer_cute_state_context(state.flashinfer_state):
            yield state
    finally:
        _ACTIVE_U8_STATE.reset(token)
