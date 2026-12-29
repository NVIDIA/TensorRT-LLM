# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-owned runtime state for the SM100 BF16 4-GPU (u4) MiniMax-H3 target."""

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


class U4RuntimeState:
    """Mutable GPU pools, workspaces, calibration state, and caches owned by one u4 pipeline."""

    def __init__(self) -> None:
        self.flashinfer_state = FlashInferCuteState()

        # Ulysses P2P scatter & overlap runtime state
        self.groups: dict[str, dist.ProcessGroup] = {}
        self.workspaces: dict[str, Any] = {}
        self.runtime_token_shards: dict[str, Any] = {}
        self.runtime_valid_seq_len: dict[str, int] = {}
        self.pending_split_qkv_slots: dict[tuple[str, int], Any] = {}
        self.runtime_fmha_plans: dict[str, dict[int, Any]] = {}
        self.timing_active: bool = False
        self.timing_recorders: dict[str, Any] = {}
        self.window_timing_recorders: dict[str, Any] = {}
        self.pending_overlap: dict[str, tuple[Any, ...]] = {}
        self.ce_scatter_cache: dict[tuple[int, int, int], Any] = {}
        self.splitkv_scratch_cache: dict[
            int, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self.qkv_p2p_verified_compile_keys: set[tuple[str, tuple[Any, ...]]] = set()

        # Ulysses QKV token shard registry
        self.active_token_shards: dict[str, Any] = {}
        self.token_shard_cache: dict[tuple[Any, ...], Any] = {}
        self.ineligible_token_balance_groups: dict[str, str] = {}

        # Sequence sharder calibration & closed-loop state
        self.calibrated_phase_a_ms_cache: dict[Any, Any] = {}
        self.planned_token_rows_cache: dict[Any, Any] = {}
        self.closed_loop_phase_a_ms: dict[str, Any] = {}
        self.closed_loop_phase_a_safe_mode: dict[str, bool] = {}
        self.last_resolved_token_rows: dict[str, tuple[int, ...]] = {}
        self.enabled_hetero_token_groups: set[str] = set()

        # DiT attention per-layer norm certification & warmup retry state
        self.certified_ones_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.dit_attn_workspace_cache: Any = None
        self.dit_attn_split_cert_workspace_cache: Any = None
        self.layer_norm_prod_bounds: dict[int, float] = {}
        self.layer_naive_norm_prod_bounds: dict[int, float] = {}
        self.layer_rope_norm_prod_bounds: dict[int, float] = {}
        self.layer_head_norm_prod_bounds: dict[int, tuple[float, ...]] = {}
        self.layer_cert_audit: dict[int, dict[str, Any]] = {}
        self.layer_force_flashinfer: set[int] = set()
        self.layer_online_softmax: set[int] = set()
        self.layer_force_fi_heads: dict[int, frozenset[int]] = {}
        self.warmup_retry_buf: dict[int, torch.Tensor] = {}
        self.warmup_head_retry_buf: dict[int, torch.Tensor] = {}
        self.warmup_num_heads: dict[int, int] = {}
        self.runtime_retry_counters: dict[int, Any] = {}
        self.runtime_retry_log_seq: dict[int, int] = {}

        # Linear & VAE cuBLASLt handles, workspaces, pinned modules, and caches
        self.registered_to_out_rows: set[int] = set()
        self.registered_gemm_shapes: dict[tuple[int, int, int], str] = {}
        self.prev_tunable_state: TunableSnapshot | None = None
        self.cublaslt_handles: dict[int, ctypes.c_void_p] = {}
        self.cublaslt_workspaces: dict[int, torch.Tensor] = {}
        self.heuristic_tactic_cache: dict[Any, Any] = {}
        self.registered_vae_tunable_shapes: dict[tuple[str, int, int, int], str] = {}
        self.pinned_modules: weakref.WeakValueDictionary[int, Any] = weakref.WeakValueDictionary()
        self.tracked_pinned_linears: weakref.WeakSet[Any] = weakref.WeakSet()
        self.next_pinned_module_id: int = 1
        self.dummy_bias_by_dev: dict[int, torch.Tensor] = {}
        self.latents_norm_cache: dict[
            int, dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]]
        ] = {}
        self.audio_graph_states: dict[int, Any] = {}
        self.audio_compiled_vaes: set[int] = set()

    def cleanup(self, *, preserve_topology: bool = False) -> None:
        """Synchronize streams, barrier SymmMem groups, destroy cuBLASLt handles, and free GPU state."""
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            dev_indices: set[int] = set(self.cublaslt_handles.keys()) | set(
                self.cublaslt_workspaces.keys()
            )
            for ws in list(self.workspaces.values()):
                dev = getattr(ws, "device", None)
                if dev is not None and getattr(dev, "type", None) == "cuda":
                    dev_indices.add(
                        dev.index if dev.index is not None else torch.cuda.current_device()
                    )
                ce_stream = getattr(ws, "ce_stream", None)
                if ce_stream is not None:
                    ce_stream.synchronize()
            for ce in list(self.ce_scatter_cache.values()):
                if hasattr(ce, "synchronize"):
                    ce.synchronize()
            for st in list(self.audio_graph_states.values()):
                stream = getattr(st, "stream", None)
                if stream is not None:
                    stream.synchronize()
            for dev_idx in dev_indices:
                torch.cuda.current_stream(dev_idx).synchronize()

        if dist.is_available() and dist.is_initialized():
            seen_groups: set[int] = set()
            for grp_name, ws in list(self.workspaces.items()):
                grp = self.groups.get(grp_name)
                if grp is not None and id(grp) not in seen_groups:
                    seen_groups.add(id(grp))
                    with contextlib.suppress(RuntimeError, ValueError):
                        dist.barrier(group=grp)

        for mod in list(self.tracked_pinned_linears):
            with contextlib.suppress(RuntimeError, OSError, AttributeError):
                mod.clear_plans()

        if self.cublaslt_handles:
            from .ops.vae_linear import _load_cublaslt

            lib = _load_cublaslt()
            if lib is not None and hasattr(lib, "cublasLtDestroy"):
                for hdl in list(self.cublaslt_handles.values()):
                    if hdl and getattr(hdl, "value", None):
                        with contextlib.suppress(RuntimeError, OSError, ctypes.ArgumentError):
                            lib.cublasLtDestroy(hdl)

        for st in list(self.audio_graph_states.values()):
            if hasattr(st, "cache"):
                st.cache.clear()
            if hasattr(st, "pool"):
                st.pool = None

        if self.prev_tunable_state is not None:
            restore_tunable_state(self.prev_tunable_state)
            self.prev_tunable_state = None
        self.flashinfer_state.cleanup()
        if not preserve_topology:
            self.groups.clear()
        self.workspaces.clear()
        self.runtime_token_shards.clear()
        self.runtime_valid_seq_len.clear()
        self.pending_split_qkv_slots.clear()
        self.runtime_fmha_plans.clear()
        self.timing_active = False
        self.timing_recorders.clear()
        self.window_timing_recorders.clear()
        self.pending_overlap.clear()
        self.ce_scatter_cache.clear()
        self.splitkv_scratch_cache.clear()
        self.qkv_p2p_verified_compile_keys.clear()
        self.active_token_shards.clear()
        self.token_shard_cache.clear()
        self.ineligible_token_balance_groups.clear()
        self.calibrated_phase_a_ms_cache.clear()
        self.planned_token_rows_cache.clear()
        self.closed_loop_phase_a_ms.clear()
        self.closed_loop_phase_a_safe_mode.clear()
        self.last_resolved_token_rows.clear()
        self.enabled_hetero_token_groups.clear()
        self.certified_ones_cache.clear()
        if self.dit_attn_workspace_cache is not None:
            self.dit_attn_workspace_cache.workspaces.clear()
            self.dit_attn_workspace_cache.last_flags = None
            self.dit_attn_workspace_cache.last_certified = None
            self.dit_attn_workspace_cache = None
        if self.dit_attn_split_cert_workspace_cache is not None:
            self.dit_attn_split_cert_workspace_cache.workspaces.clear()
            self.dit_attn_split_cert_workspace_cache.last_flags0 = None
            self.dit_attn_split_cert_workspace_cache.last_flags1 = None
            self.dit_attn_split_cert_workspace_cache.last_certified0 = None
            self.dit_attn_split_cert_workspace_cache.last_certified1 = None
            self.dit_attn_split_cert_workspace_cache = None
        if not preserve_topology:
            self.layer_norm_prod_bounds.clear()
            self.layer_naive_norm_prod_bounds.clear()
            self.layer_rope_norm_prod_bounds.clear()
            self.layer_head_norm_prod_bounds.clear()
            self.layer_cert_audit.clear()
            self.layer_force_flashinfer.clear()
            self.layer_online_softmax.clear()
            self.layer_force_fi_heads.clear()
        self.warmup_retry_buf.clear()
        self.warmup_head_retry_buf.clear()
        self.warmup_num_heads.clear()
        self.runtime_retry_counters.clear()
        self.runtime_retry_log_seq.clear()
        self.registered_to_out_rows.clear()
        self.registered_gemm_shapes.clear()
        self.cublaslt_handles.clear()
        self.cublaslt_workspaces.clear()
        self.heuristic_tactic_cache.clear()
        self.registered_vae_tunable_shapes.clear()
        self.pinned_modules.clear()
        self.tracked_pinned_linears.clear()
        self.dummy_bias_by_dev.clear()
        self.latents_norm_cache.clear()
        self.audio_graph_states.clear()
        self.audio_compiled_vaes.clear()


_ACTIVE_U4_STATE: ContextVar[U4RuntimeState | None] = ContextVar(
    "_h3_active_u4_runtime_state", default=None
)


def get_u4_runtime_state() -> U4RuntimeState | None:
    """Return the active ``U4RuntimeState`` for the current execution context, or None."""
    return _ACTIVE_U4_STATE.get()


def ensure_u4_runtime_state() -> U4RuntimeState:
    """Return the active ``U4RuntimeState``, or an ephemeral GC-cleaned instance when outside a pipeline context."""
    state = _ACTIVE_U4_STATE.get()
    if state is None:
        state = U4RuntimeState()
        weakref.finalize(state, state.cleanup)
    return state


@contextmanager
def u4_runtime_state_context(state: U4RuntimeState) -> Iterator[U4RuntimeState]:
    """Scope ``state`` and its ``FlashInferCuteState`` to the current execution context."""
    from ..kernels.sdpa_flashinfer_cute import flashinfer_cute_state_context

    token = _ACTIVE_U4_STATE.set(state)
    try:
        with flashinfer_cute_state_context(state.flashinfer_state):
            yield state
    finally:
        _ACTIVE_U4_STATE.reset(token)
