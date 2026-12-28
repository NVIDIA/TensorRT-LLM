# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mode-coordinated, refcounted CUDA-graph-off compiler controls with rollback for MiniMax-H3 SM100/U8 target."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Iterator

import torch

INDUCTOR_OPTIONS: dict[str, bool] = {
    "triton.cudagraphs": False,
    "triton.cudagraph_trees": False,
    "autotune_cudagraph_benchmarking": False,
    "max_autotune": False,
    "max_autotune_gemm": False,
    "max_autotune_pointwise": False,
    "distributed_max_autotune_gemm": False,
    "pipeline_max_autotune_gemm": False,
    "incremental_autotune": False,
    "coordinate_descent_tuning": False,
}

_STATE_LOCK = threading.Lock()
_MODE_COND = threading.Condition(_STATE_LOCK)
_SAVED_INDUCTOR_STATE: dict[str, Any] | None = None
_SAVED_TUNABLE_ENABLED: bool | None = None
_ACTIVE_LEASES: set[int] = set()
_LEASE_OWNERS: dict[int, int] = {}
_DEFAULT_SCOPE_THREADS: dict[int, int] = {}
_NEXT_LEASE_ID: int = 1


def _get_inductor_attr(config_obj: Any, dotted_key: str) -> Any:
    target = config_obj
    for part in dotted_key.split("."):
        target = getattr(target, part)
    return target


def _set_inductor_attr(config_obj: Any, dotted_key: str, value: Any) -> None:
    target = config_obj
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        target = getattr(target, part)
    setattr(target, parts[-1], value)


def _restore_unlocked() -> None:
    global _SAVED_INDUCTOR_STATE, _SAVED_TUNABLE_ENABLED
    if _SAVED_INDUCTOR_STATE is not None:
        from torch._inductor import config

        for key, value in _SAVED_INDUCTOR_STATE.items():
            _set_inductor_attr(config, key, value)
        _SAVED_INDUCTOR_STATE = None
    if _SAVED_TUNABLE_ENABLED is not None:
        torch.cuda.tunable.tuning_enable(_SAVED_TUNABLE_ENABLED)
        _SAVED_TUNABLE_ENABLED = None


def _apply_unlocked() -> dict[str, Any]:
    global _SAVED_INDUCTOR_STATE, _SAVED_TUNABLE_ENABLED
    from torch._inductor import config

    from tensorrt_llm._torch.autotuner import AutoTuner

    available = config.get_config_copy()
    required = {*INDUCTOR_OPTIONS, "cudagraph_policy"}
    missing = required - available.keys()
    if missing:
        raise RuntimeError(f"Graph-off compiler controls unavailable: {sorted(missing)}")

    created_snapshot = False
    if _SAVED_INDUCTOR_STATE is None:
        _SAVED_INDUCTOR_STATE = {
            **{key: _get_inductor_attr(config, key) for key in INDUCTOR_OPTIONS},
            "cudagraph_policy": getattr(config, "cudagraph_policy"),
        }
        created_snapshot = True
    if _SAVED_TUNABLE_ENABLED is None:
        is_enabled_fn = getattr(torch.cuda.tunable, "tuning_is_enabled", None)
        _SAVED_TUNABLE_ENABLED = bool(is_enabled_fn()) if callable(is_enabled_fn) else None

    try:
        for key, value in INDUCTOR_OPTIONS.items():
            _set_inductor_attr(config, key, value)
        config.cudagraph_policy = None
        torch.cuda.tunable.tuning_enable(False)
        if AutoTuner.get().is_tuning_mode:
            raise RuntimeError("Graph-off target cannot run inside TRT-LLM autotune profiling")
        actual = config.get_config_copy()
        if not all(actual[key] == value for key, value in INDUCTOR_OPTIONS.items()):
            raise RuntimeError("Failed to verify Inductor graph-off compiler options")
        if actual["cudagraph_policy"] is not None:
            raise RuntimeError("Failed to clear Inductor cudagraph_policy")
    except Exception:
        if created_snapshot and not _ACTIVE_LEASES:
            _restore_unlocked()
        raise
    return {
        **{key: actual[key] for key in INDUCTOR_OPTIONS},
        "cudagraph_policy": None,
        "trtllm_tuning_mode": False,
    }


def _other_default_threads_active(tid: int) -> bool:
    return any(other != tid and cnt > 0 for other, cnt in _DEFAULT_SCOPE_THREADS.items())


def _other_graph_off_threads_active(tid: int) -> bool:
    return any(owner != tid for owner in _LEASE_OWNERS.values())


def acquire_graph_off_lease() -> int:
    """Acquire a refcounted graph-off compiler lease; waits for concurrent default-pipeline scopes on other threads."""
    global _NEXT_LEASE_ID
    tid = threading.get_ident()
    with _MODE_COND:
        while _other_default_threads_active(tid):
            _MODE_COND.wait()
        _apply_unlocked()
        lease_id = _NEXT_LEASE_ID
        _NEXT_LEASE_ID += 1
        _ACTIVE_LEASES.add(lease_id)
        _LEASE_OWNERS[lease_id] = tid
        return lease_id


def release_graph_off_lease(lease_id: int | None) -> None:
    """Release one lease; restores prior Inductor/tunable settings and wakes waiting default scopes when final lease
    exits.
    """
    if lease_id is None:
        return
    with _MODE_COND:
        if lease_id not in _ACTIVE_LEASES:
            return
        _ACTIVE_LEASES.remove(lease_id)
        owner_tid = _LEASE_OWNERS.pop(lease_id, None)
        if not _ACTIVE_LEASES:
            _restore_unlocked()
            _MODE_COND.notify_all()
        elif owner_tid is not None and owner_tid not in _LEASE_OWNERS.values():
            _MODE_COND.notify_all()


def active_graph_off_lease_count() -> int:
    """Return the number of live refcounted graph-off compiler leases."""
    with _MODE_COND:
        return len(_ACTIVE_LEASES)


@contextmanager
def graph_off_execution_context() -> Iterator[int]:
    """Scope graph-off Inductor/tunable controls strictly to target execution with cross-thread coordination."""
    lease = acquire_graph_off_lease()
    try:
        yield lease
    finally:
        release_graph_off_lease(lease)


@contextmanager
def default_compiler_execution_context() -> Iterator[None]:
    """Coordinate default-pipeline execution so concurrent target threads never mutate globals underneath it."""
    tid = threading.get_ident()
    with _MODE_COND:
        while _other_graph_off_threads_active(tid):
            _MODE_COND.wait()
        _DEFAULT_SCOPE_THREADS[tid] = _DEFAULT_SCOPE_THREADS.get(tid, 0) + 1
    try:
        yield
    finally:
        with _MODE_COND:
            rem = _DEFAULT_SCOPE_THREADS.get(tid, 1) - 1
            if rem <= 0:
                _DEFAULT_SCOPE_THREADS.pop(tid, None)
                _MODE_COND.notify_all()
            else:
                _DEFAULT_SCOPE_THREADS[tid] = rem


def configure_graph_off() -> dict[str, Any]:
    """Apply real compiler controls before creating any lazy compiled modules, snapshotting prior state."""
    with _MODE_COND:
        return _apply_unlocked()


def restore_graph_off_defaults() -> None:
    """Restore snapshotted Inductor/tunable settings when no active pipeline leases remain."""
    with _MODE_COND:
        if not _ACTIVE_LEASES:
            _restore_unlocked()
            _MODE_COND.notify_all()


def compile_graph_off(module, *, fullgraph: bool = False):
    """Keep existing dynamic=None/explicit shape-anchor semantics without CUDA graphs."""
    with graph_off_execution_context():
        return torch.compile(
            module,
            dynamic=None,
            fullgraph=fullgraph,
            options=dict(INDUCTOR_OPTIONS),
        )
