# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The manager side of the cache levels: the transition matrix of a built manager and its native cells, the
start-up record, and ``LevelHooks``: what the manager tells the level methods bound to it."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional

from tensorrt_llm._torch.pyexecutor.kv_cache.levels.matrix import (
    TransitionMatrix,
    native_matrix,
    non_default_cells,
)
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


# ---- the matrix of a manager ----


def manager_matrix(manager: "KVCacheManagerV2") -> TransitionMatrix:
    """The transition matrix of a built manager (cached on it): its level plan's, or its native manager's."""
    cached = manager.__dict__.get("_level_matrix")
    if cached is not None:
        return cached
    matrix = getattr(getattr(manager, "_level_plan", None), "matrix", None)
    if matrix is None or len(matrix.levels) != len(manager.impl.cache_tier_list):
        matrix = native_matrix(manager.impl)
    manager.__dict__["_level_matrix"] = matrix
    return matrix


def matrix_cells(plan: object) -> List[tuple]:
    """The cells (``KVCacheManagerConfig.transition_cells``) that make the native manager follow the plan's
    matrix: every cell that is not the base default's, which the native manager generates itself. Empty for a
    plan without a precision list (main's tiers)."""
    matrix = getattr(plan, "matrix", None)
    if matrix is None or not matrix.precision_list:
        return []
    from tensorrt_llm.runtime.kv_cache_manager_v2 import TransitionKind as NativeKind

    return [
        (src, dst, getattr(NativeKind, kind.name)) for src, dst, kind in non_default_cells(matrix)
    ]


def matrix_summary(manager: "KVCacheManagerV2") -> dict:
    """The matrix of a manager as plain data, with the method or policy classes and who drives them."""
    method = getattr(manager, "_level_method", None)
    if getattr(type(method), "is_level_method", False):
        classes, driver = [type(method).__name__], "executor"
    else:
        classes = [
            type(policy).__name__
            for policy in getattr(getattr(manager, "_level_hooks", None), "policies", ())
        ]
        driver = "manager"
    return {**manager_matrix(manager).to_dict(), "policy_classes": classes, "policy_driver": driver}


def log_matrix(manager: "KVCacheManagerV2") -> None:
    """The transition matrix in plain words, once at start-up."""
    matrix = manager_matrix(manager)
    logger.info(
        f"Level transition matrix of {type(manager).__name__} ({', '.join(matrix.names)}; hot pressure "
        f"{matrix.hot_pressure}; P = memory pressure, A = an algorithm through the level API, B = both, R = a "
        "request's return, T = memory pressure for a page that carries that level as its own pressure target, "
        "- = not defined: nobody takes it):"
    )
    for line in matrix.table().splitlines():
        logger.info(f"Level transition matrix: {line}")
    for line in matrix.describe():
        logger.info(f"Level transitions: {line}")


# ---- what the manager tells the level methods ----

# Managers of this process that have a ``LevelHooks``: with none, the manager reads no attribute of the levels.
_LIVE_HOOKS = 0


def level_hooks_active() -> bool:
    return _LIVE_HOOKS > 0


def level_hooks(manager: "KVCacheManagerV2") -> "LevelHooks":
    """The ``LevelHooks`` of a manager, created on first use."""
    global _LIVE_HOOKS
    hooks = getattr(manager, "_level_hooks", None)
    if hooks is None:
        hooks = manager._level_hooks = LevelHooks(manager)
        _LIVE_HOOKS += 1
        # A manager dropped without shutdown() (a failed construction) must not leave the count up.
        weakref.finalize(manager, _release, hooks._life)
    return hooks


def _release(life: dict) -> None:
    global _LIVE_HOOKS
    if not life["closed"]:
        life["closed"] = True
        _LIVE_HOOKS -= 1


class LevelHooks:
    """The manager's events (resume, suspend, close) for the level methods bound to it, the step end of a
    policy the manager created itself (the first N / last N policy of a layout with no method), and the move
    locks."""

    def __init__(self, manager: "KVCacheManagerV2") -> None:
        self.manager = manager
        self.policies: List[
            object
        ] = []  # ManagerEvents of executor-driven methods; policies the manager drives
        self.move_locks: Dict[
            int, set
        ] = {}  # request id -> blocks it keeps where they are (set_move_lock)
        self.steps = 0
        self._life = {"closed": False}

    def close(self) -> None:
        _release(self._life)
        self.policies = []

    def add_policy(self, policy: object, mover: Optional[object] = None) -> None:
        if any(existing is policy for existing in self.policies):
            return
        self.policies.append(policy)
        mover = mover if mover is not None else getattr(self.manager, "_cache_levels_mover", None)
        if mover is not None:
            mover.set_level_policy(policy)  # the runtime's state and trace name the policy

    @property
    def policy(self) -> Optional[object]:
        return self.policies[-1] if self.policies else None

    def request_resumed(self, request_id: int) -> None:
        for policy in self.policies:
            policy.deliver_note("on_request_resumed", int(request_id))

    def request_suspended(self, request: object) -> None:
        for policy in self.policies:
            policy.deliver_note("on_request_suspended", request)

    def request_closed(self, request_id: int, was_active: bool) -> None:
        self.move_locks.pop(int(request_id), None)
        for policy in self.policies:
            policy.deliver_note("forget_request", int(request_id))

    def after_step(
        self, requests: Iterable[object], attn_metadata: Optional[object] = None
    ) -> None:
        """After the commits of a context update (``attn_metadata`` None) or a generation update."""
        mover = getattr(self.manager, "_cache_levels_mover", None)
        if mover is not None:
            mover.after_step(requests, attn_metadata)  # records the levels and calls drive_step
        else:
            self.drive_step(requests, attn_metadata)

    def drive_step(
        self, requests: Iterable[object], attn_metadata: Optional[object] = None
    ) -> None:
        """The step end of the policies the manager created itself; an executor-driven method gets its own from
        the executor's cycle."""
        self.steps += 1
        requests = list(requests)
        for policy in self.policies:
            if not policy.executor_driven:
                policy.step_end(requests, "context" if attn_metadata is None else "generation")
