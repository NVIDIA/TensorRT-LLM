# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The manager side of the level API: the transition matrix of a built manager, the level rules of its
layer groups, and the delivery of the decision points to its level policies.

Every ``KVCacheManagerV2`` has a transition matrix (``manager_matrix``): the one its level plan generated
(``kv_cache_config.level_mix``), or, for a manager built from main's tier list (nothing configured: the
traditional manager, gpu.hi / host.hi / disk.hi), the one read off its native manager. So the level API
(``kv_cache_compression/level_policy``) exists on every manager.

``LevelHooks`` is the one object a manager calls at its decision points; it calls the methods of the
policies bound to that manager (``KvLevelPolicy``). A manager that runs level-mix always drives a policy:
the one its configuration names, or the base class, whose defaults are the engine's own behaviour. A
manager without level-mix has no ``LevelHooks`` until a policy is bound to it, and pays nothing.

The Python matrix is what the native manager of a level-mix manager is handed (``matrix_routes``: the
owner's model, ``defined_cells_only``, with the pressure successor of every level and every cell that is not
base default), and the built manager is compared with it cell by cell (``check_native_levels``).
"""

from __future__ import annotations

import weakref
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from tensorrt_llm.logger import logger

from .level_mix_matrix import (
    TransitionMatrix,
    life_cycle_holds,
    merge_transitions,
    native_matrix,
    non_default_cells,
    pressure_target,
    return_level,
)

if TYPE_CHECKING:
    from .kv_cache_manager_v2 import KVCacheManagerV2

#: The default rule of the INSTALLED native manager (``LevelRouteConfig.defined_cells_only`` False) for "keep
#: precision" at level 0 when no high-precision level exists below: it falls back to the first low-precision
#: level, also when that is the low-precision GPU level. Kept for the record only: a level-mix manager is
#: handed ``defined_cells_only=True`` with every successor written out (``matrix_routes``), so this rule
#: never runs for it.
NATIVE_KEEP_PRECISION_ENTERS_GPU_LO = True

#: After this many False answers of ``on_admission`` for one request the manager stops asking.
MAX_ADMISSION_VETOES = 4096

#: The decision points this build does not deliver, and why (for the start-up record and the tests).
UNDELIVERED = {
    "on_request_suspended (a first chunk that is given back)": "only KVCacheManagerV2.suspend_request reports "
    "a suspension; a new request whose first context chunk could not be allocated suspends its fresh cache "
    "without a report (revert_allocate_context, resize_context, the disaggregated init), and so does a KV "
    "cache the scheduler suspends itself (scheduler_v2)",
    "on_context_step_end / on_generation_step_begin": "the two other hooks of the compression manager are "
    "not delivered to a level policy the manager drives itself (on_step_end with StepInfo.kind covers the "
    "context step); the executor's resource cycle delivers them to a level method named in "
    "kv_cache_compression_config",
}
#: The key of the entry above that holds only for a policy the manager drives itself.
STEP_HOOKS_OF_THE_COMPRESSION_MANAGER = "on_context_step_end / on_generation_step_begin"


# ---- the matrix of a manager ---------------------------------------------------------------------------------------


def manager_matrix(manager: "KVCacheManagerV2") -> TransitionMatrix:
    """The transition matrix of a built manager (cached on it): its level plan's, or what its native
    manager does when it was built from main's tier list."""
    cached = manager.__dict__.get("_level_matrix")
    if cached is not None:
        return cached
    plan = getattr(manager, "_level_plan", None)
    matrix = getattr(plan, "matrix", None)
    if matrix is None or len(matrix.levels) != len(manager.impl.cache_tier_list):
        matrix = native_matrix(manager.impl)
    manager.__dict__["_level_matrix"] = matrix
    return matrix


def with_policy_transitions(settings: object, policy_config: Optional[object]) -> object:
    """The level-mix settings with the matrix cells the policy class defines: the pairs it moves pages along
    (``KvLevelPolicy.requires_transfers``, algorithm cells) and its ``transition_overrides``. They are written
    on top of the base default when the matrix is generated; the user's ``rules.transitions`` win."""
    if policy_config is None:
        return settings
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import level_policy_cells

    wanted = level_policy_cells(policy_config)
    if not wanted:
        return settings
    return replace(settings, policy_cells=merge_transitions(None, wanted))


def define_algorithm_cell(manager: "KVCacheManagerV2", src: str, dst: str) -> bool:
    """Give the cell ``src -> dst`` of a built manager's matrix to an algorithm too (a policy bound to the
    manager declares it). False when it cannot be defined; see ``level_mix_matrix.with_algorithm_cell``."""
    from .level_mix_matrix import with_algorithm_cell

    matrix = manager_matrix(manager)
    if not (matrix.has(src) and matrix.has(dst)):
        return False
    changed = with_algorithm_cell(matrix, src, dst)
    if changed is None:
        return False
    if changed is not matrix:
        # The native manager's matrix was fixed when it was built, and its transfer follows that matrix: a
        # cell it does not give to an algorithm cannot be declared afterwards. (Name the method in the
        # configuration, or the cell in kv_cache_config.level_mix.rules.transitions: the plan hands it over.)
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        native_kind = manager.impl.transition(CacheLevel(matrix.index(src)), CacheLevel(matrix.index(dst)))[0]
        if native_kind.name not in ("ALGORITHM", "BOTH"):
            return False
        manager.__dict__["_level_matrix"] = changed
        logger.info(
            f"Level transition matrix of {type(manager).__name__}: a policy declared {src}->{dst}; the cell is "
            f"now {changed.at(src, dst).short!r}"
        )
    return True


def matrix_routes(plan: object, routes: Optional[object]) -> Optional[object]:
    """The native route list (``KVCacheManagerConfig.level_routes``) that makes the native manager follow
    the plan's transition matrix.

    The native manager is handed the owner's model (``defined_cells_only``: a cell can be taken only when a
    behaviour defines it; nothing falls back, so a low page whose return level has no room is not decoded
    into level 0) and, of the plan's matrix, the pressure successor of EVERY level and every cell that is not
    base default (``level_mix_matrix.non_default_cells``: the cells of the configured method and of the
    user's rules). The base default it generates itself, and ``check_native_levels`` compares the two
    matrices cell by cell after the build.

    ``routes`` is what the plan's own settings ask for (the "demote first" preference, the user's
    ``pressure_order``); the matrix was generated from the same settings, so only the preference is kept,
    for the record. A plan without a precision list (main's tiers) is handed ``routes`` as it is (None).
    """
    matrix = getattr(plan, "matrix", None)
    if matrix is None or not matrix.precision_list:
        return routes
    from tensorrt_llm.runtime.kv_cache_manager_v2 import HotPressurePreference, LevelRouteConfig
    from tensorrt_llm.runtime.kv_cache_manager_v2 import TransitionKind as NativeKind

    demote = routes is not None and routes.hot_pressure == HotPressurePreference.DEMOTE_FIRST
    return LevelRouteConfig(
        hot_pressure=HotPressurePreference.DEMOTE_FIRST if demote else HotPressurePreference.KEEP_PRECISION,
        successor=[LevelRouteConfig.NONE if level is None else int(level) for level in matrix.successors()],
        transitions=[(src, dst, getattr(NativeKind, kind.name)) for src, dst, kind in non_default_cells(matrix)],
        defined_cells_only=True,
    )


def layer_group_rules(manager: "KVCacheManagerV2", matrix: Optional[TransitionMatrix] = None) -> List[dict]:
    """The level rules of every layer group (life cycle) of a built manager, as the fields of
    ``level_policy.LayerGroupInfo``: where it holds slots (the native answer), where attention reads it,
    and, derived from the matrix, where its pages fall under pressure and where they return."""
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    from .level_mix_wiring import layer_group_kinds

    matrix = manager_matrix(manager) if matrix is None else matrix
    native = manager.impl
    names = matrix.names
    in_place = native.read_in_place_level
    in_place = None if in_place is None else int(in_place)
    rows = []
    for row in layer_group_kinds(manager):
        group = int(row["layer_group"])
        holds = tuple(bool(native.holds_layer_group(CacheLevel(level), group)) for level in range(len(names)))
        read = (in_place,) if in_place is not None and native.is_read_in_place_layer_group(group) else ()
        sizes = []
        for level, has in enumerate(holds):
            if not has:
                sizes.append(0)
                continue
            pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(level))[group]
            sizes.append(sum(int(size) for size in native.get_storage_statistics(CacheLevel(level))[pool_group].slot_sizes))
        low = [level for level, spec in enumerate(matrix.levels) if level and not spec.is_high and holds[level]]
        targets, returns = {}, {}
        for level, has in enumerate(holds):
            if not has:
                continue
            target = pressure_target(matrix, holds, level)
            targets[names[level]] = None if target is None else names[target]
            if level:
                returns[names[level]] = names[return_level(matrix, holds, read, level)]
        rows.append(
            {
                "index": group,
                "kind": row["kind"],
                "layers": tuple(int(layer) for layer in row["layers"]),
                "holds": holds,
                "read_levels": tuple(names[level] for level in (0, *read)),
                "pressure_target": targets,
                "return_level": returns,
                # A page the low-precision codec does not own has the bytes of its level-0 page.
                "codec_keeps_bytes": (sizes[low[0]] == sizes[0]) if low else None,
            }
        )
    return rows


def matrix_summary(manager: "KVCacheManagerV2") -> dict:
    """The matrix of a manager as plain data, with what the manager adds to it: which operations the
    installed native manager serves and which decision points are not delivered."""
    from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import ManagerLevelApi

    matrix = manager_matrix(manager)
    hooks = level_hooks(manager)
    undelivered = dict(UNDELIVERED)
    method = getattr(manager, "_level_method", None)
    if getattr(type(method), "is_level_method", False):
        # The level method this manager was built with (kv_cache_compression_config names it; main's bind
        # comes after this record is written): the executor's resource cycle drives it and delivers main's
        # five hooks, so the entry about the two hooks the manager's own driver leaves out does not apply.
        policies = [type(method).__name__]
        driver = "executor"
        undelivered.pop(STEP_HOOKS_OF_THE_COMPRESSION_MANAGER, None)
    else:
        hooks._ensure_policy()
        policies = [type(policy).__name__ for policy in hooks.policies]
        driver = "manager"
    return {
        **matrix.to_dict(),
        "policy_classes": policies,
        "policy_driver": driver,
        "native_backing": ManagerLevelApi(manager).native_backing(),
        "undelivered_decision_points": undelivered,
    }


def log_matrix(manager: "KVCacheManagerV2") -> None:
    """The transition matrix in plain words, once at start-up."""
    matrix = manager_matrix(manager)
    name = type(manager).__name__
    logger.info(
        f"Level transition matrix of {name} ({', '.join(matrix.names)}; hot pressure {matrix.hot_pressure}; "
        "P = memory pressure, A = an algorithm through the level API, B = both, R = a request's return, "
        "T = memory pressure for a page that carries that level as its own pressure target, "
        "- = not defined: nobody takes it):"
    )
    for line in matrix.table().splitlines():
        logger.info(f"Level transition matrix: {line}")
    for line in matrix.describe():
        logger.info(f"Level transitions: {line}")
    if matrix.overrides:
        logger.info(
            "Level transitions set by kv_cache_config.level_mix.rules.transitions or the policy class: "
            + ", ".join(f"{src}->{dst} {kind}" for src, dst, kind in matrix.overrides)
        )


# ---- delivery of the decision points -------------------------------------------------------------------------------


# Managers of this process that have a hook delivery (level-mix was started for them, or a policy is bound).
_LIVE_HOOKS = 0


def level_hooks_active() -> bool:
    """Whether any manager of this process has a hook delivery. The manager's decision points ask this first
    (one read of a module variable), as its level-mix branches ask the level-mix switch: with nothing
    configured and no policy bound, no manager attribute of this feature is read at all."""
    return _LIVE_HOOKS > 0


def level_hooks(manager: "KVCacheManagerV2") -> "LevelHooks":
    """The hook delivery of a manager, created on first use."""
    global _LIVE_HOOKS
    hooks = getattr(manager, "_level_hooks", None)
    if hooks is None:
        hooks = manager._level_hooks = LevelHooks(manager)
        _LIVE_HOOKS += 1
        # A manager that is dropped without shutdown() (a failed construction) must not leave the switch on.
        weakref.finalize(manager, _release, hooks._life)
    return hooks


def _release(life: dict) -> None:
    global _LIVE_HOOKS
    if not life["closed"]:
        life["closed"] = True
        _LIVE_HOOKS -= 1
        if _LIVE_HOOKS == 0:
            # The last manager of this process that ran the cache levels is gone: the process-wide switch is
            # what it was before a configuration was exported into it.
            from .level_mix_switch import release_exported_switch

            release_exported_switch()


class LevelHooks:
    """Calls the decision points of the level policies bound to one manager, and keeps what is per manager
    for all of them: the block counters of the attention readers.

    The manager calls: ``admits`` (a new request, after its own admission), ``request_resumed``,
    ``after_step`` (after every context and generation update), ``request_suspended``, ``request_closed``.
    """

    def __init__(self, manager: "KVCacheManagerV2") -> None:
        self.manager = manager
        self.policies: List[object] = []
        self._default_policy_checked = False
        self._requests: Dict[int, object] = {}  # request id -> the request, once on_request_init was delivered
        self._vetoes: Dict[int, int] = {}
        self.admission_vetoes = 0
        self.steps = 0
        # Block counters: name -> source, name -> factory of a source that counts only while someone
        # listens, name -> request id -> totals.
        self._sources: Dict[str, object] = {}
        self._source_factories: Dict[str, Callable[[], Optional[object]]] = {}
        self._totals: Dict[str, Dict[int, np.ndarray]] = {}
        self._sampled_step: Dict[str, int] = {}
        self._pressure_seen: Optional[dict] = None
        self._transfer_seen = 0
        # Request id -> blocks it locked against moves that other requests ask for (LevelApi.set_move_lock).
        # Empty by default: the method that asks for a block several running requests hold moves it.
        self.move_locks: Dict[int, set] = {}
        self._life = {"closed": False}  # shared with the finalizer of the manager

    def close(self) -> None:
        """The manager shuts down: stop delivering (the process-wide switch counts live hook deliveries)."""
        _release(self._life)
        self.policies = []

    # ---- policies ----

    def add_policy(self, policy: object, api: Optional[object] = None) -> None:
        """Deliver the decision points to ``policy`` from now on."""
        if any(existing is policy for existing in self.policies):
            return
        # The base class the manager drives when nothing else is bound steps aside for a real policy.
        self.policies = [existing for existing in self.policies if not getattr(existing, "_is_default_policy", False)]
        self.policies.append(policy)
        mover = getattr(api, "_mover", lambda: None)() or getattr(self.manager, "_level_mix_mover", None)
        if mover is not None and hasattr(mover, "set_level_policy"):
            mover.set_level_policy(policy)  # its state and trace name the policy

    def _ensure_policy(self) -> None:
        """A manager that runs level-mix always drives a policy: the base class when none was bound."""
        if self._default_policy_checked:
            return
        self._default_policy_checked = True
        if self.policies or getattr(self.manager, "_level_mix_effective", None) is None:
            return
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import KvLevelPolicy, ManagerLevelApi
        from tensorrt_llm.llmapi.llm_args import NoLevelPolicyConfig

        policy = KvLevelPolicy(NoLevelPolicyConfig())
        policy._is_default_policy = True
        policy.kv = ManagerLevelApi(self.manager)
        self.policies.append(policy)

    @property
    def policy(self) -> Optional[object]:
        """The policy the manager drives (the last one bound); the base class on a level-mix manager
        without one; None on a manager without level-mix and without a policy."""
        self._ensure_policy()
        return self.policies[-1] if self.policies else None

    # ---- block counters ----

    def register_block_counter(self, name: str, source: object) -> None:
        if name in self._sources and self._sources[name] is not source:
            raise ValueError(f"the block counter {name!r} is already registered.")
        self._sources[name] = source
        self._totals.setdefault(name, {})

    def register_block_counter_factory(self, name: str, factory: Callable[[], Optional[object]]) -> None:
        """A counter whose source is created the first time a policy asks for it (a reader that counts only
        while someone listens)."""
        self._source_factories[name] = factory

    def block_counter_names(self) -> Tuple[str, ...]:
        return tuple(sorted(set(self._sources) | set(self._source_factories)))

    def block_counter_source(self, name: str) -> Optional[object]:
        source = self._sources.get(name)
        if source is None and name in self._source_factories:
            source = self._source_factories[name]()
            if source is not None:
                self.register_block_counter(name, source)
        return source

    def _sample(self, name: str) -> None:
        """Read a source (it resets its counts) and add what it counted to the per-request totals; at most
        once per step."""
        if self._sampled_step.get(name) == self.steps:
            return
        self._sampled_step[name] = self.steps
        source = self._sources[name]
        read = getattr(source, "counts", None) or getattr(source, "selection_counts", None)
        if read is None:
            return
        totals = self._totals[name]
        for request_id, counts in read(None).items():
            counts = np.asarray(counts, dtype=np.int64)
            total = totals.get(int(request_id))
            if total is None or total.size < counts.size:
                grown = np.zeros(counts.size, np.int64)
                if total is not None:
                    grown[: total.size] = total
                total = totals[int(request_id)] = grown
            total[: counts.size] += counts

    def block_counters(self, request_id: int, name: str, num_blocks: int) -> np.ndarray:
        if self.block_counter_source(name) is None:
            raise KeyError(
                f"no block counter {name!r} is registered for {type(self.manager).__name__}; registered: "
                f"{list(self.block_counter_names())}."
            )
        self._sample(name)
        result = np.zeros(int(num_blocks), np.int64)
        total = self._totals[name].get(int(request_id))
        if total is not None:
            common = min(result.size, total.size)
            result[:common] = total[:common]
        return result

    # ---- called by the manager ----

    def _init_request(self, request: object) -> None:
        request_id = int(request.py_request_id)
        if request_id in self._requests:
            return
        self._requests[request_id] = request
        for policy in self.policies:
            policy.on_request_init(request)

    def admits(self, request: object, kv_cache: object) -> bool:
        """A new request whose KV cache was created and whose own admission passed: deliver
        ``on_request_init``, then ask ``on_admission``. False = not in this scheduling pass."""
        self._ensure_policy()
        if not self.policies or getattr(request, "is_dummy_request", False):
            return True
        self._init_request(request)
        request_id = int(request.py_request_id)
        vetoes = self._vetoes.get(request_id, 0)
        if vetoes >= MAX_ADMISSION_VETOES:
            self._vetoes.pop(request_id, None)
            return True
        info = None
        for policy in self.policies:
            from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import KvLevelPolicy

            if type(policy).on_admission is KvLevelPolicy.on_admission:
                continue  # the default answers True: nothing to ask
            if info is None:
                info = self._admission_info(request, kv_cache, vetoes)
            if not policy.on_admission(request, info):
                self._vetoes[request_id] = vetoes + 1
                self.admission_vetoes += 1
                if len(self._vetoes) > 4096:  # requests that were cancelled while they waited
                    self._vetoes.clear()
                return False
        self._vetoes.pop(request_id, None)
        return True

    def _admission_info(self, request: object, kv_cache: object, vetoes: int) -> object:
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import AdmissionInfo

        names = manager_matrix(self.manager).names
        cached = list(kv_cache.cached_tokens_by_level)
        return AdmissionInfo(
            prompt_tokens=int(getattr(request, "prompt_len", 0) or 0),
            reused_tokens_by_level={
                names[level]: int(tokens) for level, tokens in enumerate(cached[: len(names)]) if int(tokens)
            },
            vetoes_so_far=vetoes,
        )

    def request_resumed(self, request_id: int) -> None:
        """``kv_cache.resume()`` succeeded for a request the policies know."""
        request = self._requests.get(int(request_id))
        if request is None:
            return
        for policy in self.policies:
            policy.on_request_resumed(request)  # the request object, as on_request_suspended gets

    def after_step(self, requests: Iterable[object], attn_metadata: Optional[object] = None) -> None:
        """After the commits of a context update (``attn_metadata`` None) or a generation update."""
        mover = getattr(self.manager, "_level_mix_mover", None)
        if mover is not None:
            mover.after_step(requests, attn_metadata)  # drives the policies (drive_step) and records the levels
        else:
            self.drive_step(requests, attn_metadata)

    def drive_step(self, requests: Iterable[object], attn_metadata: Optional[object] = None) -> None:
        """The decision points of one step: ``on_request_init`` for a request seen for the first time,
        ``on_step_end``, ``on_generation_step_end`` (generation update), ``on_level_pressure``."""
        self._ensure_policy()
        self.steps += 1
        if not self.policies:
            return
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import KvLevelPolicy, StepInfo

        manager = self.manager
        requests = list(requests)
        running = []
        for request in requests:
            if request.is_dummy_request:
                continue
            kv_cache = manager.kv_cache_map.get(request.py_request_id)
            if kv_cache is None or not kv_cache.is_active:
                continue
            self._init_request(request)
            running.append(request)
        generation = attn_metadata is not None
        step = StepInfo(
            index=self.steps,
            # The same fields as under the executor's cycle: the batch of the step as two lists.
            scheduled_batch=SimpleNamespace(
                context_requests=[] if generation else requests, generation_requests=requests if generation else []
            ),
            kind="generation" if generation else "context",
            attn_metadata=attn_metadata,
        )
        for source in self._sources.values():
            note = getattr(source, "on_generation_step", None)
            if generation and note is not None and not any(getattr(p, "_source", None) is source for p in self.policies):
                # Every request of the step, in batch order (a source counts by batch row).
                note(SimpleNamespace(generation_requests=requests, context_requests=[]))
        for policy in self.policies:
            policy.on_step_end(running, step)
            if generation:
                # The hook of the compression-manager vocabulary a policy that works per generation step
                # overrides. Every request of the step, in batch order; the policy leaves out what is not
                # running.
                policy.on_generation_step_end(SimpleNamespace(generation_requests=requests, context_requests=[]))
        listeners = [p for p in self.policies if type(p).on_level_pressure is not KvLevelPolicy.on_level_pressure]
        if listeners:
            event = self._pressure_event()
            if event is not None:
                for policy in listeners:
                    policy.on_level_pressure(event)

    def request_suspended(self, request: object) -> None:
        """After ``kv_cache.suspend()``."""
        request_id = int(request.py_request_id)
        if request_id not in self._requests:
            return
        for policy in self.policies:
            policy.on_request_suspended(request)
            policy.on_locks_released(request_id, "suspended")

    def request_closed(self, request_id: int, was_active: bool) -> None:
        """The KV cache of a request is being closed."""
        request_id = int(request_id)
        self._vetoes.pop(request_id, None)
        self.move_locks.pop(request_id, None)
        for totals in self._totals.values():
            totals.pop(request_id, None)
        request = self._requests.pop(request_id, None)
        mover = getattr(self.manager, "_level_mix_mover", None)
        known = getattr(mover, "_known_requests", None)
        if known is not None:
            known.discard(request_id)
        for policy in self.policies:
            if request is not None:
                policy.on_request_finish(request)
            else:
                policy.forget_request(request_id)  # never seen by a step: nothing to finish, only to forget
            if was_active:
                policy.on_locks_released(request_id, "closed")

    # ---- pressure ----

    def _exact_pressure_event(self, native: object, names: tuple) -> Optional[object]:
        """The event from the native counters by (source, destination, life cycle, cause): exact."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import PressureEvent

        version = int(native.level_counter_version)
        before = self._pressure_seen if isinstance(self._pressure_seen, dict) and "version" in self._pressure_seen else None
        if before is not None and before["version"] == version:
            return None
        counters = native.get_level_counters()
        now = {"version": version, "moved": {}, "dropped": {}}
        for src, dst, group, cause, pages in counters["moved"]:
            now["moved"][(int(src), int(dst), int(group), str(cause))] = int(pages)
        for level, group, pages in counters["dropped"]:
            now["dropped"][(int(level), int(group))] = int(pages)
        self._pressure_seen = now
        if before is None:
            return None
        moved, returned, dropped = {}, {}, {}
        for (src, dst, group, cause), pages in now["moved"].items():
            delta = pages - before["moved"].get((src, dst, group, cause), 0)
            if delta <= 0:
                continue
            if cause == "PRESSURE":
                moved[(names[src], names[dst], group)] = moved.get((names[src], names[dst], group), 0) + delta
            elif cause == "RETURN":
                returned[(names[dst], group)] = returned.get((names[dst], group), 0) + delta
        for (level, group), pages in now["dropped"].items():
            if pages - before["dropped"].get((level, group), 0) > 0:
                dropped[(names[level], group)] = pages - before["dropped"].get((level, group), 0)
        if not (moved or dropped or returned):
            return None
        return PressureEvent(moved=moved, dropped=dropped, returned=returned, exact=True)

    def _pressure_event(self) -> Optional[object]:
        """What the per-pool-group statistics of the native manager say happened since the last call; None
        when nothing changed. See ``PressureEvent`` for what is exact."""
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import PressureEvent
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        manager = self.manager
        native = manager.impl
        matrix = manager_matrix(manager)
        names = matrix.names
        from tensorrt_llm._torch.pyexecutor.kv_cache.level_mix_methods import level_api

        if level_api.USE_NATIVE_GENERAL and hasattr(native, "get_level_counters"):
            return self._exact_pressure_event(native, names)
        now: dict = {}
        first_group: dict = {}
        for level in range(len(names)):
            cache_level = CacheLevel(level)
            mapping = [int(index) for index in native.get_life_cycle_pool_group_indices(cache_level)]
            for pool_group, stats in enumerate(native.get_storage_statistics(cache_level)):
                groups = [group for group, mapped in enumerate(mapping) if mapped == pool_group]
                first_group[(level, pool_group)] = groups[0] if groups else -1
                now[(level, pool_group)] = (
                    int(stats.evicted_blocks),
                    int(stats.restored_blocks),
                    int(stats.capacity_dropped_blocks) + int(stats.priority_dropped_blocks),
                )
        # Pages the policies moved on purpose since the last event are not pressure.
        transferred = sum(int(getattr(getattr(p, "kv", None), "blocks_moved", 0) or 0) for p in self.policies)
        by_algorithm, self._transfer_seen = transferred - self._transfer_seen, transferred
        before, self._pressure_seen = self._pressure_seen, now
        if before is None:
            return None
        moved, dropped, returned = {}, {}, {}
        in_place = native.read_in_place_level
        for key, (evicted, restored, lost) in now.items():
            old = before.get(key, (0, 0, 0))
            level, _ = key
            group = first_group[key]
            left = evicted - old[0]
            if level == 0 and in_place is not None and native.is_read_in_place_layer_group(max(group, 0)):
                left -= min(left, by_algorithm)
            if left > 0:
                holds = tuple(bool(native.holds_layer_group(CacheLevel(below), max(group, 0))) for below in range(len(names)))
                target = pressure_target(matrix, holds, level)
                moved[(names[level], "drop" if target is None else names[target], group)] = left
            if restored - old[1] > 0:
                returned[(names[level], group)] = restored - old[1]
            if lost - old[2] > 0:
                dropped[(names[level], group)] = lost - old[2]
        if not (moved or dropped or returned):
            return None
        return PressureEvent(moved=moved, dropped=dropped, returned=returned, exact=False)
