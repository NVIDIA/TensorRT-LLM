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

"""In-chain declarative stage probes for eager and CUDA-graph timing.

This module installs reversible wrappers on production callables, discovers
which declared stages fire in one untimed pass, and records CUDA events on
each callable's active stream during the timed pass.  Keep ``torch`` imports
lazy so recipe modules and CLI dry runs remain CPU-only.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import inspect
import sys
from collections import deque
from dataclasses import dataclass
from types import FunctionType, MethodType, ModuleType, SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

from . import timing
from .autotune import _inference_scope

_GRAPH_EVENT_SLACK_PAIRS = 16
_MAX_WALK_DEPTH = 12
_MAX_WALK_NODES = 8192
_MAX_CONTAINER_ITEMS = 256
_PRIMITIVE_TYPES = (type(None), bool, int, float, complex, str, bytes, bytearray)


@dataclass(frozen=True)
class StageProbe:
    """Declarative in-chain timing probe for one production callable."""

    stage: str
    target: str
    call_indices: Optional[tuple[int, ...]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or not self.stage.strip():
            raise ValueError("StageProbe.stage must be a non-empty string")
        if not isinstance(self.target, str) or ":" not in self.target:
            raise ValueError(
                f"StageProbe.target must use '<root>:<attr>' syntax, got {self.target!r}"
            )
        root, attr = self.target.split(":", 1)
        if not root or not attr:
            raise ValueError(
                f"StageProbe.target must have non-empty root and attr, got {self.target!r}"
            )
        if self.call_indices is not None:
            indices = tuple(int(idx) for idx in self.call_indices)
            if not indices or any(idx < 0 for idx in indices):
                raise ValueError("StageProbe.call_indices must contain non-negative integers")
            object.__setattr__(self, "call_indices", indices)


class _ProbeSite:
    """Shared per-target call counter and stage router for grouped probes."""

    __slots__ = ("probes", "call_count")

    def __init__(self, probes: Sequence[StageProbe]) -> None:
        self.probes = tuple(probes)
        self.call_count = 0

    def select_stage(self, idx: int) -> Optional[str]:
        for probe in self.probes:
            if probe.call_indices is None or idx in probe.call_indices:
                return probe.stage
        return None


class ProbeRecorder:
    """State machine for discovery, eager, and CUDA-graph probe event recording."""

    def __init__(self, declared_order: Sequence[str] = ()) -> None:
        self._declared_order = list(dict.fromkeys(declared_order))
        self._sites: list[_ProbeSite] = []
        self.phase: str = "idle"
        self._depth: int = 0
        self.current_iter: int = 0
        self._iters: int = 0
        self._observed: set[str] = set()
        self.calls_per_iter: int = 0
        self.pairs: dict[str, list[list[tuple[Any, Any]]]] = {}
        self._torch: Any = None
        self._record_external: Optional[Callable[..., None]] = None
        self._event_pool: list[tuple[Any, Any]] = []
        self._pool_cursor: int = 0

    def register_site(self, site: _ProbeSite) -> None:
        self._sites.append(site)
        for probe in site.probes:
            if probe.stage not in self._declared_order:
                self._declared_order.append(probe.stage)

    def _reset_site_counters(self) -> None:
        for site in self._sites:
            site.call_count = 0

    def start_discovery(self) -> None:
        self._reset_site_counters()
        self._depth = 0
        self._observed.clear()
        self.calls_per_iter = 0
        self.phase = "discovery"

    def start_warmup(self) -> None:
        self._depth = 0
        self.phase = "idle"

    def start_timed(self, *, mode: str, iters: int) -> None:
        torch = timing._require_torch()
        self._torch = torch
        self._iters = int(iters)
        self._depth = 0
        self.current_iter = 0
        self._reset_site_counters()
        fired = self.fired_stages()
        self.pairs = {stage: [[] for _ in range(self._iters)] for stage in fired}
        if mode == "cuda_graph":
            self._record_external = timing._cuda_event_external_recorder(torch)
            pool_pairs = self._iters * max(self.calls_per_iter, 1) + _GRAPH_EVENT_SLACK_PAIRS
            events = [torch.cuda.Event(enable_timing=True) for _ in range(pool_pairs * 2)]
            for event in events:
                event.record()
            torch.cuda.synchronize()
            self._event_pool = [
                (events[2 * index], events[2 * index + 1]) for index in range(pool_pairs)
            ]
            self._pool_cursor = 0
            self.phase = "cuda_graph"
        else:
            self._record_external = None
            self._event_pool = []
            self._pool_cursor = 0
            self.phase = "eager"

    def begin_iteration(self, iteration: int) -> None:
        self.current_iter = int(iteration)
        self._depth = 0
        self._reset_site_counters()

    def fired_stages(self) -> list[str]:
        return [stage for stage in self._declared_order if stage in self._observed]

    def invoke(
        self,
        site: _ProbeSite,
        orig: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        phase = self.phase
        if phase == "idle" or self._depth > 0:
            return orig(*args, **kwargs)

        idx = site.call_count
        site.call_count = idx + 1
        stage = site.select_stage(idx)
        if stage is None:
            return orig(*args, **kwargs)

        if phase == "discovery":
            self._observed.add(stage)
            self.calls_per_iter += 1
            self._depth += 1
            try:
                return orig(*args, **kwargs)
            finally:
                self._depth -= 1

        torch = self._torch
        if phase == "eager":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            buckets = self.pairs.setdefault(stage, [[] for _ in range(self._iters)])
            buckets[self.current_iter].append((start, end))
            start.record(torch.cuda.current_stream())
            self._depth += 1
            try:
                return orig(*args, **kwargs)
            finally:
                self._depth -= 1
                end.record(torch.cuda.current_stream())

        if phase == "cuda_graph":
            if self._pool_cursor >= len(self._event_pool):
                raise RuntimeError(
                    "stage probe CUDA graph event pool exhausted; probed call count exceeded "
                    f"pre-allocated capacity ({len(self._event_pool)} pairs)"
                )
            start, end = self._event_pool[self._pool_cursor]
            self._pool_cursor += 1
            buckets = self.pairs.setdefault(stage, [[] for _ in range(self._iters)])
            buckets[self.current_iter].append((start, end))
            record_external = self._record_external
            assert record_external is not None
            record_external(start, torch.cuda.current_stream())
            self._depth += 1
            try:
                return orig(*args, **kwargs)
            finally:
                self._depth -= 1
                record_external(end, torch.cuda.current_stream())

        return orig(*args, **kwargs)


def _make_function_wrapper(
    orig: Callable[..., Any], site: _ProbeSite, recorder: ProbeRecorder
) -> Callable[..., Any]:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        return recorder.invoke(site, orig, args, kwargs)

    try:
        functools.update_wrapper(_wrapped, orig)
    except (AttributeError, TypeError):
        pass
    return _wrapped


class _MethodDescriptorWrapper:
    """Wrap a non-function class descriptor while preserving attribute binding."""

    def __init__(self, raw: Any, site: _ProbeSite, recorder: ProbeRecorder) -> None:
        self._raw = raw
        self._site = site
        self._recorder = recorder

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        bound = self._raw.__get__(obj, objtype)
        if not callable(bound):
            return bound
        return _make_function_wrapper(bound, self._site, self._recorder)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._recorder.invoke(self._site, self._raw, args, kwargs)


def _is_tensor_like(obj: Any) -> bool:
    cls = type(obj)
    mod_name = getattr(cls, "__module__", "")
    if mod_name.startswith(("torch", "numpy")):
        if cls.__name__ in {
            "Tensor",
            "Parameter",
            "Size",
            "dtype",
            "device",
            "Stream",
            "Event",
            "Generator",
            "ndarray",
        }:
            return True
    return False


def _safe_instance_dict(obj: Any) -> Optional[dict[str, Any]]:
    try:
        inst_dict = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        return None
    return inst_dict if isinstance(inst_dict, dict) else None


def _record_detached_dict(
    mapping: dict[str, Any],
    detached_globals: dict[str, list[dict[str, Any]]],
    detached_ids: dict[str, set[int]],
) -> Optional[list[Any]]:
    """Record a detached module-globals dict and return its rebound values."""
    mod_name = mapping.get("__name__")
    if not isinstance(mod_name, str) or not mod_name:
        return None
    mod = sys.modules.get(mod_name)
    if mod is not None and mapping is mod.__dict__:
        return []
    seen_ids = detached_ids.setdefault(mod_name, set())
    if id(mapping) not in seen_ids:
        seen_ids.add(id(mapping))
        detached_globals.setdefault(mod_name, []).append(mapping)
    if mod is not None:
        mod_dict = mod.__dict__
        return [
            value
            for key, value in mapping.items()
            if key not in mod_dict or value is not mod_dict[key]
        ]
    return [
        value
        for value in mapping.values()
        if isinstance(value, (FunctionType, MethodType, functools.partial))
    ]


def _discover_reachable(
    roots: Sequence[Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[type, list[Any]]]:
    """Walk reachable Python objects to find detached globals and shallow-copied instances."""
    detached_globals: dict[str, list[dict[str, Any]]] = {}
    detached_ids: dict[str, set[int]] = {}
    instances_by_type: dict[type, list[Any]] = {}
    instance_ids: set[int] = set()
    visited: set[int] = set()
    queue: deque[tuple[Any, int]] = deque((root, 0) for root in roots if root is not None)

    def _enqueue(item: Any, depth: int) -> None:
        if item is None or depth > _MAX_WALK_DEPTH or len(visited) >= _MAX_WALK_NODES:
            return
        if isinstance(item, _PRIMITIVE_TYPES) or isinstance(item, (type, ModuleType)):
            return
        if _is_tensor_like(item):
            return
        item_id = id(item)
        if item_id in visited:
            return
        queue.append((item, depth))

    while queue and len(visited) < _MAX_WALK_NODES:
        obj, depth = queue.popleft()
        obj_id = id(obj)
        if obj_id in visited:
            continue
        if isinstance(obj, _PRIMITIVE_TYPES) or isinstance(obj, (type, ModuleType)):
            continue
        if _is_tensor_like(obj):
            continue
        visited.add(obj_id)

        next_depth = depth + 1
        if isinstance(obj, FunctionType):
            if obj.__closure__:
                for cell in obj.__closure__:
                    try:
                        _enqueue(cell.cell_contents, next_depth)
                    except ValueError:
                        pass
            if obj.__defaults__:
                for default in obj.__defaults__:
                    _enqueue(default, next_depth)
            if obj.__kwdefaults__:
                for default in obj.__kwdefaults__.values():
                    _enqueue(default, next_depth)
            wrapped = getattr(obj, "__wrapped__", None)
            if wrapped is not None:
                _enqueue(wrapped, next_depth)
            rebound = _record_detached_dict(obj.__globals__, detached_globals, detached_ids)
            if rebound:
                for value in rebound:
                    _enqueue(value, next_depth)
            continue

        if isinstance(obj, MethodType):
            _enqueue(obj.__func__, next_depth)
            _enqueue(obj.__self__, next_depth)
            continue

        if isinstance(obj, functools.partial):
            _enqueue(obj.func, next_depth)
            for arg in obj.args:
                _enqueue(arg, next_depth)
            if obj.keywords:
                for value in obj.keywords.values():
                    _enqueue(value, next_depth)
            continue

        if isinstance(obj, (tuple, list, set, frozenset)):
            for index, item in enumerate(obj):
                if index >= _MAX_CONTAINER_ITEMS:
                    break
                _enqueue(item, next_depth)
            continue

        if isinstance(obj, Mapping):
            if isinstance(obj, dict):
                rebound = _record_detached_dict(obj, detached_globals, detached_ids)
                if rebound is not None:
                    for value in rebound:
                        _enqueue(value, next_depth)
                    continue
            for index, value in enumerate(obj.values()):
                if index >= _MAX_CONTAINER_ITEMS:
                    break
                _enqueue(value, next_depth)
            continue

        obj_type = type(obj)
        if obj_id not in instance_ids:
            instance_ids.add(obj_id)
            instances_by_type.setdefault(obj_type, []).append(obj)

        inst_dict = _safe_instance_dict(obj)
        if inst_dict is not None:
            if isinstance(obj, SimpleNamespace):
                rebound = _record_detached_dict(inst_dict, detached_globals, detached_ids)
                if rebound is not None:
                    for value in rebound:
                        _enqueue(value, next_depth)
                    continue
            for index, value in enumerate(inst_dict.values()):
                if index >= _MAX_CONTAINER_ITEMS:
                    break
                _enqueue(value, next_depth)

        slots = getattr(obj_type, "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for slot in slots:
            if slot in {"__dict__", "__weakref__"}:
                continue
            try:
                _enqueue(object.__getattribute__(obj, slot), next_depth)
            except AttributeError:
                pass

    return detached_globals, instances_by_type


def _step_attr_or_key(obj: Any, step: str) -> Any:
    if isinstance(obj, Mapping) and step in obj:
        return obj[step]
    return getattr(obj, step)


def _resolve_target(target: str, handle: Any) -> tuple[Any, str]:
    root, attr_path = target.split(":", 1)
    attr_parts = attr_path.split(".")
    if any(not part for part in attr_parts):
        raise ValueError(f"invalid probe attribute path in {target!r}")

    if root == "handle" or root.startswith("handle."):
        if handle is None:
            raise ValueError(f"probe target {target!r} requires a ModuleHandle")
        cur = handle
        for step in root.split(".")[1:]:
            cur = _step_attr_or_key(cur, step)
        for step in attr_parts[:-1]:
            cur = _step_attr_or_key(cur, step)
        attr = attr_parts[-1]
    else:
        mod = sys.modules.get(root)
        if mod is None:
            mod = importlib.import_module(root)
        cur = mod
        for step in attr_parts[:-1]:
            cur = getattr(cur, step)
        attr = attr_parts[-1]

    # If the target points to a PyTorch nn.Module child submodule stored in
    # ``_modules``, patch that submodule's ``forward`` method instead of
    # replacing the child entry on the parent.
    if not isinstance(cur, (ModuleType, type, dict)):
        inst_dict = _safe_instance_dict(cur)
        if (
            inst_dict is not None
            and isinstance(inst_dict.get("_modules"), dict)
            and attr in inst_dict["_modules"]
        ):
            return inst_dict["_modules"][attr], "forward"

    return cur, attr


def _restore_dict_item(mapping: dict[str, Any], key: str, value: Any) -> None:
    mapping[key] = value


def _restore_attr(obj: Any, attr: str, had_own: bool, prev: Any) -> None:
    if had_own:
        setattr(obj, attr, prev)
    else:
        delattr(obj, attr)


def _patch_class_attr(
    stack: contextlib.ExitStack,
    cls: type,
    attr: str,
    site: _ProbeSite,
    recorder: ProbeRecorder,
    target_desc: str,
) -> None:
    raw = inspect.getattr_static(cls, attr)
    had_own = attr in cls.__dict__
    prev_own = cls.__dict__.get(attr)
    if isinstance(raw, staticmethod):
        orig = raw.__func__
        if not callable(orig):
            raise TypeError(f"probe target {target_desc!r} is not callable")
        wrapped: Any = staticmethod(_make_function_wrapper(orig, site, recorder))
    elif isinstance(raw, classmethod):
        orig = raw.__func__
        if not callable(orig):
            raise TypeError(f"probe target {target_desc!r} is not callable")
        wrapped = classmethod(_make_function_wrapper(orig, site, recorder))
    elif isinstance(raw, FunctionType):
        wrapped = _make_function_wrapper(raw, site, recorder)
    elif hasattr(raw, "__get__"):
        wrapped = _MethodDescriptorWrapper(raw, site, recorder)
    elif callable(raw):
        wrapped = _make_function_wrapper(raw, site, recorder)
    else:
        raise TypeError(f"probe target {target_desc!r} is not callable")
    setattr(cls, attr, wrapped)
    stack.callback(_restore_attr, cls, attr, had_own, prev_own)


def _patch_instance_attr(
    stack: contextlib.ExitStack,
    inst: Any,
    attr: str,
    site: _ProbeSite,
    recorder: ProbeRecorder,
    target_desc: str,
) -> None:
    orig = getattr(inst, attr)
    if not callable(orig):
        raise TypeError(f"probe target {target_desc!r} is not callable")
    inst_dict = _safe_instance_dict(inst)
    had_own = inst_dict is not None and attr in inst_dict
    prev_own = inst_dict[attr] if had_own else None
    wrapped = _make_function_wrapper(orig, site, recorder)
    try:
        setattr(inst, attr, wrapped)
    except AttributeError:
        _patch_class_attr(stack, type(inst), attr, site, recorder, target_desc)
        return
    stack.callback(_restore_attr, inst, attr, had_own, prev_own)


def install_stage_probes(
    stack: contextlib.ExitStack,
    probes: Sequence[StageProbe],
    handle: Any,
    fn: Callable[[], Any],
    *,
    recorder: ProbeRecorder,
) -> list[_ProbeSite]:
    """Install reversible wrappers for ``probes`` on ``(fn, handle)``."""
    detached_globals, instances_by_type = _discover_reachable((fn, handle))

    grouped: dict[tuple[str, int, str], tuple[Any, str, list[StageProbe]]] = {}
    for probe in probes:
        container, attr = _resolve_target(probe.target, handle)
        if isinstance(container, ModuleType):
            kind = "module"
        elif isinstance(container, type):
            kind = "class"
        elif isinstance(container, dict):
            kind = "dict"
        else:
            kind = "instance"
        key = (kind, id(container), attr)
        if key not in grouped:
            grouped[key] = (container, attr, [])
        grouped[key][2].append(probe)

    sites: list[_ProbeSite] = []
    for (kind, _container_id, attr), (container, _, group_probes) in grouped.items():
        site = _ProbeSite(group_probes)
        recorder.register_site(site)
        sites.append(site)
        target_desc = group_probes[0].target

        if kind == "module":
            mod_dict = container.__dict__
            if attr not in mod_dict:
                raise AttributeError(
                    f"module {container.__name__!r} has no attribute {attr!r} for {target_desc!r}"
                )
            orig = mod_dict[attr]
            if not callable(orig):
                raise TypeError(f"probe target {target_desc!r} is not callable")
            dicts_to_patch: list[dict[str, Any]] = [mod_dict]
            seen_dict_ids = {id(mod_dict)}
            for detached in detached_globals.get(container.__name__, ()):
                if id(detached) in seen_dict_ids:
                    continue
                if attr in detached and callable(detached[attr]):
                    seen_dict_ids.add(id(detached))
                    dicts_to_patch.append(detached)
            for mapping in dicts_to_patch:
                prev = mapping[attr]
                mapping[attr] = _make_function_wrapper(prev, site, recorder)
                stack.callback(_restore_dict_item, mapping, attr, prev)
            continue

        if kind == "class":
            _patch_class_attr(stack, container, attr, site, recorder, target_desc)
            continue

        if kind == "dict":
            if attr not in container:
                raise KeyError(f"probe target mapping has no key {attr!r} for {target_desc!r}")
            prev = container[attr]
            if not callable(prev):
                raise TypeError(f"probe target {target_desc!r} is not callable")
            container[attr] = _make_function_wrapper(prev, site, recorder)
            stack.callback(_restore_dict_item, container, attr, prev)
            continue

        targets: list[Any] = [container]
        seen_inst_ids = {id(container)}
        if type(container) is not SimpleNamespace:
            for sibling in instances_by_type.get(type(container), ()):
                if id(sibling) in seen_inst_ids:
                    continue
                if hasattr(sibling, attr) and callable(getattr(sibling, attr)):
                    seen_inst_ids.add(id(sibling))
                    targets.append(sibling)
        for inst in targets:
            _patch_instance_attr(stack, inst, attr, site, recorder, target_desc)

    return sites


def _sync_cuda_if_available() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _empty_probe_result() -> dict[str, Any]:
    return {
        "stage_timing_mode": "in_chain_probe",
        "fired_stages": [],
        "stage_times_ms": {},
        "probed_chain_times_ms": [],
        "other_times_ms": [],
    }


def time_stage_probes(
    fn: Callable[[], Any],
    probes: Sequence[StageProbe],
    handle: Any,
    *,
    mode: str = "eager",
    warmup: int = 1,
    iters: int = 12,
    flush_l2: bool = True,
    lock_clock: bool = False,
    device: Any = None,
) -> dict[str, Any]:
    """Time declared stage probes inside ``fn`` without changing bare chain timing."""
    probe_list = tuple(probes)
    if not probe_list:
        return _empty_probe_result()

    declared_order = list(dict.fromkeys(probe.stage for probe in probe_list))
    recorder = ProbeRecorder(declared_order)
    with contextlib.ExitStack() as stack:
        install_stage_probes(stack, probe_list, handle, fn, recorder=recorder)

        recorder.start_discovery()
        with _inference_scope():
            fn()
        _sync_cuda_if_available()

        fired_stages = recorder.fired_stages()
        if not fired_stages:
            return _empty_probe_result()

        timed = timing.time_callable(
            fn,
            mode=mode,
            warmup=warmup,
            iters=iters,
            flush_l2=flush_l2,
            collect_kernels=False,
            nsys=False,
            lock_clock=lock_clock,
            device=device,
            on_warmup_start=recorder.start_warmup,
            on_timed_start=lambda: recorder.start_timed(mode=mode, iters=iters),
            on_iteration_start=recorder.begin_iteration,
        )

        probed_chain_times_ms = [float(value) for value in timed["forward_times_ms"]]
        num_iters = len(probed_chain_times_ms)
        stage_times_ms: dict[str, list[float]] = {}
        for stage in fired_stages:
            per_iter_pairs = recorder.pairs.get(stage) or [[] for _ in range(num_iters)]
            stage_times_ms[stage] = [
                float(sum(start.elapsed_time(end) for start, end in per_iter_pairs[iteration]))
                for iteration in range(num_iters)
            ]

        other_times_ms = [
            float(
                probed_chain_times_ms[iteration]
                - sum(stage_times_ms[stage][iteration] for stage in fired_stages)
            )
            for iteration in range(num_iters)
        ]

        return {
            "stage_timing_mode": "in_chain_probe",
            "fired_stages": list(fired_stages),
            "stage_times_ms": stage_times_ms,
            "probed_chain_times_ms": probed_chain_times_ms,
            "other_times_ms": other_times_ms,
        }


__all__ = [
    "ProbeRecorder",
    "StageProbe",
    "install_stage_probes",
    "time_stage_probes",
]
