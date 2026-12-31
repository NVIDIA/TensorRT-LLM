# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model-neutral, staged forward replacement for trusted experimental hosts.

The host must drain requests and synchronize all execution streams before calling
these methods. It must serialize lifecycle operations (fail may run concurrently)
and coordinate rank consensus before
``install`` and again before ``publish_ready``. Importing trusted source is not a
sandbox: module top-level code must not mutate model state or enter collectives.
Candidate ``prepare`` hooks run only during installation and must be rank-local
(no inference collectives: all-rank consensus runs via ``before_warmup`` before
collective warmup/capture); ``cleanup`` hooks run during installation and ``close``.
"""

from __future__ import annotations

import hashlib
import inspect
import sys
import threading
import uuid
from dataclasses import dataclass
from types import FunctionType, MethodType, ModuleType
from typing import Any, Callable, Protocol

__all__ = ["Candidate", "ForwardHotReload", "ForwardHotReloadAdapter", "KV_COMPATIBLE_ATTR"]

# A candidate module sets this to True to guarantee that its cached prefix K/V
# values are interchangeable with the baseline forward in both directions
# (after install and after restore, not merely matching layout and dtype). Any
# other value keeps the reset behaviour.
KV_COMPATIBLE_ATTR = "FORWARD_HOT_RELOAD_KV_COMPATIBLE"


class ForwardHotReloadAdapter(Protocol):
    """Explicit host-owned lifecycle for one stable eager core instance.

    All affected graphs, including outer wrappers and auxiliary graphs, must be
    retired before candidate resources can be released. Reset must invalidate
    prefix, recurrent and request-slot state. Its post-capture invocation must
    preserve addresses referenced by newly captured graphs. An adapter whose
    captured graph retains an open cache may provide ``reset_captured_state``
    to reset only warmup-mutated state; otherwise ``reset_state`` runs twice.
    Unsupported compiled or speculative modes must be rejected by
    ``check_supported`` before mutation.

    An adapter may define ``begin_install(kv_compatible=...)``; it is called
    first in ``install`` with whether the forward being installed declared
    ``FORWARD_HOT_RELOAD_KV_COMPATIBLE = True`` (for a restore: whether the
    active candidate did). A host that opted in may then keep the prefix cache
    instead of invalidating it, and report the outcome via ``install_report``.
    """

    core: object

    def check_supported(self) -> None:
        """Validate capabilities without GPU collectives or model mutation."""
        ...

    def retire_graphs(self) -> None:
        """Synchronously release every executable graph referencing the core."""
        ...

    def reset_state(self) -> None:
        """Clear experimental request state, preserving captured addresses."""
        ...

    def warmup_and_capture(self) -> None:
        """Warm up the installed forward and recapture all affected graphs."""
        ...


@dataclass(frozen=True)
class Candidate:
    """Immutable metadata; retaining it does not retain executable resources."""

    version: str
    sha256: str | None
    module_name: str | None


@dataclass
class _LoadedCandidate:
    descriptor: Candidate
    module: ModuleType
    forward: FunctionType
    prepare: Callable[[object], None] | None
    cleanup: Callable[[object], None] | None
    kv_compatible: bool = False

    def unregister(self) -> None:
        name = self.descriptor.module_name
        if sys.modules.get(name) is self.module:
            del sys.modules[name]

    def release(self) -> None:
        self.unregister()
        # Candidate functions retain their globals and scratch until cyclic garbage collection.
        # Drop later bindings first so finalizers can still use earlier imports.
        namespace = vars(self.module)
        for key in reversed(tuple(namespace)):
            namespace.pop(key, None)


_BASELINE = Candidate("baseline", None, None)
_MISSING = object()


def _entry(module: ModuleType, name: str, required: bool = False) -> FunctionType | None:
    function = vars(module).get(name)
    if function is None and not required and name not in vars(module):
        return None
    if (
        not isinstance(function, FunctionType)
        or inspect.iscoroutinefunction(function)
        or inspect.isgeneratorfunction(function)
        or inspect.isasyncgenfunction(function)
    ):
        raise ValueError(f"Candidate {name} must be a synchronous Python function")
    try:
        signature = inspect.signature(function)
        if name == "forward":
            signature.bind_partial(object())
        else:
            signature.bind(object())
    except TypeError as error:
        raise ValueError(f"Candidate {name} must accept core as its first argument") from error
    return function


def _load(source: bytes, expected_hash: str) -> _LoadedCandidate:
    if not isinstance(source, bytes):
        raise TypeError("Candidate source must be exact bytes")
    digest = hashlib.sha256(source).hexdigest()
    if digest != expected_hash:
        raise ValueError("Candidate source SHA-256 mismatch")
    name = f"_trtllm_forward_candidate_{digest}_{uuid.uuid4().hex}"
    # The code's filename names the source only, not this load: CuTe DSL records it in the IR of the
    # kernels the candidate traces, and the kernel cache (TRTLLM_CUTE_DSL_CACHE_DIR) keys on that IR, so
    # a per-load name made every reload of the same candidate compile its kernels again.
    filename = f"<_trtllm_forward_candidate_{digest}>"
    code = compile(source, filename, "exec", dont_inherit=True)
    module = ModuleType(name)
    module.__file__ = filename
    sys.modules[name] = module
    try:
        exec(code, vars(module))  # nosec B102
        forward = _entry(module, "forward", required=True)
        prepare = _entry(module, "prepare")
        cleanup = _entry(module, "cleanup")
        kv_compatible = vars(module).get(KV_COMPATIBLE_ATTR) is True
        return _LoadedCandidate(
            Candidate(digest, digest, name), module, forward, prepare, cleanup, kv_compatible
        )
    except BaseException:
        # Arbitrary trusted import failures must not leave a registered module.
        sys.modules.pop(name, None)
        raise


def _check_signature(
    baseline: inspect.Signature,
    replacement: inspect.Signature,
    *,
    prepend_self: bool = False,
) -> None:
    """Conservatively preserve baseline positional, keyword and variadic calls."""
    parameter = inspect.Parameter
    prefix = [object()] if prepend_self else []
    original = list(baseline.parameters.values())
    replacement_params = list(replacement.parameters.values())
    has_leading_varargs = bool(
        replacement_params and replacement_params[0].kind == parameter.VAR_POSITIONAL
    )
    bound_params = (
        replacement_params[1:] if (prepend_self and not has_leading_varargs) else replacement_params
    )
    replacement_kinds = {item.kind for item in bound_params}
    for item in original:
        if item.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            if item.kind not in replacement_kinds:
                raise ValueError("Candidate forward must preserve baseline variadic arguments")
    has_var_positional = any(item.kind == parameter.VAR_POSITIONAL for item in original)
    has_var_keyword = any(item.kind == parameter.VAR_KEYWORD for item in original)
    baseline_pos_or_kw_names = {
        item.name for item in original if item.kind == parameter.POSITIONAL_OR_KEYWORD
    }
    if prepend_self and replacement_params:
        first_param = replacement_params[0]
        if first_param.kind == parameter.POSITIONAL_OR_KEYWORD:
            baseline_kw_names = {
                item.name
                for item in original
                if item.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
            }
            if first_param.name in baseline_kw_names:
                raise ValueError(
                    "Candidate forward's first parameter collides with a baseline keyword argument"
                )
    if has_var_keyword or has_var_positional:
        replacement_pos_or_kw = [
            (index, item)
            for index, item in enumerate(bound_params)
            if item.kind == parameter.POSITIONAL_OR_KEYWORD
        ]
        baseline_kw_only_names = {
            item.name for item in original if item.kind == parameter.KEYWORD_ONLY
        }
        max_baseline_pos = sum(
            item.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            for item in original
        )
        for index, item in replacement_pos_or_kw:
            if item.name in baseline_pos_or_kw_names:
                continue
            can_pass_as_kw = has_var_keyword or item.name in baseline_kw_only_names
            can_pass_at_pos = index < max_baseline_pos or has_var_positional
            if can_pass_as_kw and can_pass_at_pos:
                probe_args = prefix + [object() for _ in range(index + 1)]
                try:
                    replacement.bind(*probe_args, **{item.name: object()})
                except TypeError as error:
                    raise ValueError(
                        "Candidate forward introduces a positional parameter that collides with keyword arguments"
                    ) from error
    for include_optional in (False, True):
        selected = [
            item
            for item in original
            if item.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
            and (include_optional or item.default is parameter.empty)
        ]
        positional = [item for item in selected if item.kind != parameter.KEYWORD_ONLY]
        keyword_only = [item for item in selected if item.kind == parameter.KEYWORD_ONLY]
        positional_only_count = sum(item.kind == parameter.POSITIONAL_ONLY for item in positional)
        for count in range(positional_only_count, len(positional) + 1):
            arguments = prefix + [object() for _ in positional[:count]]
            keywords = {item.name: object() for item in positional[count:] + keyword_only}
            try:
                replacement.bind(*arguments, **keywords)
            except TypeError as error:
                raise ValueError(
                    "Candidate forward is incompatible with baseline signature"
                ) from error


class ForwardHotReload:
    """Staged local runtime; the coordinator alone authorizes READY publication.

    Args:
        adapter: Host-installed adapter owning the core and its full graph/state
            lifecycle. Candidates must never supply their own safety adapter.

    After any installation failure the session remains FAILED and retains live
    resource references. Recovery requires restarting the worker group; there is
    no implicit rollback or automatic admission reopening.
    """

    def __init__(self, adapter: ForwardHotReloadAdapter) -> None:
        self._adapter = adapter
        self._core = adapter.core
        self._baseline_forward = getattr(self._core, "forward")
        if not callable(self._baseline_forward):
            raise TypeError("Adapter core.forward must be callable")
        self._original_attribute = vars(self._core).get("forward", _MISSING)
        self._baseline_signature = inspect.signature(self._baseline_forward)
        self._state_lock = threading.RLock()
        self._fenced = False
        # Fenced while READY/PREPARING on request: nothing was mid-change, so close may still release.
        self._closable_failure = False
        self._active: _LoadedCandidate | None = None
        self._pending: _LoadedCandidate | None = None
        self._pending_descriptor: Candidate | None = None
        self._active_version = "baseline"
        self._installed_version = "baseline"
        self._state = "READY"
        self._error: str | None = None
        self._capture_committed = False
        self._deferred_fence_error: str | None = None

    def _require(self, state: str) -> None:
        with self._state_lock:
            if self._fenced or self._state != state:
                raise RuntimeError(
                    f"Expected hot reload state {state}; current state is {self._state}"
                )

    def _transition(self, state: str) -> None:
        with self._state_lock:
            if self._fenced:
                raise RuntimeError(f"Hot reload is permanently FAILED: {self._error}")
            self._state = state

    def _check_supported(self) -> None:
        if self._adapter.core is not self._core:
            raise ValueError("Adapter core identity changed")
        self._adapter.check_supported()

    def prepare(self, source: bytes, sha256: str) -> Candidate:
        """Verify and import exact source bytes, without invoking lifecycle hooks.

        Args:
            source: Trusted single-file Python source bytes distributed by host.
            sha256: Lowercase hexadecimal SHA-256 of those exact bytes.

        A failure leaves the previous READY version executable. No candidate hook
        or adapter method in this stage may enter GPU collectives.
        """
        self._require("READY")
        self._check_supported()
        self._require("READY")
        loaded = _load(source, sha256)
        try:
            _check_signature(
                self._baseline_signature,
                inspect.signature(loaded.forward),
                prepend_self=True,
            )
            with self._state_lock:
                self._require("READY")
                self._pending = loaded
                self._pending_descriptor = loaded.descriptor
                self._transition("PREPARING")
        except BaseException:
            # A candidate exception can use module globals to format its message.
            loaded.unregister()
            raise
        return loaded.descriptor

    def prepare_restore(self) -> Candidate:
        """Stage the startup baseline for the same coordinated install protocol."""
        self._require("READY")
        self._check_supported()
        with self._state_lock:
            self._require("READY")
            self._pending_descriptor = _BASELINE
            self._transition("PREPARING")
        return _BASELINE

    def abort_prepare(self) -> None:
        """Discard a prepared candidate after any rank rejects preparation."""
        self._require("PREPARING")
        pending = self._pending
        if pending is not None:
            pending.release()
        with self._state_lock:
            self._require("PREPARING")
            self._pending = None
            self._pending_descriptor = None
            self._transition("READY")

    def commit_capture_entry(self) -> str | None:
        """Atomically order capture authorization against a concurrent host fence.

        Once committed, a concurrent fence keeps admission closed and records a
        deferred terminal error without transitioning out of CAPTURING until the
        agreed collective warmup finishes, preventing peers from stranding.
        """
        with self._state_lock:
            if self._fenced or self._state != "CAPTURING":
                return self._error or f"Hot reload cannot enter capture in state {self._state}"
            self._capture_committed = True
            return None

    def _finish_capture_commit(self) -> None:
        with self._state_lock:
            self._capture_committed = False
            deferred = self._deferred_fence_error
            if deferred is not None:
                self._deferred_fence_error = None
                self._state = "FAILED"
                raise RuntimeError(deferred)

    def install(self, *, before_warmup: Callable[[], None] | None = None) -> Candidate:
        """Retire graphs, bind staged code, prepare, reset and warm up/capture.

        Call only after all ranks successfully prepare. Completion deliberately
        leaves state CAPTURING; ``publish_ready`` requires all-rank consensus.
        Every error after entering this stage fences the runtime, including graph
        retirement or cleanup errors where mutation completion is uncertain.
        """
        with self._state_lock:
            self._require("PREPARING")
            descriptor = self._pending_descriptor
            # Whether the KV the installed forward wrote is in the format the
            # forward being installed reads: both must be baseline or declare
            # compatibility with it (a restore checks only the active one).
            kv_compatible = (self._active is None or self._active.kv_compatible) and (
                self._pending is None or self._pending.kv_compatible
            )
            self._transition("INSTALLING")
        try:
            begin_install = getattr(self._adapter, "begin_install", None)
            if begin_install is not None:
                begin_install(kv_compatible=kv_compatible)
                self._require("INSTALLING")
            self._adapter.retire_graphs()
            self._require("INSTALLING")
            if self._active is not None:
                if self._active.cleanup is not None:
                    self._active.cleanup(self._core)
                    self._require("INSTALLING")
                self._active.release()
                self._active = None
            self._note_install_step("cleaned")
            self._require("INSTALLING")
            if self._pending is None:
                if self._original_attribute is _MISSING:
                    if "forward" in vars(self._core):
                        delattr(self._core, "forward")
                else:
                    setattr(self._core, "forward", self._original_attribute)
            else:
                setattr(self._core, "forward", MethodType(self._pending.forward, self._core))
                self._active = self._pending
            self._pending = None
            self._installed_version = descriptor.version
            self._require("INSTALLING")
            self._note_install_step("bound")
            if self._active is not None and self._active.prepare is not None:
                self._active.prepare(self._core)
                self._require("INSTALLING")
            self._adapter.reset_state()
            self._require("INSTALLING")
            self._transition("CAPTURING")
            try:
                if before_warmup is not None:
                    before_warmup()
                self._adapter.warmup_and_capture()
            finally:
                self._finish_capture_commit()
            self._require("CAPTURING")
            # A captured graph may retain an open padding-dummy KV cache.
            # Hosts with such ownership can reset recurrent state without
            # clearing the prefix cache a second time.
            reset_captured = getattr(self._adapter, "reset_captured_state", None)
            if reset_captured is None:
                self._adapter.reset_state()
            else:
                reset_captured()
            self._require("CAPTURING")
        except BaseException as error:
            # Lifecycle callbacks execute arbitrary code; every failure fences.
            self.fail(f"{type(error).__name__}: {error}")
            raise
        return descriptor

    def _note_install_step(self, step: str) -> None:
        """Tell an adapter that times the install (``note_install_step``) that ``step`` finished."""
        note = getattr(self._adapter, "note_install_step", None)
        if note is not None:
            note(step)

    def publish_ready(self) -> dict[str, Any]:
        """Publish the installed version only after every rank captures safely."""
        with self._state_lock:
            self._require("CAPTURING")
            self._active_version = self._installed_version
            self._pending_descriptor = None
            self._transition("READY")
            return self.status()

    def can_close(self) -> bool:
        """Whether teardown may safely retire graphs and release candidate resources."""
        with self._state_lock:
            if self._capture_committed:
                return False
            return self._state in ("READY", "PREPARING", "CLOSED") or (
                self._state == "FAILED" and self._closable_failure
            )

    def close(self) -> None:
        """Retire graphs and candidate resources before host model/cache teardown.

        No recapture runs during close. Candidate cleanup must only release local
        resources and must not enter collectives. A runtime that failed mid-change retains
        its resources and requires process restart; close never attempts recovery.
        """
        with self._state_lock:
            if self._state == "CLOSED":
                return
            if self._state == "FAILED" and self._closable_failure:
                self._fenced = False
            elif self._state not in ("READY", "PREPARING"):
                raise RuntimeError(
                    f"Cannot close hot reload in state {self._state}; restart required"
                )
            self._transition("CLOSING")
        try:
            self._adapter.retire_graphs()
            self._require("CLOSING")
            if self._active is not None and self._active.cleanup is not None:
                self._active.cleanup(self._core)
                self._require("CLOSING")
            if self._original_attribute is _MISSING:
                if "forward" in vars(self._core):
                    delattr(self._core, "forward")
            else:
                setattr(self._core, "forward", self._original_attribute)
            self._require("CLOSING")
            if self._active is not None:
                self._active.release()
            if self._pending is not None:
                self._pending.release()
            with self._state_lock:
                self._require("CLOSING")
                self._active = None
                self._pending = None
                self._pending_descriptor = None
                self._active_version = "baseline"
                self._installed_version = "baseline"
                self._adapter = None
                self._core = None
                self._baseline_forward = None
                self._original_attribute = _MISSING
                self._baseline_signature = None
                self._transition("CLOSED")
        except BaseException as error:
            self.fail(f"{type(error).__name__}: {error}")
            raise

    def fail(self, error: str, *, release_on_close: bool = False) -> None:
        """Permanently fence, without waiting for any in-flight lifecycle callback.

        ``release_on_close``: a fence (timeout, coordinator, protocol error) that may hit one
        rank only. If it finds the runtime READY or PREPARING, nothing was mutated and no
        lifecycle step can run after it, so close still releases graphs and the candidate
        like its peers'.
        """
        with self._state_lock:
            if self._state == "CLOSED":
                return
            if not self._fenced:
                self._closable_failure = release_on_close and self._state in ("READY", "PREPARING")
            self._fenced = True
            if self._error is None:
                self._error = str(error)
            if self._state == "CAPTURING" and self._capture_committed:
                if self._deferred_fence_error is None:
                    self._deferred_fence_error = str(error)
                return
            self._state = "FAILED"

    def status(self) -> dict[str, Any]:
        """Return published and installed versions with the local stage/error and optional kv_cache report."""
        with self._state_lock:
            status: dict[str, Any] = {
                "state": "FAILED" if self._fenced else self._state,
                "active_version": self._active_version,
                "installed_version": self._installed_version,
                "pending_version": (
                    self._pending_descriptor.version
                    if self._pending_descriptor is not None
                    else None
                ),
                "error": self._error,
            }
            report = getattr(self._adapter, "install_report", None)
            report = report() if callable(report) else None
            if report is not None:
                status["kv_cache"] = report
            return status
