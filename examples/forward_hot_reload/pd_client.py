# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinated persistent-forward experiments across independent P/D groups."""

import argparse
import hashlib
import importlib
import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable


class ExperimentIngress:
    """Admission owner for an exclusive in-process PD benchmark driver.

    Wrap every COMPLETE request in request(), including decode and completion.
    This gate cannot control an unrelated server/router process.
    """

    def __init__(self, timeout_s=300):
        if not 0 < timeout_s < 86400:
            raise ValueError("timeout_s must be between 0 and 86400")
        self.timeout_s = timeout_s
        self.closed = threading.Event()
        self._condition = threading.Condition()
        self._active = 0

    @contextmanager
    def request(self):
        with self._condition:
            if self.closed.is_set():
                raise RuntimeError("Experiment ingress is closed for hot reload")
            self._active += 1
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def quiesce(self):
        """Stop admission and wait for every admitted end-to-end P/D request."""
        deadline = time.monotonic() + self.timeout_s
        with self._condition:
            if self.closed.is_set():
                raise RuntimeError("Experiment ingress is already closed")
            self.closed.set()
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("PD requests have not drained; ingress stays closed")
                self._condition.wait(remaining)

    def resume(self):
        with self._condition:
            if self._active:
                raise RuntimeError("Cannot resume with requests still draining")
            self.closed.clear()


def _parallel(calls, timeout_s, *, on_cancel=None):
    """Bound coordinator waits; each RPC must also have its own timeout."""
    pool = ThreadPoolExecutor(max_workers=len(calls))
    futures = {pool.submit(call): name for name, call in calls.items()}
    try:
        # Let every call finish before raising one's failure: a hold that succeeds
        # after another group's hold failed must still be known, so it is fenced.
        done, late = wait(futures, timeout_s)
        if late:
            failed = [f.exception() for f in done if f.exception() is not None]
            raise TimeoutError(
                f"{len(late)} call(s) did not finish within {timeout_s} s"
                + (f"; first failure: {failed[0]!r}" if failed else "")
            )
        return {name: future.result() for future, name in futures.items()}
    finally:
        if on_cancel:
            for future, name in futures.items():
                if future.cancel():
                    cb = on_cancel.get(name)
                    if cb is not None:
                        cb()
        pool.shutdown(wait=False, cancel_futures=True)


def reload_pd(endpoints, ingress, candidates=None, *, operation_id=None, timeout_s=900):
    """Hold, install/restore, and release all P/D worker groups.

    Args:
        endpoints: name -> callable(method, **kwargs), for every P/D group.
        ingress: authoritative quiesce()/resume() owner. quiesce must stop
            admission AND finish outstanding end-to-end requests before return.
        candidates: name -> exact source bytes; None restores every baseline.
            Different P/D layouts may require different candidate bytes.
        operation_id: fresh transaction id; do not blindly retry failed transactions.
        timeout_s: per-phase coordinator bound; endpoints also need RPC timeouts.

    On any failure after hold begins, fence the endpoints that acknowledged
    this hold (never one another transaction holds) and leave ingress closed.
    Any group whose hold failed without a definitive worker refusal (for
    example, client timeout or transport error) is checked for ownership and,
    unless status confirms this transaction for fencing, reported under
    ``unresolved holds`` because its worker can still become ``HELD`` for the
    failed transaction and then needs a scoped fence.
    Coordinator loss leaves groups HELD; there is no lease auto-resume.
    """
    if len(endpoints) < 2 or not all(callable(endpoint) for endpoint in endpoints.values()):
        raise ValueError("PD hot reload requires at least two worker-group endpoints")
    if len({id(endpoint) for endpoint in endpoints.values()}) != len(endpoints):
        raise ValueError("PD hot reload endpoints must refer to distinct worker groups")
    rpc_addrs = [
        ep._connection.get("address")
        for ep in endpoints.values()
        if isinstance(getattr(ep, "_connection", None), dict) and ep._connection.get("address")
    ]
    if len(set(rpc_addrs)) != len(rpc_addrs):
        raise ValueError("PD hot reload endpoints must not share the same RPC address")
    if not 0 < timeout_s < 86400:
        raise ValueError("timeout_s must be between 0 and 86400")
    if not callable(getattr(ingress, "quiesce", None)) or not callable(
        getattr(ingress, "resume", None)
    ):
        raise ValueError("An authoritative ingress owner is required")
    if candidates is not None and (
        set(candidates) != set(endpoints)
        or not all(isinstance(src, bytes) for src in candidates.values())
    ):
        raise ValueError("Provide exact candidate bytes for every endpoint")
    operation_id = operation_id or uuid.uuid4().hex
    if not isinstance(operation_id, str) or not operation_id or len(operation_id) > 128:
        raise ValueError("operation_id must be a nonempty string of at most 128 characters")
    versions = {
        name: hashlib.sha256(candidates[name]).hexdigest() if candidates is not None else "baseline"
        for name in endpoints
    }
    # A P request must no longer be able to submit a late D half when gates close.
    ingress.quiesce()
    holders: set[str] = set()
    hold_rejected: set[str] = set()
    late_fence_outcomes: dict[str, str | None] = {}
    hold_lock = threading.Lock()
    aborted = threading.Event()
    abort_reason = [f"PD hot reload {operation_id} failed"]
    pd_logger = logging.getLogger(__name__)

    def _retain(endpoint: Callable[..., Any]) -> tuple[Callable[..., Any], Callable[[], None]]:
        retain = getattr(endpoint, "retain_cleanup", None)
        if callable(retain):
            handle = retain()
            return handle, handle.release
        return endpoint, lambda: None

    def _is_our_status(status: dict[str, Any]) -> bool:
        tx = status.get("transaction_id")
        return tx == operation_id or (
            tx is None
            and status.get("operation_id") == operation_id
            and status.get("control_phase") not in (None, "READY", "CLOSED")
        )

    def _send_fence(call: Callable[..., Any], fence_reason: str) -> Any:
        # Always send a single transaction-scoped fence; never retry unscoped on TypeError.
        return call(
            "forward_hot_reload_fence",
            reason=fence_reason,
            expected_transaction_id=operation_id,
        )

    def _record_late_fence(name: str, call: Callable[..., Any], fence_reason: str) -> None:
        outcome: str | None = None
        try:
            _send_fence(call, fence_reason)
        except BaseException as fence_error:
            outcome = f"{type(fence_error).__name__}: {fence_error}"
            pd_logger.warning(
                "PD hot reload late fence failed for group=%s transaction=%s: %s",
                name,
                operation_id,
                outcome,
            )
        with hold_lock:
            late_fence_outcomes[name] = outcome

    def hold(
        name: str,
        call: Callable[..., dict[str, Any]],
        release: Callable[[], None],
    ) -> dict[str, Any]:
        try:
            try:
                result = call("forward_hot_reload_hold", operation_id=operation_id)
            except BaseException as hold_error:
                if getattr(hold_error, "cause", None) is not None:
                    # Only a worker-originated error (e.g. RPCError carrying cause)
                    # proves the worker refused the hold; timeouts/transport errors
                    # stay unresolved and reach check_holder.
                    with hold_lock:
                        hold_rejected.add(name)
                if aborted.is_set():
                    try:
                        status = call("forward_hot_reload_status")
                        if isinstance(status, dict) and _is_our_status(status):
                            _record_late_fence(name, call, abort_reason[0])
                    except BaseException as status_error:
                        msg = (
                            f"late status recheck failed "
                            f"({type(status_error).__name__}: {status_error})"
                        )
                        pd_logger.warning(
                            "PD hot reload late hold recovery failed for group=%s transaction=%s: %s",
                            name,
                            operation_id,
                            msg,
                        )
                        with hold_lock:
                            late_fence_outcomes[name] = msg
                raise
            if result["state"] != "HELD" or result.get("transaction_id") != operation_id:
                with hold_lock:
                    if not aborted.is_set():
                        hold_rejected.add(name)
                raise RuntimeError("Worker did not acknowledge the held transaction")
            late_abort = False
            with hold_lock:
                if aborted.is_set():
                    late_abort = True
                else:
                    holders.add(name)
            if late_abort:
                _record_late_fence(name, call, abort_reason[0])
            return result
        finally:
            release()

    try:
        hold_leases = {name: _retain(endpoint) for name, endpoint in endpoints.items()}
        _parallel(
            {
                name: lambda name=name, call=call, release=release: hold(name, call, release)
                for name, (call, release) in hold_leases.items()
            },
            timeout_s,
            on_cancel={name: release for name, (_, release) in hold_leases.items()},
        )

        def install(name, endpoint):
            install_id = "install-" + hashlib.sha256(operation_id.encode()).hexdigest()
            kwargs = dict(operation_id=install_id, transaction_id=operation_id)
            if candidates is None:
                return endpoint("forward_hot_reload_restore", **kwargs)
            return endpoint(
                "forward_hot_reload_install",
                source=candidates[name],
                sha256=versions[name],
                **kwargs,
            )

        installed = _parallel(
            {
                name: lambda name=name, endpoint=endpoint: install(name, endpoint)
                for name, endpoint in endpoints.items()
            },
            timeout_s,
        )
        for name, result in installed.items():
            if (
                result["state"] != "HELD"
                or result.get("transaction_id") != operation_id
                or result["active_version"] != versions[name]
                or not result.get("ranks")
                or any(
                    rank["state"] != "READY" or rank["active_version"] != versions[name]
                    for rank in result["ranks"]
                )
            ):
                raise RuntimeError(f"{name} did not confirm its expected installed version")
        released = _parallel(
            {
                name: lambda name=name, endpoint=endpoint: endpoint(
                    "forward_hot_reload_release",
                    transaction_id=operation_id,
                    expected_version=versions[name],
                )
                for name, endpoint in endpoints.items()
            },
            timeout_s,
        )
        for name, result in released.items():
            if (
                result["state"] != "READY"
                or result.get("transaction_id") != operation_id
                or result["active_version"] != versions[name]
            ):
                raise RuntimeError(f"{name} did not acknowledge release")
    except BaseException as error:
        reason = f"PD hot reload {operation_id} failed: {type(error).__name__}: {error}"
        with hold_lock:
            abort_reason[0] = reason
            aborted.set()
            to_fence = set(holders)
            unconfirmed = [name for name in endpoints if name not in to_fence]

        fence_started = threading.Event()
        status_done: set[str] = set()
        status_outcomes: dict[str, str] = {}
        unresolved_holds: dict[str, str] = {}

        def fence(endpoint: Callable[..., Any]) -> str | None:
            try:
                _send_fence(endpoint, reason)
                return None
            except BaseException as fence_error:
                return f"{type(fence_error).__name__}: {fence_error}"

        def check_holder(name: str, call: Callable[..., Any], release: Callable[[], None]) -> bool:
            try:
                try:
                    status = call("forward_hot_reload_status")
                except BaseException as status_error:
                    with hold_lock:
                        status_done.add(name)
                        status_outcomes[name] = (
                            f"status check failed ({type(status_error).__name__}: {status_error})"
                        )
                        if name not in hold_rejected:
                            unresolved_holds[name] = (
                                f"transaction {operation_id} unresolved; {status_outcomes[name]}"
                            )
                    return False
                is_ours = isinstance(status, dict) and _is_our_status(status)
                late_fence = False
                with hold_lock:
                    status_done.add(name)
                    if is_ours:
                        if fence_started.is_set():
                            late_fence = True
                        else:
                            to_fence.add(name)
                    elif name not in hold_rejected:
                        # Neither READY nor a foreign snapshot rules out an in-flight server hold
                        # still waiting for the worker lock; do not fence, report unresolved.
                        st_state = status.get("state") if isinstance(status, dict) else None
                        st_tx = status.get("transaction_id") if isinstance(status, dict) else None
                        unresolved_holds[name] = (
                            f"transaction {operation_id} unresolved (in-flight hold not definitively "
                            f"rejected; observed state={st_state!r}, tx={st_tx!r})"
                        )
                if late_fence:
                    _record_late_fence(name, call, reason)
                return is_ours
            finally:
                release()

        if unconfirmed:
            check_leases = {name: _retain(endpoints[name]) for name in unconfirmed}
            try:
                _parallel(
                    {
                        name: lambda name=name, call=call, release=release: check_holder(
                            name, call, release
                        )
                        for name, (call, release) in check_leases.items()
                    },
                    min(timeout_s, 30.0),
                    on_cancel={name: release for name, (_, release) in check_leases.items()},
                )
            except BaseException:
                pass

        with hold_lock:
            fence_started.set()
            fence_targets = sorted(to_fence)
            for name in unconfirmed:
                if name not in status_done and name not in to_fence:
                    status_outcomes.setdefault(
                        name, "status check timed out; background fence armed"
                    )
                    if name not in hold_rejected:
                        unresolved_holds.setdefault(
                            name,
                            f"transaction {operation_id} unresolved; status check timed out",
                        )

        group_fence_outcomes: dict[str, str | None] = {}
        batch_error: str | None = None
        if fence_targets:

            def _record_group_fence(name: str) -> str | None:
                outcome = fence(endpoints[name])
                with hold_lock:
                    group_fence_outcomes[name] = outcome
                return outcome

            try:
                _parallel(
                    {name: lambda name=name: _record_group_fence(name) for name in fence_targets},
                    timeout_s,
                )
            except BaseException as fence_error:
                batch_error = f"{type(fence_error).__name__}: {fence_error}"
        with hold_lock:
            reported_outcomes = {**status_outcomes, **group_fence_outcomes, **late_fence_outcomes}
            unresolved_snapshot = dict(unresolved_holds)
        parts = [f"{reason}", f"fence outcomes={reported_outcomes}"]
        if batch_error is not None:
            parts.append(f"fence batch error={batch_error}")
        if unresolved_snapshot:
            parts.append(f"unresolved holds={unresolved_snapshot}")
        parts.append("ingress remains closed")
        raise RuntimeError("; ".join(parts)) from error
    ingress.resume()
    return dict(state="READY", operation_id=operation_id, versions=versions, groups=released)


class _RpcEndpoint:
    """Callable RPC endpoint that keeps one client connection and supports explicit close()."""

    def __init__(self, connection_file: str | Path, timeout_s: float = 900) -> None:
        data = json.loads(Path(connection_file).read_text())
        if not isinstance(data, dict):
            raise ValueError("Connection descriptor must be a JSON object")
        addr = data.get("address")
        key_hex = data.get("hmac_key_hex")
        if (
            not isinstance(addr, str)
            or not addr.startswith("ipc://")
            or not addr.removeprefix("ipc://").strip()
        ):
            raise ValueError("Connection descriptor requires a non-empty local 'ipc://' address")
        if not isinstance(key_hex, str) or not key_hex.strip():
            raise ValueError("Connection descriptor requires a non-empty 'hmac_key_hex'")
        try:
            hmac_key = bytes.fromhex(key_hex)
        except ValueError as exc:
            raise ValueError("Connection descriptor 'hmac_key_hex' must be valid hex") from exc
        if len(hmac_key) != 32:
            raise ValueError(
                f"Connection descriptor 'hmac_key_hex' must decode to 32 bytes, got {len(hmac_key)}"
            )
        self._connection = data
        self._hmac_key = hmac_key
        self._timeout_s = timeout_s
        self._kept: list[Any] = []
        self._closed = False
        self._lock = threading.Lock()

    def _connect(self) -> Any:
        from tensorrt_llm.executor.rpc import RPCClient

        return RPCClient(
            self._connection["address"],
            hmac_key=self._hmac_key,
            timeout=self._timeout_s,
        )

    def _invoke(self, method: str, kwargs: dict[str, Any], *, allow_closed: bool) -> Any:
        with self._lock:
            closed = self._closed
            if closed and not allow_closed:
                raise RuntimeError("RPC endpoint is closed")
            client = None if closed else (self._kept.pop() if self._kept else None)
        if client is None:
            client = self._connect()
        try:
            result = getattr(client, method)(**kwargs).remote()
        except BaseException:
            client.close()
            raise
        keep = False
        if not closed:
            with self._lock:
                if not self._closed and not self._kept:
                    self._kept.append(client)
                    keep = True
        if not keep:
            client.close()
        return result

    def __call__(self, method: str, **kwargs: Any) -> Any:
        return self._invoke(method, kwargs, allow_closed=False)

    def retain_cleanup(self) -> Callable[..., Any]:
        """Lease a cleanup handle usable by an in-flight callback even after close()."""
        with self._lock:
            if self._closed:
                raise RuntimeError("RPC endpoint is closed")
        released = False

        def call(method: str, **kwargs: Any) -> Any:
            with self._lock:
                if released:
                    raise RuntimeError("RPC cleanup handle is released")
            return self._invoke(method, kwargs, allow_closed=True)

        def release() -> None:
            nonlocal released
            with self._lock:
                released = True

        call.release = release
        return call

    def close(self) -> None:
        with self._lock:
            self._closed = True
            clients = self._kept[:]
            self._kept.clear()
        for client in clients:
            client.close()

    def __enter__(self) -> "_RpcEndpoint":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def rpc_endpoint(connection_file: str | Path, timeout_s: float = 900) -> _RpcEndpoint:
    """Build a bounded RPC callable that keeps one client connection between calls.

    Call ``endpoint.close()`` (or use it as a context manager) when done.
    """
    return _RpcEndpoint(connection_file, timeout_s=timeout_s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["install", "restore"])
    parser.add_argument("--group", action="append", required=True, metavar="NAME=CONNECTION_JSON")
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME=SOURCE_PY")
    parser.add_argument(
        "--ingress", required=True, help="module:factory for the actual frontend admission owner"
    )
    parser.add_argument("--operation-id")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    def pairs(items):
        result = {}
        for item in items:
            name, separator, path = item.partition("=")
            if not separator or not name or not path or name in result:
                parser.error("Expected unique NAME=PATH entries")
            result[name] = path
        return result

    groups, paths = pairs(args.group), pairs(args.candidate)
    module_name, separator, factory_name = args.ingress.partition(":")
    if not separator or not module_name or not factory_name:
        parser.error("--ingress must be module:factory")
    ingress = getattr(importlib.import_module(module_name), factory_name)()
    candidates = {name: Path(path).read_bytes() for name, path in paths.items()}
    if args.action == "restore" and candidates:
        parser.error("restore does not accept candidates")
    with ExitStack() as stack:
        endpoints = {
            name: stack.enter_context(rpc_endpoint(path, args.timeout))
            for name, path in groups.items()
        }
        result = reload_pd(
            endpoints,
            ingress,
            candidates if args.action == "install" else None,
            operation_id=args.operation_id,
            timeout_s=args.timeout,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
