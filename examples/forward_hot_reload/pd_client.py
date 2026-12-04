# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinated persistent-forward experiments across independent P/D groups."""

import argparse
import hashlib
import importlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path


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


def _parallel(calls, timeout_s):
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
    Coordinator loss leaves groups HELD; there is no lease auto-resume.
    """
    if len(endpoints) < 2 or not all(callable(endpoint) for endpoint in endpoints.values()):
        raise ValueError("PD hot reload requires at least two worker-group endpoints")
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
    holders = []

    def hold(name, endpoint):
        result = endpoint("forward_hot_reload_hold", operation_id=operation_id)
        if result["state"] != "HELD" or result.get("transaction_id") != operation_id:
            raise RuntimeError("Worker did not acknowledge the held transaction")
        holders.append(name)
        return result

    try:
        _parallel(
            {
                name: lambda name=name, endpoint=endpoint: hold(name, endpoint)
                for name, endpoint in endpoints.items()
            },
            timeout_s,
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

        def fence(endpoint):
            try:
                endpoint("forward_hot_reload_fence", reason=reason)
                return None
            except BaseException as fence_error:
                return str(fence_error)

        try:
            failures = (
                _parallel(
                    {name: lambda name=name: fence(endpoints[name]) for name in holders},
                    timeout_s,
                )
                if holders
                else {}
            )
        except BaseException as fence_error:
            failures = {"coordinator": str(fence_error)}
        raise RuntimeError(
            f"{reason}; fence outcomes={failures}; ingress remains closed"
        ) from error
    ingress.resume()
    return dict(state="READY", operation_id=operation_id, versions=versions, groups=released)


def rpc_endpoint(connection_file, timeout_s=900):
    """Build a bounded RPC callable that keeps one client connection between calls.

    Creating an RPCClient waits about 0.4 s for its event loop and response reader, so a
    hot reload's hold, install, release and status would pay it inside the ingress pause.
    The kept client is dropped after any failed call (the next call connects afresh). A call
    made while another is still running (a fence or status during an install) gets its own
    client.
    """
    connection = json.loads(Path(connection_file).read_text())
    kept = []
    lock = threading.Lock()

    def connect():
        from tensorrt_llm.executor.rpc import RPCClient

        return RPCClient(
            connection["address"],
            hmac_key=bytes.fromhex(connection["hmac_key_hex"]),
            timeout=timeout_s,
        )

    def call(method, **kwargs):
        if not lock.acquire(blocking=False):
            client = connect()
            try:
                return getattr(client, method)(**kwargs).remote()
            finally:
                client.close()
        try:
            if not kept:
                kept.append(connect())
            client = kept[0]
            try:
                return getattr(client, method)(**kwargs).remote()
            except BaseException:
                kept.clear()
                client.close()
                raise
        finally:
            lock.release()

    return call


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
    result = reload_pd(
        {name: rpc_endpoint(path, args.timeout) for name, path in groups.items()},
        ingress,
        candidates if args.action == "install" else None,
        operation_id=args.operation_id,
        timeout_s=args.timeout,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
