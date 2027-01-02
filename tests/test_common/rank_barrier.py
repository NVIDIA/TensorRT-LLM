# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded in-process multi-rank communicator simulator for CPU collective unit tests."""

from __future__ import annotations

import threading
from typing import Callable


class _FakeWork:
    def wait(self) -> None:
        return None


class _FakePgBackend:
    def __init__(self, comm: "BoundedGroupComm") -> None:
        self._comm = comm

    def allreduce(self, tensors) -> _FakeWork:
        for tensor in tensors:
            total = self._comm.allreduce(int(tensor.item()))
            tensor.fill_(total)
        return _FakeWork()


class BoundedGroupComm:
    """In-process rank-synchronized communicator supporting both MPI and ProcessGroup APIs."""

    def __init__(self, size: int, *, timeout: float = 5.0) -> None:
        self._size = size
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(size, timeout=timeout)
        self._values: list[int] = []
        self._objs: list[object] = []
        self._result = 0
        self._gather_result: list[object] = []
        self._backend = _FakePgBackend(self)
        self.allreduce_calls = 0
        self.free_calls = 0
        self.freed = False

    def Get_size(self) -> int:  # noqa: N802
        return self._size

    def size(self) -> int:
        return self._size

    def _get_backend(self, device) -> _FakePgBackend:
        del device
        return self._backend

    def Free(self) -> None:  # noqa: N802
        with self._lock:
            self.free_calls += 1
            if self.free_calls >= self._size:
                self.freed = True

    def abort(self) -> None:
        self._barrier.abort()

    def allreduce(self, value: int) -> int:
        with self._lock:
            if self.freed:
                raise RuntimeError("MPI communicator used after Free()")
            self._values.append(int(value))
            self.allreduce_calls += 1
        idx = self._barrier.wait()
        if idx == 0:
            self._result = sum(self._values)
            self._values.clear()
        self._barrier.wait()
        return self._result

    def allgather(self, obj: object) -> list[object]:
        with self._lock:
            self._objs.append(obj)
        idx = self._barrier.wait()
        if idx == 0:
            self._gather_result = list(self._objs)
            self._objs.clear()
        self._barrier.wait()
        return list(self._gather_result)

    def allgather_ordered(self, rank: int, obj: object) -> list[object]:
        with self._lock:
            self._objs.append((rank, obj))
        idx = self._barrier.wait()
        if idx == 0:
            self._gather_result = [v for _, v in sorted(self._objs, key=lambda item: item[0])]
            self._objs.clear()
        self._barrier.wait()
        return list(self._gather_result)


class _FakeMpiGroup:
    def __init__(self, ranks: tuple[int, ...]) -> None:
        self.ranks = ranks

    def Incl(self, ranks) -> "_FakeMpiGroup":  # noqa: N802
        return _FakeMpiGroup(tuple(ranks))

    def Free(self) -> None:  # noqa: N802
        return None


class BoundedMpiParent:
    """In-process parent MPI communicator supporting TP-scoped ``Create_group``."""

    def __init__(self, world_size: int, *, timeout: float = 5.0) -> None:
        self._world_size = world_size
        self._timeout = timeout
        self._lock = threading.Lock()
        self._pending: dict[tuple[int, ...], tuple[BoundedGroupComm, int]] = {}
        self._all_comms: list[BoundedGroupComm] = []
        self.created_groups: list[tuple[int, ...]] = []
        self._world_comm = BoundedGroupComm(world_size, timeout=timeout)

    def Get_size(self) -> int:  # noqa: N802
        return self._world_size

    def Get_group(self) -> _FakeMpiGroup:  # noqa: N802
        return _FakeMpiGroup(tuple(range(self._world_size)))

    def Create_group(self, group: _FakeMpiGroup) -> BoundedGroupComm:  # noqa: N802
        key = tuple(group.ranks)
        with self._lock:
            self.created_groups.append(key)
            entry = self._pending.get(key)
            if entry is None:
                comm = BoundedGroupComm(len(key), timeout=self._timeout)
                self._all_comms.append(comm)
                remaining = len(key) - 1
            else:
                comm, remaining = entry
                remaining -= 1
            if remaining > 0:
                self._pending[key] = (comm, remaining)
            else:
                self._pending.pop(key, None)
            return comm

    def allgather(self, obj: object) -> list[object]:
        return self._world_comm.allgather(obj)

    @property
    def free_calls(self) -> int:
        with self._lock:
            return sum(comm.free_calls for comm in self._all_comms)

    def Split(self, color, key):  # noqa: N802
        raise AssertionError(f"parent-wide MPI Split(color={color}, key={key}) must not be called")

    def abort(self) -> None:
        self._world_comm.abort()
        with self._lock:
            comms = list(self._all_comms)
        for comm in comms:
            comm.abort()


class FullWorldMpiParent:
    """In-process full-world MPI communicator supporting per-thread ``Get_rank`` and ``allreduce``."""

    def __init__(
        self, world_size: int, *, timeout: float = 5.0, forbid_create_group: bool = True
    ) -> None:
        self._world_size = world_size
        self._group = BoundedGroupComm(world_size, timeout=timeout)
        self._rank_tls = threading.local()
        self._forbid_create_group = forbid_create_group
        self.create_group_calls = 0

    def set_rank(self, rank: int) -> None:
        self._rank_tls.rank = rank

    def Get_size(self) -> int:  # noqa: N802
        return self._world_size

    def Get_rank(self) -> int:  # noqa: N802
        return self._rank_tls.rank

    def Get_group(self) -> _FakeMpiGroup:  # noqa: N802
        return _FakeMpiGroup(tuple(range(self._world_size)))

    def allreduce(self, value: int) -> int:
        return self._group.allreduce(value)

    def Free(self) -> None:  # noqa: N802
        self._group.Free()

    @property
    def allreduce_calls(self) -> int:
        return self._group.allreduce_calls

    @property
    def free_calls(self) -> int:
        return self._group.free_calls

    def Create_group(self, group: _FakeMpiGroup) -> BoundedGroupComm:  # noqa: N802
        self.create_group_calls += 1
        if self._forbid_create_group:
            raise AssertionError(f"full-world TP must borrow parent comm, got {group.ranks}")
        return self._group

    def abort(self) -> None:
        self._group.abort()


class HomogeneousMpiParent:
    """Single-process MPI parent whose ``Create_group`` mirrors this rank's vote across the group."""

    def __init__(self, world_size: int = 16) -> None:
        self._world_size = world_size

    def Get_size(self) -> int:  # noqa: N802
        return self._world_size

    def Get_group(self) -> _FakeMpiGroup:  # noqa: N802
        return _FakeMpiGroup(tuple(range(self._world_size)))

    def Create_group(self, group: _FakeMpiGroup):  # noqa: N802
        size = len(group.ranks)

        class _Comm:
            def Get_size(self) -> int:  # noqa: N802
                return size

            def allreduce(self, value: int) -> int:
                return int(value) * size

            def Free(self) -> None:  # noqa: N802
                return None

        return _Comm()


def run_ranks(
    fns: list[Callable[[], object]],
    *,
    on_error: Callable[[], None] | None = None,
    timeout: float = 15.0,
    allow_errors: bool = False,
):
    """Run one callable per simulated rank in bounded daemon threads.

    Aborts barriers immediately on any exception or timeout and asserts every worker exits.
    """
    out: list[object] = [None] * len(fns)
    errs: list[BaseException | None] = [None] * len(fns)

    def _worker(idx: int, fn: Callable[[], object]) -> None:
        try:
            out[idx] = fn()
        except BaseException as exc:  # noqa: BLE001
            errs[idx] = exc
            if on_error is not None and not allow_errors:
                on_error()

    threads = [
        threading.Thread(target=_worker, args=(i, fn), daemon=True) for i, fn in enumerate(fns)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    if any(t.is_alive() for t in threads):
        if on_error is not None:
            on_error()
        for t in threads:
            t.join(timeout=5.0)
    assert not any(t.is_alive() for t in threads), "rank worker thread did not terminate"
    if allow_errors:
        return out, errs
    raised = [e for e in errs if e is not None]
    assert not raised, raised
    return out
