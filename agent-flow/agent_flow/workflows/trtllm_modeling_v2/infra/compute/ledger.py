# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The jobs one acceptance submits, kept so that a restart finds each again instead of resubmitting.

``trtllm-modeling-v2 accept`` measures one commit on sessions it does not own. When the
process that submitted a job dies (a dropped login, a rebooted host), the job goes on in
its spool. A restart in the same evidence directory must find that job, not queue a second
one behind it.

A :class:`JobLedger` gives that by making what a check submits the same on every attempt.
Inside :meth:`JobLedger.scope` (one per check, by its key), every name a check would draw
at random -- a report's token, a model-cores directory, a reads directory, a job's name and
token -- comes from :func:`name` instead: the next of a sequence fixed by the evidence
directory, the scope and its position. A restarted check asks for the same names in the
same order, so its commands are the same text, and its n-th job is the n-th of the scope
(:meth:`JobLedger.entry`). The spool executor records each job there before queuing it and,
finding one recorded, waits for that job instead of queuing another
(``executor.SpoolCommandExecutor``). A record it cannot match to a job of the spool is
:class:`JobUnknown`: nothing is submitted in its place.

Outside a scope nothing changes: names are random and no job is recorded.
"""

from __future__ import annotations

import contextlib
import hashlib
import re
import threading
from pathlib import Path
from typing import Iterator

from .spoolctl import SpoolError

#: The evidence directory's subdirectory that holds the records.
JOBS_DIRNAME = "jobs"

_active = threading.local()


class JobUnknown(SpoolError):
    """A recorded job cannot be found in its spool as recorded. Nothing is submitted in its place."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"job state unknown, nothing resubmitted: {detail}")


class JobLedger:
    """The jobs one acceptance submits, each recorded in ``directory`` before it is queued."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve()
        self._scope = ""
        self._names = 0
        self._jobs = 0

    @contextlib.contextmanager
    def scope(self, label: str) -> Iterator[JobLedger]:
        """Number the names and jobs of this thread's commands from the start of ``label``."""
        saved = (self._scope, self._names, self._jobs, getattr(_active, "ledger", None))
        full = f"{self._scope}:{label}" if self._scope else label
        self._scope, self._names, self._jobs = full, 0, 0
        _active.ledger = self
        try:
            yield self
        finally:
            self._scope, self._names, self._jobs, _active.ledger = saved

    def name(self, length: int) -> str:
        """The next name of the scope: the same, in the same order, on every attempt."""
        self._names += 1
        seed = f"{self.directory}\0{self._scope}\0{self._names}"
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:length]

    def entry(self) -> Path:
        """Where the scope's next job is recorded."""
        self._jobs += 1
        return self.job_path(self._jobs)

    def job_path(self, index: int) -> Path:
        """The path of a job in this scope without advancing its sequence."""
        tag = hashlib.sha256(self._scope.encode("utf-8")).hexdigest()[:8]
        readable = re.sub(r"[^A-Za-z0-9._-]+", "_", self._scope)[:60]
        return self.directory / f"{readable}.{tag}.{index:03d}.json"


def active() -> JobLedger | None:
    """The ledger whose scope this thread is in; ``None`` outside one."""
    return getattr(_active, "ledger", None)


def name(length: int) -> str | None:
    """The active scope's next name (:meth:`JobLedger.name`); ``None`` outside a scope."""
    ledger = active()
    return ledger.name(length) if ledger is not None else None


__all__ = ["JOBS_DIRNAME", "JobLedger", "JobUnknown", "active", "name"]
