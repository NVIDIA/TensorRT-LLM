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
"""Thread-safe KV round trip tables.

The executor thread creates, releases, lands and drops records; transport and listener threads only look
records up and change their state under the record's own lock. The table lock guards the dictionaries only
and is never held while a record lock is taken, so the two cannot deadlock.
"""

import collections
import threading
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

from .records import AwayRecord, GenReturnRecord


class CtxLedger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_rid: Dict[int, AwayRecord] = {}
        self._by_tag: Dict[int, int] = {}
        # Bumped on every record change.
        self._version = 0
        # Bumped only when blocks become away (a release that moved blocks).
        # The admission memoizes its no-hold probe results on this epoch (a return getting under way, the
        # other change that can turn one into a hold, is checked per record by the admission itself).
        self._away_epoch = 0
        self._events: Deque[Tuple[Any, ...]] = collections.deque()
        # Live records per conversation family (``AwayRecord.family``; None counts the records without one).
        self._families: collections.Counter = collections.Counter()

    def add(self, rec: AwayRecord) -> None:
        with self._lock:
            old = self._by_rid.get(rec.rid)
            if old is not None:
                self._by_tag.pop(old.tag, None)
                self._uncount(getattr(old, "family", None))
            self._by_rid[rec.rid] = rec
            self._families[getattr(rec, "family", None)] += 1
            self._by_tag[rec.tag] = rec.rid
            self._version += 1

    def get(self, rid: int) -> Optional[AwayRecord]:
        with self._lock:
            return self._by_rid.get(rid)

    def by_tag(self, tag: int) -> Optional[AwayRecord]:
        with self._lock:
            rid = self._by_tag.get(tag)
            return self._by_rid.get(rid) if rid is not None else None

    def remove(self, rid: int) -> Optional[AwayRecord]:
        with self._lock:
            rec = self._by_rid.pop(rid, None)
            if rec is not None:
                self._by_tag.pop(rec.tag, None)
                self._uncount(getattr(rec, "family", None))
                self._version += 1
            return rec

    def _uncount(self, family: Optional[str]) -> None:
        n = self._families[family] - 1
        if n > 0:
            self._families[family] = n
        else:
            del self._families[family]

    def families(self) -> Dict[Optional[str], int]:
        """A snapshot of the live records per conversation family (key None: records without a family)."""
        with self._lock:
            return dict(self._families)

    def records(self) -> List[AwayRecord]:
        """A snapshot of the records, in rid order (a deterministic order for the executor)."""
        with self._lock:
            return [self._by_rid[k] for k in sorted(self._by_rid)]

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_rid)

    def bump(self) -> None:
        with self._lock:
            self._version += 1

    def bump_away(self) -> None:
        with self._lock:
            self._version += 1
            self._away_epoch += 1

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def away_epoch(self) -> int:
        with self._lock:
            return self._away_epoch

    # ---- events from transport / listener threads to the executor ----
    def post(self, *event: Any) -> None:
        with self._lock:
            self._events.append(event)

    def drain_events(self) -> List[Tuple[Any, ...]]:
        with self._lock:
            out = list(self._events)
            self._events.clear()
        return out


class GenLedger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_rid: Dict[int, GenReturnRecord] = {}

    def add(self, rec: GenReturnRecord) -> None:
        with self._lock:
            self._by_rid[rec.rid] = rec

    def get(self, rid: int) -> Optional[GenReturnRecord]:
        with self._lock:
            return self._by_rid.get(rid)

    def remove(self, rid: int) -> Optional[GenReturnRecord]:
        with self._lock:
            return self._by_rid.pop(rid, None)

    def records(self) -> List[GenReturnRecord]:
        with self._lock:
            return [self._by_rid[k] for k in sorted(self._by_rid)]

    def __iter__(self) -> Iterator[GenReturnRecord]:
        return iter(self.records())

    def __len__(self) -> int:
        with self._lock:
            return len(self._by_rid)

    def answer(self, rid: int, ctx_rank: int, answer: Any) -> bool:
        """Record one context rank's answer; False when the request is unknown here."""
        with self._lock:
            rec = self._by_rid.get(rid)
            if rec is None:
                return False
            # The first answer of a rank stands; a later FENCED completes an earlier non-answer only.
            rec.answers.setdefault(ctx_rank, answer)
            return True
