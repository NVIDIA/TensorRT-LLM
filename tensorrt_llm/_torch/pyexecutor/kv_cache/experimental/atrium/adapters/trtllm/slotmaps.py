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
"""Per-slot bookkeeping of a rank's FA pages in arrays.

The pool thread kept it in dicts and walked them page by page in Python (a demotion of a 4,000-block run: the move's
check, its guard, the drop, the hold's release -- each a loop over the run), holding the interpreter lock for many
milliseconds at a time while the executor thread waited for it. Here the bulk operations are numpy over arrays indexed
by slot; the dict-like reads (``get``, ``in``, iteration, ``len``) stay for the rare per-slot paths and the tests.

- ``SlotHolds``: slot -> the (hold id, ordinal) entries keeping it. The first entry of a slot lives in two arrays;
  further entries (a page the reuse tree shares between holds, ctx only) in a dict, promoted when the first goes.
- ``SlotMap``: slot -> one int (the offer's unit index, a tombstone's barrier id); -1 = none.
- ``SlotCount``: slot -> a count (this rank's moves in flight reading the page).
- ``PendingSlots``: slot -> the (request, ordinal) entries of running requests (claimed / prefilling, no hold yet).
- ``LentPages``: slot -> the tag of a page lent outside the reuse tree to a unit pulled into a ctx GPU (ctx VRAM pool).
"""

from typing import Dict, List, Tuple

import numpy as np

__all__ = ["LentPages", "PendingSlots", "SlotCount", "SlotHolds", "SlotMap"]


def _arr(slots) -> np.ndarray:
    return np.asarray(slots, np.int64).reshape(-1)


class _Grow:
    _arrays: Tuple[str, ...] = ()
    _fill: Tuple[int, ...] = ()

    def _ensure(self, top: int) -> None:
        """Arrays long enough for slot ``top - 1``."""
        n = getattr(self, self._arrays[0]).size
        if top <= n:
            return
        m = max(int(top), 2 * n, 1024)
        for name, fill in zip(self._arrays, self._fill):
            a = getattr(self, name)
            b = np.full(m, fill, a.dtype)
            b[:n] = a
            setattr(self, name, b)

    def _inside(self, s: np.ndarray) -> np.ndarray:
        n = getattr(self, self._arrays[0]).size
        return (s >= 0) & (s < n)


class SlotHolds(_Grow):
    _arrays = ("_hid", "_ord")
    _fill = (-1, -1)

    def __init__(self, n: int = 0):
        self._hid = np.full(max(int(n), 1024), -1, np.int64)
        self._ord = np.full(max(int(n), 1024), -1, np.int64)
        self._more: Dict[int, List[Tuple[int, int]]] = {}

    # ---------------------------------------------------------------- bulk
    def add(self, hid: int, slots, ords) -> None:
        """Hold ``hid`` keeps ``slots[k]`` as its ordinal ``ords[k]``."""
        s, o = _arr(slots), _arr(ords)
        if not s.size:
            return
        self._ensure(int(s.max()) + 1)
        free = self._hid[s] < 0
        if free.all() and np.unique(s).size == s.size:
            self._hid[s] = hid
            self._ord[s] = o
            return
        # shared pages (the reuse tree shares a prefix's pages between requests) or a slot twice: the first entry of
        # each free slot vectorized, only the others one by one (a claim of a long shared prefix was 10k slots in a
        # Python loop on the executor thread)
        _, first = np.unique(s, return_index=True)
        prim = np.zeros(s.size, bool)
        prim[first] = True
        prim &= free
        self._hid[s[prim]] = hid
        self._ord[s[prim]] = o[prim]
        for sl, i in zip(s[~prim].tolist(), o[~prim].tolist()):
            self._more.setdefault(sl, []).append((hid, i))

    def remove(self, hid: int, slots, ords) -> None:
        """The entries (hid, ords[k]) at slots[k] go (absent ones are ignored)."""
        s, o = _arr(slots), _arr(ords)
        if not s.size:
            return
        ins = self._inside(s)
        s, o = s[ins], o[ins]
        prim = (self._hid[s] == hid) & (self._ord[s] == o)
        ps = s[prim]
        self._hid[ps] = -1
        self._ord[ps] = -1
        if not self._more:
            return
        for sl in self._in_more(ps).tolist():
            self._promote(sl)
        for sl, i in zip(s[~prim].tolist(), o[~prim].tolist()):
            lst = self._more.get(sl)
            if lst is not None:
                try:
                    lst.remove((hid, i))
                except ValueError:
                    pass
                if not lst:
                    del self._more[sl]

    def remove_hold(self, hid: int, slots) -> None:
        """Every entry of hold ``hid`` at ``slots`` goes."""
        s = _arr(slots)
        if not s.size:
            return
        s = s[self._inside(s)]
        ps = s[self._hid[s] == hid]
        self._hid[ps] = -1
        self._ord[ps] = -1
        if not self._more:
            return
        for sl in self._in_more(s).tolist():  # its further entries first: none of them is promoted
            lst = self._more.get(sl)
            if lst is None:
                continue
            lst[:] = [e for e in lst if e[0] != hid]
            if not lst:
                del self._more[sl]
        for sl in self._in_more(ps).tolist():
            self._promote(sl)

    def _in_more(self, s: np.ndarray) -> np.ndarray:
        """The distinct slots of ``s`` with further entries (vectorized over s: no Python step per slot of s)."""
        if not self._more or not s.size:
            return np.zeros(0, np.int64)
        keys = np.fromiter(self._more.keys(), np.int64, len(self._more))
        return np.unique(s[np.isin(s, keys)])

    def _promote(self, sl: int) -> None:
        lst = self._more.get(sl)
        if lst and self._hid[sl] < 0:
            self._hid[sl], self._ord[sl] = lst.pop(0)
            if not lst:
                del self._more[sl]

    def held(self, slots) -> np.ndarray:
        """Whether some hold keeps each slot."""
        s = _arr(slots)
        out = np.zeros(s.size, bool)
        ins = self._inside(s)
        out[ins] = self._hid[s[ins]] >= 0
        return out

    def first(self, slots) -> Tuple[np.ndarray, np.ndarray]:
        """(hold id, ordinal) of each slot's first entry (-1 when none)."""
        s = _arr(slots)
        h = np.full(s.size, -1, np.int64)
        o = np.full(s.size, -1, np.int64)
        ins = self._inside(s)
        h[ins], o[ins] = self._hid[s[ins]], self._ord[s[ins]]
        return h, o

    def shared(self, slots) -> np.ndarray:
        """Slots among ``slots`` with more than one entry."""
        if not self._more:
            return np.zeros(0, np.int64)
        s = _arr(slots)
        keys = np.fromiter(self._more.keys(), np.int64, len(self._more))
        return s[np.isin(s, keys)]

    # ---------------------------------------------------------------- dict-like reads
    def entries(self, sl: int) -> List[Tuple[int, int]]:
        sl = int(sl)
        if sl < 0 or sl >= self._hid.size or self._hid[sl] < 0:
            return []
        return [(int(self._hid[sl]), int(self._ord[sl]))] + list(self._more.get(sl, ()))

    def get(self, sl: int, default=None):
        e = self.entries(sl)
        return e if e else default

    def __getitem__(self, sl: int) -> List[Tuple[int, int]]:
        return self.entries(sl)

    def __contains__(self, sl) -> bool:
        return bool(self.entries(sl))

    def __iter__(self):
        return iter(np.flatnonzero(self._hid >= 0).tolist())

    def __len__(self) -> int:
        return int(np.count_nonzero(self._hid >= 0))

    def __bool__(self) -> bool:
        return bool((self._hid >= 0).any())

    def clear(self) -> None:
        self._hid[:] = -1
        self._ord[:] = -1
        self._more.clear()


class SlotMap(_Grow):
    _arrays = ("_v",)
    _fill = (-1,)

    def __init__(self, n: int = 0):
        self._v = np.full(max(int(n), 1024), -1, np.int64)
        self._n = 0

    def set(self, slots, values) -> None:
        s = _arr(slots)
        if not s.size:
            return
        self._ensure(int(s.max()) + 1)
        u = np.unique(s)
        before = int(np.count_nonzero(self._v[u] >= 0))
        self._v[s] = values
        self._n += int(np.count_nonzero(self._v[u] >= 0)) - before

    def values(self, slots) -> np.ndarray:
        s = _arr(slots)
        out = np.full(s.size, -1, np.int64)
        ins = self._inside(s)
        out[ins] = self._v[s[ins]]
        return out

    def has(self, slots) -> np.ndarray:
        return self.values(slots) >= 0

    def unset(self, slots) -> None:
        s = _arr(slots)
        if not s.size or not self._n:
            return
        u = np.unique(s[self._inside(s)])
        self._n -= int(np.count_nonzero(self._v[u] >= 0))
        self._v[u] = -1

    def unset_where(self, keep) -> None:
        """Slots whose value ``keep(values)`` is False go (vectorized filter over every set slot)."""
        idx = np.flatnonzero(self._v >= 0)
        if idx.size:
            drop = idx[~keep(self._v[idx])]
            self._v[drop] = -1
            self._n -= int(drop.size)

    # dict-like
    def get(self, sl, default=None):
        sl = int(sl)
        if 0 <= sl < self._v.size and self._v[sl] >= 0:
            return int(self._v[sl])
        return default

    def pop(self, sl, default=None):
        v = self.get(sl, default)
        if 0 <= int(sl) < self._v.size and self._v[int(sl)] >= 0:
            self._v[int(sl)] = -1
            self._n -= 1
        return v

    def __setitem__(self, sl, v) -> None:
        self.set([int(sl)], [int(v)])

    def __getitem__(self, sl) -> int:
        v = self.get(sl)
        if v is None:
            raise KeyError(sl)
        return v

    def __delitem__(self, sl) -> None:
        if self.get(sl) is None:
            raise KeyError(sl)
        self.pop(sl)

    def __contains__(self, sl) -> bool:
        return self.get(sl) is not None

    def __iter__(self):
        return iter(np.flatnonzero(self._v >= 0).tolist())

    def items(self):
        idx = np.flatnonzero(self._v >= 0)
        return list(zip(idx.tolist(), self._v[idx].tolist()))

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    def clear(self) -> None:
        self._v[:] = -1
        self._n = 0


class SlotCount(_Grow):
    _arrays = ("_c",)
    _fill = (0,)

    def __init__(self, n: int = 0):
        self._c = np.zeros(max(int(n), 1024), np.int32)
        self._n = 0

    def add(self, slots, k: int) -> None:
        s = _arr(slots)
        if not s.size:
            return
        self._ensure(int(s.max()) + 1)
        u, cnt = np.unique(s, return_counts=True)
        before = int(np.count_nonzero(self._c[u]))
        self._c[u] = np.maximum(self._c[u] + int(k) * cnt.astype(np.int32), 0)
        self._n += int(np.count_nonzero(self._c[u])) - before

    def any(self, slots) -> np.ndarray:
        s = _arr(slots)
        out = np.zeros(s.size, bool)
        ins = self._inside(s)
        out[ins] = self._c[s[ins]] > 0
        return out

    def get(self, sl, default=0):
        sl = int(sl)
        return int(self._c[sl]) if 0 <= sl < self._c.size and self._c[sl] > 0 else default

    def __getitem__(self, sl) -> int:
        return self.get(sl, 0)

    def __contains__(self, sl) -> bool:
        return self.get(sl, 0) > 0

    def __iter__(self):
        return iter(np.flatnonzero(self._c > 0).tolist())

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    def clear(self) -> None:
        self._c[:] = 0
        self._n = 0


class PendingSlots:
    """slot -> the (request, index) entries of running requests whose pages include it (claimed / prefilling, no hold
    yet), over ``SlotHolds`` with an integer id per request."""

    def __init__(self):
        self._h = SlotHolds()
        self._obj: Dict[int, object] = {}
        self._ids: Dict[int, int] = {}  # id(request) -> its id here
        self._seq = 0

    def add(self, st, fa, start: int = 0) -> None:
        """Request st's slots ``fa`` are its indices start, start + 1, ... (in pieces: one call per piece)."""
        pid = self._ids.get(id(st))
        if pid is None:
            self._seq += 1
            pid = self._ids[id(st)] = self._seq
            self._obj[pid] = st
        s = _arr(fa)
        self._h.add(pid, s, np.arange(int(start), int(start) + s.size))

    def forget(self, st, slots, done: bool = True) -> None:
        """Request st's entries at ``slots`` go; ``done`` (default): they were its last ones, it leaves the map."""
        pid = self._ids.get(id(st))
        if pid is None:
            return
        self._h.remove_hold(pid, slots)
        if done:
            self._ids.pop(id(st), None)
            self._obj.pop(pid, None)

    def has(self, slots) -> np.ndarray:
        return self._h.held(slots)

    def by_request(self, slots) -> Dict[int, Tuple[object, np.ndarray]]:
        """id(request) -> (request, the indices of its entries at ``slots``), every entry of every slot (vectorized:
        a ctx drop is thousands of blocks of running requests' pages)."""
        s = _arr(slots)
        pid, ords = self._h.first(s)
        m = pid >= 0
        out: Dict[int, list] = {}
        if m.any():
            pm, om = pid[m], ords[m]
            order = np.argsort(pm, kind="stable")
            pm, om = pm[order], om[order]
            cut = np.flatnonzero(np.diff(pm)) + 1
            for part_p, part_o in zip(np.split(pm, cut), np.split(om, cut)):
                out.setdefault(int(part_p[0]), []).append(part_o)
        for sl in self._h.shared(s[m]).tolist():
            for p, i in self._h.entries(sl)[1:]:
                out.setdefault(int(p), []).append(np.asarray([i], np.int64))
        res = {}
        for p, parts in out.items():
            st = self._obj.get(p)
            if st is not None:
                res[id(st)] = (st, np.concatenate(parts))
        return res

    def get(self, sl, default=None):
        e = [(self._obj[p], i) for p, i in self._h.entries(sl) if p in self._obj]
        return e if e else default

    def __contains__(self, sl) -> bool:
        return bool(self.get(sl))

    def __iter__(self):
        return iter([sl for sl in self._h if self.get(sl)])

    def to_dict(self) -> dict:
        return {sl: self.get(sl) for sl in self}

    def __eq__(self, other) -> bool:
        return self.to_dict() == (other.to_dict() if isinstance(other, PendingSlots) else other)

    __hash__ = None

    def __len__(self) -> int:
        return len(self._h)

    def __bool__(self) -> bool:
        return bool(self._obj)

    def clear(self) -> None:
        self._h.clear()
        self._obj.clear()
        self._ids.clear()


class LentPages(_Grow):
    """Slot -> the tag of a page lent to a ctx-pool unit (what the manager gives back). A lend, a membership test and a
    give-back are vectorized over the slots: a ctx deficit takes hundreds of them on the executor thread, a demotion's
    drop thousands on the pool thread, both under the reclaim lock."""

    _arrays = ("_held", "_tag")
    _fill = (False, None)

    def __init__(self, n: int = 0):
        self._held = np.zeros(max(int(n), 1024), bool)
        self._tag = np.full(max(int(n), 1024), None, object)
        self._n = 0

    def lend(self, slots, tags) -> None:
        s = _arr(slots)
        if not s.size:
            return
        self._ensure(int(s.max()) + 1)
        self._n += int(np.count_nonzero(~self._held[s]))
        self._held[s] = True
        t = np.empty(s.size, object)
        t[:] = list(tags)
        self._tag[s] = t

    def held(self, slots) -> np.ndarray:
        s = _arr(slots)
        out = np.zeros(s.size, bool)
        ins = self._inside(s)
        out[ins] = self._held[s[ins]]
        return out

    def take(self, slots) -> list:
        """The tags of these lent slots (every one of them lent); they are no longer lent."""
        s = _arr(slots)
        if not s.size:
            return []
        tags = self._tag[s].tolist()
        self._held[s] = False
        self._tag[s] = None
        self._n -= int(s.size)
        return tags

    def values(self) -> list:
        return self._tag[self._held].tolist()

    def clear(self) -> None:
        self._held[:] = False
        self._tag[:] = None
        self._n = 0

    def __len__(self) -> int:
        return self._n

    def __bool__(self) -> bool:
        return self._n > 0

    def __contains__(self, slot) -> bool:
        s = int(slot)
        return 0 <= s < self._held.size and bool(self._held[s])

    def __iter__(self):
        return iter(np.flatnonzero(self._held).tolist())
