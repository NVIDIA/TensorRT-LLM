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
"""The service's detailed stats (``--stats-detail``, off by default): its load per log period and what the pool holds
that it cannot drop. Off, none of this exists: no per-message sample is kept and no report walks the directory.

- per log period (``window``): messages per second in and out by type, and the wall time of one ``handle()`` call
  (p50, p99, max), from at most ``SAMPLES`` samples (the latest ones), and the longest call per message type of at
  least 20 ms;
- per stats line (``stats``): the messages sent by type, the latest window, the open leases (how many, the oldest's
  age), the directory's pool report (``Directory.pool_report``: per location the bytes that cannot be dropped now,
  the bytes held twice by cause; O(runs + requests), once per stats line), the working copies of uncounted locations,
  the bytes moving and the secondary bytes, a ctx engine's holds and resident sessions;
- the bytes each move reason took to each destination (counters ``move_<reason>_bytes_to_<location>``: reasons x
  locations, both fixed sets).

Observability only: nothing here is read by a decision."""

import collections

import numpy as np

__all__ = ["Detail"]


class Detail:
    """The detailed stats of one service process."""

    #: handle() samples kept per window at most (the latest ones)
    SAMPLES = 1 << 16

    def __init__(self):
        self.nout = collections.Counter()  # message type -> messages sent
        self.hw = collections.deque(maxlen=self.SAMPLES)  # handle() wall seconds of the window
        self.slow = {}  # message type -> its longest handle() of the window (s), when >= 20 ms
        self.win = {}
        self._t = None
        self._n = {}

    def note(self, t, dw, out) -> None:
        """One handle() call of message type ``t``: its wall time ``dw`` (s) and the messages it sent."""
        self.hw.append(dw)
        if dw >= 0.02 and dw > self.slow.get(t, 0.0):
            self.slow[t] = dw
        self.sent(out)

    def sent(self, out) -> None:
        for _, m in out:
            self.nout[m["t"]] += 1

    def window(self, nmsg, now) -> dict:
        """The load since the previous call (the log period): messages per second by type, received (``in_admit``,
        ...) and sent (``out_plan``, ...), and the wall time of one handle() call (ms). One process serves every rank:
        this is its headroom."""
        cur = {**{f"in_{k}": v for k, v in nmsg.items()}, **{f"out_{k}": v for k, v in self.nout.items()}}
        hw = np.fromiter(self.hw, float)
        self.hw.clear()
        if self._t is not None and now > self._t:
            dt = now - self._t
            self.win = {"s": round(dt, 3), "handled": int(hw.size),
                        "rate": {k: round((v - self._n.get(k, 0)) / dt, 2) for k, v in cur.items()
                                 if v != self._n.get(k, 0)},
                        "handle_ms": {} if not hw.size else {
                            "p50": round(float(np.percentile(hw, 50)) * 1e3, 3),
                            "p99": round(float(np.percentile(hw, 99)) * 1e3, 3),
                            "max": round(float(hw.max()) * 1e3, 3)}}
            if self.slow:
                self.win["slow_ms"] = {k: round(v * 1e3, 1) for k, v in self.slow.items()}
        self.slow = {}
        self._t, self._n = now, cur
        return self.win

    def line(self) -> str:
        """The window as one log line (empty before the second window)."""
        if not self.win:
            return ""
        r, h = self.win["rate"], self.win["handle_ms"]
        return (f"rate/s admit {r.get('in_admit', 0)} plan {r.get('out_plan', 0)} claim {r.get('in_claim', 0)} "
                f"gen_done {r.get('in_gen_done', 0)} orders {r.get('out_orders', 0)} handle_ms p50 {h.get('p50', 0)} "
                f"p99 {h.get('p99', 0)} max {h.get('max', 0)} ({self.win['handled']} messages in {self.win['s']} s)")

    def stats(self, svc) -> dict:
        """The detailed part of a stats line."""
        s = {"msgs_out": dict(self.nout), "window": self.win}
        core = svc.core
        if core is None:
            return s
        ls = core.leases.values()
        s["leases"] = {"open": len(ls), "oldest_s": round(max((svc._now - x.t for x in ls), default=0.0), 1)}
        rep = core.pool_report()
        s["pinned"] = {st.loc.name: int(rep["pinned"].get(st.loc.name, 0)) for st in core.states}
        s["dup"] = {k: int(v) for k, v in rep["dup"].items()}
        s["working"] = {st.loc.name: int(st.working) for st in core.states if st.working is not None}
        s["moving_bytes"] = int(sum(st.outgoing for st in core.states))
        s["secondary_bytes"] = int(sum(sum(st.secondary.values()) for st in core.states))
        if svc.holds:  # (a ctx engine's holds: what it holds twice with the pool, and how many)
            s["dup"]["held_ctx"] = int(sum(st.secondary_total() for st in core.states if st.loc.role == "ctx"))
            s["holds"] = {n: len(h) for n, h in svc.holds.items()}
        if svc.resident:
            s["resident"] = {n: [len(d), int(sum(e[0] for e in d.values()))] for n, d in svc.resident.items()}
        return s
