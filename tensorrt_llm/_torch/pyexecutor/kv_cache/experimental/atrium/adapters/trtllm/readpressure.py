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
"""An operator's test (CONFIG ``read_pressure``): a ctx rank reads a generation node's host arena again and again,
over the NIC or the fabric, to measure what that costs the gen node's decode steps. Mixed into ``AtriumRank``.
"""

import time

import numpy as np




class ReadPressure:
    """The read-pressure test of ``AtriumRank`` (a mixin: its state is the rank's)."""

    # ------------------------------------------------------------------------------ read-pressure test
    def _pressure_start(self, rp) -> None:
        """Operator test (config {"read_pressure": {"path": "nic"|"fabric", "seconds": S, "mib": M}}): this ctx rank
        reads M MiB of a generation node's host arena (FA slots) into a scratch buffer of its GPU, again and again
        (two reads in flight), over the NIC or over the fabric, for S seconds; logs the rate. Measures what reading a
        gen node's host costs that node's decode steps, without depending on traffic."""
        if not rp:
            self._pressure = None
            return
        path = rp.get("path", "nic")
        mib = int(rp.get("mib", 1024))
        cands = [a for a in self.arenas.values() if int(a["node"]) in self.gen_nodes and int(a["node"]) != self.node]
        if not cands:
            raise RuntimeError("no generation node's arena to read")
        mine = [a for a in cands if self.locs.get(int(a.get("owner_loc", -1)), {}).get("device") == self.cfg.node_gpu]
        arena = (mine or cands)[0]
        slots = {int(k): int(v) for k, v in arena["num_slots"].items()}
        n = min(mib * (1 << 20) // self.be.page_bytes(self.fa_lg), slots.get(self.fa_lg, 0))
        store = self.be.scratch_store(n)
        loc = next(lid for lid, node in self.host_locs.items() if node == int(arena["node"]))
        now = time.monotonic()
        self._pressure = {"path": path, "until": now + float(rp.get("seconds", 60)), "arena": arena, "loc": loc,
                          "store": store, "slots": np.arange(n, dtype=np.int64), "inflight": [], "bytes": 0, "t0": now,
                          "each": n * self.be.page_bytes(self.fa_lg)}
        self._log("info", f"read pressure: {path}, arena {arena['idx']} (node {arena['node']}), {n} slots per read")

    def _pressure_pump(self) -> None:
        p = self._pressure
        keep = []
        for kind, h in p["inflight"]:
            st = self.be.nic_state(h) if kind == "nic" else ("DONE" if self.be.done(h) else "PROC")
            if st == "PROC":
                keep.append((kind, h))
                continue
            if st == "ERR":
                self.counters["pressure_errors"] += 1
                p["until"] = 0.0  # stop
            else:
                p["bytes"] += p["each"]
            if kind == "ce":
                self.be.destroy(h)
        p["inflight"] = keep
        now = time.monotonic()
        if now >= p["until"]:
            if not keep:
                s = now - p["t0"]
                self.counters[f"pressure_{p['path']}_bytes"] += p["bytes"]
                self._log("info", f"read pressure {p['path']} done: {p['bytes'] / 1e9:.1f} GB in {s:.1f} s = "
                                  f"{p['bytes'] / 1e9 / max(s, 1e-9):.2f} GB/s")
                self._pressure = None
            return
        lg = self.fa_lg
        while len(p["inflight"]) < 2:
            if p["path"] == "nic":
                h = self.be.nic_transfer("read", p["store"], {lg: p["slots"]}, p["arena"], {lg: p["slots"]})
                p["inflight"].append(("nic", h))
            else:
                src = self._store(p["loc"], int(p["arena"]["idx"]))
                self.be.copy(p["store"], {lg: p["slots"]}, src, {lg: p["slots"]})
                p["inflight"].append(("ce", self.be.record()))
