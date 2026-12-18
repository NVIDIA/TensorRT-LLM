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
"""The rank's own timing statistics: latency samples with cheap percentiles (``_Lat``) and the pool thread's profile
(``_PoolProf``), for its status line."""
import collections
import time
from typing import Dict

import numpy as np


class _Lat:
    """Latency samples (ms) with cheap percentiles."""

    def __init__(self, cap: int = 4096):
        self.v = collections.deque(maxlen=cap)
        self.n = 0
        self.total = 0.0
        self.max = 0.0

    def add(self, ms: float) -> None:
        self.v.append(ms)
        self.n += 1
        self.total += ms
        self.max = max(self.max, ms)

    def summary(self) -> dict:
        if not self.n:
            return {"n": 0}
        a = np.fromiter(self.v, float)
        return {"n": self.n, "mean": self.total / self.n, "p50": float(np.percentile(a, 50)),
                "p99": float(np.percentile(a, 99)), "max": self.max}


class _PoolProf:
    """The pool thread's own run time per stats period: the interpreter lock it keeps from the executor thread.
    Per pump: thread CPU time and wall time of the pump's work (the poll excluded); per stage (message types, job kinds,
    move checks, releases): the sum and the longest single run. The longest pump is an upper bound on the longest
    single lock hold (the stages that call into the engine let the lock go inside the call)."""

    def __init__(self):
        self.reset(time.monotonic())

    def reset(self, now: float) -> None:
        self.t0 = now
        self.cpu_s = 0.0
        self.wall_s = 0.0
        self.pumps = 0
        self.max_ms = 0.0
        self.max_what = ""
        self.stage_s: Dict[str, float] = collections.defaultdict(float)
        self.stage_max: Dict[str, float] = collections.defaultdict(float)
        self._cur: Dict[str, float] = {}

    def begin(self) -> None:
        self._cur = {}

    def stage(self, name: str, dt: float) -> None:
        self.stage_s[name] += dt
        if dt > self.stage_max[name]:
            self.stage_max[name] = dt
        self._cur[name] = self._cur.get(name, 0.0) + dt

    def pump(self, wall: float, cpu: float) -> None:
        self.pumps += 1
        self.wall_s += wall
        self.cpu_s += cpu
        if wall * 1e3 > self.max_ms:
            self.max_ms = wall * 1e3
            self.max_what = max(self._cur, key=self._cur.get) if self._cur else ""

    def line(self, now: float) -> str:
        el = max(1e-9, now - self.t0)
        top = sorted(self.stage_s.items(), key=lambda kv: -kv[1])[:4]
        tops = ", ".join(f"{k} {v / el * 1e3:.1f} ms/s max {self.stage_max[k] * 1e3:.1f}" for k, v in top)
        return (f"pool cpu {self.cpu_s / el * 1e3:.0f} ms/s wall {self.wall_s / el * 1e3:.0f} ms/s pumps "
                f"{self.pumps / el:.0f}/s longest {self.max_ms:.1f} ms ({self.max_what or '-'}) | {tops or '-'}")
