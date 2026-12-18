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
"""A generation rank's landing deadline from an online quantile (``TRTLLM_ATRIUM_GEN_LAND_ETA_Q=q``, genlanding.py).

The engine cancels a landing at max(its floor, ``ENGINE_FACTOR`` x the ETA the lander returned). With a fixed factor a
landing slower than 1.5 times its expected time is cancelled however often that happens. Here the factor is the
q-quantile of x = log(actual / ETA), estimated online, per rung, so that a landing is cut about 1 - q of the time:
the deadline is ETA x exp(quantile), clamped to [``LO``, ``HI``] x ETA, the fixed factor until a rung has
``MIN_SAMPLES`` samples, and the lander returns ETA x factor / ENGINE_FACTOR so the engine's own formula gives it.

The estimator: a stochastic-approximation quantile (Robbins-Monro), theta <- theta + step x (q - [x <= theta]), in
log space, step = max(STEP, 1 / sqrt(n + 1)) (n: the samples so far). Chosen over the two usual ones because the deadline censors its own samples: a cancelled landing's time
is never seen, only that it exceeded the deadline. An EWMA of the mean and variance of log(actual / ETA) (a
log-normal fit) and a P-square estimator both need the values of the slow tail, which the cancels hide: their quantile
is biased low, the deadline shortens, more landings are cut and hidden, a loop toward the lower clamp; and a fit needs
the shape (the measured ratios are not log-normal: a rung's fall-through to the next makes a second mode). The update
above needs only whether x <= theta, which a cancel at or past theta answers exactly (x > theta); a cancel before
theta (the request left) answers nothing and is not counted. Its fixed point is P(x <= theta) = q whatever the
distribution, so the miss rate it controls is the one the deadline makes; O(1) state per rung. The step decays from
large (the warm-up's MIN_SAMPLES absorb the first, largest ones) to STEP = 0.05 (log units) at 400 samples, where it
stays so that the estimate follows a drift (load, pacing): then an exceedance raises the factor by about 5 % x q and a
landing in time lowers it by 5 % x (1 - q). Simulated against the engine's cancels on a log-normal actual / ETA
(tests/adapters/trtllm/test_trtllm_land_deadline.py): at q = 0.99 the factor is within a few % of the true quantile
on average after 300 landings (one run within about 20 %), and 1.0 to 1.4 % of the landings are cut (1.0 % in steady
state); at q = 0.9, 10 %.

"Per rung": the rung a landing is expected to start on, known at its start as its ETA is (1: the request was staged
toward this rank, its staged copy is in this node; 2: otherwise, the main copy). The sample at its end goes to the
same rung, whichever rung served it: a fall-through from rung 1 to 2 is part of what a rung-1 landing takes."""
import math

__all__ = ["ENGINE_FACTOR", "HI", "LO", "MIN_SAMPLES", "STEP", "EtaQuantile", "parse_q"]

#: the engine's fixed factor (prefix_stream.GenLandingGate.ETA_FACTOR), the deadline until a rung has its samples
ENGINE_FACTOR = 1.5
#: the factor's clamp
LO, HI = 1.2, 4.0
#: samples of a rung before its quantile is used
MIN_SAMPLES = 32
#: the stochastic-approximation step's floor, in log units (its value from 400 samples on)
STEP = 0.05


def parse_q(v) -> float:
    """TRTLLM_ATRIUM_GEN_LAND_ETA_Q: a quantile in (0, 1); anything else (unset, 0, "off"): 0, off."""
    try:
        q = float(v or 0)
    except ValueError:
        return 0.0
    return q if 0.0 < q < 1.0 else 0.0


class EtaQuantile:
    """One rung's online q-quantile of log(actual / ETA). ``theta`` starts at log(ENGINE_FACTOR); ``n``: the samples
    taken (a landing's end, a cancel past theta)."""

    __slots__ = ("q", "theta", "n")

    def __init__(self, q: float):
        self.q = float(q)
        self.theta = math.log(ENGINE_FACTOR)
        self.n = 0

    def factor(self) -> float:
        """The deadline over the ETA: the engine's fixed factor until MIN_SAMPLES, then exp(theta) clamped."""
        if self.n < MIN_SAMPLES:
            return ENGINE_FACTOR
        return min(HI, max(LO, math.exp(self.theta)))

    def _step(self) -> float:
        return max(STEP, 1.0 / math.sqrt(self.n + 1))

    def landed(self, ratio: float) -> None:
        """A landing ended after ``ratio`` x its ETA."""
        x = math.log(max(float(ratio), 1e-9))
        self.theta += self._step() * (self.q - (1.0 if x <= self.theta else 0.0))
        self.n += 1

    def cut(self, ratio: float) -> bool:
        """A landing cancelled after ``ratio`` x its ETA: its time exceeds that. True when that says it exceeds
        theta (a sample), False when it says nothing (cancelled before theta: not counted)."""
        if math.log(max(float(ratio), 1e-9)) < self.theta - 1e-9:  # (a cut at exp(theta): log(exp(.)) rounds)
            return False
        self.theta += self._step() * self.q
        self.n += 1
        return True
