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
"""A lender's queue and its moves' deadlines (victim.py, victim_lender.py): the real Directory with victim
pages on (directory_fakes.Pool) and the real VictimLender of a context rank of m0 on the lender tests' KV cache
manager, joined message for message, the directory's clock the lender's; m0's arena holds 8 units at once (8 segments
of 64 grains), the lender's KV pool all of them. The rank steps every 800 ms (a long-context
ctx step) and its step budget is one full-attention page, so a unit takes several steps and the moves queued behind
it wait for them. With the deadline covering the lender's queue and its steps, no move times out and no answer is
late; with the move's own bytes alone (the earlier deadline) the moves behind the first time out -- and the
ones queued past their deadline are dropped unread instead of answered late.
"""

import pytest
import test_kv_pool_directory_victims as dv
import test_kv_pool_victim_lender as tl
from directory_fakes import FA, FP, WIN, Pool

from tensorrt_llm._torch.pyexecutor.kv_pool import victim as kv
from tensorrt_llm._torch.pyexecutor.kv_pool import victim_lender as vl

pytestmark = pytest.mark.cpu_only

STEP_S = 0.8


class Joined:
    """The directory and one real lender (`lend0` on m0), their messages passed both ways after every step."""

    def __init__(self, units: int, **options):
        self.p = Pool(
            segments=8,
            gps=64,
            victim=True,
            victim_watermark=1.0,
            victim_moves_per_lender=4,
            **options,
        )
        self.kvcm = tl.FakeKVCM({FA: 128, WIN: 64}, tl.PAGE_BYTES)
        self.manager = tl.FakeManager(self.kvcm)
        self.copier = tl.FakeCopier({}, self.kvcm.labels, latency=0)
        answer = self.p.ask(
            {
                "op": "hello",
                "peer": "lend0",
                "role": "ctx",
                "machine": "m0",
                "numa": 0,
                "fingerprint": FP,
                "victim_source": dict(dv.SRC, name="lend0"),
            }
        )[0]
        assert answer["status"] == "ok"
        self.lender = vl.VictimLender(
            send=self._send,
            rank=0,
            groups=(FA, WIN),
            grains_per_page=tl.GPP,
            page_bytes=tl.PAGE_BYTES,
            copier=self.copier,
            stream=7,
            host_spans=tl.host_spans,
            slot_regions=self.kvcm.regions,
            source=lambda m, **kw: tl.FakeSource(m, **kw),
            clock=lambda: self.p.t,
            log=lambda line: None,
            step_bytes=tl.PAGE_BYTES[FA],
            p99_min=1,
        )
        self.seen = len(self.p.box)
        self.most_in_flight = 0  # the directory's moves in flight to the lender, at most
        self.lender.start(self.manager)
        assert self.lender.state == "lending", self.lender.stats()
        for _ in range(10):  # the rank's step time known before the first move (its offer's step_s)
            self.step()
        for k in range(units):
            dv.copy_turn(self.p, f"r{k}", dv.chain(f"unit{k}", 8))

    def _send(self, op, **fields):
        self.p.send({"op": op, "peer": "lend0", **fields})

    def _deliver(self):
        while self.seen < len(self.p.box):
            dest, msg, _ = self.p.box[self.seen]
            self.seen += 1
            if dest == "lend0":
                self.lender.pushed(msg)

    def step(self):
        """One step of the rank: the directory's tick at its end, then the lender's tick between it and the next."""
        self.p.tick(STEP_S)
        self._deliver()
        self.lender.tick(self.manager, 0)
        self._deliver()
        self.most_in_flight = max(self.most_in_flight, self.p.d.victims.lenders["lend0"]["moves"])

    def counts(self):
        c = self.p.d.counts
        return {
            k: c.get(k, 0)
            for k in (
                "victim_moves",
                "victim_move_timeouts",
                "victim_landed_late",
                "victim_units_in",
            )
        }


def run(units: int = 8, steps: int = 120) -> Joined:
    w = Joined(units)
    for _ in range(steps):
        w.step()
    return w


def test_with_800_ms_steps_and_four_moves_queued_no_move_times_out_and_no_answer_is_late():
    w = run()
    c, st = w.counts(), w.lender.stats()
    assert c["victim_moves"] >= 8 and c["victim_units_in"] >= 8 and w.most_in_flight == 4, (c, st)
    assert c["victim_move_timeouts"] == 0 and c["victim_landed_late"] == 0, (c, st)
    assert st.get("victim_move_expired_dropped", 0) == 0 and st["landed"] == c["victim_moves"], (
        c,
        st,
    )
    assert not w.lender.moves and not w.lender.active


def test_with_the_deadline_of_its_own_bytes_alone_the_queued_moves_time_out(monkeypatch):
    """The ablation: the earlier deadline (victim_timeout_s plus the move's own bytes at victim_timeout_gibps)
    -- the moves behind the first time out at the directory, and the lender drops those still queued past their
    deadline rather than answer them late."""

    def own_bytes_only(self, lender, nbytes):
        cfg = self.d.cfg
        return float(cfg["victim_timeout_s"]) + nbytes / (
            float(cfg["victim_timeout_gibps"]) * (1 << 30)
        )

    monkeypatch.setattr(kv.VictimBook, "_timeout", own_bytes_only)
    w = run()
    c, st = w.counts(), w.lender.stats()
    assert c["victim_move_timeouts"] > 0, (c, st)
    assert st.get("victim_move_expired_dropped", 0) > 0, (c, st)
