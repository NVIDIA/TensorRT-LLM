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
"""Unit tests for sizing a node's host lend to the Mooncake pool (mooncake_store/host_lend_plan.py).

The module is standard library only and is run from a donor's start script as a file, so it is loaded from its file
here too (no tensorrt_llm import, no torch). /proc and /sys are fake trees in a temporary directory. The replay cases
use the numbers the donor start scripts of two runs (one of them a host OOM at the mount)
logged. Also runs under plain `python -m unittest`.
"""

import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import pytest

    pytestmark = pytest.mark.cpu_only
except ImportError:  # plain unittest
    pytest = None

_MODULE_PATH = (
    Path(__file__).resolve().parents[4]
    / "tensorrt_llm"
    / "_torch"
    / "pyexecutor"
    / "connectors"
    / "mooncake_store"
    / "host_lend_plan.py"
)
_spec = importlib.util.spec_from_file_location("_host_lend_plan_under_test", _MODULE_PATH)
hlp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = hlp
_spec.loader.exec_module(hlp)

GIB_KB = 1024 * 1024
PAGE = 65536  # a 64 KiB-page kernel


def sock(name, free, file, dirty=0.0, wb=0.0, wm=12.4):
    return hlp.SocketSnapshot(
        name=name, free=free, file=file, dirty=dirty, writeback=wb, wm_high=wm
    )


def settings(**kw):
    base = dict(growth_gib=30.0, floor_gib=25.0)
    base.update(kw)
    return hlp.PlanSettings(**base)


class PlanTest(unittest.TestCase):
    def test_node_limit_binds(self):
        snap = hlp.NodeSnapshot(
            mem_available=300.0, sockets=[sock("node0", 200, 50), sock("node1", 200, 50)]
        )
        plan = hlp.plan_host_lend(snap, settings())
        self.assertEqual(plan.binding, "node")
        self.assertEqual(plan.node_limit, 245.0)
        self.assertEqual(plan.lend_gib, 245)
        self.assertFalse(plan.dirty)

    def test_fuller_socket_binds_the_equal_split(self):
        # node1 can give 30 + 40 - 12.4 - 8 = 49.6, so the two halves can only be 2 x 49.6 although the node has more.
        snap = hlp.NodeSnapshot(
            mem_available=300.0, sockets=[sock("node0", 250, 10), sock("node1", 30, 40)]
        )
        plan = hlp.plan_host_lend(snap, settings())
        self.assertEqual(plan.binding, "socket")
        self.assertAlmostEqual(plan.socket_limit, 99.2)
        self.assertEqual(plan.lend_gib, 99)

    def test_dirty_and_writeback_pages_do_not_count(self):
        snap = hlp.NodeSnapshot(
            mem_available=900.0,
            sockets=[sock("node0", 50, 100, dirty=30, wb=20), sock("node1", 500, 0)],
        )
        plan = hlp.plan_host_lend(snap, settings())
        self.assertAlmostEqual(plan.socket_room["node0"], 50 + 50 - 12.4 - 8)

    def test_file_credit(self):
        snap = hlp.NodeSnapshot(
            mem_available=900.0, sockets=[sock("node0", 50, 100), sock("node1", 500, 0)]
        )
        plan = hlp.plan_host_lend(snap, settings(file_credit=0.5))
        self.assertAlmostEqual(plan.socket_room["node0"], 50 + 50 - 12.4 - 8)

    def test_cap_binds(self):
        snap = hlp.NodeSnapshot(
            mem_available=900.0, sockets=[sock("node0", 450, 0), sock("node1", 450, 0)]
        )
        plan = hlp.plan_host_lend(snap, settings(cap_gib=640))
        self.assertEqual((plan.lend_gib, plan.binding), (640, "cap"))

    def test_below_min_lends_nothing(self):
        snap = hlp.NodeSnapshot(
            mem_available=60.0, sockets=[sock("node0", 100, 0), sock("node1", 100, 0)]
        )
        plan = hlp.plan_host_lend(snap, settings())
        self.assertEqual(plan.lend_gib, 0)
        self.assertEqual(plan.binding, "node+below-min")

    def test_negative_limit_is_zero(self):
        snap = hlp.NodeSnapshot(
            mem_available=20.0, sockets=[sock("node0", 1, 0), sock("node1", 1, 0)]
        )
        self.assertEqual(hlp.plan_host_lend(snap, settings(min_gib=0)).lend_gib, 0)

    def test_dirty_node_keeps_more_and_counts_less_file(self):
        socks = [sock("node0", 100, 100), sock("node1", 100, 100)]
        clean = hlp.plan_host_lend(
            hlp.NodeSnapshot(400.0, socks, percpu=5.0, dying_cgroups=400), settings()
        )
        by_percpu = hlp.plan_host_lend(
            hlp.NodeSnapshot(400.0, socks, percpu=22.3, dying_cgroups=400), settings()
        )
        by_cgroups = hlp.plan_host_lend(
            hlp.NodeSnapshot(400.0, socks, percpu=5.0, dying_cgroups=4372), settings()
        )
        self.assertFalse(clean.dirty)
        self.assertTrue(by_percpu.dirty and by_cgroups.dirty)
        self.assertEqual(clean.node_limit - by_percpu.node_limit, 70.0)
        self.assertAlmostEqual(clean.socket_room["node0"] - by_percpu.socket_room["node0"], 50.0)

    def test_replay_h1a_ctx_node_t03(self):
        # A donor at its start: MemAvailable 224; node0 free 32.1 file 101.9, node1 free
        # 161.5 file 45.6 (numa-start line). Mounted 203 GiB; with ctx growth 30 and floor 25 the rule gives 169.
        snap = hlp.NodeSnapshot(
            224.0, [sock("node0", 32.1, 101.9), sock("node1", 161.5, 45.6)], 6.3, 575
        )
        plan = hlp.plan_host_lend(snap, settings(growth_gib=30, floor_gib=25))
        self.assertEqual((plan.lend_gib, plan.binding), (169, "node"))

    def test_replay_e9_a01_oom_node(self):
        # A donor OOM-killed 2 s after mounting 152 GiB: MemAvailable 252, percpu 22.3, 4372
        # dying cgroups; node0 free 21.9 file 140.0 wmhigh 22.9, node1 free 54.1 file 136.9 dirty 0.4 wmhigh 30.8.
        snap = hlp.NodeSnapshot(
            252.0,
            [sock("node0", 21.9, 140.0, wm=22.9), sock("node1", 54.1, 136.9, dirty=0.4, wm=30.8)],
            percpu=22.3,
            dying_cgroups=4372,
        )
        plan = hlp.plan_host_lend(snap, settings(growth_gib=25, floor_gib=25))
        self.assertTrue(plan.dirty)
        self.assertLess(plan.lend_gib, 152)
        self.assertEqual(plan.binding, "socket")  # node0: 21.9 + 70 - 22.9 - 8 = 61 -> 2 x 61 = 122
        self.assertEqual(plan.lend_gib, 122)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class ReadAndCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.meminfo = root / "meminfo"
        self.node_root = root / "node"
        self.zoneinfo = root / "zoneinfo"
        self.cgroup = root / "cgroup"
        _write(
            self.meminfo,
            f"MemTotal: {952 * GIB_KB} kB\nMemFree: {300 * GIB_KB} "
            f"kB\nMemAvailable: {500 * GIB_KB} kB\n"
            f"Percpu: {int(6.5 * GIB_KB)} kB\n",
        )

        def node(n, total, free, active, inactive, dirty=0, wb=0):
            _write(
                self.node_root / f"node{n}" / "meminfo",
                f"Node {n} MemTotal: {total * GIB_KB} kB\nNode {n} MemFree: {free * GIB_KB} kB\n"
                f"Node {n} Active(file): {active * GIB_KB} kB\nNode {n} Inactive(file): {inactive * GIB_KB} kB\n"
                f"Node {n} Dirty: {dirty * GIB_KB} kB\nNode {n} Writeback: {wb * GIB_KB} kB\n",
            )

        node(0, 476, 150, 2, 98, dirty=4)
        node(1, 476, 150, 0, 60)
        node(10, 0, 0, 0, 0)  # a GPU NUMA node without onlined memory
        hi = lambda gib: int(gib * (1 << 30) / PAGE)  # noqa: E731
        _write(
            self.zoneinfo,
            f"Node 0, zone      DMA\n  pages free     100\n        min      1\n        low      "
            f"2\n        high     {hi(0.4)}\n"
            f"Node 0, zone   Normal\n  pages free     100\n        min      1\n        low      "
            f"2\n        high     {hi(12.0)}\n"
            f"Node 1, zone   Normal\n  pages free     100\n        min      1\n        low      "
            f"2\n        high     {hi(30.8)}\n",
        )
        _write(self.cgroup / "cgroup.stat", "nr_descendants 140\nnr_dying_descendants 431\n")

    def tearDown(self):
        self._tmp.cleanup()

    def _args(self, *extra):
        return [
            "--meminfo",
            str(self.meminfo),
            "--node-root",
            str(self.node_root),
            "--zoneinfo",
            str(self.zoneinfo),
            "--cgroup-root",
            str(self.cgroup),
            "--pagesize",
            str(PAGE),
            *extra,
        ]

    def test_read_snapshot(self):
        snap = hlp.read_snapshot(
            str(self.meminfo), str(self.node_root), str(self.zoneinfo), str(self.cgroup), PAGE
        )
        self.assertAlmostEqual(snap.mem_available, 500.0)
        self.assertAlmostEqual(snap.percpu, 6.5, places=3)
        self.assertEqual(snap.dying_cgroups, 431)
        self.assertEqual([s.name for s in snap.sockets], ["node0", "node1"])
        s0, s1 = snap.sockets
        self.assertAlmostEqual(s0.file, 100.0)
        self.assertAlmostEqual(s0.clean_file, 96.0)
        self.assertAlmostEqual(s0.wm_high, 12.4, places=3)
        self.assertAlmostEqual(s1.wm_high, 30.8, places=3)

    def test_cli_result_line(self):
        out = io.StringIO()
        lend = hlp.main(
            self._args("--label", "idx9 gen", "--growth-gib", "0", "--floor-gib", "25"), out=out
        )
        lines = out.getvalue().splitlines()
        # node: 500 - 0 - 25 = 475; sockets: node0 150 + 96 - 12.4 - 8 = 225.6, node1 150 + 60 - 30.8 - 8 = 171.2
        self.assertEqual(lend, 342)
        self.assertEqual(lines[-1], "host-lend-plan RESULT segment 342")
        self.assertIn("idx9 gen", lines[0])
        self.assertIn("(socket)", lines[2])

    def test_cli_overrides_for_the_host_view(self):
        out = io.StringIO()
        lend = hlp.main(
            self._args("--growth-gib", "0", "--floor-gib", "25", "--dying-cgroups", "5000"), out=out
        )
        self.assertIn("dirty", out.getvalue())
        # node limit 500 - 0 - 25 - 70 = 405; dirty file credit 0.5: node1 room 150 + 30 - 38.8 = 141.2 -> 282.4
        self.assertEqual(lend, 282)

    def test_cli_cap(self):
        out = io.StringIO()
        self.assertEqual(
            hlp.main(
                self._args("--growth-gib", "0", "--floor-gib", "25", "--cap-gib", "200"), out=out
            ),
            200,
        )

    def test_cli_fallback_when_unreadable(self):
        out = io.StringIO()
        lend = hlp.main(
            [
                "--meminfo",
                str(self.meminfo) + ".missing",
                "--growth-gib",
                "0",
                "--floor-gib",
                "25",
                "--fallback-gib",
                "96",
            ],
            out=out,
        )
        self.assertEqual(lend, 96)
        self.assertIn("cannot plan", out.getvalue())
        self.assertTrue(out.getvalue().splitlines()[-1].endswith("RESULT segment 96"))


if __name__ == "__main__":
    unittest.main()
