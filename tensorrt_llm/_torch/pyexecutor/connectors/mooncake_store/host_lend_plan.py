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
"""Size the host memory one node lends to the Mooncake pool from what the node has free right now.

Standard library only, so a donor service's start script can run the file directly (`python3 -I host_lend_plan.py
...`) before the donor mounts its segment, without importing tensorrt_llm. The last line printed is
`host-lend-plan RESULT segment <GiB>`; the script exits 0 even when it cannot measure (it then prints the fallback).

Two limits, both in GiB, the lend is the smaller (then the cap, rounded down; below --min-gib nothing is lent):

* Node, for the rest of the run. MemAvailable now, minus what the node's processes will still grow by until the run
  ends (--growth-gib, per role, measured with a memory watch: ctx ~30, the ctx node with the Mooncake master and
  evictor ~25, gen ~0, the gen node with the frontend and the benchmark client ~190 at 840 lanes), minus a floor that
  must stay available at the end (--floor-gib). A node that looks dirty (per-CPU memory or dying cgroups above the
  thresholds, the signature of a host OOM) keeps --dirty-extra-gib more and counts only
  --dirty-file-credit of its file pages at the mount.
* Socket, for the mount. Mooncake's NUMA-segmented allocation binds lend/n to each of the n sockets (mbind
  MPOL_BIND) and registers it with ibv_reg_mr, which faults every page in within seconds; a socket cannot spill to the
  other one, so each must hold its share: lend <= n * min_s(MemFree_s + file_credit * clean_file_s - wm_high_s -
  margin), with wm_high_s the zone high watermarks of the socket as /proc/zoneinfo reports them (boost included).

Pure functions (`plan_host_lend`) do the arithmetic; `read_snapshot` reads /proc and /sys and takes alternative roots
so tests can point it at a fake tree.
"""

import argparse
import glob
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

GIB = float(1 << 30)
KIB = 1024.0

__all__ = [
    "LendPlan",
    "NodeSnapshot",
    "PlanSettings",
    "SocketSnapshot",
    "main",
    "plan_host_lend",
    "read_snapshot",
]


@dataclass(frozen=True)
class SocketSnapshot:
    """One CPU socket (a NUMA node with memory), GiB."""

    name: str
    free: float
    file: float
    dirty: float
    writeback: float
    wm_high: float

    @property
    def clean_file(self) -> float:
        return max(0.0, self.file - self.dirty - self.writeback)


@dataclass(frozen=True)
class NodeSnapshot:
    """What the node has now, GiB (counts where stated)."""

    mem_available: float
    sockets: List[SocketSnapshot]
    percpu: float = 0.0
    dying_cgroups: int = 0


@dataclass(frozen=True)
class PlanSettings:
    growth_gib: float
    floor_gib: float
    cap_gib: Optional[float] = None
    min_gib: float = 16.0
    margin_gib: float = 8.0
    file_credit: float = 1.0
    dirty_percpu_gib: float = 18.5
    dirty_cgroups: int = 4000
    dirty_extra_gib: float = 70.0
    dirty_file_credit: float = 0.5


@dataclass
class LendPlan:
    lend_gib: int
    node_limit: float
    socket_limit: float
    binding: str
    dirty: bool
    socket_room: Dict[str, float] = field(default_factory=dict)


def plan_host_lend(snapshot: NodeSnapshot, settings: PlanSettings) -> LendPlan:
    """The lend for this node (see the module docstring), and which limit set it."""
    dirty = (snapshot.percpu >= settings.dirty_percpu_gib) or (
        snapshot.dying_cgroups >= settings.dirty_cgroups
    )
    floor = settings.floor_gib + (settings.dirty_extra_gib if dirty else 0.0)
    node_limit = snapshot.mem_available - settings.growth_gib - floor
    # On a dirty node reclaim is slow (page cache charged to thousands of dead cgroups), so less of it counts.
    credit = (
        min(settings.file_credit, settings.dirty_file_credit) if dirty else settings.file_credit
    )
    room = {
        s.name: s.free + credit * s.clean_file - s.wm_high - settings.margin_gib
        for s in snapshot.sockets
    }
    socket_limit = len(room) * min(room.values()) if room else float("inf")
    candidates = [("node", node_limit), ("socket", socket_limit)]
    if settings.cap_gib is not None:
        candidates.append(("cap", settings.cap_gib))
    binding, limit = min(candidates, key=lambda item: item[1])
    lend = int(max(0.0, limit))
    if lend < settings.min_gib:
        lend, binding = 0, binding + "+below-min"
    return LendPlan(lend, node_limit, socket_limit, binding, dirty, room)


# ---------------------------------------------------------------- reading the node


def _read(path: str) -> str:
    with open(path) as handle:
        return handle.read()


def _meminfo_kib(text: str, key: str) -> Optional[float]:
    match = re.search(r"^(?:Node \d+ )?" + re.escape(key) + r":\s+(\d+) kB", text, re.M)
    return float(match.group(1)) if match else None


def _wm_high_gib(zoneinfo: str, pagesize: int) -> Dict[str, float]:
    """Sum over a node's zones of the 'high' watermark (boost included), GiB, keyed 'nodeN'."""
    out: Dict[str, float] = {}
    node = None
    for line in zoneinfo.splitlines():
        match = re.match(r"^Node (\d+), zone\s+\S+", line)
        if match:
            node = "node" + match.group(1)
            out.setdefault(node, 0.0)
            continue
        match = re.match(r"^\s+high\s+(\d+)\s*$", line)
        if match and node is not None:
            out[node] += int(match.group(1)) * pagesize / GIB
    return out


def _dying_cgroups(cgroup_root: str) -> int:
    try:
        match = re.search(
            r"^nr_dying_descendants (\d+)", _read(os.path.join(cgroup_root, "cgroup.stat")), re.M
        )
    except OSError:
        return 0
    return int(match.group(1)) if match else 0


def read_snapshot(
    meminfo: str = "/proc/meminfo",
    node_root: str = "/sys/devices/system/node",
    zoneinfo: str = "/proc/zoneinfo",
    cgroup_root: str = "/sys/fs/cgroup",
    pagesize: int = 0,
) -> NodeSnapshot:
    """MemAvailable, per-socket free / file / dirty / watermarks, per-CPU memory and dying cgroups, now."""
    pagesize = pagesize or os.sysconf("SC_PAGE_SIZE")
    text = _read(meminfo)
    available = _meminfo_kib(text, "MemAvailable")
    if available is None:
        raise ValueError(f"no MemAvailable in {meminfo}")
    try:
        wm = _wm_high_gib(_read(zoneinfo), pagesize)
    except OSError:
        wm = {}
    sockets = []
    paths = sorted(
        glob.glob(os.path.join(node_root, "node[0-9]*")),
        key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0),
    )
    for path in paths:
        name = os.path.basename(path)
        try:
            node_text = _read(os.path.join(path, "meminfo"))
        except OSError:
            continue
        if not (_meminfo_kib(node_text, "MemTotal") or 0) > 0:
            continue  # GPU (HBM) NUMA nodes without onlined memory report 0
        get = lambda key: (_meminfo_kib(node_text, key) or 0.0) * KIB / GIB  # noqa: E731
        sockets.append(
            SocketSnapshot(
                name=name,
                free=get("MemFree"),
                file=get("Active(file)") + get("Inactive(file)"),
                dirty=get("Dirty"),
                writeback=get("Writeback"),
                wm_high=wm.get(name, 0.0),
            )
        )
    return NodeSnapshot(
        mem_available=available * KIB / GIB,
        sockets=sockets,
        percpu=(_meminfo_kib(text, "Percpu") or 0.0) * KIB / GIB,
        dying_cgroups=_dying_cgroups(cgroup_root),
    )


# ---------------------------------------------------------------- command line


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", default="", help="free text for the log lines (node index, role)")
    ap.add_argument(
        "--growth-gib",
        type=float,
        required=True,
        help="growth of this node's processes until the end",
    )
    ap.add_argument(
        "--floor-gib", type=float, required=True, help="MemAvailable that must be left at the end"
    )
    ap.add_argument("--cap-gib", type=float, default=None, help="never lend more than this")
    ap.add_argument("--min-gib", type=float, default=16.0, help="lend nothing below this")
    ap.add_argument(
        "--margin-gib", type=float, default=8.0, help="per-socket margin above the high watermark"
    )
    ap.add_argument(
        "--file-credit",
        type=float,
        default=1.0,
        help="share of a socket's clean file pages to count",
    )
    ap.add_argument("--dirty-percpu-gib", type=float, default=18.5)
    ap.add_argument("--dirty-cgroups", type=int, default=4000)
    ap.add_argument("--dirty-extra-gib", type=float, default=70.0)
    ap.add_argument("--dirty-file-credit", type=float, default=0.5)
    ap.add_argument(
        "--percpu-gib",
        type=float,
        default=None,
        help="per-CPU memory (default: /proc/meminfo Percpu)",
    )
    ap.add_argument(
        "--dying-cgroups",
        type=int,
        default=None,
        help="dying cgroups of the host (default: <cgroup-root>/cgroup.stat; inside a container that is the "
        "container's view, so pass the host's count, e.g. read on the host)",
    )
    ap.add_argument(
        "--fallback-gib", type=int, default=0, help="RESULT when the node cannot be read"
    )
    ap.add_argument("--meminfo", default="/proc/meminfo")
    ap.add_argument("--node-root", default="/sys/devices/system/node")
    ap.add_argument("--zoneinfo", default="/proc/zoneinfo")
    ap.add_argument("--cgroup-root", default="/sys/fs/cgroup")
    ap.add_argument("--pagesize", type=int, default=0)
    return ap


def main(argv: Optional[List[str]] = None, out=None) -> int:
    """Print the plan; return the lend in GiB (the RESULT line)."""
    out = out or sys.stdout
    args = _parser().parse_args(argv)
    tag = f"host-lend-plan: {args.label + ' ' if args.label else ''}"
    try:
        snap = read_snapshot(
            args.meminfo, args.node_root, args.zoneinfo, args.cgroup_root, args.pagesize
        )
        if args.percpu_gib is not None or args.dying_cgroups is not None:
            snap = NodeSnapshot(
                mem_available=snap.mem_available,
                sockets=snap.sockets,
                percpu=snap.percpu if args.percpu_gib is None else args.percpu_gib,
                dying_cgroups=snap.dying_cgroups
                if args.dying_cgroups is None
                else args.dying_cgroups,
            )
        settings = PlanSettings(
            growth_gib=args.growth_gib,
            floor_gib=args.floor_gib,
            cap_gib=args.cap_gib,
            min_gib=args.min_gib,
            margin_gib=args.margin_gib,
            file_credit=args.file_credit,
            dirty_percpu_gib=args.dirty_percpu_gib,
            dirty_cgroups=args.dirty_cgroups,
            dirty_extra_gib=args.dirty_extra_gib,
            dirty_file_credit=args.dirty_file_credit,
        )
        plan = plan_host_lend(snap, settings)
        print(
            f"{tag}MemAvailable {snap.mem_available:.1f} growth {args.growth_gib:.0f} floor {args.floor_gib:.0f}"
            f"{' + dirty ' + format(args.dirty_extra_gib, '.0f') if plan.dirty else ''} (percpu {snap.percpu:.1f}, "
            f"dying cgroups {snap.dying_cgroups}) -> node limit {plan.node_limit:.1f}",
            file=out,
        )
        print(
            tag
            + " | ".join(
                f"{s.name} free {s.free:.1f} file {s.file:.1f} (clean {s.clean_file:.1f}) wmhigh {s.wm_high:.1f} "
                f"-> room {plan.socket_room[s.name]:.1f}"
                for s in snap.sockets
            )
            + f" -> socket limit {plan.socket_limit:.1f}",
            file=out,
        )
        print(
            f"{tag}cap {args.cap_gib} min {args.min_gib:.0f} -> lend {plan.lend_gib} GiB ({plan.binding})",
            file=out,
        )
        result = plan.lend_gib
    except Exception as exc:  # noqa: BLE001 - the start script must always get a RESULT line
        print(
            f"{tag}cannot plan ({type(exc).__name__}: {exc}); fallback {args.fallback_gib} GiB",
            file=out,
        )
        result = args.fallback_gib
    print(f"host-lend-plan RESULT segment {result}", file=out, flush=True)
    return result


if __name__ == "__main__":
    main()
    sys.exit(0)
