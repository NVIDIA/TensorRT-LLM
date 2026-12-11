# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inject rank-level and node-level process faults on the local node.

Usage:
    python3 inject_fault.py crash RANK[,RANK...]
    python3 inject_fault.py hang RANK[,RANK...]
    python3 inject_fault.py node

Each fault-tolerant worker rank is launched by the node supervisor as its own
session leader with ``TLLM_FAULT_TOLERANCE_RANK="<rank>,<world>,<gpus_per_node>,<replacement>"``.
The root process carrying that environment variable is the rank's main process.

Modes:
  crash  Send SIGKILL to the main process of each listed rank. The node
         supervisor reaps the rank's process group and launches a replacement.
  hang   Send SIGSTOP to the main process of each listed rank to simulate a
         frozen worker that must be excluded by the hang detector.
  node   Send SIGKILL to every rank process on this node simultaneously while
         leaving the node supervisor running to restart all local ranks.

Prints the wall-clock timestamp of the signal on line 1, followed by metadata
for every signalled process.
"""

import os
import signal
import sys
import time

RANK_ENV = b"TLLM_FAULT_TOLERANCE_RANK="


def rank_processes():
    """Return ``{pid: (rank, ppid, cmdline)}`` for every rank process on this node."""
    found = {}
    for entry in filter(str.isdigit, os.listdir("/proc")):
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                env = f.read().split(b"\0")
            with open(f"/proc/{pid}/stat", "rb") as f:
                ppid = int(f.read().rsplit(b")", 1)[1].split()[1])
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmdline = f.read().replace(b"\0", b" ").decode(errors="replace")[:160]
        except (OSError, ValueError, IndexError):
            continue
        for item in env:
            if item.startswith(RANK_ENV):
                found[pid] = (int(item[len(RANK_ENV) :].split(b",")[0]), ppid, cmdline)
                break
    return found


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("crash", "hang", "node"):
        print("Usage: inject_fault.py crash|hang|node [RANK[,RANK...]]", file=sys.stderr)
        sys.exit(2)

    kind = sys.argv[1]
    procs = rank_processes()
    if kind == "node":
        victims = sorted(procs)
        sig = signal.SIGKILL
        ranks = set()
    else:
        if len(sys.argv) < 3:
            print(f"Usage: inject_fault.py {kind} RANK[,RANK...]", file=sys.stderr)
            sys.exit(2)
        ranks = {int(r) for r in sys.argv[2].split(",")}
        mine = {pid for pid, (r, _, _) in procs.items() if r in ranks}
        victims = sorted(pid for pid in mine if procs[pid][1] not in mine)
        sig = signal.SIGSTOP if kind == "hang" else signal.SIGKILL

    if not victims or (kind != "node" and {procs[pid][0] for pid in victims} != ranks):
        print(
            f"{time.time():.6f}\nNO_VICTIM kind={kind} args={sys.argv[2:]} "
            f"ranks_here={sorted({r for r, _, _ in procs.values()})} on {os.uname().nodename}"
        )
        sys.exit(1)

    t = time.time()
    for pid in victims:
        try:
            os.kill(pid, sig)
        except OSError:
            pass
    print(f"{t:.6f}\nkind={kind} signal={sig.name} node={os.uname().nodename}")
    for pid in victims:
        print(f"pid={pid} rank={procs[pid][0]} cmd={procs[pid][2]}")


if __name__ == "__main__":
    main()
