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
"""Byte paths between two nodes with the engine's transfer agent, without a model.

Two processes, one per node, each with one GPU buffer and one pinned host buffer registered with the transfer agent.
Process A starts every transfer; process B is passive and can run a dummy GPU load whose step time is recorded, to
see whether transfers that touch its GPU disturb it.

Paths measured (A is where the request is, B is where the block is or goes):
  gpu_to_gpu_write    A's GPU -> B's GPU       what the ctx-to-gen hand-over does today
  gpu_from_gpu_read   A's GPU <- B's GPU       taking a block from the GPU that holds it
  gpu_from_host_read  A's GPU <- B's host      taking a block from host memory on another node
  gpu_to_host_write   A's GPU -> B's host      pushing a block to host memory on another node
  local_gpu_to_host / local_host_to_gpu        CUDA copies on A's own node

Run under srun with two tasks on two nodes:  python mover_probe.py <shared dir> [GiB per transfer] [repeats]
"""

import json
import os
import socket
import sys
import time

import torch

from tensorrt_llm.tensorrt_llm_transfer_agent_binding import (
    AgentDesc,
    BaseAgentConfig,
    MemoryDescs,
    MemoryType,
    NixlTransferAgent,
    TransferOp,
    TransferRequest,
    TransferState,
)


def wait_file(path, timeout=300.0):
    end = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > end:
            raise TimeoutError(path)
        time.sleep(0.05)


def main():
    work = sys.argv[1]
    gib = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    role = "A" if int(os.environ.get("SLURM_PROCID", "0")) == 0 else "B"
    peer = "B" if role == "A" else "A"
    n = int(gib * (1 << 30))
    torch.cuda.set_device(0)
    agent = NixlTransferAgent(
        BaseAgentConfig(
            f"probe-{role}",
            True,
            multi_thread=False,
            use_listen_thread=False,
            enable_telemetry=False,
            backend_params={"num_threads": "8"},
            rank=0 if role == "A" else 1,
            world_size=2,
        )
    )
    g = torch.empty(n, dtype=torch.uint8, device="cuda:0")
    h = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    g.fill_(1 if role == "A" else 7)
    h.fill_(2 if role == "A" else 9)
    torch.cuda.synchronize()
    agent.register_memory(MemoryDescs(MemoryType.VRAM, [(g.data_ptr(), n, 0)]))
    agent.register_memory(MemoryDescs(MemoryType.DRAM, [(h.data_ptr(), n, 0)]))
    me = dict(
        name=f"probe-{role}",
        host=socket.gethostname(),
        g=g.data_ptr(),
        h=h.data_ptr(),
        n=n,
        desc=agent.get_local_agent_desc().serialize().hex(),
    )
    tmp = os.path.join(work, f"{role}.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(me, fh)
    os.replace(tmp, os.path.join(work, f"{role}.json"))
    wait_file(os.path.join(work, f"{peer}.json"))
    with open(os.path.join(work, f"{peer}.json")) as fh:
        other = json.load(fh)
    agent.load_remote_agent(other["name"], AgentDesc.deserialize(bytes.fromhex(other["desc"])))
    print(role, "on", me["host"], "peer", other["host"], "bytes", n, flush=True)

    if role == "B":
        # dummy load: a matmul and a 1 GiB copy per step; step times in windows of 0.25 s
        wait_file(os.path.join(work, "load_on"), timeout=600.0)
        x = torch.randn(3072, 3072, device="cuda:0")
        src = torch.empty(1 << 30, dtype=torch.uint8, device="cuda:0")
        dst = torch.empty_like(src)
        out = open(os.path.join(work, "b_load.jsonl"), "w")
        win, t_win = [], time.time()
        while not os.path.exists(os.path.join(work, "done")):
            t0 = time.perf_counter()
            (x @ x).sum()
            dst.copy_(src)
            torch.cuda.synchronize()
            win.append(1000 * (time.perf_counter() - t0))
            if time.time() - t_win >= 0.25:
                win.sort()
                out.write(
                    json.dumps(
                        dict(
                            t=time.time(),
                            steps=len(win),
                            mean=sum(win) / len(win),
                            p50=win[len(win) // 2],
                            max=win[-1],
                        )
                    )
                    + "\n"
                )
                out.flush()
                win, t_win = [], time.time()
        out.close()
        return

    remote_g, remote_h = "g", "h"
    piece = [n]

    def xfer(op, remote):
        # fresh descriptor lists for every request: a list is not reused after it was handed to a request
        k = n // piece[0]
        local = MemoryDescs(
            MemoryType.VRAM, [(g.data_ptr() + i * piece[0], piece[0], 0) for i in range(k)]
        )
        there = MemoryDescs(
            MemoryType.VRAM if remote == "g" else MemoryType.DRAM,
            [(other[remote] + i * piece[0], piece[0], 0) for i in range(k)],
        )
        t0 = time.perf_counter()
        st = agent.submit_transfer_requests(TransferRequest(op, local, there, other["name"], None))
        state = st.wait(120000)
        dt = time.perf_counter() - t0
        assert state == TransferState.SUCCESS, state
        return dt

    def share(value):
        """Bytes of A's GPU buffer that do not hold `value`, now and half a second later."""
        torch.cuda.synchronize()
        now = int((g != value).sum())
        time.sleep(0.5)
        return [
            now,
            int((g != value).sum()),
        ]  # bytes that differ, right after the transfer and later

    results = []

    def run(phase):
        for _ in range(reps):
            row = []
            # A's GPU <- B's host: B's host holds 9 at first, later what A pushed
            want = 9 if not any(r["path"] == "gpu_to_host_write" for r in results) else 6
            g.fill_(0)
            torch.cuda.synchronize()  # the fill must be over before bytes arrive from the network
            dt = xfer(TransferOp.READ, remote_h)
            row.append(
                dict(path="gpu_from_host_read", s=dt, t0=time.time() - dt, arrived=share(want))
            )
            # A's GPU -> B's GPU, then read it back
            g.fill_(5)
            torch.cuda.synchronize()
            dt = xfer(TransferOp.WRITE, remote_g)
            time.sleep(0.5)
            g.fill_(0)
            torch.cuda.synchronize()  # the fill must be over before bytes arrive from the network
            dt2 = xfer(TransferOp.READ, remote_g)
            row.append(dict(path="gpu_to_gpu_write", s=dt, t0=time.time() - dt, arrived=share(5)))
            row.append(
                dict(
                    path="gpu_from_gpu_read",
                    s=dt2,
                    t0=time.time() - dt2,
                    arrived=row[-1]["arrived"],
                )
            )
            # A's GPU -> B's host, then read it back
            g.fill_(6)
            torch.cuda.synchronize()
            dt = xfer(TransferOp.WRITE, remote_h)
            time.sleep(0.5)
            g.fill_(0)
            torch.cuda.synchronize()  # the fill must be over before bytes arrive from the network
            xfer(TransferOp.READ, remote_h)
            row.append(dict(path="gpu_to_host_write", s=dt, t0=time.time() - dt, arrived=share(6)))
            # local copies
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            h.copy_(g)
            torch.cuda.synchronize()
            row.append(dict(path="local_gpu_to_host", s=time.perf_counter() - t0, t0=time.time()))
            t0 = time.perf_counter()
            g.copy_(h)
            torch.cuda.synchronize()
            row.append(dict(path="local_host_to_gpu", s=time.perf_counter() - t0, t0=time.time()))
            for r in row:
                r.update(phase=phase, piece=piece[0])
                print(
                    "RESULT",
                    phase,
                    "piece %d MiB" % (piece[0] >> 20),
                    r["path"],
                    "%.2f GiB/s" % (gib / r["s"]),
                    "wrong bytes",
                    r.get("arrived"),
                    flush=True,
                )
            results.extend(row)
            with open(os.path.join(work, "a_tests.partial.json"), "w") as fh:
                json.dump(dict(gib=gib, results=results), fh)

    for mib in (32, 1024, 2048):
        piece[0] = mib << 20
        run("peer_idle")
    piece[0] = 32 << 20
    open(os.path.join(work, "load_on"), "w").close()
    time.sleep(6.0)  # the load alone, before any transfer
    t_quiet_end = time.time()
    run("peer_loaded")
    time.sleep(2.0)
    open(os.path.join(work, "done"), "w").close()
    with open(os.path.join(work, "a_tests.json"), "w") as fh:
        json.dump(dict(gib=gib, quiet_until=t_quiet_end, results=results), fh, indent=1)


if __name__ == "__main__":
    main()
