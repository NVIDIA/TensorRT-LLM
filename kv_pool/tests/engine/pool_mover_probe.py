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
"""The pool's mover on real KV memory: two nodes, two ranks on each, the real page manager, no model.

Every rank builds the KV page manager that the engine runs, with the three block regions of GLM with NVFP4 KV,
and allocates request caches in it, so the slots are real slots of a chunked CUDA virtual-memory pool. As in the
engine, a first transfer agent registers the pool (the ctx-to-gen transceiver does that). Then the pool's own
mover registers the same memory again, plus a piece of pinned host memory.

Rank 0 drives; the other ranks only stay alive. Measured, with every byte checked:

  gpu_from_gpu   read a request's blocks from another rank's GPU slots into own GPU slots
  gpu_to_host    write own GPU blocks into another rank's host memory, then read them back
  local          copy between own GPU slots and own host memory
  two at once    two reads at the same time from two ranks

each for the rank on the same node and for ranks on the other node, with slots in the order the page manager
gave them and in a shuffled order (no two blocks next to each other).

Run under srun with 4 tasks on 2 nodes:  python pool_mover_probe.py <shared dir> [blocks per request] [own|shared]
"""

import importlib.util
import json
import os
import pickle
import socket
import sys
import threading
import time

import numpy as np
import torch

_KV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "kv_pool", os.path.join(_KV, "__init__.py"), submodule_search_locations=[_KV]
)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["kv_pool"] = _mod
_spec.loader.exec_module(_mod)

from kv_pool.mover.nixl import (  # noqa: E402
    READ,
    VRAM,
    WRITE,
    HostMemory,
    Layout,
    LocalCopier,
    NixlMover,
    gpu_numa_node,
    host_bytes,
    host_layout,
    pieces,
)
from tensorrt_llm import tensorrt_llm_transfer_agent_binding as tab  # noqa: E402
from tensorrt_llm.runtime.kv_cache_manager_v2 import (  # noqa: E402
    DEFAULT_BEAM_INDEX,
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    GpuCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
    LayerGroupId,
    LayerId,
    ReuseScope,
    TokenId,
)

TPB = 64
SIZES = (79 * 64 * 352, 22 * 64 * 132)  # Packed FP8RoPE MLA records and indexer rows
ROLES = ("key", "index_key")
SCOPE = ReuseScope(lora_id=None)
_tok = [0]


def tokens(n):
    a = _tok[0]
    _tok[0] += n
    return [TokenId(i) for i in range(a, a + n)]


def wait_file(path, timeout=600.0):
    end = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > end:
            raise TimeoutError(path)
        time.sleep(0.05)


def request(mgr, nblocks, commit=True):
    """A request cache over nblocks full blocks. Returns (cache, slot ids)."""
    toks = tokens(nblocks * TPB + 1)
    kv = mgr.create_kv_cache(SCOPE, toks)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        assert kv.resume(s.cuda_stream), "resume refused"
        assert kv.resize(len(toks)), "resize refused"
        if commit:
            kv.commit(toks[: nblocks * TPB])
    s.synchronize()
    slots = [
        int(x)
        for x in list(kv.get_base_page_indices(LayerGroupId(0), DEFAULT_BEAM_INDEX))[:nblocks]
    ]
    return kv, np.asarray(slots, np.int64)


def view(base, stride, size, nslots, dev):
    assert stride == size, (stride, size)

    class W:
        pass

    w = W()
    w.__cuda_array_interface__ = dict(
        shape=(nslots, stride), typestr="|u1", data=(int(base), False), version=2
    )
    return torch.as_tensor(w, device=f"cuda:{dev}")


def pattern(rank, region, slots):
    return ((rank * 53 + region * 17 + np.asarray(slots, np.int64) * 7 + 1) % 251).astype(np.uint8)


def runs(slots):
    return int((np.diff(slots) != 1).sum()) + 1


def placement(addr, dev):
    """Where things are on the node.

    The NUMA nodes of the host memory, of the GPU, of the network cards, and of the CPUs this process may run on.
    """
    import glob

    out = {}
    try:
        best = None
        for line in open("/proc/self/numa_maps"):
            start = int(line.split()[0], 16)
            if start <= addr and (best is None or start > best[0]):
                best = (start, line)
        out["host_memory"] = " ".join(
            t for t in best[1].split() if t[0] == "N" or t.startswith("kernelpagesize")
        )
    except Exception as e:  # noqa: BLE001
        out["host_memory"] = repr(e)
    try:
        pr = torch.cuda.get_device_properties(dev)
        path = f"/sys/bus/pci/devices/{pr.pci_domain_id:04x}:{pr.pci_bus_id:02x}:{pr.pci_device_id:02x}.0/numa_node"
        out["gpu_numa"] = open(path).read().strip()
    except Exception as e:  # noqa: BLE001
        out["gpu_numa"] = repr(e)
    try:
        out["nic_numa"] = {
            os.path.basename(os.path.dirname(os.path.dirname(f))): open(f).read().strip()
            for f in sorted(glob.glob("/sys/class/infiniband/*/device/numa_node"))
        }
    except Exception as e:  # noqa: BLE001
        out["nic_numa"] = repr(e)
    try:
        cpus = os.sched_getaffinity(0)
        nodes = {}
        for f in sorted(glob.glob("/sys/devices/system/node/node*/cpulist")):
            ids = set()
            for part in open(f).read().strip().split(","):
                if part:
                    lo, _, hi = part.partition("-")
                    ids.update(range(int(lo), int(hi or lo) + 1))
            nodes[os.path.basename(os.path.dirname(f))] = len(ids & cpus)
        out["cpus"] = dict(count=len(cpus), per_node={k: v for k, v in nodes.items() if v})
    except Exception as e:  # noqa: BLE001
        out["cpus"] = repr(e)
    return out


def main():
    work = sys.argv[1]
    nblk = int(sys.argv[2]) if len(sys.argv) > 2 else 2241
    mode = sys.argv[3] if len(sys.argv) > 3 else "own"
    me = int(os.environ.get("SLURM_PROCID", "0"))
    world = int(os.environ.get("SLURM_NTASKS", "4"))
    dev = int(os.environ.get("SLURM_LOCALID", "0"))
    node = socket.gethostname()
    torch.cuda.set_device(dev)
    torch.cuda.init()
    info = dict(rank=me, node=node, dev=dev)
    gpu_slots = 3 * nblk + 6000
    mgr = KVCacheManager(
        KVCacheManagerConfig(
            tokens_per_block=TPB,
            cache_tiers=[GpuCacheTierConfig(quota=gpu_slots * sum(SIZES))],
            layers=[
                AttentionLayerConfig(
                    layer_id=LayerId(0),
                    buffers=[BufferConfig(role=DataRole(r), size=s) for r, s in zip(ROLES, SIZES)],
                    sliding_window_size=None,
                    num_sink_tokens=None,
                )
            ],
            enable_partial_reuse=False,
            reuse_match_backoff=0,
        )
    )
    regions = [
        (int(d.base), int(d.stride), int(d.size))
        for d in mgr.get_aggregated_pages(list(mgr.all_buffer_ids))
    ]
    nslots = int(mgr.pool_group_descs[0].num_slots)
    name = f"pool-{me}"
    gpu = Layout(VRAM, dev, regions, nslots, name, node)
    info.update(regions=regions, nslots=nslots)
    print(me, "on", node, "gpu", dev, "regions", regions, "slots", nslots, flush=True)

    # holes in the slot space, so that a request's slots are not one run
    small = [request(mgr, 37, commit=False)[0] for _ in range(60)]
    for kv in small[::2]:
        kv.close()
    keep = []
    chains = {}
    for label in ("src", "dst1", "dst2"):
        kv, slots = request(mgr, nblk)
        keep.append(kv)
        chains[label] = slots
    info["runs"] = {k: runs(v) for k, v in chains.items()}

    # the engine's transceiver registers the pool with its own agent first
    t0 = time.perf_counter()
    trx = tab.NixlTransferAgent(
        tab.BaseAgentConfig(
            f"trx-{me}",
            True,
            multi_thread=False,
            use_listen_thread=False,
            enable_telemetry=False,
            backend_params={"num_threads": "8"},
            rank=me,
            world_size=world,
        )
    )
    trx_descs = tab.MemoryDescs(tab.MemoryType.VRAM, [(a, e - a, dev) for a, e in gpu.spans()])
    trx.register_memory(trx_descs)
    info["trx_register_s"] = time.perf_counter() - t0

    host_gib = float(os.environ.get("PROBE_HOST_GIB", "0"))
    host_slots = max(2 * nblk + 64, int(host_gib * 2**30) // gpu.block_bytes)
    t0 = time.perf_counter()
    if os.environ.get("PROBE_HOST", "mmap") == "pinned":
        hbuf = torch.empty(host_bytes(host_slots, gpu), dtype=torch.uint8, pin_memory=True)
        hbuf.fill_(0)
        haddr, hsize = hbuf.data_ptr(), hbuf.numel()
    else:
        # as the pool does it: pages come with the registration, on the GPU's NUMA node unless PROBE_BIND=none
        bind = os.environ.get("PROBE_BIND", "gpu")
        node_of_gpu = gpu_numa_node(dev)
        want = (
            node_of_gpu
            if bind == "gpu"
            else (1 - node_of_gpu if bind == "other" and node_of_gpu is not None else None)
        )
        hbuf = HostMemory(host_bytes(host_slots, gpu), numa_node=want)
        haddr, hsize = hbuf.address, hbuf.nbytes
        info["bound_to"] = hbuf.numa_node
    info["host_alloc_s"] = time.perf_counter() - t0
    info["host_gib"] = hsize / 2**30
    host = host_layout(haddr, host_slots, gpu, name, node)

    t0 = time.perf_counter()
    if mode == "shared":
        mover = NixlMover.__new__(NixlMover)
        mover._b, mover.name, mover.max_ranges, mover.poll_s = tab, f"trx-{me}", 4096, 0.0002
        mover.agent, mover._registered, mover.peers = trx, [], set()
        mover.stats = dict(
            reads=0,
            writes=0,
            bytes_read=0,
            bytes_written=0,
            read_s=0.0,
            write_s=0.0,
            ranges=0,
            requests=0,
        )
        gpu.owner = host.owner = name = f"trx-{me}"
    else:
        mover = NixlMover(name, me, world)
        try:
            mover.register(gpu)
            info["second_register"] = "ok"
        except Exception as e:  # noqa: BLE001 - this is the question the probe asks
            info["second_register"] = repr(e)
            print(me, "SECOND REGISTRATION FAILED", repr(e), flush=True)
    info["pool_register_gpu_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mover.register(host)
    info["pool_register_host_s"] = time.perf_counter() - t0
    info["placement"] = placement(haddr, dev)
    print(me, "PLACEMENT", json.dumps(info["placement"]), flush=True)

    # fill the source chain: every byte of slot s, region r is pattern(rank, r, s)
    views = [view(b, st, sz, nslots, dev) for b, st, sz in regions]
    st = torch.as_tensor(chains["src"], device=f"cuda:{dev}")
    for r, v in enumerate(views):
        v[st] = torch.as_tensor(pattern(me, r, chains["src"]), device=f"cuda:{dev}")[:, None]
    torch.cuda.synchronize()

    info.update(name=name, desc=mover.desc(), gpu=gpu, host=host, chains=chains)
    tmp = os.path.join(work, f"p{me}.pkl.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(info, fh)
    os.replace(tmp, os.path.join(work, f"p{me}.pkl"))
    peers = {}
    for p in range(world):
        if p == me:
            continue
        wait_file(os.path.join(work, f"p{p}.pkl"))
        with open(os.path.join(work, f"p{p}.pkl"), "rb") as fh:
            peers[p] = pickle.load(fh)
        mover.add_peer(peers[p]["name"], peers[p]["desc"])
    print(
        me,
        "setup",
        {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in info.items()
            if k
            in (
                "trx_register_s",
                "host_alloc_s",
                "host_gib",
                "pool_register_gpu_s",
                "pool_register_host_s",
                "second_register",
                "runs",
            )
        },
        flush=True,
    )

    driver = int(os.environ.get("PROBE_DRIVER", "0"))
    quick = os.environ.get("PROBE_QUICK", "0") == "1"
    if me != driver:
        wait_file(os.path.join(work, "done"), timeout=1500.0)
        return

    out = []
    gib = nblk * sum(SIZES) / 2**30
    rng = np.random.default_rng(1)

    def check_gpu(lslots, src_rank, src_slots):
        """Wrong bytes in my GPU slots, against the pattern of the slots they were copied from."""
        torch.cuda.synchronize()
        lt = torch.as_tensor(lslots, device=f"cuda:{dev}")
        bad = 0
        for r, v in enumerate(views):
            want = torch.as_tensor(pattern(src_rank, r, src_slots), device=f"cuda:{dev}")[:, None]
            bad += int((v[lt] != want).sum())
        return bad

    def clear(lslots):
        lt = torch.as_tensor(lslots, device=f"cuda:{dev}")
        for v in views:
            v[lt] = 0
        torch.cuda.synchronize()

    def record(case, peer, order, dt, bad, nranges, extra=None):
        where = "same node" if peer is not None and peers[peer]["node"] == node else "other node"
        row = dict(
            case=case,
            peer=peer,
            where=where if peer is not None else "own rank",
            order=order,
            s=dt,
            gib_s=gib / dt,
            wrong_bytes=bad,
            ranges=nranges,
            my_gpu=dev,
            my_gpu_numa=info["placement"].get("gpu_numa"),
            peer_gpu=peers[peer]["dev"] if peer is not None else dev,
            peer_host=(peers[peer] if peer is not None else info)["placement"]
            .get("host_memory", "")
            .split(" ")[0],
        )
        row.update(extra or {})
        out.append(row)
        print("RESULT", json.dumps(row), flush=True)
        with open(os.path.join(work, "results.partial.json"), "w") as fh:
            json.dump(out, fh)

    def orders(n):
        yield "as allocated", np.arange(n)
        yield "shuffled", rng.permutation(n)

    for p, pi in sorted(peers.items()):
        # the first transfer with a rank also sets up the connection
        t0 = time.perf_counter()
        mover.move(READ, gpu, chains["dst1"][:8], pi["gpu"], pi["chains"]["src"][:8])
        t1 = time.perf_counter()
        mover.move(READ, gpu, chains["dst1"][:8], pi["host"], np.arange(8))
        t2 = time.perf_counter()
        print(
            "RESULT",
            json.dumps(dict(case="first_contact", peer=p, gpu_s=t1 - t0, host_s=t2 - t1)),
            flush=True,
        )
        for max_ranges in (4096,) if quick else (4096, 512, 1 << 20):
            mover.max_ranges = max_ranges
            for order, perm in orders(nblk):
                if (max_ranges != 4096 or quick) and order == "shuffled" and quick:
                    continue
                if max_ranges != 4096 and order == "as allocated":
                    continue
                ls, rs = chains["dst1"], pi["chains"]["src"][perm]
                clear(ls)
                try:
                    t0 = time.perf_counter()
                    mover.move(READ, gpu, ls, pi["gpu"], rs)
                    dt = time.perf_counter() - t0
                    record(
                        "gpu_from_gpu",
                        p,
                        order,
                        dt,
                        check_gpu(ls, p, rs),
                        int(pieces(gpu, ls, pi["gpu"], rs)[0].size),
                        dict(max_ranges=max_ranges),
                    )
                except Exception as e:  # noqa: BLE001 - every case is reported
                    print(
                        "RESULT",
                        json.dumps(dict(case="gpu_from_gpu", peer=p, order=order, error=repr(e))),
                        flush=True,
                    )
        mover.max_ranges = 4096
        for order, perm in orders(nblk):
            if quick and order == "shuffled":
                continue
            ls = chains["src"]
            # host slots handed out in the direction of the GPU slots, as the master does
            top = pi["host"].nslots
            hs = (
                (top - 1 - np.arange(nblk)[::-1])[perm]
                if order == "as allocated"
                else np.arange(nblk)[perm]
            )
            try:
                t0 = time.perf_counter()
                mover.move(WRITE, gpu, ls, pi["host"], hs)
                dt = time.perf_counter() - t0
                time.sleep(0.3)
                clear(chains["dst2"])
                t1 = time.perf_counter()
                mover.move(READ, gpu, chains["dst2"], pi["host"], hs)
                dt2 = time.perf_counter() - t1
                bad = check_gpu(chains["dst2"], me, ls)
                n = int(pieces(gpu, ls, pi["host"], hs)[0].size)
                record("gpu_to_host", p, order, dt, bad, n)
                record("gpu_from_host", p, order, dt2, bad, n)
            except Exception as e:  # noqa: BLE001
                print(
                    "RESULT",
                    json.dumps(dict(case="gpu_to_host", peer=p, order=order, error=repr(e))),
                    flush=True,
                )

    # own GPU <-> own host
    try:
        lc = LocalCopier()
        hs = np.arange(nblk)[::-1]
        t0 = time.perf_counter()
        lc.copy(host, hs, gpu, chains["src"])
        dt = time.perf_counter() - t0
        clear(chains["dst2"])
        t1 = time.perf_counter()
        lc.copy(gpu, chains["dst2"], host, hs)
        dt2 = time.perf_counter() - t1
        bad = check_gpu(chains["dst2"], me, chains["src"])
        record(
            "local_gpu_to_host",
            None,
            "as allocated",
            dt,
            bad,
            int(pieces(host, hs, gpu, chains["src"])[0].size),
        )
        record(
            "local_host_to_gpu",
            None,
            "as allocated",
            dt2,
            bad,
            int(pieces(gpu, chains["dst2"], host, hs)[0].size),
        )
    except Exception as e:  # noqa: BLE001
        print("RESULT", json.dumps(dict(case="local", error=repr(e))), flush=True)

    # two reads at once, from two ranks of the other node if there are two, else from any two
    far = [p for p, pi in sorted(peers.items()) if pi["node"] != node] or sorted(peers)
    pair = (far + sorted(peers))[:2]
    if len(pair) == 2:
        for order, perm in orders(nblk):
            clear(chains["dst1"])
            clear(chains["dst2"])
            res = {}

            def one(tag, ls, p, rs):
                torch.cuda.set_device(dev)
                t0 = time.perf_counter()
                try:
                    mover.move(READ, gpu, ls, peers[p]["gpu"], rs)
                    res[tag] = time.perf_counter() - t0
                except Exception as e:  # noqa: BLE001
                    res[tag] = repr(e)

            jobs = [
                ("a", chains["dst1"], pair[0], peers[pair[0]]["chains"]["src"][perm]),
                ("b", chains["dst2"], pair[1], peers[pair[1]]["chains"]["src"][perm]),
            ]
            workers = [threading.Thread(target=one, args=j) for j in jobs]
            t0 = time.perf_counter()
            for t in workers:
                t.start()
            for t in workers:
                t.join()
            dt = time.perf_counter() - t0
            bad = sum(check_gpu(ls, p, rs) for _, ls, p, rs in jobs)
            row = dict(
                case="two_reads_at_once",
                peers=pair,
                order=order,
                s=dt,
                gib_s=2 * gib / dt,
                wrong_bytes=bad,
                each=[res.get("a"), res.get("b")],
            )
            out.append(row)
            print("RESULT", json.dumps(row), flush=True)

    with open(os.path.join(work, "results.json"), "w") as fh:
        json.dump(
            dict(
                blocks=nblk,
                gib=gib,
                mode=mode,
                driver=driver,
                setup={
                    k: v
                    for k, v in info.items()
                    if k
                    in (
                        "trx_register_s",
                        "host_alloc_s",
                        "host_gib",
                        "pool_register_gpu_s",
                        "pool_register_host_s",
                        "second_register",
                        "runs",
                        "nslots",
                    )
                },
                results=out,
                stats=mover.stats,
            ),
            fh,
            indent=1,
        )
    print("wrong bytes total", sum(r.get("wrong_bytes", 0) for r in out), flush=True)
    open(os.path.join(work, "done"), "w").close()


if __name__ == "__main__":
    try:
        main()
    finally:
        if (
            os.environ.get("SLURM_PROCID", "0") == os.environ.get("PROBE_DRIVER", "0")
            and len(sys.argv) > 1
        ):
            open(os.path.join(sys.argv[1], "done"), "w").close()
