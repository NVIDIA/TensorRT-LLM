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
"""Stand-ins for the context side's CPU tests (kv_pool/ctx_side.py), around the real in-process Directory
(kv_pool/directory.py) on a fake clock: gen_fakes' synchronous router between it and its peers, behind one lock (the
pool's own threads and a late mover post through it too); the context rank's directory client with injected
timeouts; a mover per machine over the real Mover that runs an engine's task when it runs it (at the post, or later)
after asking the copy streams whether a queued copy still writes its pages, answers the engine and the directory as
MoverServer does, and runs the directory's landing checks; a generation rank played by hand (it pre-copies the
writer's bytes into whatever grains the directory plans); device pages in host memory; and `World`, the whole
context rank wired up (two machines' arenas, this machine's rank areas carved out of its export, the copy streams of
dataplane_fakes). Not a test module."""

import ctypes
import itertools
import threading
import time
from types import SimpleNamespace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from dataplane_fakes import FakeCudart, StreamOrderedCopies, load_kv_pool

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool.layout import (  # noqa: E402
    GroupSpec,
    PoolLayout,
    RegionSpec,
)
from tensorrt_llm._torch.pyexecutor.kv_pool.protocol import GRAIN_BYTES, Grains  # noqa: E402

SEG = 16 << 20  # 32 grains
TPB = 4
SB = 4  # blocks per segment (32 in the pool)
WIN, FA = 0, 1  # ours: layer group 0 is a window group
WINDOW_TOKENS = 16
WINDOW_BLOCKS = (
    WINDOW_TOKENS // TPB
)  # no sinks, no rewind tail: an end's snapshot is its last 4 blocks
#: (bytes, element) per region: small pages (one grain each), two regions per group, a BF16 drafter region
FA_REGIONS = ((24 << 10, "e4m3"), (40 << 10, "e4m3"))
WIN_REGIONS = ((48 << 10, "e4m3"), (16 << 10, "bf16"))
CTX_MACHINE, GEN_MACHINE = "m0", "m1"
RING_GRAINS, CHECK_GRAINS = 16, 8


def small_layout() -> PoolLayout:
    win = GroupSpec(WIN, WINDOW_TOKENS, tuple(RegionSpec(n, n, el) for n, el in WIN_REGIONS))
    fa = GroupSpec(FA, None, tuple(RegionSpec(n, n, el) for n, el in FA_REGIONS))
    return PoolLayout(TPB, (win, fa)).check()


def page_data(group: int, seed: int) -> bytes:
    """Finite KV bytes of one page of `group` (e4m3 bytes below 0x7F, BF16 halves of finite floats)."""
    rng = np.random.default_rng(seed)
    out = b""
    for n, element in FA_REGIONS if group == FA else WIN_REGIONS:
        if element == "e4m3":
            out += rng.integers(0, 0x7F, n, dtype=np.uint8).tobytes()
        else:
            out += (
                (rng.standard_normal(n // 2).astype(np.float32).view(np.uint32) >> 16)
                .astype("<u2")
                .tobytes()
            )
    return out


def xxh3(data: bytes) -> int:
    import xxhash

    return xxhash.xxh3_64(data).intdigest()


def chain(n: int, seed: int = 0) -> List[bytes]:
    """n distinct 16 B block hashes (a request's chain); chains of one seed share their leading blocks."""
    return [
        bytes([seed & 0xFF, (seed >> 8) & 0xFF]) + i.to_bytes(4, "little") + bytes(10)
        for i in range(n)
    ]


def snapshot_blocks(end: int) -> List[int]:
    """The blocks of end `end`'s window snapshot in snapshot order (scheduler.endpoint_unit_blocks of this layout)."""
    return list(range(max(0, end - WINDOW_BLOCKS), end))


def fake_cumem_export(
    machine: str,
    segments: int,
    role: str = "gen",
    numas: int = 1,
    devices_by_numa: Optional[Mapping[int, Sequence[int]]] = None,
) -> dict:
    """Another machine's export as its mover sends it: a cuMem arena of `segments` segments on each of `numas` NUMA
    nodes (RemoteArenas imports it with the test's importer; the directory reads its shape), and the machine's role
    (ctx_side.ReaderLimits). With `devices_by_numa`, each segment row names its forwarding GPU as a real arena's
    does (arena.CuMemArena.create: a node's GPUs in turn), which remote.slot_numa reads."""

    def row(n: int, s: int) -> dict:
        cards = list((devices_by_numa or {}).get(n, ()))
        return {"seg": s, "forward": int(cards[s % len(cards)])} if cards else {"seg": s}

    return {
        "kind": "cumem",
        "machine": machine,
        "pid": 1,
        "segment_bytes": SEG,
        "grain_bytes": GRAIN_BYTES,
        "numa": {str(n): [row(n, s) for s in range(segments)] for n in range(numas)},
        "machine_role": role,
    }


def mover_config(
    ring_grains: int = RING_GRAINS,
    check_grains: int = CHECK_GRAINS,
    slots: int = 1,
    pad_grains: int = 0,
) -> dict:
    """The part of a context machine's mover config hello_export reads: its role and its ranks' areas."""
    mib = GRAIN_BYTES / (1 << 20)
    return {
        "machine_role": "ctx",
        "rank_areas": {
            "slots": slots,
            "ring_mib": ring_grains * mib,
            "check_mib": check_grains * mib,
            "pad_mib": pad_grains * mib,
        },
    }


class FakeGenSource:
    """mover.GenSource over fake generation HBM: per (instance, rank) a Device whose full-attention page p is what
    that rank holds at page index p. `flip`: the next read finds one bit off in its first page (its bytes broke on
    the way); `fail`: the next read raises; `unsafe`: the next read raises mover.PadUnsafe (it may still write),
    whose `ended` (appended to `ended`) the test sets once that read is to have ended -- `close` sets them all.
    `reads`: (instance, rank, generation, pages) of every read."""

    def __init__(self):
        self.hbm: Dict[Tuple[str, int], Device] = {}
        self.flip = 0
        self.fail = 0
        self.unsafe = 0
        self.ended: List[threading.Event] = []
        self.reads: List[tuple] = []
        self.connected: Dict[str, dict] = {}

    def connect(self, sources):
        self.connected.update(sources)

    def read(self, instance, rank, generation, pages, dsts, timeout_s):
        self.reads.append((instance, int(rank), int(generation), list(pages)))
        if self.fail:
            self.fail -= 1
            raise RuntimeError("an injected NIC read failure")
        if self.unsafe:
            self.unsafe -= 1
            self.ended.append(threading.Event())
            raise km.PadUnsafe(
                "an injected NIC read that could not be stopped", ended=self.ended[-1]
            )
        device = self.hbm[(instance, int(rank))]
        for i, (page, spans) in enumerate(zip(pages, dsts)):
            data = bytearray(device.read(FA, int(page)))
            if i == 0 and self.flip:
                self.flip -= 1
                data[7] ^= 0x01
            done = 0
            for (
                address,
                n,
            ) in spans:  # the page's bytes over its spans (they may hold more: whole grains)
                n = min(int(n), len(data) - done)
                if n <= 0:
                    break
                ctypes.memmove(address, bytes(data[done : done + n]), n)
                done += n

    def close(self):
        for ended in self.ended:
            ended.set()


# ---------------------------------------------------------------------------------------------------------------
# device pages in host memory


class Device:
    """Page i of group g, region r at bases[(g, r)] + i * size (separate pools per region, as a V2 layout has)."""

    def __init__(self, slots: int = 64):
        self.slots = slots
        self._bufs = {}
        for group, regions in ((FA, FA_REGIONS), (WIN, WIN_REGIONS)):
            for r, (n, _el) in enumerate(regions):
                self._bufs[(group, r)] = (ctypes.c_ubyte * (n * slots))()

    def regions(self, group: int, page_index: int) -> List[Tuple[int, int]]:
        if not 0 <= page_index < self.slots:
            raise IndexError(f"page {page_index} of a {self.slots}-slot device")
        sizes = FA_REGIONS if group == FA else WIN_REGIONS
        return [
            (ctypes.addressof(self._bufs[(group, r)]) + page_index * n, n)
            for r, (n, _el) in enumerate(sizes)
        ]

    def write(self, group: int, page_index: int, data: bytes) -> None:
        done = 0
        for address, n in self.regions(group, page_index):
            ctypes.memmove(address, data[done : done + n], n)
            done += n

    def read(self, group: int, page_index: int) -> bytes:
        return b"".join(ctypes.string_at(a, n) for a, n in self.regions(group, page_index))


def write_runs(arena, runs, data: bytes) -> None:
    done = 0
    for g in runs:
        n = min(g.count * GRAIN_BYTES, len(data) - done)
        ctypes.memmove(arena.address(g), data[done : done + n], n)
        done += n


def read_runs(arena, runs, nbytes: int) -> bytes:
    out, left = b"", nbytes
    for g in runs:
        n = min(g.count * GRAIN_BYTES, left)
        out += ctypes.string_at(arena.address(g), n)
        left -= n
    return out


def request_transfers(rid: int, pages):
    """A RequestTransfers stand-in: request_id and pages of (block_hash, layer_group_id, page_index)."""
    return SimpleNamespace(
        request_id=rid,
        pages=[SimpleNamespace(block_hash=h, layer_group_id=g, page_index=i) for h, g, i in pages],
    )


# ---------------------------------------------------------------------------------------------------------------
# the directory's peers


class InProcClient:
    """client.DirectoryClient's interface (one hello at construction, request / send, on_message) over the World's
    router as peer `peer`. A request is answered at once; "unknown" (the client's timeout) while `down`, for an op in
    `hold` (never posted), or for an op in `late` (posted, and its late answer handled as client._late does: a bind
    grant goes back with load_done). `calls`: everything sent, (op, fields)."""

    def __init__(
        self, world: "World", peer: str, role: str, machine: str, on_message=None, **hello
    ):
        self.world = world
        self.peer = peer
        self.on_message = on_message
        self.down = False
        self.hold: set = set()
        self.late: set = set()
        self.calls: List[Tuple[str, dict]] = []
        self._seq = itertools.count(1)
        world.router.peers[peer] = self._pushed
        self.hello = self.request("hello", role=role, machine=machine, **hello)
        assert self.hello["status"] == "ok", self.hello

    def _pushed(self, msg: dict, payload: bytes) -> None:
        if self.on_message is not None:
            self.on_message(msg, payload)

    def request(
        self,
        op: str,
        payload: bytes = b"",
        timeout: Optional[float] = None,
        timeout_s: Optional[float] = None,
        **fields,
    ) -> dict:
        self.calls.append((op, dict(fields)))
        if self.down or op in self.hold:
            return {"status": "unknown", "why": "timeout"}
        seq = next(self._seq)
        with self.world.lock:
            self.world.router.post({"op": op, "peer": self.peer, "seq": seq, **fields}, payload)
            got = self.world.router.answers.pop((self.peer, seq), None)
        if got is None:
            return {"status": "unknown", "why": "timeout"}
        answer = dict(got[0], payload=got[1])
        if op in self.late:
            if op == "bind" and answer.get("grant"):
                self.send(
                    "load_done", rid=answer.get("rid", fields.get("rid")), grant=answer["grant"]
                )
            return {"status": "unknown", "why": "timeout"}
        return answer

    def send(self, op: str, payload: bytes = b"", **fields) -> bool:
        self.calls.append((op, dict(fields)))
        if self.down:
            return False
        self.world.post({"op": op, "peer": self.peer, **fields}, payload)
        return True

    def ops(self, op: str) -> List[dict]:
        return [f for o, f in self.calls if o == op]


class Mover:
    """A machine's mover over the real Mover of its arena. An engine's task (`post`, mover.MoverLink's interface)
    runs when posted (`delay_s` None), on a thread `delay_s` later -- as late as a real mover may -- or when the test
    says (`holding`, `run_held`); its answer goes to the engine, then to the directory (MoverServer's replies). The
    directory's `copied` is a landing check, answered `landed` at once. Before a task reads its grains, every copy
    stream is asked whether a queued copy still writes them (StreamOrderedCopies.host_read: a violation if so)."""

    def __init__(
        self,
        world: "World",
        arena,
        layout: PoolLayout,
        streams,
        delay_s: Optional[float] = None,
        gen_source=None,
        pull_areas=(),
    ):
        self.world = world
        self.arena = arena
        self.machine = arena.machine
        self.peer = f"mv:{self.machine}"
        self.mover = km.Mover(
            arena, layout, threads=1, gen_source=gen_source, pull_areas=pull_areas
        )
        self.streams = list(streams)
        self.delay_s = delay_s
        self.held: List[tuple] = []
        self.holding = False
        self.results: List[Tuple[dict, str, dict, bytes]] = []  # (task, op, fields, payload)
        self._ids = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        world.router.peers[self.peer] = self.on_directory

    def post(self, header, payload=b"", on_result=None, timeout=5.0):
        with self._lock:
            self._ids += 1
            header = dict(header, task=self._ids, machine=self.machine)
            if self.holding:
                self.held.append((header, payload, on_result))
                return header["task"]
        if self.delay_s is None:
            self._run(header, payload, on_result)
        else:

            def later():
                if not self._stop.wait(self.delay_s):
                    self._run(header, payload, on_result)

            t = threading.Thread(target=later)
            t.start()
            self._threads.append(t)
        return header["task"]

    def run_held(self, count: Optional[int] = None):
        """Run the held tasks (the first `count` of them, still holding the rest; all: stop holding)."""
        with self._lock:
            if count is None:
                held, self.held, self.holding = self.held, [], False
            else:
                held, self.held = self.held[:count], self.held[count:]
        for header, payload, on_result in held:
            self._run(header, payload, on_result)

    def _reads(self, task: dict) -> None:
        """The task's grains as its CPU touches them: read (a check), or written first (a pull's landing pad)."""
        for page in task.get("pages") or ():  # (a fence_source names none)
            for numa, seg, off, count in page:
                address = self.arena.address(Grains(self.machine, numa, seg, off, count))
                for st in self.streams:
                    if task.get("kind") == "pull":
                        st.host_write(address, count * GRAIN_BYTES)
                    else:
                        st.host_read(address, count * GRAIN_BYTES)

    def _run(self, header, payload, on_result):
        self._reads(header)

        def follow_up(
            op, fields, out
        ):  # a pad pull's `pull_ended`, to the engine alone (the answer goes below)
            if op == "pull_ended" and on_result is not None:
                on_result(op, fields, out)

        op, fields, out = self.mover.run(header, payload, timeout=30, replies=[follow_up])
        with self._lock:
            self.results.append((header, op, fields, out))
        if on_result is not None:
            on_result(op, fields, out)
        if header.get("kind") == "fence_source":  # (a rank's own: never the directory's)
            return
        if fields.get("pull") in (
            None,
            "read",
        ):  # MoverServer: a pull that checked nothing is the engine's alone
            self.world.post({"op": op, "peer": self.peer, **fields}, out)

    def on_directory(self, msg: dict, payload: bytes) -> None:
        if msg.get("op") != "copied":
            return
        task = {k: v for k, v in msg.items() if k != "op"}
        task["kind"] = "land"
        task.setdefault("machine", self.machine)
        self._reads(task)
        op, fields, out = self.mover.run(task, payload, timeout=30)
        with self._lock:
            self.results.append((task, op, fields, out))
        self.world.post({"op": op, "peer": self.peer, **fields}, out)

    def ops(self, op: str) -> List[Tuple[dict, dict, bytes]]:
        with self._lock:
            return [(h, f, p) for h, o, f, p in self.results if o == op]

    def join(self):
        for t in self._threads:
            t.join(10)
            assert not t.is_alive()

    def close(self):
        self._stop.set()
        self.join()
        self.mover.close()


class HandGen:
    """A generation rank played by hand (instance "g", rank 0, on the generation machine): it has each handed-off
    request's prompt blocks (the bytes the context rank computed) and pre-copies them into whatever grains the
    directory plans -- `copied`, the mover's landing check, `landed` -- then ends the request (`gen_end`)."""

    def __init__(self, world: "World"):
        self.world = world
        self.landed: List[list] = []
        self.client = InProcClient(
            world,
            "gen0",
            "gen",
            GEN_MACHINE,
            on_message=self._pushed,
            instance="g",
            rank=0,
            numa=0,
            fingerprint=world.fp,
            layout=world.doc,
            name="gen:g:0",
        )

    def _pushed(self, msg: dict, payload: bytes) -> None:
        if msg.get("op") == "landed":
            self.landed.extend(msg.get("tasks") or [])

    def land(self, rid: str, blocks: Mapping[int, bytes]) -> int:
        """Pre-copy every block the directory plans for request `rid` from `blocks`; returns the pages copied."""
        pages = 0
        for _ in range(64):
            plan = self.client.request("precopy_plan", rid=rid, gen=["g", 0, rid])
            if plan.get("status") != "ok" or not plan.get("tasks"):
                break
            for tid, _version, first, count, machine, _numa, runs in plan["tasks"]:
                arena = self.world.arena(machine)
                for k, page in enumerate(kp.split_pages(runs, count, self.world.gpp[FA])):
                    write_runs(arena, [Grains(machine, *r) for r in page], blocks[first + k])
                    pages += 1
                self.client.send("copied", rid=rid, tasks=[tid])
        return pages

    def end(self, rid: str) -> dict:
        return self.client.request("gen_end", rid=rid, gen=["g", 0, rid])


# ---------------------------------------------------------------------------------------------------------------
# a context rank, wired up


class ReuseTree:
    """A KV cache manager's reuse tree as the C++ image's KVCacheManager walks it (kvCacheManager.cpp:
    dropCommittedBlocks / probeReuse), for the context side's tree sample on CPU. A block is its key -- a chain hash:
    it names its whole prefix -- below its parent's, with its pages, one per pool group ({FA_PG: slot, WIN_PG: slot}).
    `commit(keys)` adds a chain's blocks (one already there stays); `hold(keys)` / `unhold(keys)` count a request on
    the path it matched; `evict(n)` drops up to n of the oldest unheld leaves (a dropped block takes its subtree).
    `drop_committed_blocks(scope, tokens, ranges)` walks the full-block path of `tokens` (one key a block): with no
    range it only walks (every call in `calls`, `dropped` 0); `probe_reuse(scope, tokens)` answers the matched
    tokens (`tokens_per_block` a block). `impl` is the tree itself; the readout's `_stats_life_cycle_metadata` /
    `_get_storage_statistics(level)` give each pool group's evictable pages (the unheld blocks) at `slot_bytes`."""

    FA_PG, WIN_PG = 0, 1
    LEVEL = "gpu"

    def __init__(self, tokens_per_block: int = TPB, slot_bytes=None):
        self.impl = self
        self.tokens_per_block = tokens_per_block
        self.nodes: Dict[bytes, dict] = {}  # key -> {"parent", "holds", "kids", "at"}
        self.calls: List[tuple] = []
        self.slot_bytes = slot_bytes or {self.FA_PG: 1 << 20, self.WIN_PG: 1 << 19}
        self._tick = itertools.count()

    def path(self, keys: Sequence[bytes]) -> List[bytes]:
        out, parent = [], None
        for key in keys:
            b = self.nodes.get(bytes(key))
            if b is None or b["parent"] != parent:
                break
            out.append(bytes(key))
            parent = bytes(key)
        return out

    def commit(self, keys: Sequence[bytes]) -> None:
        parent = None
        for key in keys:
            key = bytes(key)
            if key not in self.nodes:
                self.nodes[key] = {
                    "parent": parent,
                    "holds": 0,
                    "kids": set(),
                    "at": next(self._tick),
                }
                if parent is not None:
                    self.nodes[parent]["kids"].add(key)
            parent = key

    def hold(self, keys: Sequence[bytes]) -> None:
        for key in self.path(keys):
            self.nodes[key]["holds"] += 1

    def unhold(self, keys: Sequence[bytes]) -> None:
        for key in self.path(keys):
            self.nodes[key]["holds"] -= 1

    def _drop(self, key: bytes) -> None:
        todo, parent = [key], self.nodes[key]["parent"]
        if parent is not None:
            self.nodes[parent]["kids"].discard(key)
        while todo:
            todo.extend(self.nodes.pop(todo.pop())["kids"])

    def evict(self, n: int) -> int:
        done = 0
        while done < n:
            leaves = [
                (b["at"], k) for k, b in self.nodes.items() if not b["kids"] and not b["holds"]
            ]
            if not leaves:
                break
            self._drop(min(leaves)[1])
            done += 1
        return done

    def drop_committed_blocks(self, reuse_scope, input_tokens, block_ranges) -> dict:
        self.calls.append(
            ("walk", reuse_scope, [bytes(k) for k in input_tokens], list(block_ranges))
        )
        assert list(block_ranges) == [], "the tree sample only walks"
        return {
            "matched_blocks": len(self.path(input_tokens)),
            "dropped": 0,
            "held": 0,
            "unqueued": 0,
        }

    def probe_reuse(self, reuse_scope, input_tokens) -> int:
        self.calls.append(("probe", reuse_scope, [bytes(k) for k in input_tokens]))
        return len(self.path(input_tokens)) * self.tokens_per_block

    # the GPU pool readout (CtxPool.note_iteration)
    def _stats_life_cycle_metadata(self):  # a life cycle is a layer group: the layout's FA and WIN
        return {FA: (self.FA_PG, None, "attention"), WIN: (self.WIN_PG, WINDOW_TOKENS, "attention")}

    def _get_storage_statistics(self, level):
        evictable = sum(1 for b in self.nodes.values() if not b["holds"])
        return [
            SimpleNamespace(
                unavailable=0, evictable=evictable, free=0, slot_sizes=[self.slot_bytes[pg]]
            )
            for pg in (self.FA_PG, self.WIN_PG)
        ]


class World:
    """The real Directory (fake clock, debug: its invariants checked after every message) with this context rank's
    machine m0 (its mover, its export carrying this rank's ring, check area and landing pad; `gen_source`: the
    GenSource that mover pulls generation HBM through) and a generation machine m1 (its mover; imported here), a
    HandGen on m1, a Device, a load and a save copier on stream-ordered fake copies, and the CtxPool on top (threads
    off: the test pumps), connected with one hello through DirectoryLink.connect. `load_is_move`: the M4 switch of the
    CtxPool and, unless `dir_load_is_move` sets it apart, of the directory; `timeline`: its request timelines.
    `cuda_device`: the copiers' events are remote.CudaEvents over a FakeCudart per stream (`cudart`), made by this
    thread -- the engine's -- on that GPU, so every thread's CUDA calls are told apart by device."""

    def __init__(
        self,
        *,
        mode="unique",
        readback=1.0,
        mover_delay_s=None,
        tunables=None,
        slots=64,
        max_inflight=64,
        clock=None,
        threads=False,
        ring_grains=RING_GRAINS,
        check_grains=CHECK_GRAINS,
        segments=4,
        pad_grains=0,
        gen_source=None,
        load_is_move=False,
        dir_load_is_move=None,
        timeline=False,
        cuda_device=None,
        **directory_options,
    ):
        from gen_fakes import Router  # gen_fakes imports this module: taken when a World is made

        self.t = 100.0
        self.lock = threading.RLock()
        self.layout = small_layout()
        self.fp = self.layout.fingerprint()
        self.doc = km.layout_doc(self.layout)
        self.gpp = {g.group_id: kp.grains_for(g.page_bytes) for g in self.layout.groups}
        options = dict(
            segment_blocks=SB, task_pages=8, plan_eta_s=0.05, gen_eta_s=0.05, win_eta_s=0.05
        )
        options.update(directory_options)
        options["load_is_move"] = bool(
            load_is_move if dir_load_is_move is None else dir_load_is_move
        )
        self.d = kd.Directory(self.fp, clock=lambda: self.t, debug=True, **options)
        self.router = Router(self.d)
        self.m0 = ka.AnonArena.create(
            CTX_MACHINE, {0: segments * SEG}, segment_bytes=SEG, lock=False
        )
        self.m1 = ka.AnonArena.create(
            GEN_MACHINE, {0: segments * SEG}, segment_bytes=SEG, lock=False
        )
        self.load_stream = StreamOrderedCopies()
        self.save_stream = StreamOrderedCopies()
        self.streams = [self.load_stream, self.save_stream]
        self.export = km.hello_export(
            self.m0, mover_config(ring_grains, check_grains, pad_grains=pad_grains)
        )
        self.gen_source = gen_source  # the context machine's mover pulls generation HBM through it
        self.mover = Mover(
            self,
            self.m0,
            self.layout,
            self.streams,
            delay_s=mover_delay_s,
            gen_source=gen_source,
            pull_areas=km.pad_areas(self.export),
        )
        self.gen_mover = Mover(self, self.m1, self.layout, self.streams)
        self.post(
            {
                "op": "hello",
                "peer": self.mover.peer,
                "role": "mover",
                "machine": CTX_MACHINE,
                "fingerprint": self.fp,
                "export": self.export,
            }
        )
        self.post(
            {
                "op": "hello",
                "peer": self.gen_mover.peer,
                "role": "mover",
                "machine": GEN_MACHINE,
                "fingerprint": self.fp,
                "export": fake_cumem_export(GEN_MACHINE, segments),
            }
        )
        self.gen = HandGen(self)
        self.arenas = kr.RemoteArenas(
            CTX_MACHINE, device=None, importer=lambda export: self.m1, start=False
        )
        self.arenas.set_local(self.m0)
        self.client: Optional[InProcClient] = None
        self.directory = kc.DirectoryLink.connect(
            "in-process",
            machine=CTX_MACHINE,
            timeout_s=0.05,
            connect=self.connect,
            fingerprint=self.fp,
            layout=self.doc,
            numa=0,
            rank=0,
            name="ctx:m0:0",
        )
        self.ring, self.check = kc.rank_areas(self.directory.exports[CTX_MACHINE], 0)
        self.pad = kc.rank_pad(self.directory.exports[CTX_MACHINE], 0)
        self.device = Device(slots)
        self.limits = kc.ReaderLimits(CTX_MACHINE)
        self.cudart = {}
        events = {"load": self.load_stream, "save": self.save_stream}
        if cuda_device is not None:  # the engine thread on its GPU makes the copiers' events
            for name, stream in events.items():
                self.cudart[name] = FakeCudart(stream)
                self.cudart[name].cudaSetDevice(cuda_device)
                events[name] = kr.CudaEvents(
                    runtime=self.cudart[name], sleep=lambda s: time.sleep(0)
                )
        self.load_copier = kr.BatchCopier(
            1,
            engine=self.load_stream,
            events=events["load"],
            max_inflight=max_inflight,
            limits=self.limits,
        )
        self.save_copier = kr.BatchCopier(
            2, engine=self.save_stream, events=events["save"], max_inflight=max_inflight
        )
        self.pool = kc.CtxPool(
            directory=self.directory,
            mover=self.mover,
            layout=self.layout,
            machine=CTX_MACHINE,
            rank=0,
            local_arena=self.m0,
            arenas=self.arenas,
            device_regions=self.device.regions,
            load_copiers=[self.load_copier],
            save_copier=self.save_copier,
            ring=self.ring,
            check=self.check,
            mode=mode,
            readback=readback,
            threads=threads,
            clock=clock or time.monotonic,
            limits=self.limits,
            pad=self.pad,
            load_is_move=load_is_move,
            timeline=timeline,
            tunables=tunables or kc.CtxTunables(admit_wait_s=0.0, write_wait_s=0.01),
        )
        self.arenas.import_pending()

    def connect(self, address, role, machine, on_message=None, **hello) -> InProcClient:
        """client.connect's signature: the context rank's one connection (one hello)."""
        assert self.client is None, "a second connection of the context rank"
        self.client = InProcClient(self, "ctx0", role, machine, on_message, **hello)
        return self.client

    # ---- the router ----

    def post(self, msg: dict, payload: bytes = b"") -> None:
        with self.lock:
            self.router.post(msg, payload)

    def tick(self, dt: float = 0.0) -> None:
        with self.lock:
            self.t += dt
            self.router.tick()

    def arena(self, machine: str):
        return {CTX_MACHINE: self.m0, GEN_MACHINE: self.m1}[machine]

    def pump(self) -> None:
        for _ in range(16):
            if not (self.pool.pump_lookups() + self.pool.pump_outbox()):
                break

    def violations(self):
        return [v for st in self.streams for v in st.violations]

    # ---- what the directory sees ----

    def sent(self, op: str) -> List[dict]:
        """The messages of `op` this context rank sent the directory."""
        return self.client.ops(op)

    def reads_held(self) -> int:
        """Read counts the directory's grants still hold (a load's go back with its load_done)."""
        return sum(len(g.reads) for g in self.d.grants.values())

    def unit(self, hashes: Sequence[bytes], end: int):
        """The live end unit at block `end` of the chain `hashes`, or None."""
        u = self.d.by_end.get(bytes(hashes[end - 1]))
        return u if u is not None and u.live and u.end == end else None

    def host_page(self, hashes: Sequence[bytes], block: int) -> Tuple[object, List[Grains]]:
        """(arena, runs) of the host copy of full-attention block `block` of the chain."""
        for s in self.d.segs.values():
            if (
                s.start <= block < s.start + s.n
                and s.key == bytes(hashes[s.start])
                and s.owner == "host"
            ):
                page = kp.split_pages(s.host.wire(), s.n, s.host.gpp)[block - s.start]
                return self.arena(s.host.machine), [Grains(s.host.machine, *r) for r in page]
        raise KeyError(f"block {block} has no host copy")

    # ---- a first turn ----

    def store(
        self,
        hashes: Sequence[bytes],
        end: int,
        *,
        seed: int = 1,
        rid: Optional[int] = None,
        slot_base: int = 40,
        land: bool = True,
        first: int = 0,
        chain_key=None,
        win: Optional[Sequence[int]] = None,
        copy=None,
    ) -> Dict[Tuple[int, int], bytes]:
        """A turn of `end` blocks of `hashes` through the pool that loads nothing -- lookup, the write bind, chunks of
        FA pages as large as the ring, the window snapshot in the last, the signing, the hand-off -- and the
        generation rank's landing: the end unit at `end` is registered with real bytes. FA blocks below `first` are
        the pool's already (an earlier turn's: never signed again). Device pages slot_base + block. `chain_key`: the
        hand-off's chain key builder (increment 2's tree sample); `win`: the end's window snapshot blocks (default
        its window alone, `snapshot_blocks`; with a rewind tail, the tail below it too); `copy`: the hand-off's copy
        key builder (increment 8). Returns {(group, block): bytes} of what it wrote."""
        rid = 900 + seed if rid is None else rid
        urid = 9000 + seed
        blocks = [bytes(h) for h in hashes[:end]]
        win = snapshot_blocks(end) if win is None else [int(b) for b in win]
        data = {(FA, b): page_data(FA, seed * 1000 + b) for b in range(first, end)}
        data.update({(WIN, b): page_data(WIN, seed * 1000 + 500 + b) for b in win})
        for (group, b), raw in data.items():
            self.device.write(group, slot_base + b, raw)
        self.pool.lookup_ahead(rid, urid, blocks, end)
        self.pump()
        self.pool.note_unit(rid, end, win)
        self.pump()
        per = max(1, self.pool.ring.free_grains() // self.gpp[FA])
        chunks = [list(range(lo, min(lo + per, end))) for lo in range(first, end, per)]
        for i, chunk in enumerate(chunks):
            pages = [(blocks[b], FA, slot_base + b) for b in chunk]
            if i == len(chunks) - 1:
                pages += [(blocks[b], WIN, slot_base + b) for b in win]
            self.pool.snapshot([request_transfers(rid, pages)])
            self.pool.complete_saves()
        self.pump()
        assert self.pool.handoff(
            rid,
            [("g", 0, urid)],
            max_new=64,
            **({"chain_key": chain_key} if chain_key is not None else {}),
            **({"copy": copy} if copy is not None else {}),
        )
        self.pump()
        if land:
            self.gen.land(str(urid), {b: data[(FA, b)] for b in range(first, end)})
            self.gen.end(str(urid))
            unit = self.unit(blocks, end)
            assert unit is not None and not unit.pending, (
                f"not registered: {self.d.counts} {self.pool.counts}"
            )
        return data

    def close(self):
        self.pool.close()
        self.mover.close()
        self.gen_mover.close()
        self.arenas.close()
        self.m0.close()
        self.m1.close()
