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
"""Stand-ins for the generation side's CPU tests (kv_pool/gen_side.py), around the real in-process Directory
(kv_pool/directory.py) on a fake clock: a synchronous router between it and its peers; a mover per machine that
checks each landing with the real Mover over the real arena bytes (asking the copy stream first whether a queued copy
still writes them); the context rank played by hand (lookup, bind, signatures, window, hand-off); and per generation
rank device pages in host memory, a KV cache manager that writes over every page it frees and records whether the
directory still needed it, and the GenPool with its threads off on a stream-ordered copy engine. In pull modes
(M1b's pull, pull_lazy) the generation ranks name a gen source and the pulling machines' movers read their device
pages through a FakeGenSource into the arena and check them with the real Mover; each rank's KV cache manager has a
window pool group of its own size beside the full-attention one (pull_lazy's room). Not a test module."""

import ctypes
import itertools
from collections import deque
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from ctx_fakes import (
    FA,
    FA_REGIONS,
    SEG,
    TPB,
    WIN,
    Device,
    FakeGenSource,
    page_data,
    small_layout,
    write_runs,
    xxh3,
)
from dataplane_fakes import StreamOrderedCopies, load_kv_pool

load_kv_pool()
from tensorrt_llm._torch.pyexecutor.kv_pool import arena as ka  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import gen_side as gs  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import mover as km  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import protocol as kp  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_pool import remote as kr  # noqa: E402

GEN_MACHINE, CTX_MACHINE = "m1", "m0"
SB = 4  # blocks per segment (32 in the pool)
FA_PG, WIN_PG = (
    0,
    1,
)  # the fake KV cache managers' GPU pool groups: full attention, window (as on Muse Spark)
PAGE = sum(n for n, _ in FA_REGIONS)  # 64 KiB full-attention pages, one grain each
STEP_S = 0.05


def chain_of(urid: str, n: int) -> bytes:
    return b"".join(urid.encode().ljust(8, b".")[:8] + i.to_bytes(8, "little") for i in range(n))


def gibps_for(pages_per_step: int, step_s: float = STEP_S) -> float:
    """The pre-copy quota (GiB/s) that makes `pages_per_step` pages of PAGE a step."""
    return pages_per_step * PAGE / step_s / (1 << 30)


class Router:
    """Messages into the Directory and its answers out to the peers, synchronously and in order: a peer's handler
    may post again (the mover's `landed`), its output is delivered after what was already queued."""

    def __init__(self, directory: kd.Directory):
        self.d = directory
        self.peers: Dict[str, object] = {}  # peer -> handler(msg, payload)
        self.queue: deque = deque()
        self.answers: Dict[Tuple[str, int], Tuple[dict, bytes]] = {}
        self.draining = False
        self.log: List[
            Tuple[str, dict]
        ] = []  # (destination, message) of everything the directory sent

    def post(self, msg: dict, payload: bytes = b"") -> None:
        self.queue.extend(self.d.handle(msg, payload))
        self.drain()

    def tick(self) -> None:
        self.queue.extend(self.d.tick())
        self.drain()

    def drain(self) -> None:
        if self.draining:
            return
        self.draining = True
        try:
            while self.queue:
                dest, msg, payload = self.queue.popleft()
                self.log.append((dest, msg))
                if "re" in msg:
                    self.answers[(dest, int(msg["re"]))] = (msg, payload)
                    continue
                handler = self.peers.get(dest)
                if handler is not None:
                    handler(msg, payload)
        finally:
            self.draining = False


class InProcClient:
    """client.DirectoryClient's interface (request / send / hello / on_message) over the Router, as peer `peer`.
    `down`: every request is answered "unknown" (the client's timeout) and nothing is sent. `answer_hook(op, answer)`
    may rewrite an answer before the caller sees it (a directory field the in-process one does not fill yet).
    `request_async` asks at once, unless `hold_async`: then the call (not sent yet) waits for `answer_async`."""

    def __init__(self, router: Router, peer: str, machine: str, **hello):
        self.router = router
        self.peer = peer
        self.on_message = None
        self.down = False
        self.answer_hook = None
        self.calls: List[Tuple[str, dict]] = []
        self.hold_async = False
        self.async_held: List[tuple] = []
        self._seq = itertools.count(1)
        router.peers[peer] = (
            lambda msg, payload: self.on_message(msg, payload) if self.on_message else None
        )
        self.hello = self.request("hello", role="gen", machine=machine, **hello)
        assert self.hello["status"] == "ok", self.hello

    def request(
        self, op: str, payload: bytes = b"", timeout_s: Optional[float] = None, **fields
    ) -> dict:
        self.calls.append((op, dict(fields)))
        if self.down:
            return {"status": "unknown", "why": "timeout"}
        seq = next(self._seq)
        self.router.post({"op": op, "peer": self.peer, "seq": seq, **fields}, payload)
        got = self.router.answers.pop((self.peer, seq), None)
        if got is None:
            return {"status": "unknown", "why": "timeout"}
        answer = dict(got[0], payload=got[1])
        return answer if self.answer_hook is None else self.answer_hook(op, answer)

    def request_async(
        self,
        op: str,
        payload: bytes = b"",
        *,
        callback,
        timeout_s: Optional[float] = None,
        **fields,
    ) -> int:
        if self.hold_async:
            self.async_held.append((op, payload, callback, fields))
        else:
            callback(self.request(op, payload, timeout_s=timeout_s, **fields))
        return 0

    def answer_async(self) -> int:
        """The held `request_async` calls, sent and answered now, in order. Returns how many."""
        held, self.async_held = self.async_held, []
        for op, payload, callback, fields in held:
            callback(self.request(op, payload, **fields))
        return len(held)

    def send(self, op: str, payload: bytes = b"", **fields) -> bool:
        self.calls.append((op, dict(fields)))
        if self.down:
            return False
        self.router.post({"op": op, "peer": self.peer, **fields}, payload)
        return True

    def ops(self, op: str) -> List[dict]:
        return [f for o, f in self.calls if o == op]


class FakeMover:
    """A machine's mover for the directory's landing checks: the real Mover over the real arena. Before reading a
    task's grains it asks every copy stream whether a queued copy still writes them (a violation if so).
    `hold`: checks and pulls wait for `release()`; `corrupt`: that many next checks find their first page one bit off.
    With `source` (a FakeGenSource over the generation ranks' devices) it takes the directory's write-back pulls
    (`pull`, M1b) as MoverServer.on_directory does: the real Mover reads the blocks into the grains and checks them."""

    def __init__(
        self, router: Router, arena, layout, streams, source: Optional[FakeGenSource] = None
    ):
        self.router = router
        self.arena = arena
        self.peer = f"mv:{arena.machine}"
        self.mover = km.Mover(arena, layout, threads=1, gen_source=source)
        self.streams = list(streams)
        self.hold = False
        self.corrupt = 0
        self.held: List[Tuple[dict, bytes]] = []
        self.results: List[dict] = []
        self.pulls: List[dict] = []  # every pull order heard
        router.peers[self.peer] = self.on_directory

    def on_directory(self, msg: dict, payload: bytes) -> None:
        sources = {str(k): v for k, v in (msg.get("gen_sources") or {}).items() if v}
        if sources:
            self.mover.connect_gen_sources(sources)
        if msg.get("op") == "pull":
            task = {k: v for k, v in msg.items() if k != "op"}
            task.update(kind="pull", land=bool(task.get("land", True)))
            task.setdefault("machine", self.arena.machine)
            self.pulls.append(task)
        elif msg.get("op") == "copied":
            task = {k: v for k, v in msg.items() if k != "op"}
            task["kind"] = "land"
        else:
            return
        if self.hold:
            self.held.append((task, payload))
        else:
            self._check(task, payload)

    def release(self, count: Optional[int] = None) -> None:
        held, self.held = (
            (self.held, []) if count is None else (self.held[:count], self.held[count:])
        )
        for task, payload in held:
            self._check(task, payload)

    def _check(self, task: dict, payload: bytes) -> None:
        if (
            task["kind"] == "pull"
        ):  # the directory's: the mover reads the gen pages into the grains, then checks
            t = self.mover.submit(task, payload, trusted=True)
            assert t.done.wait(30), task
            op, fields, out = t.answer
            self.results.append(dict(fields))
            self.router.post({"op": op, "peer": self.peer, **fields}, out)
            return
        for page in task["pages"]:
            for numa, seg, off, count in page:
                address = self.arena.address(kp.Grains(self.arena.machine, numa, seg, off, count))
                for st in self.streams:
                    st.host_read(address, count * kp.GRAIN_BYTES)
        if self.corrupt:
            self.corrupt -= 1
            numa, seg, off, count = task["pages"][0][0]
            address = self.arena.address(kp.Grains(self.arena.machine, numa, seg, off, 1))
            byte = ctypes.c_ubyte.from_address(address)
            byte.value ^= 1
        op, fields, out = self.mover.run(task, payload, timeout=30)
        self.results.append(dict(fields))
        self.router.post({"op": op, "peer": self.peer, **fields}, out)

    def close(self) -> None:
        self.mover.close()


class FakeKvCache:
    """A request's KV cache as a gen rank has it: page indices per layer group (the window group's only for its last
    blocks, BAD before), no partial release."""

    BAD = -1

    def __init__(self, pages: Dict[int, List[int]]):
        self.pages = {g: list(v) for g, v in pages.items()}
        self.closed = False

    def get_base_page_indices(self, group: int):
        return np.asarray(self.pages[group], dtype=np.int32)


class ReleasingKvCache(FakeKvCache):
    """With the M1 C++ image's `release_block_pages(layer_group_id, begin, end) -> pages`: the full-attention pages
    of blocks [begin, end) go back to the manager (the next owner writes over them at once) and their indices become
    BAD; it refuses window groups -- unless the manager's `window_release`: then a window
    group's pages of those blocks go back to its window pool -- and a closed cache, and here also a call before the
    request's decode ended (after the first call a cache may only be closed). Every call is recorded (group, begin,
    end, pages)."""

    def __init__(self, pages: Dict[int, List[int]], manager: "FakeKvManager", rid: int):
        super().__init__(pages)
        self.manager, self.rid = manager, rid
        self.calls: List[Tuple[int, int, int, int]] = []
        self.committing = True  # until stop_committing (a generation rank's admission stops it)

    def stop_committing(self) -> None:
        self.committing = False

    def release_block_pages(self, group: int, begin: int, end: int) -> int:
        if self.closed:
            raise AssertionError(f"release_block_pages on request {self.rid}'s closed cache")
        if self.rid not in self.manager.world.ended:
            raise AssertionError(
                f"release_block_pages on request {self.rid} before its decode ended"
            )
        if group != FA:
            if not self.manager.window_release:
                raise ValueError("release_block_pages refuses window (SWA) groups")
            if self.committing:
                raise RuntimeError(
                    "releaseBlockPages: a window group needs stop_committing() first"
                )
            n = 0
            for block in range(begin, min(end, len(self.pages[group]))):
                if self.pages[group][block] != self.BAD:
                    self.manager.give_back_window(self.pages[group][block])
                    self.pages[group][block] = self.BAD
                    n += 1
            self.calls.append((group, begin, end, n))
            return n
        n = 0
        for block in range(begin, end):
            slot = self.pages[FA][block]
            if slot == self.BAD:
                continue
            self.manager.give_back(self.rid, block, slot)
            self.pages[FA][block] = self.BAD
            n += 1
        self.calls.append((group, begin, end, n))
        return n


class FakeKvManager:
    """`kv_cache_map` of a generation rank. `free(rid)` frees a request's pages the way the executor does and lets
    the next owner write over them at once; every freed prompt page the directory still needed from this rank is
    an early free (`early`). Two GPU pool groups: the full-attention one (the device's slots) and the window one
    (`win_slots` pages, `win_pages` a request: its last blocks'); `stats()` is what PoolGroups.stats reads."""

    def __init__(
        self,
        world: "GenWorld",
        rank: int,
        device: Device,
        win_slots: Optional[int] = None,
        win_pages: int = 2,
        window_release: bool = False,
        index_rows: int = 1024,
    ):
        self.world = world
        self.rank = rank
        self.device = device
        self.kv_cache_map: Dict[int, FakeKvCache] = {}
        self.freed: List[Tuple[int, int]] = []
        self.early: List[Tuple[int, int]] = []
        self._free_slots = deque(range(device.slots))
        # (by default more window pages than the device's slots can ever need: two a request, one slot at least)
        self.win_slots, self.win_pages = (
            int(4 * device.slots if win_slots is None else win_slots),
            int(win_pages),
        )
        self._free_win = deque(range(self.win_slots))
        self.window_release = bool(
            window_release
        )  # release_block_pages takes window groups (coordinator (a))
        # the IndexMapper: a row of the batched page table per admitted request, until it is freed or its slot is
        # released early (release_index_slot; then the next admission may take that row)
        self.index_rows: Dict[int, int] = {}
        self._free_rows = deque(range(index_rows))
        self.slots_released: List[int] = []

    def fits(self, pages: int) -> Dict[int, Tuple[int, int]]:
        """{pool group: (pages a request of `pages` full-attention pages needs, free now)} of the groups it does not
        fit in (empty: it fits)."""
        need = {FA_PG: int(pages), WIN_PG: min(int(pages), self.win_pages)}
        free = {FA_PG: len(self._free_slots), WIN_PG: len(self._free_win)}
        return {pg: (need[pg], free[pg]) for pg in (FA_PG, WIN_PG) if need[pg] > free[pg]}

    def stats(self) -> Dict[int, Tuple[int, int]]:
        return {
            FA_PG: (self.device.slots, len(self._free_slots)),
            WIN_PG: (self.win_slots, len(self._free_win)),
        }

    def admit(self, rid: int, pages: int) -> FakeKvCache:
        assert not self.fits(pages), (rid, pages, self.fits(pages))
        assert self._free_rows, f"no IndexMapper row for request {rid}"
        self.index_rows[rid] = self._free_rows.popleft()
        slots = [self._free_slots.popleft() for _ in range(pages)]
        w = min(pages, self.win_pages)
        groups = {
            FA: slots,
            WIN: [FakeKvCache.BAD] * (pages - w) + [self._free_win.popleft() for _ in range(w)],
        }
        cache = (
            ReleasingKvCache(groups, self, rid)
            if self.world.partial_release
            else FakeKvCache(groups)
        )
        self.kv_cache_map[rid] = cache
        return cache

    def give_back_window(self, slot: int) -> None:
        self._free_win.append(slot)

    def release_index_slot(self, rid: int) -> None:
        """KVCacheManagerV2.release_index_slot: the request's row goes back, its KV cache and pages stay."""
        assert rid in self.kv_cache_map, (
            f"release_index_slot of request {rid}, which holds no KV cache"
        )
        self._free_rows.append(self.index_rows.pop(rid))
        self.slots_released.append(rid)

    def give_back(self, rid: int, block: int, slot: int, urid: Optional[str] = None) -> None:
        """One page freed: early if the directory still needs it from this rank; the next owner writes over it."""
        self.freed.append((rid, block))
        if self.world.needed(str(rid) if urid is None else urid, block):
            self.early.append((rid, block))
        self.device.write(FA, slot, b"\xee" * PAGE)
        self._free_slots.append(slot)

    def free(self, rid: int, urid: Optional[str] = None) -> None:
        cache = self.kv_cache_map.pop(rid)
        cache.closed = True
        if rid in self.index_rows:  # (released early already: not twice)
            self._free_rows.append(self.index_rows.pop(rid))
        for block, slot in enumerate(cache.pages[FA]):
            if slot != FakeKvCache.BAD:  # released while held: gone already
                self.give_back(rid, block, slot, urid)
        for slot in cache.pages[WIN]:
            if slot != FakeKvCache.BAD:
                self.give_back_window(slot)


class FakeSource:
    """A gen source that registered (the pool's `source`): this rank's pages are readable, the hello named it."""

    kind = "fake"
    spans: List[List[int]] = []
    register_s = 0.0
    error = None

    def close(self) -> None:
        pass


def copy_sync(drain: Optional[str], stream: StreamOrderedCopies):
    """GenWorld's `drain` as a pool's copy_sync: None, every copy queued on `stream` run ("ok"), or 709 ("fail")."""
    if drain is None:
        return None
    if drain == "ok":
        return lambda: stream.wait(len(stream.issued))

    def fails():
        raise gs.CudaDriverError(709, "cuStreamSynchronize")

    return fails


class GenWorld:
    """The real Directory with a context machine m0 (its mover, the context rank played by hand) and a generation
    machine m1 (its mover, `ranks` generation ranks of instance "g"), on a fake clock. Each rank has a Device, a
    FakeKvManager and a GenPool (threads off) whose copies run on one stream-ordered copy engine per rank. Binds and
    hand-offs carry the request's max_new (the directory's selective exclusivity scores the chain with it).

    `writeback`: the pools' write-back (gen_side.WRITEBACK_ENV) and, unless `directory_writeback` says otherwise,
    the directory's. In pull modes every rank's hello names a gen source, the `pullers` machines' movers take the
    directory's pulls (their exports say writeback) through `source`, a FakeGenSource over the ranks' devices, and
    pull_lazy pools report their room from their managers' two pool groups (`win_slots` window pages a rank,
    `win_pages` a request; `window_release`: release_block_pages takes window groups; `release_window`: the pools'
    RELEASE_WINDOW_ENV); `index_rows`: each manager's IndexMapper rows; `readable`: the ranks name a gen source
    without pulls too. The copy path's faults (test_kv_pool_gen_copy_faults.py): `engine_for(stream)` /
    `events_for(stream)` wrap a rank's copy stream as its copier's engine / events; `drain`: the pools' copy_sync --
    None (none: the copier's own drain is trusted), "ok" (it runs every copy queued on the stream), "fail" (it raises
    709). The close budget (test_kv_pool_gen_close_budget.py): `release_budget_s`, the pools' RELEASE_BUDGET_ENV in
    seconds; `close_s_per_block`, what the executor's termination of a released request takes here a block of its
    prompt (`step` hands each step's, those blocks x it, to `note_close_work`, as py_executor times its closes) and,
    unless `close_prediction` says otherwise, what the pools predict a block until they measured; `pool_ablate`: the
    pools' gen_side.GEN_ABLATIONS; `fit_need`: their FIT_NEED_ENV (test_kv_pool_gen_fit_need.py); `lost_ack`: their
    LOST_ACK_ENV, `lost_hold_s` its bound (test_kv_pool_gen_lost_ack.py); `keep_on_gen`: their KEEP_ENV
    (test_kv_pool_gen_keep_release.py); `keep_flow`, `keep_flow_tau_s`: their KEEP_FLOW_ENV and its D's time constant
    (test_kv_pool_gen_keep_flow.py); `pad_release`: their KEEP_PAD_RELEASE_ENV (test_kv_pool_gen_pad_release.py);
    `keep_budget`: their KEEP_BUDGET_ENV and the directory's keep_budget (test_kv_pool_gen_keep_budget.py)."""

    def __init__(
        self,
        *,
        ranks: int = 1,
        pages_per_step: int = 4,
        lead_s: float = 0.1,
        task_pages: int = 4,
        strict: bool = False,
        segments: int = 4,
        slots: int = 64,
        clock_scales=None,
        partial_release: bool = False,
        writeback: str = "d2h",
        directory_writeback: Optional[str] = None,
        win_slots: Optional[int] = None,
        win_pages: int = 2,
        window_release: bool = False,
        release_window: bool = False,
        pullers=(GEN_MACHINE,),
        index_rows: int = 1024,
        readable: Optional[bool] = None,
        engine_for=None,
        events_for=None,
        drain: Optional[str] = None,
        release_budget_s: float = 0.0,
        close_s_per_block: float = gs.CLOSE_S_PER_BLOCK,
        close_prediction: Optional[float] = None,
        pool_ablate=(),
        fit_need: bool = False,
        lost_ack: bool = False,
        lost_hold_s: float = 2.0,
        keep_on_gen: bool = False,
        keep_flow: bool = False,
        keep_flow_tau_s: float = gs.KEEP_FLOW_TAU_S,
        pad_release: bool = False,
        keep_budget: bool = False,
        **directory_options,
    ):
        self.t = 100.0
        self.close_s_per_block = float(close_s_per_block)
        self.partial_release = (
            partial_release  # the KV caches have release_block_pages (the M1 C++ image)
        )
        self.writeback = writeback
        directory_writeback = writeback if directory_writeback is None else directory_writeback
        pulls = directory_writeback in ("pull", "pull_lazy")
        readable = (
            pulls if readable is None else bool(readable)
        )  # the ranks name a gen source (always to be pulled)
        if directory_writeback != "d2h":
            directory_options.setdefault("gen_writeback", directory_writeback)
        if keep_budget:
            directory_options.setdefault("keep_budget", True)
        self.source = FakeGenSource()  # what the pulling movers read the ranks' devices through
        self.layout = small_layout()
        self.fp = self.layout.fingerprint()
        doc = km.layout_doc(self.layout)
        gibps = gibps_for(pages_per_step)
        # the directory's per-step quota in whole pages of this small layout (4 MiB units are for 1 MiB pages); its
        # quiet schedule on the ranks' wall clock (the fake one), off unless a test asks for it
        directory_options.setdefault("quota_unit", PAGE)
        directory_options.setdefault("quiet_s", 0.0)
        self.d = kd.Directory(
            self.fp,
            clock=lambda: self.t,
            wall=lambda: self.t,
            debug=True,
            segment_blocks=SB,
            task_pages=task_pages,
            precopy_gibps=gibps,
            **directory_options,
        )
        self.router = Router(self.d)
        self.m0 = ka.AnonArena.create(
            CTX_MACHINE, {0: segments * SEG}, segment_bytes=SEG, lock=False
        )
        self.m1 = ka.AnonArena.create(
            GEN_MACHINE, {0: segments * SEG}, segment_bytes=SEG, lock=False
        )
        self.streams = [StreamOrderedCopies() for _ in range(ranks)]
        pulling = set(pullers) if pulls else set()
        self.movers = {
            m.machine: FakeMover(
                self.router,
                m,
                self.layout,
                self.streams,
                self.source if m.machine in pulling else None,
            )
            for m in (self.m0, self.m1)
        }
        for m in (self.m0, self.m1):
            export = dict(m.export(), writeback=m.machine in pulling)
            self.router.post(
                {
                    "op": "hello",
                    "peer": f"mv:{m.machine}",
                    "role": "mover",
                    "machine": m.machine,
                    "fingerprint": self.fp,
                    "export": export,
                }
            )
        self.ctx_log: List[dict] = []
        self.router.peers["ctx0"] = lambda msg, payload: self.ctx_log.append(msg)
        self.router.post(
            {
                "op": "hello",
                "peer": "ctx0",
                "role": "ctx",
                "machine": CTX_MACHINE,
                "numa": 0,
                "fingerprint": self.fp,
                "layout": doc,
            }
        )
        self._seq = itertools.count(1)
        self.arenas = kr.RemoteArenas(
            GEN_MACHINE, device=None, start=False
        )  # the generation machine's own only
        self.arenas.set_local(self.m1)
        self.devices, self.kvms, self.clients, self.copiers, self.pools = [], [], [], [], []
        self.tun = gs.GenTunables(
            step_s=STEP_S,
            request_timeout_s=0.05,
            retry_s=0.05,
            retry_max_s=0.2,
            lost_hold_s=lost_hold_s,
        )
        for r in range(ranks):
            device = Device(slots)
            self.source.hbm[("g", r)] = device
            source = (
                {"gen_source": {"kind": "fake", "name": f"kvpool-gen-g-{r}", "page_bytes": PAGE}}
                if readable
                else {}
            )
            client = InProcClient(
                self.router,
                f"gen{r}",
                GEN_MACHINE,
                instance="g",
                rank=r,
                numa=0,
                fingerprint=self.fp,
                layout=doc,
                name=f"gen:g:{r}",
                **source,
            )  # one NUMA node
            link = gs.GenDirectory(client, timeout_s=0.05)
            client.on_message = link.pushed
            stream = self.streams[r]
            copier = kr.BatchCopier(
                10 + r,
                engine=stream if engine_for is None else engine_for(stream),
                events=stream if events_for is None else events_for(stream),
                batch_pages=64,
                max_inflight=4,
            )
            regions = [(a, n, n) for a, n in device.regions(FA, 0)]
            scale = (
                1.0 if clock_scales is None else float(clock_scales[r])
            )  # a rank whose steps measure longer
            kvm = FakeKvManager(
                self,
                r,
                device,
                win_slots,
                win_pages,
                window_release=window_release,
                index_rows=index_rows,
            )
            groups = (
                gs.PoolGroups(
                    layers={FA: (FA_PG, False), WIN: (WIN_PG, True)},
                    fa=FA_PG,
                    win=(WIN_PG,),
                    stats=kvm.stats,
                )
                if writeback in gs.HOLDING_WRITEBACKS
                else None
            )
            pool = gs.GenPool(
                directory=link,
                layout=self.layout,
                fa_regions=regions,
                machine=GEN_MACHINE,
                gen=("g", r),
                arenas=self.arenas,
                copier=copier,
                quota_gibps=gibps,
                lead_s=lead_s,
                tunables=self.tun,
                threads=False,
                clock=lambda scale=scale: self.t * scale,
                wall=lambda: self.t,
                strict=strict,
                pool_pages=slots,
                source=FakeSource() if readable else None,
                writeback=writeback,
                groups=groups,
                release_window=release_window,
                copy_sync=copy_sync(drain, stream),
                release_budget_s=release_budget_s,
                close_s_per_block=close_s_per_block
                if close_prediction is None
                else close_prediction,
                ablate=pool_ablate,
                fit_need=fit_need,
                lost_ack=lost_ack,
                keep_on_gen=keep_on_gen,
                keep_flow=keep_flow,
                keep_flow_tau_s=keep_flow_tau_s,
                pad_release=pad_release,
                keep_budget=keep_budget,
            )
            link.on_landed = pool.on_directory_message
            self.devices.append(device)
            self.kvms.append(kvm)
            self.clients.append(client)
            self.copiers.append(copier)
            self.pools.append(pool)
        self.requests: Dict[int, SimpleNamespace] = {}
        self.data: Dict[int, List[bytes]] = {}
        self.ended: set = set()  # rids `terminate` was called for (they decode no more)
        self.freed_rids: List[int] = []  # rids whose pages the executor freed, in order
        self.chains: Dict[int, bytes] = {}

    @property
    def pool(self) -> gs.GenPool:
        return self.pools[0]

    # ---- the context rank, by hand ----

    def ask(self, msg: dict, payload: bytes = b"") -> dict:
        seq = next(self._seq)
        self.router.post(dict(msg, seq=seq, peer="ctx0"), payload)
        got = self.router.answers.pop(("ctx0", seq))
        return dict(got[0], payload=got[1])

    def prefill(
        self, urid: str, data: List[bytes], session: Optional[str] = None, max_new: int = 0
    ) -> dict:
        """lookup, bind at the lookup's resume point (a later turn of `session` loads its earlier blocks; `max_new`:
        the directory predicts exclusivity there), the writers' signatures of the blocks computed here, the new end's
        window, and the new FA blocks when the bind has the context rank write them (fa_write: a chain predicted
        inclusive): everything a context rank does before its hand-off. Returns the bind answer."""
        n = len(data)
        lookup = self.ask({"op": "lookup", "rid": urid}, chain_of(session or urid, n))
        hit = int(lookup.get("ready") or 0)
        bind = self.ask(
            {
                "op": "bind",
                "rid": urid,
                "hit": hit,
                "win_pages": 1,
                "mode": "unique",
                "blocks": n,
                "max_new": int(max_new),
            }
        )
        assert bind["status"] == "ok" and bind["hit"] == hit, bind
        if bind.get("grant"):
            self.router.post(
                {"op": "load_done", "peer": "ctx0", "rid": urid, "grant": bind["grant"]}
            )
        self.router.post(
            {
                "op": "sig",
                "peer": f"mv:{CTX_MACHINE}",
                "rid": urid,
                "group": FA,
                "pages": n - hit,
                "meta": {"first": hit},
                "ok": True,
                "nonfinite": 0,
                "bad_pages": 0,
                "mismatch_pages": 0,
            },
            kp.pack_u64([xxh3(d) for d in data[hit:]]),
        )
        w = bind["write"]
        self.router.post(
            {
                "op": "win_landed",
                "peer": f"mv:{CTX_MACHINE}",
                "rid": urid,
                "group": WIN,
                "pages": w["pages"],
                "meta": {"task": w["task"]},
                "ok": True,
                "nonfinite": 0,
                "bad_pages": 0,
            },
            kp.pack_u64(list(range(1, w["pages"] + 1))),
        )
        for tid, _version, first, count, machine, _numa, runs in bind.get("fa_write") or ():
            arena = self.m0 if machine == CTX_MACHINE else self.m1
            for i, page in enumerate(kp.split_pages(runs, count, self.d.fa_grains)):
                write_runs(arena, [kp.Grains(machine, *r) for r in page], data[first + i])
            self.router.post({"op": "copied", "peer": "ctx0", "rid": urid, "tasks": [tid]})
        return bind

    def handoff(
        self,
        urid: str,
        n: int,
        rank: int = 0,
        loaded: int = 0,
        copy: bool = False,
        max_new: int = 0,
    ) -> None:
        """`copy`: an inclusive hand-off (the host keeps what it resumed): the instance's threshold above any score
        for it (a hand-off has no `copy` flag any more)."""
        st = self.d._state("g")
        theta = st["theta"]
        if copy:
            st["theta"] = float("inf")
        self.router.post(
            {
                "op": "handoff",
                "peer": "ctx0",
                "rid": urid,
                "gen": ["g", rank, int(urid)],
                "blocks": n,
                "loaded": loaded,
                "signed_from": loaded,
                "max_new": int(max_new),
            }
        )
        st["theta"] = theta

    # ---- a generation rank's requests ----

    def request(
        self,
        rid: int,
        blocks: int,
        *,
        rank: int = 0,
        max_new: int = 100,
        extra_tokens: int = 2,
        prefill: bool = True,
        handoff: bool = True,
        extra_pages: int = 1,
        session: Optional[str] = None,
        copy: bool = False,
    ) -> SimpleNamespace:
        """A handed-off generation request of `blocks` full prompt blocks (+ a partial one and decode pages): its KV
        written into the rank's pages, the context side's part done (`copy`: the hand-off keeps the host copies of
        what it resumed); `on_received` not called yet. Turns of one `session` share their earlier blocks."""
        seed = (sum(session.encode()) + 7) * 100_000 if session else rid * 1000
        data = [page_data(FA, seed + b) for b in range(blocks)]
        kvm = self.kvms[rank]
        cache = kvm.admit(rid, blocks + extra_pages)
        for b, d in enumerate(data):
            self.devices[rank].write(FA, cache.pages[FA][b], d)
        req = SimpleNamespace(
            py_request_id=rid,
            py_prompt_len=blocks * TPB + extra_tokens,
            py_max_new_tokens=max_new,
            py_decoding_iter=1,
            is_generation_only_request=True,
            py_disaggregated_params=SimpleNamespace(disagg_request_id=rid),
        )
        self.requests[rid] = req
        self.data[rid] = data
        self.chains[rid] = chain_of(session or str(rid), blocks)
        loaded = 0
        if prefill:
            loaded = int(self.prefill(str(rid), data, session, max_new=max_new)["hit"])
        if handoff:
            self.handoff(str(rid), blocks, rank, loaded=loaded, copy=copy, max_new=max_new)
        return req

    def receive(self, req, rank: int = 0) -> None:
        self.pools[rank].on_received(req, self.kvms[rank])

    def admit(
        self, rid: int, blocks: int, *, rank: int = 0, extra_pages: int = 1, **kw
    ) -> Optional[SimpleNamespace]:
        """The V2 scheduler's generation-init admission, as its headroom gate decides with no request decoding: a
        request of `blocks` prompt blocks (+ `extra_pages`) is admitted -- `request` -- only if it fits in every pool
        group; else the first short group's missing pages, with the free ones, go to the pool (`report_deficit`) and
        None comes back: it waits, the caller asks again at the next step."""
        short = self.kvms[rank].fits(blocks + extra_pages)
        if short:
            pg = min(short)
            need, free = short[pg]
            self.pools[rank].report_deficit(pg, need - free, None, free=free)
            return None
        return self.request(rid, blocks, rank=rank, extra_pages=extra_pages, **kw)

    def rooms(self, rank: int = 0) -> List[dict]:
        """The `room` reports rank `rank` sent, in order."""
        return self.clients[rank].ops("room")

    def needed(self, urid: str, block: int) -> bool:
        """Whether the directory still needs `block` of request `urid` from its generation rank (a segment the
        rank owns that has not landed)."""
        req = self.d.reqs.get(urid)
        if req is None:
            return False
        return any(s.start <= block < s.start + s.n for s in self.d._gen_owned(req))

    # ---- the executor loop ----

    def terminate(self, req, rank: int = 0) -> bool:
        """PyExecutor._terminate_request on the pool's path: `take` first, else free now. True if freed."""
        self.ended.add(req.py_request_id)
        if self.pools[rank].take(req, self.kvms[rank]):
            return False
        self.kvms[rank].free(req.py_request_id)
        self.freed_rids.append(req.py_request_id)
        return True

    def step(self, n: int = 1, dt: float = STEP_S) -> List[int]:
        """`n` decode steps on every rank: the executor's iteration end (`release_ready`, the released requests
        terminated and their time reported), the copy thread issuing the step's batch, the pool thread (while the
        copies are still queued), the copy thread waiting for them, the pool thread again, the directory's timeouts.
        Returns the rids freed."""
        freed = []
        for _ in range(n):
            self.t += dt
            for rid, req in self.requests.items():
                if rid not in self.ended:
                    req.py_decoding_iter += 1  # a decode step of every request still running
            for r, pool in enumerate(self.pools):
                released = pool.release_ready()
                for req in released:
                    if self.terminate(req, r):
                        freed.append(req.py_request_id)
                if (
                    released
                ):  # what py_executor times: their terminations (here the model's, by their blocks)
                    pool.note_close_work(
                        self.close_s_per_block
                        * sum(len(self.data.get(q.py_request_id, ())) for q in released)
                    )
                pool.pump_copies(wait=False)
                pool.pump()
                pool.pump_copies(wait=True)
                pool.pump()
            self.router.tick()
        return freed

    def until(self, cond, steps: int = 400) -> int:
        for i in range(steps):
            if cond():
                return i
            self.step()
        raise AssertionError(f"not reached in {steps} steps")

    def landed_bytes(self, rid: int) -> Dict[int, bytes]:
        """The bytes of each block of request `rid` the host owns now, read back from the arenas."""
        c = self.chains[rid]
        out = {}
        for s in self.d.segs.values():
            if (
                s.key != c[s.start * kp.HASH_BYTES : (s.start + 1) * kp.HASH_BYTES]
                or s.owner != "host"
            ):
                continue
            arena = self.m0 if s.host.machine == CTX_MACHINE else self.m1
            for i, runs in enumerate(kp.split_pages(s.host.wire(), s.n, s.host.gpp)):
                out[s.start + i] = b"".join(
                    ctypes.string_at(
                        arena.address(kp.Grains(arena.machine, *r)), r[3] * kp.GRAIN_BYTES
                    )
                    for r in runs
                )[:PAGE]
        return out

    def violations(self) -> List[tuple]:
        return [v for st in self.streams for v in st.violations]

    def close(self) -> None:
        for pool in self.pools:
            pool.close()
        for m in self.movers.values():
            m.close()
        self.arenas.close()
        self.m0.close()
        self.m1.close()
