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
"""``AtriumRank``'s backend on a GPU: the KVCM v2 seam primitives, copy engines, FABRIC mappings, the host arena.

Threads: the pool thread makes the calls here; the executor thread makes ``exec_copy``, ``exec_event``,
``exec_stream`` and also calls ``cache_slots``, ``wait_on``, ``borrow_window`` (a chunk's snapshot set when the reserve
is empty), ``room_bytes`` (the ctx hold-and-wait breaker) and ``free_bytes`` (the local reclaim's free floor).
The pool thread's copies, events and manager calls go on streams of its own; the executor's snapshot copies go on the
executor's current stream, right behind the forward that wrote the pages.

Streams. A CUDA stream is a queue: work on it waits for everything queued before it, including waits for other
work. Every stream here carries only what must be ordered together:

- ``stream``: moves, lent pages (snapshot sets, ctx-pool units), anything without its own;
- one stream per landing in flight (``TRTLLM_ATRIUM_LAND_STREAMS``, at most that many; 0 = ``stream``): a landing's
  allocation waits for the previous users of its own slots only, its copies and its completion event follow them,
  and nothing of another landing (whose slots may wait for the executor's step in flight) is in between;
- ``sync_stream`` (executor-following): waits for a prefill's forward, then closes its receive cache;
- holds on a ring of streams by time (``TRTLLM_ATRIUM_HOLD_STREAMS`` streams, a new one every
  ``TRTLLM_ATRIUM_HOLD_EPOCH_MS``; 0 = ``sync_stream``): a hold waits once for the executor's work queued when it
  was made, and the pages it lets go later are free for the next user as soon as that is done, not after whatever
  forward the executor-following stream waits for by then. With ``TRTLLM_ATRIUM_RELEASE_AT_LAST_USE=1`` (ctx) a
  request's cache moves onto that ring right after its last chunk is committed (``last_use``), so that one wait is
  for the request's own last forward: a hold made later, behind forwards the executor queued since, keeps it;
- ``borrow_stream``: the pool thread's borrows of window page sets (snapshots); a copy into a set on another stream
  (a landing's, the executor's) first waits for the event recorded on it after the borrow;
- ``digest_stream`` (checksum mode, highest priority): digests read pages whose writers are done; a digest never waits
  for a queue;
- the copy pacer's stream (``TRTLLM_ATRIUM_HOST_COPY_SLICE_MIB``, default 64; 0 = off: on ``stream``): moves of this
  GPU's pages to host arenas over its copy engines, one slice in flight (``atrium.mover.pacer``: a bulk copy
  towards host memory holds back the executor's own small device -> host copies, and under attention DP one late rank
  is every rank's late step). It follows ``stream``: each move first waits for what was queued there before it.
"""

import functools
import math
import os
import time
from typing import Dict, Optional

import numpy as np

from ...mover.copier import Copier
from ...mover.pacer import CopyPacer, PacedJob
from ...mover.slots import SlotStore, extents
from ...mover.streams import make_stream
from ...platform.hostmem import numa_free_bytes, numa_meminfo

from .fabric import CuDriver, HostSegment, PeerHost, PeerPools, export_pools, walk_chunks
from .seam import PRIORITY_MAX, ReceiveSlots, Seam, _cudart, destroy_event, record_event, wait_event
from .kvpools import KvLayout
from .streams import StreamPool, StreamRing, land_stream_priority

__all__ = ["KvcmBackend"]

GiB = 1 << 30
#: priority of lent window pages (snapshots): what a later borrow may not take
SNAP_PRIORITY = 35


class _HoldHandle:
    __slots__ = ("cache", "fa_slots", "partial")

    def __init__(self, cache, fa_slots, partial):
        self.cache, self.fa_slots, self.partial = cache, fa_slots, partial


class _PoolView:
    """A GPU pool as a (num_slots, slot_bytes / 4) int32 tensor, without a copy."""

    def __init__(self, base, slot_bytes, num_slots):
        self.__cuda_array_interface__ = {"shape": (int(num_slots), int(slot_bytes) // 4), "typestr": "<i4",
                                         "data": (int(base), False), "version": 3, "strides": None}


def _room_bytes(mgr, layout, resume_util: float) -> Dict[int, int]:
    """Free + evictable bytes per layer group above the resume floor -- the (1 - max_util_for_resume) share of the
    pool KVCM v2 keeps out of reach of new caches -- negative below it."""
    stats = mgr.get_storage_statistics(0)
    out = {}
    for g in layout.groups:
        s = stats[g.pool_group]
        floor = int(np.ceil((1.0 - resume_util) * int(s.total)))
        out[g.layer_group_id] = (int(s.free) + int(s.evictable) - floor) * g.page_bytes
    return out


class _PoolsLike:
    """``SlotStore.host_like``'s view of pools given as ``{layer group: [slot bytes per pool]}`` (an attention-TP
    member's arena, a staging store): groups in layer group order, as ``KvLayout`` lists them."""

    class _G:
        def __init__(self, lg, sizes):
            self.layer_group_id = int(lg)
            self.pools = [type("P", (), {"slot_bytes": int(b)})() for b in sizes]

    def __init__(self, pools):
        self.groups = [self._G(lg, sizes) for lg, sizes in sorted(((int(k), v) for k, v in pools.items()))]


class KvcmBackend:
    def __init__(self, kvcm, device: int, rewind_tokens: int, arena_bytes: int, win_frac: float = 0.25,
                 numa: Optional[int] = None, reserve: int = 0, unified: bool = False, caps=None):
        import torch

        self.torch = torch
        self.mgr = kvcm.impl
        #: KVCM v2 refuses to resume (create, re-admit) any cache while a pool group is above this utilization
        #: (kv_cache_config.max_util_for_resume, default 0.95): the pages above it are not usable for new work
        try:
            self.resume_util = float(self.mgr.init_config.max_util_for_resume)
        except Exception:  # noqa: BLE001 - an older manager without the gate
            self.resume_util = 1.0
        self.device = int(device)
        self.layout = KvLayout.from_manager(self.mgr, self.device)
        lay = self.layout
        if len(lay.fa_groups) != 1 or len(lay.window_groups) > 1:
            raise ValueError(f"atrium needs one full-attention and at most one window layer group: {lay.describe()}")
        self.tokens_per_block = lay.tokens_per_block
        self.fa_lg = lay.fa_groups[0]
        self.win_lg = lay.window_groups[0] if lay.window_groups else None
        self.window = lay.group(self.win_lg).window if self.win_lg is not None else 0
        self.window_blocks = (lay.group(self.win_lg).window_blocks(self.tokens_per_block, rewind_tokens)
                              if self.win_lg is not None else 0)
        self._stream_obj = make_stream(self.device)
        self.stream = int(self._stream_obj.cuda_stream)
        # the stream that follows the executor: waits for the executor's events (a prefill's forward and snapshot
        # copies) and carries the releases of pages the executor used (receive caches at prefill end, hand-off holds).
        # The landing streams (and ``stream``) never wait for the executor, so fresh receive slots are ready as soon as
        # their last user is done (on one shared stream a landing's slots waited p50 0.45 s, the rest of the executor's
        # step, behind a prefill end queued there).
        self._sync_obj = make_stream(self.device)
        self.sync_stream = int(self._sync_obj.cuda_stream)

        make = functools.partial(make_stream, self.device)  # (TRTLLM_ATRIUM_OWN_STREAMS: streams of their own)
        # (the pool itself is made on every server, the priority only where requests land: skipping the pool would
        # move the streams PyTorch's round robin hands every later caller)
        land_priority = land_stream_priority(caps)

        def make_land():  # (TRTLLM_ATRIUM_LAND_STREAM_PRIORITY=1: the highest stream priority, see there)
            return make_stream(self.device, land_priority)

        # a landing short of free slots evicts them ahead in slices of this many pages (0: the allocation evicts them
        # itself, in one manager call)
        self.prefree_slice = int(os.environ.get("TRTLLM_ATRIUM_PREFREE_SLICE", "256") or 0)
        n_land = int(os.environ.get("TRTLLM_ATRIUM_LAND_STREAMS", "32") or 0)
        self.land_streams = StreamPool(make_land, n_land) if n_land > 0 else None
        n_hold = int(os.environ.get("TRTLLM_ATRIUM_HOLD_STREAMS", "16") or 0)
        self.hold_streams = (StreamRing(make, n_hold, float(os.environ.get("TRTLLM_ATRIUM_HOLD_EPOCH_MS", "250")) / 1e3)
                             if n_hold > 0 else None)
        # the streams ``last_use`` moved caches onto (empty until it ran: ``hold`` reads no cache's stream then)
        self._last_use_streams: set = set()
        # window page sets (snapshots) the pool thread borrows: the borrow orders this stream after the pages' previous
        # users, and an event recorded on it right after is what a copy into the set on another stream waits for
        self._borrow_obj = make()
        self.borrow_stream = int(self._borrow_obj.cuda_stream)
        # digests: the pool thread waits for them, and a busy forward fills the SMs: the highest stream priority lets
        # the few small digest kernels start as soon as any block of the forward ends (at default priority a digest
        # took p50 10 ms / p90 59 ms on a loaded ctx rank)
        self._digest_obj = (make_stream(self.device, torch.cuda.Stream.priority_range()[1]
                                        if hasattr(torch.cuda.Stream, "priority_range") else -1)
                            if os.environ.get("TRTLLM_ATRIUM_DIGEST_STREAM", "1") != "0" else None)
        self.digest_stream = int(self._digest_obj.cuda_stream) if self._digest_obj is not None else self.stream
        self.seam = Seam(self.mgr, lay, self.stream, caps=caps)
        self.copier = Copier()
        self.exec_copier = Copier()
        # moves to host arenas over the copy engines, in slices (0 = off: queued whole on `stream`)
        slice_mib = int(os.environ.get("TRTLLM_ATRIUM_HOST_COPY_SLICE_MIB", "64") or 0)
        self.pacer = (CopyPacer(self.device, slice_mib << 20, name=f"atrium-copy-pacer-{self.device}", torch_mod=torch)
                      if slice_mib > 0 else None)
        self.pacer_desc = (f"slices of {slice_mib} MiB, {self.pacer.mode}" if self.pacer is not None else "off")
        self._gpu_store = lay.gpu_store()
        self._peers = {}
        self._peer_hosts = {}
        self.cu = CuDriver()
        self.numa = self.cu.host_numa_of(self.device) if numa is None else int(numa)
        # host arena carved like the GPU pools; the window share by bytes. Unified (TRTLLM_ATRIUM_HOST_UNIFIED):
        # one byte range both groups share, in chunks of lcm(page bytes) (Muse Spark: 7 MiB = 7 FA blocks or 2 window
        # blocks), each chunk one group's at a time (the service's ChunkAllocator); win_frac is not used
        self.arena = None
        self.arena_slots: Dict[int, int] = {}
        self.arena_shrunk = 0
        self._win_frac = win_frac
        fa_page = lay.group(self.fa_lg).page_bytes
        win_page = lay.group(self.win_lg).page_bytes if self.win_lg is not None else 0
        self.arena_chunk = 0
        if unified and win_page:
            self.arena_chunk = fa_page * win_page // math.gcd(fa_page, win_page)
            if self.arena_chunk > 64 << 20:
                raise ValueError(f"unified host arena: {fa_page}- and {win_page}-byte blocks need "
                                 f"{self.arena_chunk}-byte chunks (more than 64 MiB)")
        self._alloc_arena(arena_bytes, reserve)
        self.lg_page = {g.layer_group_id: g.page_bytes for g in lay.groups}
        self.nic = None
        #: a second NIC agent on the other rail of this GPU's pair (its GPU pools only): reads of a peer's GPU pools
        #: of at least ``nic_stripe_bytes`` are striped over both rails when the peer has one too
        self.nic2 = None
        self.nic_native = None  # (native agents per rail, TRTLLM_ATRIUM_NIC_NATIVE=1: _open_native_nic)
        self.nic_native_why = "the Python agents"
        self.nic_stripe_bytes = int(float(os.environ.get("TRTLLM_ATRIUM_NIC_STRIPE_MIB", "64")) * (1 << 20))
        #: striped transfers started, second parts that failed to post
        self.nic_striped = 0
        self.nic_stripe_errors = 0
        self.nic_open_s = 0.0

    def _alloc_arena(self, arena_bytes: int, reserve: int) -> None:
        """The host arena of about ``arena_bytes`` (``self.arena`` None below 1 GiB), carved like the GPU pools; a try
        the NUMA node cannot hold shrinks the next one (``arena_shrunk``)."""
        lay = self.layout
        fa_page = lay.group(self.fa_lg).page_bytes
        win_page = lay.group(self.win_lg).page_bytes if self.win_lg is not None else 0
        while arena_bytes >= GiB:
            if self.arena_chunk:
                n_chunks = int(arena_bytes) // self.arena_chunk
                self.arena_slots = {self.fa_lg: n_chunks * (self.arena_chunk // fa_page),
                                    self.win_lg: n_chunks * (self.arena_chunk // win_page)}
                need = n_chunks * self.arena_chunk
            else:
                n_win = int(arena_bytes * self._win_frac) // win_page if win_page else 0
                n_fa = int(arena_bytes - n_win * win_page) // fa_page
                self.arena_slots = {self.fa_lg: n_fa}
                if self.win_lg is not None:
                    self.arena_slots[self.win_lg] = n_win
                need = n_fa * fa_page + n_win * win_page
            try:
                self.arena = HostSegment(need, self.numa, self.device, self.cu)
            except RuntimeError as exc:
                if "OUT_OF_MEMORY" not in str(exc):
                    raise
                # the NUMA node has less free than planned (another process took some, cache came back, or the
                # kernel's watermark boost after the previous arena: an arena failed with 16 GiB left and fit 6 GiB
                # lower): what is free now less the reserve, and 1 % (>= 1 GiB) less than this try
                arena_bytes = int(arena_bytes - max(GiB, arena_bytes // 100))
                if reserve:
                    arena_bytes = min(arena_bytes, numa_free_bytes(self.numa) - int(reserve))
                self.arena_shrunk += 1
                continue
            break
        if self.arena is not None:
            self._arena_store, _ = SlotStore.host_like(lay, self.arena.base, self.arena_slots, owner="own",
                                                       unified=self.arena_chunk)
        else:
            self.arena_slots = {}

    def rebuild_arena(self, arena_bytes: int, reserve: int) -> None:
        """Give the host arena back and allocate one of about ``arena_bytes`` instead (before anything uses it: the
        start-up's watermark boost clearing, unboost.py, grows it once the kernel holds less)."""
        if self.arena is not None:
            self.arena.close()
            self.arena = None
        self._alloc_arena(arena_bytes, reserve)

    # ---------------------------------------------------------------- registration
    def bind_thread(self) -> None:
        self.seam.bind_thread()
        self.torch.cuda.set_device(self.device)

    def fingerprint(self) -> str:
        return self.layout.fingerprint()

    def kv_logical(self) -> Dict[int, int]:
        """The whole block's page bytes per layer group. A member of an attention-TP instance holds a head slice;
        ``self.members`` (set by the connector) ranks share every group's heads evenly."""
        n = int(getattr(self, "members", 1) or 1)
        return {g.layer_group_id: g.page_bytes * n for g in self.layout.groups}

    def kv_buffers(self) -> Dict[int, list]:
        """Per layer group, per pool: ((layer id, role), bytes) of the pool's buffers in slot order (gather.py: an
        attention-TP instance's layout and a whole-head reader's). Each buffer's offset in the slot is read from the
        manager (its pages' base address less the pool's); the buffers must tile the slot."""
        descs = {int(d.pool_group_index): d for d in self.mgr.pool_group_descs}
        out = {}
        for g in self.layout.groups:
            d = descs[g.pool_group]
            var = [v for v in d.slot_desc.variants if int(v.layer_group_id) == g.layer_group_id]
            if len(var) != 1:
                raise ValueError(f"layer group {g.layer_group_id}: {len(var)} slot variants")
            pools = []
            for pool, cb in zip(g.pools, var[0].coalesced_buffers):
                rows = []
                for b in cb.buffer_ids:
                    off = int(self.mgr.get_mem_pool_base_address(b.layer_id, b.role)) - pool.base
                    rows.append((off, (int(b.layer_id), str(b.role)), int(cb.single_buffer_size)))
                rows.sort()
                at = 0
                for off, key, nb in rows:
                    if off != at:
                        raise ValueError(f"layer group {g.layer_group_id} pool {pool.pool}: buffer {key} at {off}, "
                                         f"expected {at}")
                    at += nb
                if at != pool.slot_bytes:
                    raise ValueError(f"layer group {g.layer_group_id} pool {pool.pool}: buffers {at} B, slot "
                                     f"{pool.slot_bytes} B")
                pools.append([(key, nb) for _, key, nb in rows])
            if len(pools) != len(g.pools):
                raise ValueError(f"layer group {g.layer_group_id}: {len(pools)} coalesced buffers, "
                                 f"{len(g.pools)} pools")
            out[g.layer_group_id] = pools
        return out

    def groups_desc(self) -> list:
        return [{"lg": g.layer_group_id, "window": g.window, "page_bytes": g.page_bytes, "num_slots": g.num_slots,
                 "tpb": self.tokens_per_block, "pools": [p.slot_bytes for p in g.pools]} for g in self.layout.groups]

    def capacity_bytes(self) -> Dict[int, int]:
        return {g.layer_group_id: g.num_slots * g.page_bytes for g in self.layout.groups}

    def export_pools(self) -> dict:
        return export_pools(self.layout, self.cu)

    def arena_desc(self) -> Optional[dict]:
        if self.arena is None:
            return None
        desc = {"size": self.arena.size, "blob": self.arena.export(), "numa": self.numa, "base": self.arena.base,
                "num_slots": {str(k): v for k, v in self.arena_slots.items()}}
        if self.arena_chunk:
            desc["unified"] = {"chunk": self.arena_chunk}
        return desc

    # ---------------------------------------------------------------- NIC (RDMA, nic.py)
    def nic_open(self, name: str, gpu_pools: bool) -> None:
        """This process's NIC agent: the host arena registered (peers read and write it), and with ``gpu_pools`` the
        GPU pools too (GPUDirect RDMA into and out of them), one registration per physical piece."""
        from ...mover.nic import REG_MAX, NicAgent, rail_device, rail_devices, second_rail

        t0 = time.perf_counter()
        gpu = getattr(self, "gpu", None)
        gpu = self.device if gpu is None else int(gpu)  # (the rail is the physical GPU's, connector.physical_gpu)
        nic = NicAgent(f"atrium-nic-{name}-{os.getpid()}", rail_devices(gpu))
        rails = int(os.environ.get("TRTLLM_ATRIUM_NIC_RAILS", "2") or 1)
        nic2 = (NicAgent(f"atrium-nic2-{name}-{os.getpid()}", rail_device(second_rail(gpu)))
                if gpu_pools and rails >= 2 and second_rail(gpu) is not None else None)
        if self.arena is not None:
            # the NIC registers the arena by its CPU mapping: give the CPU access to it (the GPU keeps its own)
            self.cu.set_access(self.arena.base, self.arena.size, [self.device], host_numa=self.numa)
            st = self._arena_store
            if self.arena_chunk:
                # one range for both groups, in pieces of whole chunks (no block crosses a piece)
                used = max(n * self.lg_page[lg] for lg, n in st.num_slots.items())
                piece = REG_MAX // self.arena_chunk * self.arena_chunk
                nic.register([(self.arena.base + o, min(piece, used - o)) for o in range(0, used, piece)], "DRAM")
            else:
                for lg, pools in st.groups.items():
                    for base, sb in pools:
                        nic.register_slots(base, sb, st.num_slots.get(lg, 0), "DRAM")
        vram_rows = []
        if gpu_pools:
            seen = set()
            for g in self.layout.groups:
                for p in g.pools:
                    key = (p.pool_group, p.pool)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows = []
                    for off, size, _ in walk_chunks(self.cu, p.base, p.slot_bytes * p.num_slots):
                        rows += [(p.base + off + o, min(REG_MAX, size - o)) for o in range(0, size, REG_MAX)]
                    nic.register(rows, "VRAM", self.device)
                    if nic2 is not None:
                        nic2.register(rows, "VRAM", self.device)
                    vram_rows += rows
        self.nic = nic
        self.nic2 = nic2
        if gpu_pools and os.environ.get("TRTLLM_ATRIUM_NIC_NATIVE", "0") == "1":
            self._open_native_nic(name, gpu, vram_rows)
        self.nic_open_s = time.perf_counter() - t0

    def _open_native_nic(self, name: str, gpu: int, vram_rows) -> None:
        """TRTLLM_ATRIUM_NIC_NATIVE=1: the transfers into and out of this GPU's pools are posted and driven by a
        native thread (atrium.mover.nicloop), not by the interpreter, one agent per rail with the same VRAM
        registration. Peers keep addressing this process through the Python agents (their metadata is what the
        service distributes). Without the library or an agent: the Python agents (logged)."""
        from ...mover.nic import rail_device, rail_devices, second_rail
        try:
            from ...mover.nicloop import NativeNic

            n1 = NativeNic(f"atrium-nicn-{name}-{os.getpid()}", rail_devices(gpu))
            n1.register(vram_rows, "VRAM", self.device)
            n2 = None
            if self.nic2 is not None:
                n2 = NativeNic(f"atrium-nicn2-{name}-{os.getpid()}", rail_device(second_rail(gpu)))
                n2.register(vram_rows, "VRAM", self.device)
            self.nic_native = (n1, n2)
            self.nic_native_why = "the native loop (atrium.mover.nicloop)"
        except Exception as exc:  # noqa: BLE001 - the Python agents carry on
            self.nic_native = None
            self.nic_native_why = f"Python agents ({exc!r})"

    def nic_desc(self) -> Optional[dict]:
        if self.nic is None:
            return None
        st = self._gpu_store
        return {"meta": self.nic.metadata(), "devices": self.nic.env.get("UCX_NET_DEVICES"), **self.nic.gid_desc(),
                # the second rail's agent (GPU pools only): a peer stripes large reads of them over both rails
                "meta2": self.nic2.metadata() if self.nic2 is not None else None,
                "devices2": self.nic2.env.get("UCX_NET_DEVICES") if self.nic2 is not None else None,
                "registered": self.nic.registered_bytes(), "vram": "VRAM" in self.nic.registered_bytes(),
                # this process's GPU pools as a peer reads them over the NIC (its own addresses, its device ordinal)
                "pools": {"device": self.device, "groups": {str(lg): [list(x) for x in pools]
                                                            for lg, pools in st.groups.items()},
                          "num_slots": {str(lg): n for lg, n in st.num_slots.items()},
                          "bounds": self.nic.vram_bounds()},
                # its host arena's registration pieces (a peer writing or reading it with another carving cuts there)
                **({"dram_bounds": self.nic.dram_bounds()} if self.nic.dram_bounds() else {})}

    def nic_transfer(self, op: str, local_store, local_slots: Dict[int, np.ndarray], arena: dict,
                     remote_slots: Dict[int, np.ndarray], stripe: Optional[bool] = None):
        """Start a one-sided ``op`` ("read": the peer's slots -> local slots; "write": local -> peer) over the NIC.
        ``local_store``: this process's GPU pools or its own arena. The peer: a host arena (the READY message's
        arena entry) or, with ``arena["vram"]``, a peer's GPU pools ({"owner", "nic", "vram": its nic_desc pools,
        "nic2": its second rail's agent or None}). A transfer between GPU pools of ``nic_stripe_bytes`` or more (or
        any, with ``stripe``) goes over both rails when both sides have a second agent, in two parts of about equal
        bytes. Returns the handle (``nic_state``)."""
        if self.nic is None:
            raise RuntimeError("no NIC agent in this process")
        if not arena.get("nic"):
            raise RuntimeError(f"peer {arena.get('owner', arena.get('idx'))} has no NIC registration")
        vram = arena.get("vram")
        if vram:
            rstore = SlotStore("gpu", int(vram["device"]),
                               {int(lg): tuple(tuple(int(v) for v in x) for x in pools)
                                for lg, pools in vram["groups"].items()},
                               {int(lg): int(n) for lg, n in vram["num_slots"].items()})
        else:
            rstore, _ = SlotStore.host_like(_PoolsLike(arena["pools"]) if arena.get("pools") else self.layout,
                                            int(arena["base"]), {int(k): int(v) for k, v in arena["num_slots"].items()},
                                            unified=int((arena.get("unified") or {}).get("chunk", 0)))
        la, ln, ra = [], [], []
        for lg, ls in local_slots.items():
            ls = np.asarray(ls, np.int64)
            rs = np.asarray(remote_slots[lg], np.int64)
            for (lb, sb), (rb, rsb) in zip(local_store.groups[lg], rstore.groups[lg]):
                if sb != rsb:
                    raise ValueError(f"layer group {lg}: slot bytes {sb} here, {rsb} in arena {arena.get('idx')}")
                la.append(lb + ls * local_store.step(lg, sb))
                ln.append(np.full(ls.size, sb, np.int64))
                ra.append(rb + rs * rstore.step(lg, sb))
        owner = str(arena.get("owner", arena.get("idx")))
        kind = "VRAM" if local_store.kind == "gpu" else "DRAM"
        native = getattr(self, "nic_native", None) if kind == "VRAM" else None
        nic, nic2 = native if native else (self.nic, self.nic2)
        peer = nic.connect(owner, bytes(arena["nic"]))
        la, ln, ra = np.concatenate(la), np.concatenate(ln), np.concatenate(ra)
        kw = dict(remote_device=int(vram["device"]) if vram else 0,
                  remote_bounds=vram.get("bounds") if vram else arena.get("nic_bounds"))
        rkind = "VRAM" if vram else "DRAM"
        from ...mover.nic import Striped, stripe_rows

        if (vram and kind == "VRAM" and nic2 is not None and arena.get("nic2") and ln.size > 1
                and (stripe if stripe is not None else int(ln.sum()) >= self.nic_stripe_bytes)):
            a, b = stripe_rows(ln, 2)
            h0 = nic.post(op.upper(), (la[a], ln[a]), kind, self.device, ra[a], rkind, peer, **kw)
            try:
                peer2 = nic2.connect(owner, bytes(arena["nic2"]))
                h1 = nic2.post(op.upper(), (la[b], ln[b]), kind, self.device, ra[b], rkind, peer2, **kw)
            except Exception:  # noqa: BLE001 - the first part runs: the transfer fails once it has ended
                self.nic_stripe_errors += 1
                return Striped([(nic, h0)], failed_to_post=1)
            self.nic_striped += 1
            return Striped([(nic, h0), (nic2, h1)])
        h = nic.post(op.upper(), (la, ln), kind, self.device, ra, rkind, peer, **kw)
        return Striped([(nic, h)]) if native else h  # (a native job is polled through its agent: Striped.state)

    def scratch_store(self, n_fa: int):
        """A GPU scratch buffer of ``n_fa`` FA slots (made once, registered with the NIC agent): the destination of
        the read-pressure test, never part of the KV pools."""
        nbytes = int(n_fa) * self.lg_page[self.fa_lg]
        if getattr(self, "_scratch", None) is None or self._scratch[1] < nbytes:
            # cuMemCreate with gpuDirectRDMACapable, as the KV pools are (the caching allocator's memory may not be
            # RDMA-capable: a NIC read into it ends in a remote disconnect)
            from cuda.bindings import driver as cu

            from ...mover.nic import REG_MAX

            prop = cu.CUmemAllocationProp()
            prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            loc = cu.CUmemLocation()
            loc.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            loc.id = self.device
            prop.location = loc
            prop.allocFlags.gpuDirectRDMACapable = 1
            gran = self.cu.granularity(prop)
            size = -(-nbytes // gran) * gran
            handle = self.cu.create(size, prop)
            base = self.cu.reserve(size, gran)
            self.cu.map(base, size, handle)
            self.cu.set_access(base, size, [self.device])
            self._scratch = (base, size, handle)
            for agent in (self.nic, self.nic2):
                if agent is not None:
                    agent.register([(base + o, min(REG_MAX, size - o)) for o in range(0, size, REG_MAX)], "VRAM",
                                   self.device)
        store, _ = SlotStore.host_like(self.layout, int(self._scratch[0]), {self.fa_lg: int(n_fa)}, kind="gpu")
        return store

    def stage_store(self, pools: Dict[int, list], n: Dict[int, int]):
        """The staging store of head-slice landings (gather.py): ``n[lg]`` slots of ``pools[lg]`` bytes per pool, in
        one GPU buffer made once (RDMA-capable, registered with the NIC agents, ``TRTLLM_ATRIUM_STAGE_MB`` or what a
        chunk needs if more), reused by every chunk (one landing at a time uses it)."""
        from .gather import STAGE_MB

        need = sum(int(n[lg]) * sum(int(b) for b in pools[lg]) for lg in n)
        if getattr(self, "_stage", None) is None or self._stage[1] < need:
            from cuda.bindings import driver as cu

            from ...mover.nic import REG_MAX

            prop = cu.CUmemAllocationProp()
            prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            loc = cu.CUmemLocation()
            loc.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            loc.id = self.device
            prop.location = loc
            prop.allocFlags.gpuDirectRDMACapable = 1
            gran = self.cu.granularity(prop)
            size = -(-max(need, STAGE_MB << 20) // gran) * gran
            handle = self.cu.create(size, prop)
            base = self.cu.reserve(size, gran)
            self.cu.map(base, size, handle)
            self.cu.set_access(base, size, [self.device])
            self._stage = (base, size, handle)  # (a smaller one before it stays mapped: registered with the NIC)
            for agent in (self.nic, self.nic2):
                if agent is not None:
                    agent.register([(base + o, min(REG_MAX, size - o)) for o in range(0, size, REG_MAX)], "VRAM",
                                   self.device)
        store, _ = SlotStore.host_like(_PoolsLike(pools), int(self._stage[0]), n, kind="gpu")
        return store

    def gather(self, dst_store, dst: Dict[int, np.ndarray], stage, src: Dict[int, dict], templates: Dict[int, object],
               stream: Optional[int] = None) -> None:
        """Copy the staged slices into whole pages by each layer group's conversion plan (``atrium.blocks``): one
        range per plan segment per block, on ``stream`` (copy engines)."""
        from ...blocks import addresses

        da, sa, nb = [], [], []
        for lg, t in templates.items():
            sp, dp = stage.groups[lg], dst_store.groups[lg]
            ms = sorted(src[lg])
            sbase = {m: [b for b, _ in sp] for m in ms}
            sstride = {m: [stage.step(lg, sb) for _, sb in sp] for m in ms}
            dbase = {0: [b for b, _ in dp]}
            dstride = {0: [dst_store.step(lg, sb) for _, sb in dp]}
            d, s_, n_ = addresses(t, sbase, sstride, {m: np.asarray(src[lg][m], np.int64) for m in ms}, dbase, dstride,
                                  {0: np.asarray(dst[lg], np.int64)})
            da.append(d), sa.append(s_), nb.append(n_)
        if nb:
            self.copier.copy_ranges(np.concatenate(da), np.concatenate(sa), np.concatenate(nb),
                                    self.stream if stream is None else int(stream))

    def hbm_bytes(self) -> int:
        free, total = self.torch.cuda.mem_get_info(self.device)
        return int(total)

    def host_mem_gib(self) -> dict:
        """This process's NUMA node: free, file and anonymous memory now (GiB), for the stats line."""
        m = numa_meminfo(self.numa)
        return {k: round(m.get(k, 0) / GiB) for k in ("MemFree", "FilePages", "AnonPages")}

    def nic_state(self, h) -> str:
        from ...mover.nic import Striped

        return h.state() if isinstance(h, Striped) else self.nic.state(h)

    def forget_import(self, key: tuple):
        """An import of a replaced process's memory, ("arena", index) or ("gpu", owner name), is detached; the caller
        closes it (the callable returned; None: nothing imported) once no copy through it runs."""
        imp = (self._peer_hosts if key[0] == "arena" else self._peers).pop(key[1], None)
        return None if imp is None else imp.close

    def pool_group_of(self, lg: int) -> int:
        return int(self.layout.group(lg).pool_group)

    def lg_of_pool_group(self, pool_group: int) -> int:
        for g in self.layout.groups:
            if int(g.pool_group) == int(pool_group):
                return g.layer_group_id
        return self.fa_lg

    def page_bytes(self, lg: int) -> int:
        return self.lg_page[lg]

    def describe(self) -> dict:
        return self.layout.describe()

    # ---------------------------------------------------------------- stores
    def gpu_store(self):
        return self._gpu_store

    def peer_store(self, export, name):
        pp = PeerPools(export, self.device, self.layout, owner=name, cu=self.cu)
        self._peers[name] = pp
        return pp.store

    def arena_store(self, arena: dict, own: bool):
        if own and self.arena is not None:
            return self._arena_store
        key = int(arena["idx"])
        ph = self._peer_hosts.get(key)
        if ph is None:
            ph = PeerHost(bytes(arena["blob"]), int(arena["size"]), self.device, self.cu)
            self._peer_hosts[key] = ph
        # (an arena of an attention-TP member is carved by its own pools: head slices)
        store, _ = SlotStore.host_like(_PoolsLike(arena["pools"]) if arena.get("pools") else self.layout, ph.base,
                                       {int(k): int(v) for k, v in arena["num_slots"].items()},
                                       owner=str(arena.get("owner", key)),
                                       unified=int((arena.get("unified") or {}).get("chunk", 0)))
        return store

    def free_bytes(self) -> Dict[int, int]:
        """Usable free bytes per layer group: free + evictable pages less the resume floor, the (1 -
        max_util_for_resume) share of the pool KVCM v2 keeps out of reach of new caches (``KvCache::resume`` refuses
        any cache while a pool group is above max_util_for_resume: gen ranks at 95.9 % stalled a 1,131-block admission
        and the attention-DP pad dummy with 7,408 pages free)."""
        return {lg: max(0, v) for lg, v in _room_bytes(self.mgr, self.layout, self.resume_util).items()}

    def room_bytes(self) -> Dict[int, int]:
        """``free_bytes`` unclamped: negative by what a pool group lacks to reach its resume floor (no cache resumes
        there; the ctx hold-and-wait breaker frees that much plus one chunk)."""
        return _room_bytes(self.mgr, self.layout, self.resume_util)

    # ---------------------------------------------------------------- copies and events
    def copy(self, dst_store, dst, src_store, src, stream: Optional[int] = None) -> None:
        self.copier.copy_slots(dst_store, dst, src_store, src, self.stream if stream is None else int(stream))

    def copy_out(self, parts) -> object:
        """Moves of this GPU's pages to host arenas over the copy engines: ``parts`` = [(dst_store, dst_slots,
        src_store, src_slots)]. With the copy pacer: one paced job after what ``stream`` holds so far (``done`` /
        ``sync`` / ``destroy`` take it); without: queued on ``stream``, an event recorded after them."""
        if self.pacer is not None and self.pacer.dead is None:
            da, sa, nb = [], [], []
            for dst_store, dst, src_store, src in parts:
                d, s, n = extents(dst_store, dst, src_store, src)
                da.append(d), sa.append(s), nb.append(n)
            d, s, n = (np.concatenate(x) if x else np.empty(0, np.int64) for x in (da, sa, nb))
            after = record_event(self.stream)
            try:
                return self.pacer.submit(d, s, n, after=after)
            except RuntimeError:  # (its thread could not start: unpaced, as without it)
                destroy_event(after)
        for dst_store, dst, src_store, src in parts:
            self.copy(dst_store, dst, src_store, src)
        return record_event(self.stream)

    def exec_copy(self, dst_store, dst, src_store, src) -> None:
        self.exec_copier.copy_slots(dst_store, dst, src_store, src, int(self.torch.cuda.current_stream().cuda_stream))

    def record(self, stream: Optional[int] = None):
        return record_event(self.stream if stream is None else int(stream))

    def wait_on(self, stream: Optional[int], ev) -> None:
        """``stream`` (the backend's own when None) waits for ``ev``."""
        if ev is not None:
            wait_event(self.stream if stream is None else int(stream), ev)

    def exec_stream(self) -> int:
        """The executor's current stream (executor thread)."""
        return int(self.torch.cuda.current_stream().cuda_stream)

    def exec_event(self):
        return record_event(int(self.torch.cuda.current_stream().cuda_stream))

    def peek(self, ev) -> bool:
        """Whether ``ev`` is done, for reports only. On hardware it is ``done``: an event query has no effect on the
        event. (A test backend's ``done`` also advances its events; its ``peek`` does not, so a report changes
        nothing it serves.)"""
        return self.done(ev)

    def done(self, ev) -> bool:
        if ev is None:
            return True
        if isinstance(ev, PacedJob):
            return ev.done()
        rt = _cudart()
        err = rt.cudaEventQuery(ev)
        err = err[0] if isinstance(err, tuple) else err
        if err == rt.cudaError_t.cudaSuccess:
            return True
        if err == rt.cudaError_t.cudaErrorNotReady:
            return False
        raise RuntimeError(f"cudaEventQuery: {err}")

    def sync(self, ev) -> None:
        if isinstance(ev, PacedJob):
            ev.wait()
        elif ev is not None:
            rt = _cudart()
            rt.cudaEventSynchronize(ev)

    def wait_event(self, ev) -> None:
        """The executor-following stream waits for `ev` (an executor event)."""
        if ev is not None:
            wait_event(self.sync_stream, ev)

    def destroy(self, ev) -> None:
        if ev is not None and not isinstance(ev, PacedJob):
            destroy_event(ev)

    # ---------------------------------------------------------------- caches
    @staticmethod
    def cache_slots(cache, lg: int, n: int) -> np.ndarray:
        idx = np.asarray(cache.get_base_page_indices(lg), dtype=np.int64)
        out = np.full(int(n), -1, np.int64)
        m = min(int(n), idx.size)
        out[:m] = idx[:m]
        return out

    def receive_alloc(self, scope, tokens, end: int, rewind: int, match_end: Optional[int] = None):
        """Receive slots on a stream of the landing's own (``rs.stream``; the shared ``stream`` when the pool has
        none left), given back when the receive cache closes."""
        own = self.land_streams.take() if self.land_streams is not None else None
        try:
            rs = ReceiveSlots.alloc(self.seam, scope, tokens, end, rewind, prefree_slice=self.prefree_slice,
                                    match_end=match_end, stream=own)
        except Exception:
            self.land_streams.give(own) if own is not None else None
            raise
        if rs is None:
            if own is not None:
                self.land_streams.give(own)
            return None
        rs.own_stream = own
        return rs

    def receive_publish(self, rs, ev, slice_blocks: int) -> None:
        rs.publish(ev, slice_blocks=slice_blocks, suspend=False)

    def receive_slots(self, rs, lg: int, n: int) -> np.ndarray:
        return self.cache_slots(rs.cache, lg, n)

    def receive_close(self, rs) -> None:
        """Close a receive cache on the executor-following stream (its pages may have been read by the executor; the
        stream switch orders it after the landing's own copies too)."""
        cache = getattr(rs, "cache", None)
        if cache is not None and bool(cache.is_active):
            self.seam.bind_thread()
            cache.cuda_stream = self.sync_stream
        rs.close()
        own = getattr(rs, "own_stream", None)
        if own is not None and self.land_streams is not None:
            rs.own_stream = None
            self.land_streams.give(own)

    def borrow_window(self, n: int, stream: Optional[int] = None):
        """``n`` window pages lent outside the reuse tree (a snapshot's page set), as in ``borrow_pages``."""
        return self.borrow_pages(self.win_lg, n, stream)

    def evict_ahead_window(self, n: int) -> int:
        """Before a borrow of ``n`` window pages, with the seam's ``prefree_ready`` (TRTLLM_ATRIUM_PREFREE_READY=1 on
        a manager that counts its ready free slots): evict ahead what the ready free window slots do not cover, as a
        landing does. The evicted pages are at rest in the tree, least recently used, so their slots are ready, and
        the manager's ready-first order hands them to the borrow. Without it the borrow takes free slots that work
        still queued let go (a launch-ahead executor's commits free pages its queued forward reads), and the copies
        into the set wait for that forward. Returns the pages evicted (0 when off or when the ready slots suffice)."""
        if not (self.seam.prefree_ready and self.prefree_slice):
            return 0
        self.seam.bind_thread()
        short = int(n) - self.seam.ready_free_slots()[self.win_lg]
        return self.seam.prefree(self.win_lg, short, self.prefree_slice, 0) if short > 0 else 0

    def release_window(self, tags) -> None:
        self.release_pages(tags)

    def borrow_pages(self, lg: int, n: int, stream: Optional[int] = None):
        """``n`` pages of layer group ``lg`` lent outside the reuse tree (ctx VRAM pool: an at-rest unit moved into
        this GPU), as (tags, slot ids), or None when the manager cannot give them now. ``stream`` (the backend's own
        when None) is ordered after the pages' previous users: a copy into them goes on it, or waits for it."""
        self.seam.bind_thread()
        s = self.stream if stream is None else int(stream)
        tags = list(self.mgr.borrow_external_pages(int(lg), int(n), SNAP_PRIORITY, PRIORITY_MAX + 1, s))
        if len(tags) != int(n):
            if tags:
                self.mgr.release_external_pages(tags, s)
            return None
        return tags, np.asarray(self.mgr.external_page_slot_ids(tags), np.int64)

    def release_pages(self, tags) -> None:
        self.seam.bind_thread()
        self.mgr.release_external_pages(list(tags), self.stream)

    def hold(self, cache, k: int, fa=None) -> _HoldHandle:
        """Take a finished request's cache over as the holder of its FA blocks [0, k): its window pages and the FA
        pages past k are released now (an active cache; a suspended one keeps everything until closed). ``fa``: the
        slots of blocks [0, k), read by the caller on the executor thread before take_over returned (after it, the
        engine replaces the cache's page-index buffer with no lock against this thread's reads)."""
        self.seam.bind_thread()
        n = int(cache.num_blocks)
        fa = self.cache_slots(cache, self.fa_lg, k) if fa is None else np.asarray(fa, np.int64)
        partial = bool(cache.is_active)
        if partial:
            # its releases from now on on a hold stream (after the executor's work queued now, which includes its last
            # use of the pages): the pages it lets go later are ready for a landing at once (see the module doc). A
            # cache ``last_use`` already moved stays where it is: its stream waits for its last forward only.
            if not (self._last_use_streams and int(cache.cuda_stream) in self._last_use_streams):
                cache.cuda_stream = self.hold_streams.current() if self.hold_streams is not None else self.sync_stream
            if self.win_lg is not None:
                cache.release_block_pages(self.win_lg, 0, n)
            if n > k:
                cache.release_block_pages(self.fa_lg, k, n)
        return _HoldHandle(cache, fa, partial)

    def last_use(self, cache) -> bool:
        """ctx: the request's last chunk was committed, and its forward and snapshot copies are the last work queued on
        the executor's stream that uses its pages. Its releases from now on go on a hold stream: the switch makes that
        stream wait for an event recorded now on the executor's stream, at the pages' last use. Moved later (a hold
        is made when the request ends, after the executor queued further forwards), that wait would also cover those
        forwards, and a landing given the pages would wait for them (``hold``). False: the cache is not active."""
        if not bool(cache.is_active):
            return False
        self.seam.bind_thread()
        s = self.hold_streams.current() if self.hold_streams is not None else self.sync_stream
        cache.cuda_stream = s
        self._last_use_streams.add(int(s))
        return True

    def hold_release(self, h: _HoldHandle, a: int, b: int) -> None:
        if h.partial and h.cache is not None:
            h.cache.release_block_pages(self.fa_lg, int(a), int(b))

    def close_cache(self, cache) -> None:
        """Close a cache atrium was given but does not keep (its pages go back to the manager)."""
        self.seam.bind_thread()
        cache.close()

    def hold_close(self, h: _HoldHandle) -> None:
        if h.cache is not None:
            self.seam.bind_thread()
            h.cache.close()
            h.cache = None

    # ---------------------------------------------------------------- checksums (own GPU pools only)
    def _digest_rows(self, store, lg: int, slots: np.ndarray, chunk_bytes: int = 64 << 20) -> np.ndarray:
        """Digests of pages: per pool two weighted sums of a slot's int32 words (exact, int64), mixed across the pools
        in their order. The sums of every pool are left on the GPU and read back in one copy at the end (one wait, not
        one per pool), rows in chunks of at most ``chunk_bytes`` of int64 (the same sums whatever the chunk)."""
        torch = self.torch
        slots = np.asarray(slots, np.int64)
        out = np.zeros(slots.size, np.uint64)
        if not slots.size:
            return out
        dev = torch.device("cuda", self.device)
        # on a stream of their own: every caller digests pages whose writers are done (a landing seen complete, a
        # forward whose event is done, held or claimed pages), so nothing queued elsewhere is waited for
        with torch.cuda.stream(torch.cuda.ExternalStream(self.digest_stream, device=dev)):
            idx = torch.as_tensor(slots, device=dev)
            weights = getattr(self, "_digest_w", None)
            if weights is None:
                weights = self._digest_w = {}
            sums = []
            for base, sb in store.groups[lg]:
                view = torch.as_tensor(_PoolView(base, sb, store.num_slots[lg]), device=dev)
                w = view.shape[1]
                ww = weights.get(w)
                if ww is None:
                    ar = torch.arange(w, device=dev, dtype=torch.int64)
                    ww = weights[w] = (ar % 1021 + 1, (ar * 7) % 509 + 1)
                step = max(1, int(chunk_bytes) // max(1, w * 8))
                parts = []
                for i in range(0, slots.size, step):
                    rows = view.index_select(0, idx[i:i + step]).to(torch.int64)
                    parts.append(torch.stack([(rows * ww[0]).sum(1), (rows * ww[1]).sum(1)], 1))
                sums.append(parts[0] if len(parts) == 1 else torch.cat(parts))
            d_all = torch.stack(sums).cpu().numpy().astype(np.uint64)  # (pools, slots, 2): the one wait
        acc = None
        for pi in range(d_all.shape[0]):
            d = d_all[pi]
            h = d[:, 0] * np.uint64(0x9E3779B97F4A7C15) ^ d[:, 1] ^ np.uint64(pi + 1) * np.uint64(0xBF58476D1CE4E5B9)
            acc = h if acc is None else (acc * np.uint64(1099511628211)) ^ h
        return acc

    def checksum(self, store, lg: int, slots) -> np.ndarray:
        with np.errstate(over="ignore"):
            return self._digest_rows(store, lg, slots)

    def close(self) -> None:
        if self.pacer is not None:
            self.pacer.close()
        for pp in self._peers.values():
            pp.close()
        for ph in self._peer_hosts.values():
            ph.close()
        if self.arena is not None:
            self.arena.close()
