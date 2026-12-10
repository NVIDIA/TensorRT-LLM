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
"""Parked keepers on the real KV page manager, on one GPU, without a model and without a master.

A rank that lends spare room takes blocks from host memory into a keeper with new slots of its own GPU (a parked
keeper), and a request of that rank reads such a block by a copy inside the GPU. This script runs the calls the
engine makes for that (`new_kv_pool_keeper_cache` of the KV cache manager, the rules of `kv_pool.rank.keep`, the
pool's `LocalCopier`) on the page manager that actually runs, with the three block regions of GLM with NVFP4 KV:

  room       the spare room the rank reports: what stayed free for the window, minus the high mark
  alloc      a parked keeper of N blocks: N different slots, none of them a slot of another cache (a kept chain of
             the tree, a keeper with slots of its own, a request in flight), the cache suspended
  fill       blocks copied from host memory into the keeper's slots after the allocation's CUDA event, every byte
             compared through views of the KV memory
  held       the keeper's slots stay its own while twice the GPU's slots go through the GPU as short requests
  inside     the keeper's blocks copied into a request's slots inside the GPU, in a shuffled order, every byte
             compared
  drop       the master's drop: the rank asks, the let-go closes the keeper, nothing is reported as gone, the
             slots are free again and a later request gets them
  refuse     an order that would take the GPU below its high mark is refused before the page manager is asked;
             an allocation the page manager cannot make returns nothing and leaves nothing behind
  failed     a keeper whose copy failed is closed and its slots are free again
  timing     milliseconds on the executor thread to make and to close a keeper of 64, 512 and 4,096 blocks

Each case prints a line that starts with PASS or FAIL. The exit code is the number of cases that failed.

Run inside a TensorRT-LLM runtime that has this branch's `kv_cache_manager_v2.py`, on a GPU node (one GPU, about
9 GiB of its memory):  python park_probe.py [out.json] [blocks per keeper, default 512] [slots, default 4500]
"""

import importlib.util
import json
import math
import os
import sys
import time
import traceback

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
    VRAM,
    HostMemory,
    Layout,
    LocalCopier,
    host_bytes,
    host_layout,
)
from kv_pool.rank.keep import KEEPER_ID_BASE, KeptBlocks  # noqa: E402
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

try:
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
        new_kv_pool_keeper_cache,  # noqa: E402
    )
except ImportError as e:
    print(
        f"FAIL setup: this runtime's kv_cache_manager_v2.py has no new_kv_pool_keeper_cache ({e!r}); "
        f"it is not built from the branch this probe belongs to",
        flush=True,
    )
    sys.exit(100)

TPB = 64
SIZES = (79 * 64 * 352, 22 * 64 * 132)  # Packed FP8RoPE MLA records and indexer rows
ROLES = ("key", "index_key")
SCOPE = ReuseScope(lora_id=None)
LOW, HIGH = 0.10, 0.20
_tok = [0]


def tokens(n):
    a = _tok[0]
    _tok[0] += n
    return [TokenId(i) for i in range(a, a + n)]


def slots_of(kv, nblocks):
    return [
        int(x)
        for x in list(kv.get_base_page_indices(LayerGroupId(0), DEFAULT_BEAM_INDEX))[:nblocks]
    ]


def request(mgr, nblocks, commit=False, keep=False, close=False, extra=1):
    """A request cache over nblocks full blocks and `extra` more tokens.

    Returns (cache or None if refused, the slots of the full blocks, tree keeper or None).
    """
    toks = tokens(nblocks * TPB + extra)
    kv = mgr.create_kv_cache(SCOPE, toks)
    ok = False
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        if kv.resume(s.cuda_stream) and kv.resize(len(toks)):
            ok = True
            if commit:
                kv.commit(toks[: nblocks * TPB])
    s.synchronize()
    if not ok:
        kv.close()
        return None, [], None
    slots = slots_of(kv, nblocks)
    keeper = mgr.create_kv_cache(SCOPE, toks[: nblocks * TPB]) if keep else None
    if close:
        kv.close()
    return kv, slots, keeper


def pool_stat(mgr):
    """(slots of the GPU, slots a new allocation can take), as the engine's adapter reads them."""
    total, avail = 0, None
    for stat in mgr.get_storage_statistics(0):
        total = max(total, int(stat.total))
        a = int(stat.available)
        avail = a if avail is None else min(avail, a)
    return total, (avail or 0)


def view(base, stride, nslots, dev):
    class Raw:
        pass

    raw = Raw()
    raw.__cuda_array_interface__ = dict(
        shape=(nslots, stride), typestr="|u1", data=(int(base), False), version=2
    )
    return torch.as_tensor(raw, device=f"cuda:{dev}")


def pattern(region, blocks):
    """The byte every position of a block holds in one region: it depends on the block and the region."""
    return ((region * 17 + np.asarray(blocks, np.int64) * 7 + 1) % 251).astype(np.uint8)


class Probe:
    def __init__(self, n, nslots_wanted):
        self.n = n
        self.dev = torch.cuda.current_device()
        self.mgr = KVCacheManager(
            KVCacheManagerConfig(
                tokens_per_block=TPB,
                cache_tiers=[GpuCacheTierConfig(quota=nslots_wanted * sum(SIZES))],
                layers=[
                    AttentionLayerConfig(
                        layer_id=LayerId(0),
                        buffers=[
                            BufferConfig(role=DataRole(r), size=s) for r, s in zip(ROLES, SIZES)
                        ],
                        sliding_window_size=None,
                        num_sink_tokens=None,
                    )
                ],
                enable_partial_reuse=False,
                reuse_match_backoff=0,
            )
        )
        mgr = self.mgr
        self.regions = [
            (int(d.base), int(d.stride), int(d.size))
            for d in mgr.get_aggregated_pages(list(mgr.all_buffer_ids))
        ]
        self.nslots = int(mgr.pool_group_descs[0].num_slots)
        self.gpu = Layout(VRAM, self.dev, self.regions, self.nslots, "probe", "probe")
        self.views = [view(b, st, self.nslots, self.dev) for b, st, _ in self.regions]
        self.total = pool_stat(mgr)[0]
        # the stream the engine's KV cache manager allocates on; a keeper's allocation is queued on it
        self.stream = torch.cuda.Stream()
        self.copier = LocalCopier()
        self.asks = []
        self.alloc_calls = 0
        self.keep = KeptBlocks(
            TPB,
            1,
            free_share=self.free_share,
            destroy=self.destroy,
            low=LOW,
            high=HIGH,
            total_slots=lambda: self.total,
            request_leave=lambda *a: self.asks.append(a),
            lend=True,
            spare_window=0.3,
        )
        self.keep.managed = True
        self.next_pid = 1
        # Other caches on the GPU: a kept chain of the tree, a keeper with slots of its own, a request in flight.
        _, a, self.tree_keeper = request(mgr, 100, commit=True, keep=True, close=True)
        self.own, b, _ = request(mgr, 100)
        self.own.suspend()
        self.flight, c, _ = request(mgr, 100)
        self.others = set(a) | set(b) | set(c)
        assert len(self.others) == 300, "the other caches share slots"

    # ---- what the engine's adapter does
    def free_share(self):
        total, avail = pool_stat(self.mgr)
        return avail / total if total else 1.0

    def destroy(self, kid, cache):
        cache.close()
        self.mgr.clear_stats_excluded(kid)

    def alloc(self, kid, n):
        self.alloc_calls += 1
        return new_kv_pool_keeper_cache(self.mgr, self.stream.cuda_stream, TPB, kid, n)

    def park(self, n):
        """A park order of n blocks, up to the CUDA event of the allocation. Returns (keeper id, slots, keys)."""
        pid = self.next_pid
        self.next_pid += 1
        keys = [f"p{pid}b{i}".encode() for i in range(n)]
        kid = self.keep.park(pid, keys, self.alloc)
        if kid is None:
            return None, None, keys
        ready = torch.cuda.Event()
        ready.record(self.stream)
        ready.synchronize()
        return kid, np.asarray(self.keep.parked_slots(kid), np.int64), keys

    def let_go(self, kid):
        """The master's drop and its let-go for the ask that follows."""
        del self.asks[:]
        self.keep.apply_drop(kid)
        ((end_key, asked_kid, ask, keys, slots),) = self.asks
        return self.keep.apply_let_go(end_key, asked_kid, ask), keys, slots

    def wrong_bytes(self, slots, blocks):
        """Bytes in these GPU slots that are not the pattern of these blocks."""
        torch.cuda.synchronize()
        slots, blocks = np.asarray(slots, np.int64), np.asarray(blocks, np.int64)
        bad = 0
        for a in range(0, slots.size, 64):  # 64 blocks at a time: the comparison copies them
            idx = torch.as_tensor(slots[a : a + 64], device=f"cuda:{self.dev}")
            for r, (v, (_, _, size)) in enumerate(zip(self.views, self.regions)):
                want = torch.as_tensor(pattern(r, blocks[a : a + 64]), device=f"cuda:{self.dev}")[
                    :, None
                ]
                bad += int((v[idx][:, :size] != want).sum())
        return bad

    # ---- cases
    def case_room(self):
        for _ in range(8):
            self.keep.poll()
            time.sleep(0.05)
        total, free, spare = self.keep.room()
        want = pool_stat(self.mgr)[1] - math.ceil(HIGH * total)
        # the rank counts free slots from a share of the GPU, which can round one slot down
        return dict(
            total=total,
            layout_slots=self.nslots,
            free=free,
            spare=spare,
            ok=want - 1 <= spare <= want and spare >= self.n,
        )

    def case_alloc(self):
        before = pool_stat(self.mgr)[1]
        self.kid, self.slots, self.keys = self.park(self.n)
        if self.kid is None:
            return dict(ok=False, why="the park was refused")
        k = self.keep.parked[self.kid]
        s = self.slots.tolist()
        after = pool_stat(self.mgr)[1]
        out = dict(
            blocks=self.n,
            distinct=len(set(s)),
            in_range=all(0 <= x < self.nslots for x in s),
            shared_with_others=len(set(s) & self.others),
            suspended=not k.cache.is_active,
            free_before=before,
            free_after=after,
            busy=k.busy,
            lent=self.keep.lent,
            keys_in_rank_table=len(set(self.keys) & set(self.keep.mirror)),
        )
        out["ok"] = (
            out["distinct"] == self.n
            and out["in_range"]
            and not out["shared_with_others"]
            and out["suspended"]
            and before - after == self.n
            and k.busy
            and self.keep.lent == self.n
            and not out["keys_in_rank_table"]
        )
        return out

    def case_fill(self):
        n = self.n
        self.host = HostMemory(host_bytes(n, self.gpu))
        raw, off = self.host.view(), 0
        for r, (_, _, size) in enumerate(
            self.regions
        ):  # a host store has the regions one after the other
            raw[off : off + size * n].reshape(n, size)[:] = pattern(r, np.arange(n))[:, None]
            off += size * n
        layout = host_layout(self.host.address, n, self.gpu)
        t0 = time.perf_counter()
        nbytes = self.copier.copy(self.gpu, self.slots, layout, np.arange(n))
        dt = time.perf_counter() - t0
        bad = self.wrong_bytes(self.slots, np.arange(n))
        return dict(
            gib=round(nbytes / 2**30, 3),
            ms=round(1000 * dt, 2),
            wrong_bytes=bad,
            ok=bad == 0 and nbytes == n * self.gpu.block_bytes,
        )

    def case_held(self):
        mine = set(self.slots.tolist())
        served = refused = clash = 0
        for _ in range(2 * self.nslots // 50):
            kv, got, _ = request(self.mgr, 50, commit=True, close=True)
            if kv is None:
                refused += 1
                continue
            served += 1
            clash += len(mine & set(got))
        bad = self.wrong_bytes(self.slots, np.arange(self.n))
        return dict(
            requests_served=served,
            refused=refused,
            slots_given_to_others=clash,
            wrong_bytes=bad,
            keeper_active=self.keep.parked[self.kid].cache.is_active,
            ok=served > 0 and clash == 0 and bad == 0,
        )

    def case_inside(self):
        n = self.n
        self.reader, dst, _ = request(self.mgr, n)
        if self.reader is None:
            return dict(ok=False, why="no slots for the reading request")
        dst = np.asarray(dst, np.int64)
        order = np.random.default_rng(1).permutation(n)
        # block j of the keeper goes into slot dst[order[j]] of the request
        t0 = time.perf_counter()
        nbytes = self.copier.copy(self.gpu, dst[order], self.gpu, self.slots)
        dt = time.perf_counter() - t0
        bad = self.wrong_bytes(dst[order], np.arange(n))
        still = self.wrong_bytes(self.slots, np.arange(n))
        return dict(
            gib=round(nbytes / 2**30, 3),
            ms=round(1000 * dt, 2),
            wrong_bytes=bad,
            wrong_in_source=still,
            slots_shared=len(set(dst.tolist()) & set(self.slots.tolist())),
            ok=bad == 0 and still == 0 and nbytes == n * self.gpu.block_bytes,
        )

    def case_drop(self):
        keeper_slots = set(self.slots.tolist())
        self.keep.take_gone()
        self.keep.park_done(self.kid, True)
        before = pool_stat(self.mgr)[1]
        closed, keys, slots = self.let_go(self.kid)
        after = pool_stat(self.mgr)[1]
        gone = self.keep.take_gone()
        # a later request takes what is free, in steps: how many of the keeper's slots it is given
        later = self.mgr.create_kv_cache(SCOPE, None)
        reused, blocks = 0, 0
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            if later.resume(s.cuda_stream):
                while later.resize((blocks + 128) * TPB):
                    blocks += 128
                reused = len(keeper_slots & set(slots_of(later, blocks)))
        s.synchronize()
        later.close()
        return dict(
            closed=bool(closed),
            asked_keys=len(keys),
            asked_slots_are_the_keepers=set(int(x) for x in slots) == keeper_slots,
            reported_gone=len(gone),
            free_before=before,
            free_after=after,
            lent=self.keep.lent,
            parked_keepers=len(self.keep.parked),
            later_request_blocks=blocks,
            reused_slots=reused,
            ok=bool(closed)
            and len(keys) == self.n
            and set(int(x) for x in slots) == keeper_slots
            and not gone
            and after - before == self.n
            and self.keep.lent == 0
            and not self.keep.parked
            and reused > 0,
        )

    def case_refuse(self):
        total, avail = pool_stat(self.mgr)
        # this rank's own use grows until an order of n no longer fits above the high mark
        take = avail - (math.ceil(HIGH * total) + self.n) + 1
        filler, _, _ = request(self.mgr, take, extra=0) if take > 0 else (None, [], None)
        calls, refused = self.alloc_calls, self.keep.counts["park_refused"]
        before = pool_stat(self.mgr)[1]
        kid, _, _ = self.park(self.n)
        by_rule = (
            kid is None
            and self.alloc_calls == calls
            and self.keep.counts["park_refused"] == refused + 1
        )
        # an order of half the size fits
        fits, _, _ = self.park(self.n // 2)
        if fits is not None:
            self.keep.park_done(fits, False)
        # the page manager itself: more blocks than it can give, and nothing may stay behind
        mid = pool_stat(self.mgr)[1]
        too_many = new_kv_pool_keeper_cache(
            self.mgr, self.stream.cuda_stream, TPB, KEEPER_ID_BASE + 9000, mid + 1
        )
        none = new_kv_pool_keeper_cache(
            self.mgr, self.stream.cuda_stream, TPB, KEEPER_ID_BASE + 9001, 0
        )
        after = pool_stat(self.mgr)[1]
        if filler is not None:
            filler.close()
        return dict(
            filled_blocks=max(take, 0),
            free=before,
            high_mark_slots=math.ceil(HIGH * total),
            order=self.n,
            refused_by_the_rule=by_rule,
            half_the_order_fits=fits is not None,
            page_manager_gave=None if too_many is None else len(too_many[1]),
            free_after=after,
            ok=by_rule
            and fits is not None
            and too_many is None
            and none is None
            and after == before,
        )

    def case_failed(self):
        before = pool_stat(self.mgr)[1]
        kid, slots, _ = self.park(self.n)
        if kid is None:
            return dict(ok=False, why="the park was refused")
        held = pool_stat(self.mgr)[1]
        stays = self.keep.park_done(kid, False)
        after = pool_stat(self.mgr)[1]
        return dict(
            free_before=before,
            free_with_keeper=held,
            free_after=after,
            keeper_stays=bool(stays),
            ok=not stays and before - held == self.n and after == before and not self.keep.parked,
        )

    def case_timing(self):
        out = {}
        for n in (64, 512, 4096):
            total, avail = pool_stat(self.mgr)
            if avail - math.ceil(HIGH * total) < n:
                out[str(n)] = "does not fit"
                continue
            t0 = time.perf_counter()
            got = new_kv_pool_keeper_cache(
                self.mgr, self.stream.cuda_stream, TPB, KEEPER_ID_BASE + 9100 + n, n
            )
            t1 = time.perf_counter()
            if got is None:
                out[str(n)] = "refused"
                continue
            self.destroy(KEEPER_ID_BASE + 9100 + n, got[0])
            t2 = time.perf_counter()
            out[str(n)] = dict(
                make_ms=round(1000 * (t1 - t0), 3), close_ms=round(1000 * (t2 - t1), 3)
            )
        out["ok"] = any(isinstance(v, dict) for v in out.values())
        return out

    def close(self):
        for kv in (self.tree_keeper, self.own, self.flight, getattr(self, "reader", None)):
            if kv is not None:
                kv.close()
        self.keep.close_all()
        self.mgr.shutdown()


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    nslots = int(sys.argv[3]) if len(sys.argv) > 3 else 4500
    torch.cuda.init()
    probe = Probe(n, nslots)
    print(
        f"GPU {probe.dev}: {probe.nslots} slots of {sum(SIZES)} bytes, regions {probe.regions}, keeper of {n} blocks",
        flush=True,
    )
    out, failed = {}, 0
    for name in ("room", "alloc", "fill", "held", "inside", "drop", "refuse", "failed", "timing"):
        try:
            res = getattr(probe, "case_" + name)()
        except Exception as e:  # noqa: BLE001 - every case is reported
            res = dict(ok=False, error=repr(e), trace=traceback.format_exc()[-1500:])
        out[name] = res
        failed += int(not res.get("ok"))
        print("PASS" if res.get("ok") else "FAIL", name, json.dumps(res), flush=True)
    try:
        probe.close()
    except Exception as e:  # noqa: BLE001 - the results are complete
        print("closing failed:", repr(e), flush=True)
    print(
        f"{'PASS' if not failed else 'FAIL'} park_probe: {len(out) - failed} of {len(out)} cases passed",
        flush=True,
    )
    if out_path:
        with open(out_path, "w") as fh:
            json.dump(out, fh, indent=1)
    return failed


if __name__ == "__main__":
    sys.exit(main())
