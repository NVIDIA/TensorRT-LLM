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
"""KV round trip accounting soak on a real KVCacheManagerV2 (GPU): ``KV_ROUND_TRIP_SOAK_ROUNDS`` (default 10^4) trips.

One context core drives the native KV cache manager (C++ radix, ``ChainAwayHandle``, ``ReturnSlotReserve``)
through the production ``KvRoundTripKvAdapter``; one generation core parks and closes fake generation caches (no
pages: the generation bytes of a block are derived from its tokens). The in-process loopback serves the
returns; its copy writes the generation bytes into the destination slots with CUDA copies. The mix: normal
returns, early READYs, READYs before the release, generation cancels and errors (drops), unverified receives,
unsent and peer-off hand-offs, generation ranks lost until the away TTL, copies deferred past the generation
deadline (the generation side aborting a return in flight), failed copies, context-side transport errors on a
return in flight, resets of the context core while copies are in flight, duplicate keeps, shared
prefixes in the radix, oversized chains (release cap), and a small reserve with the bounded destination wait,
the FA-room rung and the worker budget. Three layouts run: full attention only; full attention interleaved
with sliding-window layers; and full attention with an SWA layer and a draft layer (its own window, larger
pages), as a context server with the drafter in the target's manager.

Every page a request commits holds bytes derived from its block's tokens. The return copy writes different
bytes (salted) for the request's own blocks, so a landed block that reads the salted bytes came back from the
generation side through the destination the land installed. At the release the radix must report the chain
away from its first released ordinal; right after the land it must report no away block and the same reuse
depth as before the release; for a sample of landed chains a fresh cache on the same tokens must read the
salted bytes from every returned full-attention page, the prefill bytes from every kept one, and the prefill
bytes from every windowed (SWA endpoint, draft) page it reuses from the chain's commit. At every checkpoint:
the reserve holds no more granted slots than the live records' blocks plus the slots of the destinations that
dropped records (orphans) still hold, nothing is quarantined, and every away handle is seen away by the radix.
At the drain: every KV round trip table is empty, the context and generation outcomes add up, the paths of the mix were
reached, no probe of any of the soak's prompts meets an away block, and after the
manager drops its reusable blocks the free pages of every pool group on every level equal the start value.
A separate test checks that a landed chain is installed most recently used.

Skips without a GPU or without the native KVCacheManagerV2 bindings. Timing (and a 10^4-round estimate) is
printed; run with ``-s`` to see it.
"""

import gc
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
kvcm = pytest.importorskip("tensorrt_llm.runtime.kv_cache_manager_v2")

from tensorrt_llm._torch.disaggregation.native.kv_round_trip import (  # noqa: E402
    core,
    records,
    runtime,
)
from tensorrt_llm._torch.disaggregation.native.kv_round_trip import (  # noqa: E402
    transport as round_trip_transport,
)
from tensorrt_llm._torch.disaggregation.native.kv_round_trip.config import (  # noqa: E402
    KvRoundTripConfig,
)

GenState = records.GenState
CtxState = records.CtxState

ROUNDS = int(os.environ.get("KV_ROUND_TRIP_SOAK_ROUNDS", "10000"))
FULL = ROUNDS >= 5000  # the mix asserts only hold at a full-size soak
TPB = 16
BUF = 8192  # bytes per K / V buffer of one full-attention layer and block
GPU_QUOTA = 96 << 20
HOST_QUOTA = 128 << 20
CONC = 16
MAX_BLOCKS = 24
CHECK_EVERY = 500
DT = 0.02
SAMPLE_BYTES_EVERY = 5  # every n-th landed chain is re-read bitwise
# Only the torch caching allocator: the manager's pools are CUDA VMM allocations and are accounted by the
# free-page check of every pool group instead.
TORCH_GROWTH_BOUND = 16 << 20
STATE_PLANNED, STATE_AWAY, STATE_LANDED = 0, 1, 2
SWA_WINDOW = 4 * TPB
DRAFT_WINDOW = 3 * TPB
ROLES = ("key", "value")
# (sliding window, K / V buffer bytes) per layer.
LAYOUTS = {
    "fa": [(None, BUF)] * 4,
    "swa": [(SWA_WINDOW, BUF), (None, BUF), (SWA_WINDOW, BUF), (None, BUF)],
    "swa_draft": [(None, BUF), (None, BUF), (SWA_WINDOW, BUF // 2), (DRAFT_WINDOW, 2 * BUF)],
}

KINDS = (
    ("normal", 44),
    ("early", 14),
    ("gen_cancel", 6),
    ("gen_error", 4),
    ("unverified", 3),
    ("ready_before_release", 6),
    ("not_sent", 3),
    ("peer_off", 2),
    ("gen_lost", 2),
    ("dup", 4),
)


def _state(handle):
    s = handle.state
    return int(getattr(s, "value", s))


def _valid(idx):
    bad = int(getattr(kvcm, "BAD_PAGE_INDEX", -1))
    return (idx >= 0) & (idx != bad)


def _make_config(layout, host_quota):
    tiers = [kvcm.GpuCacheTierConfig(quota=GPU_QUOTA)]
    if host_quota:
        tiers.append(kvcm.HostCacheTierConfig(quota=host_quota))
    return kvcm.KVCacheManagerConfig(
        tokens_per_block=TPB,
        cache_tiers=tiers,
        layers=[
            kvcm.AttentionLayerConfig(
                layer_id=layer,
                buffers=[kvcm.BufferConfig(role=r, size=size) for r in ROLES],
                sliding_window_size=window,
                num_sink_tokens=None,
            )
            for layer, (window, size) in enumerate(LAYOUTS[layout])
        ],
    )


class _Raw:
    """A device byte range as a CUDA array, so torch can view a pool of the manager."""

    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


class _ManagerShim:
    """The KVCacheManagerV2 (pyexecutor) surface ``KvRoundTripKvAdapter`` reads, over the native manager.

    The pyexecutor hooks that drive the adapter (``on_context_done``, ``gen_park``, the deficit in the
    admission room) are covered by ``test_kv_round_trip_runtime.py``; here the test calls the cores directly.
    """

    def __init__(self, impl, config):
        self.impl = impl
        self.tokens_per_block = int(impl.tokens_per_block)
        self._config = config
        self._kv_round_trip = None

    def _stats_life_cycle_metadata(self):
        pg = {
            int(v.layer_group_id): int(g.pool_group_index)
            for g in self.impl.pool_group_descs
            for v in g.slot_desc.variants
        }
        out = {}
        for lc, layer_ids in enumerate(self.impl.layer_grouping):
            if not layer_ids:
                continue
            layer = self._config.layers[int(layer_ids[0])]
            out[lc] = (pg[lc], layer.sliding_window_size, "attention")
        return out

    def _get_storage_statistics(self, level):
        return self.impl.get_storage_statistics(level)

    def available_pages_per_level(self):
        return [
            [int(s.available) for s in self.impl.get_storage_statistics(level)]
            for level in range(len(self.impl.cache_tier_list))
        ]

    def has_room_for_context_tokens(self, num_tokens):
        blocks = -(-int(num_tokens) // self.tokens_per_block) + 1
        return all(a >= blocks for a in self.available_pages_per_level()[0])


class _GenCache:
    """A generation request's cache: only whether it was closed (exactly once)."""

    def __init__(self, n_blocks):
        self.n_blocks = n_blocks
        self.closed = False

    def close(self):
        assert not self.closed, "a generation cache closed twice"
        self.closed = True


class _Req:
    def __init__(self, rid, kind, n_blocks, n_prompt, prefix, start, decode):
        self.rid = rid
        self.kind = kind
        self.n_blocks = n_blocks
        self.n_prompt = n_prompt
        self.prefix = prefix  # (prefix id, blocks) or None
        self.prefix_blocks = prefix[1] if prefix is not None else 0
        self.start = start
        self.end = start + decode
        self.release_at = start
        self.released = False
        self.freed = False
        self.gen_done = False
        self.tracked = False
        self.cache = None
        self.handle = None
        self.depth = 0  # reuse depth before the release
        self.away_ords = frozenset()  # ordinals the release moved
        self.tag = None  # the away tag of its record at the release
        self.copied = 0  # return copies that wrote this request's blocks
        self.win_idx = {}  # windowed life cycle -> page indices at the commit
        self.checked = False


class _Wire:
    def __init__(self):
        self.ctx = {}
        self.gen = {}

    def gen_to_ctx(self, peer, msg_type, payload):
        c = self.ctx.get(peer.instance_rank)
        if c is not None:
            c.on_message(msg_type, payload)

    def ctx_to_gen(self, endpoint, msg_type, payload):
        g = self.gen.get(endpoint)
        if g is not None:
            g.on_message(msg_type, payload)


class _Soak:
    def __init__(
        self, layout, seed, host_quota=HOST_QUOTA, p_late=0.02, p_ctx_error=0.005, reset_every=1999
    ):
        self.layout = layout
        self.rng = np.random.default_rng(seed)
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.kv_config = _make_config(layout, host_quota)
        self.manager = kvcm.KVCacheManager(self.kv_config)
        self.shim = _ManagerShim(self.manager, self.kv_config)
        self.cfg = KvRoundTripConfig(
            return_path="loopback",
            log_s=0,
            reserve_mb=1,
            dest_wait_ms=100,
            fa_room_rung=True,
            worker_alloc=True,
            worker_alloc_mb=1,
            away_ttl_s=2,
            gen_deadline_ms=1000,
            copy_bound_s=4.0,
            reuse_margin_s=6.0,
        )
        self.adapter = runtime.KvRoundTripKvAdapter(
            self.shim, self.cfg, cache_level=lambda level: level
        )
        # The adapter's first call creates the return reserve, which takes ``shared_from_this()`` of the
        # manager; the binding of ``create_return_slot_reserve`` takes a plain reference, so a fresh manager
        # with no live cache has no shared owner yet (``bad_weak_ptr``). The pyexecutor activates it from a
        # context request's hook while that request's cache is alive; an empty cache stands in for it here.
        holder = self.manager.create_kv_cache()
        try:
            assert self.adapter.activate(), "no movable full-attention life cycle"
        finally:
            holder.close()
        self.fa_lc = int(self.adapter.fa_life_cycle)
        self.lcs = [lc for lc, ids in enumerate(self.manager.layer_grouping) if ids]
        self.win_lcs = [lc for lc in self.lcs if lc != self.fa_lc]
        assert len(self.win_lcs) == {"fa": 0, "swa": 1, "swa_draft": 2}[layout], self.lcs
        self.descs = {lc: [] for lc in self.lcs}
        for d in self.manager.get_aggregated_pages(list(self.manager.all_buffer_ids)):
            self.descs[int(d.layer_group_id)].append(d)
        self.clock = SimpleNamespace(t=1000.0)
        self.lb = round_trip_transport.LoopbackTransport(
            copy_fn=self._copy, defer_copies=True, fail_copy_every=97
        )
        self.wire = _Wire()
        self.keep = {}
        self.ctx = core.KvRoundTripCtxCore(
            self.cfg,
            self.adapter,
            self.lb.view(0),
            self.wire,
            instance_name="ctx",
            instance_rank=0,
            clock=lambda: self.clock.t,
            sleep=self._sleep,
            dup_keep=self._dup_keep,
            log=lambda m: None,
        )
        self.lb.register_ctx(0, self.ctx)
        self.wire.ctx[0] = self.ctx
        self.gen = core.KvRoundTripGenCore(
            self.cfg,
            self.lb,
            self.wire,
            instance_name="gen",
            instance_rank=0,
            reply_endpoint="gen-ep-0",
            tokens_per_block=TPB,
            close=lambda kvc: kvc.close(),
            clock=lambda: self.clock.t,
            sleep=self._sleep,
            log=lambda m: None,
        )
        self.lb.register_gen(0, self.gen)
        self.wire.gen["gen-ep-0"] = self.gen
        self.stream = torch.cuda.current_stream(self.dev)
        self.p_late = p_late
        self.p_ctx_error = p_ctx_error
        self.reset_every = reset_every
        self.sample_every = SAMPLE_BYTES_EVERY
        self.step_no = 0
        self.due = {}
        self.active = {}
        self.started = 0
        self.rid = 0
        self.kinds = {}
        self.lost = 0
        self.prompts = []  # (rid, n_prompt, prefix) of every request, for the final away probes
        self.errors = []
        self.landed_checked = 0
        self.bytes_checked = 0  # landed chains whose bytes were compared
        self.salted_blocks = 0  # returned blocks read back with the generation side's bytes
        self.kept_blocks = 0  # full-attention blocks that stayed and read the prefill bytes
        self.window_pages = 0  # windowed pages read back unchanged from the chain's commit
        self.depth_short = 0
        self.away_seen = 0  # releases the radix reported away
        self.ctx_errors = 0
        self.resets = 0

    # ---- prompts and bytes ----
    def tokens(self, rid, n_prompt, prefix):
        out = []
        if prefix is not None:
            pid, pb = prefix
            out += [10**9 + pid * 10**5 + i for i in range(pb * TPB)]
        out += [2 * 10**8 + rid * 1000 + i for i in range(n_prompt - len(out))]
        return out

    def _ids(self, toks):
        return [kvcm.TokenId(t) for t in toks]

    def _rows(self, lc, di, firsts, salt=0):
        """The bytes of desc ``di`` of life cycle ``lc`` for blocks starting with tokens ``firsts``.

        ``salt`` 0: the prefill bytes; 1: the bytes the generation side returns.
        """
        size = int(self.descs[lc][di].size)
        out = np.empty((len(firsts), size), dtype=np.uint8)
        for i, t in enumerate(firsts):
            out[i] = np.random.default_rng([int(t), lc, di, salt]).integers(
                0, 256, size, dtype=np.uint8
            )
        return torch.from_numpy(out).to(self.dev)

    def _view(self, desc, hi):
        raw = torch.as_tensor(
            _Raw(desc.base, int(desc.stride) * hi + int(desc.size)), device=self.dev
        )
        return torch.as_strided(raw, (hi + 1, int(desc.size)), (int(desc.stride), 1))

    def _pages(self, kvc, lc):
        return np.fromiter(kvc.get_aggregated_page_indices(lc, valid_only=False), dtype=np.int64)

    def _write(self, lc, idx, firsts, salt=0):
        pages = torch.as_tensor(idx, device=self.dev)
        for di, d in enumerate(self.descs[lc]):
            self._view(d, int(idx.max()))[pages] = self._rows(lc, di, firsts, salt)

    def _read_equal(self, lc, idx, firsts, salt):
        pages = torch.as_tensor(idx, device=self.dev)
        for di, d in enumerate(self.descs[lc]):
            got = self._view(d, int(idx.max()))[pages]
            if not torch.equal(got, self._rows(lc, di, firsts, salt)):
                return False
        return True

    def _write_chain(self, kvc, toks, reused_blocks, req):
        """Prefill bytes into the chain's new full-attention pages and every windowed page."""
        for lc in self.lcs:
            idx = self._pages(kvc, lc)
            ok = _valid(idx)
            ords = [
                o
                for o in range(idx.size)
                if ok[o] and o * TPB < len(toks) and (lc != self.fa_lc or o >= reused_blocks)
            ]
            if lc != self.fa_lc:
                req.win_idx[lc] = idx.copy()
            if ords:
                self._write(lc, idx[ords], [toks[o * TPB] for o in ords])
        self.stream.synchronize()

    def _check_bytes(self, req, toks):
        """A fresh cache on ``toks`` reads the returned, kept and windowed bytes of the landed chain."""
        kvc = self.manager.create_kv_cache(kvcm.ReuseScope(), self._ids(toks))
        compared = 0
        try:
            assert kvc.resume(self.stream.cuda_stream)
            reused = int(kvc.num_committed_tokens) // TPB
            idx = self._pages(kvc, self.fa_lc)[:reused]
            ok = _valid(idx)
            for salt in (0, 1):
                # Returned blocks of the request's own tokens read the salted bytes; kept blocks and the shared
                # prefix (returned unsalted) read the prefill bytes.
                ords = [
                    o
                    for o in range(idx.size)
                    if ok[o] and int(o in req.away_ords and o >= req.prefix_blocks) == salt
                ]
                if not ords:
                    continue
                firsts = [toks[o * TPB] for o in ords]
                assert self._read_equal(self.fa_lc, idx[ords], firsts, salt), (
                    self.layout,
                    req.rid,
                    "returned" if salt else "kept",
                    ords,
                    sorted(req.away_ords),
                )
                compared += len(ords)
                if salt:
                    self.salted_blocks += len(ords)
                else:
                    self.kept_blocks += len(ords)
            for lc in self.win_lcs:
                was = req.win_idx[lc]
                now = self._pages(kvc, lc)[: min(reused, was.size)]
                # The windowed pages this cache reuses from the chain's commit (same slot) hold the prefill bytes.
                ords = [
                    o for o in range(now.size) if _valid(now[o : o + 1])[0] and now[o] == was[o]
                ]
                if not ords:
                    continue
                firsts = [toks[o * TPB] for o in ords]
                assert self._read_equal(lc, now[ords], firsts, 0), (self.layout, req.rid, lc, ords)
                self.window_pages += len(ords)
                compared += len(ords)
        finally:
            kvc.close()
        if compared:
            self.bytes_checked += 1
        return compared

    # ---- the return copy (loopback) ----
    def _copy(self, rid, ctx_rank, gen_rank, view, dest):
        req = self.active.get(rid)
        if req is None or req.cache is None:
            self.errors.append(f"a return copy for rid {rid} that has no live request")
            return
        toks = self.tokens(rid, req.n_prompt, req.prefix)
        dest.wait_in_stream(self.stream.cuda_stream)
        ords = list(dest.ordinals)
        idx = np.asarray(list(dest.base_page_indices), dtype=np.int64)
        for salt in (0, 1):
            pick = [k for k, o in enumerate(ords) if int(o >= req.prefix_blocks) == salt]
            if pick:
                # Shared prefix blocks come back with the prefill bytes (a sibling commit may refill them).
                self._write(self.fa_lc, idx[pick], [toks[ords[k] * TPB] for k in pick], salt)
        req.copied += 1
        # The loopback's copy is synchronous: the land (no copy stream) installs the slots after it.
        self.stream.synchronize()

    # ---- keep callbacks ----
    def _dup_keep(self, rec):
        k = self.keep.get(rec.rid)
        return rec.n_prompt_blocks if k and k[0] == "dup" else 0

    # ---- request life ----
    def _commit(self, toks, req):
        kvc = self.manager.create_kv_cache(kvcm.ReuseScope(), self._ids(toks))
        if not kvc.resume(self.stream.cuda_stream):
            kvc.close()
            return None
        reused = int(kvc.num_committed_tokens) // TPB
        if not kvc.resize(len(toks)):
            kvc.close()
            return None
        rest = toks[kvc.num_committed_tokens :]
        if rest:
            kvc.commit(self._ids(rest))
        kvc.stop_committing()
        self._write_chain(kvc, toks, reused, req)
        return kvc

    def begin(self, kind, n_blocks, n_prompt, prefix, decode):
        """Prefill, plan and hand off one request; False when the manager has no room for it now."""
        rid = self.rid + 1
        req = _Req(rid, kind, n_blocks, n_prompt, prefix, self.step_no, decode)
        toks = self.tokens(rid, n_prompt, prefix)
        kvc = self._commit(toks, req)
        if kvc is None:
            return None
        self.rid = rid
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        if kind == "dup":
            self.keep[rid] = ("dup", 0)
        rec = self.ctx.ctx_plan(
            rid,
            kvc,
            n_prompt,
            gen_instance="gen",
            dup_keys=(1, 2, 3) if kind == "dup" else None,
        )
        assert rec is not None
        req.handle = rec.handle
        kvc.close()
        torch.cuda.synchronize(self.dev)
        req.depth = int(self.manager.probe_reuse(kvcm.ReuseScope(), self._ids(toks)))
        table = np.arange(n_blocks, dtype=np.int64) + rid * 1000
        if kind != "not_sent":
            peer = records.GenPeer(
                instance_name="gen",
                instance_rank=0,
                endpoint="gen-ep-0",
                fa_table=table,
                fa_digest=records.table_digest(table),
                round_trip_return=None if kind == "peer_off" else "loopback",
            )
            self.ctx.ctx_snapshot(rid, {0: peer})
        req.cache = _GenCache(n_blocks)
        if kind not in ("not_sent", "peer_off"):
            self.gen.gen_track(
                rid,
                [records.CtxPeer(instance_name="ctx", instance_rank=0, endpoint="ctx-ep-0")],
                n_prompt,
                table,
            )
            self.gen.gen_mark_verified(rid, kind != "unverified")
            req.tracked = True
        self.active[rid] = req
        self.prompts.append((rid, n_prompt, prefix))
        self.started += 1
        return req

    def _start(self):
        rng = self.rng
        names, weights = zip(*KINDS)
        kind = str(rng.choice(names, p=np.asarray(weights) / sum(weights)))
        n_blocks = int(rng.integers(2, MAX_BLOCKS + 1))
        n_prompt = n_blocks * TPB - int(rng.integers(0, TPB))
        prefix = None
        if rng.random() < 0.4:
            pid = int(rng.integers(1, 9))
            if pid % 3 + 1 < n_blocks:
                prefix = (pid, pid % 3 + 1)
        decode = int(rng.integers(1, 30))
        req = self.begin(kind, n_blocks, n_prompt, prefix, decode)
        if req is None:
            return False
        if kind == "ready_before_release":
            req.release_at = self.step_no + 2
            req.end = self.step_no + 1
        elif rng.random() < 0.15:
            req.release_at = self.step_no + int(rng.integers(1, 3))
            req.end = max(req.end, req.release_at + 1)
        return True

    def release(self, req):
        req.released = True
        self.ctx.ctx_release(req.rid)
        rec = self.ctx.ledger.get(req.rid)
        if rec is None or rec.b0 < 0 or rec.state is not CtxState.AWAY:
            return
        req.away_ords = frozenset(int(o) for o in rec.away_ordinals)
        req.tag = int(rec.tag)
        toks = self.tokens(req.rid, req.n_prompt, req.prefix)
        real, virtual, first_away, tag = (
            int(x) for x in self.manager.probe_away(kvcm.ReuseScope(), self._ids(toks))
        )
        diag = (self.layout, req.rid, real, virtual, first_away, tag, rec.b0, rec.tag, req.prefix)
        # The radix sees the chain away from the first ordinal the release moved. A block of a shared prefix
        # that an earlier sibling released is refilled by this request's own commit, which clears its mark, so
        # no other chain's tag may appear on the path.
        assert tag == req.tag, ("probe_away names another chain's block as away", *diag)
        assert first_away == int(rec.b0) and real <= rec.b0 * TPB, diag
        self.away_seen += 1

    def _advance(self, req):
        now = self.step_no
        if not req.released and now >= req.release_at:
            self.release(req)
        if req.freed or now < req.end - (1 if req.kind == "early" else 0):
            return
        if not req.tracked:
            req.freed = True
            req.cache.close()
            req.gen_done = True
            return
        if req.kind == "early" and now == req.end - 1:
            self.gen.gen_early_ready(req.rid)
            return
        if req.kind == "gen_lost":
            self.gen.ledger.remove(req.rid)
            req.cache.close()
            req.freed = req.gen_done = True
            self.lost += 1
            return
        reason = {"gen_cancel": "cancelled", "gen_error": "error"}.get(req.kind, "finished")
        req.freed = True
        assert self.gen.gen_free(req.rid, req.cache, reason) is True

    def _check_landed(self, req):
        """Right after its land: the chain is reusable as deep as before its release, with no away block."""
        toks = self.tokens(req.rid, req.n_prompt, req.prefix)
        ids = self._ids(toks)
        real, virtual, first_away, tag = (
            int(x) for x in self.manager.probe_away(kvcm.ReuseScope(), ids)
        )
        diag = (self.layout, req.rid, real, virtual, first_away, tag, req.tag, req.prefix)
        assert first_away == -1 and real == virtual, diag
        assert req.copied > 0, (self.layout, req.rid, "landed without a return copy")
        depth = int(self.manager.probe_reuse(kvcm.ReuseScope(), ids))
        if depth < req.depth:
            # Evicted by the reserve refill between the land and this probe (counted, bounded at the drain).
            self.depth_short += 1
        self.landed_checked += 1
        if self.sample_every and self.landed_checked % self.sample_every == 0:
            self._check_bytes(req, toks)

    def _reap(self, req):
        if req.tracked and not req.gen_done and req.freed:
            # Closed: the generation core let go of it.
            req.gen_done = req.cache.closed or self.gen.ledger.get(req.rid) is None
        if self.ctx.ledger.get(req.rid) is not None:
            return
        if not req.checked:
            req.checked = True
            assert _state(req.handle) not in (STATE_PLANNED, STATE_AWAY), (
                req.rid,
                _state(req.handle),
            )
            if _state(req.handle) == STATE_LANDED:
                self._check_landed(req)
        if req.gen_done and req.released:
            self.keep.pop(req.rid, None)
            del self.active[req.rid]

    def _pending_rids(self):
        with self.lb._lock:
            return sorted({rid for _, _, rid in self.lb._pending_copies})

    def _finish_due_copies(self):
        lb = self.lb
        late = int(self.cfg.gen_deadline_ms / 1e3 / DT) + 5
        with lb._lock:
            for x in lb._pending_copies:
                if x not in self.due:
                    self.due[x] = self.step_no + (
                        late if self.rng.random() < self.p_late else int(self.rng.integers(0, 3))
                    )
            go = [x for x in lb._pending_copies if self.due[x] <= self.step_no]
            lb._pending_copies = [x for x in lb._pending_copies if self.due[x] > self.step_no]
        for x in go:
            self.due.pop(x, None)
            lb._finish_copy(*x)

    def step(self, start=True):
        self.step_no += 1
        self.clock.t += DT
        if start:
            while len(self.active) < CONC and self.started < ROUNDS:
                if not self._start():
                    break
        for req in list(self.active.values()):
            self._advance(req)
        self.lb.pump()
        if start and self.p_ctx_error:
            # A context-side transport error on a request whose return copy is in flight.
            for rid in self._pending_rids():
                if self.rng.random() < self.p_ctx_error:
                    self.ctx.ctx_transport_error(rid, "soak_ctx_error")
                    self.ctx_errors += 1
        self._finish_due_copies()
        self.lb.pump()
        if start and self.reset_every and self.step_no % self.reset_every == 0:
            if self._pending_rids():
                # The executor clears its reuse state while copies are in flight.
                self.resets += 1
                self.ctx.reset()
        self.ctx.ctx_step()
        self.lb.pump()
        self.gen.gen_step()
        torch.cuda.synchronize(self.dev)
        for req in list(self.active.values()):
            self._reap(req)

    def check(self):
        """Checkpoint: the reserve, quarantine, every away handle seen away by the radix, no stray copy."""
        assert not self.errors, self.errors[:5]
        st = self.adapter.reserve.stats()
        live = [self.ctx.ledger.get(rid) for rid in self.active]
        live_blocks = sum(r.n_prompt_blocks for r in live if r is not None)
        # A reset drops every record; a destination its transport still copies into stays granted with the orphan.
        orphan_slots = sum(
            int(o.dest.num_slots) for o in self.ctx._orphans.values() if o.dest is not None
        )
        assert st["granted"] <= live_blocks + orphan_slots, (
            st,
            live_blocks,
            orphan_slots,
            len(self.ctx._orphans),
            self.resets,
        )
        assert st["quarantined"] == 0, st
        for rec in live:
            if rec is None or _state(rec.handle) != STATE_AWAY:
                continue
            req = self.active[rec.rid]
            ids = self._ids(self.tokens(req.rid, req.n_prompt, req.prefix))
            real, _, first_away, _ = self.manager.probe_away(kvcm.ReuseScope(), ids)
            # Away, unless a kept block in front of the away range was evicted meanwhile (the walk ends there).
            assert int(first_away) >= 0 or real < rec.b0 * TPB, (
                self.layout,
                rec.rid,
                rec.state,
                real,
                rec.b0,
            )

    def quiet(self):
        lb = self.lb
        c = self.ctx
        return not (
            self.active
            or len(c.ledger)
            or c._orphans
            or lb._returns
            or lb._waiting
            or lb._pending_copies
            or lb._work
            or lb._busy
            or len(self.gen.ledger)
        )

    def drain(self):
        for _ in range(20000):
            if self.quiet():
                break
            self.step(start=False)
        else:
            pytest.fail(f"no drain: {len(self.active)} active, {len(self.ctx.ledger)} records")
        for _ in range(3):
            self.step(start=False)

    def _sleep(self, secs):
        """The cores' sleep advances the fake clock, so an exit wait for unfinished copies ends on its timer."""
        self.clock.t += secs

    def free_pages(self):
        return [
            [int(s.free) for s in self.manager.get_storage_statistics(level)]
            for level in range(len(self.manager.cache_tier_list))
        ]

    def close(self):
        self.ctx.shutdown()
        self.gen.shutdown()
        self.adapter.release()
        self.manager.shutdown()


def _reached(stats, *keys):
    missing = [k for k in keys if not stats[k]]
    assert not missing, f"never reached: {missing}"


@pytest.mark.parametrize("layout", ["fa", "swa", "swa_draft"])
def test_kv_round_trip_soak_real_kvcm(layout):
    gc.collect()
    torch.cuda.synchronize()
    torch0 = torch.cuda.memory_allocated()
    soak = _Soak(layout, seed=4400 + list(LAYOUTS).index(layout))
    m = soak.manager
    try:
        # Start values: the reserve filled to its target, nothing committed.
        soak.step(start=False)
        free0 = soak.free_pages()
        deficit0 = soak.ctx.reserve_deficit_slots()
        t0 = time.perf_counter()
        t_last, n_last = t0, 0
        while soak.started < ROUNDS:
            soak.step()
            if soak.step_no % CHECK_EVERY == 0:
                soak.check()
                now = time.perf_counter()
                rate = (soak.started - n_last) / max(now - t_last, 1e-9)
                print(
                    f"[kv-round-trip-soak-gpu] {layout}: {soak.started} rounds {now - t0:.1f}s "
                    f"({rate:.0f}/s, 10^4 in ~{1e4 / max(rate, 1e-9) / 60:.1f} min)",
                    flush=True,
                )
                t_last, n_last = now, soak.started
        soak.drain()
        soak.check()
        secs = time.perf_counter() - t0
        c, s, g = soak.ctx, soak.ctx.stats, soak.gen.stats
        print(
            f"\n[kv-round-trip-soak-gpu] {layout}: rounds={soak.started} steps={soak.step_no} secs={secs:.1f} "
            f"kinds={soak.kinds} lost={soak.lost} landed_checked={soak.landed_checked} "
            f"bytes_checked={soak.bytes_checked} salted_blocks={soak.salted_blocks} "
            f"kept_blocks={soak.kept_blocks} window_pages={soak.window_pages} "
            f"away_seen={soak.away_seen} "
            f"depth_short={soak.depth_short} ctx_errors={soak.ctx_errors} "
            f"resets={soak.resets}\n[kv-round-trip-soak-gpu] {layout}: "
            + " ".join(f"{k}={v}" for k, v in sorted(s.items()) if v and not k.endswith("_x1000"))
        )
        # Tables and budgets.
        assert len(c.ledger) == 0 and not c._orphans
        assert not c._done and not c._failed and not c._wait_dest and not c._holds
        assert c._worker_used == 0 and not c._worker_dests
        assert c.reserve_deficit_slots() == deficit0
        rs = soak.adapter.reserve.stats()
        assert rs["granted"] == 0 and rs["owned"] == rs["target"], rs
        # Outcomes.
        cancelled = sum(v for k, v in s.items() if k.startswith("cancelled_"))
        outcomes = (
            s["returns_landed"]
            + s["returns_partial"]
            + s["dropped_orphan"]
            + s["returns_dropped"]
            + cancelled
            + s["released_none"]
        )
        assert s["plans"] == soak.started == outcomes, (s["plans"], soak.started, outcomes)
        tracked = soak.started - soak.kinds.get("not_sent", 0) - soak.kinds.get("peer_off", 0)
        assert g["tracked"] == tracked and len(soak.gen.ledger) == 0
        assert g["closed"] + soak.lost == tracked
        # The error counters that must stay 0, and nothing left behind after the drain.
        assert g["unexpected_quarantine"] == 0 and soak.lb.ack_while_pending == 0
        assert s["orphans_at_exit"] == 0 and s["reports_after_timer"] == 0, dict(s)
        assert " records=0 " in c.summary_line("drained")
        # The bytes: returned blocks came back from the generation side, kept and windowed ones stayed.
        assert s["returns_landed"] > 0 and soak.bytes_checked > 0 and soak.salted_blocks > 0
        assert soak.away_seen > 0
        if soak.win_lcs:
            assert soak.window_pages > 0
        assert soak.depth_short <= max(5, soak.landed_checked // 100), soak.depth_short
        if FULL:
            # The paths of the mix.
            _reached(
                s,
                "returns_dropped",
                "dropped_ttl",
                "dropped_gen_dropped",
                "dropped_aborted",
                "dropped_copy_failed",
                "cancelled_ready_before_release",
                "cancelled_dup_waiting",
            )
            cap = c.release_cap_slots()
            if cap is not None and cap < MAX_BLOCKS:
                _reached(s, "cancelled_too_big")
            assert s["dest_wait_started"] + s["fallback_gpu"] + s["worker_allocs"] > 0, (
                "no return went below the reserve"
            )
            assert soak.ctx_errors > 0 and soak.resets > 0
            _reached(s, "transport_errors", "dropped_reset")
            assert g["aborts"] > 0
        # No away block anywhere on the soak's prompts.
        for rid, n_prompt, prefix in soak.prompts:
            ids = soak._ids(soak.tokens(rid, n_prompt, prefix))
            real, virtual, first_away, _ = m.probe_away(kvcm.ReuseScope(), ids)
            assert first_away == -1 and real == virtual, (rid, real, virtual, first_away)
        try:
            from tensorrt_llm.runtime.kv_cache_manager_v2 import _introspection as intro

            droppable = intro.all_tree_pages_droppable(m)
        except (ImportError, AttributeError, RuntimeError):
            droppable = None  # no native introspection in this build
        assert droppable in (None, True)
        # Pages: with every reusable block dropped, every pool group is back at its start.
        m.clear_reusable_blocks()
        soak.ctx.ctx_step()
        assert soak.free_pages() == free0, (soak.free_pages(), free0)
        poison_reason = getattr(kvcm, "poison_reason", None)
        if poison_reason is not None:
            assert poison_reason() is None
        # The graceful exit of the drained soak: GEN drain, then CTX shutdown; nothing is waited for or left.
        soak.gen.drain()
        assert g["drain_aborts"] == 0 and g["drain_inflight"] == 0
        soak.ctx.shutdown()
        assert s["orphans_at_exit"] == 0 and s["exit_wait_ms"] == 0
        assert " records=0 " in soak.ctx.summary_line("final")
    finally:
        soak.close()
    del soak
    gc.collect()
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - torch0 <= TORCH_GROWTH_BOUND


@pytest.mark.parametrize("layout", ["fa", "swa_draft"])
def test_kv_round_trip_landed_chain_is_most_recently_used(layout):
    """A chain committed before an idle one, then landed, outlives the idle one under eviction pressure.

    The land installs the returned pages at the most-recently-used end (and refreshes the chain's windowed
    pages there): an install at the least-recently-used end would evict the landed chain first.
    """
    soak = _Soak(layout, seed=4410, host_quota=0, p_late=0.0, p_ctx_error=0.0, reset_every=0)
    soak.sample_every = 0  # a fresh cache on the landed chain would itself refresh it
    m = soak.manager
    try:
        soak.step(start=False)
        n_blocks = 8
        n_prompt = n_blocks * TPB
        b = soak.begin("normal", n_blocks, n_prompt, None, decode=1)
        assert b is not None
        soak.release(b)
        assert b.away_ords, "nothing released"
        # The idle chain: committed after B's commit and release, before B's land.
        a_toks = [3 * 10**8 + i for i in range(n_prompt)]
        a_req = _Req(-1, "idle", n_blocks, n_prompt, None, 0, 0)
        kvc = soak._commit(a_toks, a_req)
        assert kvc is not None
        kvc.close()
        torch.cuda.synchronize()
        a_full = int(m.probe_reuse(kvcm.ReuseScope(), soak._ids(a_toks)))
        assert a_full > 0
        b.release_at = soak.step_no
        b.end = soak.step_no
        for _ in range(200):
            soak.step(start=False)
            if b.rid not in soak.active:
                break
        assert b.checked and _state(b.handle) == STATE_LANDED, _state(b.handle)
        b_toks = soak.tokens(b.rid, n_prompt, None)
        b_full = int(m.probe_reuse(kvcm.ReuseScope(), soak._ids(b_toks)))
        assert b_full == b.depth > 0
        # Pressure: new chains, closed one after another, until the idle chain loses a block.
        for i in range(10000):
            f_toks = [4 * 10**8 + i * 1000 + t for t in range(n_prompt)]
            kvc = soak._commit(f_toks, _Req(-2 - i, "filler", n_blocks, n_prompt, None, 0, 0))
            assert kvc is not None, "no room for a filler chain"
            kvc.close()
            torch.cuda.synchronize()
            a_now = int(m.probe_reuse(kvcm.ReuseScope(), soak._ids(a_toks)))
            b_now = int(m.probe_reuse(kvcm.ReuseScope(), soak._ids(b_toks)))
            if a_now < a_full or b_now < b_full:
                assert b_now == b_full, (
                    f"{layout}: the landed chain lost blocks ({b_now} < {b_full}) before the older idle "
                    f"chain ({a_now} of {a_full}) after {i + 1} fillers"
                )
                break
        else:
            pytest.fail("no eviction after 10000 filler chains")
    finally:
        soak.close()
