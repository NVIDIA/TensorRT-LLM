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
"""Windowed pages of a chain across a KV round trip on a real KVCacheManagerV2 (GPU).

The manager holds three attention layers: a full-attention (FA) layer, a sliding-window (SWA) layer, and a
second windowed layer with its own window and larger (BF16-sized) pages standing in for the drafter's
layers, so each is its own life cycle and the FA one is the only movable one. A prefill writes known bytes
into every page of a chain and commits it; the real ``KvRoundTripCtxCore`` and ``KvRoundTripGenCore`` then hand it off
over the in-process ``LoopbackTransport``, whose copy writes the generation side's FA bytes into the destination
slots, and the context core lands them in the real ``ChainAwayHandle``.

Checked after a return, a return that a waiting next turn was held for, and every cancel path: the SWA and
draft pages of the chain keep their slot ids and their bytes, the FA pages come back bitwise under the same
keys, a new request's lookup reuses the prefix with the same window pages, and the accounting of every pool
group holds: the windowed pool groups' free and evictable counts do not move, and the FA pool group's ``free +
evictable`` plus the return reserve's ``owned + quarantined`` slots is conserved with nothing left granted.

While the FA pages are away (or only partly landed) the chain is not reusable, and
``_introspection.reuse_match_pages`` returns the pruned reusable match (empty), not the raw radix path. So
in those states the windows are checked by reading the bytes at the slot ids recorded before the hand-off
and by the pool group counts, and the slot ids are compared only once the chain is reusable again.

Scope: the raw ``kvcm.KVCacheManager`` with a stub of the ``KvRoundTripKvAdapter`` surface, one context rank and one
generation rank (a page-for-page TEP4 <-> TEP4 layout). Not covered here: the PyExecutor manager and its
SWA endpoint / drafter-window reuse guards, the PP4 CTX <-> TEP4 GEN fragment layout, and eviction order.
Skips without a GPU or the compiled bindings.
"""

import gc
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
kvcm = pytest.importorskip("tensorrt_llm.runtime.kv_cache_manager_v2")
cudart = pytest.importorskip("cuda.bindings.runtime")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from tensorrt_llm.runtime.kv_cache_manager_v2 import _introspection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

_KVCM_TESTS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "kv_cache_manager_v2_tests"
)
sys.path.insert(0, os.path.abspath(_KVCM_TESTS))
from cuda_test_utils import TemporaryCudaStream, init_cuda_once  # noqa: E402

CtxState = F.records.CtxState
GenState = F.records.GenState

TPB = 4
N_BLOCKS = 8
N_TOKENS = TPB * N_BLOCKS
FA_LAYER, SWA_LAYER, DRAFT_LAYER = 0, 1, 2
WINDOWED_LAYERS = (SWA_LAYER, DRAFT_LAYER)
SWA_WINDOW = 2 * TPB
DRAFT_WINDOW = 3 * TPB
# Bytes of one layer's K (and V) buffer per block. Distinct slot sizes keep the three life cycles in
# distinct pool groups, so the accounting of each pool group is read apart.
BUF = {FA_LAYER: 8192, SWA_LAYER: 4096, DRAFT_LAYER: 16384}
WINDOW = {FA_LAYER: None, SWA_LAYER: SWA_WINDOW, DRAFT_LAYER: DRAFT_WINDOW}
ROLES = ("key", "value")
GPU = int(kvcm.GPU_LEVEL)
BASE_PAGE = 100  # generation page of block 0 in the generation table


def _config():
    return kvcm.KVCacheManagerConfig(
        tokens_per_block=TPB,
        cache_tiers=[kvcm.GpuCacheTierConfig(quota=32 << 20)],
        layers=[
            kvcm.AttentionLayerConfig(
                layer_id=layer,
                buffers=[kvcm.BufferConfig(role=r, size=BUF[layer]) for r in ROLES],
                sliding_window_size=WINDOW[layer],
                num_sink_tokens=None,
            )
            for layer in (FA_LAYER, SWA_LAYER, DRAFT_LAYER)
        ],
    )


def _create_reserve(manager, target):
    """``create_return_slot_reserve`` while a ``KvCache`` holds a shared owner of the manager.

    The reserve takes ``shared_from_this()`` of the manager, and the binding of ``create_return_slot_reserve``
    takes a plain reference, so on a fresh manager nothing owns it through a ``shared_ptr`` yet and the call
    raises ``bad_weak_ptr``. The pyexecutor creates it from a context request's hook, while that request's
    cache is alive; an empty cache stands in for it here. The reserve then keeps its own shared owner.
    """
    holder = manager.create_kv_cache()
    try:
        return manager.create_return_slot_reserve(target)
    finally:
        holder.close()


def _tokens(base=1000, n=N_TOKENS):
    return [kvcm.TokenId(base + i) for i in range(n)]


def _addr(manager, layer, role, page_index):
    pool = manager.get_mem_pool_base_address(layer, role)
    stride = manager.get_page_stride(layer, role)
    scale = manager.get_page_index_scale(layer, role)
    return int(pool + stride * int(page_index) * scale)


def _check(err):
    assert int(err[0] if isinstance(err, tuple) else err) == int(cudart.cudaError_t.cudaSuccess)


def _read(addr, n):
    out = np.empty(n, np.uint8)
    _check(
        cudart.cudaMemcpy(out.ctypes.data, addr, n, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
    )
    return out


def _write(addr, data):
    data = np.ascontiguousarray(data, dtype=np.uint8)
    _check(
        cudart.cudaMemcpy(
            addr, data.ctypes.data, data.size, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        )
    )


def _prefill_bytes(layer, role, ordinal, seed=0):
    rng = np.random.default_rng([seed, layer, ROLES.index(role), ordinal])
    return rng.integers(0, 256, BUF[layer], dtype=np.uint8)


def _match(manager, tokens, lc):
    """``(reusable tokens, slot id per block)`` of the pruned reusable match for life cycle ``lc``.

    Not the raw radix path: a chain whose FA pages are away matches nothing (``(0, [])``). A slot id is
    None for a matched block with no page in ``lc`` (a windowed page outside the window).
    """
    n, pages = _introspection.reuse_match_pages(manager, kvcm.ReuseScope(), tokens, lc)
    return int(n), [None if p is None else int(p[0]) for p in pages]


def _pool_group(manager, lc):
    for pg in manager.pool_group_descs:
        if any(int(v.layer_group_id) == lc for v in pg.slot_desc.variants):
            return int(pg.pool_group_index)
    raise AssertionError(f"no pool group holds life cycle {lc}")


def _avail(manager, pg):
    st = manager.get_storage_statistics(GPU)[pg]
    return int(st.free), int(st.evictable)


def _window_rows(end, window):
    """Block ordinals holding the rows a request resuming at ``end`` attends to through ``window``."""
    first = max(0, end - window + 1) // TPB
    return range(first, -(-end // TPB))


class _Kv:
    """The ``KvRoundTripKvAdapter`` surface the context core drives, over the raw manager."""

    def __init__(self, manager, reserve):
        self.tokens_per_block = TPB
        self.reserve = reserve
        self.plans = []

    def plan(self, kv_cache, tag):
        handle = kv_cache.plan_committed_chain_away(tag)
        self.plans.append(handle)
        return handle

    def has_room_for_context_tokens(self, num_tokens):
        return True


class _Rig:
    """A manager, one context core and one generation core joined by a loopback transport."""

    def __init__(self, loopback_kwargs=None, **config):
        init_cuda_once()
        gc.collect()
        self.manager = kvcm.KVCacheManager(_config())
        m = self.manager
        self.lc = {
            layer: int(m.get_layer_group_id(layer)) for layer in (FA_LAYER, SWA_LAYER, DRAFT_LAYER)
        }
        self.reserve = _create_reserve(m, 2 * N_BLOCKS)
        assert self.reserve is not None, "FA + SWA + draft must keep the move supported"
        assert int(self.reserve.life_cycle) == self.lc[FA_LAYER]
        self.pg = {layer: _pool_group(m, lc) for layer, lc in self.lc.items()}
        assert len(set(self.pg.values())) == 3, self.pg
        self.gen_fa = {}  # (ordinal, role) -> FA bytes the generation side holds
        self.dest_pages = {}  # ordinal -> FA page index the return wrote
        self.clock = F.Clock()
        self.cfg = F.cfg(return_path="loopback", **config)
        self.lb = F.transport.LoopbackTransport(copy_fn=self._copy, **(loopback_kwargs or {}))
        self.wire = F.Wire()
        self.kv = _Kv(m, self.reserve)
        self.ctx = F.core.KvRoundTripCtxCore(
            self.cfg,
            self.kv,
            self.lb.view(0),
            self.wire,
            instance_name="ctx",
            instance_rank=0,
            clock=self.clock,
            log=lambda msg: None,
        )
        self.lb.register_ctx(0, self.ctx)
        self.wire.ctx[0] = self.ctx
        self.gen = F.core.KvRoundTripGenCore(
            self.cfg,
            self.lb,
            self.wire,
            instance_name="gen",
            instance_rank=0,
            reply_endpoint="gen-ep-0",
            tokens_per_block=TPB,
            close=F.close_fn,
            clock=self.clock,
            log=lambda msg: None,
        )
        self.lb.register_gen(0, self.gen)
        self.wire.gen["gen-ep-0"] = self.gen

    def _copy(self, rid, ctx_rank, gen_rank, view, dest):
        """The return's writer: the generation side's FA bytes into the destination slots."""
        torch.cuda.synchronize()  # the slots' ready events (released pages) are complete
        for o, page in zip(dest.ordinals, dest.base_page_indices):
            self.dest_pages[int(o)] = int(page)
            for role in ROLES:
                _write(_addr(self.manager, FA_LAYER, role, page), self.gen_fa[(int(o), role)])

    # ---- the context-only request ----
    def prefill(self, rid=None, tokens=None, seed=0, plan_tag=None):
        """Write known bytes into every new page of the chain and commit it.

        With ``rid`` the context core plans the chain; with ``plan_tag`` the chain is planned directly and
        the handle returned (no core record). Returns ``(tokens, handle or None)``.
        """
        tokens = tokens or _tokens()
        m = self.manager
        handle = None
        with TemporaryCudaStream([]) as holder:
            kv_cache = m.create_kv_cache(kvcm.ReuseScope(), tokens)
            assert kv_cache.resume(holder.handle)
            reused = int(kv_cache.num_committed_tokens)
            assert kv_cache.resize(len(tokens))
            torch.cuda.synchronize()
            for layer, lc in self.lc.items():
                pages = list(kv_cache.get_base_page_indices(lc))
                for o, page in enumerate(pages):
                    if int(page) == int(kvcm.BAD_PAGE_INDEX) or o * TPB < reused:
                        continue
                    for role in ROLES:
                        _write(_addr(m, layer, role, page), _prefill_bytes(layer, role, o, seed))
            if reused < len(tokens):
                kv_cache.commit(tokens[reused:])
            kv_cache.stop_committing()
            if rid is not None:
                self.ctx.ctx_plan(rid, kv_cache, len(tokens), gen_instance="gen")
            if plan_tag is not None:
                handle = kv_cache.plan_committed_chain_away(plan_tag)
                assert handle is not None
            kv_cache.close()
        holder.take_finish_event().synchronize()
        return tokens, handle

    def snapshot(self, tokens):
        """Slot ids and bytes of every page of the chain's reusable match, per layer.

        Only meaningful while the chain is reusable (FA pages present): asserts the match covers every block.
        """
        snap = {}
        for layer, lc in self.lc.items():
            n, slots = _match(self.manager, tokens, lc)
            assert len(slots) == N_BLOCKS, (layer, n, slots)
            data = {}
            for o, slot in enumerate(slots):
                if slot is not None:
                    for role in ROLES:
                        data[(o, role)] = _read(_addr(self.manager, layer, role, slot), BUF[layer])
            snap[layer] = (slots, data)
        return snap

    def hand_off(self, rid, tokens):
        """Send (the generation side now holds the FA bytes) and release on the context core."""
        slots, data = self.snapshot(tokens)[FA_LAYER]
        assert all(s is not None for s in slots)
        self.gen_fa = dict(data)
        table = np.arange(N_BLOCKS, dtype=np.int64) + BASE_PAGE
        self.ctx.ctx_snapshot(rid, {0: F.gen_peer(0, table)})
        self.gen.gen_track(rid, [F.ctx_peer(0)], N_TOKENS, table)
        self.gen.gen_mark_verified(rid, True)
        self.ctx.ctx_release(rid)
        return slots

    def drive(self, rid, steps=6):
        for _ in range(steps):
            self.lb.pump()
            self.ctx.ctx_step()
            if self.ctx.ledger.get(rid) is None:
                break
        return self.gen.gen_step()

    def window_avail(self):
        return {layer: _avail(self.manager, self.pg[layer]) for layer in WINDOWED_LAYERS}

    def fa_account(self):
        """``(free + evictable + reserve owned + reserve quarantined, evictable, reserve granted)``.

        The first term counts every FA slot not held by a live request; a leaked, double-freed or lost slot
        moves it.
        """
        free, evictable = _avail(self.manager, self.pg[FA_LAYER])
        st = self.reserve.stats()
        return (
            free + evictable + int(st["owned"]) + int(st["quarantined"]),
            evictable,
            int(st["granted"]),
        )

    def close(self):
        poison = getattr(kvcm, "poison_reason", None)
        reason = poison() if poison is not None else None
        self.lb.shutdown()
        self.ctx.shutdown()
        self.gen.shutdown()
        self.kv.plans.clear()
        # The manager's shutdown shrinks every pool and refuses while the reserve still owns free slots. The
        # transport and the wire hold the cores (and through the context core the reserve), and a test's
        # locals may still hold its record, so empty the reserve explicitly before dropping it.
        self.reserve.target = 0
        self.reserve.refill()
        self.wire.ctx.clear()
        self.wire.gen.clear()
        self.ctx = self.gen = self.kv = self.lb = self.wire = None
        gc.collect()
        self.reserve = None
        gc.collect()
        self.manager.shutdown()
        assert reason is None, reason


def _assert_window_bytes(rig, before):
    """The windowed pages at the slot ids recorded in ``before`` still hold their bytes.

    For states in which the chain is not reusable (FA pages away), where the match cannot name the slots.
    """
    for layer in WINDOWED_LAYERS:
        slots, data = before[layer]
        for (o, role), want in data.items():
            got = _read(_addr(rig.manager, layer, role, slots[o]), BUF[layer])
            assert np.array_equal(got, want), (layer, o, role)


def _assert_windows(rig, tokens, before):
    """The chain is reusable and its SWA and draft pages are those of ``before``: same slots, same bytes."""
    after = rig.snapshot(tokens)
    for layer in WINDOWED_LAYERS:
        slots, data = before[layer]
        assert after[layer][0] == slots, (layer, slots, after[layer][0])
        assert after[layer][1].keys() == data.keys(), layer
        for key, want in data.items():
            assert np.array_equal(after[layer][1][key], want), (layer, key)
    return after


def _assert_full_reuse(rig, tokens, before, hit):
    """A new request reuses ``hit`` tokens and, inside each window ending there, the window pages of ``before``."""
    m = rig.manager
    assert int(m.probe_reuse(kvcm.ReuseScope(), tokens)) == hit
    with TemporaryCudaStream([]) as holder:
        kv_cache = m.create_kv_cache(kvcm.ReuseScope(), tokens)
        assert kv_cache.resume(holder.handle)
        assert int(kv_cache.num_committed_tokens) == hit
        for layer in WINDOWED_LAYERS:
            pages = list(kv_cache.get_base_page_indices(rig.lc[layer]))
            slots = before[layer][0]
            for o in _window_rows(hit, WINDOW[layer]):
                assert slots[o] is not None, (layer, o, slots)
                assert int(pages[o]) != int(kvcm.BAD_PAGE_INDEX), (layer, o)
                assert int(pages[o]) == slots[o], (layer, o, int(pages[o]), slots[o])
        kv_cache.close()
    holder.take_finish_event().synchronize()


def _assert_fa_back(rig, tokens, before):
    _, slots = _match(rig.manager, tokens, rig.lc[FA_LAYER])
    assert len(slots) == N_BLOCKS and all(s is not None for s in slots), slots
    for o, slot in enumerate(slots):
        for role in ROLES:
            got = _read(_addr(rig.manager, FA_LAYER, role, slot), BUF[FA_LAYER])
            assert np.array_equal(got, before[FA_LAYER][1][(o, role)]), (o, role)
    return slots


def _assert_accounting(rig, avail, fa_before, *, fa_pages_back):
    """Windowed pool groups unchanged; FA slots conserved; nothing granted.

    With ``fa_pages_back`` the chain's FA pages are evictable again exactly as before the hand-off.
    """
    assert rig.window_avail() == avail
    total, evictable, granted = rig.fa_account()
    assert total == fa_before[0], (total, fa_before)
    assert granted == 0
    if fa_pages_back:
        assert evictable == fa_before[1], (evictable, fa_before)


def _scribble(rig, fa_slots):
    """The released FA slots may be reused while away: overwrite them, so only a land restores the bytes."""
    torch.cuda.synchronize()
    for slot in fa_slots:
        for role in ROLES:
            _write(_addr(rig.manager, FA_LAYER, role, slot), np.full(BUF[FA_LAYER], 0xA5, np.uint8))


def _start(rig, rid=7):
    tokens, _ = rig.prefill(rid)
    before = rig.snapshot(tokens)
    for layer in WINDOWED_LAYERS:
        # The endpoint's window pages exist (the last block holds a page of each windowed life cycle).
        assert before[layer][0][-1] is not None, (layer, before[layer][0])
    hit = int(rig.manager.probe_reuse(kvcm.ReuseScope(), tokens))
    assert hit >= N_TOKENS - TPB, hit
    avail = rig.window_avail()
    fa_before = rig.fa_account()
    fa_slots = rig.hand_off(rid, tokens)
    rec = rig.ctx.ledger.get(rid)
    assert rec is not None and rec.state is CtxState.AWAY
    assert list(rec.away_ordinals) == list(range(N_BLOCKS))
    # Away: the chain is not reusable, the windows keep their bytes and pool group counts, the FA slots are
    # conserved (released into the reserve or the pool), and the away-aware probe still sees the whole depth.
    assert _match(rig.manager, tokens, rig.lc[FA_LAYER])[0] == 0
    assert int(rig.manager.probe_reuse(kvcm.ReuseScope(), tokens)) == 0
    _assert_window_bytes(rig, before)
    _assert_accounting(rig, avail, fa_before, fa_pages_back=False)
    real, virtual, first_away, _tag = (
        int(x) for x in rig.manager.probe_away(kvcm.ReuseScope(), tokens)
    )
    assert real == 0 and virtual >= hit and first_away == 0
    _scribble(rig, fa_slots)
    return tokens, before, hit, avail, fa_before, rec


def test_round_trip_keeps_swa_and_draft_pages_bitwise_and_reuses_them():
    rig = _Rig()
    try:
        tokens, before, hit, avail, fa_before, rec = _start(rig)
        handle = rec.handle
        cache = F.kv_cache(N_BLOCKS)
        assert rig.gen.gen_free(7, cache, "finished") is True
        assert rig.drive(7) == [7] and cache.closed
        st = rig.ctx.stats
        assert st["returns_landed"] == 1 and st["landed_blocks"] == N_BLOCKS
        windowed = sum(s is not None for layer in WINDOWED_LAYERS for s in before[layer][0])
        assert st["land_refreshed_window_pages"] == windowed
        assert handle.state == kvcm.ChainAwayState.LANDED
        slots = _assert_fa_back(rig, tokens, before)
        assert slots == [rig.dest_pages[o] for o in range(N_BLOCKS)]
        _assert_windows(rig, tokens, before)
        _assert_accounting(rig, avail, fa_before, fa_pages_back=True)
        _assert_full_reuse(rig, tokens, before, hit)
    finally:
        rig.close()


def _cancel_gen_abort(rig):
    rig.clock.t += rig.cfg.gen_deadline_ms / 1e3 + 0.1
    assert rig.gen.gen_step() == []
    assert rig.gen.ledger.get(7).state is GenState.ABORT_SENT
    rig.ctx.ctx_step()
    rig.lb.finish_copies()


def _cancel_ctx_reset(rig):
    rig.ctx.reset()
    rig.lb.finish_copies()


# variant -> (loopback kwargs, GEN end reason, cancel step, record state right before the cancel step).
# gen_abort and ctx_reset cancel a return in flight; gen_drop starts no return; ctx_copy_failed is a copy
# error, after which the record is already gone.
_CANCELS = {
    "gen_abort": (dict(defer_copies=True), "finished", _cancel_gen_abort, CtxState.RETURNING),
    "gen_drop": ({}, "timeout", None, CtxState.AWAY),
    "ctx_copy_failed": (dict(fail_copy_every=1), "finished", None, None),
    "ctx_reset": (dict(defer_copies=True), "finished", _cancel_ctx_reset, CtxState.RETURNING),
}


@pytest.mark.parametrize("variant", sorted(_CANCELS))
def test_cancel_during_return_keeps_the_windows_and_a_recompute_reuses_them(variant):
    """A return cancelled on either side (or a GEN drop, or a failed copy) abandons the chain.

    The windows keep their bytes and pool group counts, no FA slot leaks, and the next prefill of the chain
    commits its FA pages onto the same blocks and reuses those window pages.
    """
    loopback, reason, cancel, state_before = _CANCELS[variant]
    rig = _Rig(loopback_kwargs=loopback)
    try:
        tokens, before, hit, avail, fa_before, rec = _start(rig)
        handle = rec.handle
        cache = F.kv_cache(N_BLOCKS)
        rig.gen.gen_free(7, cache, reason)
        rig.lb.pump()
        rig.ctx.ctx_step()
        cur = rig.ctx.ledger.get(7)
        assert (cur.state if cur is not None else None) is state_before, cur
        if cancel is not None:
            cancel(rig)
        for _ in range(4):
            rig.lb.pump()
            rig.ctx.ctx_step()
            rig.gen.gen_step()
        assert rig.ctx.ledger.get(7) is None
        assert rig.ctx.stats["returns_landed"] == 0 and rig.ctx.stats["returns_dropped"] == 1
        assert handle.state == kvcm.ChainAwayState.DROPPED
        assert _match(rig.manager, tokens, rig.lc[FA_LAYER])[0] == 0
        assert int(rig.manager.probe_reuse(kvcm.ReuseScope(), tokens)) == 0
        _assert_window_bytes(rig, before)
        _assert_accounting(rig, avail, fa_before, fa_pages_back=False)
        # The next turn recomputes the prompt: FA pages are committed into the kept blocks, which keep their
        # window pages.
        rig.prefill(None, tokens)
        _assert_windows(rig, tokens, before)
        _assert_fa_back(rig, tokens, before)
        _assert_accounting(rig, avail, fa_before, fa_pages_back=True)
        _assert_full_reuse(rig, tokens, before, hit)
    finally:
        rig.close()


def test_next_turn_waits_for_the_return_and_lands_the_whole_chain():
    """Release, then the conversation's next turn while the GEN decodes, then the GEN's return.

    The next turn (the prompt plus one block) reaches the whole away chain; the context core's admission
    holds it for the return. The GEN's return lands the whole chain in the real handle, the hold ends with
    the record, and the next turn then reuses the whole prompt. The windows keep their slots and bytes, the
    FA pages come back bitwise, and the accounting holds.
    """
    rig = _Rig(hold_iters=4)
    try:
        tokens, before, hit, avail, fa_before, rec = _start(rig)
        handle = rec.handle
        next_turn = tokens + _tokens(base=5000, n=TPB)

        def probe(req):
            return tuple(int(x) for x in rig.manager.probe_away(kvcm.ReuseScope(), next_turn))

        real, virtual, first_away, tag = probe(None)
        assert real == 0 and virtual >= hit and first_away == 0 and tag == rec.tag
        req = SimpleNamespace(py_request_id=100)
        assert rig.ctx.admission([req], probe) == {100}
        assert rig.ctx.stats["holds_return"] == 1 and rec.state is CtxState.AWAY
        rig.ctx.ctx_step()
        assert rig.ctx.admission([req], probe) == {100}  # still held while the owner decodes
        cache = F.kv_cache(N_BLOCKS)
        assert rig.gen.gen_free(7, cache, "finished") is True
        assert rig.drive(7) == [7] and cache.closed
        st = rig.ctx.stats
        assert st["returns_landed"] == 1 and st["landed_blocks"] == N_BLOCKS, dict(st)
        assert rig.ctx.ledger.get(7) is None
        assert handle.state == kvcm.ChainAwayState.LANDED
        assert rig.ctx.admission([req], probe) == set()
        assert st["holds_ended"] == 1 and st["away_miss_tokens"] == 0
        real, virtual, first_away, _tag = probe(None)
        assert first_away == -1 and real == virtual >= hit
        _assert_fa_back(rig, tokens, before)
        _assert_windows(rig, tokens, before)
        _assert_accounting(rig, avail, fa_before, fa_pages_back=True)
        _assert_full_reuse(rig, tokens, before, hit)
    finally:
        rig.close()


def test_handle_partial_lands_keep_the_windows():
    """Handle level, no KV round trip core: two partial lands of one away chain (first half, then the rest).

    While only the first half is back the chain is not reusable; the windows keep their bytes and counts.
    Each land refreshes every windowed page of the chain, and after the second the chain is reusable with
    the same window pages and the FA bytes the lands installed.
    """
    rig = _Rig()
    try:
        tokens, handle = rig.prefill(None, plan_tag=4242)
        before = rig.snapshot(tokens)
        hit = int(rig.manager.probe_reuse(kvcm.ReuseScope(), tokens))
        avail = rig.window_avail()
        fa_before = rig.fa_account()
        fa_slots = before[FA_LAYER][0]
        res = handle.away(0, -1, rig.reserve, True)
        assert int(res["first_away_ordinal"]) == 0
        assert list(handle.away_ordinals()) == list(range(N_BLOCKS))
        _scribble(rig, fa_slots)
        windowed = sum(s is not None for layer in WINDOWED_LAYERS for s in before[layer][0])
        half = N_BLOCKS // 2
        for ords, still_away in (
            (list(range(half)), N_BLOCKS - half),
            (list(range(half, N_BLOCKS)), 0),
        ):
            dest = handle.prepare_return(GPU, ords)
            assert dest is not None and dest.num_slots == len(ords)
            torch.cuda.synchronize()
            for o, page in zip(dest.ordinals, dest.base_page_indices):
                for role in ROLES:
                    _write(
                        _addr(rig.manager, FA_LAYER, role, page),
                        before[FA_LAYER][1][(int(o), role)],
                    )
            res = handle.land(dest, None, TPB, None)
            assert int(res["landed"]) == len(ords) and int(res["still_away"]) == still_away
            assert int(res["refreshed_pages"]) == windowed
            _assert_window_bytes(rig, before)
            assert rig.window_avail() == avail
            if still_away:
                assert int(rig.manager.probe_reuse(kvcm.ReuseScope(), tokens)) < hit
        assert handle.state == kvcm.ChainAwayState.LANDED
        _assert_fa_back(rig, tokens, before)
        _assert_windows(rig, tokens, before)
        _assert_accounting(rig, avail, fa_before, fa_pages_back=True)
        _assert_full_reuse(rig, tokens, before, hit)
        del handle
    finally:
        rig.close()


def test_repeated_round_trips_keep_one_set_of_window_pages():
    """Twenty hand-offs and returns of the same chain keep one set of window pages.

    The window pages and their bytes never change, no pool group's accounting drifts, and the reserve ends
    with nothing granted.
    """
    rig = _Rig()
    try:
        tokens, _ = rig.prefill()
        before = rig.snapshot(tokens)
        hit = int(rig.manager.probe_reuse(kvcm.ReuseScope(), tokens))
        avail = rig.window_avail()
        fa_before = rig.fa_account()
        for turn in range(20):
            rid = 100 + turn
            # The next turn's context-only request: it reuses the chain and commits the same prompt.
            rig.prefill(rid, tokens)
            fa_slots = rig.hand_off(rid, tokens)
            rec = rig.ctx.ledger.get(rid)
            assert rec is not None and rec.state is CtxState.AWAY, turn
            _scribble(rig, fa_slots)
            cache = F.kv_cache(N_BLOCKS)
            rig.gen.gen_free(rid, cache, "finished")
            assert rig.drive(rid) == [rid], turn
            _assert_windows(rig, tokens, before)
            _assert_fa_back(rig, tokens, before)
            _assert_accounting(rig, avail, fa_before, fa_pages_back=True)
        assert rig.ctx.stats["returns_landed"] == 20
        _assert_full_reuse(rig, tokens, before, hit)
    finally:
        rig.close()


def test_rig_shape():
    """The configuration really has three life cycles and one movable FA life cycle."""
    rig = _Rig()
    try:
        assert len(set(rig.lc.values())) == 3
        assert sorted(_introspection.swa_life_cycle_ids(rig.manager)) == sorted(
            [rig.lc[SWA_LAYER], rig.lc[DRAFT_LAYER]]
        )
        assert rig.ctx.kv is rig.kv and rig.kv.reserve is rig.reserve
    finally:
        rig.close()
