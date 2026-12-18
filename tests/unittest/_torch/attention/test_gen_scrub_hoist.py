# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_FP8_GEN_SCRUB_HOIST (``gen_scrub_hoist``): the one launch over a step's layers writes the KV pools bit for
bit like the per-layer ``zero_v_tails`` + ``scrub_window_start`` (V, K) calls of ``run_generation``, and counts the
same audit totals.

The Muse Spark shape: 62 layers, 16 global (1, 5, .., 61: no window) and 46 sliding-window ones, two cache pools (the
window pool and the full pool, one block table each), 8-bit pages; a step of up to 27 sequences x 8 query rows. The
GPU tests compare every byte of every layer's pool: eager, CUDA-graph replay on refreshed lengths / tables / bytes,
two batch sizes, a shared padding page, ``max_past_kv_length`` below and above the window. The registry test (CPU)
checks the engagement: register, seal, launch once at the first layer, skip the others, raise on a mismatch.

``python test_gen_scrub_hoist.py --bench [--layers 62 --batch 27 --ctx 175000 --page 32]``: CUDA-graph replay time of
the per-layer launches (62 zero + 2 x 46 scrub = 154) vs the one hoisted launch, A B B A, every sample printed.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen as fg
from tensorrt_llm._torch.attention.backends.fmha import gen_scrub_hoist as gsh

E4M3 = torch.float8_e4m3fn
CUDA = torch.cuda.is_available()


def is_global(layer: int) -> bool:
    return layer % 4 == 1


class Model:
    """``layers`` 8-bit pools ``[blocks, heads, page, dim]`` (one tensor each), block offsets
    ``[2 pools, seqs, 2 (K, V), max pages]`` int32 (pool 0: window layers, pool 1: global layers)."""

    def __init__(
        self,
        layers,
        seqs,
        heads,
        page,
        dim,
        blocks,
        max_pages,
        window,
        full,
        seed=0,
        device="cuda",
        shared_dummy=0,
        nan_frac=0.05,
    ):
        self.layers, self.seqs, self.heads, self.page, self.dim = layers, seqs, heads, page, dim
        self.window, self.full, self.blocks, self.max_pages = window, full, blocks, max_pages
        self.device = device
        self.pools = [
            torch.empty((blocks, heads, page, dim), dtype=torch.uint8, device=device)
            for _ in range(layers)
        ]
        self.offsets = torch.full((2, seqs, 2, max_pages), -1, dtype=torch.int32)
        self.refresh(seed, shared_dummy, nan_frac)

    def refresh(self, seed, shared_dummy=0, nan_frac=0.05, lens=None):
        """New lengths, tables and bytes in place (the graph's tensors keep their addresses)."""
        g = torch.Generator().manual_seed(seed + 1000)
        if lens is None:
            lens = torch.randint(1, self.max_pages * self.page - 8, (self.seqs,), generator=g)
            lens[0] = self.page * 3  # a full last page: no tail
            if self.seqs > 2:
                lens[1] = self.window // 2  # shorter than the window: no scrub
        lens = torch.as_tensor(lens, dtype=torch.int32)
        offsets = torch.full((2, self.seqs, 2, self.max_pages), -1, dtype=torch.int32)
        need = 2 * sum(-(-int(n) // self.page) for n in lens)
        for pool in range(2):
            perm = (
                torch.randperm(self.blocks - 1, generator=g) + 1
            )  # page 0 kept for the parked entries
            nxt = 0
            for s in range(self.seqs):
                n_pages = -(-int(lens[s]) // self.page)
                for kv in range(2):
                    if need <= self.blocks - 1:  # distinct pages (the tests)
                        ids = perm[nxt : nxt + n_pages].to(torch.int32)
                    else:  # the bench's long contexts: pages reused (timing only)
                        ids = torch.randint(
                            1, self.blocks, (n_pages,), generator=g, dtype=torch.int32
                        )
                    nxt += n_pages
                    offsets[pool, s, kv, :n_pages] = ids
                if pool == 0:  # the window pool parks pages wholly before the window at page 0
                    first = max(int(lens[s]) - 8 + 1 - self.window, 0) // self.page
                    offsets[pool, s, :, : max(first - 1, 0)] = 0
            for s in range(
                self.seqs - shared_dummy, self.seqs
            ):  # padding rows: one shared page set, equal lengths
                lens[s] = lens[self.seqs - shared_dummy]
                offsets[pool, s] = offsets[pool, self.seqs - shared_dummy]
        if self.offsets.device.type != self.device:
            self.offsets = offsets.to(self.device)
            self.lens = lens.to(self.device)
        else:
            self.offsets.copy_(offsets)
            self.lens.copy_(lens)
        for p in self.pools:
            if nan_frac == 0.0 and p.is_cuda:  # the bench: finite bytes, generated on the device
                p.random_(0, 256)
                p[(p & 0x7F) == 0x7F] = 1
                continue
            fresh = torch.randint(0, 256, p.shape, dtype=torch.uint8, generator=g)
            keep = torch.rand(p.shape, generator=g) >= nan_frac
            fresh[keep & ((fresh & 0x7F) == 0x7F)] = 1
            p.copy_(fresh)

    def pool_index(self, layer):
        return 1 if is_global(layer) else 0

    def cyclic(self, layer):
        return self.full if is_global(layer) else self.window

    def desc(self, zero=True, scrub=True):
        rows = [
            [
                p.data_ptr(),
                self.pool_index(layer_idx),
                self.cyclic(layer_idx),
                (gsh.FLAG_ZERO if zero else 0) | (gsh.FLAG_SCRUB if scrub else 0),
            ]
            for layer_idx, p in enumerate(self.pools)
        ]
        return torch.tensor(rows, dtype=torch.int64, device=self.device)

    def per_layer(self, batch, q, max_past, audit=False, cu=None):
        """``run_generation``'s per-layer calls, layer by layer (``cu``: the multi-token step's cumulative query
        lengths; ``q`` is then ignored, as ``run_generation`` passes ``q_len=None``)."""
        for layer_idx, p in enumerate(self.pools):
            pool = p.view(E4M3)
            tables = self.offsets[self.pool_index(layer_idx), :batch]
            fg.zero_v_tails(
                pool,
                tables[:, 1, :],
                self.lens,
                batch,
                self.page,
                site="target" if audit else None,
                key=0 if audit else None,
            )
            window_left = gsh.window_left_of(self.cyclic(layer_idx), max_past, 0)
            if window_left >= 0:
                for kv, site in ((1, "target_ws" if audit else None), (0, None)):
                    fg.scrub_window_start(
                        pool,
                        tables[:, kv, :],
                        self.lens,
                        batch,
                        self.page,
                        window_left + 1,
                        q_len=None if cu is not None else q,
                        cu_seqlens=cu,
                        site=site,
                        key=0,
                    )

    def hoisted(self, desc, batch, q, max_past, counts_t=None, counts_ws=None, cu=None):
        p = self.pools[0]
        gsh.launch(
            desc,
            self.offsets,
            self.lens,
            batch,
            0,
            None if cu is not None else q,
            max_past,
            self.heads,
            self.page,
            self.dim,
            p.stride(0),
            p.stride(1),
            counts_t,
            counts_ws,
            cu,
        )

    def snapshot(self):
        return [p.clone() for p in self.pools]

    def restore(self, snap):
        for p, s in zip(self.pools, snap):
            p.copy_(s)


def _equal(a, b):
    bad = [layer_idx for layer_idx, (x, y) in enumerate(zip(a, b)) if not torch.equal(x, y)]
    assert not bad, (
        f"layers {bad} differ ({int((a[bad[0]] != b[bad[0]]).sum())} bytes in layer {bad[0]})"
    )


def _small(seed=0, **kw):
    args = dict(
        layers=62,
        seqs=27,
        heads=4,
        page=32,
        dim=16,
        blocks=1024,
        max_pages=12,
        window=100,
        full=1 << 20,
        seed=seed,
    )
    args.update(kw)
    return Model(**args)


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
@pytest.mark.parametrize("max_past", [384, 64], ids=["scrub", "window_off"])
@pytest.mark.parametrize("shared_dummy", [0, 4])
def test_hoisted_is_bitwise_the_per_layer_calls_eager(max_past, shared_dummy):
    m = _small(seed=1, shared_dummy=shared_dummy)
    start = m.snapshot()
    m.per_layer(27, 8, max_past)
    ref = m.snapshot()
    m.restore(start)
    m.hoisted(m.desc(), 27, 8, max_past)
    torch.cuda.synchronize()
    _equal(m.pools, ref)
    assert any(not torch.equal(a, b) for a, b in zip(ref, start))  # the case writes something


def _cu(qs):
    return torch.tensor([0] + torch.tensor(qs).cumsum(0).tolist(), dtype=torch.int32, device="cuda")


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
@pytest.mark.parametrize("max_past", [384, 64], ids=["scrub", "window_off"])
@pytest.mark.parametrize("shared_dummy", [0, 4])
def test_hoisted_is_bitwise_with_variable_query_lengths(max_past, shared_dummy):
    """The multi-token verify step (DFlash: ``cu_seqlens``, ``q_len_per_req = None``): per-sequence query lengths."""
    m = _small(seed=7, shared_dummy=shared_dummy)
    g = torch.Generator().manual_seed(8)
    qs = torch.randint(1, 9, (27,), generator=g).tolist()
    qs[1] = 1
    qs[2] = 8
    for s in range(27 - shared_dummy, 27):
        qs[s] = qs[27 - shared_dummy]
    cu = _cu(qs)
    start = m.snapshot()
    m.per_layer(27, None, max_past, cu=cu)
    ref = m.snapshot()
    m.restore(start)
    m.hoisted(m.desc(), 27, None, max_past, cu=cu)
    torch.cuda.synchronize()
    _equal(m.pools, ref)
    assert any(not torch.equal(a, b) for a, b in zip(ref, start))


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_graph_replay_with_variable_query_lengths_reads_cu_at_replay():
    m = _small(seed=9, shared_dummy=2)
    desc = m.desc()
    cu = _cu([8] * 27)
    m.hoisted(desc, 27, None, 384, cu=cu)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        m.hoisted(desc, 27, None, 384, cu=cu)
    for round_ in range(3):
        m.refresh(seed=20 + round_, shared_dummy=2)
        g = torch.Generator().manual_seed(30 + round_)
        qs = torch.randint(1, 9, (27,), generator=g).tolist()
        qs[-1] = qs[-2]
        cu.copy_(_cu(qs))
        start = m.snapshot()
        m.per_layer(27, None, 384, cu=cu)
        ref = m.snapshot()
        m.restore(start)
        graph.replay()
        torch.cuda.synchronize()
        _equal(m.pools, ref)


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_audit_totals_match_with_variable_query_lengths(monkeypatch):
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_S", 3600.0)
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT", {})
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_THREAD", [object()])
    m = _small(seed=11)
    cu = _cu(torch.randint(1, 9, (27,), generator=torch.Generator().manual_seed(12)).tolist())
    start = m.snapshot()
    m.per_layer(27, None, 384, audit=True, cu=cu)
    torch.cuda.synchronize()
    ref_t = fg._GEN_V_TAIL_AUDIT["target"]["counts"].tolist()
    ref_ws = fg._GEN_V_TAIL_AUDIT["target_ws"]["counts"].tolist()
    ref = m.snapshot()
    m.restore(start)
    counts_t = torch.zeros(2, dtype=torch.int64, device="cuda")
    counts_ws = torch.zeros(4, dtype=torch.int64, device="cuda")
    m.hoisted(m.desc(), 27, None, 384, counts_t, counts_ws, cu=cu)
    torch.cuda.synchronize()
    _equal(m.pools, ref)
    assert counts_t.tolist() == ref_t and counts_ws.tolist() == ref_ws


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_graph_replay_on_refreshed_state_and_two_batch_sizes():
    m = _small(seed=2, shared_dummy=3)
    desc = m.desc()
    graphs = {}
    for batch in (27, 20):
        m.hoisted(desc, batch, 8, 384)  # compile outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            m.hoisted(desc, batch, 8, 384)
        graphs[batch] = graph
    for round_, batch in enumerate((27, 20, 27, 20)):
        m.refresh(seed=10 + round_, shared_dummy=3)  # new lengths, tables and bytes, same addresses
        start = m.snapshot()
        m.per_layer(batch, 8, 384)
        ref = m.snapshot()
        m.restore(start)
        graphs[batch].replay()
        torch.cuda.synchronize()
        _equal(m.pools, ref)


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_flags_off_write_nothing_and_zero_only():
    m = _small(seed=3)
    start = m.snapshot()
    m.hoisted(m.desc(zero=False, scrub=False), 27, 8, 384)
    torch.cuda.synchronize()
    _equal(m.pools, start)
    for layer_idx, p in enumerate(m.pools):  # zero only: the per-layer zeroing without the scrub
        fg.zero_v_tails(
            p.view(E4M3), m.offsets[m.pool_index(layer_idx), :27, 1, :], m.lens, 27, m.page
        )
    ref = m.snapshot()
    m.restore(start)
    m.hoisted(m.desc(zero=True, scrub=False), 27, 8, 384)
    torch.cuda.synchronize()
    _equal(m.pools, ref)


@pytest.mark.skipif(not CUDA, reason="needs a GPU")
def test_audit_totals_match_the_per_layer_slots(monkeypatch):
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_S", 3600.0)
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT", {})
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_THREAD", [object()])  # no logging thread
    m = _small(seed=4)  # no shared pages: the counts are race-free
    start = m.snapshot()
    m.per_layer(27, 8, 384, audit=True)
    torch.cuda.synchronize()
    ref_t = fg._GEN_V_TAIL_AUDIT["target"]["counts"].tolist()
    ref_ws = fg._GEN_V_TAIL_AUDIT["target_ws"]["counts"].tolist()
    assert ref_t[0] > 0 and ref_ws[0] > 0 and ref_ws[2] > 0
    ref = m.snapshot()
    m.restore(start)
    counts_t = torch.zeros(2, dtype=torch.int64, device="cuda")
    counts_ws = torch.zeros(4, dtype=torch.int64, device="cuda")
    m.hoisted(m.desc(), 27, 8, 384, counts_t, counts_ws)
    torch.cuda.synchronize()
    _equal(m.pools, ref)
    assert counts_t.tolist() == ref_t and counts_ws.tolist() == ref_ws


# ------------------------------------------------------------------------------------------- registry (CPU)


class _Pool:
    """A stand-in 8-bit pool: what ``layer_call`` reads of one."""

    def __init__(self, ptr, heads=4, page=32, dim=16):
        self.ptr, self.shape = ptr, (64, heads, page, dim)
        self.is_cuda = True
        self.device = torch.device("cpu")

    def data_ptr(self):
        return self.ptr

    def element_size(self):
        return 1

    def stride(self, i):
        return (
            self.shape[1] * self.shape[2] * self.shape[3],
            self.shape[2] * self.shape[3],
            self.shape[3],
            1,
        )[i]


def _registry(monkeypatch, n=6):
    hoist = gsh.ScrubHoist()
    attns = [object() for _ in range(n)]
    pools = [_Pool(0x10000 * (i + 1)) for i in range(n)]
    rows = tuple((pools[i].ptr, i % 2, 100, 3) for i in range(n))
    monkeypatch.setattr(hoist, "_pool_rows", lambda meta: rows)
    launches = []
    monkeypatch.setattr(gsh, "launch", lambda *a, **k: launches.append(a))
    facts = [
        gsh.LayerFacts(i, 4, 16, 32, 2, 64, 0, torch.bfloat16, 100, 0, True, True) for i in range(n)
    ]
    step = gsh.StepFacts(1, 2, 27, 0, 8, 384)
    meta = SimpleNamespace(kv_cache_block_offsets=torch.zeros(2, 27, 2, 8, dtype=torch.int32))
    lens = torch.zeros(27, dtype=torch.int32)

    cu = torch.zeros(28, dtype=torch.int32)

    def call(i, step=step):
        return hoist.layer_call(
            attns[i],
            facts[i],
            step,
            pools[i],
            meta,
            lens,
            99,
            (None, None),
            cu if step.q_len is None and step.cu_ptr is not None else None,
        )

    def forward(steps=None):
        steps = steps or [step] * n
        return [call(i, s) for i, s in zip(range(n), steps)]

    _registry.attns, _registry.facts, _registry.pools, _registry.meta, _registry.lens = (
        attns,
        facts,
        pools,
        meta,
        lens,
    )
    return hoist, forward, call, launches, step


def test_registry_registers_seals_launches_once_and_skips(monkeypatch):
    hoist, forward, call, launches, step = _registry(monkeypatch)
    assert forward() == [False] * 6 and not hoist.sealed and not launches  # registration: per layer
    assert (
        forward() == [True] * 6 and hoist.sealed and len(launches) == 1
    )  # sealed at the first call; one launch
    assert forward() == [True] * 6 and len(launches) == 2 and hoist.skips == 10
    # a multi-token-generation step (no uniform query length): every layer per layer, no launch
    multi = gsh.StepFacts(1, 2, 27, 0, None, 384)
    assert (
        forward([multi] * 6) == [False] * 6 and len(launches) == 2
    )  # no cumulative lengths: per layer
    multi_cu = gsh.StepFacts(1, 2, 27, 0, None, 384, cu_ptr=77)
    assert (
        forward([multi_cu] * 6) == [True] * 6 and len(launches) == 3
    )  # the verify step: hoisted with cu_seqlens
    assert launches[-1][-1] is not None  # the cu tensor reached the launch


def test_registry_raises_when_a_covered_layer_reads_other_lengths(monkeypatch):
    hoist, forward, call, launches, step = _registry(monkeypatch)
    forward()
    forward()
    assert call(0) is True  # this step's launch
    with pytest.raises(RuntimeError, match="hoisted launch"):
        call(1, gsh.StepFacts(9, 2, 27, 0, 8, 384))


def test_registry_a_layer_skips_once_per_launch(monkeypatch):
    hoist, forward, call, launches, step = _registry(monkeypatch)
    forward()
    forward()
    assert call(0) is True and call(1) is True
    assert call(1) is False  # a second call in the same forward runs per layer
    forward()
    assert [call(i) for i in range(1, 6)] == [
        False
    ] * 5  # the first layer not called: no fresh launch


def test_registry_registers_again_when_the_pools_change(monkeypatch):
    """The registration forward may run on the KV-estimation cache: the served cache's facts differ."""
    hoist, forward, call, launches, step = _registry(monkeypatch)
    forward()
    forward()
    assert len(launches) == 1
    import dataclasses

    new = [dataclasses.replace(f, total_num_blocks=4096) for f in _registry.facts]
    out = [
        hoist.layer_call(
            _registry.attns[i], new[i], step, _registry.pools[i], _registry.meta, _registry.lens, 99
        )
        for i in range(6)
    ]
    assert (
        out == [False] * 6 and not hoist.sealed and len(launches) == 1
    )  # registering again, per layer
    out = [
        hoist.layer_call(
            _registry.attns[i], new[i], step, _registry.pools[i], _registry.meta, _registry.lens, 99
        )
        for i in range(6)
    ]
    assert out == [True] * 6 and hoist.sealed and len(launches) == 2 and hoist.disabled is None


def test_registry_stays_off_when_layers_read_other_step_tensors(monkeypatch):
    hoist, forward, call, launches, step = _registry(monkeypatch)
    other = gsh.StepFacts(7, 2, 27, 0, 8, 384)
    for _ in range(3):
        assert forward([step] * 3 + [other] * 3) == [False] * 6
    assert hoist.sealed and hoist.disabled is not None and not launches


# ---------------------------------------------------------------------------------------------------- bench


def bench(args):
    torch.manual_seed(0)
    max_pages = -(-(args.ctx + 64) // args.page)
    m = Model(
        args.layers,
        args.batch,
        args.heads,
        args.page,
        args.dim,
        args.blocks,
        max_pages,
        args.window,
        1 << 30,
        seed=5,
        nan_frac=0.0,
    )
    lens = torch.randint(args.ctx // 2, args.ctx * 3 // 2, (args.batch,))
    m.refresh(seed=6, lens=lens.clamp(max=max_pages * args.page - 8), nan_frac=0.0)
    max_past = args.ctx * 2
    desc = m.desc()
    counts_t = counts_ws = None
    if args.audit:  # the served recipe's TRTLLM_GEN_V_TAIL_AUDIT=60: both paths count on the device
        fg._GEN_V_TAIL_AUDIT_S = 3600.0
        fg._GEN_V_TAIL_AUDIT_THREAD.append(object())
        counts_t = torch.zeros(2, dtype=torch.int64, device="cuda")
        counts_ws = torch.zeros(4, dtype=torch.int64, device="cuda")
    cu = _cu([8] * args.batch) if args.cu else None
    m.per_layer(args.batch, 8, max_past, audit=args.audit, cu=cu)
    m.hoisted(desc, args.batch, 8, max_past, counts_t, counts_ws, cu=cu)
    torch.cuda.synchronize()
    graphs = {}
    for name, fn in (
        ("per_layer", lambda: m.per_layer(args.batch, 8, max_past, audit=args.audit, cu=cu)),
        ("hoisted", lambda: m.hoisted(desc, args.batch, 8, max_past, counts_t, counts_ws, cu=cu)),
    ):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(args.inner):
                fn()
        graphs[name] = g
    samples = {k: [] for k in graphs}
    for _ in range(args.rounds):
        for name in ("per_layer", "hoisted", "hoisted", "per_layer"):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            graphs[name].replay()
            e.record()
            e.synchronize()
            samples[name].append(s.elapsed_time(e) * 1000.0 / args.inner)
    launches = {
        "per_layer": args.layers
        + 2 * sum(not is_global(layer_idx) for layer_idx in range(args.layers)),
        "hoisted": 1,
    }
    out = {
        "args": vars(args),
        "device": torch.cuda.get_device_name(0),
        "launches_per_step": launches,
        "us_per_step": samples,
        "median_us": {k: st.median(v) for k, v in samples.items()},
    }
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--layers", type=int, default=62)
    ap.add_argument("--batch", type=int, default=27)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--page", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=2048)
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=175000)
    ap.add_argument("--inner", type=int, default=20, help="steps per graph replay")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument(
        "--audit", action="store_true", help="device audit counters on (the served recipe)"
    )
    ap.add_argument("--cu", action="store_true", help="the multi-token verify step (cu_seqlens)")
    a = ap.parse_args()
    if a.bench:
        bench(a)
