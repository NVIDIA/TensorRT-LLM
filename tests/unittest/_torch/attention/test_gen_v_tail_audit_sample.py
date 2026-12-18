# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE``: the cheap gen V-tail audit -- host-mapped counters (no D2H copy) and,
in the hoisted launch (``gen_scrub_hoist``), the audit's reads on the layers with (layer + step) % K == 0 only.

On the Muse Spark layer pattern (62 layers, 16 global, 46 sliding) with non-finite bytes everywhere: a sampled launch
writes the bytes of the unaudited one at every rotation step; K sampled steps over a corruption that stays (the same
start bytes every step) add up to one fully audited step's six totals, exactly; a corruption confined to one layer is
counted at exactly one step of every K; a CUDA graph of launch + rotation step gives the eager totals; per-layer calls
into host-mapped slots count what the device slots count. One GPU."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen as fg
from tensorrt_llm._torch.attention.backends.fmha import gen_scrub_hoist as gsh

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

LAYERS, SEQS, HEADS, PAGE, DIM, BLOCKS, MAX_PAGES, WINDOW, MAX_PAST, Q = (
    62,
    27,
    4,
    32,
    16,
    1024,
    12,
    100,
    384,
    8,
)
K = 16


def is_global(layer: int) -> bool:
    return layer % 4 == 1


class Model:
    """``LAYERS`` 8-bit pools ``[blocks, heads, page, dim]``, block offsets ``[2 pools, seqs, 2 (K, V), pages]``
    (distinct pages per sequence), ``nan_frac`` of the bytes non-finite (e4m3 0x7F / 0xFF)."""

    def __init__(self, seed: int, nan_frac: float = 0.05):
        g = torch.Generator().manual_seed(seed)
        lens = torch.randint(WINDOW + 2 * Q, MAX_PAGES * PAGE - Q, (SEQS,), generator=g)
        lens[0] = PAGE * 3  # a full last page: no tail
        offsets = torch.full((2, SEQS, 2, MAX_PAGES), -1, dtype=torch.int32)
        for pool in range(2):
            perm = torch.randperm(BLOCKS - 1, generator=g) + 1
            nxt = 0
            for s in range(SEQS):
                n_pages = -(-int(lens[s]) // PAGE)
                for kv in range(2):
                    offsets[pool, s, kv, :n_pages] = perm[nxt : nxt + n_pages].to(torch.int32)
                    nxt += n_pages
        self.lens = lens.to(torch.int32).cuda()
        self.offsets = offsets.cuda()
        self.pools = []
        for _ in range(LAYERS):
            fresh = torch.randint(
                0, 256, (BLOCKS, HEADS, PAGE, DIM), dtype=torch.uint8, generator=g
            )
            keep = torch.rand(fresh.shape, generator=g) >= nan_frac
            fresh[keep & ((fresh & 0x7F) == 0x7F)] = 1
            self.pools.append(fresh.cuda())
        rows = [
            [
                p.data_ptr(),
                1 if is_global(layer_idx) else 0,
                (1 << 20) if is_global(layer_idx) else WINDOW,
                gsh.FLAG_ZERO | gsh.FLAG_SCRUB,
            ]
            for layer_idx, p in enumerate(self.pools)
        ]
        self.desc = torch.tensor(rows, dtype=torch.int64, device="cuda")

    def launch(self, counts_t=None, counts_ws=None, sample=0, rot=None):
        p = self.pools[0]
        gsh.launch(
            self.desc,
            self.offsets,
            self.lens,
            SEQS,
            0,
            Q,
            MAX_PAST,
            HEADS,
            PAGE,
            DIM,
            p.stride(0),
            p.stride(1),
            counts_t,
            counts_ws,
            None,
            sample=sample,
            rot=rot,
        )

    def snapshot(self):
        return [p.clone() for p in self.pools]

    def restore(self, snap):
        for p, s in zip(self.pools, snap):
            p.copy_(s)


def _equal(a, b):
    bad = [layer_idx for layer_idx, (x, y) in enumerate(zip(a, b)) if not torch.equal(x, y)]
    assert not bad, f"layers {bad} differ"


def _mapped(size):
    return torch.zeros(size, dtype=torch.int64, pin_memory=True)


def _full_totals(m, start):
    m.restore(start)
    t, ws = (
        torch.zeros(2, dtype=torch.int64, device="cuda"),
        torch.zeros(4, dtype=torch.int64, device="cuda"),
    )
    m.launch(t, ws)
    torch.cuda.synchronize()
    return t.tolist() + ws.tolist()


@pytest.fixture(scope="module")
def model():
    return Model(seed=5)


def test_sampled_launch_writes_the_unaudited_bytes_at_every_step(model):
    start = model.snapshot()
    model.launch()
    torch.cuda.synchronize()
    ref = model.snapshot()
    rot = torch.zeros(1, dtype=torch.int64, device="cuda")
    for step in range(K):
        model.restore(start)
        rot.fill_(step)
        model.launch(_mapped(2), _mapped(4), sample=K, rot=rot)
        torch.cuda.synchronize()
        _equal(model.pools, ref)
    assert any(not torch.equal(a, b) for a, b in zip(ref, start))  # the case writes something
    model.restore(start)


def test_k_sampled_steps_total_one_full_audit(model):
    """A corruption that stays (every step starts from the same bytes): K steps of the rotating audit add up to the
    six totals of one fully audited step, with the step counter and its host mirror at K."""
    start = model.snapshot()
    full = _full_totals(model, start)
    assert (
        full[0] > 0 and full[2] > 0 and full[4] > 0
    )  # tails, window-start fixes and in-window bytes all occur
    t, ws = _mapped(2), _mapped(4)
    rot = (torch.zeros(1, dtype=torch.int64, device="cuda"), _mapped(1))
    for _ in range(K):
        model.restore(start)
        model.launch(t, ws, sample=K, rot=rot[0])
        gsh.rotation_step(rot)
    torch.cuda.synchronize()
    assert t.tolist() + ws.tolist() == full
    assert int(rot[0].item()) == K and int(rot[1].item()) == K
    model.restore(start)


@pytest.mark.parametrize("layer", [0, 1, 17, 61])
def test_a_one_layer_corruption_is_counted_once_every_k_steps(layer):
    m = Model(seed=6)
    for layer_idx, p in enumerate(m.pools):
        if layer_idx != layer:
            p[(p & 0x7F) == 0x7F] = 1  # finite everywhere but in ``layer``
    start = m.snapshot()
    full = _full_totals(m, start)
    assert full[0] > 0
    rot = (torch.zeros(1, dtype=torch.int64, device="cuda"), _mapped(1))
    hits = []
    for step in range(2 * K):
        t, ws = _mapped(2), _mapped(4)
        m.restore(start)
        m.launch(t, ws, sample=K, rot=rot[0])
        gsh.rotation_step(rot)
        torch.cuda.synchronize()
        totals = t.tolist() + ws.tolist()
        if any(totals):
            assert totals == full
            hits.append(step)
    assert hits == [s for s in range(2 * K) if (layer + s) % K == 0]


def test_graph_replay_of_launch_and_rotation_step(model):
    start = model.snapshot()
    full = _full_totals(model, start)
    t, ws = _mapped(2), _mapped(4)
    rot = (torch.zeros(1, dtype=torch.int64, device="cuda"), _mapped(1))
    model.restore(start)
    model.launch(
        _mapped(2), _mapped(4), sample=K, rot=torch.zeros(1, dtype=torch.int64, device="cuda")
    )  # compile
    gsh.rotation_step(
        (torch.zeros(1, dtype=torch.int64, device="cuda"), _mapped(1))
    )  # compile outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model.launch(t, ws, sample=K, rot=rot[0])
        gsh.rotation_step(rot)
    for _ in range(K):
        model.restore(start)
        graph.replay()
    torch.cuda.synchronize()
    assert t.tolist() + ws.tolist() == full
    assert int(rot[1].item()) == K
    model.restore(start)


def test_per_layer_calls_into_host_mapped_slots(monkeypatch, model):
    """``zero_v_tails`` / ``scrub_window_start`` (the hoist off) with the switch on: host-mapped slots (the counts
    tensor is the pinned host tensor), the device slots' totals."""
    start = model.snapshot()

    def per_layer():
        for layer_idx, p in enumerate(model.pools):
            tables = model.offsets[1 if is_global(layer_idx) else 0, :SEQS]
            fg.zero_v_tails(
                p.view(torch.float8_e4m3fn),
                tables[:, 1, :],
                model.lens,
                SEQS,
                PAGE,
                site="target",
                key=0,
            )
            if not is_global(layer_idx):
                fg.scrub_window_start(
                    p.view(torch.float8_e4m3fn),
                    tables[:, 1, :],
                    model.lens,
                    SEQS,
                    PAGE,
                    WINDOW,
                    q_len=Q,
                    site="target_ws",
                    key=0,
                )
        torch.cuda.synchronize()
        return [
            v
            for site in ("target", "target_ws")
            for v in fg._GEN_V_TAIL_AUDIT[site]["host"].tolist()
        ]

    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_S", 3600.0)
    monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_THREAD", [object()])  # no logging thread
    out = {}
    for sample in (0, K):
        monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT_SAMPLE", sample)
        monkeypatch.setattr(fg, "_GEN_V_TAIL_AUDIT", {})
        model.restore(start)
        out[sample] = per_layer()
        slot = fg._GEN_V_TAIL_AUDIT["target"]
        assert slot["mapped"] is (sample > 0)
        if sample:
            assert (
                slot["counts"] is slot["host"]
                and slot["host"].is_pinned()
                and not slot["counts"].is_cuda
            )
    assert out[0] == out[K] and out[0][0] > 0
    model.restore(start)


@pytest.mark.parametrize("value,parsed", [(None, 0), ("0", 0), ("16", 16), ("-3", 0)])
def test_the_switch_is_read_at_import(value, parsed):
    env = {k: v for k, v in os.environ.items() if k != "TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE"}
    if value is not None:
        env["TRTLLM_GEN_V_TAIL_AUDIT_SAMPLE"] = value
    code = (
        "import tensorrt_llm._torch.attention.backends.fmha.flashinfer_trtllm_gen as fg; "
        "print(fg._GEN_V_TAIL_AUDIT_SAMPLE)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    assert res.stdout.strip().splitlines()[-1] == str(parsed)
