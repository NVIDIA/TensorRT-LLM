# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs shared by the tests of the family's per-step ops whose two variants (the tp4 and the tp8 kernel) have one
test file each: spec/m3_spec_offsets_sm107_* (the speculative step correction) and spec/m3_step_prologue* (the decode
graph's step-input prologue)."""

from __future__ import annotations

import random

import torch

from tensorrt_llm._torch.pyexecutor import step_inputs
from tensorrt_llm._torch.pyexecutor.step_inputs import StepInputPack

__extra_import_path__ = ["../.."]
from _m3_test_inputs import gen  # noqa: E402 — needs the path declared above

I32 = torch.iinfo(torch.int32)


def offsets_inputs(tokens: int, seqs: int, seed: int, wrap: bool = False):
    """(positions, position offsets, KV lengths, KV length offsets), int32; ``wrap`` puts values at the int32 limits
    so the adds overflow (they wrap, as the ATen adds do)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    lo, hi = (I32.min, I32.max) if wrap else (0, 1 << 20)
    off_lo, off_hi = (lo, hi) if wrap else (-8, 8)
    pos = torch.randint(lo, hi, (tokens,), generator=g, device="cuda", dtype=torch.int32)
    kv = torch.randint(lo, hi, (seqs,), generator=g, device="cuda", dtype=torch.int32)
    pos_off = torch.randint(
        off_lo, off_hi, (tokens,), generator=g, device="cuda", dtype=torch.int32
    )
    kv_off = torch.randint(off_lo, off_hi, (seqs,), generator=g, device="cuda", dtype=torch.int32)
    if wrap:
        pos[:2], pos_off[:2] = I32.max, 1
        kv[:1], kv_off[:1] = I32.min, -1
    return pos, pos_off, kv, kv_off


#: The pack's descriptor slots, its window size, where the host copies' bytes start, and the test arena's size.
MAX_DESC = StepInputPack.MAX_DESC
WINDOW = StepInputPack.GRAPH_WINDOW
DATA_START = StepInputPack.HEADER_BYTES + StepInputPack.DESC_BYTES * MAX_DESC
ARENA = 1 << 20


def prologue_layout(spec, seed):
    """Copies as (dst, src, bytes) arena offsets (a host copy's src: a window offset) and the host copies' bytes."""
    rng = random.Random(seed)
    h2d, d2d, data = [], [], []
    used = DATA_START
    pos = 0
    for _ in range(spec["h2d"]):
        n = rng.choice([1, 3, 4, 7, 16, 24, 32, 48, 64, 5, 12])
        pos += rng.randint(0, 40)  # gaps and every alignment
        h2d.append((pos, used, n))
        data.append(bytes(rng.getrandbits(8) for _ in range(n)))
        pos += n
        used += -(-n // 16) * 16
    assert pos < ARENA // 2 and used <= WINDOW
    # Device copies write the last quarter; unchained ones read the third.
    dpos, spos = 3 * ARENA // 4, ARENA // 2
    for i in range(spec["d2d"]):
        if spec.get("chained") and h2d:
            dst_h, _, n_h = h2d[i % len(h2d)]
            off = rng.randint(0, n_h - 1)
            src, n = dst_h + off, n_h - off
        else:
            n = rng.choice([4, 8, 16, 32, 6, 64])
            spos += rng.randint(0, 24)
            src = spos
            spos += n
        dpos += rng.randint(0, 24)
        d2d.append((dpos, src, n))
        dpos += n
    assert dpos < ARENA and spos < 3 * ARENA // 4
    return h2d, d2d, data


def prologue_window(layout, base: int) -> torch.Tensor:
    """The window of ``layout`` for an arena at device address ``base``."""
    h2d, d2d, data = layout
    w = torch.zeros(WINDOW, dtype=torch.uint8)
    words = [len(h2d), len(d2d)]
    for dst, src, n in h2d:
        words += [base + dst, src, n]
    for dst, src, n in d2d:
        words += [base + dst, base + src, n]
    w[: 8 * len(words)] = torch.tensor(words, dtype=torch.int64).view(torch.uint8)
    for (_, off, n), b in zip(h2d, data):
        w[off : off + n] = torch.frombuffer(bytearray(b), dtype=torch.uint8)
    return w.cuda()


def prologue_arenas(seed):
    """Two equal random arenas: one for the op, one for the reference."""
    a = torch.randint(0, 256, (ARENA,), generator=gen(seed), device="cuda", dtype=torch.int32)
    a = a.to(torch.uint8)
    return a, a.clone()


def pack_case(prologue_op):
    """A StepInputPack (``prologue_op`` None: the default prologue) and a decode graph that captured its prologue,
    reading three destinations a, b, c into ``out``."""
    pack = StepInputPack(
        torch.device("cuda", torch.cuda.current_device()),
        parallel_scatter=True,
        in_graph=True,
        early_copy=True,
        step_epoch=True,
        prologue_op=prologue_op,
    )
    a, b, c = (torch.zeros(16, dtype=torch.int32, device="cuda") for _ in range(3))
    out = torch.zeros(48, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with step_inputs.active(pack):
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            assert step_inputs.capture_prologue() is pack
            out.copy_(torch.cat([a, b, c]))
    return pack, graph, (a, b, c), out


def pack_step(pack, graph, dsts, values, overlap=False, flush=True):
    """One step: host copies into a and b (with ``overlap`` a second host copy over a's head), a device copy a -> c
    reading a host copy's destination, then the replay (``flush`` False: the staged copies are discarded)."""
    a, b, c = dsts

    def host(v):
        return torch.tensor(v, dtype=torch.int32).pin_memory()

    with step_inputs.active(pack):
        step_inputs.begin()
        step_inputs.copy_(a, host(values[0]))
        step_inputs.copy_(b, host(values[1]))
        if overlap:
            step_inputs.copy_(a[:4], host([-1, -2, -3, -4]))
        step_inputs.copy_(c, a)  # a device copy reading a host copy's destination
        if not flush:
            step_inputs.discard()
        step_inputs.flush(in_graph=True)
    graph.replay()
