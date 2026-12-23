# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
"""``tep8_ring_buddy_wide_meta`` on one SM100-family GPU (sm_100 / sm_103 / sm_107): the per-expert placement
program against the served table writer.

With the lever (``ring_buddy_assign.configure(wide_meta_min_rows=R)``), balanced 8-rank table-writing calls of at least R
rows (and more than 256 slots) run ``_ring_buddy_assign_wide_meta_kernel``. On every rank of 8, 33..256 rows (8 / 16 / 32-token
tiles), three routing shapes, the count rule and ``tep8_tile_placement``'s rule, and ``prerouted_p2t_spread_pad`` off and on:

* the ids, BF16 weights, stats, ``nnc`` / ``tnp``, the ``nnc`` CTAs' ``c2b`` / ``c2m`` and which slots are this rank's
  (``e2p >= 0``) equal the served program's bit for bit;
* every expert's set of rows (the tokens of its CTAs) is the same; only an expert's row order may differ (CTA atomics in
  both programs), and no expert output depends on it (rows are independent in FC1 / FC2);
* with the spread fill, ``p2t[:tnp]`` is exactly: every slot's row -> its token, every other row -> row % rows;
* the first wide call logs ``M_RB_WIDE_META_ARMED`` once per process; calls below MIN_ROWS keep the served program.
"""

import importlib

import pytest
import torch

try:  # registers the trtllm ops before anything below reads them
    import tensorrt_llm  # noqa: F401
except ImportError:
    pass

_TARGET = (
    "tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open."
    "muse_spark_open_816b_a42b_nvfp4__sm_107__tep"
)


def _supported() -> bool:
    # Both table programs (narrow and wide-META) are Triton (PDL via griddepcontrol) with no arch-pinned code:
    # any SM100-family GPU runs them, so the GB300 (sm_103) stage covers this file as well as a VR (sm_107) one.
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


pytestmark = pytest.mark.skipif(
    not _supported(), reason="the ring-buddy table programs are tested on SM100f"
)

EXPERTS, TOP_K = 256, 8
ROWS = [33, 41, 48, 63, 64, 65, 72, 96, 120, 128, 129, 160, 192, 224, 256]


def _module(name: str):
    return importlib.import_module(f"{_TARGET}.{name}")


def _routing(rows: int, seed: int, kind: str):
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        sc = torch.rand(rows, EXPERTS, generator=g)
    elif kind == "hot":
        sc = torch.rand(rows, EXPERTS, generator=g) + (torch.rand(EXPERTS, generator=g) ** 6) * 3
    else:  # two neighbouring blocks favoured
        bias = torch.zeros(EXPERTS)
        bias[32:96] = 0.7
        sc = torch.rand(rows, EXPERTS, generator=g) + bias
    sel = sc.topk(TOP_K, dim=1).indices.to(torch.int32).contiguous().cuda()
    w = torch.softmax(torch.rand(rows, TOP_K, generator=g), -1).float().contiguous().cuda()
    return sel, w


def _call(rba, rb, sel, w, rank, wide, tilew, spread):
    try:
        rba.configure(
            tile_placement=tilew,
            tile_min_rows=33,
            tile_max_rows=256,
            p2t_spread_pad=spread,
            wide_meta_min_rows=33 if wide else 0,
        )
        out = rba.ring_buddy_assign(
            sel, w, rank, True, None, ranks=8, meta_tile=rb._prerouted_tile(sel.shape[0])
        )
    finally:
        rba.configure()
    torch.cuda.synchronize()
    return out


def _row_sets(meta):
    nnc, tile = int(meta["nnc"][0]), int(meta["tile"])
    p2t, c2b, c2m = meta["p2t"].cpu(), meta["c2b"][:nnc].cpu(), meta["c2m"][:nnc].cpu()
    sets = {}
    for c in range(nnc):
        sets.setdefault(int(c2b[c]), []).extend(p2t[c * tile : int(c2m[c])].tolist())
    return {e: sorted(v) for e, v in sets.items()}


def _spread_exact(meta, rows):
    tnp = int(meta["tnp"][0])
    e2p = meta["e2p"].reshape(-1)
    slots = torch.nonzero(e2p >= 0).flatten()
    want = torch.arange(tnp, device="cuda", dtype=torch.int32) % rows
    want[e2p[slots].long()] = (slots // TOP_K).to(torch.int32)
    return bool(torch.equal(meta["p2t"][:tnp], want))


@pytest.mark.parametrize("spread", [False, True])
@pytest.mark.parametrize("tilew", [False, True])
@pytest.mark.parametrize("rows", ROWS)
def test_the_wide_meta_tables_equal_the_served_program(rows, tilew, spread):
    rba = _module("ops.moe.ring_buddy_assign")
    rb = _module("kernels.replicated_experts.ring_buddy")
    if rows * TOP_K > rba.MAX_SLOTS:
        pytest.skip(f"{rows} rows exceed the table writer's {rba.MAX_SLOTS} slots")
    for kind in ("uniform", "hot", "block"):
        sel, w = _routing(rows, 11000 + 7 * rows + len(kind), kind)
        for rank in range(8):
            la, wa, sa, ma = _call(rba, rb, sel, w, rank, False, tilew, spread)
            lb, wb, sb, mb = _call(rba, rb, sel, w, rank, True, tilew, spread)
            key = (rows, kind, rank)
            assert torch.equal(la, lb) and torch.equal(sa, sb), key
            assert torch.equal(wa.view(torch.int16), wb.view(torch.int16)), key
            nnc = int(ma["nnc"][0])
            assert torch.equal(ma["nnc"], mb["nnc"]) and torch.equal(ma["tnp"], mb["tnp"]), key
            assert torch.equal(ma["c2b"][:nnc], mb["c2b"][:nnc]), key
            assert torch.equal(ma["c2m"][:nnc], mb["c2m"][:nnc]), key
            assert torch.equal(ma["e2p"] >= 0, mb["e2p"] >= 0), key
            assert _row_sets(ma) == _row_sets(mb), key
            if spread:
                assert _spread_exact(ma, rows) and _spread_exact(mb, rows), key


def test_the_first_wide_call_logs_the_armed_line_once(monkeypatch):
    """One ``M_RB_WIDE_META_ARMED`` line per process, at the first wide call, naming the rank; none from the calls
    below MIN_ROWS (which keep the served program) or while the lever is off."""
    from tensorrt_llm.logger import logger

    rba = _module("ops.moe.ring_buddy_assign")
    rb = _module("kernels.replicated_experts.ring_buddy")
    lines = []
    monkeypatch.setattr(logger, "info", lambda msg, *a, **k: lines.append(str(msg)))
    monkeypatch.setattr(rba, "_WIDE_META_ARMED", [False])
    sel, w = _routing(96, 5, "uniform")
    _call(rba, rb, sel, w, 2, False, True, True)
    assert not [x for x in lines if rba.WIDE_META_ARMED_LINE in x]
    try:
        rba.configure(wide_meta_min_rows=65)
        small, ws = _routing(48, 6, "uniform")  # below MIN_ROWS: the served program
        rba.ring_buddy_assign(small, ws, 2, True, None, ranks=8, meta_tile=rb._prerouted_tile(48))
        torch.cuda.synchronize()
        assert not [x for x in lines if rba.WIDE_META_ARMED_LINE in x]
        for rows in (96, 160):
            sel, w = _routing(rows, rows, "hot")
            rba.ring_buddy_assign(
                sel, w, 2, True, None, ranks=8, meta_tile=rb._prerouted_tile(rows)
            )
        torch.cuda.synchronize()
    finally:
        rba.configure()
    armed = [x for x in lines if rba.WIDE_META_ARMED_LINE in x]
    assert rba.WIDE_META_ARMED_LINE == "M_RB_WIDE_META_ARMED"
    assert len(armed) == 1 and "rank 2" in armed[0] and "96 rows" in armed[0], armed
