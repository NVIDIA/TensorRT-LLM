# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the FGS edge table (``fgs.install``): windows on and off, slot gating, declared edges."""

import threading

import pytest

pytest.importorskip("cutlass")

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_mxfp4__sm_107__dep16 import (  # noqa: E402
    fgs,
)

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    for name in (
        "_edge_windows",
        "_owned",
        "MIN_ROWS",
        "MAX_ROWS",
        "MLA_MIN_ROWS",
        "MLA_MAX_ROWS",
    ):
        monkeypatch.setattr(fgs, name, getattr(fgs, name))
    monkeypatch.setattr(fgs, "_declared", {})
    monkeypatch.setattr(fgs, "_rows", {})
    monkeypatch.setattr(fgs, "_declared_windows", {})
    monkeypatch.setattr(fgs, "_counter_words", {})
    monkeypatch.setattr(fgs, "_local", threading.local())
    yield


def test_on_windows_are_the_decode_table():
    fgs.install(True)
    assert fgs.chain() and fgs.slots()
    assert (fgs.MIN_ROWS, fgs.MAX_ROWS) == (8, 64)
    assert (fgs.MLA_MIN_ROWS, fgs.MLA_MAX_ROWS) == (1, 64)
    for edge in ("kda.x_norm", "kda.qkvg", "kda.bfa", "kda.g", "kda.core_o"):
        assert not fgs.on(edge, 7) and fgs.on(edge, 8) and fgs.on(edge, 64) and not fgs.on(edge, 65)
    assert not any(fgs.on("kda.attn_o", rows) for rows in range(1, 129))
    assert fgs.on("mla.chain", 1) and fgs.on("mla.chain", 64) and not fgs.on("mla.chain", 65)
    assert fgs.on("mla.attn_o", 16) and not fgs.on("mla.attn_o", 17)
    for edge in ("moe.recv_norm", "moe.fc1_fc2"):
        assert fgs.on(edge, 1) and fgs.on(edge, 128) and not fgs.on(edge, 129)
    assert fgs.on("moe.mix_latent", 64) and not fgs.on("moe.mix_latent", 65)
    assert fgs.moe_edge_names() == frozenset({"recv_norm", "fc1_fc2", "mix_latent"})
    assert fgs.moe_on("fc1_fc2", 128) and not fgs.moe_on("mix_latent", 128)
    assert fgs.span(fgs.KDA_EDGES) == (8, 64)
    assert fgs.span(("mla.chain", "mla.attn_o")) == (1, 64)


def test_off_runs_no_edge():
    fgs.install(True)
    fgs.install(False)
    assert not fgs.chain() and not fgs.slots()
    assert fgs.MIN_ROWS > fgs.MAX_ROWS and fgs.MLA_MIN_ROWS > fgs.MLA_MAX_ROWS
    assert not any(fgs.on(edge, rows) for edge in fgs.DEFAULT_EDGES for rows in range(1, 129))
    assert fgs.moe_edge_names() is None
    assert not fgs.producer_early(16) and not fgs.producer_early()
    fgs.declare("kda.x_norm", 7168, 0)
    fgs.declare_counters("moe.counts", 64, 0)
    assert not fgs._declared and not fgs._counter_words
    with fgs.model_scope(rows=16):
        assert fgs.acquire("kda.x_norm", 16) is None
        assert fgs.acquire_counters("moe.counts", 16, 64) is None
    assert not getattr(fgs._local, "live", None)


def test_slot_gating():
    fgs.install(True)
    assert fgs.slot_allowed("kda.qkvg", 8) and not fgs.slot_allowed("kda.qkvg", 4)
    assert not fgs.slot_allowed("kda.attn_o", 16)
    assert fgs.slot_allowed("mla.q", 1) and not fgs.slot_allowed("mla.q", 65)
    assert fgs.slot_allowed("mla.attn_o", 16) and not fgs.slot_allowed("mla.attn_o", 32)
    assert fgs.slot_allowed("mla.gated", 64)
    # MoE slots are gated by edge name in the MoE block, test slots are never gated.
    assert fgs.slot_allowed("moe.mix", 1000) and fgs.slot_allowed("test.x", 1)


def test_producer_early_and_lamport_window():
    fgs.install(True)
    assert [fgs.producer_early(rows) for rows in (7, 8, 64, 65)] == [False, True, True, False]
    assert fgs.producer_early()
    assert fgs.lamport_window() == (16, 16)


def test_declare_merges_layers_and_windows():
    fgs.install(True)
    for layer in (3, 5, 3):
        fgs.declare("kda.x_norm", 7168, layer)
    fgs.declare("mla.q", 18432, 1, max_rows=fgs.MLA_MAX_ROWS, min_rows=fgs.MLA_MIN_ROWS)
    fgs.declare("moe.wide", 7168, 2, max_rows=128)
    fgs.declare_counters("moe.counts", 32, 2)
    fgs.declare_counters("moe.counts", 64, 4)
    assert fgs._declared["kda.x_norm"] == (7168, {3, 5})
    assert fgs._declared_windows["kda.x_norm"] == (8, 64)
    assert fgs._declared_windows["mla.q"] == (1, 64)
    assert fgs._rows == {"moe.wide": 128}
    assert fgs._counter_words == {"moe.counts": 64}
    assert fgs._declared["moe.counts"] == (1, {2, 4})


def test_acquire_refuses_outside_window_and_scope():
    fgs.install(True)
    fgs.declare("kda.x_norm", 7168, 0)
    assert fgs.acquire("kda.x_norm", 4) is None
    assert fgs.acquire("kda.x_norm", 16) is None, "no open model_scope"
    assert fgs.acquire("kda.attn_o", 16) is None
