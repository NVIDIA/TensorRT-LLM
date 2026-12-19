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
    monkeypatch.setattr(fgs, "_local", threading.local())
    yield


def test_off_runs_no_edge():
    fgs.install(True)
    fgs.install(False)
    assert not fgs.chain() and not fgs.slots()
    assert fgs.MIN_ROWS > fgs.MAX_ROWS and fgs.MLA_MIN_ROWS > fgs.MLA_MAX_ROWS
    assert not any(fgs.on(edge, rows) for edge in fgs.DEFAULT_EDGES for rows in range(1, 129))
    assert fgs.moe_edge_names() is None
    assert not fgs.producer_early(16) and not fgs.producer_early()
    fgs.declare("kda.x_norm", 7168, 0)
    assert not fgs._declared
    with fgs.model_scope(rows=16):
        assert fgs.acquire("kda.x_norm", 16) is None


def test_slot_gating():
    fgs.install(True)
    assert fgs.slot_allowed("kda.qkvg", 8) and not fgs.slot_allowed("kda.qkvg", 4)
    assert fgs.slot_allowed("mla.q", 1) and not fgs.slot_allowed("mla.q", 65)
    assert fgs.slot_allowed("mla.attn_o", 16) and not fgs.slot_allowed("mla.attn_o", 32)
    assert fgs.slot_allowed("mla.gated", 64)
    # MoE slots are gated by edge name in the MoE block, test slots are never gated.
    assert fgs.slot_allowed("moe.mix", 1000) and fgs.slot_allowed("test.x", 1)


def test_producer_early():
    fgs.install(True)
    assert [fgs.producer_early(rows) for rows in (7, 8, 64, 65)] == [False, True, True, False]
    assert fgs.producer_early()


def test_declare_merges_layers_and_windows():
    fgs.install(True)
    for layer in (3, 5, 3):
        fgs.declare("kda.x_norm", 7168, layer)
    fgs.declare("mla.q", 18432, 1, max_rows=fgs.MLA_MAX_ROWS, min_rows=fgs.MLA_MIN_ROWS)
    fgs.declare("moe.wide", 7168, 2, max_rows=128)
    assert fgs._declared["kda.x_norm"] == (7168, {3, 5})
    assert fgs._declared_windows["kda.x_norm"] == (8, 64)
    assert fgs._declared_windows["mla.q"] == (1, 64)
    assert fgs._rows == {"moe.wide": 128}


def test_acquire_refuses_outside_window_and_scope():
    fgs.install(True)
    fgs.declare("kda.x_norm", 7168, 0)
    assert fgs.acquire("kda.x_norm", 4) is None
    assert fgs.acquire("kda.x_norm", 16) is None, "no open model_scope"
