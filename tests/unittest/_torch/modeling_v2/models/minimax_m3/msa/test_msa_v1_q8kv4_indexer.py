# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side contracts of the MSA-v1 Q8KV4 decode indexer stack over NVFP4 index-K: the page split, the kernel source
edits, the target opt-ins and the metadata's plan staging gate."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.kernels import (
    m31_msa_indexer_v2,
    m31_tp2_msa_fused,
    msa_fused_select,
    msa_v1_indexer,
)

pytestmark = pytest.mark.cpu_only


def test_split_nvfp4_index_k_views_the_page_layout() -> None:
    """Token t's E2M1 bytes sit at t * 64 and its E4M3 scales at 8192 + t * 8 of each page; both views share the
    pool's storage and page stride."""
    pages = 3
    raw = torch.randint(0, 256, (pages, 1, 128, 72), dtype=torch.uint8)
    data, scale = msa_v1_indexer.split_nvfp4_index_k(raw)
    assert tuple(data.shape) == (pages, 128, 64)
    assert tuple(scale.shape) == (pages, 128, 8)
    assert scale.dtype == torch.float8_e4m3fn
    flat = raw.view(pages, -1)
    assert torch.equal(data, flat[:, :8192].view(pages, 128, 64))
    assert torch.equal(scale.view(torch.uint8), flat[:, 8192:].view(pages, 128, 8))
    assert data.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert data.stride(0) == scale.stride(0) == raw.stride(0)


@pytest.mark.parametrize(
    "raw",
    [
        torch.zeros((2, 1, 128, 128), dtype=torch.uint8),
        torch.zeros((2, 1, 128, 72), dtype=torch.int8),
        torch.zeros((2, 128, 1, 72), dtype=torch.uint8),
    ],
)
def test_split_nvfp4_index_k_rejects_other_views(raw) -> None:
    with pytest.raises(ValueError):
        msa_v1_indexer.split_nvfp4_index_k(raw)


def test_apply_edits_requires_each_anchor_once() -> None:
    edits = (("a.hpp", "int x = 0;", "int x = 1;"),)
    assert m31_msa_indexer_v2.apply_edits({"a.hpp": "int x = 0;\n"}, edits) == {
        "a.hpp": "int x = 1;\n"
    }
    with pytest.raises(RuntimeError):
        m31_msa_indexer_v2.apply_edits({"a.hpp": "int y = 0;\n"}, edits)
    with pytest.raises(RuntimeError):
        m31_msa_indexer_v2.apply_edits({"a.hpp": "int x = 0;\nint x = 0;\n"}, edits)
    with pytest.raises(RuntimeError):
        m31_msa_indexer_v2.apply_edits({}, edits)


def test_kernel_edit_tables_are_well_formed() -> None:
    """Every build's edits name a csrc file and change its anchor; each build has its own namespace."""
    builds = (
        m31_msa_indexer_v2._EDITS,
        m31_msa_indexer_v2._QPOLL_EDITS,
        m31_msa_indexer_v2._EARLY_Q_EDITS,
        m31_msa_indexer_v2._MAXIMA_DBUF_EDITS,
    )
    for edits in builds:
        assert edits
        for path, old, new in edits:
            assert path.startswith(("api/", "include/"))
            assert old and old != new
    namespaces = {
        m31_msa_indexer_v2._NAMESPACE_NEW,
        m31_msa_indexer_v2._QPOLL_NAMESPACE,
        m31_msa_indexer_v2._EARLY_Q_NAMESPACE,
        m31_msa_indexer_v2._MAXIMA_DBUF_NAMESPACE,
    }
    assert len(namespaces) == 4


def test_qpoll_build_is_target_armed(monkeypatch) -> None:
    """No target armed: the plain low-latency build. Armed: the polling build with its refinements as asked."""
    state = dict(m31_msa_indexer_v2._QPOLL, armed=False, early_q=False, maxima_dbuf=False)
    monkeypatch.setattr(m31_msa_indexer_v2, "_QPOLL", state)
    assert not m31_msa_indexer_v2.qpoll_requested()
    assert m31_msa_indexer_v2._variant(False, False)[1] == m31_msa_indexer_v2._NAMESPACE_NEW

    assert m31_msa_indexer_v2.arm_qpoll_default()
    assert m31_msa_indexer_v2.qpoll_requested()
    assert m31_msa_indexer_v2.early_q_requested()
    assert m31_msa_indexer_v2.maxima_dbuf_requested()
    assert m31_msa_indexer_v2._variant(True, True)[1] == m31_msa_indexer_v2._MAXIMA_DBUF_NAMESPACE

    m31_msa_indexer_v2.arm_qpoll_default(early_q=False, maxima_dbuf=True)
    assert not m31_msa_indexer_v2.early_q_requested()
    assert not m31_msa_indexer_v2.maxima_dbuf_requested()
    assert m31_msa_indexer_v2._variant(True, False)[1] == m31_msa_indexer_v2._QPOLL_NAMESPACE


def test_token_major_tables_register_by_address() -> None:
    table = msa_fused_select.new_table(8, 2, torch.device("cpu"))
    assert tuple(table.shape) == (8, 2, 16)
    assert bool((table == -1).all())
    assert m31_tp2_msa_fused.registered_table(table) is table
    assert m31_tp2_msa_fused.registered_table(table.view(16, 16)) is None
    assert msa_fused_select.registered_table(torch.full((8, 2, 16), -1, dtype=torch.int32)) is None
    assert m31_tp2_msa_fused.select_waits_on_grid()


def test_decode_plans_stage_only_after_a_target_arms_them(monkeypatch) -> None:
    """With NVFP4 index-K and a generation span, the metadata stages no Q8KV4 plan until a target arms the plans."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.msa.msa_backend import (
        MiniMaxM31MsaSparseAttentionMetadata,
        MsaDecodeSpan,
    )

    monkeypatch.setitem(msa_v1_indexer._ARMED, "decode_plans", False)
    metadata = SimpleNamespace(
        _msa_decode_span=MsaDecodeSpan(row_first=0, query_len=8),
        kv_cache_manager=SimpleNamespace(indexer_kv_dtype="nvfp4"),
        _msa_q8kv4_plan=None,
    )
    metadata._msa_index_k_is_nvfp4 = lambda: True
    MiniMaxM31MsaSparseAttentionMetadata._stage_nvfp4_decode_plan(metadata, 4)
    assert metadata._msa_q8kv4_plan is None
    assert not msa_v1_indexer.decode_plans_armed()
