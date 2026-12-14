# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for window-only DFlash capture projection planning."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata, DFlashWorker


def _make_metadata(
    max_num_tokens: int,
    hidden_size: int,
    out_features: int,
    layers: list[int],
) -> DFlashSpecMetadata:
    md = DFlashSpecMetadata.__new__(DFlashSpecMetadata)
    md.max_num_tokens = max_num_tokens
    md.project_captures = True
    md.layers_to_capture = list(layers)
    md.num_capture_layers = len(layers)
    md._capture_layer_set = frozenset(layers)
    md._layer_to_idx = {lid: i for i, lid in enumerate(layers)}
    md._capture_projection = [
        torch.randn(out_features, hidden_size, dtype=torch.float32) for _ in layers
    ]
    md.projected_captures = torch.empty((max_num_tokens, out_features), dtype=torch.float32)
    md.batch_indices_cuda = torch.empty((8,), dtype=torch.int32)
    md._capture_window_plan = None
    return md


def _make_worker(window: int | None, retention: int | None) -> DFlashWorker:
    worker = DFlashWorker.__new__(DFlashWorker)
    worker._history_window = window
    worker._history_retention = retention
    return worker


def _cpu_addmm(
    inp: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1,
    alpha: float = 1,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPU-compatible stand-in for CUDA-only ``torch.addmm(..., out_dtype=...)``."""
    prod = (mat1.to(torch.float32) @ mat2.to(torch.float32)) * alpha
    res = prod if beta == 0 else inp.to(torch.float32) * beta + prod
    if out_dtype is not None:
        res = res.to(out_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


@pytest.mark.cpu_only
def test_plan_capture_window_single_and_multi_request_equivalence(monkeypatch):
    monkeypatch.setattr(torch, "addmm", _cpu_addmm)
    torch.manual_seed(0)
    hidden, out_dim = 16, 12
    layers = [2, 5]
    retention = 4

    # 1. Single long request: single_slice fast path (no index_select).
    seq_lens = [10]
    total = sum(seq_lens)
    md_full = _make_metadata(total, hidden, out_dim, layers)
    md_win = _make_metadata(total, hidden, out_dim, layers)
    md_win._capture_projection = [b.clone() for b in md_full._capture_projection]

    worker = _make_worker(window=retention, retention=retention)
    attn_md = SimpleNamespace(
        is_cuda_graph=False,
        num_generations=0,
        num_contexts=len(seq_lens),
        num_ctx_tokens=total,
        _seq_lens=seq_lens,
    )
    draft_model = SimpleNamespace()
    worker._plan_capture_window(draft_model, md_win, attn_md)
    plan = md_win._capture_window_plan
    assert plan is not None
    assert plan.total_ctx_tokens == 10
    assert plan.total_kept == 4
    assert plan.single_slice == (6, 10)
    assert plan.row_indices_cuda is None
    assert plan.req_slices == [(0, 4)]

    for lid in layers:
        h = torch.randn(total, hidden, dtype=torch.float32)
        r = torch.randn(total, hidden, dtype=torch.float32)
        md_full.maybe_capture_hidden_states(lid, h, r)
        md_win.maybe_capture_hidden_states(lid, h, r)
    full_out = md_full.get_projected_captures(total)
    win_out = md_win.get_projected_captures(total)
    assert win_out.shape == (4, out_dim)
    torch.testing.assert_close(win_out, full_out[6:10])

    # 2. Multi-request batch (one > retention, one <= retention): index_select path.
    seq_lens = [9, 3, 7]
    total = sum(seq_lens)
    md_full = _make_metadata(total, hidden, out_dim, layers)
    md_win = _make_metadata(total, hidden, out_dim, layers)
    md_win._capture_projection = [b.clone() for b in md_full._capture_projection]
    attn_md = SimpleNamespace(
        is_cuda_graph=False,
        num_generations=0,
        num_contexts=len(seq_lens),
        num_ctx_tokens=total,
        _seq_lens=seq_lens,
    )
    worker._plan_capture_window(draft_model, md_win, attn_md)
    plan = md_win._capture_window_plan
    assert plan is not None
    assert plan.total_kept == 4 + 3 + 4
    assert plan.single_slice is None
    assert plan.req_slices == [(0, 4), (4, 3), (7, 4)]

    for lid in layers:
        h = torch.randn(total, hidden, dtype=torch.float32)
        md_full.maybe_capture_hidden_states(lid, h, None)
        md_win.maybe_capture_hidden_states(lid, h, None)
    full_out = md_full.get_projected_captures(total)
    win_out = md_win.get_projected_captures(total)
    expected = torch.cat([full_out[5:9], full_out[9:12], full_out[15:19]], dim=0)
    torch.testing.assert_close(win_out, expected)


@pytest.mark.cpu_only
def test_plan_capture_window_guards():
    md = _make_metadata(16, 8, 8, [1])
    attn_md = SimpleNamespace(
        is_cuda_graph=False,
        num_generations=0,
        num_contexts=1,
        num_ctx_tokens=10,
        _seq_lens=[10],
    )
    worker = _make_worker(window=4, retention=4)

    worker._plan_capture_window(SimpleNamespace(), md, attn_md)
    assert md._capture_window_plan is not None
    worker._plan_capture_window(SimpleNamespace(window_taps=False), md, attn_md)
    assert md._capture_window_plan is None

    # Skipped when draft_model uses CP-sharded capture rows (capture_projection_rows != None).
    cp_draft = SimpleNamespace(capture_projection_rows=lambda max_tok: max_tok // 4)
    worker._plan_capture_window(cp_draft, md, attn_md)
    assert md._capture_window_plan is None

    # Skipped when no sliding history window is configured.
    no_win_worker = _make_worker(window=None, retention=None)
    no_win_worker._plan_capture_window(SimpleNamespace(), md, attn_md)
    assert md._capture_window_plan is None

    # Skipped when chunk fits completely within retention (no compaction savings).
    short_attn = SimpleNamespace(
        is_cuda_graph=False,
        num_generations=0,
        num_contexts=1,
        num_ctx_tokens=4,
        _seq_lens=[4],
    )
    worker._plan_capture_window(SimpleNamespace(), md, short_attn)
    assert md._capture_window_plan is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("residual", [False, True])
def test_padded_capture_uses_the_retained_rows(monkeypatch, residual):
    monkeypatch.setattr(torch, "addmm", _cpu_addmm)
    md = _make_metadata(16, 4, 3, [1])
    md._project_capture_tap = None
    worker = _make_worker(window=4, retention=4)
    attn = SimpleNamespace(
        is_cuda_graph=False, num_generations=0, num_contexts=2, num_ctx_tokens=12, _seq_lens=[9, 3]
    )
    worker._plan_capture_window(SimpleNamespace(), md, attn)
    hidden = torch.arange(64, dtype=torch.float32).reshape(16, 4)
    extra = torch.ones_like(hidden) if residual else None
    md.maybe_capture_hidden_states(1, hidden, extra)
    kept = torch.cat([hidden[5:9], hidden[9:12]])
    if residual:
        kept = kept + 1
    expected = kept @ md._capture_projection[0].t()
    torch.testing.assert_close(md.get_projected_captures(12), expected)
    with pytest.raises(ValueError, match="fewer rows"):
        md.maybe_capture_hidden_states(1, hidden[:10], None)
