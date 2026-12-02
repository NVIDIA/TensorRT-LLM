# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tp2 (Rubin) decode target's fast-path table (``modeling.py``): every shape a fast path covers is one its op's
cells certify, and the selections that would run a shape no cell certifies (or a stale head copy) are refused.

Which fast path a shape takes is a performance choice (a declined or uncovered shape falls back to the generic path),
so it is not tested here.

CPU only: nothing here launches a kernel.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling as dispatch,
)
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops import (  # noqa: E501
    m3_draft_step as draft_step_kernel,
)


@pytest.fixture(autouse=True)
def _policy():
    """Every test starts outside require mode with nothing logged, and leaves it so."""
    dispatch.set_require(False)
    dispatch.reset_logged()
    yield
    dispatch.set_require(False)
    dispatch.reset_logged()


@pytest.mark.parametrize("fast_path", dispatch.FAST_PATHS, ids=lambda r: r.path)
def test_every_covered_shape_is_a_certified_cell(fast_path) -> None:
    uncertified = fast_path.keys - fast_path.certified()
    assert not uncertified, (
        f"{fast_path.path} covers {sorted(uncertified, key=str)} but "
        f"{type(fast_path.entry).__name__}.CELLS certifies none of them: add a cell or narrow the range"
    )


def test_an_index_score_cell_of_another_schedule_certifies_nothing() -> None:
    spec = dict(seq_lens=(165521,), qlen=4, heads=2, split_k=512, early=True)
    assert tuple(dispatch.INDEX_SCORE.certifies(spec)) == ()
    assert tuple(dispatch.INDEX_SCORE.certifies(dict(spec, split_k=1536, heads=1))) == ()
    assert tuple(dispatch.INDEX_SCORE.certifies(dict(spec, split_k=1536))) == (1,)


def test_the_fullctx_entry_cells_run_at_the_forward_plan_capacity() -> None:
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.ops.attention import (  # noqa: E501
        m3_fullctx_decode as entry,
    )

    assert entry.MAX_KV_LEN == dispatch.FULLCTX_DECODE_MAX_KV_LEN


def test_the_draft_head_copy_is_idempotent_and_keeps_replaced_copies(monkeypatch) -> None:
    """A repeated cache_derived_state with an unchanged head weight keeps the built (placed) copy; a changed weight
    rebuilds it and keeps the old copy alive, so a CUDA graph captured earlier never reads unmapped memory."""

    import torch

    built = []

    def fake_prepare(lm_head, tp_rank):
        head = SimpleNamespace(weight=lm_head.weight)
        built.append(head)
        return head

    monkeypatch.setattr(draft_step_kernel, "prepare_head", fake_prepare)
    worker = object.__new__(dispatch.M3Eagle3Worker)
    worker.handles = None
    worker._replaced_draft_heads = []
    worker.mapping = SimpleNamespace(tp_rank=0)
    model = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.zeros(4, 4)))

    def build():
        head, version = worker._draft_head(model)
        worker.handles = SimpleNamespace(head=head, head_version=version)
        return head

    first = build()
    assert len(built) == 1
    assert build() is first and len(built) == 1
    model.lm_head.weight.add_(1.0)  # new values: version bump
    assert build() is built[1] and len(built) == 2
    assert worker._replaced_draft_heads == [first]
