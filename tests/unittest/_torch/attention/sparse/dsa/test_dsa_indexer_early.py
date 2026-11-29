# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The early DSA Top-K hand-off (MLA._dsa_indexer_early): the backend returns indices the MLA module predicted
ahead of the attention call for generation-only calls and predicts itself otherwise."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.interface import (
    AttentionForwardArgs,
    AttentionInputType,
)
from tensorrt_llm._torch.attention.backends.sparse.dsa import DSABackendForwardArgs
from tensorrt_llm._torch.attention.backends.sparse.dsa.backend import DSATrtllmAttention


class _Indexer:
    def __init__(self):
        self.calls = 0

    def forward_from_projected(self, metadata, q, intermediates, is_generation=None):
        self.calls += 1
        raise RuntimeError("predicted although precomputed indices were handed over")


def test_precomputed_indices_short_circuit_generation():
    indices = torch.arange(12, dtype=torch.int32).view(3, 4)
    args = DSABackendForwardArgs(indexer_intermediates=[], precomputed_attn_indices=indices)
    backend = SimpleNamespace(indexer=_Indexer())
    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.generation_only, sparse_backend_args=args
    )
    metadata = SimpleNamespace(num_ctx_tokens=0, num_tokens=3, shared_topk_indices=None)
    got, offsets = DSATrtllmAttention.sparse_attn_predict(
        backend, torch.empty(3, 8), None, metadata, forward_args
    )
    assert got is indices and offsets is None
    assert backend.indexer.calls == 0


def test_precomputed_indices_ignored_outside_generation():
    args = DSABackendForwardArgs(
        indexer_intermediates=[], precomputed_attn_indices=torch.zeros(2, 4, dtype=torch.int32)
    )
    backend = SimpleNamespace(indexer=_Indexer())
    forward_args = AttentionForwardArgs(
        attention_input_type=AttentionInputType.context_only, sparse_backend_args=args
    )
    metadata = SimpleNamespace(num_ctx_tokens=2, num_tokens=2, shared_topk_indices=None)
    with pytest.raises(RuntimeError, match="predicted"):
        DSATrtllmAttention.sparse_attn_predict(
            backend, torch.empty(2, 8), None, metadata, forward_args
        )


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _deferring_mla(pending=None):
    """The attributes ``MLA._start_sparse_indexer_early`` and ``MLA._launch_deferred_mla_q`` read."""
    return SimpleNamespace(
        _dsa_indexer_early=True,
        aux_stream=torch.cuda.Stream(),
        _indexer_early_events=[torch.cuda.Event(), torch.cuda.Event()],
        _deferred_mla_q=pending,
        _indexer_scored_event=torch.cuda.Event(),
        _indexer_scored_recorded=False,
    )


@needs_cuda
@pytest.mark.parametrize("scored", [False, True])
def test_launch_deferred_mla_q(scored):
    """The pending projection is launched once, behind the indexer's event when it was recorded."""
    from tensorrt_llm._torch.attention.mla import MLA

    dev = torch.device("cuda")
    torch.manual_seed(3)
    qr = torch.randn(6, 96, device=dev).to(torch.bfloat16)
    weight = torch.randn(256, 96, device=dev).to(torch.bfloat16)
    out = torch.zeros(6, 192, dtype=torch.bfloat16, device=dev)
    mla = _deferring_mla((qr, weight[:192], out))
    if scored:
        mla._indexer_scored_event.record()
        mla._indexer_scored_recorded = True
    MLA._launch_deferred_mla_q(mla)
    assert mla._deferred_mla_q is None and mla._indexer_scored_recorded is False
    want = torch.nn.functional.linear(qr, weight[:192])
    assert torch.equal(out.view(torch.uint8), want.view(torch.uint8))
    out.zero_()
    MLA._launch_deferred_mla_q(mla)
    torch.cuda.synchronize()
    assert not out.any()


@needs_cuda
@pytest.mark.parametrize("deferred,indexer_records", [(True, True), (True, False), (False, False)])
def test_early_indexer_takes_the_scored_event(deferred, indexer_records):
    """With a pending MLA query the early indexer is handed the event to record behind its score kernel; the
    module notes whether it was recorded and never leaves the event on the metadata."""
    from tensorrt_llm._torch.attention.mla import MLA

    indices = torch.zeros(2, 4, dtype=torch.int32, device="cuda")
    pending = (None, None, None) if deferred else None
    mla = _deferring_mla(pending)
    seen = []

    def predict_early(q, metadata, args):
        event = getattr(metadata, "dsa_scored_event", None)
        seen.append(event)
        if event is not None and indexer_records:
            event.record()
            metadata.dsa_scored_event = None
        return indices

    mla.mqa = SimpleNamespace(sparse_attn_predict_early=predict_early)
    metadata = SimpleNamespace()
    args = DSABackendForwardArgs(indexer_intermediates=[])
    forked = MLA._start_sparse_indexer_early(
        mla, torch.empty(2, 8, device="cuda"), metadata, {"sparse_backend_args": args}
    )
    assert forked and args.precomputed_attn_indices is indices
    assert seen == [mla._indexer_scored_event if deferred else None]
    assert mla._indexer_scored_recorded is (deferred and indexer_records)
    assert getattr(metadata, "dsa_scored_event", None) is None
