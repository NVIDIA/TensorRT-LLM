# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_SPEC_PAD_ONEHOT_ASYNC: the padding requests' one-hot draft-prob rows without a host synchronization.

``SpecMetadata.write_padding_onehot_draft_probs`` runs in the input preparation of a step for the generation requests
that enter it with no draft tokens. Its slot ids were uploaded with ``torch.tensor(list, device=cuda)``, a pageable copy
that synchronizes the current stream: under the overlap scheduler the host waited there for the forward step already
queued. With the switch the upload is pinned and non-blocking; the rows written and their values are the same.
"""

import types

import pytest
import torch

from tensorrt_llm._torch.speculative import interface

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def _meta(last_dim: int, vocab: int = 64) -> types.SimpleNamespace:
    g = torch.Generator(device="cuda").manual_seed(1234)
    return types.SimpleNamespace(
        use_rejection_sampling=True,
        draft_probs=torch.rand((6, 7, vocab), generator=g, device="cuda"),
        draft_probs_last_dim=last_dim,
        draft_probs_vocab_size=vocab,
    )


def _write(monkeypatch, async_on: bool, meta, slots, draft_len) -> None:
    monkeypatch.setattr(interface, "_PAD_ONEHOT_ASYNC", async_on)
    interface.SpecMetadata.write_padding_onehot_draft_probs(meta, slots, draft_len)


@pytest.mark.parametrize("last_dim", [0, 48])
@pytest.mark.parametrize("slots,draft_len", [([1, 4], 5), ([0], 7), ([5, 2, 3], 1)])
def test_async_upload_writes_the_same_bytes(monkeypatch, last_dim, slots, draft_len) -> None:
    ref, new = _meta(last_dim), _meta(last_dim)
    _write(monkeypatch, False, ref, slots, draft_len)
    _write(monkeypatch, True, new, slots, draft_len)
    torch.cuda.synchronize()

    assert torch.equal(ref.draft_probs.view(torch.int32), new.draft_probs.view(torch.int32))
    # the rows are the legal one-hot placeholder over the published width
    width = last_dim or 64
    rows = new.draft_probs[slots, :draft_len, :width]
    assert torch.all(rows[..., 0] == 1.0) and torch.all(rows[..., 1:] == 0.0)


def test_async_upload_enqueues_without_a_stream_synchronization(monkeypatch) -> None:
    """Under the sync debug mode a synchronizing CUDA call raises: the old upload does, the new one does not."""
    meta = _meta(0)
    monkeypatch.setattr(
        interface, "_ONEHOT_INDEXED_PUT", True
    )  # the old upload (the default is index_fill_ now)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _write(monkeypatch, True, meta, [1, 2], 3)
        with pytest.raises(RuntimeError):
            _write(monkeypatch, False, meta, [1, 2], 3)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


def test_no_padding_requests_touch_nothing(monkeypatch) -> None:
    meta = _meta(0)
    before = meta.draft_probs.clone()
    for async_on in (False, True):
        _write(monkeypatch, async_on, meta, [], 7)
    torch.cuda.synchronize()
    assert torch.equal(before, meta.draft_probs)
