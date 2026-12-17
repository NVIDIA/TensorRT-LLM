# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA-graph padding rows of one-model rejection sampling.

With ``set_cheap_padding_rows(True)`` padding rows get a one-hot logits row and ``_uniform_padding_probs`` restores,
after the filters, the uniform probs zeroed logits give; real rows are untouched. A target may also install
``set_padding_rows_fill_override``, which must equal the stock fills bit for bit .
"""

import types

import pytest
import torch

from tensorrt_llm._torch.speculative import interface
from tensorrt_llm._torch.speculative.interface import SpecWorkerBase

DUMMY_ROW = 9

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def cheap_rows(monkeypatch):
    monkeypatch.setattr(interface, "_CHEAP_PADDING_ROWS", True)
    monkeypatch.setattr(interface, "_PADDING_FILL_OVERRIDE", None)


def _meta(slot_ids):
    return types.SimpleNamespace(
        batch_slot_ids=torch.tensor(slot_ids, dtype=torch.long),
        dummy_slot_row=DUMMY_ROW,
        is_ragged_verify=False,
        verify_lens=None,
        total_verify_tokens=None,
    )


def _zeroed_padding(x, meta, rows_per_request):
    """Reference: padding rows zeroed, as uniform probs come from."""
    mask = SpecWorkerBase._padding_row_mask(
        meta, x.shape[0], 0, len(meta.batch_slot_ids), rows_per_request
    )
    return x.masked_fill(mask.unsqueeze(-1), 0.0)


def test_off_the_rows_are_only_zeroed():
    interface.set_cheap_padding_rows(False)
    assert interface._CHEAP_PADDING_ROWS is False
    torch.manual_seed(0)
    logits = torch.randn(6, 11)
    meta = _meta([0, 1, DUMMY_ROW])
    out = SpecWorkerBase._zero_padding_rows(logits, meta, 0, 3, 2)
    assert torch.equal(out[:4], logits[:4])
    assert torch.equal(out[4:], torch.zeros(2, 11))
    probs = torch.softmax(torch.randn(6, 11), -1)
    original = probs.clone()
    assert torch.equal(SpecWorkerBase._uniform_padding_probs(probs, meta, 0, 3, 2), original)


def test_cheap_pad_matches_zeroed_logits_probs():
    torch.manual_seed(0)
    logits = torch.randn(9, 37)
    temperatures = torch.tensor([0.7] * 6 + [1.0e-5] * 3)
    meta = _meta([0, 1, DUMMY_ROW])

    off = torch.softmax(_zeroed_padding(logits, meta, 3) / temperatures[:, None], -1)
    masked = SpecWorkerBase._zero_padding_rows(logits, meta, 0, 3, 3)
    assert torch.equal(masked[:6], logits[:6])
    assert (masked[6:, 0] == interface._PADDING_ONEHOT_LOGIT).all()
    assert (masked[6:, 1:] == 0).all()
    probs = torch.softmax(masked / temperatures[:, None], -1)
    on = SpecWorkerBase._uniform_padding_probs(probs, meta, 0, 3, 3)
    assert torch.equal(on[:6], off[:6])
    torch.testing.assert_close(on[6:], off[6:], rtol=0, atol=1e-7)
