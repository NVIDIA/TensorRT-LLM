# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The first generation step uses the final context proposal exactly once."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.engine.runners.decoder.inputs import (
    DecoderInputPreparer,
    HostLists,
)
from tensorrt_llm._torch.speculative.dflash import DFlashWorker
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode

pytestmark = pytest.mark.cpu_only


def _prepare(*, forced=False):
    worker = DFlashWorker.__new__(DFlashWorker)
    torch.nn.Module.__init__(worker)
    worker._ergo_draft = True
    preparer = DecoderInputPreparer.__new__(DecoderInputPreparer)
    preparer.model = SimpleNamespace(spec_worker=worker)
    preparer._config = SimpleNamespace(disable_overlap_scheduler=False)
    preparer._mark_real_drafts = forced
    req = SimpleNamespace(
        py_seq_slot=3, py_request_id=42, is_dummy=False, is_last_context_chunk=True
    )
    scheduled = SimpleNamespace(num_context_requests=1, context_requests=[req])
    host = SimpleNamespace(lists=HostLists(request_ids=[42]))
    metadata = SimpleNamespace(use_rejection_sampling=True)
    return preparer, req, scheduled, host, metadata


def test_first_verify_uses_the_sampled_distribution_without_forcing():
    preparer, req, scheduled, host, metadata = _prepare(forced=True)
    spec = SimpleNamespace(spec_dec_mode=SpeculativeDecodingMode.DSPARK)
    preparer._mark_real_draft_rows(host, scheduled, spec, 8)
    preparer._prepare_context_draft(host, scheduled, metadata, 8)
    metadata.context_draft.width = 8
    step = SimpleNamespace(num_context_requests=0, context_requests=[], generation_requests=[req])
    for forced in (False, True):
        host.lists = HostLists(request_ids=[42], previous_batch_indices=[3], extend_requests=[req])
        preparer._mark_real_draft_rows(host, step, spec, 8)
        preparer._prepare_context_draft(host, step, metadata, 8)
        assert host.lists.real_draft_rows == [forced]
        assert host.lists.draft_prob_lens == [8]
        assert metadata.context_draft is None


@pytest.mark.parametrize("mismatch", ["none", "request", "slot", "previous", "declined"])
def test_unforced_padding_skips_only_the_matching_context_proposal(mismatch):
    preparer, req, scheduled, host, metadata = _prepare()
    preparer._prepare_context_draft(host, scheduled, metadata, 8)
    if mismatch != "declined":
        metadata.context_draft.width = 8
    if mismatch == "request":
        req.py_request_id += 1
    if mismatch == "slot":
        req.py_seq_slot += 1
    step = SimpleNamespace(num_context_requests=0, generation_requests=[req])
    host.lists = HostLists(
        request_ids=[req.py_request_id],
        previous_batch_indices=[4 if mismatch == "previous" else 3],
        padding_gen_slots=[req.py_seq_slot],
    )
    preparer._prepare_context_draft(host, step, metadata, 8)
    assert host.lists.padding_gen_slots == ([] if mismatch == "none" else [req.py_seq_slot])
    assert metadata.context_draft is None
    assert preparer._context_draft is None


def test_only_the_final_real_context_of_an_enabled_worker_can_draft():
    preparer, req, scheduled, host, metadata = _prepare()
    req.is_last_context_chunk = False
    preparer._prepare_context_draft(host, scheduled, metadata, 8)
    assert metadata.context_draft is None
    req.is_last_context_chunk = req.is_dummy = True
    preparer._prepare_context_draft(host, scheduled, metadata, 8)
    assert metadata.context_draft is None
    req.is_dummy = False
    preparer.model.spec_worker._ergo_draft = False
    preparer._prepare_context_draft(host, scheduled, metadata, 8)
    assert metadata.context_draft is None
