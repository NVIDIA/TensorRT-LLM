# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Step-5's model-owned MTP-Eagle worker and vectorized rejection rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.speculative import (
    Step5MtpEagleWorker,
    rejection_rows,
)
from tensorrt_llm.llmapi.llm_args import MTPDecodingConfig

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Step-5 rejection row kernels require Blackwell SM10x",
)


def test_rejection_rows_replay_reads_current_slots():
    """Slots can move between graph replays. The scratch slot can repeat."""
    batch, steps, width, dummy = 4, 3, 1031, 7
    slots = torch.tensor([0, 6, 2, 1], device="cuda")
    store = torch.arange((dummy + 1) * steps * width, device="cuda", dtype=torch.float32)
    store = store.view(dummy + 1, steps, width)
    probs = torch.arange(batch * width, device="cuda", dtype=torch.float32).view(batch, width)
    logits = torch.ones((batch * 4, width), device="cuda", dtype=torch.bfloat16)

    def step():
        gathered = rejection_rows.gather_proposals(store, slots, steps, width)
        masked = rejection_rows.mask_logits(logits, slots, dummy, 4)
        rejection_rows.scatter_proposals(store, slots, 1, probs)
        return gathered, masked

    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gathered, masked = step()

    for ids in ([5, dummy, 0, dummy], [0, 3, 6, 2]):
        slots.copy_(torch.tensor(ids, device="cuda"))
        padded = slots == dummy
        logits.fill_(1)
        logits.view(batch, 4, width)[padded] = float("nan")
        probs[padded] = 0
        before = store.clone()
        expected_store = before.clone()
        for row, slot in enumerate(ids):
            expected_store[slot, 1] = probs[row]
        graph.replay()
        assert torch.equal(gathered, before[slots])
        assert torch.equal(store, expected_store)
        assert torch.equal(masked, logits.masked_fill(padded.repeat_interleave(4)[:, None], 0.0))
        assert torch.equal(logits.isnan().all(dim=1), padded.repeat_interleave(4))

    # Narrow, noncontiguous views must not use a packed-row stride.
    view = store[:, :, :-1]
    assert torch.equal(rejection_rows.gather_proposals(view, slots, 2, width - 1), view[slots, :2])
    expected_store = store.clone()
    expected_store[slots, 2, :-1] = probs[:, :-1]
    rejection_rows.scatter_proposals(view, slots, 2, probs[:, :-1])
    assert torch.equal(store, expected_store)


def test_step5_mtp_worker_advances_layers_and_shared_heads():
    """Each draft step i calls mtp_layers[i] and its untied shared_head."""
    spec = MTPDecodingConfig(max_draft_len=3, use_mtp_vanilla=False)
    worker = Step5MtpEagleWorker(spec, vectorized_rejection_rows=True)
    calls: list[tuple[str, int]] = []

    class _Head:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.mapping_lm_head_tp = f"map_{idx}"

        def __call__(self, *args, **kwargs):
            calls.append(("head", self.idx))
            return self.idx

    class _Layer:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.shared_head = _Head(idx)

        def __call__(self, *args, **kwargs):
            calls.append(("layer", self.idx))
            return torch.empty((1, 4))

    draft = SimpleNamespace(
        embed_tokens=object(),
        lm_head=object(),
        logits_processor=object(),
        mtp_layers=[_Layer(0), _Layer(1), _Layer(2)],
    )
    worker.set_draft_model(draft)
    assert worker._fused_draft_lm_head(draft) is None
    proxy = worker._step_draft_proxy
    assert proxy is not None
    spec_meta = SimpleNamespace(all_rank_num_tokens=None, subseq_all_rank_num_tokens=None)
    for step_idx in range(3):
        assert proxy.mtp_layers[0].shared_head() == step_idx
        assert proxy.mtp_layers[0].shared_head.mapping_lm_head_tp == f"map_{step_idx}"
        if step_idx < 2:
            worker._run_draft_forward(proxy, {}, spec_meta, step_idx)
    assert calls == [("head", 0), ("layer", 0), ("head", 1), ("layer", 1), ("head", 2)]
