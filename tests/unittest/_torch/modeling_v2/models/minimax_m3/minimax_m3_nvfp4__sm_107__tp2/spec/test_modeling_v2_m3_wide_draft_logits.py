# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""W2b (SpecTail, wide target): the in-tree draft loop drafts from the drafter head's local vocab shard, where every
draft step drafts by argmax; decided at load (``M3Eagle3Worker._install_draft_logits``) and undone when guided decoding
is set."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2.modeling import (  # noqa: E501
    M3Eagle3Worker,
    _M3ShardDraftLogits,
)
from tensorrt_llm._torch.modules.linear import TensorParallelMode

pytestmark = pytest.mark.cpu_only


class _Head(nn.Module):
    tp_mode = TensorParallelMode.COLUMN
    padding_size = 0
    tp_size = 2
    bias = None

    def apply_linear(self, x, bias):
        assert bias is None
        return x + 1  # stands for this rank's shard GEMM


class _Original(nn.Module):
    def forward(self, hidden_states, lm_head, attn_metadata, return_context_logits=False):
        return hidden_states * 0 - 5


def test_the_shard_processor_returns_the_local_shard() -> None:
    x = torch.zeros(3, 4, dtype=torch.bfloat16)
    assert torch.equal(_M3ShardDraftLogits()(x, _Head(), None, True), x + 1)


def _worker(rejection: bool = False, guided=None):
    w = M3Eagle3Worker.__new__(M3Eagle3Worker)
    if isinstance(w, nn.Module):
        nn.Module.__init__(
            w
        )  # attribute storage only; the worker's own init needs a full model config
    w.spec_config = SimpleNamespace(use_rejection_sampling=rejection)
    w.guided_decoder = guided
    w._draft_logits_saved = None
    w.mapping = SimpleNamespace(enable_attention_dp=False, tp_size=2, tp_rank=0)
    return w


def _draft(head=None):
    return SimpleNamespace(
        lm_head=head if head is not None else _Head(), logits_processor=_Original()
    )


def test_the_shard_logits_install_only_where_every_draft_is_an_argmax() -> None:
    """The shard argmax covers only the plain greedy pick over an unpadded, TP-sharded draft head: with rejection
    sampling (which reads the full draft distribution), guided decoding or a padded head it must not install."""
    w, d = _worker(), _draft()
    w._install_draft_logits(d)
    assert w._draft_top1_on_shard and isinstance(d.logits_processor, _M3ShardDraftLogits)
    for w, d in (
        (_worker(rejection=True), _draft()),
        (_worker(guided=object()), _draft()),
    ):
        w._install_draft_logits(d)
        assert not w._draft_top1_on_shard and isinstance(d.logits_processor, _Original)
    padded = _Head()
    padded.padding_size = 8
    w, d = _worker(), _draft(padded)
    w._install_draft_logits(d)
    assert not w._draft_top1_on_shard and isinstance(d.logits_processor, _Original)


def test_guided_decoding_set_after_the_load_restores_the_drafters_processor() -> None:
    w, d = _worker(), _draft()
    original = d.logits_processor
    w._install_draft_logits(d)
    w.set_guided_decoder(object())
    assert not w._draft_top1_on_shard and d.logits_processor is original


def test_the_worker_adopts_neither_the_drafter_nor_its_processor() -> None:
    """The worker keeps them to restore the processor, not as its submodules (the drafter's parameters would be the
    worker's too)."""
    w = _worker()
    d = nn.Module()  # a real module: nn.Module.__setattr__ would register it on the worker
    d.lm_head = _Head()
    d.logits_processor = _Original()
    w._install_draft_logits(d)
    assert w._draft_top1_on_shard and not dict(w.named_children())


def test_the_greedy_draft_override_fills_out() -> None:
    """SpecWorkerBase.sample_draft_tokens passes ``tokens_out`` to greedy_sample_draft_with_tp_gather; the M3 override
    hands it on, and the step's ``out`` row holds the tokens on every path. (Its signature is checked with every
    other override's in hw_agnostic/test_draft_sampler_overrides.py.)"""
    w = _worker()
    w.mapping.tp_size = 1  # replicated logits: the base sampler's plain argmax
    w._d2t = None
    meta = SimpleNamespace(wants_advanced_draft_sampling=False, is_cuda_graph=False)
    logits = torch.randn(5, 64)
    out = torch.full((5,), -1, dtype=torch.int32)
    tokens = w.sample_draft_tokens(logits, meta, 5, draft_step=0, out=out)
    expected = logits.argmax(dim=-1).to(torch.int32)
    assert torch.equal(out, expected)
    assert torch.equal(tokens, expected)
    assert torch.equal(w.sample_draft_tokens(logits, meta, 5, draft_step=0), expected)
