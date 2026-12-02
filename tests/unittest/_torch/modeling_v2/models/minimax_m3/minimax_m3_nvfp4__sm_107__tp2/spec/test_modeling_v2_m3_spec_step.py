# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an Eagle3 step of the tp2 target computes (``M3Eagle3Worker.prepare_step``, read before the target forward):
which verify, whether the captures apply the fc_norm and the first drafter inputs and the draft loop are the fused
ones, where the first fc is forked. A wrong plan computes wrong tokens (e.g. normed captures read by the in-tree first
inputs, which norm them again) or runs a kernel outside its certified rows. Host state only (no GPU)."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_nvfp4__sm_107__tp2 import (  # noqa: E501
    modeling,
)


def _worker(sampled_contract: bool = True, guided: bool = False, sa: bool = False):
    worker = object.__new__(modeling.M3Eagle3Worker)
    worker.handles = SimpleNamespace(fc_norm="fc_norm", eps=1e-6)
    worker._sampled_verify_ok = sampled_contract
    worker._fused_verify_ok = True
    worker.guided_decoder = object() if guided else None
    worker.sa_enhancer = object() if sa else None
    return worker


def _plan(worker, requests, draft_len=3, contexts=0, greedy=True, penalty=False, advanced=False):
    attn = SimpleNamespace(num_seqs=requests, num_contexts=contexts)
    spec = SimpleNamespace(
        runtime_draft_len=draft_len,
        is_all_greedy_sample=greedy,
        enable_penalty=penalty,
        wants_advanced_draft_sampling=advanced,
    )
    step = worker.prepare_step(attn, spec)
    return (
        step.verify,
        step.first_inputs,
        step.fused_loop,
        step.capture_norm is not None,
        step.fc_after_head,
    )


# (requests, keyword arguments) -> (verify, fused first inputs, fused loop, capture norm, fc after the head)
NONE = (None, False, False, False, False)
CASES = [
    ("greedy, one request", 1, {}, ("shard", True, True, True, False)),
    (
        "greedy, 8 requests (32 rows): the spec tail's last",
        8,
        {},
        ("shard", True, True, True, False),
    ),
    ("greedy, 9 requests: the wide verify only", 9, {}, ("shard", False, False, False, False)),
    (
        "greedy, 48 requests (192 rows): the wide verify's last",
        48,
        {},
        ("shard", False, False, False, False),
    ),
    ("greedy, 49 requests: past the wide verify", 49, {}, NONE),
    ("a step with context rows", 2, {"contexts": 1}, NONE),
    (
        "sampled, one request: fc after the head",
        1,
        {"greedy": False},
        ("sampled", True, True, True, True),
    ),
    (
        "sampled, 8 requests (32 rows): fc after the head",
        8,
        {"greedy": False},
        ("sampled", True, True, True, True),
    ),
    ("sampled, 9 requests: past the sampled verify", 9, {"greedy": False}, NONE),
    ("penalties: in-tree verify and drafting", 1, {"penalty": True}, NONE),
    ("draft length 2: in-tree verify and drafting", 1, {"draft_len": 2}, NONE),
    ("rejection draft sampling", 1, {"greedy": False, "advanced": True}, NONE),
]


@pytest.mark.parametrize(
    "requests,kwargs,expect", [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_the_step_plan(requests, kwargs, expect) -> None:
    assert _plan(_worker(), requests, **kwargs) == expect


def test_sampled_without_the_no_top_k_contract_verifies_and_drafts_in_tree() -> None:
    assert _plan(_worker(sampled_contract=False), 1, greedy=False) == NONE


@pytest.mark.parametrize("what", ["guided", "sa"])
def test_guided_decoding_or_an_sa_enhancer_takes_every_in_tree_path(what) -> None:
    assert _plan(_worker(**{what: True}), 1) == NONE


def test_the_capture_norm_is_the_stacked_fc_norm() -> None:
    attn = SimpleNamespace(num_seqs=1, num_contexts=0)
    spec = SimpleNamespace(
        runtime_draft_len=3,
        is_all_greedy_sample=True,
        enable_penalty=False,
        wants_advanced_draft_sampling=False,
    )
    assert _worker().prepare_step(attn, spec).capture_norm == ("fc_norm", 1e-6)
