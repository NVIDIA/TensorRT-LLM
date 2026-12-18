# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gen lever ``path_walk_tail`` (``kernels/step_fold``): the folded DFlash step tail against the built-in one.

1. The op (the TEP target's ``draft_path_walk_tail``, called unchanged) against the built-in chain it replaces in our
   served step: ``unary[:, :, None] + edges`` (``dflash2_score_edges``' add), ``dflash2_walk_candidate_paths``, the
   ``-inf`` fill and ``scatter_`` of ``select_candidate_path`` into FP32 ``[B, K, vocab]`` block logits, the greedy
   ``torch.argmax(...).type(int32)`` of ``sample_draft_tokens``, the rewind of ``_apply_kv_rewind_after_draft`` and
   ``_prepare_next_new_tokens``. Cases: random scores; scores on a coarse grid (ties between candidates whose vocab ids
   are not in candidate order, +0.0 / -0.0); NaN scores; positions whose scores are all -inf; non-identity
   ``batch_indices``; rewinds that clamp at 0. Bitwise: tokens, next tokens, KV lengths.
2. The worker: a ``DFlashWorker`` re-classed by ``step_fold.install`` against a built-in one, through the methods in
   ``DFlashWorker._forward_impl``'s order (``_prepare_kv_for_draft_forward``, ``_apply_dflash2_selector`` with the real
   ``DFlash2CandidateSelector`` and ``select_candidate_path``, ``sample_draft_tokens``,
   ``_apply_kv_rewind_after_draft``, ``_prepare_next_new_tokens``): bitwise draft tokens, next tokens and
   ``kv_lens_cuda``, eager and as a CUDA-graph replay over several steps (GPU); the step's engagement (the walk ran);
   the declines (warmup step, advanced draft sampling, ``d2t``, BF16 block logits, ragged verification, a stale rewind)
   run the built-in; the per-step state set and cleared by ``_forward_impl``; install refusals.

Runs on a CUDA device, or on the CPU with ``TRITON_INTERPRET=1`` (the CPU emulation; the graph test is skipped).
"""

from __future__ import annotations

import importlib
import os
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8 import (  # noqa: E501
    gen_levers,
)
from tensorrt_llm._torch._experimental.modeling_v2.models.musespark_open.muse_spark_open_816b_a42b_nvfp4__sm_107__dep8.kernels import (  # noqa: E501
    step_fold,
)
from tensorrt_llm._torch.models import modeling_dflash as _md
from tensorrt_llm._torch.speculative import dflash as _dflash

GPU = torch.cuda.is_available()
if not GPU and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip(
        "path_walk_tail: needs a CUDA device or TRITON_INTERPRET=1", allow_module_level=True
    )
DEV = torch.device("cuda" if GPU else "cpu")

B, K, TOPK, V, R, H = 6, 7, 16, 3000, 32, 64


def walk_op():
    return importlib.import_module(
        gen_levers.TEP_PACKAGE + step_fold.WALK_TAIL_MODULE
    ).draft_path_walk_tail


def builtin_tail(ids, unary, edges, accepted, num_accepted, batch_indices, kv_lens, rewind, vocab):
    """The served built-in statements the walk replaces (no context rows)."""
    requests = ids.shape[0]
    edge_scores = unary.float()[:, :, None] + edges
    realized = _md.dflash2_walk_candidate_paths(ids, edge_scores)
    block = torch.empty((requests, ids.shape[1], vocab), dtype=torch.float32, device=ids.device)
    block.fill_(float("-inf"))
    block.scatter_(-1, ids, realized.to(block.dtype))
    tokens = (
        torch.argmax(block.reshape(-1, vocab), dim=-1)
        .type(torch.int32)
        .reshape(requests, ids.shape[1])
    )
    if kv_lens is not None:
        kv_lens[0:requests] -= rewind
        kv_lens[0:requests].clamp_(min=0)
    nxt = accepted[batch_indices[:requests], num_accepted - 1].unsqueeze(1)
    return tokens, torch.concat([nxt, tokens], dim=1)


def make_case(seed, kind, requests=B):
    g = torch.Generator().manual_seed(seed)
    ids = torch.rand((requests, K, V), generator=g).argsort(-1)[..., :TOPK].contiguous()
    unary = torch.randn((requests, K, TOPK), generator=g)
    edges = torch.randn((requests, K, TOPK, TOPK), generator=g)
    if kind == "grid":  # ties between candidates (unary + edge on a 0.5 grid), and signed zeros
        unary = torch.round(unary * 2) / 2
        edges = torch.round(edges * 2) / 2
        unary[0, 0, :4] = 0.0
        edges[0, 0, 0, :4] = torch.tensor([0.0, -0.0, 0.0, -0.0])
    elif kind == "nan":
        unary[1, 2, 5] = float("nan")
        edges[2, 3, :, 7] = float("nan")
        unary[3, 0, 1] = float("nan")
        unary[3, 0, 9] = float("nan")
    elif kind == "neginf":
        unary[0, 4, :] = float("-inf")
        unary[4, :, :] = float("-inf")
    accepted = torch.randint(0, V, (requests, K + 1), generator=g, dtype=torch.int32)
    num_accepted = torch.randint(1, K + 2, (requests,), generator=g, dtype=torch.int32)
    batch_indices = torch.randperm(64, generator=g)[:requests].sort().values.to(torch.int32)
    batch_indices = torch.cat([batch_indices, torch.zeros(64 - requests, dtype=torch.int32)])
    accepted_full = torch.randint(0, V, (64, K + 1), generator=g, dtype=torch.int32)
    accepted_full[batch_indices[:requests].long()] = accepted
    kv_lens = torch.randint(0, 50, (64,), generator=g, dtype=torch.int32)
    rewind = 1 - num_accepted
    t = lambda x: x.to(DEV)  # noqa: E731
    return dict(
        ids=t(ids),
        unary=t(unary),
        edges=t(edges),
        accepted=t(accepted_full),
        num_accepted=t(num_accepted),
        batch_indices=t(batch_indices),
        kv_lens=t(kv_lens),
        rewind=t(rewind),
    )


@pytest.mark.parametrize("kind", ["random", "grid", "nan", "neginf"])
@pytest.mark.parametrize("rewinds", [True, False])
def test_walk_tail_op_is_bitwise_the_builtin_chain(kind, rewinds):
    op = walk_op()
    for seed in range(3):
        c = make_case(seed * 7 + len(kind), kind)
        kv_ref, kv_got = c["kv_lens"].clone(), c["kv_lens"].clone()
        ref_tokens, ref_next = builtin_tail(
            c["ids"],
            c["unary"],
            c["edges"],
            c["accepted"],
            c["num_accepted"],
            c["batch_indices"],
            kv_ref if rewinds else None,
            c["rewind"],
            V,
        )
        tokens, nxt = op(
            c["edges"],
            c["unary"],
            c["ids"],
            c["accepted"],
            c["num_accepted"],
            c["batch_indices"],
            kv_got if rewinds else None,
            c["rewind"] if rewinds else None,
        )
        assert torch.equal(tokens, ref_tokens)
        assert torch.equal(nxt, ref_next)
        assert nxt.dtype == ref_next.dtype == torch.int32
        assert torch.equal(kv_got, kv_ref)


# --- the worker -------------------------------------------------------------------------------------------------


class Drafter(_md.DFlashForCausalLM):
    """Stand-in DFlash 2 drafter: the built-in ``select_candidate_path`` over a real ``DFlash2CandidateSelector``."""

    def __init__(self, seed=5):
        torch.nn.Module.__init__(self)
        g = torch.Generator().manual_seed(seed)
        pred = (torch.randn(V, R, generator=g) / 4).to(torch.bfloat16)
        succ = (torch.randn(V, R, generator=g) / 4).to(torch.bfloat16)
        proj = (torch.randn(R, H, generator=g) / 8).to(torch.bfloat16)
        self.candidate_selector = _md.DFlash2CandidateSelector(pred, succ, proj, TOPK, V, R).to(DEV)


def make_worker():
    w = _dflash.DFlashWorker.__new__(_dflash.DFlashWorker)
    torch.nn.Module.__init__(w)
    w.mapping = None
    w._d2t = None
    w._fold_draft_model = None
    w._kv_rewind_pending = False
    w._kv_rewind_amount = None
    w._kv_rewind_nc = None
    w._kv_rewind_bs = None
    return w


class Buffers:
    """One generation-only step's inputs and metadata in static buffers (graph-replayable)."""

    def __init__(self):
        self.gen_logits = torch.zeros((B, K, V), dtype=torch.float32, device=DEV)
        self.hidden = torch.zeros((B, K, H), dtype=torch.bfloat16, device=DEV)
        self.anchor = torch.zeros((B,), dtype=torch.long, device=DEV)
        self.accepted = torch.zeros((B, K + 1), dtype=torch.int32, device=DEV)
        self.num_accepted = torch.ones((B,), dtype=torch.int32, device=DEV)
        self.kv_lens = torch.zeros((64,), dtype=torch.int32, device=DEV)
        self.attn = SimpleNamespace(
            num_contexts=0, num_seqs=B, kv_lens_cuda=self.kv_lens, update_for_spec_dec=lambda: None
        )
        self.spec = SimpleNamespace(
            is_cuda_graph=False,
            is_ragged_verify=False,
            wants_advanced_draft_sampling=False,
            runtime_draft_len=K,
            draft_vocab_size=V,
            batch_indices_cuda=torch.arange(64, dtype=torch.int32, device=DEV),
        )

    def fill(self, seed, kv_lens=None):
        g = torch.Generator().manual_seed(seed)
        self.gen_logits.copy_(torch.randn((B, K, V), generator=g) * 3)
        self.hidden.copy_(torch.randn((B, K, H), generator=g).to(torch.bfloat16))
        self.anchor.copy_(torch.randint(0, V, (B,), generator=g))
        self.accepted.copy_(torch.randint(0, V, (B, K + 1), generator=g, dtype=torch.int32))
        self.num_accepted.copy_(torch.randint(1, K + 2, (B,), generator=g, dtype=torch.int32))
        self.kv_lens.copy_(
            torch.randint(0, 30, (64,), generator=g, dtype=torch.int32)
            if kv_lens is None
            else kv_lens
        )


def tail_steps(w, drafter, buf, fold_step=None):
    """``DFlashWorker._forward_impl``'s order from the KV bump to the next input tokens (generation-only step)."""
    if fold_step is not None:
        w.__dict__["_d8_fold_step"] = fold_step
        fold_step.accepted, fold_step.num_accepted = buf.accepted, buf.num_accepted
    w._prepare_kv_for_draft_forward(buf.attn, buf.num_accepted, 0, B)
    logits = w._apply_dflash2_selector(drafter, buf.gen_logits, buf.hidden, buf.anchor, buf.spec)
    tokens = w.sample_draft_tokens(logits, buf.spec, B, num_contexts=0)
    w._apply_kv_rewind_after_draft(buf.attn, buf.spec)
    nxt = w._prepare_next_new_tokens(
        buf.accepted, tokens, buf.spec.batch_indices_cuda, B, buf.num_accepted
    )
    if fold_step is not None:
        w.__dict__["_d8_fold_step"] = None
    return tokens, nxt


def fold_worker():
    w = make_worker()
    assert (
        step_fold.install(
            w,
            path_walk_tail=True,
            tep_package=gen_levers.TEP_PACKAGE,
            top_k=TOPK,
            positions=K,
            device=DEV,
        )
        is True
    )
    assert type(w) is step_fold.StepFoldDFlashWorker and w._fold_walk_built
    assert (
        step_fold.install(
            w,
            path_walk_tail=True,
            tep_package=gen_levers.TEP_PACKAGE,
            top_k=TOPK,
            positions=K,
            device=DEV,
        )
        is False
    )
    return w


def new_step(buf, warmup=False):
    return step_fold._Step(attn_metadata=buf.attn, spec_metadata=buf.spec, warmup=warmup)


def test_worker_tail_is_bitwise_the_builtin_eager():
    drafter = Drafter()
    ref_w, fold_w = make_worker(), fold_worker()
    for seed in range(4):
        ref_buf, buf = Buffers(), Buffers()
        ref_buf.fill(seed)
        buf.fill(seed)
        ref = tail_steps(ref_w, drafter, ref_buf)
        step = new_step(buf)
        got = tail_steps(fold_w, drafter, buf, step)
        assert step.tail is not None and step.tail.rewound  # engaged, rewind folded
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
        assert torch.equal(buf.kv_lens, ref_buf.kv_lens)
        assert fold_w._kv_rewind_pending is False and ref_w._kv_rewind_pending is False


@pytest.mark.parametrize(
    "decline", ["warmup", "advanced", "d2t", "confidence", "bf16_block", "ragged", "stale_rewind"]
)
def test_worker_declines_run_the_builtin(decline, monkeypatch):
    drafter = Drafter()
    ref_w, fold_w = make_worker(), fold_worker()
    ref_buf, buf = Buffers(), Buffers()
    ref_buf.fill(11)
    buf.fill(11)
    step = new_step(buf, warmup=(decline == "warmup"))
    if decline == "advanced":
        # The selector itself is reached only on the greedy branch; drive it directly with the flag set.
        buf.spec.wants_advanced_draft_sampling = True
        ref_buf.spec.wants_advanced_draft_sampling = True
        fold_w.__dict__["_d8_fold_step"] = step
        step.accepted, step.num_accepted = buf.accepted, buf.num_accepted
        out = fold_w._apply_dflash2_selector(
            drafter, buf.gen_logits, buf.hidden, buf.anchor, buf.spec
        )
        ref = ref_w._apply_dflash2_selector(
            drafter, ref_buf.gen_logits, ref_buf.hidden, ref_buf.anchor, ref_buf.spec
        )
        assert (
            step.tail is None and not hasattr(out, step_fold.TOKENS_ATTR) and torch.equal(out, ref)
        )
        return
    if decline == "d2t":  # the built-in greedy path maps d2t after the argmax; the fold declines
        fold_w._d2t = torch.arange(V, dtype=torch.long, device=DEV) % 5
        ref_w._d2t = torch.arange(V, dtype=torch.long, device=DEV) % 5
    if decline == "confidence":  # confidence recording never sees the walk's stand-in
        fold_w._accept_stats = SimpleNamespace(confidence_provider=object())
    if decline == "bf16_block":
        buf.gen_logits = buf.gen_logits.to(torch.bfloat16)
        ref_buf.gen_logits = ref_buf.gen_logits.to(torch.bfloat16)
    if decline == "ragged":
        buf.spec.is_ragged_verify = True
    if decline == "stale_rewind":
        # An amount left from an earlier step, not pending: the built-in applies it as set; the fold must not take it.
        for w in (fold_w, ref_w):
            w._kv_rewind_amount = torch.tensor([1, 0, -1, -2, 0, 1], dtype=torch.int32, device=DEV)
            w._kv_rewind_nc, w._kv_rewind_bs, w._kv_rewind_pending = 0, B, False
            monkeypatch.setattr(
                w, "_prepare_kv_for_draft_forward", lambda *a, **k: None, raising=False
            )
    ref = tail_steps(ref_w, drafter, ref_buf)
    got = tail_steps(fold_w, drafter, buf, step)
    assert step.tail is None
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
    assert torch.equal(buf.kv_lens, ref_buf.kv_lens)


@pytest.mark.skipif(not GPU, reason="CUDA graphs need a device")
def test_worker_tail_graph_replay_is_bitwise_the_builtin():
    drafter = Drafter()
    ref_w, fold_w = make_worker(), fold_worker()
    warm = Buffers()  # eager first: cuBLAS handles and workspaces exist before the capture
    warm.fill(99)
    tail_steps(fold_w, drafter, warm, new_step(warm))
    buf = Buffers()
    buf.spec.is_cuda_graph = True
    buf.fill(100)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    holder = {}
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            step = new_step(buf)
            holder["out"] = tail_steps(fold_w, drafter, buf, step)
            holder["step"] = step
    torch.cuda.current_stream().wait_stream(stream)
    assert holder["step"].tail is not None and holder["step"].tail.rewound
    for seed in range(101, 106):
        ref_buf = Buffers()
        ref_buf.fill(seed)
        buf.fill(seed, kv_lens=ref_buf.kv_lens.clone())
        ref = tail_steps(ref_w, drafter, ref_buf)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(holder["out"][0], ref[0]) and torch.equal(holder["out"][1], ref[1])
        assert torch.equal(buf.kv_lens, ref_buf.kv_lens)


def test_forward_impl_sets_and_clears_the_step(monkeypatch):
    w = fold_worker()
    seen = []
    monkeypatch.setattr(
        _dflash.DFlashWorker,
        "_forward_impl",
        lambda self, *a, **k: seen.append(self._fold_current()) or "out",
    )
    attn, spec = SimpleNamespace(), SimpleNamespace(is_cuda_graph=False)
    assert w._forward_impl(None, None, None, None, attn, spec, None) == "out"
    assert (
        seen[-1] is not None and seen[-1].attn_metadata is attn and seen[-1].spec_metadata is spec
    )
    assert w.__dict__.get("_d8_fold_step") is None
    spec.is_cuda_graph = True  # an eager forward of the CUDA-graph runner: the warmup, not folded
    w._forward_impl(input_ids=None, attn_metadata=attn, spec_metadata=spec)
    assert seen[-1] is None


def test_foreign_stand_in_and_double_rewind_raise():
    drafter = Drafter()
    w = fold_worker()
    buf = Buffers()
    buf.fill(7)
    step = new_step(buf)
    w.__dict__["_d8_fold_step"] = step
    step.accepted, step.num_accepted = buf.accepted, buf.num_accepted
    w._prepare_kv_for_draft_forward(buf.attn, buf.num_accepted, 0, B)
    logits = w._apply_dflash2_selector(drafter, buf.gen_logits, buf.hidden, buf.anchor, buf.spec)
    with pytest.raises(step_fold.FoldStateError):
        w.sample_draft_tokens(logits, buf.spec, B, num_contexts=0, draft_step=0)
    with pytest.raises(step_fold.FoldStateError):
        w._apply_kv_rewind_after_draft(SimpleNamespace(kv_lens_cuda=buf.kv_lens), buf.spec)
    w.__dict__["_d8_fold_step"] = None
    with pytest.raises(step_fold.FoldStateError):  # the stand-in outside its step
        w.sample_draft_tokens(logits, buf.spec, B, num_contexts=0)


def test_install_refusals():
    with pytest.raises(ValueError, match="no spec worker"):
        step_fold.install(
            None,
            path_walk_tail=True,
            tep_package=gen_levers.TEP_PACKAGE,
            top_k=TOPK,
            positions=K,
            device=DEV,
        )
    with pytest.raises(ValueError, match="not a DFlashWorker"):
        step_fold.install(
            object(),
            path_walk_tail=True,
            tep_package=gen_levers.TEP_PACKAGE,
            top_k=TOPK,
            positions=K,
            device=DEV,
        )

    class Other(_dflash.DFlashWorker):
        def sample_draft_tokens(self, *a, **k):  # pragma: no cover - never called
            raise AssertionError

    w = Other.__new__(Other)
    torch.nn.Module.__init__(w)
    with pytest.raises(ValueError, match="overrides sample_draft_tokens"):
        step_fold.install(
            w,
            path_walk_tail=True,
            tep_package=gen_levers.TEP_PACKAGE,
            top_k=TOPK,
            positions=K,
            device=DEV,
        )

    class Plain(_dflash.DFlashWorker):
        pass

    p = Plain.__new__(Plain)
    torch.nn.Module.__init__(p)
    assert (
        step_fold.install(
            p,
            path_walk_tail=True,
            tep_package=gen_levers.TEP_PACKAGE,
            top_k=TOPK,
            positions=K,
            device=DEV,
        )
        is True
    )
    assert isinstance(p, Plain) and isinstance(p, step_fold.StepFoldDFlashWorker)
    assert type(p).__mro__[1] is step_fold.StepFoldDFlashWorker and type(p).__mro__[2] is Plain
    assert (
        step_fold.install(
            p,
            path_walk_tail=True,
            tep_package=gen_levers.TEP_PACKAGE,
            top_k=TOPK,
            positions=K,
            device=DEV,
        )
        is False
    )
    assert step_fold.install(p) is False  # nothing asked for
    assert (
        step_fold.install(p, verify_fold=True) is True and p._fold_verify and p._fold_path_walk_tail
    )
