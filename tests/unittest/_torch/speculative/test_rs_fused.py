# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""rs_fused (TRTLLM_RS_FUSED_PROBS, TRTLLM_RS_CHAIN_SPLIT): bit for bit the served rejection chain.

* fused_probs vs _zero_masked_rows_ + fused_compute_probs_from_logits + rs_guard.sanitize_target_probs: the logits
  after zeroing, every probability's bits, the row flags; over batch sizes on both stock block widths, logit shapes
  (softcapped, Gaussian, one dominant token, massive ties, constant rows, NaN / inf / -inf rows) and sampling
  parameters (the served top-k 64 and others the fast path declines);
* the split chain vs rs_slot_chain.rejection_sampling_slots: ids and emitted counts, several split counts;
* both under CUDA-graph replay with changing inputs;
* the worker's rejection method with the switches on vs off: accepted tokens, counts and the logits it leaves.
"""

import os
import types

import pytest
import torch

V = 202048
K = 7

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)


@pytest.fixture(scope="module")
def mods():
    import tensorrt_llm  # noqa: F401  (registers torch.ops.trtllm)
    from tensorrt_llm._torch.speculative import interface as ig
    from tensorrt_llm._torch.speculative import rs_guard, rs_slot_chain
    from tensorrt_llm._torch.speculative.rs_fused import chain as rc
    from tensorrt_llm._torch.speculative.rs_fused import probs as rp

    old = {k: os.environ.get(k) for k in (rp.ENV, rc.ENV, rs_slot_chain.ENV)}
    os.environ[rp.ENV] = "1"
    os.environ[rc.ENV] = "10"
    os.environ[rs_slot_chain.ENV] = "1"
    rp.prepare()
    rc.prepare()
    rs_slot_chain.prepare()
    yield types.SimpleNamespace(ig=ig, rs_guard=rs_guard, rs_slot_chain=rs_slot_chain, rc=rc, rp=rp)
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _logits(rows, kind, g):
    if kind == "softcap":
        x = torch.randn(rows, V, device="cuda", generator=g) * 6
        idx = torch.randint(0, V, (rows, 8), device="cuda", generator=g)
        x.scatter_(1, idx, torch.rand(rows, 8, device="cuda", generator=g) * 40 + 10)
        x = 30.0 * torch.tanh(x / 30.0)
    elif kind == "gauss":
        x = torch.randn(rows, V, device="cuda", generator=g) * 3
    elif kind == "peaked":
        x = torch.randn(rows, V, device="cuda", generator=g)
        x[:, 17] = 60.0
    elif kind == "ties":
        x = torch.randint(-6, 6, (rows, V), device="cuda", generator=g).float()
    elif kind == "flat":
        x = torch.zeros(rows, V, device="cuda")
    else:
        raise ValueError(kind)
    return x.float().contiguous()


def _params(rows, kind, g):
    t = torch.ones(rows, device="cuda")
    k = torch.full((rows,), 64, dtype=torch.int32, device="cuda")
    p = torch.ones(rows, device="cuda")
    m = torch.zeros(rows, device="cuda")
    if kind == "temp07":
        t.fill_(0.7)
    elif kind == "k1":
        k.fill_(1)
    elif kind == "k3000":
        k.fill_(3000)
    elif kind == "nok":
        k.fill_(0)
    elif kind == "minp":
        m.fill_(0.1)
    elif kind == "mixed":
        k = torch.randint(0, 2, (rows,), device="cuda", generator=g).int() * 64
        t = 0.5 + torch.rand(rows, device="cuda", generator=g)
    return t, k.contiguous(), p, m


def _stock(m, logits, t, k, p, mn, pad, drafts):
    if pad is not None:
        m.ig._zero_masked_rows_(logits, pad)
    probs = torch.ops.trtllm.fused_compute_probs_from_logits(logits, t, k, p, mn)
    target, bad = m.rs_guard.sanitize_target_probs(probs.reshape(drafts.shape[0], K + 1, V), drafts)
    return target.reshape(-1, V), bad


@pytest.mark.parametrize("batch", [5, 16, 17, 29])
@pytest.mark.parametrize("logit_kind", ["softcap", "gauss", "peaked", "ties", "flat"])
@pytest.mark.parametrize("param_kind", ["served", "temp07", "k1", "k3000", "nok", "minp", "mixed"])
def test_fused_probs_is_the_served_chain(mods, batch, logit_kind, param_kind):
    g = torch.Generator(device="cuda")
    g.manual_seed(1000 * batch + len(logit_kind) * 31 + len(param_kind))
    rows = batch * (K + 1)
    logits = _logits(rows, logit_kind, g)
    if logit_kind == "gauss":
        logits[3, 100] = float("nan")
        logits[5, :] = float("-inf")
        logits[9, 7] = float("inf")
    t, k, p, mn = _params(rows, param_kind, g)
    pad = None
    if batch >= 6:
        req = torch.zeros(batch, dtype=torch.bool, device="cuda")
        req[-1] = True
        req[batch // 2] = True
        pad = req.repeat_interleave(K + 1).contiguous()
    drafts = torch.randint(0, V, (batch, K), dtype=torch.int32, device="cuda", generator=g)
    l_ref, l_new = logits.clone(), logits.clone()
    ref, ref_bad = _stock(mods, l_ref, t, k, p, mn, pad, drafts)
    new, new_bad = mods.rp.fused_probs(l_new, t, k, p, mn, pad, drafts, sanitize=True)
    torch.cuda.synchronize()
    assert torch.equal(l_ref.view(torch.int32), l_new.view(torch.int32))
    assert torch.equal(ref_bad, new_bad)
    assert torch.equal(ref.view(torch.int32), new.view(torch.int32))


def test_fused_probs_takes_the_fast_path_on_served_rows(mods):
    g = torch.Generator(device="cuda")
    g.manual_seed(7)
    rows = 29 * (K + 1)
    logits = _logits(rows, "softcap", g)
    t, k, p, mn = _params(rows, "served", g)
    pad = torch.zeros(rows, dtype=torch.bool, device="cuda")
    pad[-(K + 1) :] = True
    drafts = torch.randint(0, V, (29, K), dtype=torch.int32, device="cuda", generator=g)
    stats = torch.zeros(3, dtype=torch.int32, device="cuda")
    mods.rp.fused_probs(logits, t, k, p, mn, pad, drafts, sanitize=True, stats=stats)
    assert stats.tolist()[:2] == [rows, rows]


def _slot_case(g, batch, nslots=64):
    buf = torch.zeros(nslots, K, V, device="cuda")
    cand = torch.randint(0, V, (nslots, K, 16), device="cuda", generator=g)
    w = torch.rand(nslots, K, 16, device="cuda", generator=g) + 1e-3
    buf.scatter_(2, cand, w / w.sum(-1, keepdim=True))
    slot_ids = (
        torch.randperm(nslots, device="cuda", generator=g)[:batch].to(torch.int64).contiguous()
    )
    pick = torch.randint(0, 16, (batch, K), device="cuda", generator=g)
    drafts = torch.gather(cand[slot_ids], 2, pick.unsqueeze(-1)).squeeze(-1).int().contiguous()
    return buf, slot_ids, drafts


@pytest.mark.parametrize("batch", [5, 17, 29])
@pytest.mark.parametrize("splits", [2, 5, 10, 16, 50])
def test_chain_split_is_the_slot_chain(mods, batch, splits):
    g = torch.Generator(device="cuda")
    g.manual_seed(31 * batch + splits)
    buf, slot_ids, drafts = _slot_case(g, batch)
    rows = batch * (K + 1)
    target, _ = mods.rp.fused_probs(
        _logits(rows, "softcap", g), *_params(rows, "served", g), None, drafts, sanitize=True
    )
    target = target.reshape(batch, K + 1, V)
    view = mods.rs_slot_chain.SlotRows(buf, slot_ids, K)
    for rep in range(3):
        seed = torch.full((1,), 11 + rep, dtype=torch.int64, device="cuda")
        offset = torch.full((1,), 5 * rep, dtype=torch.int64, device="cuda")
        ref = mods.rs_slot_chain.rejection_sampling_slots(view, drafts, target, True, seed, offset)
        new = mods.rc.rejection_sampling_slots_split(
            view, drafts, target, True, seed, offset, num_splits=splits
        )
        assert torch.equal(ref[0], new[0]) and torch.equal(ref[1], new[1])


def test_graph_replay(mods):
    g = torch.Generator(device="cuda")
    g.manual_seed(3)
    batch = 29
    rows = batch * (K + 1)
    t, k, p, mn = _params(rows, "served", g)
    pad = torch.zeros(rows, dtype=torch.bool, device="cuda")
    pad[-(K + 1) :] = True
    buf, slot_ids, drafts = _slot_case(g, batch)
    work = _logits(rows, "softcap", g)
    seed = torch.full((1,), 1, dtype=torch.int64, device="cuda")
    offset = torch.full((1,), 2, dtype=torch.int64, device="cuda")
    view = mods.rs_slot_chain.SlotRows(buf, slot_ids, K)

    def chain():
        pr, bad = mods.rp.fused_probs(work, t, k, p, mn, pad, drafts, sanitize=True)
        ids, emit = mods.rc.rejection_sampling_slots_split(
            view, drafts, pr.reshape(batch, K + 1, V), True, seed, offset, num_splits=10
        )
        return pr, bad, ids, emit

    chain()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = chain()
    for rep in range(3):
        work.copy_(_logits(rows, "softcap", g))
        snap = work.clone()
        seed.fill_(100 + rep)
        graph.replay()
        torch.cuda.synchronize()
        ref_p, ref_bad = _stock(mods, snap, t, k, p, mn, pad, drafts)
        ref_ids, ref_emit = mods.rs_slot_chain.rejection_sampling_slots(
            view, drafts, ref_p.reshape(batch, K + 1, V), True, seed, offset
        )
        assert torch.equal(ref_p.view(torch.int32), out[0].view(torch.int32))
        assert (
            torch.equal(ref_bad, out[1])
            and torch.equal(ref_ids, out[2])
            and torch.equal(ref_emit, out[3])
        )
        assert torch.equal(snap, work)


def _fake_worker(ig):
    w = types.SimpleNamespace(force_num_accepted_tokens=0.0, _d2t=None)
    for name in (
        "_sample_and_accept_draft_tokens_rejection",
        "_rng_state_per_request",
        "_apply_force_accepted_tokens",
        "_stock_methods",
    ):
        setattr(w, name, types.MethodType(getattr(ig.SpecWorkerBase, name), w))
    for name in ("_padding_row_mask", "_zero_padding_rows", "_compute_probs_from_logits"):
        setattr(w, name, getattr(ig.SpecWorkerBase, name))
    return w


def test_worker_rejection_path_switches_are_bitwise(mods, monkeypatch):
    g = torch.Generator(device="cuda")
    g.manual_seed(77)
    batch = 29
    rows = batch * (K + 1)
    buf, slot_ids_g, drafts = _slot_case(g, batch, nslots=40)
    t, k, p, mn = _params(rows, "served", g)
    dummy = 39
    batch_slots = slot_ids_g.clone()
    batch_slots[-1] = dummy  # one CUDA-graph padding request
    mode = types.SimpleNamespace(is_fused=True)
    meta = types.SimpleNamespace(
        advanced_sampling_mode=mode,
        temperatures=t,
        top_ks=k,
        top_ps=p,
        min_ps=mn,
        batch_slot_ids=batch_slots,
        dummy_slot_row=dummy,
        is_ragged_verify=False,
        total_verify_tokens=rows,
        verify_lens=None,
        full_draft_probs=None,
        request_seeds=torch.full((batch,), 5, dtype=torch.int64, device="cuda"),
        request_offsets=torch.arange(batch, dtype=torch.int64, device="cuda") * 3,
        rng_accept_slot=1,
    )
    logits = _logits(rows, "softcap", g)
    out = {}
    for on in (False, True):
        monkeypatch.setenv(mods.rp.ENV, "1" if on else "0")
        monkeypatch.setenv(mods.rc.ENV, "10" if on else "0")
        lg = logits.clone()
        view = mods.rs_slot_chain.SlotRows(buf, batch_slots, K)
        acc, nacc = _fake_worker(mods.ig)._sample_and_accept_draft_tokens_rejection(
            lg, drafts, view, 0, batch, meta
        )
        torch.cuda.synchronize()
        out[on] = (acc.clone(), nacc.clone(), lg)
    assert torch.equal(out[False][0], out[True][0])
    assert torch.equal(out[False][1], out[True][1])
    assert torch.equal(out[False][2].view(torch.int32), out[True][2].view(torch.int32))


def _stock_store(buf, slots, ids, prop, full_vocab):
    steps = torch.arange(ids.shape[1], device=buf.device)
    buf[slots, : ids.shape[1], :full_vocab] = buf.new_zeros(())
    buf[slots[:, None, None], steps[:, None], ids] = prop


@pytest.mark.parametrize("batch,topk", [(5, 16), (29, 16), (30, 8), (17, 64)])
@pytest.mark.parametrize("padding", [False, True])
def test_proposal_store_is_the_two_index_puts(monkeypatch, batch, topk, padding):
    from tensorrt_llm._torch.speculative.rs_fused import draft_store

    monkeypatch.setenv(draft_store.ENV, "1")
    g = torch.Generator(device="cuda")
    g.manual_seed(batch * 7 + topk + padding)
    nslots, steps = 40, K
    init = torch.randn(nslots, steps, V, device="cuda", generator=g)
    slots = torch.randperm(nslots - 1, device="cuda", generator=g)[:batch].to(torch.int64)
    if padding:  # two CUDA-graph padding requests share the dummy (last) slot
        slots[-2:] = nslots - 1
    ids = torch.stack(
        [torch.randperm(V, device="cuda", generator=g)[:topk] for _ in range(batch * steps)]
    )
    ids = ids.view(batch, steps, topk)
    prop = torch.rand(batch, steps, topk, device="cuda", generator=g)
    ref, new = init.clone(), init.clone()
    _stock_store(ref, slots, ids, prop, V)
    assert draft_store.usable(new, slots, ids, prop, V)
    draft_store.store_proposals(new, slots, ids, prop, V)
    torch.cuda.synchronize()
    real = torch.ones(nslots, dtype=torch.bool, device="cuda")
    if padding:
        real[nslots - 1] = (
            False  # written by several padding requests in an unspecified order, by both paths
        )
    assert torch.equal(ref[real].view(torch.int32), new[real].view(torch.int32))


def _stock_paths(edge, t, k, p, mn, seeds, offsets, slot0, span):
    from tensorrt_llm._torch.models.modeling_dflash import dflash2_sample_candidate_paths
    from tensorrt_llm._torch.pyexecutor.sampler.ops import custom as fused_sampling

    def sample_step(step, scores):
        scores = scores.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
        return fused_sampling.fused_sample_from_logits_with_probs(
            scores, t, k, p, mn, seed=seeds, offset=offsets + (slot0 + step) * span
        )

    return dflash2_sample_candidate_paths(edge, sample_step)


@pytest.mark.parametrize("batch", [5, 29, 130])
@pytest.mark.parametrize("param_kind", ["served", "temp07", "k8", "topp", "minp", "mixed"])
def test_path_sample_is_the_per_position_loop(monkeypatch, batch, param_kind):
    from tensorrt_llm._torch.speculative.rs_fused import path_sample

    monkeypatch.setenv(path_sample.ENV, "1")
    path_sample.prepare()
    g = torch.Generator(device="cuda")
    g.manual_seed(batch * 13 + len(param_kind))
    topk = 16
    edge = torch.randn(batch, K, topk, topk, device="cuda", generator=g) * 3
    edge[0, 1, :, 3] = float("nan")
    edge[1 % batch, 2, 0, :] = float("inf")
    t = torch.ones(batch, device="cuda")
    k = torch.full((batch,), 64, dtype=torch.int32, device="cuda")
    p = torch.ones(batch, device="cuda")
    mn = torch.zeros(batch, device="cuda")
    if param_kind == "temp07":
        t.fill_(0.7)
    elif param_kind == "k8":
        k.fill_(8)
    elif param_kind == "topp":
        p.fill_(0.9)
    elif param_kind == "minp":
        mn.fill_(0.05)
    elif param_kind == "mixed":
        t = 0.5 + torch.rand(batch, device="cuda", generator=g)
        k = torch.randint(4, 32, (batch,), device="cuda", generator=g).int()
    seeds = torch.randint(0, 2**40, (batch,), dtype=torch.int64, device="cuda", generator=g)
    offsets = torch.randint(0, 2**30, (batch,), dtype=torch.int64, device="cuda", generator=g)
    assert path_sample.usable(edge, t, k, p, mn, seeds, offsets)
    ref_chosen, ref_prop = _stock_paths(edge, t, k, p, mn, seeds, offsets, 9, 32)
    chosen, prop = path_sample.sample_paths(edge, t, k, p, mn, seeds, offsets, 9, 32)
    torch.cuda.synchronize()
    assert torch.equal(ref_chosen, chosen)
    assert torch.equal(ref_prop.view(torch.int32), prop.view(torch.int32))


def test_fused_paths_keep_patched_or_overridden_methods(monkeypatch):
    """The fused kernels reproduce SpecWorkerBase's own methods: on a worker whose method is patched (tests) or
    overridden, the fused probs / path sampling stand down and the worker's own method runs."""
    from tensorrt_llm._torch.speculative.dflash import DFlashWorker

    worker = DFlashWorker.__new__(DFlashWorker)
    names = (
        "_zero_padding_rows",
        "_compute_probs_from_logits",
        "_sample_from_logits_with_probs",
        "_rng_state_per_request",
    )
    assert worker._stock_methods(*names)
    worker._compute_probs_from_logits = lambda mode, scores, *params: scores.softmax(-1)
    assert not worker._stock_methods("_compute_probs_from_logits")
    assert worker._stock_methods("_zero_padding_rows")
    monkeypatch.setattr(
        DFlashWorker, "_sample_from_logits_with_probs", staticmethod(lambda *a, **k: None)
    )
    assert not worker._stock_methods("_sample_from_logits_with_probs")
    monkeypatch.setattr(DFlashWorker, "_rng_state_per_request", lambda self, *a, **k: (None, None))
    assert not worker._stock_methods("_rng_state_per_request")
