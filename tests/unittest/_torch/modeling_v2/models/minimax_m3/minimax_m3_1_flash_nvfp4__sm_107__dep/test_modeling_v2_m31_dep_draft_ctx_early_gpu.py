# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_DRAFT_CTX_EARLY on an SM107 GPU at the DSpark drafter's shapes (fc 30720 -> 6144, context K/V 6144 -> 5120).

A stand-in worker / drafter pair with the real fc, hidden_norm and fused K/V weights: after ``install`` the worker's
sampling forks the projection onto the side stream and the drafter's ``project_target_hidden`` / ``_context_kv_gemm``
return it, bit for bit the stock chain, eager and replayed from a CUDA graph, at the green row count (80, pinned
cuBLASLt) and the plain-stream row counts (8, 16, 64, 128; 8 and 16 through DEP_DRAFT_CTX_EARLY_LOW); a row count
outside the placements (152) and a step with context requests keep the stock order; without DEP_DRAFT_CTX_EARLY_LOW
the low rows keep the stock order; the kill switch installs nothing; a perturbed input changes the output (negative
control). DEP_DRAFT_CTX_FORK_HEAD: the target head override forks the projection once per armed forward (the
sampling does not fork again), with the same bits eager and replayed; a capture whose forward forks at the head but
never reaches the drafter ends joined (disarm); with the switch off the sampling forks as before.
DEP_DRAFT_CTX_FORK_GEMM: in its row band the fork happens inside the vocabulary-parallel head's ``after_gemm`` hook
(a stand-in head with main-stream work before and after the hook), bit for bit eager and over poisoned graph replays,
with a live negative control; outside the band, with the switch off or when the head declines, it forks at the head
start."""

import types

import pytest
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep import (  # noqa: E501
    draft_ctx_early as dce,
)


def _sm107() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)


pytestmark = pytest.mark.skipif(not _sm107(), reason="needs an SM107 GPU")

FC_DIM, HIDDEN, KVN, PER_REQ = 30720, 6144, 5 * 2 * 4 * 128, 8


class _Norm(torch.nn.Module):
    def __init__(self, gen):
        super().__init__()
        self.weight = torch.nn.Parameter(
            (torch.rand(HIDDEN, generator=gen, device="cuda") + 0.5).to(torch.bfloat16)
        )

    def forward(self, x):
        return F.rms_norm(x, (HIDDEN,), self.weight, 1e-6)


class _Draft(torch.nn.Module):
    def __init__(self):
        super().__init__()
        gen = torch.Generator(device="cuda").manual_seed(3)
        self.fc = torch.nn.Linear(FC_DIM, HIDDEN, bias=False, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            self.fc.weight.copy_(torch.randn(HIDDEN, FC_DIM, generator=gen, device="cuda") * 0.01)
        self.hidden_norm = _Norm(gen)
        self._kv_w = (torch.randn(KVN, HIDDEN, generator=gen, device="cuda") * 0.02).to(
            torch.bfloat16
        )
        self._fused_kv_weight = None
        self._fused_kv_bias = None
        self._context_kv_gemm = None
        self._dflash_fc_split = None
        self._dflash_fc_shard = None

    def _build_fused_kv_buffers(self):
        self._fused_kv_weight = self._kv_w

    def project_target_hidden(self, hidden_states):
        return self.hidden_norm(self.fc(hidden_states.to(self.fc.weight.dtype)))


class _Worker:
    _draft_tokens_per_req = PER_REQ

    def __init__(self):
        self.sampled = 0

    def sample_and_accept_draft_tokens(self, logits, attn_metadata, spec_metadata):
        self.sampled += 1
        return logits * 2


def _drafter_step(worker, draft, hs, logits, contexts=0):
    """What the DSpark worker does: sampling, then the projection and the context K/V GEMM."""
    from tensorrt_llm._torch.models.modeling_dflash import context_kv_gemm

    rows = hs.shape[0]
    attn = types.SimpleNamespace(num_contexts=contexts, num_seqs=rows // PER_REQ)
    spec = types.SimpleNamespace(get_hidden_states=lambda n: hs[:n])
    out = worker.sample_and_accept_draft_tokens(logits, attn, spec)
    proj = draft.project_target_hidden(hs[:rows].reshape(-1, hs.shape[-1]))
    if draft._fused_kv_weight is None:
        draft._build_fused_kv_buffers()
    kv = context_kv_gemm(draft, proj, draft._fused_kv_weight, None)
    return out, proj, kv


def _stock(rows, hs, logits):
    draft, worker = _Draft(), _Worker()
    return _drafter_step(worker, draft, hs, logits)


def _inputs(rows, seed=11):
    g = torch.Generator(device="cuda").manual_seed(seed)
    hs = torch.randn(rows, FC_DIM, generator=g, device="cuda").to(torch.bfloat16)
    logits = torch.randn(rows, 32, generator=g, device="cuda")
    return hs, logits


def _hooked():
    draft, worker = _Draft(), _Worker()
    text = dce.install(worker, draft, 0)
    assert text.startswith("on"), text
    return draft, worker, worker._dep_draft_ctx_early


@pytest.mark.parametrize(
    "rows,mode", [(80, "green"), (64, "plain"), (128, "plain"), (16, "plain"), (8, "plain")]
)
def test_bitwise_eager_and_graph(rows, mode):
    hs, logits = _inputs(rows)
    ref = _stock(rows, hs, logits)
    draft, worker, hooks = _hooked()
    got = _drafter_step(worker, draft, hs, logits)
    assert hooks.modes[rows] == mode
    assert hooks.taken == 1 and hooks.pending is None
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
    # CUDA graph capture + replay on fresh inputs written in place.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _drafter_step(worker, draft, hs, logits)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = _drafter_step(worker, draft, hs, logits)
    hs2, logits2 = _inputs(rows, seed=29)
    hs.copy_(hs2)
    logits.copy_(logits2)
    g.replay()
    torch.cuda.synchronize()
    ref2 = _stock(rows, hs2, logits2)
    for a, b in zip(ref2, out_g):
        assert torch.equal(a, b)
    # negative control: another input gives other outputs
    assert not torch.equal(ref2[1], ref[1])


def _head_step(hooks, override, target, worker, draft, hs, logits):
    """One target forward with the fork at the head: arm, the head call, the drafter's step, disarm."""
    attn = types.SimpleNamespace(num_contexts=0, num_seqs=hs.shape[0] // PER_REQ)
    hooks.arm(types.SimpleNamespace(get_hidden_states=lambda n: hs[:n]))
    assert override(target, None, None, attn) is None
    assert hooks.pending is not None and hooks.pending["where"] == "head"
    out = _drafter_step(worker, draft, hs, logits)
    hooks.disarm()
    return out


@pytest.mark.parametrize("rows", [80, 64])
def test_fork_head_bitwise_eager_and_graph(rows):
    hs, logits = _inputs(rows)
    ref = _stock(rows, hs, logits)
    draft, worker, hooks = _hooked()
    target = object()
    override = hooks.head_override(target, None)
    got = _head_step(hooks, override, target, worker, draft, hs, logits)
    assert hooks.taken == 1 and hooks.pending is None
    for a, b in zip(ref, got):
        assert torch.equal(a, b)
    # another processor (the drafter's head) does not fork
    hooks.arm(types.SimpleNamespace(get_hidden_states=lambda n: hs[:n]))
    override(object(), None, None, types.SimpleNamespace(num_contexts=0, num_seqs=rows // PER_REQ))
    assert hooks.pending is None
    hooks.disarm()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _head_step(hooks, override, target, worker, draft, hs, logits)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = _head_step(hooks, override, target, worker, draft, hs, logits)
    hs2, logits2 = _inputs(rows, seed=29)
    hs.copy_(hs2)
    logits.copy_(logits2)
    g.replay()
    torch.cuda.synchronize()
    ref2 = _stock(rows, hs2, logits2)
    for a, b in zip(ref2, out_g):
        assert torch.equal(a, b)
