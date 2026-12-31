# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavioral tests for Mistral Large 4 DSpark vocab-parallel soft-cap/RNN-Markov orchestration
(`dspark/vp_markov.py`)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import triton

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.dspark import vp_markov
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.dspark import (
    draft_ops,
    vp_markov_ops,
)
from tensorrt_llm._torch.speculative import vocab_parallel as vp

_IS_SUPPORTED_SM = torch.cuda.is_available() and torch.cuda.get_device_capability() in (
    (10, 3),
    (10, 7),
)
_requires_supported_sm = pytest.mark.skipif(not _IS_SUPPORTED_SM, reason="requires SM103 or SM107")

VOCAB = 204800
SOFTCAP = 30.0
HIDDEN = 6144
MARKOV_RANK = 512


@pytest.mark.cpu_only
def test_softcap_vocab_parallel_head_cpu_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    """Softcap parameter math, local-hidden handoff, gather fallback, and RNN-Markov slicing."""
    assert vp_markov._softcap_params(None) == (False, 1.0, 1.0)
    assert vp_markov._softcap_params(0.0) == (False, 1.0, 1.0)
    has_sc, inv_cap, cap = vp_markov._softcap_params(SOFTCAP)
    assert has_sc and cap == SOFTCAP and inv_cap == pytest.approx(1.0 / SOFTCAP, rel=1e-6)

    head = object.__new__(vp_markov.SoftcapVocabParallelHead)
    head.softcap = SOFTCAP
    head.col_base = 8
    head.shard_width = 4
    head._exchange = object()
    head._last_local_hidden = None
    head._gather_fn = None
    head.lm_head = SimpleNamespace(
        bias=None,
        mapping=SimpleNamespace(tp_size=2),
        apply_linear=lambda x, bias: x[:, :4],
    )

    h = torch.randn(2, 6)
    local = head.local_logits(h)
    assert local.shape == (2, 4)
    assert head.consume_last_local_hidden() is h
    assert head.consume_last_local_hidden() is None

    # Pending h_proj handoff validates pointer+numel match and clears cleanly on drain.
    proj_stub = torch.randn(2, 12)
    head._pending_h_proj = proj_stub
    head._pending_h_proj_event = None
    head._pending_h_proj_ptr = int(h.data_ptr())
    head._pending_h_proj_numel = int(h.numel())
    assert head.consume_last_h_proj(h.reshape(1, 2, 6)) is proj_stub
    assert head.consume_last_h_proj(h) is None
    head._pending_h_proj = proj_stub
    head._pending_h_proj_ptr = int(h.data_ptr())
    head._pending_h_proj_numel = int(h.numel())
    assert head.consume_last_h_proj(torch.randn(2, 6)) is None
    head._pending_h_proj = proj_stub
    head.drain_pending_h_proj()
    assert head._pending_h_proj is None

    monkeypatch.setattr(
        vp_markov, "allgather", lambda t, mapping, dim=-1: torch.cat([t, t], dim=dim)
    )
    gathered = head.gather_logits(local)
    expected = torch.tanh(torch.cat([local, local], dim=-1).float() / SOFTCAP) * SOFTCAP
    torch.testing.assert_close(gathered, expected)

    custom = torch.zeros(2, 8)
    head._gather_fn = lambda t: custom
    assert head.gather_logits(local) is custom

    seen = {}

    def fake_chain(block_logits, anchors, hidden, emb, joint, jbias, out_rows, col_base, ex, **kw):
        seen["out_rows"] = out_rows
        seen["col_base"] = col_base
        seen["softcap"] = kw["softcap"]
        return torch.zeros(2, 3, dtype=torch.int32)

    monkeypatch.setattr(vp_markov, "rnn_markov_chain_tokens", fake_chain)
    full_out_w = torch.arange(64).reshape(16, 4)
    tokens = head.rnn_markov_tokens(
        torch.zeros(2, 3, 4),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, 3, 6),
        torch.zeros(16, 4),
        torch.zeros(12, 14),
        torch.zeros(12),
        full_out_w,
    )
    assert tokens.shape == (2, 3)
    assert torch.equal(seen["out_rows"], full_out_w[8:12])
    assert seen["col_base"] == 8 and seen["softcap"] == SOFTCAP

    # build_symm_pair_exchange cleanly declines ineligible mappings and CPU environments.
    fallback = vp._PairExchange(None, 4, 0)
    assert vp_markov.build_symm_pair_exchange(None, fallback) is None
    assert (
        vp_markov.build_symm_pair_exchange(
            SimpleNamespace(
                tp_size=1,
                tp_rank=0,
                world_size=1,
                enable_attention_dp=False,
                has_cp=lambda: False,
            ),
            fallback,
        )
        is None
    )
    assert (
        vp_markov.build_symm_pair_exchange(
            SimpleNamespace(
                tp_size=4,
                tp_rank=0,
                world_size=4,
                enable_attention_dp=True,
                has_cp=lambda: False,
            ),
            fallback,
        )
        is None
    )
    # SymmPairExchange falls back to _PairExchange on CPU or when rows > max_rows.
    symm_stub = vp_markov.SymmPairExchange(
        tp_size=4,
        tp_rank=0,
        max_rows=2,
        uc_buf=torch.zeros((3, 2, 4, 4), dtype=torch.int32),
        peer_buffers=[],
        peer_ptrs=torch.zeros((4,), dtype=torch.int64),
        state=torch.zeros((8,), dtype=torch.int32),
        multicast_base=0,
        compiled=lambda *args: (_ for _ in ()).throw(AssertionError("should not invoke")),
        fallback=fallback,
    )
    cpu_layout = symm_stub.layout(2, 1024, torch.device("cpu"))
    assert cpu_layout.buffer.shape == (2, 2 * 4 * cpu_layout.splits)
    assert symm_stub._uses_symm(2, torch.device("cpu")) is False
    assert symm_stub._uses_symm(3, torch.device("cuda", 0)) is False


@_requires_supported_sm
@pytest.mark.parametrize("tp_size", [4, 8, 16])
def test_vp_softcap_argmax_and_rnn_markov_gpu(tp_size: int) -> None:
    """Single-GPU TP-simulated bitwise verification of soft-cap argmax and RNN-Markov chain."""
    shard = VOCAB // tp_size
    rows = 4
    gen = torch.Generator(device="cuda").manual_seed(1000 + tp_size)
    full = (torch.randn(rows, VOCAB, device="cuda", generator=gen) * 8.0).to(torch.bfloat16)
    # Saturation tie across ranks on row 0: both cap to 30.0, lower global index must win.
    full[0, :] = 0.0
    full[0, 123] = 300.0
    full[0, VOCAB - 123] = 400.0

    bufs = []
    n_slots = 0
    for r in range(tp_size):
        ex = vp._PairExchange(None, tp_size, r)
        layout = ex.layout(rows, shard, full.device)
        local = full[:, r * shard : (r + 1) * shard].contiguous()
        vp_markov_ops.local_argmax_softcap(local, r * shard, layout, softcap=SOFTCAP)
        bufs.append(layout.buffer)
        n_slots = tp_size * layout.splits
    summed = torch.stack(bufs, dim=0).sum(dim=0)
    out = torch.empty((rows,), dtype=torch.int64, device="cuda")
    vp._reduce_pairs_kernel[(triton.cdiv(rows, vp._REDUCE_BLOCK_ROWS),)](
        summed,
        summed.stride(0),
        rows,
        n_slots,
        out,
        BLOCK_ROWS=vp._REDUCE_BLOCK_ROWS,
        BLOCK_SLOTS=triton.next_power_of_2(n_slots),
        num_warps=4,
    )
    expected = torch.argmax(torch.tanh(full.float() / SOFTCAP) * SOFTCAP, dim=-1)
    assert torch.equal(out, expected) and int(out[0]) == 123

    # Full-vocab (204800, rank=512) simulated TP RNN-Markov block chain matches unsharded reference.
    bsz, block_k = 2, 3
    raw_block = (torch.randn(bsz, block_k, VOCAB, device="cuda", generator=gen) * 3.0).to(
        torch.bfloat16
    )
    anchors = torch.tensor([42, -1], device="cuda", dtype=torch.int64)
    hidden = (torch.randn(bsz, block_k, HIDDEN, device="cuda", generator=gen) * 0.2).to(
        torch.bfloat16
    )
    emb_w = (torch.randn(VOCAB, MARKOV_RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)
    joint_w = (
        torch.randn(3 * MARKOV_RANK, HIDDEN + 2 * MARKOV_RANK, device="cuda", generator=gen) * 0.05
    ).to(torch.bfloat16)
    joint_b = (torch.randn(3 * MARKOV_RANK, device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    out_w = (torch.randn(VOCAB, MARKOV_RANK, device="cuda", generator=gen) * 0.1).to(torch.bfloat16)

    base_ref = torch.tanh(raw_block.float() / SOFTCAP) * SOFTCAP
    prev = anchors.clone()
    state = None
    ref_tokens = torch.empty((bsz, block_k), dtype=torch.int32, device="cuda")
    for step in range(block_k):
        jin = draft_ops.triton_markov_input(prev, emb_w, state, hidden[:, step])
        joint = F.linear(jin, joint_w, joint_b)
        state, emitted = draft_ops.triton_markov_gate(joint, state)
        bias = F.linear(emitted, out_w)
        prev = draft_ops.triton_markov_logits(base_ref[:, step], bias)
        ref_tokens[:, step] = prev.to(torch.int32)

    rank_states: list[torch.Tensor | None] = [None] * tp_size
    rank_tokens = [
        torch.empty((bsz, block_k), dtype=torch.int32, device="cuda") for _ in range(tp_size)
    ]
    rank_joint_in = [hidden.new_empty((bsz, 2 * MARKOV_RANK + HIDDEN)) for _ in range(tp_size)]
    rank_layouts = [
        vp._PairExchange(None, tp_size, r).layout(bsz, shard, hidden.device) for r in range(tp_size)
    ]
    pairs = anchors
    n_slots = 1
    for step in range(block_k + 1):
        build_input = step < block_k
        step_hid = hidden[:, step] if build_input else hidden[:, 0]
        round_bufs = []
        for r in range(tp_size):
            vp_markov_ops.rnn_markov_reduce_input(
                pairs,
                n_slots,
                anchors,
                emb_w,
                rank_states[r],
                step_hid,
                rank_joint_in[r],
                rank_tokens[r],
                step,
                from_anchor=step == 0,
                build_input=build_input,
            )
            if not build_input:
                continue
            joint = F.linear(rank_joint_in[r], joint_w, joint_b)
            rank_states[r], emitted = draft_ops.triton_markov_gate(joint, rank_states[r])
            local_bias = F.linear(emitted, out_w[r * shard : (r + 1) * shard].contiguous())
            step_logits = raw_block[:, step, r * shard : (r + 1) * shard].contiguous()
            layout = rank_layouts[r]
            vp_markov_ops.rnn_markov_add_local_argmax(
                step_logits, local_bias, r * shard, layout, softcap=SOFTCAP
            )
            round_bufs.append(layout.buffer)
        if build_input:
            pairs = torch.stack(round_bufs, dim=0).sum(dim=0)
            n_slots = tp_size * rank_layouts[0].splits
    for r in range(tp_size):
        assert torch.equal(rank_tokens[r], ref_tokens)


@pytest.mark.cpu_only
def test_build_symm_pair_exchange_coordinates_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank-local setup/compile failure coordinates fallback; broken collective raises."""
    import sys
    from unittest.mock import MagicMock

    import torch.distributed as dist

    from tensorrt_llm._torch.modeling_v2.models.mistral_large4 import kernels as ml4_k

    orig_t, orig_z = torch.tensor, torch.zeros
    monkeypatch.setattr(vp_markov, "_SYMM_EXCHANGE_CACHE", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=0: (10, 3))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: MagicMock())
    monkeypatch.setattr(torch, "tensor", lambda d, **k: orig_t(d, **{**k, "device": "cpu"}))
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: orig_z(*a, **{**k, "device": "cpu"}))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD="world"))
    hdl = SimpleNamespace(multicast_ptr=0, get_buffer=lambda _p, s, dt: orig_z(s, dtype=dt))
    symm = SimpleNamespace(
        empty=lambda s, dtype, device: orig_z(s, dtype=dtype), rendezvous=lambda _b, group: hdl
    )
    cut = MagicMock(Float32=int, Int32=int, Int64=int, BFloat16=int)
    spk = MagicMock(PING_PONG=3, SENTINEL_I32=-1, STATE_WORDS=4, MARKOV_RANK=512)
    monkeypatch.setattr(dist, "_symmetric_memory", symm, raising=False)
    monkeypatch.setattr(ml4_k, "_symm_pair_exchange_kernel", spk, raising=False)
    for name, mod in (
        ("torch.distributed._symmetric_memory", symm),
        ("cutlass", cut),
        ("cutlass.cute", cut.cute),
        ("cutlass.cute.runtime", cut.cute.runtime),
        (f"{ml4_k.__name__}._symm_pair_exchange_kernel", spk),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    mapping = SimpleNamespace(
        tp_size=2, tp_rank=0, world_size=2, enable_attention_dp=False, has_cp=lambda: False
    )

    def _run_stage(fail_stage: int, local: bool) -> None:
        calls = 0
        rdzv_entered = False
        compile_entered = False

        def _empty(s, dtype, device):
            if local and fail_stage == 1:
                raise RuntimeError("alloc boom")
            return orig_z(s, dtype=dtype)

        def _rendezvous(_b, group):
            nonlocal rdzv_entered
            rdzv_entered = True
            if local and fail_stage == 2:
                raise RuntimeError("rdzv boom")
            return hdl

        def _compile(*a, **k):
            nonlocal compile_entered
            compile_entered = True
            if local and fail_stage == 4:
                raise RuntimeError("compile boom")
            return object()

        def _vote(t, op=None, group=None):
            nonlocal calls
            calls += 1
            if calls == fail_stage:
                assert int(t.item()) == (0 if local else 1)
                if not local:
                    t.zero_()
            elif calls != 3:
                assert int(t.item()) == 1

        symm.empty, symm.rendezvous = _empty, _rendezvous
        cut.cute.compile = _compile
        monkeypatch.setattr(dist, "all_reduce", _vote)
        assert vp_markov.build_symm_pair_exchange(mapping, object(), use_pdl=False) is None
        assert calls == fail_stage
        assert rdzv_entered is (fail_stage >= 2)
        assert compile_entered is (fail_stage >= 4)

    for stage in (1, 2, 4):
        _run_stage(stage, local=True)
        _run_stage(stage, local=False)
    symm.empty = lambda s, dtype, device: orig_z(s, dtype=dtype)
    monkeypatch.setattr(dist, "all_reduce", MagicMock(side_effect=RuntimeError("nccl")))
    with pytest.raises(RuntimeError, match="nccl"):
        vp_markov.build_symm_pair_exchange(mapping, object(), use_pdl=False)
